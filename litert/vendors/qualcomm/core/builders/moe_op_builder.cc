// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/core/builders/moe_op_builder.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <utility>
#include <variant>
#include <vector>

#include "QnnTypes.h"  // from @qairt
#include "litert/vendors/qualcomm/core/builders/elementwise_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/fully_connected_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/gelu_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/reduce_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/select_op_builder.h"
#include "litert/vendors/qualcomm/core/tensor_pool.h"
#include "litert/vendors/qualcomm/core/utils/log.h"
#include "litert/vendors/qualcomm/core/wrappers/op_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/quantize_params_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"

namespace qnn {
namespace {

std::vector<TensorWrapperRef> SplitExpertWeights(TensorPool& tensor_pool,
                                                 const TensorWrapper& bank) {
  const auto* quant =
      std::get_if<BwBlockMappedQuantizeParamsWrapper>(&bank.GetQuantParams());
  if (!quant || quant->GetBitwidth() != 4) {
    QNN_LOG_ERROR("MoE weight bank '%s' requires 4-bit block quantization.",
                  bank.GetName().c_str());
    return {};
  }

  const auto blocks = quant->GetBlockSizes();
  const auto& dims = bank.GetDimensions();
  const std::uint32_t rows = dims[0], experts = dims[1], columns = dims[3];
  if (blocks.size() != 4 || blocks.back() != columns) {
    QNN_LOG_ERROR(
        "MoE weight bank '%s' needs rank-4 block metadata and one block per "
        "row (%u columns) to convert to per-channel quantization.",
        bank.GetName().c_str(), columns);
    return {};
  }
  const auto data = bank.GetTensorData<std::int8_t>();
  if (!data) {
    return {};
  }
  const auto scales = quant->GetScales();
  const auto scale_count = static_cast<size_t>(rows) * experts;
  if (scales.size() != scale_count) {
    QNN_LOG_ERROR("MoE weight bank '%s' expects %zu scales but got %zu.",
                  bank.GetName().c_str(), scale_count, scales.size());
    return {};
  }
  const auto zero_points = quant->GetZeroPoints();

  std::vector<TensorWrapperRef> weights;
  weights.reserve(experts);
  std::vector<float> channel_scales(rows);
  std::vector<std::int32_t> channel_zero_points(rows);
  std::vector<std::uint8_t> packed((static_cast<size_t>(rows) * columns + 1) /
                                   2);
  for (std::uint32_t expert = 0; expert < experts; ++expert) {
    for (std::uint32_t row = 0; row < rows; ++row) {
      const size_t bank_row = static_cast<size_t>(row) * experts + expert;
      channel_scales[row] = scales[bank_row];
      channel_zero_points[row] = zero_points[bank_row];
      for (std::uint32_t column = 0; column < columns; ++column) {
        const size_t index = static_cast<size_t>(row) * columns + column;
        const auto nibble = (*data)[bank_row * columns + column] & 0xf;
        if (index % 2 == 0) {
          packed[index / 2] = nibble;
        } else {
          packed[index / 2] |= nibble << 4;
        }
      }
    }
    weights.emplace_back(tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_SFIXED_POINT_8,
        BwAxisScaleOffsetQuantizeParamsWrapper(4, 0, channel_scales,
                                               channel_zero_points),
        {rows, columns}, packed.size(), packed.data()));
  }
  return weights;
}

}  // namespace

std::vector<OpWrapper> BuildMoeSelectOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs, std::int32_t num_experts,
    std::int32_t num_active_experts) {
  if (inputs.size() != 7 || outputs.size() != 1 || num_experts <= 0 ||
      num_active_experts <= 0 || num_active_experts > num_experts) {
    QNN_LOG_ERROR(
        "MoE expects 7 inputs, 1 output, and 0 < top_k <= num_experts; "
        "got %zu inputs, %zu outputs, top_k=%d, num_experts=%d.",
        inputs.size(), outputs.size(), num_active_experts, num_experts);
    return {};
  }
  auto& hidden = inputs[0].get();
  const auto& scores = inputs[1].get();
  const auto& ids = inputs[2].get();
  const auto& gate_bank = inputs[3].get();
  const auto& up_bank = inputs[4].get();
  const auto& down_bank = inputs[5].get();
  const auto& expert_scale = inputs[6].get();
  auto& output = outputs[0].get();
  if (!hidden.IsF32() || !scores.IsF32() || !expert_scale.IsF32() ||
      !output.IsF32() || ids.GetDataType() != QNN_DATATYPE_INT_32) {
    QNN_LOG_ERROR(
        "MoE requires FP32 hidden, routing weights, expert scale, and output, "
        "and INT32 expert IDs.");
    return {};
  }
  const auto& input_shape = hidden.GetDimensions();
  const auto model_dim = input_shape.back();

  // Routing shares the activation prefix, with top-k slots on the last axis.
  auto route_shape = input_shape;
  route_shape.back() = num_active_experts;
  if (scores.GetDimensions() != route_shape ||
      ids.GetDimensions() != route_shape) {
    QNN_LOG_ERROR("MoE scores and IDs must have shape [input prefix, top_k].");
    return {};
  }

  if (gate_bank.GetRank() != 4) {
    QNN_LOG_ERROR("MoE gate weight bank must have rank 4.");
    return {};
  }
  const auto ffn_width = gate_bank.GetDimension(0);
  const std::vector<std::uint32_t> up_shape{
      ffn_width, static_cast<std::uint32_t>(num_experts), 1, model_dim};
  if (ffn_width == 0 || gate_bank.GetDimensions() != up_shape ||
      up_bank.GetDimensions() != up_shape ||
      down_bank.GetDimensions() !=
          std::vector<std::uint32_t>{
              model_dim, static_cast<std::uint32_t>(num_experts), 1,
              ffn_width}) {
    QNN_LOG_ERROR(
        "MoE gate, up, and down weight bank shapes are incompatible.");
    return {};
  }
  const auto& scale_shape = expert_scale.GetDimensions();
  if (scale_shape.empty() || scale_shape.back() != num_experts ||
      !std::all_of(scale_shape.begin(), scale_shape.end() - 1,
                   [](auto dim) { return dim == 1; })) {
    QNN_LOG_ERROR("MoE expert scale must have shape [1, ..., num_experts].");
    return {};
  }

  const auto scales = expert_scale.GetTensorData<float>();
  if (!scales) {
    return {};
  }

  auto gate_weights = SplitExpertWeights(tensor_pool, gate_bank);
  if (gate_weights.empty()) {
    return {};
  }
  auto up_weights = SplitExpertWeights(tensor_pool, up_bank);
  if (up_weights.empty()) {
    return {};
  }
  auto down_weights = SplitExpertWeights(tensor_pool, down_bank);
  if (down_weights.empty()) {
    return {};
  }

  auto ffn_shape = input_shape;
  ffn_shape.back() = ffn_width;
  auto score_shape = input_shape;
  score_shape.back() = 1;
  std::vector<OpWrapper> ops;
  auto append = [&ops](std::vector<OpWrapper> subgraph) {
    std::move(subgraph.begin(), subgraph.end(), std::back_inserter(ops));
  };
  const auto last_axis = static_cast<std::int32_t>(input_shape.size() - 1);
  auto& route_axis = tensor_pool.CreateStaticTensor(
      QNN_DATATYPE_INT_32, {}, {1}, sizeof(last_axis), &last_axis);
  constexpr float kZero = 0.0f;
  auto& zero = tensor_pool.CreateStaticTensor(QNN_DATATYPE_FLOAT_32, {}, {1},
                                              sizeof(kZero), &kZero);

  TensorWrapper* sum = nullptr;
  for (std::int32_t expert = 0; expert < num_experts; ++expert) {
    // The expert FFN computes down(GeLU(gate(hidden)) * up(hidden)).
    auto& gate = tensor_pool.CloneNativeTensorFrom(hidden, ffn_shape);
    append(BuildFullyConnectedOp(tensor_pool, {hidden, gate_weights[expert]},
                                 {gate}, true, false, {}));

    auto& up = tensor_pool.CloneNativeTensorFrom(hidden, ffn_shape);
    append(BuildFullyConnectedOp(tensor_pool, {hidden, up_weights[expert]},
                                 {up}, true, false, {}));

    auto& activated = tensor_pool.CloneNativeTensorFrom(gate);
    append(BuildGeluOp(tensor_pool, {gate}, {activated}));

    auto& mid = tensor_pool.CloneNativeTensorFrom(up);
    ops.emplace_back(CreateElementWiseMulOp(activated, up, mid));

    auto& down = tensor_pool.CloneNativeTensorFrom(mid, input_shape);
    append(BuildFullyConnectedOp(tensor_pool, {mid, down_weights[expert]},
                                 {down}, true, false, {}));

    auto& expert_id = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_INT_32, {}, {1}, sizeof(expert), &expert);
    auto& matches =
        tensor_pool.CreateNativeTensor(QNN_DATATYPE_BOOL_8, {}, route_shape);
    ops.emplace_back(CreateElementWiseEqualOp(ids, expert_id, matches));

    // handle score and expert scale
    auto& selected_scores = tensor_pool.CloneNativeTensorFrom(scores);
    ops.emplace_back(CreateSelectOp(matches, scores, zero, selected_scores));

    auto& score =
        tensor_pool.CloneNativeTensorFrom(selected_scores, score_shape);
    append(BuildReduceSumOp(tensor_pool, {selected_scores, route_axis}, {score},
                            true));

    auto& scale = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_FLOAT_32, {}, {1}, sizeof(float), &(*scales)[expert]);
    auto& scaled_score = tensor_pool.CloneNativeTensorFrom(score);
    ops.emplace_back(CreateElementWiseMulOp(score, scale, scaled_score));

    auto& weighted = tensor_pool.CloneNativeTensorFrom(down);
    ops.emplace_back(CreateElementWiseMulOp(down, scaled_score, weighted));

    // handle FFN
    auto& active =
        tensor_pool.CreateNativeTensor(QNN_DATATYPE_BOOL_8, {}, score_shape);
    append(
        BuildReduceAnyOp(tensor_pool, {matches, route_axis}, {active}, true));

    auto& selected =
        num_experts == 1 ? output : tensor_pool.CloneNativeTensorFrom(down);
    ops.emplace_back(CreateSelectOp(active, weighted, zero, selected));

    if (sum == nullptr) {
      sum = &selected;
    } else {
      auto& next = expert == num_experts - 1
                       ? output
                       : tensor_pool.CloneNativeTensorFrom(down);
      ops.emplace_back(CreateElementWiseAddOp(*sum, selected, next));
      sum = &next;
    }
  }
  return ops;
}

}  // namespace qnn
