// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "litert/tools/convert_quant_to_float.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "litert/cc/litert_macros.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/tools/model_io.h"
#include "tflite/kernels/internal/portable_tensor_utils.h"

namespace litert::tools {
namespace {

Error Invalid(std::string message) {
  return Error(Status::kErrorInvalidArgument, std::move(message));
}

Expected<int> StorageBits(tflite::TensorType type) {
  switch (type) {
    case tflite::TensorType_INT2:
      return 2;
    case tflite::TensorType_INT4:
    case tflite::TensorType_UINT4:
      return 4;
    case tflite::TensorType_INT8:
    case tflite::TensorType_UINT8:
      return 8;
    case tflite::TensorType_INT16:
    case tflite::TensorType_UINT16:
      return 16;
    case tflite::TensorType_INT32:
    case tflite::TensorType_UINT32:
      return 32;
    default:
      return Invalid("Unsupported quantized storage type: " +
                     std::string(tflite::EnumNameTensorType(type)));
  }
}

// Returns the stride needed to select a per-channel encoding from a flat index.
Expected<size_t> ValidateQuantization(const tflite::TensorT& tensor, int bits) {
  const auto& q = *tensor.quantization;
  if (q.details.type != tflite::QuantizationDetails_NONE || q.scale.empty()) {
    return Invalid("Only affine quantization is supported");
  }
  if (!q.zero_point.empty() && q.zero_point.size() != q.scale.size()) {
    return Invalid("Zero point count does not match scale count");
  }
  if (std::any_of(q.scale.begin(), q.scale.end(), [](float scale) {
        return !std::isfinite(scale) || scale <= 0;
      })) {
    return Invalid("Quantization scales must be finite and positive");
  }
  const bool is_unsigned = tensor.type == tflite::TensorType_UINT4 ||
                           tensor.type == tflite::TensorType_UINT8 ||
                           tensor.type == tflite::TensorType_UINT16 ||
                           tensor.type == tflite::TensorType_UINT32;
  const int64_t low = is_unsigned ? 0 : -(int64_t{1} << (bits - 1));
  const int64_t high = (int64_t{1} << (is_unsigned ? bits : bits - 1)) - 1;
  for (int64_t zero_point : q.zero_point) {
    if (zero_point < low || zero_point > high) {
      return Invalid("Zero point does not fit the tensor storage type");
    }
  }
  size_t inner_size = 1;
  if (q.scale.size() > 1) {
    if (q.quantized_dimension < 0 ||
        static_cast<size_t>(q.quantized_dimension) >= tensor.shape.size() ||
        tensor.shape[q.quantized_dimension] !=
            static_cast<int64_t>(q.scale.size())) {
      return Invalid("Per-channel scale count does not match tensor shape");
    }
    for (size_t i = q.quantized_dimension + 1; i < tensor.shape.size(); ++i) {
      const int32_t dim = tensor.shape[i];
      if (dim <= 0 || inner_size > std::numeric_limits<size_t>::max() /
                                       static_cast<size_t>(dim)) {
        return Invalid("Invalid per-channel tensor shape");
      }
      inner_size *= dim;
    }
  }
  return inner_size;
}

template <typename T>
Expected<std::vector<uint8_t>> DequantizeData(
    const uint8_t* source, size_t count,
    const tflite::QuantizationParametersT& q, size_t inner_size) {
  std::vector<uint8_t> result(count * sizeof(float));
  for (size_t i = 0; i < count; ++i) {
    T value;
    std::memcpy(&value, source + i * sizeof(T), sizeof(T));
    const size_t channel = (i / inner_size) % q.scale.size();
    const int64_t zero_point = q.zero_point.empty() ? 0 : q.zero_point[channel];
    // Double subtraction avoids INT32 overflow and premature float rounding.
    const float dequantized =
        (static_cast<double>(value) - static_cast<double>(zero_point)) *
        q.scale[channel];
    if (!std::isfinite(dequantized)) {
      return Invalid("Dequantized constant exceeds the FLOAT32 range");
    }
    std::memcpy(result.data() + i * sizeof(float), &dequantized, sizeof(float));
  }
  return result;
}

Expected<std::vector<uint8_t>> DequantizeConstant(
    const tflite::TensorT& tensor, const std::vector<uint8_t>& data, int bits,
    size_t inner_size) {
  size_t count = 1;
  for (int32_t dim : tensor.shape) {
    if (dim < 0 || (dim != 0 && count > std::numeric_limits<size_t>::max() /
                                            static_cast<size_t>(dim))) {
      return Invalid("Invalid constant tensor shape");
    }
    count *= dim;
  }
  if (count > std::numeric_limits<size_t>::max() / sizeof(float)) {
    return Invalid("Constant tensor is too large to convert");
  }
  const size_t bytes = bits < 8 ? count / (8 / bits) + (count % (8 / bits) != 0)
                                : count * (bits / 8);
  if (data.size() != bytes) {
    return Invalid("Constant buffer size does not match tensor shape");
  }
  const auto& q = *tensor.quantization;
  switch (tensor.type) {
    case tflite::TensorType_INT8:
      return DequantizeData<int8_t>(data.data(), count, q, inner_size);
    case tflite::TensorType_UINT8:
      return DequantizeData<uint8_t>(data.data(), count, q, inner_size);
    case tflite::TensorType_INT16:
      return DequantizeData<int16_t>(data.data(), count, q, inner_size);
    case tflite::TensorType_UINT16:
      return DequantizeData<uint16_t>(data.data(), count, q, inner_size);
    case tflite::TensorType_INT32:
      return DequantizeData<int32_t>(data.data(), count, q, inner_size);
    case tflite::TensorType_UINT32:
      return DequantizeData<uint32_t>(data.data(), count, q, inner_size);
    case tflite::TensorType_INT2:
    case tflite::TensorType_INT4:
    case tflite::TensorType_UINT4: {
      if (count > std::numeric_limits<int>::max()) {
        return Invalid("Packed constant is too large to unpack");
      }
      std::vector<int8_t> unpacked(count);
      tflite::tensor_utils::UnpackPackedIntToInt8(
          reinterpret_cast<const int8_t*>(data.data()), count, bits,
          unpacked.data(), tensor.type == tflite::TensorType_UINT4);
      return DequantizeData<int8_t>(
          reinterpret_cast<const uint8_t*>(unpacked.data()), count, q,
          inner_size);
    }
    default:
      return Invalid("Unsupported constant storage type");
  }
}

}  // namespace

Expected<FloatConversionStats> ConvertQuantToFloat(tflite::ModelT& model) {
  struct TensorUpdate {
    tflite::TensorT* tensor;
    std::unique_ptr<tflite::BufferT> buffer;
  };
  struct CastUpdate {
    tflite::OperatorT* op;
    tflite::CastOptionsT options;
    bool replace_qdq;
  };
  std::vector<TensorUpdate> tensors;
  absl::flat_hash_set<const tflite::TensorT*> converted;
  std::vector<CastUpdate> casts;
  FloatConversionStats stats;
  for (const auto& graph : model.subgraphs) {
    if (!graph) {
      return Invalid("Null subgraph");
    }
    for (const auto& tensor : graph->tensors) {
      if (!tensor) {
        return Invalid("Null tensor");
      }
      const auto* q = tensor->quantization.get();
      if (!q ||
          (q->scale.empty() && q->zero_point.empty() &&
           q->details.type == tflite::QuantizationDetails_NONE) ||
          tensor->type == tflite::TensorType_FLOAT32 ||
          tensor->type == tflite::TensorType_FLOAT16) {
        continue;
      }
      LITERT_ASSIGN_OR_RETURN(int bits, StorageBits(tensor->type));
      LITERT_ASSIGN_OR_RETURN(size_t inner_size,
                              ValidateQuantization(*tensor, bits),
                              _ << " for tensor '" << tensor->name << "'");
      if (tensor->sparsity || tensor->external_buffer != 0) {
        return Invalid("Sparse or external quantized tensor: '" + tensor->name +
                       "'");
      }
      LITERT_ASSIGN_OR_RETURN(auto buffer,
                              internal::GetBuffer(model, tensor->buffer));
      if (!buffer) {
        return Invalid("Null buffer for tensor '" + tensor->name + "'");
      }
      if (buffer->offset != 0) {
        return Invalid("Unresolved appended buffer for tensor '" +
                       tensor->name + "'");
      }
      std::unique_ptr<tflite::BufferT> float_buffer;
      if (!buffer->data.empty()) {
        float_buffer = std::make_unique<tflite::BufferT>();
        LITERT_ASSIGN_OR_RETURN(
            float_buffer->data,
            DequantizeConstant(*tensor, buffer->data, bits, inner_size),
            _ << " for tensor '" << tensor->name << "'");
        ++stats.constants_dequantized;
      }
      tensors.push_back({tensor.get(), std::move(float_buffer)});
      converted.insert(tensor.get());
      ++stats.tensors_dequantized;
    }
  }

  for (const auto& graph : model.subgraphs) {
    for (const auto& op : graph->operators) {
      if (!op) {
        return Invalid("Null operator");
      }
      LITERT_ASSIGN_OR_RETURN(auto code,
                              internal::GetTflOpCode(model, op->opcode_index));
      const bool qdq = code == tflite::BuiltinOperator_QUANTIZE ||
                       code == tflite::BuiltinOperator_DEQUANTIZE;
      if (!qdq && code != tflite::BuiltinOperator_CAST) {
        continue;
      }
      if (op->inputs.size() != 1 || op->outputs.size() != 1) {
        return Invalid("Q/DQ and Cast must have one input and one output");
      }
      for (int32_t index : {op->inputs[0], op->outputs[0]}) {
        if (index < 0 || static_cast<size_t>(index) >= graph->tensors.size()) {
          return Invalid("Invalid tensor index in Q/DQ or Cast");
        }
      }
      auto final_type = [&](int32_t index) {
        const auto* tensor = graph->tensors[index].get();
        return converted.contains(tensor) ? tflite::TensorType_FLOAT32
                                          : tensor->type;
      };
      tflite::CastOptionsT options;
      options.in_data_type = final_type(op->inputs[0]);
      options.out_data_type = final_type(op->outputs[0]);
      if (qdq) {
        for (auto type : {options.in_data_type, options.out_data_type}) {
          if (type != tflite::TensorType_FLOAT32 &&
              type != tflite::TensorType_FLOAT16) {
            return Invalid("Q/DQ tensor is missing a supported encoding");
          }
        }
        ++stats.qdq_ops_replaced;
      }
      casts.push_back({op.get(), options, qdq});
    }
  }

  size_t cast_index = model.operator_codes.size();
  if (stats.qdq_ops_replaced > 0) {
    for (size_t i = 0; i < model.operator_codes.size(); ++i) {
      LITERT_ASSIGN_OR_RETURN(auto code, internal::GetTflOpCode(model, i));
      if (code == tflite::BuiltinOperator_CAST &&
          model.operator_codes[i]->version == 1) {
        cast_index = i;
        break;
      }
    }
  }

  // All validation and constant conversion finish before mutating the model.
  for (auto& update : tensors) {
    if (update.buffer) {
      update.tensor->buffer = model.buffers.size();
      model.buffers.push_back(std::move(update.buffer));
    }
    update.tensor->type = tflite::TensorType_FLOAT32;
    update.tensor->quantization.reset();
  }
  if (stats.qdq_ops_replaced > 0 && cast_index == model.operator_codes.size()) {
    auto code = std::make_unique<tflite::OperatorCodeT>();
    code->builtin_code = tflite::BuiltinOperator_CAST;
    code->deprecated_builtin_code = tflite::BuiltinOperator_CAST;
    code->version = 1;
    model.operator_codes.push_back(std::move(code));
  }
  for (auto& update : casts) {
    // Existing Cast ops also need their dtype options updated after conversion.
    if (update.replace_qdq) {
      update.op->opcode_index = cast_index;
    }
    update.op->builtin_options.Set(update.options);
    update.op->builtin_options_2.Reset();
  }
  return stats;
}

Expected<FloatConversionStats> ConvertQuantToFloatFile(
    const std::string& model_path, const std::string& output_path) {
  if (model_path.empty() || output_path.empty()) {
    return Invalid("Input and output model paths are required");
  }
  LITERT_ASSIGN_OR_RETURN(auto model, LoadTfliteModel(model_path));
  LITERT_ASSIGN_OR_RETURN(auto stats, ConvertQuantToFloat(*model));
  LITERT_RETURN_IF_ERROR(SaveTfliteModel(*model, output_path));
  return stats;
}

}  // namespace litert::tools
