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

#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "litert/core/util/flatbuffer_tools.h"
#include "tflite/schema/schema_utils.h"

namespace litert::tools {
namespace {

template <typename T>
std::vector<uint8_t> Bytes(const std::vector<T>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  if (!bytes.empty()) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  }
  return bytes;
}

std::string ReadFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file), {}};
}

class ConvertQuantToFloatTest : public testing::Test {
 protected:
  void SetUp() override {
    model_.version = 3;
    model_.buffers.push_back(std::make_unique<tflite::BufferT>());
    model_.subgraphs.push_back(std::make_unique<tflite::SubGraphT>());
  }

  tflite::SubGraphT& Graph() { return *model_.subgraphs[0]; }

  tflite::TensorT& AddTensor(tflite::TensorType type,
                             const std::vector<uint8_t>& data = {},
                             const std::vector<float>& scales = {0.5f},
                             const std::vector<int64_t>& zero_points = {0}) {
    auto tensor = std::make_unique<tflite::TensorT>();
    tensor->name = "tensor_" + std::to_string(Graph().tensors.size());
    tensor->type = type;
    tensor->shape = {2};
    tensor->has_rank = true;
    if (!scales.empty()) {
      tensor->quantization =
          std::make_unique<tflite::QuantizationParametersT>();
      tensor->quantization->scale = scales;
      tensor->quantization->zero_point = zero_points;
    }
    if (!data.empty()) {
      auto buffer = std::make_unique<tflite::BufferT>();
      buffer->data = data;
      tensor->buffer = model_.buffers.size();
      model_.buffers.push_back(std::move(buffer));
    }
    Graph().tensors.push_back(std::move(tensor));
    return *Graph().tensors.back();
  }

  tflite::OperatorT& AddOp(tflite::BuiltinOperator code, int input,
                           int output) {
    auto opcode = std::make_unique<tflite::OperatorCodeT>();
    opcode->builtin_code = code;
    opcode->version = 1;
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = model_.operator_codes.size();
    model_.operator_codes.push_back(std::move(opcode));
    op->inputs = {input};
    op->outputs = {output};
    Graph().operators.push_back(std::move(op));
    return *Graph().operators.back();
  }

  std::string ModelBytes() {
    return std::string(internal::SerializeFlatbuffer(model_).StrView());
  }

  tflite::ModelT model_;
};

TEST_F(ConvertQuantToFloatTest,
       DequantizesIntegerTypesAndKeepsUnquantizedTensors) {
  AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({-4, 6}));
  AddTensor(tflite::TensorType_UINT8, Bytes<uint8_t>({124, 134}), {0.5f},
            {128});
  AddTensor(tflite::TensorType_INT16, Bytes<int16_t>({-4, 6}));
  AddTensor(tflite::TensorType_UINT16, Bytes<uint16_t>({32764, 32774}), {0.5f},
            {32768});
  AddTensor(tflite::TensorType_INT32, Bytes<int32_t>({-4, 6}));
  AddTensor(tflite::TensorType_UINT32,
            Bytes<uint32_t>({2147483644, 2147483654}), {0.5f}, {2147483648});
  AddTensor(tflite::TensorType_INT8);
  AddTensor(tflite::TensorType_INT32, Bytes<int32_t>({1, 2}), {});
  AddTensor(tflite::TensorType_FLOAT16, Bytes<uint16_t>({0x3c00, 0x4000}), {});
  Graph().inputs = {6};
  Graph().outputs = {6, 7};
  auto result = ConvertQuantToFloat(model_);
  ASSERT_TRUE(result) << result.Error().Message();
  EXPECT_EQ(result->tensors_dequantized, 7);
  EXPECT_EQ(result->constants_dequantized, 6);
  for (size_t i = 0; i < 7; ++i) {
    const auto& tensor = *Graph().tensors[i];
    EXPECT_EQ(tensor.type, tflite::TensorType_FLOAT32);
    EXPECT_FALSE(tensor.quantization);
    if (i < 6) {
      EXPECT_EQ(model_.buffers[tensor.buffer]->data, Bytes<float>({-2, 3}));
    }
  }
  EXPECT_EQ(Graph().tensors[7]->type, tflite::TensorType_INT32);
  EXPECT_EQ(model_.buffers[Graph().tensors[7]->buffer]->data,
            Bytes<int32_t>({1, 2}));
  EXPECT_EQ(Graph().tensors[8]->type, tflite::TensorType_FLOAT16);
  EXPECT_EQ(Graph().inputs, std::vector<int32_t>({6}));
  EXPECT_EQ(Graph().outputs, std::vector<int32_t>({6, 7}));
}

TEST_F(ConvertQuantToFloatTest, PerChannelStrideAndImplicitZeroPoints) {
  auto& tensor = AddTensor(tflite::TensorType_INT8,
                           Bytes<int8_t>({1, 2, 3, 4, -1, -2, -3, -4}),
                           {0.5f, 2.0f}, {1, -1});
  tensor.shape = {2, 2, 2};
  tensor.quantization->quantized_dimension = 1;
  auto original = model_;
  ASSERT_TRUE(ConvertQuantToFloat(model_));
  EXPECT_EQ(model_.buffers[tensor.buffer]->data,
            Bytes<float>({0, 0.5f, 8, 10, -1, -1.5f, -4, -6}));
  original.subgraphs[0]->tensors[0]->quantization->zero_point.clear();
  ASSERT_TRUE(ConvertQuantToFloat(original));
  EXPECT_EQ(original.buffers[original.subgraphs[0]->tensors[0]->buffer]->data,
            Bytes<float>({0.5f, 1, 6, 8, -0.5f, -1, -6, -8}));
}

TEST_F(ConvertQuantToFloatTest,
       PackedConstantsIncludeOddLengthsAndSignedExtremes) {
  auto& int4 = AddTensor(tflite::TensorType_INT4, {0x78, 0x0f});
  int4.shape = {3};
  auto& int2 = AddTensor(tflite::TensorType_INT2, {0x4e, 0x02});
  int2.shape = {5};
  auto& uint4 = AddTensor(tflite::TensorType_UINT4, {0xf0, 0x08}, {1}, {8});
  uint4.shape = {3};
  ASSERT_TRUE(ConvertQuantToFloat(model_));
  EXPECT_EQ(model_.buffers[int4.buffer]->data, Bytes<float>({-4, 3.5f, -0.5f}));
  EXPECT_EQ(model_.buffers[int2.buffer]->data,
            Bytes<float>({-1, -0.5f, 0, 0.5f, -1}));
  EXPECT_EQ(model_.buffers[uint4.buffer]->data, Bytes<float>({-8, 7, 0}));
}

TEST_F(ConvertQuantToFloatTest,
       Int32SubtractionDoesNotOverflowOrLoseCancellation) {
  auto& extreme =
      AddTensor(tflite::TensorType_INT32,
                Bytes<int32_t>({std::numeric_limits<int32_t>::max(),
                                std::numeric_limits<int32_t>::min()}),
                {1}, {-1});
  auto& cancellation =
      AddTensor(tflite::TensorType_INT32,
                Bytes<int32_t>({std::numeric_limits<int32_t>::max(),
                                std::numeric_limits<int32_t>::max() - 1}),
                {1}, {std::numeric_limits<int32_t>::max() - 1});
  ASSERT_TRUE(ConvertQuantToFloat(model_));
  EXPECT_EQ(model_.buffers[extreme.buffer]->data,
            Bytes<float>({2147483648.0f, -2147483647.0f}));
  EXPECT_EQ(model_.buffers[cancellation.buffer]->data, Bytes<float>({1, 0}));
}

TEST_F(ConvertQuantToFloatTest,
       QdqBecomeCastsAndExistingCastOptionsAreUpdated) {
  AddTensor(tflite::TensorType_FLOAT32, {}, {});
  AddTensor(tflite::TensorType_INT8);
  AddTensor(tflite::TensorType_FLOAT32, {}, {});
  AddTensor(tflite::TensorType_INT32, {}, {});
  auto& quantize = AddOp(tflite::BuiltinOperator_QUANTIZE, 0, 1);
  auto& dequantize = AddOp(tflite::BuiltinOperator_DEQUANTIZE, 1, 2);
  auto& cast = AddOp(tflite::BuiltinOperator_CAST, 1, 3);
  tflite::CastOptionsT cast_options;
  cast_options.in_data_type = tflite::TensorType_INT8;
  cast_options.out_data_type = tflite::TensorType_INT32;
  cast.builtin_options.Set(cast_options);
  Graph().inputs = {0};
  Graph().outputs = {2, 3};
  auto signature = std::make_unique<tflite::SignatureDefT>();
  signature->signature_key = "serve";
  auto output = std::make_unique<tflite::TensorMapT>();
  output->name = "y";
  output->tensor_index = 2;
  signature->outputs.push_back(std::move(output));
  model_.signature_defs.push_back(std::move(signature));
  auto result = ConvertQuantToFloat(model_);
  ASSERT_TRUE(result);
  EXPECT_EQ(result->qdq_ops_replaced, 2);
  EXPECT_EQ(model_.operator_codes.size(), 3);
  EXPECT_EQ(quantize.opcode_index, 2);
  EXPECT_EQ(dequantize.opcode_index, 2);
  EXPECT_EQ(cast.builtin_options.AsCastOptions()->in_data_type,
            tflite::TensorType_FLOAT32);
  EXPECT_EQ(cast.builtin_options.AsCastOptions()->out_data_type,
            tflite::TensorType_INT32);
  EXPECT_EQ(quantize.inputs, std::vector<int32_t>({0}));
  EXPECT_EQ(quantize.outputs, std::vector<int32_t>({1}));
  EXPECT_EQ(model_.signature_defs[0]->outputs[0]->tensor_index, 2);
  const auto before = ModelBytes();
  auto repeated = ConvertQuantToFloat(model_);
  ASSERT_TRUE(repeated);
  EXPECT_EQ(repeated->tensors_dequantized, 0);
  EXPECT_EQ(repeated->qdq_ops_replaced, 0);
  EXPECT_EQ(ModelBytes(), before);
}

TEST_F(ConvertQuantToFloatTest, RequantizeAndFloat16DequantizeBecomeCasts) {
  AddTensor(tflite::TensorType_INT8);
  AddTensor(tflite::TensorType_UINT8, {}, {0.25f}, {128});
  AddTensor(tflite::TensorType_FLOAT16, {}, {});
  AddTensor(tflite::TensorType_FLOAT32, {}, {});
  AddOp(tflite::BuiltinOperator_QUANTIZE, 0, 1);
  AddOp(tflite::BuiltinOperator_DEQUANTIZE, 2, 3);
  auto result = ConvertQuantToFloat(model_);
  ASSERT_TRUE(result);
  EXPECT_EQ(result->qdq_ops_replaced, 2);
  EXPECT_EQ(model_.operator_codes.size(), 3);
  const auto* options = Graph().operators[1]->builtin_options.AsCastOptions();
  ASSERT_NE(options, nullptr);
  EXPECT_EQ(options->in_data_type, tflite::TensorType_FLOAT16);
  EXPECT_EQ(options->out_data_type, tflite::TensorType_FLOAT32);
}

TEST_F(ConvertQuantToFloatTest, DequantizesBiasAcrossAllSubgraphs) {
  AddTensor(tflite::TensorType_INT8);
  AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({4, -4}), {0.25f, 0.5f},
            {0, 0});
  auto& bias = AddTensor(tflite::TensorType_INT32, Bytes<int32_t>({4, -4}),
                         {0.125f, 0.25f}, {0, 0});
  AddTensor(tflite::TensorType_INT8);
  auto& op = AddOp(tflite::BuiltinOperator_FULLY_CONNECTED, 0, 3);
  op.inputs = {0, 1, 2};
  model_.subgraphs.push_back(std::make_unique<tflite::SubGraphT>(Graph()));
  auto result = ConvertQuantToFloat(model_);
  ASSERT_TRUE(result);
  EXPECT_EQ(result->tensors_dequantized, 8);
  EXPECT_EQ(result->constants_dequantized, 4);
  EXPECT_EQ(model_.buffers[bias.buffer]->data, Bytes<float>({0.5f, -1}));
  EXPECT_EQ(model_.subgraphs[1]->tensors[2]->type, tflite::TensorType_FLOAT32);
  EXPECT_EQ(tflite::GetBuiltinCode(model_.operator_codes[0].get()),
            tflite::BuiltinOperator_FULLY_CONNECTED);
}

TEST_F(ConvertQuantToFloatTest,
       SharedOriginalBufferAndMetadataRemainUntouched) {
  auto& quant = AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({2, -4}));
  auto& raw = AddTensor(tflite::TensorType_INT8, {}, {});
  raw.buffer = quant.buffer;
  auto metadata = std::make_unique<tflite::MetadataT>();
  metadata->name = "original";
  metadata->buffer = quant.buffer;
  model_.metadata.push_back(std::move(metadata));
  ASSERT_TRUE(ConvertQuantToFloat(model_));
  EXPECT_NE(quant.buffer, raw.buffer);
  EXPECT_EQ(model_.buffers[quant.buffer]->data, Bytes<float>({1, -2}));
  EXPECT_EQ(model_.buffers[raw.buffer]->data, Bytes<int8_t>({2, -4}));
  EXPECT_EQ(model_.metadata[0]->buffer, raw.buffer);
}

TEST_F(ConvertQuantToFloatTest,
       InvalidEncodingsAndConstantsLeaveTheWholeModelIntact) {
  AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({2, -4}));
  AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({2, -4}));
  const auto original = model_;
  for (int error = 0; error < 12; ++error) {
    model_ = original;
    auto& tensor = *Graph().tensors[1];
    auto& q = *tensor.quantization;
    switch (error) {
      case 0:
        q.scale = {0};
        break;
      case 1:
        q.scale = {std::numeric_limits<float>::quiet_NaN()};
        break;
      case 2:
        q.zero_point = {128};
        break;
      case 3:
        q.zero_point = {0, 0};
        break;
      case 4:
        q.scale = {1, 2, 3};
        q.zero_point.clear();
        break;
      case 5:
        q.scale = {1, 2};
        q.zero_point.clear();
        q.quantized_dimension = 1;
        break;
      case 6:
        tensor.type = tflite::TensorType_INT64;
        break;
      case 7:
        tensor.sparsity = std::make_unique<tflite::SparsityParametersT>();
        break;
      case 8:
        tensor.external_buffer = 1;
        break;
      case 9:
        model_.buffers[tensor.buffer]->data = {1};
        break;
      case 10:
        q.scale.clear();
        break;
      case 11:
        q.details.Set(tflite::BlockwiseQuantizationT());
        break;
    }
    const auto before = ModelBytes();
    EXPECT_FALSE(ConvertQuantToFloat(model_)) << error;
    EXPECT_EQ(ModelBytes(), before) << error;
  }
}

TEST_F(ConvertQuantToFloatTest, ConstantFloatOverflowLeavesModelIntact) {
  AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({127, -128}),
            {std::numeric_limits<float>::max()});
  const auto before = ModelBytes();
  EXPECT_FALSE(ConvertQuantToFloat(model_));
  EXPECT_EQ(ModelBytes(), before);
}

TEST_F(ConvertQuantToFloatTest,
       NullBufferFailsBeforeCommittingPreparedConstants) {
  auto& first = AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({2, -4}));
  auto& second = AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({2, -4}));
  const auto original_buffer = first.buffer;
  model_.buffers[second.buffer].reset();
  EXPECT_FALSE(ConvertQuantToFloat(model_));
  EXPECT_EQ(first.type, tflite::TensorType_INT8);
  EXPECT_EQ(first.buffer, original_buffer);
  EXPECT_EQ(model_.buffers[first.buffer]->data, Bytes<int8_t>({2, -4}));
  ASSERT_TRUE(first.quantization);
  EXPECT_EQ(first.quantization->scale, std::vector<float>({0.5f}));
}

TEST_F(ConvertQuantToFloatTest,
       InvalidQdqFailsBeforeCommittingPreparedConstants) {
  AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({2, -4}));
  AddTensor(tflite::TensorType_INT8, {}, {});
  AddOp(tflite::BuiltinOperator_QUANTIZE, 0, 1);
  const auto original = model_;
  for (int error = 0; error < 4; ++error) {
    model_ = original;
    auto& op = *Graph().operators[0];
    if (error == 1) {
      op.inputs = {-1};
    } else if (error == 2) {
      op.outputs = {999};
    } else if (error == 3) {
      op.opcode_index = 999;
    }
    const auto before = ModelBytes();
    EXPECT_FALSE(ConvertQuantToFloat(model_));
    EXPECT_EQ(ModelBytes(), before);
  }
}

TEST_F(ConvertQuantToFloatTest,
       FileConversionMaterializesBuffersAndPublishesInPlace) {
  auto& tensor = AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({2, -4}));
  auto& buffer = *model_.buffers[tensor.buffer];
  const auto data = buffer.data;
  buffer.data.clear();
  buffer.offset = 4096;
  buffer.size = data.size();
  const auto directory = std::filesystem::path(testing::TempDir()) /
                         "convert_quant_to_float_file_test";
  std::filesystem::create_directories(directory);
  const auto path = (directory / "model.tflite").string();
  auto bytes = ModelBytes();
  bytes.resize(buffer.offset);
  bytes.append(reinterpret_cast<const char*>(data.data()), data.size());
  std::ofstream(path, std::ios::binary).write(bytes.data(), bytes.size());
  auto result = ConvertQuantToFloatFile(path, path);
  ASSERT_TRUE(result) << result.Error().Message();
  auto loaded = internal::FlatbufferWrapper::CreateFromTflFile(path);
  ASSERT_TRUE(loaded);
  const auto updated = (*loaded)->Unpack();
  const auto& output = *updated->subgraphs[0]->tensors[0];
  EXPECT_EQ(output.type, tflite::TensorType_FLOAT32);
  EXPECT_EQ(updated->buffers[output.buffer]->data, Bytes<float>({1, -2}));
  EXPECT_EQ(updated->buffers[tensor.buffer]->offset, 0);
  const auto before = ReadFile(path);
  EXPECT_FALSE(ConvertQuantToFloatFile("", path));
  EXPECT_FALSE(ConvertQuantToFloatFile(path, ""));
  EXPECT_FALSE(ConvertQuantToFloatFile(path, directory.string()));
  EXPECT_EQ(ReadFile(path), before);
  EXPECT_EQ(std::distance(std::filesystem::directory_iterator(directory),
                          std::filesystem::directory_iterator()),
            1);
  std::filesystem::remove_all(directory);
}

TEST_F(ConvertQuantToFloatTest,
       FailedFloatConversionPreservesInputAndOutputFiles) {
  AddTensor(tflite::TensorType_INT8, Bytes<int8_t>({2, -4}), {0});
  const auto directory = std::filesystem::path(testing::TempDir()) /
                         "convert_quant_to_float_failure_test";
  std::filesystem::create_directories(directory);
  const auto input = (directory / "input.tflite").string();
  const auto output = (directory / "output.tflite").string();
  const auto bytes = ModelBytes();
  std::ofstream(input, std::ios::binary).write(bytes.data(), bytes.size());
  std::ofstream(output) << "existing output";
  EXPECT_FALSE(ConvertQuantToFloatFile(input, input));
  EXPECT_FALSE(ConvertQuantToFloatFile(input, output));
  EXPECT_EQ(ReadFile(input), bytes);
  EXPECT_EQ(ReadFile(output), "existing output");
  std::filesystem::remove_all(directory);
}

}  // namespace
}  // namespace litert::tools
