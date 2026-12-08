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

#include "litert/tools/apply_quant_overrides.h"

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

TEST(QuantOverrideParserTest, V2TypesAndDefaultZeroPoint) {
  auto result = ParseQuantOverrides(R"({"version":"2.0.0","encodings":[
    {"name":"a","output_dtype":"int8","y_scale":0.1},
    {"name":"b","output_dtype":"uint8","y_scale":0.2,"y_zero_point":128},
    {"name":"c","output_dtype":"int16","y_scale":0.3},
    {"name":"d","output_dtype":"uint16","y_scale":0.4,"y_zero_point":32768},
    {"name":"e","output_dtype":"int32","y_scale":0.5}]})");
  ASSERT_TRUE(result);
  ASSERT_EQ(result->size(), 5);
  EXPECT_EQ(result->at("a").data_type, tflite::TensorType_INT8);
  EXPECT_EQ(result->at("a").zero_point, 0);
  EXPECT_EQ(result->at("b").zero_point, 128);
  EXPECT_EQ(result->at("c").data_type, tflite::TensorType_INT16);
  EXPECT_EQ(result->at("d").data_type, tflite::TensorType_UINT16);
  EXPECT_EQ(result->at("e").data_type, tflite::TensorType_INT32);
}

TEST(QuantOverrideParserTest, AimetOffsetMinMaxAndFirstEncoding) {
  auto result = ParseQuantOverrides(R"({"activation_encodings":{
    "a":[{"scale":0.1,"offset":-128},{"scale":0.2,"offset":0}],
    "b":[{"min":-1,"max":1,"bitwidth":16,"is_symmetric":"True"}]},
    "param_encodings":{"c":[{"min":-1,"max":1}]}})");
  ASSERT_TRUE(result);
  EXPECT_FLOAT_EQ(result->at("a").scale, 0.1);
  EXPECT_EQ(result->at("a").zero_point, 128);
  EXPECT_EQ(result->at("b").data_type, tflite::TensorType_INT16);
  EXPECT_FLOAT_EQ(result->at("b").scale, 1.0f / 32767);
  EXPECT_EQ(result->at("c").zero_point, 127);
}

TEST(QuantOverrideParserTest, RejectsMalformedEncodings) {
  for (
      const std::string& json :
      {"{", "{}", "[]", R"({"version":"2.0.0","encodings":[{"name":"a"}]})",
       R"({"version":"2.0.0","encodings":[{"name":"a","output_dtype":"int8","y_scale":0}]})",
       R"({"version":"2.0.0","encodings":[{"name":"a","output_dtype":"int8","y_scale":1,"y_zero_point":128}]})",
       R"({"activation_encodings":{"a":[{"scale":1,"offset":-0.5}]}})"}) {
    EXPECT_FALSE(ParseQuantOverrides(json)) << json;
  }
}

class QuantOverrideTest : public testing::Test {
 protected:
  void SetUp() override {
    model_.version = 3;
    model_.buffers.push_back(std::make_unique<tflite::BufferT>());
    model_.subgraphs.push_back(std::make_unique<tflite::SubGraphT>());
    AddTensor("activation", {});
    AddTensor("weight", {1.0f, -2.0f});
    AddTensor("bias", {0.5f, -1.0f});
    AddTensor("output", {});
    auto code = std::make_unique<tflite::OperatorCodeT>();
    code->builtin_code = tflite::BuiltinOperator_FULLY_CONNECTED;
    code->version = 1;
    model_.operator_codes.push_back(std::move(code));
    auto op = std::make_unique<tflite::OperatorT>();
    op->inputs = {0, 1, 2};
    op->outputs = {3};
    tflite::FullyConnectedOptionsT options;
    options.keep_num_dims = true;
    op->builtin_options.Set(options);
    Graph().operators.push_back(std::move(op));
    Graph().inputs = {0};
    Graph().outputs = {3};
  }

  tflite::SubGraphT& Graph() { return *model_.subgraphs[0]; }
  tflite::TensorT& Tensor(size_t index) { return *Graph().tensors[index]; }

  void AddTensor(const std::string& name, const std::vector<float>& values) {
    auto tensor = std::make_unique<tflite::TensorT>();
    tensor->name = name;
    tensor->type = tflite::TensorType_FLOAT32;
    tensor->shape = {2};
    tensor->has_rank = true;
    if (!values.empty()) {
      auto buffer = std::make_unique<tflite::BufferT>();
      buffer->data = Bytes(values);
      tensor->buffer = model_.buffers.size();
      model_.buffers.push_back(std::move(buffer));
    }
    Graph().tensors.push_back(std::move(tensor));
  }

  QuantEncodingMap Encodings() {
    return {{"activation", {0.5f, 0, tflite::TensorType_INT8}},
            {"weight", {0.25f, 0, tflite::TensorType_INT8}}};
  }

  std::vector<uint8_t> ModelBytes() {
    auto bytes = internal::SerializeFlatbuffer(model_);
    return {bytes.Data(), bytes.Data() + bytes.Size()};
  }

  tflite::ModelT model_;
};

TEST_F(QuantOverrideTest, QuantizesWeightAndDerivesBiasWithoutChangingOps) {
  auto result = ApplyQuantOverrides(model_, Encodings());
  ASSERT_TRUE(result) << result.Error().Message();
  EXPECT_EQ(result->tensors_updated, 2);
  EXPECT_EQ(result->constants_quantized, 1);
  EXPECT_EQ(result->biases_quantized, 1);
  EXPECT_EQ(model_.buffers[Tensor(1).buffer]->data, Bytes<int8_t>({4, -8}));
  EXPECT_EQ(model_.buffers[Tensor(2).buffer]->data, Bytes<int32_t>({4, -8}));
  EXPECT_FLOAT_EQ(Tensor(2).quantization->scale[0], 0.125);
  EXPECT_EQ(Tensor(2).quantization->zero_point, std::vector<int64_t>({0}));
  EXPECT_EQ(Tensor(2).type, tflite::TensorType_INT32);
  EXPECT_EQ(Graph().operators.size(), 1);
  EXPECT_TRUE(Graph()
                  .operators[0]
                  ->builtin_options.AsFullyConnectedOptions()
                  ->keep_num_dims);
  EXPECT_EQ(model_.operator_codes[0]->version, 1);
}

TEST_F(QuantOverrideTest, ExplicitBiasEncodingTakesPrecedence) {
  auto encodings = Encodings();
  encodings.emplace("bias", QuantEncoding{0.25f, 3, tflite::TensorType_INT16});
  auto result = ApplyQuantOverrides(model_, encodings);
  ASSERT_TRUE(result);
  EXPECT_EQ(result->biases_quantized, 0);
  EXPECT_EQ(Tensor(2).type, tflite::TensorType_INT16);
  EXPECT_EQ(model_.buffers[Tensor(2).buffer]->data, Bytes<int16_t>({5, -1}));
}

TEST_F(QuantOverrideTest, DerivesPerChannelBiasUsingExistingWeightEncoding) {
  Tensor(1).type = tflite::TensorType_INT8;
  Tensor(1).quantization = std::make_unique<tflite::QuantizationParametersT>();
  Tensor(1).quantization->scale = {0.25f, 0.5f};
  Tensor(1).quantization->zero_point = {0, 0};
  model_.buffers[Tensor(1).buffer]->data = Bytes<int8_t>({4, -4});
  auto result = ApplyQuantOverrides(
      model_, {{"activation", {0.5f, 0, tflite::TensorType_INT8}}});
  ASSERT_TRUE(result);
  EXPECT_EQ(Tensor(2).quantization->scale, std::vector<float>({0.125f, 0.25f}));
  EXPECT_EQ(Tensor(2).quantization->quantized_dimension, 0);
  EXPECT_EQ(model_.buffers[Tensor(2).buffer]->data, Bytes<int32_t>({4, -4}));
}

TEST_F(QuantOverrideTest, HandlesAllFourBiasOperatorsAndOptionalBias) {
  for (auto code : {tflite::BuiltinOperator_CONV_2D,
                    tflite::BuiltinOperator_DEPTHWISE_CONV_2D,
                    tflite::BuiltinOperator_FULLY_CONNECTED,
                    tflite::BuiltinOperator_TRANSPOSE_CONV}) {
    auto model = tflite::ModelT(model_);
    model.operator_codes[0]->builtin_code = code;
    if (code == tflite::BuiltinOperator_TRANSPOSE_CONV) {
      model.subgraphs[0]->operators[0]->inputs = {3, 1, 0, 2};
    }
    auto result = ApplyQuantOverrides(model, Encodings());
    ASSERT_TRUE(result);
    EXPECT_EQ(result->biases_quantized, 1);
    model.subgraphs[0]->operators[0]->inputs.back() = -1;
    EXPECT_TRUE(ApplyQuantOverrides(
        model, {{"output", {1.0f, 0, tflite::TensorType_INT8}}}));
  }
}

TEST_F(QuantOverrideTest, DerivesBiasForLegacyBuiltinCode) {
  model_.operator_codes[0]->builtin_code = tflite::BuiltinOperator_ADD;
  model_.operator_codes[0]->deprecated_builtin_code =
      tflite::BuiltinOperator_FULLY_CONNECTED;
  auto result = ApplyQuantOverrides(model_, Encodings());
  ASSERT_TRUE(result);
  EXPECT_EQ(result->biases_quantized, 1);
  EXPECT_EQ(model_.buffers[Tensor(2).buffer]->data, Bytes<int32_t>({4, -8}));
}

TEST_F(QuantOverrideTest, QuantizesSharedBiasOnceForMatchingScales) {
  Graph().operators.push_back(
      std::make_unique<tflite::OperatorT>(*Graph().operators[0]));
  const auto buffer_count = model_.buffers.size();
  auto result = ApplyQuantOverrides(model_, Encodings());
  ASSERT_TRUE(result);
  EXPECT_EQ(result->biases_quantized, 1);
  EXPECT_EQ(model_.buffers.size(), buffer_count + 2);
  EXPECT_EQ(model_.buffers[Tensor(2).buffer]->data, Bytes<int32_t>({4, -8}));
}

TEST_F(QuantOverrideTest, LeavesSharedOriginalBufferUntouched) {
  AddTensor("untouched", {});
  const auto original = Tensor(1).buffer;
  Tensor(4).buffer = original;
  const auto bytes = model_.buffers[original]->data;
  ASSERT_TRUE(ApplyQuantOverrides(model_, Encodings()));
  EXPECT_EQ(Tensor(4).buffer, original);
  EXPECT_EQ(model_.buffers[original]->data, bytes);
  EXPECT_NE(Tensor(1).buffer, original);
}

TEST_F(QuantOverrideTest, FailureBeforeCommitLeavesWholeModelUnchanged) {
  Tensor(2).shape = {3};
  const auto before = ModelBytes();
  EXPECT_FALSE(ApplyQuantOverrides(model_, Encodings()));
  EXPECT_EQ(ModelBytes(), before);
}

TEST_F(QuantOverrideTest, RejectsNonFiniteConstantAndInvalidScale) {
  model_.buffers[Tensor(1).buffer]->data =
      Bytes<float>({1, std::numeric_limits<float>::quiet_NaN()});
  const auto before = ModelBytes();
  EXPECT_FALSE(ApplyQuantOverrides(model_, Encodings()));
  EXPECT_EQ(ModelBytes(), before);
  EXPECT_FALSE(ApplyQuantOverrides(
      model_, {{"activation", {0, 0, tflite::TensorType_INT8}}}));
}

TEST_F(QuantOverrideTest, DoesNotEnforceTfliteKernelEncodingRules) {
  model_.operator_codes[0]->builtin_code =
      tflite::BuiltinOperator_CONCATENATION;
  Graph().operators[0]->inputs = {0, 1};
  auto encodings = Encodings();
  encodings.emplace("output",
                    QuantEncoding{0.125f, 4, tflite::TensorType_INT8});
  ASSERT_TRUE(ApplyQuantOverrides(model_, encodings));
  auto bytes = internal::SerializeFlatbuffer(model_);
  EXPECT_TRUE(internal::VerifyFlatbuffer(bytes.Span()));
  EXPECT_NE(Tensor(0).quantization->scale, Tensor(3).quantization->scale);
}

TEST_F(QuantOverrideTest, IntegerConstantsKeepBytesAndRejectDtypeChanges) {
  Tensor(1).type = tflite::TensorType_INT8;
  model_.buffers[Tensor(1).buffer]->data = Bytes<int8_t>({4, -8});
  const auto before = model_.buffers[Tensor(1).buffer]->data;
  ASSERT_TRUE(ApplyQuantOverrides(
      model_, {{"weight", {0.5f, 0, tflite::TensorType_INT8}}}));
  EXPECT_EQ(model_.buffers[Tensor(1).buffer]->data, before);
  EXPECT_FALSE(ApplyQuantOverrides(
      model_, {{"weight", {0.5f, 0, tflite::TensorType_INT16}}}));
}

TEST_F(QuantOverrideTest, FullIntegerRangeAndInt32Saturation) {
  model_.buffers[Tensor(1).buffer]->data = Bytes<float>({-1000, 1000});
  ASSERT_TRUE(ApplyQuantOverrides(
      model_, {{"weight", {1, 0, tflite::TensorType_INT8}}}));
  EXPECT_EQ(model_.buffers[Tensor(1).buffer]->data, Bytes<int8_t>({-128, 127}));
  AddTensor("wide", {-1e30f, 1e30f});
  ASSERT_TRUE(ApplyQuantOverrides(
      model_, {{"wide", {1, 0, tflite::TensorType_INT32}}}));
  EXPECT_EQ(model_.buffers[Tensor(4).buffer]->data,
            Bytes<int32_t>({std::numeric_limits<int32_t>::min(),
                            std::numeric_limits<int32_t>::max()}));
}

TEST_F(QuantOverrideTest, QuantizesUnsignedAnd16BitConstants) {
  for (auto type : {tflite::TensorType_UINT8, tflite::TensorType_INT16,
                    tflite::TensorType_UINT16}) {
    auto model = tflite::ModelT(model_);
    const int64_t zero_point = type == tflite::TensorType_UINT8    ? 128
                               : type == tflite::TensorType_UINT16 ? 32768
                                                                   : 0;
    ASSERT_TRUE(
        ApplyQuantOverrides(model, {{"weight", {0.25f, zero_point, type}}}));
    const auto& weight = *model.subgraphs[0]->tensors[1];
    const auto& data = model.buffers[weight.buffer]->data;
    if (type == tflite::TensorType_UINT8) {
      EXPECT_EQ(data, Bytes<uint8_t>({132, 120}));
    } else if (type == tflite::TensorType_UINT16) {
      EXPECT_EQ(data, Bytes<uint16_t>({32772, 32760}));
    } else {
      EXPECT_EQ(data, Bytes<int16_t>({4, -8}));
    }
  }
}

TEST_F(QuantOverrideTest, SkipsBiasWithoutActivationOrWeightEncoding) {
  for (const std::string& name : {"activation", "weight"}) {
    auto model = tflite::ModelT(model_);
    auto result = ApplyQuantOverrides(
        model, {{name, {0.25f, 0, tflite::TensorType_INT8}}});
    ASSERT_TRUE(result);
    EXPECT_EQ(result->biases_quantized, 0);
    EXPECT_EQ(model.subgraphs[0]->tensors[2]->type, tflite::TensorType_FLOAT32);
  }
}

TEST_F(QuantOverrideTest, RejectsSharedBiasWithConflictingDerivedScales) {
  AddTensor("second_activation", {});
  auto op = std::make_unique<tflite::OperatorT>(*Graph().operators[0]);
  op->inputs[0] = 4;
  Graph().operators.push_back(std::move(op));
  auto encodings = Encodings();
  encodings.emplace("second_activation",
                    QuantEncoding{0.25f, 0, tflite::TensorType_INT8});
  const auto before = ModelBytes();
  EXPECT_FALSE(ApplyQuantOverrides(model_, encodings));
  EXPECT_EQ(ModelBytes(), before);
}

TEST_F(QuantOverrideTest,
       FileRoundTripPreservesSignaturesMetadataAndFailedOutput) {
  const auto directory =
      std::filesystem::path(testing::TempDir()) / "quant_override_test";
  std::filesystem::create_directories(directory);
  const auto input = (directory / "input.tflite").string();
  const auto output = (directory / "output.tflite").string();
  const auto encodings = (directory / "encodings.json").string();
  auto signature = std::make_unique<tflite::SignatureDefT>();
  signature->signature_key = "serve";
  auto name = std::make_unique<tflite::TensorMapT>();
  name->name = "x";
  name->tensor_index = 0;
  signature->inputs.push_back(std::move(name));
  model_.signature_defs.push_back(std::move(signature));
  auto metadata = std::make_unique<tflite::MetadataT>();
  metadata->name = "test_metadata";
  metadata->buffer = Tensor(1).buffer;
  model_.metadata.push_back(std::move(metadata));
  const auto original = ModelBytes();
  std::ofstream(input, std::ios::binary)
      .write(reinterpret_cast<const char*>(original.data()), original.size());
  std::ofstream(encodings)
      << R"({"version":"2.0.0","encodings":[{"name":"activation","output_dtype":"int8","y_scale":0.5},{"name":"weight","output_dtype":"int8","y_scale":0.25}]})";
  ASSERT_TRUE(ApplyQuantOverridesToFile(input, encodings, output));
  auto loaded = internal::FlatbufferWrapper::CreateFromTflFile(output);
  ASSERT_TRUE(loaded);
  const auto updated = (*loaded)->Unpack();
  EXPECT_EQ(updated->signature_defs[0]->signature_key, "serve");
  EXPECT_EQ(updated->signature_defs[0]->inputs[0]->tensor_index, 0);
  EXPECT_EQ(updated->metadata[0]->name, "test_metadata");
  EXPECT_EQ(updated->buffers[updated->metadata[0]->buffer]->data,
            Bytes<float>({1, -2}));
  EXPECT_EQ(updated->subgraphs[0]->tensors[2]->type, tflite::TensorType_INT32);
  std::ifstream output_file(output, std::ios::binary);
  const std::string before((std::istreambuf_iterator<char>(output_file)), {});
  std::ofstream(encodings) << "{";
  EXPECT_FALSE(ApplyQuantOverridesToFile(input, encodings, output));
  EXPECT_FALSE(ApplyQuantOverridesToFile(input, directory.string(), output));
  EXPECT_FALSE(ApplyQuantOverridesToFile(
      input, (directory / "missing.json").string(), output));
  std::ofstream(encodings, std::ios::trunc);
  EXPECT_FALSE(ApplyQuantOverridesToFile(input, encodings, output));
  std::ifstream after_file(output, std::ios::binary);
  EXPECT_EQ(std::string((std::istreambuf_iterator<char>(after_file)), {}),
            before);
  std::filesystem::remove_all(directory);
}

TEST_F(QuantOverrideTest, MaterializesAppendedBuffersAndAllowsInPlaceOutput) {
  const auto root = std::filesystem::path(testing::TempDir()) /
                    "quant_override_appended_test";
  const auto directory = root / "models";
  std::filesystem::create_directories(directory);
  const auto path = (directory / "input.tflite").string();
  const auto encodings = (directory / "encodings.json").string();
  auto& buffer = *model_.buffers[Tensor(1).buffer];
  const auto original_data = buffer.data;
  buffer.data.clear();
  buffer.offset = 4096;
  buffer.size = original_data.size();
  const std::vector<uint8_t> custom_options{7, 8, 9};
  auto code = std::make_unique<tflite::OperatorCodeT>();
  code->builtin_code = tflite::BuiltinOperator_CUSTOM;
  code->custom_code = "TEST_CUSTOM";
  model_.operator_codes.push_back(std::move(code));
  auto op = std::make_unique<tflite::OperatorT>();
  op->opcode_index = 1;
  op->inputs = {0};
  op->outputs = {3};
  op->large_custom_options_offset = 8192;
  op->large_custom_options_size = custom_options.size();
  Graph().operators.push_back(std::move(op));
  auto bytes = ModelBytes();
  ASSERT_LT(bytes.size(), buffer.offset);
  bytes.resize(buffer.offset);
  bytes.insert(bytes.end(), original_data.begin(), original_data.end());
  bytes.resize(8192);
  bytes.insert(bytes.end(), custom_options.begin(), custom_options.end());
  std::ofstream(path, std::ios::binary)
      .write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  std::ofstream(encodings)
      << R"({"version":"2.0.0","encodings":[{"name":"weight","output_dtype":"int8","y_scale":0.25}]})";
  ASSERT_TRUE(ApplyQuantOverridesToFile(path, encodings, path));
  auto loaded = internal::FlatbufferWrapper::CreateFromTflFile(path);
  ASSERT_TRUE(loaded);
  auto updated = (*loaded)->Unpack();
  const auto& weight = *updated->subgraphs[0]->tensors[1];
  EXPECT_EQ(updated->buffers[weight.buffer]->data, Bytes<int8_t>({4, -8}));
  for (const auto& updated_buffer : updated->buffers) {
    EXPECT_EQ(updated_buffer->offset, 0);
  }
  EXPECT_EQ(updated->subgraphs[0]->operators[1]->custom_options,
            custom_options);
  EXPECT_EQ(updated->subgraphs[0]->operators[1]->large_custom_options_offset,
            0);
  EXPECT_EQ(updated->subgraphs[0]->operators[1]->large_custom_options_size, 0);
  // A rename to a directory fails after processing; neither the input nor the
  // temporary output should be damaged or left behind.
  EXPECT_FALSE(ApplyQuantOverridesToFile(path, encodings, directory.string()));
  EXPECT_EQ(std::distance(std::filesystem::directory_iterator(root),
                          std::filesystem::directory_iterator()),
            1);
  EXPECT_TRUE(std::filesystem::exists(path));
  // Either kind of out-of-file offset fails without replacing the input.
  for (bool invalid_buffer : {true, false}) {
    auto broken = tflite::ModelT(model_);
    if (!invalid_buffer) {
      broken.buffers[Tensor(1).buffer]->data = original_data;
      broken.buffers[Tensor(1).buffer]->offset = 0;
      broken.buffers[Tensor(1).buffer]->size = 0;
    }
    auto invalid_bytes = internal::SerializeFlatbuffer(broken);
    std::ofstream(path, std::ios::binary)
        .write(invalid_bytes.StrData(), invalid_bytes.Size());
    EXPECT_FALSE(ApplyQuantOverridesToFile(path, encodings, path));
    std::ifstream unchanged(path, std::ios::binary);
    EXPECT_EQ(std::string((std::istreambuf_iterator<char>(unchanged)), {}),
              invalid_bytes.StrView());
  }
  std::filesystem::remove_all(root);
}

TEST_F(QuantOverrideTest, ModelReadErrorsPreserveExistingOutput) {
  const auto directory = std::filesystem::path(testing::TempDir()) /
                         "quant_override_read_error_test";
  std::filesystem::create_directories(directory);
  const auto input = (directory / "input.tflite").string();
  const auto output = (directory / "output.tflite").string();
  const auto encodings = (directory / "encodings.json").string();
  std::ofstream(encodings)
      << R"({"version":"2.0.0","encodings":[{"name":"weight","output_dtype":"int8","y_scale":0.25}]})";
  std::ofstream(output) << "existing output";
  EXPECT_FALSE(ApplyQuantOverridesToFile(input, encodings, output));
  std::ofstream(input) << "invalid model";
  EXPECT_FALSE(ApplyQuantOverridesToFile(input, encodings, output));
  std::ofstream(input, std::ios::trunc);
  EXPECT_FALSE(ApplyQuantOverridesToFile(input, encodings, output));
  EXPECT_FALSE(
      ApplyQuantOverridesToFile(directory.string(), encodings, output));
  std::ifstream output_file(output);
  EXPECT_EQ(std::string((std::istreambuf_iterator<char>(output_file)), {}),
            "existing output");
  output_file.close();
  EXPECT_EQ(std::distance(std::filesystem::directory_iterator(directory),
                          std::filesystem::directory_iterator()),
            3);
  std::filesystem::remove_all(directory);
}

}  // namespace
}  // namespace litert::tools
