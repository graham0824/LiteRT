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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <system_error>
#include <utility>
#include <vector>

#include "litert/cc/litert_macros.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "nlohmann/json.hpp"  // from @com_github_nlohmann_json
#include "tflite/schema/schema_utils.h"

namespace litert::tools {
namespace {

Error Invalid(std::string message) {
  return Error(Status::kErrorInvalidArgument, std::move(message));
}

Expected<std::pair<double, double>> QuantRange(tflite::TensorType type) {
  switch (type) {
    case tflite::TensorType_INT8:
      return std::make_pair(-128.0, 127.0);
    case tflite::TensorType_UINT8:
      return std::make_pair(0.0, 255.0);
    case tflite::TensorType_INT16:
      return std::make_pair(-32768.0, 32767.0);
    case tflite::TensorType_UINT16:
      return std::make_pair(0.0, 65535.0);
    case tflite::TensorType_INT32:
      return std::make_pair(-2147483648.0, 2147483647.0);
    default:
      return Invalid("Unsupported quantized tensor type");
  }
}

Expected<void> ValidateEncoding(const QuantEncoding& encoding) {
  LITERT_ASSIGN_OR_RETURN(auto range, QuantRange(encoding.data_type));
  if (!std::isfinite(encoding.scale) || encoding.scale <= 0 ||
      encoding.zero_point < range.first || encoding.zero_point > range.second) {
    return Invalid(
        "Scale must be finite and positive; zero point must fit dtype");
  }
  return {};
}

Expected<int64_t> ParseZeroPoint(double value) {
  if (!std::isfinite(value) || value != std::round(value) ||
      value < -2147483648.0 || value > 2147483647.0) {
    return Invalid("Zero point must be an int32 value");
  }
  return static_cast<int64_t>(value);
}

tflite::QuantizationParametersT MakeQuantization(
    std::vector<float> scales, std::vector<int64_t> zero_points) {
  tflite::QuantizationParametersT quantization;
  quantization.scale = std::move(scales);
  quantization.zero_point = std::move(zero_points);
  return quantization;
}

Expected<std::vector<float>> ReadFloats(const tflite::ModelT& model,
                                        const tflite::TensorT& tensor) {
  if (tensor.external_buffer || tensor.buffer >= model.buffers.size() ||
      !model.buffers[tensor.buffer] || model.buffers[tensor.buffer]->offset) {
    return Invalid("Unresolved constant buffer for tensor '" + tensor.name +
                   "'");
  }
  const auto& bytes = model.buffers[tensor.buffer]->data;
  size_t count = 1;
  for (int32_t dim : tensor.shape) {
    if (dim < 0 || (dim != 0 && count > std::numeric_limits<size_t>::max() /
                                            static_cast<size_t>(dim))) {
      return Invalid("Invalid constant shape for tensor '" + tensor.name + "'");
    }
    count *= dim;
  }
  if (count > std::numeric_limits<size_t>::max() / sizeof(float) ||
      bytes.size() != count * sizeof(float)) {
    return Invalid("Constant buffer size does not match tensor '" +
                   tensor.name + "'");
  }
  std::vector<float> values(count);
  if (!bytes.empty()) {
    std::memcpy(values.data(), bytes.data(), bytes.size());
  }
  if (std::any_of(values.begin(), values.end(),
                  [](float value) { return !std::isfinite(value); })) {
    return Invalid("Non-finite constant in tensor '" + tensor.name + "'");
  }
  return values;
}

// Preserve the importer's rounding and full integer range, including INT8 -128.
// General TFLite weight quantizers recompute scales or use symmetric ranges.
template <typename T>
std::vector<uint8_t> QuantizeFloats(const std::vector<float>& values,
                                    const std::vector<float>& scales,
                                    int64_t zero_point) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  const float low = static_cast<float>(std::numeric_limits<T>::min());
  const float high = static_cast<float>(std::numeric_limits<T>::max());
  for (size_t i = 0; i < values.size(); ++i) {
    const float scale = scales.size() == 1 ? scales[0] : scales[i];
    const float value =
        std::round(values[i] / scale + static_cast<float>(zero_point));
    // float(INT32_MAX) rounds up to 2^31; compare before casting.
    const T quantized = value >= high ? std::numeric_limits<T>::max()
                                      : static_cast<T>(std::max(value, low));
    std::memcpy(bytes.data() + i * sizeof(T), &quantized, sizeof(T));
  }
  return bytes;
}

Expected<std::vector<uint8_t>> QuantizeConstant(
    const tflite::ModelT& model, const tflite::TensorT& tensor,
    tflite::TensorType type, const std::vector<float>& scales,
    int64_t zero_point) {
  LITERT_ASSIGN_OR_RETURN(auto values, ReadFloats(model, tensor));
  switch (type) {
    case tflite::TensorType_INT8:
      return QuantizeFloats<int8_t>(values, scales, zero_point);
    case tflite::TensorType_UINT8:
      return QuantizeFloats<uint8_t>(values, scales, zero_point);
    case tflite::TensorType_INT16:
      return QuantizeFloats<int16_t>(values, scales, zero_point);
    case tflite::TensorType_UINT16:
      return QuantizeFloats<uint16_t>(values, scales, zero_point);
    case tflite::TensorType_INT32:
      return QuantizeFloats<int32_t>(values, scales, zero_point);
    default:
      return Invalid("Unsupported constant quantization type");
  }
}

struct TensorUpdate {
  tflite::TensorType type;
  tflite::QuantizationParametersT quantization;
  std::optional<std::vector<uint8_t>> data;
};
using TensorUpdates = absl::flat_hash_map<tflite::TensorT*, TensorUpdate>;

const tflite::QuantizationParametersT* FinalQuantization(
    tflite::TensorT* tensor, const TensorUpdates& updates) {
  auto it = updates.find(tensor);
  return it == updates.end() ? tensor->quantization.get()
                             : &it->second.quantization;
}

Expected<bool> HasConstant(const tflite::ModelT& model,
                           const tflite::TensorT& tensor) {
  if (tensor.buffer >= model.buffers.size() || !model.buffers[tensor.buffer]) {
    return Invalid("Invalid buffer index for tensor '" + tensor.name + "'");
  }
  return !tensor.is_variable && (tensor.external_buffer != 0 ||
                                 !model.buffers[tensor.buffer]->data.empty() ||
                                 model.buffers[tensor.buffer]->offset != 0);
}

Expected<void> PrepareBiases(tflite::ModelT& model,
                             const QuantEncodingMap& encodings,
                             TensorUpdates& updates,
                             QuantOverrideStats& stats) {
  for (const auto& graph : model.subgraphs) {
    for (const auto& op : graph->operators) {
      if (!op || op->opcode_index >= model.operator_codes.size() ||
          !model.operator_codes[op->opcode_index]) {
        return Invalid("Invalid operator code index");
      }
      size_t activation_index = 0;
      size_t bias_index = 2;
      switch (tflite::GetBuiltinCode(
          model.operator_codes[op->opcode_index].get())) {
        case tflite::BuiltinOperator_CONV_2D:
        case tflite::BuiltinOperator_DEPTHWISE_CONV_2D:
        case tflite::BuiltinOperator_FULLY_CONNECTED:
          break;
        case tflite::BuiltinOperator_TRANSPOSE_CONV:
          activation_index = 2;
          bias_index = 3;
          break;
        default:
          continue;
      }
      if (op->inputs.size() <= bias_index || op->inputs[bias_index] == -1) {
        continue;
      }
      for (size_t index : {activation_index, size_t{1}, bias_index}) {
        if (op->inputs[index] < 0 ||
            static_cast<size_t>(op->inputs[index]) >= graph->tensors.size()) {
          return Invalid("Invalid input index in bias operator");
        }
      }
      auto* activation = graph->tensors[op->inputs[activation_index]].get();
      auto* weight = graph->tensors[op->inputs[1]].get();
      auto* bias = graph->tensors[op->inputs[bias_index]].get();
      if (bias->type != tflite::TensorType_FLOAT32 ||
          encodings.contains(bias->name)) {
        continue;
      }
      LITERT_ASSIGN_OR_RETURN(bool constant, HasConstant(model, *bias));
      if (!constant) {
        continue;
      }
      const auto* act_quant = FinalQuantization(activation, updates);
      const auto* weight_quant = FinalQuantization(weight, updates);
      const auto weight_update = updates.find(weight);
      const auto weight_type = weight_update == updates.end()
                                   ? weight->type
                                   : weight_update->second.type;
      if (!act_quant || act_quant->scale.size() != 1 ||
          act_quant->details.type != tflite::QuantizationDetails_NONE ||
          !weight_quant || weight_quant->scale.empty() ||
          weight_quant->details.type != tflite::QuantizationDetails_NONE ||
          !QuantRange(weight_type)) {
        continue;
      }
      std::vector<float> scales;
      for (float weight_scale : weight_quant->scale) {
        const float scale = act_quant->scale[0] * weight_scale;
        if (!std::isfinite(act_quant->scale[0]) || act_quant->scale[0] <= 0 ||
            !std::isfinite(weight_scale) || weight_scale <= 0 ||
            !std::isfinite(scale) || scale <= 0) {
          return Invalid("Invalid derived scale for bias '" + bias->name + "'");
        }
        scales.push_back(scale);
      }
      auto existing = updates.find(bias);
      if (existing != updates.end()) {
        if (existing->second.quantization.scale != scales) {
          return Invalid("Shared bias requires different encodings: '" +
                         bias->name + "'");
        }
        continue;
      }
      LITERT_ASSIGN_OR_RETURN(auto values, ReadFloats(model, *bias));
      if (scales.size() > 1 && scales.size() != values.size()) {
        return Invalid("Weight channel count does not match bias '" +
                       bias->name + "'");
      }
      auto quantization =
          MakeQuantization(scales, std::vector<int64_t>(scales.size(), 0));
      updates.emplace(
          bias, TensorUpdate{tflite::TensorType_INT32, std::move(quantization),
                             QuantizeFloats<int32_t>(values, scales, 0)});
      ++stats.biases_quantized;
    }
  }
  return {};
}

Expected<void> MaterializeBuffers(
    tflite::ModelT& model, const internal::FlatbufferWrapper& flatbuffer) {
  const auto bytes = flatbuffer.Buf();
  auto materialize = [&](std::vector<uint8_t>& data, uint64_t& offset,
                         uint64_t& size) -> Expected<void> {
    if (offset == 0) {
      return {};
    }
    if (offset > bytes.Size() || size > bytes.Size() - offset) {
      return Invalid("Appended data lies outside the model file");
    }
    data.assign(bytes.Data() + offset, bytes.Data() + offset + size);
    offset = 0;
    size = 0;
    return {};
  };
  for (auto& buffer : model.buffers) {
    if (!buffer) {
      return Invalid("Null model buffer");
    }
    LITERT_RETURN_IF_ERROR(
        materialize(buffer->data, buffer->offset, buffer->size));
  }
  for (const auto& graph : model.subgraphs) {
    if (!graph) {
      return Invalid("Null subgraph");
    }
    for (const auto& op : graph->operators) {
      if (!op || op->opcode_index >= model.operator_codes.size() ||
          !model.operator_codes[op->opcode_index]) {
        return Invalid("Invalid operator");
      }
      if (model.operator_codes[op->opcode_index]->custom_code ==
          "DISPATCH_OP") {
        return Invalid("Apply overrides before compiling DISPATCH_OP assets");
      }
      LITERT_RETURN_IF_ERROR(materialize(op->custom_options,
                                         op->large_custom_options_offset,
                                         op->large_custom_options_size));
    }
  }
  return {};
}

Expected<OwningBufferRef<uint8_t>> ReadFile(const std::string& path) {
  std::error_code error;
  if (!std::filesystem::is_regular_file(path, error)) {
    return Error(Status::kErrorFileIO,
                 "Input path is not a regular file: " + path);
  }
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    return Error(Status::kErrorFileIO, "Cannot open file: " + path);
  }
  const auto size = static_cast<std::streamoff>(file.tellg());
  if (size < 0 || size > std::numeric_limits<std::streamsize>::max() ||
      static_cast<uintmax_t>(size) > std::numeric_limits<size_t>::max()) {
    return Error(Status::kErrorFileIO, "Cannot determine file size: " + path);
  }
  OwningBufferRef<uint8_t> bytes(static_cast<size_t>(size));
  file.seekg(0);
  file.read(reinterpret_cast<char*>(bytes.Data()),
            static_cast<std::streamsize>(size));
  if (!file) {
    return Error(Status::kErrorFileIO, "Cannot read file: " + path);
  }
  return bytes;
}

Expected<void> WriteAtomically(const std::string& path,
                               const BufferRef<uint8_t>& bytes) {
  const std::filesystem::path output(path);
  const auto prefix =
      output.filename().string() + ".tmp." +
      std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count());
  std::filesystem::path temporary;
  std::error_code error;
  // Directory creation reserves a separate workspace without relying on a
  // non-standard exclusive-open flag for std::ofstream.
  for (int attempt = 0; attempt < 16; ++attempt) {
    auto candidate =
        output.parent_path() / (prefix + "." + std::to_string(attempt));
    if (std::filesystem::create_directory(candidate, error)) {
      temporary = std::move(candidate);
      break;
    }
    if (error && error != std::errc::file_exists) {
      return Error(
          Status::kErrorFileIO,
          "Cannot create output temporary directory: " + error.message());
    }
  }
  if (temporary.empty()) {
    return Error(Status::kErrorFileIO,
                 "Cannot reserve output temporary directory");
  }
  struct TemporaryDirectory {
    std::filesystem::path path;
    ~TemporaryDirectory() {
      std::error_code ignored;
      std::filesystem::remove_all(path, ignored);
    }
  } cleanup{temporary};

  const auto temporary_file = temporary / "model.tflite";
  std::ofstream file(temporary_file, std::ios::binary | std::ios::trunc);
  if (!file) {
    return Error(Status::kErrorFileIO, "Cannot open output temporary file");
  }
  if (bytes.Size() >
      static_cast<uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
    return Error(Status::kErrorFileIO, "Output model is too large to write");
  }
  file.write(reinterpret_cast<const char*>(bytes.Data()),
             static_cast<std::streamsize>(bytes.Size()));
  file.close();
  if (!file) {
    return Error(Status::kErrorFileIO, "Cannot write output temporary file");
  }
  std::filesystem::rename(temporary_file, output, error);
  if (error) {
    return Error(Status::kErrorFileIO, "Cannot publish output model: " + path +
                                           ": " + error.message());
  }
  return {};
}

}  // namespace

Expected<QuantEncodingMap> ParseQuantOverrides(absl::string_view text) {
  QuantEncodingMap result;
  auto insert = [&](const std::string& name,
                    QuantEncoding encoding) -> Expected<void> {
    LITERT_RETURN_IF_ERROR(ValidateEncoding(encoding))
        << " for tensor '" << name << "'";
    const auto [it, inserted] = result.emplace(name, encoding);
    if (!inserted && (it->second.scale != encoding.scale ||
                      it->second.zero_point != encoding.zero_point ||
                      it->second.data_type != encoding.data_type)) {
      return Invalid("Conflicting duplicate encoding for tensor '" + name +
                     "'");
    }
    return {};
  };
  try {
    const auto json = nlohmann::json::parse(text.begin(), text.end());
    if (!json.is_object()) {
      return Invalid("Encoding JSON must be an object");
    }
    if (json.value("version", std::string()) == "2.0.0") {
      static const absl::flat_hash_map<std::string, tflite::TensorType> kTypes =
          {{"int8", tflite::TensorType_INT8},
           {"uint8", tflite::TensorType_UINT8},
           {"int16", tflite::TensorType_INT16},
           {"uint16", tflite::TensorType_UINT16},
           {"int32", tflite::TensorType_INT32}};
      const auto& entries = json.at("encodings");
      if (!entries.is_array()) {
        return Invalid("encodings must be an array");
      }
      for (const auto& entry : entries) {
        const auto type =
            kTypes.find(entry.at("output_dtype").get<std::string>());
        if (type == kTypes.end()) {
          return Invalid("Unsupported output_dtype");
        }
        LITERT_ASSIGN_OR_RETURN(
            auto zero_point, ParseZeroPoint(entry.value("y_zero_point", 0.0)));
        LITERT_RETURN_IF_ERROR(insert(
            entry.at("name").get<std::string>(),
            {entry.at("y_scale").get<float>(), zero_point, type->second}));
      }
    } else {
      for (const char* section : {"activation_encodings", "param_encodings"}) {
        if (!json.contains(section)) {
          continue;
        }
        if (!json.at(section).is_object()) {
          return Invalid("AIMET section must be an object");
        }
        for (const auto& [name, entries] : json.at(section).items()) {
          if (!entries.is_array() || entries.empty()) {
            return Invalid("Empty AIMET encoding list");
          }
          const auto& entry = entries[0];
          const int bits = entry.value("bitwidth", 8);
          if (bits != 8 && bits != 16) {
            return Invalid("AIMET bitwidth must be 8 or 16");
          }
          bool symmetric = false;
          if (entry.contains("is_symmetric")) {
            const auto& flag = entry.at("is_symmetric");
            symmetric = flag.is_boolean()
                            ? flag.get<bool>()
                            : (flag.get<std::string>() == "True" ||
                               flag.get<std::string>() == "true");
          }
          float scale;
          int64_t zero_point;
          if (entry.contains("scale") && entry.contains("offset")) {
            scale = entry.at("scale").get<float>();
            LITERT_ASSIGN_OR_RETURN(
                zero_point, ParseZeroPoint(-entry.at("offset").get<double>()));
          } else {
            const float minimum = entry.at("min").get<float>();
            const float maximum = entry.at("max").get<float>();
            if (!std::isfinite(minimum) || !std::isfinite(maximum) ||
                minimum >= maximum) {
              return Invalid("Invalid AIMET min/max range");
            }
            scale = symmetric ? std::max(std::abs(minimum), std::abs(maximum)) /
                                    (bits == 16 ? 32767 : 127)
                              : (maximum - minimum) / ((1 << bits) - 1);
            LITERT_ASSIGN_OR_RETURN(
                zero_point,
                ParseZeroPoint(symmetric ? 0 : std::round(-minimum / scale)));
          }
          const auto type = bits == 16 ? (symmetric ? tflite::TensorType_INT16
                                                    : tflite::TensorType_UINT16)
                                       : (symmetric ? tflite::TensorType_INT8
                                                    : tflite::TensorType_UINT8);
          LITERT_RETURN_IF_ERROR(insert(name, {scale, zero_point, type}));
        }
      }
    }
  } catch (const nlohmann::json::exception& error) {
    return Invalid(std::string("Invalid encoding JSON: ") + error.what());
  }
  if (result.empty()) {
    return Invalid("No encodings found in JSON");
  }
  return result;
}

Expected<QuantOverrideStats> ApplyQuantOverrides(
    tflite::ModelT& model, const QuantEncodingMap& encodings) {
  TensorUpdates updates;
  QuantOverrideStats stats;
  for (const auto& [name, encoding] : encodings) {
    LITERT_RETURN_IF_ERROR(ValidateEncoding(encoding))
        << " for tensor '" << name << "'";
  }
  for (const auto& graph : model.subgraphs) {
    if (!graph) {
      return Invalid("Null subgraph");
    }
    for (const auto& tensor : graph->tensors) {
      if (!tensor) {
        return Invalid("Null tensor");
      }
      const auto encoding = encodings.find(tensor->name);
      if (encoding == encodings.end()) {
        continue;
      }
      const auto& enc = encoding->second;
      TensorUpdate update{enc.data_type,
                          MakeQuantization({enc.scale}, {enc.zero_point}),
                          std::nullopt};
      LITERT_ASSIGN_OR_RETURN(bool constant, HasConstant(model, *tensor));
      if (constant) {
        if (tensor->type == tflite::TensorType_FLOAT32) {
          LITERT_ASSIGN_OR_RETURN(
              update.data, QuantizeConstant(model, *tensor, enc.data_type,
                                            {enc.scale}, enc.zero_point));
          ++stats.constants_quantized;
        } else if (tensor->type != enc.data_type) {
          return Invalid(
              "Changing a non-FLOAT32 constant dtype requires "
              "requantization: '" +
              tensor->name + "'");
        }
      }
      updates.emplace(tensor.get(), std::move(update));
      ++stats.tensors_updated;
    }
  }
  if (stats.tensors_updated == 0) {
    return Invalid("No tensor names matched the encodings");
  }
  LITERT_RETURN_IF_ERROR(PrepareBiases(model, encodings, updates, stats));
  // All ordinary errors have been checked. Original buffers stay immutable,
  // including buffers shared by overridden and untouched tensors.
  for (auto& [tensor, update] : updates) {
    if (update.data) {
      auto buffer = std::make_unique<tflite::BufferT>();
      buffer->data = std::move(*update.data);
      tensor->buffer = model.buffers.size();
      tensor->external_buffer = 0;
      model.buffers.push_back(std::move(buffer));
    }
    tensor->type = update.type;
    tensor->quantization = std::make_unique<tflite::QuantizationParametersT>(
        std::move(update.quantization));
  }
  return stats;
}

Expected<QuantOverrideStats> ApplyQuantOverridesToFile(
    const std::string& model_path, const std::string& encodings_path,
    const std::string& output_path) {
  LITERT_ASSIGN_OR_RETURN(auto contents, ReadFile(encodings_path));
  LITERT_ASSIGN_OR_RETURN(auto encodings,
                          ParseQuantOverrides(contents.StrView()));
  contents.Reset();
  LITERT_ASSIGN_OR_RETURN(auto model_bytes, ReadFile(model_path));
  LITERT_ASSIGN_OR_RETURN(
      auto flatbuffer,
      internal::FlatbufferWrapper::CreateFromBuffer(std::move(model_bytes)));
  auto model = flatbuffer->Unpack();
  LITERT_RETURN_IF_ERROR(MaterializeBuffers(*model, *flatbuffer));
  flatbuffer.reset();
  LITERT_ASSIGN_OR_RETURN(auto stats, ApplyQuantOverrides(*model, encodings));
  auto serialized = internal::SerializeFlatbuffer(*model, /*tail_padding=*/128);
  if (!internal::VerifyFlatbuffer(serialized.Span())) {
    return Error(Status::kErrorInvalidFlatbuffer,
                 "Output FlatBuffer verification failed");
  }
  LITERT_RETURN_IF_ERROR(WriteAtomically(output_path, serialized));
  return stats;
}

}  // namespace litert::tools
