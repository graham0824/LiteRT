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

#include "litert/tools/model_io.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <system_error>
#include <utility>
#include <vector>

#include "litert/cc/litert_macros.h"
#include "litert/core/util/flatbuffer_tools.h"

namespace litert::tools {
namespace {

Error Invalid(std::string message) {
  return Error(Status::kErrorInvalidArgument, std::move(message));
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
        return Invalid(
            "Convert the source model before compiling DISPATCH_OP assets");
      }
      LITERT_RETURN_IF_ERROR(materialize(op->custom_options,
                                         op->large_custom_options_offset,
                                         op->large_custom_options_size));
    }
  }
  return {};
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

Expected<std::unique_ptr<tflite::ModelT>> LoadTfliteModel(
    const std::string& path) {
  LITERT_ASSIGN_OR_RETURN(auto model_bytes, ReadFile(path));
  LITERT_ASSIGN_OR_RETURN(
      auto flatbuffer,
      internal::FlatbufferWrapper::CreateFromBuffer(std::move(model_bytes)));
  auto model = flatbuffer->Unpack();
  LITERT_RETURN_IF_ERROR(MaterializeBuffers(*model, *flatbuffer));
  return model;
}

Expected<void> SaveTfliteModel(const tflite::ModelT& model,
                               const std::string& path) {
  if (path.empty()) {
    return Invalid("Output model path is required");
  }
  auto serialized = internal::SerializeFlatbuffer(model, /*tail_padding=*/128);
  if (!internal::VerifyFlatbuffer(serialized.Span())) {
    return Error(Status::kErrorInvalidFlatbuffer,
                 "Output FlatBuffer verification failed");
  }
  return WriteAtomically(path, serialized);
}

}  // namespace litert::tools
