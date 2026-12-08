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

#ifndef ODML_LITERT_LITERT_TOOLS_APPLY_QUANT_OVERRIDES_H_
#define ODML_LITERT_LITERT_TOOLS_APPLY_QUANT_OVERRIDES_H_

#include <cstddef>
#include <cstdint>
#include <string>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/string_view.h"      // from @com_google_absl
#include "litert/cc/litert_expected.h"
#include "tflite/schema/schema_generated.h"

namespace litert::tools {

struct QuantEncoding {
  float scale;
  int64_t zero_point;
  tflite::TensorType data_type;
};
using QuantEncodingMap = absl::flat_hash_map<std::string, QuantEncoding>;

struct QuantOverrideStats {
  size_t tensors_updated = 0;
  size_t constants_quantized = 0;
  size_t biases_quantized = 0;
};

// Parses AIMET activation_encodings/param_encodings or v2.0.0 encodings.
// Like the original importer, AIMET lists use only their first encoding.
Expected<QuantEncodingMap> ParseQuantOverrides(absl::string_view json);

// Prepares all changes before committing them; validation failures leave the
// model unchanged. Constants are quantized only when their original type is
// FLOAT32. Existing integer constants retain their bytes (no requantization).
// This operates on a TFLite-schema IR without enforcing builtin kernel rules.
Expected<QuantOverrideStats> ApplyQuantOverrides(
    tflite::ModelT& model, const QuantEncodingMap& encodings);

// Loads both files, applies overrides, verifies the FlatBuffer structure, and
// atomically publishes the output. Failures preserve the existing output file.
Expected<QuantOverrideStats> ApplyQuantOverridesToFile(
    const std::string& model_path, const std::string& encodings_path,
    const std::string& output_path);

}  // namespace litert::tools

#endif  // ODML_LITERT_LITERT_TOOLS_APPLY_QUANT_OVERRIDES_H_
