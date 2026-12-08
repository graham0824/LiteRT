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

#ifndef ODML_LITERT_LITERT_TOOLS_CONVERT_QUANT_TO_FLOAT_H_
#define ODML_LITERT_LITERT_TOOLS_CONVERT_QUANT_TO_FLOAT_H_

#include <cstddef>
#include <string>

#include "litert/cc/litert_expected.h"
#include "tflite/schema/schema_generated.h"

namespace litert::tools {

struct FloatConversionStats {
  size_t tensors_dequantized = 0;
  size_t constants_dequantized = 0;
  size_t qdq_ops_replaced = 0;
};

// Converts affine-quantized tensors and constants to FLOAT32 and replaces Q/DQ
// with Cast, preserving tensor indices and signatures. Unquantized tensors
// retain their types. Per-tensor/per-channel integer encodings are supported;
// sparse, blockwise and external constants fail before any model changes.
// This produces a TFLite-schema IR without enforcing builtin kernel rules.
Expected<FloatConversionStats> ConvertQuantToFloat(tflite::ModelT& model);

// Loads the source model, converts to float, verifies the FlatBuffer structure,
// and atomically publishes the output. Failures preserve the existing output,
// including in-place conversion where model_path == output_path.
Expected<FloatConversionStats> ConvertQuantToFloatFile(
    const std::string& model_path, const std::string& output_path);

}  // namespace litert::tools

#endif  // ODML_LITERT_LITERT_TOOLS_CONVERT_QUANT_TO_FLOAT_H_
