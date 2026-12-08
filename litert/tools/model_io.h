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

#ifndef ODML_LITERT_LITERT_TOOLS_MODEL_IO_H_
#define ODML_LITERT_LITERT_TOOLS_MODEL_IO_H_

#include <cstdint>
#include <memory>
#include <string>

#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "tflite/schema/schema_generated.h"

namespace litert::tools {

Expected<OwningBufferRef<uint8_t>> ReadFile(const std::string& path);

// Verifies and loads the source TFLite model, materializing appended buffers
// and large custom options before the input bytes are released.
Expected<std::unique_ptr<tflite::ModelT>> LoadTfliteModel(
    const std::string& path);

// Structurally verifies and atomically publishes the TFLite-schema IR. Failures
// preserve the existing output, including when converting a file in place.
Expected<void> SaveTfliteModel(const tflite::ModelT& model,
                               const std::string& path);

}  // namespace litert::tools

#endif  // ODML_LITERT_LITERT_TOOLS_MODEL_IO_H_
