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

#include <iostream>
#include <string>

#include "absl/flags/flag.h"   // from @com_google_absl
#include "absl/flags/parse.h"  // from @com_google_absl
#include "litert/tools/convert_quant_to_float.h"

ABSL_FLAG(std::string, model_path, "", "Input TFLite model.");
ABSL_FLAG(std::string, output_path, "", "Output TFLite-schema IR.");

int main(int argc, char* argv[]) {
  absl::ParseCommandLine(argc, argv);
  const auto model_path = absl::GetFlag(FLAGS_model_path);
  const auto output_path = absl::GetFlag(FLAGS_output_path);
  if (model_path.empty() || output_path.empty()) {
    std::cerr << "--model_path and --output_path are required\n";
    return 1;
  }
  auto result = litert::tools::ConvertQuantToFloatFile(model_path, output_path);
  if (!result) {
    std::cerr << result.Error().Message() << '\n';
    return 1;
  }
  std::cout << "Converted " << result->tensors_dequantized
            << " tensors to FLOAT32, dequantized "
            << result->constants_dequantized << " constants, and replaced "
            << result->qdq_ops_replaced << " Q/DQ ops with Cast.\n";
  return 0;
}
