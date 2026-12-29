// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef ODML_LITERT_LITERT_VENDORS_QUALCOMM_CORE_BUILDERS_MOE_OP_BUILDER_H_
#define ODML_LITERT_LITERT_VENDORS_QUALCOMM_CORE_BUILDERS_MOE_OP_BUILDER_H_

#include <cstdint>
#include <vector>

#include "litert/vendors/qualcomm/core/tensor_pool.h"
#include "litert/vendors/qualcomm/core/wrappers/op_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"

namespace qnn {

// Inputs: hidden [B,T,D], normalized TopK scores and INT32 IDs [B,T,K],
// three INT4 weight banks [out, E, 1, in] with one scale per row, and E
// per-expert output scales. The gated FFN uses tanh-approximate GELU.
// Output: [B,T,D], the weighted sum of expert outputs retained by Select.
std::vector<OpWrapper> BuildMoeSelectOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs, std::int32_t num_experts,
    std::int32_t num_active_experts);

// Same inputs and outputs as BuildMoeSelectOp, for a single routed token.
// Each top-k slot selects one packed FP16 expert and runs its three MatMuls.
std::vector<OpWrapper> BuildMoeMuxOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs, std::int32_t num_experts,
    std::int32_t num_active_experts);

}  // namespace qnn

#endif  // ODML_LITERT_LITERT_VENDORS_QUALCOMM_CORE_BUILDERS_MOE_OP_BUILDER_H_
