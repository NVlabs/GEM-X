// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "qkv.h"
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <limits>
#include <torch/extension.h>

namespace {
// A checkpoint reload or a device transfer may replace a parameter's storage.
bool packed_views(const at::Tensor& packed, const at::Tensor& bias, const std::vector<at::Tensor>& weights,
                  const std::vector<std::optional<at::Tensor>>& biases) {
    const int64_t count = weights.size();
    if (count < 1 || biases.size() != weights.size() || !packed.is_contiguous() || !bias.is_contiguous() || packed.dim() != 2 || bias.dim() != 1 || bias.size(0) != packed.size(1) || packed.size(1) % count || packed.scalar_type() != at::kFloat || bias.scalar_type() != at::kFloat || packed.device() != bias.device())
        return false;
    const auto width = packed.size(1) / count;
    auto alias       = [](const at::Tensor& t, const at::Tensor& base, int64_t offset) {
        return t.is_alias_of(base) && t.storage_offset() == base.storage_offset() + offset &&
               t.device() == base.device() && t.scalar_type() == base.scalar_type() && !t.is_neg();
    };
    for (int64_t i = 0; i < count; ++i) {
        const auto& w = weights[i];
        if (!alias(w, packed, i * width) || w.sizes() != at::IntArrayRef({width, packed.size(0)}) ||
            w.strides() != at::IntArrayRef({1, packed.size(1)}))
            return false;
        const auto b = biases[i];
        if (b && (!alias(*b, bias, i * width) || !b->is_contiguous() || b->sizes() != at::IntArrayRef({width})))
            return false;
    }
    return true;
}
std::tuple<at::Tensor, at::Tensor, at::Tensor> detector_qkv(const at::Tensor& input, const at::Tensor& weights,
                                                            const at::Tensor& bias, const at::Tensor& phases) {
    for (const auto* tensor : {&input, &weights, &bias, &phases})
        TORCH_CHECK(input.is_cuda() && tensor->device() == input.device() && tensor->layout() == at::kStrided && !tensor->is_neg(),
                    "Expected ordinary strided tensors on one GPU");
    // One CTA spans two 64-channel heads; Q, K and V tile boundaries must align.
    TORCH_CHECK(input.scalar_type() == at::kFloat && weights.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat &&
                    input.dim() == 3 && input.is_contiguous() && weights.is_contiguous() && bias.is_contiguous(),
                "Expected contiguous FP32 input [batch,tokens,width], weights [width,3*width] and bias [3*width]");
    const int64_t width = input.size(2), tokens = input.size(1);
    constexpr int64_t limit = std::numeric_limits<int>::max();
    TORCH_CHECK(width > 0 && width % 128 == 0 && input.numel() > 0 && input.numel() <= limit / 3 &&
                    weights.numel() <= limit && weights.sizes() == at::IntArrayRef({width, 3 * width}) &&
                    bias.sizes() == at::IntArrayRef({3 * width}),
                "Unsupported QKV tile extent");
    TORCH_CHECK(phases.scalar_type() == at::kBFloat16 && phases.dim() == 3 && phases.size(0) == 2 &&
                    phases.size(1) <= tokens && phases.size(2) == 64 && phases.is_contiguous(),
                "Expected contiguous BF16 cosine and sine planes [2,patches,64]");
    const c10::cuda::CUDAGuard guard(input.device());
    const auto shape = std::vector<int64_t>{input.size(0), width / 64, tokens, 64};
    auto query = at::empty(shape, input.options()), key = at::empty(shape, input.options()), value = at::empty(shape, input.options());
    project_rotary_cuda(input.const_data_ptr<float>(), weights.const_data_ptr<float>(), bias.const_data_ptr<float>(),
                        phases.const_data_ptr(), query.mutable_data_ptr<float>(), key.mutable_data_ptr<float>(),
                        value.mutable_data_ptr<float>(), input.size(0) * tokens, tokens, width, phases.size(1),
                        at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {query, key, value};
}
} // namespace
PYBIND11_MODULE(libgemx_detector, module) {
    using ReleaseGIL = pybind11::call_guard<pybind11::gil_scoped_release>;
    module.def("packed_views", &packed_views, ReleaseGIL());
    module.def("detector_projection_rotary", &detector_qkv, ReleaseGIL());
}
