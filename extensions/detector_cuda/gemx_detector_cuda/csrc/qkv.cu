// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "qkv.h"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cutlass/gemm/device/gemm.h>
using Row = cutlass::layout::RowMajor;
template <int M, int N, int K>
using Shape = cutlass::gemm::GemmShape<M, N, K>;
__device__ float bf(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

template <int BM, int BN, int WM, int WN>
__global__ void project(const float* input, const float* weights, const float* bias, const __nv_bfloat16* phases,
                        float* query, float* key, float* value, int rows, int tokens, int hidden, int patches) {
    const int prefix       = tokens - patches;
    constexpr int channels = 64;
    const int heads = hidden / channels, cols = 3 * hidden;
    using Device         = cutlass::gemm::device::Gemm<float, Row, float, Row, float, Row, float, cutlass::arch::OpClassSimt,
                                               cutlass::arch::Sm80, Shape<BM, BN, 8>, Shape<WM, WN, 8>, Shape<1, 1, 1>>;
    using Mma            = typename Device::GemmKernel::Mma;
    using Frag           = typename Mma::FragmentC;
    using Map            = typename Mma::Operator::IteratorC;
    using Policy         = typename Map::Policy;
    constexpr int lane_n = Policy::LaneMmaShape::kN, lane_m = Policy::LaneMmaShape::kM;
    union Stage {
        typename Mma::SharedStorage mma;
        float rotary[BM][BN];
    };
    __shared__ Stage stage;
    const int lane = threadIdx.x % 32, warp = cutlass::canonical_warp_idx_sync();
    const int row_tiles = (rows + BM - 1) / BM;
    const int row0 = (blockIdx.x % row_tiles) * BM, col0 = (blockIdx.x / row_tiles) * BN;
    const auto coord   = Policy::get_lane_layout().inverse(lane);
    const int lane_row = (warp % Mma::WarpCount::kM) * WM + coord.row() * lane_m;
    const int lane_col = (warp / Mma::WarpCount::kM) * WN + coord.column() * lane_n;
    const typename Mma::IteratorA::Params la{Row(hidden)};
    const typename Mma::IteratorB::Params lb{Row(cols)};
    typename Mma::IteratorA a(la, const_cast<float*>(input), {rows, hidden}, threadIdx.x, {row0, 0});
    typename Mma::IteratorB b(lb, const_cast<float*>(weights), {hidden, cols}, threadIdx.x, {0, col0});
    Mma mma(stage.mma, threadIdx.x, warp, lane);
    Frag total;
    total.clear();
    mma(hidden / 8, total, a, b, total);
    __syncthreads();
#pragma unroll
    for (int row = 0; row < Map::ThreadShape::kRow; ++row) {
#pragma unroll
        for (int group = 0; group < Map::Iterations::kColumn; ++group) {
            const int c = col0 + lane_col + group * Map::Delta::kColumn;
#pragma unroll
            for (int j = 0; j < lane_n; ++j) {
                const int idx = (row * Map::Iterations::kColumn + group) * lane_n + j;
                total[idx]    = __fadd_rn(total[idx], bias[c + j]);
            }
        }
    }
    const bool rotate = col0 < 2 * hidden;
    if (rotate) {
#pragma unroll
        for (int row = 0; row < Map::ThreadShape::kRow; ++row) {
            const int rr = lane_row + (row / lane_m) * Map::Delta::kRow + row % lane_m;
#pragma unroll
            for (int group = 0; group < Map::Iterations::kColumn; ++group) {
                const int cc = lane_col + group * Map::Delta::kColumn;
#pragma unroll
                for (int j = 0; j < lane_n; ++j)
                    stage.rotary[rr][cc + j] = bf(total[(row * Map::Iterations::kColumn + group) * lane_n + j]);
            }
        }
        __syncthreads();
    }
    float* out = rotate ? (col0 < hidden ? query : key) : value;
#pragma unroll
    for (int row = 0; row < Map::ThreadShape::kRow; ++row) {
        const int rr       = lane_row + (row / lane_m) * Map::Delta::kRow + row % lane_m;
        const int absolute = row0 + rr, b = absolute / tokens, t = absolute % tokens;
        if (absolute >= rows)
            continue;
#pragma unroll
        for (int group = 0; group < Map::Iterations::kColumn; ++group) {
            const int cc = lane_col + group * Map::Delta::kColumn;
#pragma unroll
            for (int j = 0; j < lane_n; ++j) {
                const int c = (col0 >= 2 * hidden ? col0 - 2 * hidden : (col0 >= hidden ? col0 - hidden : col0)) + cc + j, h = c / channels, channel = c % channels;
                float result = total[(row * Map::Iterations::kColumn + group) * lane_n + j];
                if (rotate) {
                    result = bf(result);
                    if (t >= prefix) {
                        float peer = stage.rotary[rr][(cc + j) ^ 32];
                        if (channel < 32)
                            peer = -peer;
                        const int64_t phase_index = int64_t(t - prefix) * channels + channel;
                        const float cosine        = __bfloat162float(phases[phase_index]);
                        const float sine          = __bfloat162float(phases[int64_t(patches) * channels + phase_index]);
                        result                    = bf(__fadd_rn(bf(__fmul_rn(result, cosine)), bf(__fmul_rn(peer, sine))));
                    }
                }
                out[((b * heads + h) * tokens + t) * channels + channel] = result;
            }
        }
    }
}
void project_rotary_cuda(const float* input, const float* weights, const float* bias, const void* phases,
                         float* query, float* key, float* value, int rows, int tokens, int hidden, int patches, cudaStream_t stream) {
    constexpr int bm = 64, bn = 128, wm = 32, wn = 64;
    const int blocks = (3 * hidden / bn) * ((rows + bm - 1) / bm);
    project<bm, bn, wm, wn><<<blocks, 32 * (bm / wm) * (bn / wn), 0, stream>>>(
        input, weights, bias, static_cast<const __nv_bfloat16*>(phases), query, key, value, rows, tokens, hidden, patches);
}
