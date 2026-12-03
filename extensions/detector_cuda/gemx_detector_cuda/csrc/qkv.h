// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>
void project_rotary_cuda(const float* input, const float* weights, const float* bias, const void* phases,
                         float* query, float* key, float* value, int rows, int tokens, int hidden, int patches, cudaStream_t stream);
