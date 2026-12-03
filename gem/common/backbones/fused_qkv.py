# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional fused FP32 projection and BF16 rotary for native77 inference."""

import logging

import torch
from torch import nn

from .dinov3 import _BF16DetectorAttention, _BF16DetectorRope


def load_detector_ops():
    from gemx_detector_cuda import libgemx_detector

    return libgemx_detector


@torch.no_grad()
def prepare_detector_qkv(model: nn.Module, load_ops=load_detector_ops) -> bool:
    """Pack compatible inference projections after loading the checkpoint."""
    if model.training:
        return False
    if any(hasattr(layer, "_packed_qkv_weight") for layer in model.modules()):
        return True
    ops = None
    for layer in model.modules():
        if not isinstance(layer, _BF16DetectorAttention) or layer.head_dim != 64:
            continue
        projections = (layer.q_proj, layer.k_proj, layer.v_proj)
        width = layer.embed_dim
        if (
            width <= 0
            or width % 128
            or 3 * width * width > 2**31 - 1
            or not all(
                type(p) is nn.Linear and p.weight.shape == (width, width) for p in projections
            )
            or not layer.q_proj.weight.is_cuda
            or any(
                t.device != layer.q_proj.weight.device or t.dtype != torch.float32
                for p in projections
                for t in p.parameters()
            )
            or torch.cuda.get_device_capability(layer.q_proj.weight.device)[0] < 8
            or layer.q_proj.bias is None
            or layer.k_proj.bias is not None
            or layer.v_proj.bias is None
        ):
            continue
        if ops is None:
            try:
                ops = load_ops()
            except (ImportError, OSError) as error:
                logging.getLogger(__name__).debug("GEM-X CUDA QKV extension unavailable: %s", error)
                return False
        # Keep the original named parameters writable, including ordinary state-dict loads.
        weight = torch.cat([p.weight.T for p in projections], dim=1).contiguous()
        bias = torch.cat(
            [layer.q_proj.bias, torch.zeros_like(layer.q_proj.bias), layer.v_proj.bias]
        )
        for p, w, b in zip(projections, weight.chunk(3, 1), bias.chunk(3), strict=True):
            p.weight.set_(w.T)
            if p.bias is not None:
                p.bias.set_(b)
        layer._detector_ops = ops
        layer.register_buffer("_packed_qkv_weight", weight, persistent=False)
        layer.register_buffer("_packed_qkv_bias", bias, persistent=False)
    if ops is not None:
        for module in model.modules():
            if isinstance(module, _BF16DetectorRope):
                module._stack_phases = True
    return ops is not None


def projected_qkv(layer, x, position_embeddings):
    """Return fused Q/K/V, or defer to native attention for unsupported inputs."""
    if (
        torch.compiler.is_compiling()
        or layer.training
        or not torch.is_inference_mode_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.backends.cuda.matmul.allow_tf32
        or not x.is_cuda
        or x.device != layer._packed_qkv_weight.device
        or x.dtype != torch.float32
        or x.ndim != 3
        or x.shape[-1] != layer.embed_dim
        or not 0 < x.numel() <= (2**31 - 1) // 3
        or not x.is_contiguous()
        or x.is_neg()
    ):
        return None
    if (
        not isinstance(position_embeddings, torch.Tensor)
        or position_embeddings.ndim != 3
        or position_embeddings.shape[0] != 2
        or position_embeddings.shape[1] > x.shape[1]
        or position_embeddings.shape[2] != layer.head_dim
        or position_embeddings.device != x.device
        or position_embeddings.dtype != torch.bfloat16
        or not position_embeddings.is_contiguous()
        or position_embeddings.is_neg()
    ):
        return None
    ops = layer._detector_ops
    # Replacing a parameter or moving the module can break the packed aliases.
    projections = (layer.q_proj, layer.k_proj, layer.v_proj)
    if (
        layer.k_proj.bias is not None
        or layer.q_proj.bias is None
        or layer.v_proj.bias is None
        or not ops.packed_views(
            layer._packed_qkv_weight,
            layer._packed_qkv_bias,
            [p.weight for p in projections],
            [p.bias for p in projections],
        )
    ):
        return None
    return ops.detector_projection_rotary(
        x, layer._packed_qkv_weight, layer._packed_qkv_bias, position_embeddings
    )
