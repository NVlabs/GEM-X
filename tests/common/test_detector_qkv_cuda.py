# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest
import torch

from gem.common.backbones import DinoV3Backbone, dinov3_vith16plus_config
from gem.common.backbones.fused_qkv import prepare_detector_qkv


def tiny_detector(device):
    config = dinov3_vith16plus_config()
    config.hidden_size = 128
    config.num_hidden_layers = 1
    config.num_attention_heads = 2
    config.intermediate_size = 256
    config.pos_embed_rescale = None
    return DinoV3Backbone(config=config, rotary_precision="bf16").to(device).eval()


def test_cpu_detector_skips_optional_extension():
    loader = Mock(side_effect=AssertionError("CPU should not load the CUDA extension"))
    assert not prepare_detector_qkv(tiny_detector("cpu"), loader)
    loader.assert_not_called()


@torch.inference_mode()
def test_detector_qkv_cuda_shapes_and_import_fallback(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires Ampere or newer")
    ops = pytest.importorskip("gemx_detector_cuda.libgemx_detector")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    detector = tiny_detector("cuda")
    attn = detector.encoder.layer[0].attention
    original_ptr = attn.q_proj.weight.data_ptr()
    for error in (ImportError, OSError):
        assert not prepare_detector_qkv(detector, Mock(side_effect=error))
        assert attn.q_proj.weight.data_ptr() == original_ptr
        assert not hasattr(attn, "_packed_qkv_weight")
    inputs = [torch.randn(n, 3, h, w, device="cuda") for n, h, w in ((1, 32, 32), (2, 48, 64))]
    stock = [detector(x) for x in inputs]
    counted = Mock(wraps=ops)
    assert prepare_detector_qkv(detector, lambda: counted)
    assert prepare_detector_qkv(detector, lambda: counted)
    for x, expected in zip(inputs, stock, strict=True):
        torch.testing.assert_close(detector(x), expected, atol=0.02, rtol=0.02)
    assert counted.detector_projection_rotary.call_count == len(inputs)
