# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gem.common.backbones import DinoV3Backbone, dinov3_vith16plus_config
from gem.common.pose2d.native77 import Native77Model, Native77Pose2D


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_detector_fp16_mlp_is_opt_in_and_keeps_fp32_outputs(device):
    if device == "cuda" and (
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8
    ):
        pytest.skip("requires Ampere or newer")
    config = dinov3_vith16plus_config()
    config.hidden_size = 16
    config.num_hidden_layers = 1
    config.num_attention_heads = 2
    config.intermediate_size = 32
    model = Native77Model(DinoV3Backbone(config=config)).to(device)
    detector = Native77Pose2D(model, release_id="test-native77")
    mlp = model.backbone.encoder.layer[0].mlp
    keys = tuple(model.state_dict())
    assert mlp.gate_proj.weight.dtype == torch.float32
    assert detector.enable_fp16_mlp() == (device == "cuda")
    assert tuple(model.state_dict()) == keys
    assert mlp.gate_proj.weight.dtype == (torch.float16 if device == "cuda" else torch.float32)
    assert model.keypoint_head.final_layer.weight.dtype == torch.float32
    with torch.inference_mode():
        assert model(torch.randn(1, 3, 32, 32, device=device)).dtype == torch.float32
