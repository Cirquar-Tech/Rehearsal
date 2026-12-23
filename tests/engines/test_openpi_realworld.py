# Copyright 2026 Cirquar Technologies
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Aloha SFT normalization/delta inverse and checkpoint selection semantics."""

import copy

import numpy as np
import pytest
import torch
from openpi import transforms
from openpi.shared import normalize
from torch import nn

from rehearsal.policies.openpi.checkpoint import (
    UNUSED_EXPERT_HEAD,
    load_openpi_state_dict,
)
from rehearsal.policies.openpi.dataconfig import (
    get_openpi_config,
    realworld_aloha_dataconfig,
)


@pytest.mark.parametrize(
    ("config_name", "asset_id"),
    [
        ("_fakes.policy_configs:realworld", "test_realworld"),
        ("pi05_robodojo", "pi05_robodojo"),
    ],
)
def test_realworld_normalizes_joint_deltas_and_restores_absolute_commands(
    tmp_path, monkeypatch, config_name, asset_id
):
    stats = {
        key: normalize.NormStats(
            mean=np.arange(14) / 10,
            std=np.ones(14) * 2,
            q01=np.full(14, -3.0),
            q99=np.full(14, 5.0),
        )
        for key in ("state", "actions")
    }
    normalize.save(tmp_path / "assets" / asset_id, stats)
    # Numeric/image parity only: no tokenizer download or fake token claims.
    monkeypatch.setattr(
        realworld_aloha_dataconfig,
        "ModelTransformFactory",
        lambda: (
            lambda model: transforms.Group(inputs=[transforms.ResizeImages(224, 224)])
        ),
    )
    config = get_openpi_config(config_name, model_path=str(tmp_path))
    data = config.data.create(config.assets_dirs, config.model)
    assert data.use_quantile_norm
    assert config.data.assets.assets_dir == str(tmp_path / "assets")
    assert data.asset_id == asset_id
    state = np.arange(14, dtype=np.float32) / 10
    command = np.tile(state + 0.2, (20, 1))
    command[:, [6, 13]] = [2.5, -1.5]
    # The policy's input row: head, left wrist and right wrist cameras.
    sample = {
        "observation/state": state.copy(),
        "actions": command.copy(),
        **{
            key: np.full((480, 640, 3), i * 50, np.uint8)
            for i, key in enumerate(
                (
                    "observation/image",
                    "observation/wrist_image",
                    "observation/extra_view_image",
                )
            )
        },
        "prompt": "handover_bottle",
    }
    prepared = transforms.compose(
        [
            *data.data_transforms.inputs,
            transforms.Normalize(stats, use_quantiles=True),
            *data.model_transforms.inputs,
        ]
    )(copy.deepcopy(sample))
    delta = command - np.where(transforms.make_bool_mask(6, -1, 6, -1), state, 0)
    np.testing.assert_allclose(
        prepared["actions"], (delta + 3) / (8 + 1e-6) * 2 - 1, atol=1e-6
    )
    recovered = transforms.compose(
        [
            transforms.Unnormalize(stats, use_quantiles=True),
            *data.data_transforms.outputs,
        ]
    )(
        {
            "state": prepared["state"],
            "actions": np.pad(prepared["actions"], ((0, 0), (0, 18))),
        }
    )
    assert recovered["actions"].shape == (20, 14)
    np.testing.assert_allclose(recovered["actions"], command, atol=3e-6)
    assert prepared["prompt"] == "handover_bottle"
    assert all(prepared["image_mask"].values())
    assert all(image.shape == (224, 224, 3) for image in prepared["image"].values())
    assert [
        int(prepared["image"][slot][112, 112, 0]) for slot in prepared["image"]
    ] == [
        0,
        50,
        100,
    ]
    assert list(prepared["image"]) == [
        "base_0_rgb",
        "left_wrist_0_rgb",
        "right_wrist_0_rgb",
    ]


def test_unused_expert_head_initialization_is_explicit_and_not_a_resume_fallback():
    model = nn.Module()
    model.paligemma_with_expert = nn.Module()
    model.paligemma_with_expert.gemma_expert = nn.Module()
    model.paligemma_with_expert.gemma_expert.lm_head = nn.Linear(3, 4, bias=False)
    model.action_in_proj = nn.Linear(3, 3)
    weights = {
        k: v.clone() for k, v in model.state_dict().items() if k != UNUSED_EXPERT_HEAD
    }
    with pytest.raises(RuntimeError, match="missing keys"):
        load_openpi_state_dict(model, weights)
    load_openpi_state_dict(
        model,
        weights,
        initialize_unused_expert_head=True,
    )
    assert torch.count_nonzero(model.get_parameter(UNUSED_EXPERT_HEAD)) == 0
    weights.pop("action_in_proj.weight")
    with pytest.raises(RuntimeError, match=r"action_in_proj\.weight"):
        load_openpi_state_dict(
            model,
            weights,
            initialize_unused_expert_head=True,
        )
