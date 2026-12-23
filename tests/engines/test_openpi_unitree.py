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

"""The Unitree G1-D policy uses three views and 19 commands, including 14 joint deltas."""

import numpy as np
from openpi import transforms
from openpi.shared import normalize

from rehearsal.policies.openpi import openpi_transforms
from rehearsal.policies.openpi.contracts import checkpoint_contract, validate_checkpoint
from rehearsal.policies.openpi.dataconfig import (
    get_openpi_config,
    realworld_aloha_dataconfig,
)

CONFIG = "_fakes.policy_configs:unitree"
ASSET = "test_unitree"


def test_unitree_checkpoint_and_transforms(tmp_path, monkeypatch):
    stats = {
        name: normalize.NormStats(
            mean=np.zeros(19),
            std=np.ones(19),
            q01=np.full(19, -3.0),
            q99=np.full(19, 5.0),
        )
        for name in ("state", "actions")
    }
    normalize.save(tmp_path / "assets" / ASSET, stats)
    (tmp_path / "model.safetensors").touch()
    validate_checkpoint(CONFIG, tmp_path)
    contract = checkpoint_contract(CONFIG)
    assert contract.embodiment == "unitree"
    assert contract.image_resolution == (224, 224)
    assert not contract.bounded_actions
    config = get_openpi_config(CONFIG, model_path=str(tmp_path))
    model = config.model
    assert model.pi05 and model.discrete_state_input
    assert (model.action_horizon, model.action_dim, model.max_token_len) == (
        20,
        32,
        200,
    )

    # Keep the numerical transforms without loading a tokenizer.
    def model_transforms(model):
        return transforms.Group(
            inputs=[
                transforms.ResizeImages(224, 224),
                transforms.PadStatesAndActions(model.action_dim),
            ]
        )

    monkeypatch.setattr(
        realworld_aloha_dataconfig, "ModelTransformFactory", lambda: model_transforms
    )
    data = config.data.create(config.assets_dirs, model)
    assert data.repo_id == data.asset_id == ASSET
    assert data.use_quantile_norm
    inputs, outputs = openpi_transforms(CONFIG, data, data.norm_stats)
    state = np.arange(1, 20, dtype=np.float32) / 10
    actions = state + np.arange(20, dtype=np.float32)[:, None] / 20
    prepared = transforms.compose(inputs)(
        {
            "observation/state": state.copy(),
            "observation/image": np.full((240, 320, 3), 10, np.uint8),
            "observation/wrist_image": np.full((240, 320, 3), 20, np.uint8),
            "observation/extra_view_image": np.full((240, 320, 3), 30, np.uint8),
            "actions": actions.copy(),
            "prompt": "pick the bottle",
        }
    )
    assert all(prepared["image_mask"].values())
    assert {slot: image[112, 112, 0] for slot, image in prepared["image"].items()} == {
        "base_0_rgb": 10,
        "left_wrist_0_rgb": 20,
        "right_wrist_0_rgb": 30,
    }

    # [left arm, gripper, right arm, gripper, body]. Grippers and body
    # are already commands, even when the corresponding states are nonzero.
    delta = actions.copy()
    delta[:, :7] -= state[:7]
    delta[:, 8:15] -= state[8:15]
    assert prepared["actions"].shape == (20, 32)
    np.testing.assert_allclose(
        prepared["actions"][:, :19], (delta + 3) / (8 + 1e-6) * 2 - 1, atol=1e-6
    )
    recovered = transforms.compose(outputs)(
        {"state": prepared["state"], "actions": prepared["actions"]}
    )
    np.testing.assert_allclose(recovered["actions"], actions, atol=3e-6)
