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

"""The Unitree G1-D training schema and two-arm geometry, without model weights."""

from __future__ import annotations

import json
import math

import pytest
import torch

from rehearsal.core.world_model_io import WorldModelContext
from rehearsal.embodiments.unitree.actions import policy_actions, wm_commands
from rehearsal.embodiments.unitree.anchoring import JOINTS
from rehearsal.embodiments.unitree.saros_contract import ACTION_FIELDS, STATE_FIELDS
from rehearsal.world_models.cosmos.adapter import PREDICTED_STATES, cosmos_embodiment
from rehearsal.world_models.saros.adapter import build_saros_adapter
from rehearsal.world_models.saros.contract import resolve_embodiment
from rehearsal.world_models.saros.embodiments import saros_embodiment

DOMAIN = "unitree_g1d_dex1"


def test_unitree_holds_lift_and_waist_only_for_generated_commands():
    native = torch.arange(42, dtype=torch.float32).reshape(2, 21)
    native[:, 18] = torch.tensor([-0.36, 0.36])
    heights = torch.tensor([0.04, 0.12])
    rows = policy_actions(native, heights)
    context = WorldModelContext(
        condition_observations=[{"states": torch.zeros(20)}],
        metadata={"unitree_waist_pitch_target": -0.07},
    )
    generated = wm_commands(rows, context)
    torch.testing.assert_close(generated[:, :18], native[:, :18])
    torch.testing.assert_close(
        generated[:, 18:], torch.tensor([[0.0, -0.07, 0.0]]).expand(2, 3)
    )
    torch.testing.assert_close(rows[:, -1], heights)
    torch.testing.assert_close(native[:, 18], torch.tensor([-0.36, 0.36]))


@pytest.fixture
def model(tmp_path):
    # Two arms rotating about Z, both tips exactly one metre along local X.
    urdf = tmp_path / "Unitree-G1-D.urdf"
    joints = []
    for side in ("left", "right"):
        parent = "torso_link"
        for name in JOINTS:
            child = f"{side}_{name}_link"
            joints.append(
                f'<joint name="{side}_{name}_joint" type="revolute">'
                f'<parent link="{parent}"/><child link="{child}"/>'
                '<axis xyz="0 0 1"/></joint>'
            )
            parent = child
        joints.append(
            f'<joint name="{side}_tip" type="fixed"><parent link="{parent}"/>'
            f'<child link="{side}_dex1_base_link"/><origin xyz="1 0 0"/></joint>'
        )
    urdf.write_text("<robot>" + "".join(joints) + "</robot>")
    return {
        "domain": DOMAIN,
        "embodiment": DOMAIN,
        "unitree_urdf_path": str(urdf),
    }


@pytest.fixture
def cosmos_model(model):
    return {**model, "embodiment": "unitree"}


def _spec(fields):
    items = []
    start = 0
    for name, size, unit in fields:
        items.append(dict(name=name, size=size, start=start, unit=unit))
        start += size
    return {
        "dim": start,
        "fields": items,
        "normalization": {
            "kind": "meanstd",
            "mean": [0.0] * start,
            "std": [1.0] * start,
        },
    }


@pytest.fixture
def registry(model):
    cameras = ["head_left", "head_right", "wrist_left", "wrist_right"]
    action = _spec(ACTION_FIELDS)
    action["source"] = {
        "same_row_command": True,
        "fk": {
            "base": "torso_link",
            "tip": "left/right_dex1_base_link",
        },
    }
    entry = {
        "name": DOMAIN,
        "dataset": DOMAIN,
        "id": 12,
        "timing": "physical_time",
        "fps": 20.0,
        "action": action,
        "state": _spec(STATE_FIELDS),
        "chunk_anchor": {
            "format": "absolute_eef_geometry",
            "anchor": "last_condition_frame",
            "arm_names": ["left", "right"],
            "historical_actions": "reexpress_in_same_last_condition_reference",
            "normalization_stage": "after_clip_reference_transform",
            "pose_layout": "arm_major_xyz_quaternion_xyzw",
        },
        "visual": {
            "cameras": [
                {"camera_key": f"observation.images.{name}"} for name in cameras
            ]
        },
    }
    return {"embodiments": {"embodiments": [entry]}}


def test_saros_and_cosmos_check_the_same_registry(
    tmp_path, model, cosmos_model, registry
):
    saros, cosmos = saros_embodiment(model), cosmos_embodiment(cosmos_model)
    assert saros.action_space == cosmos.action_space == "unitree19"
    entry = resolve_embodiment(registry, DOMAIN)
    saros.validate_embodiment(model, entry)
    (tmp_path / "cosmos_config.json").write_text(json.dumps(registry))
    contract = {
        "embodiment": DOMAIN,
        "embodiment_id": 12,
        "conditioning": "registry",
        "views": [c["camera_key"] for c in entry.visual["cameras"]],
    }
    cosmos.validate(cosmos_model, contract, tmp_path)
    with pytest.raises(ValueError, match="embodiment_id"):
        cosmos.validate(cosmos_model, {**contract, "embodiment_id": 11}, tmp_path)
    cosmos_model["unitree_urdf_path"] = str(tmp_path / "missing.urdf")
    with pytest.raises(FileNotFoundError, match="Unitree G1-D URDF"):
        cosmos.validate(cosmos_model, contract, tmp_path)


def test_rejects_shifted_commands_and_swapped_camera_order(model, registry):
    entry = resolve_embodiment(registry, DOMAIN)
    validate = saros_embodiment(model).validate_embodiment
    entry.action["source"]["same_row_command"] = False
    with pytest.raises(ValueError, match="same_row_command"):
        validate(model, entry)
    entry.action["source"]["same_row_command"] = True
    entry.visual["cameras"].reverse()
    with pytest.raises(ValueError, match="cameras"):
        validate(model, entry)


def test_history_uses_recorded_targets_relative_to_the_last_observed_joints(
    model, registry
):
    adapter = build_saros_adapter(model, registry)
    start, anchor = torch.zeros(20), torch.zeros(20)
    anchor[0], anchor[7] = math.pi / 2, -math.pi / 2
    recorded = torch.zeros((1, 21))
    recorded[0, 14:] = torch.tensor([0.4, 0.8, 1.0, 2.0, 3.0, -0.7, 0.1])
    context = WorldModelContext(
        condition_observations=[{"states": start}, {"states": anchor}],
        metadata={
            "unitree_recorded_commands": recorded,
            "unitree_waist_pitch_target": -0.7,
        },
    )
    result = {}
    adapter.prepare_history(context, result, torch.zeros((1, 19)))
    torch.testing.assert_close(result["history_states"], torch.stack([start, anchor]))
    left = [-1, -1, 0, 0, -1, 0, 1, 0, 0, 0.4]
    right = [-1, 1, 0, 0, 1, 0, -1, 0, 0, 0.8]
    expected = torch.tensor(left + right + [1.0, 2.0, 3.0, -0.7, 0.1])
    torch.testing.assert_close(result["history_actions"], expected[None])
    pose = adapter.action_reference(anchor, True).reshape(2, 7)
    torch.testing.assert_close(
        pose[:, :3],
        torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]),
        check_dtype=False,
    )
    torch.testing.assert_close(
        pose[:, 3:],
        torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, -1.0, 1.0]]) / math.sqrt(2),
        check_dtype=False,
    )
    # After the first chunk the recorded commands in metadata are stale.
    context.metadata["step_count"] = 20
    history = torch.zeros((1, 19))
    adapter.prepare_history(context, result, history)
    torch.testing.assert_close(
        result["history_actions"], adapter.adapt_actions([context], history[None])[0]
    )


def test_both_models_send_the_same_25_channels_and_return_native_states(
    tmp_path, model, cosmos_model, registry
):
    saros = build_saros_adapter(model, registry)
    cosmos = cosmos_embodiment(cosmos_model).adapter_class()(cosmos_model, {}, tmp_path)
    context = WorldModelContext(
        condition_observations=[{"states": torch.zeros(20)}],
        metadata={"unitree_waist_pitch_target": 0.2},
    )
    rollout = {}
    saros.prepare_history(context, rollout, torch.empty(0, 19))
    assert rollout["history_actions"].shape == (0, 25)
    rows = torch.arange(38, dtype=torch.float32).reshape(2, 19) / 100
    actions = saros.adapt_actions([context], rows[None])
    assert actions.shape == (1, 2, 25)
    torch.testing.assert_close(actions, cosmos.adapt_actions([context], rows[None]))
    torch.testing.assert_close(
        actions[0][:, [9, 19, 20, 21, 22, 23, 24]], wm_commands(rows, context)[:, 14:]
    )
    states = torch.arange(20, dtype=torch.float32)[None]
    for adapter, key in ((saros, "wan_native_states"), (cosmos, PREDICTED_STATES)):
        obs = {key: states}
        adapter.decode_observations([obs], [context])
        torch.testing.assert_close(obs["states"], states)
