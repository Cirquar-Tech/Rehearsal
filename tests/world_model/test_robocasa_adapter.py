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

"""Schema, state feedback and OSC cumulative action tests without GPU weights."""

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from _fakes.robocasa import (
    executed_rows,
    make_robocasa_config,
    native_state,
    observation,
)
from _fakes.saros import embodiment_entry, write_saros_sidecar

from rehearsal.core.observation import IMAGES
from rehearsal.core.world_model import WorldModelRolloutRequest
from rehearsal.core.world_model_io import WorldModelContext, WorldModelPrediction
from rehearsal.embodiments import get_embodiment
from rehearsal.embodiments.robocasa.actions import executed_osc12
from rehearsal.embodiments.robocasa.poses import yaw_only_base
from rehearsal.embodiments.robocasa.saros_adapter import RoboCasaWanAdapter
from rehearsal.embodiments.robocasa.saros_contract import CAMERAS
from rehearsal.world_models.saros.bridge import SarosRolloutBridge
from rehearsal.world_models.saros.contract import validate_saros_config
from rehearsal.world_models.saros.core.data.osc_cumulative import (
    encode_osc_cumulative_actions,
)
from rehearsal.world_models.saros.model import WanWorldModel


def _batched_images(observation):
    """One frame's cameras as a batch of one, as a world model emits them."""
    return {
        camera: torch.as_tensor(observation[IMAGES][camera]).reshape(1, 256, 256, 3)
        for camera in CAMERAS
    }


def test_embodiment_accepts_square_native_rgb_without_altering_sidecar(tmp_path):
    cfg, payload = make_robocasa_config(tmp_path)
    before = Path(cfg["saros_config_path"]).read_bytes()
    assert validate_saros_config(cfg, condition_length=5, target_length=20) == payload
    assert Path(cfg["saros_config_path"]).read_bytes() == before
    cfg["image_size"] = [128, 128]
    with pytest.raises(ValueError, match="image_size"):
        validate_saros_config(cfg, condition_length=5, target_length=20)


def _write(cfg, payload):
    write_saros_sidecar(cfg, payload)


def test_robot_embodiment_serves_robocasa_through_its_sources(tmp_path):
    """One embodiment per robot: the adapter serves the robot's own name."""
    cfg, payload = make_robocasa_config(tmp_path)
    embodiment_entry(payload).update(
        sources=[{"name": "eval", "dataset": "robocasa_eval", "provenance": {}}]
    )
    _write(cfg, payload)
    assert validate_saros_config(cfg, condition_length=5, target_length=20) == payload


def test_embodiment_accepts_cumulative_rows_without_chunk_anchor(tmp_path):
    cfg, payload = make_robocasa_config(tmp_path)
    assert validate_saros_config(cfg, condition_length=5, target_length=20) == payload
    embodiment_entry(payload)["chunk_anchor"] = {
        "format": "absolute_eef_geometry",
        "anchor": "last_condition_frame",
    }
    _write(cfg, payload)
    with pytest.raises(ValueError, match="chunk anchor"):
        validate_saros_config(cfg, condition_length=5, target_length=20)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("unit", "minus1_to_1_ratio", "fields"),
        ("start", 6, "fields"),
        (
            "adapter",
            {"feature_key": "action.osc12", "kind": "direct_feature_v1"},
            "adapter",
        ),
    ],
)
def test_embodiment_rejects_other_action_contracts(tmp_path, field, value, match):
    cfg, payload = make_robocasa_config(tmp_path)
    action = embodiment_entry(payload)["action"]
    if field == "adapter":
        action["source"]["adapter"] = value
    else:
        action["fields"][2][field] = value
    _write(cfg, payload)
    with pytest.raises(ValueError, match=match):
        validate_saros_config(cfg, condition_length=5, target_length=20)


def test_contract_requires_a_served_domain(tmp_path):
    cfg, payload = make_robocasa_config(tmp_path)
    embodiment_entry(payload)["dataset"] = "robocasa_eval"
    _write(cfg, payload)
    cfg["domain"] = "robocasa_eval"
    with pytest.raises(ValueError, match="serves domains.*robocasa_eval"):
        validate_saros_config(cfg, condition_length=5, target_length=20)


def test_executed_rows_follow_the_simulator_gripper_and_mode_threshold():
    raw = torch.zeros(6, 12)
    raw[:, 0] = torch.tensor([-1.04, -0.5, 0.0, 0.3, 0.5, 1.04])
    raw[:, 7:11] = 0.25
    raw[:, 6] = raw[:, 11] = torch.tensor([-1.0, 0.0, 0.49, 0.4999999, 0.5, 0.97])
    original = raw.clone()
    executed = executed_osc12(raw)
    expected = torch.tensor([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0])
    torch.testing.assert_close(executed[:, 6], expected)
    torch.testing.assert_close(executed[:, 11], expected)
    # Arm inputs are not clipped here; the controller clips them itself.
    torch.testing.assert_close(executed[:, :6], raw[:, :6])
    torch.testing.assert_close(executed[:, 7:11], raw[:, 7:11])
    torch.testing.assert_close(raw, original)
    convert = get_embodiment("robocasa").action_converter("executed_osc12")
    torch.testing.assert_close(convert(raw), executed)


def test_history_is_encoded_like_a_training_clip(tmp_path):
    cfg, payload = make_robocasa_config(tmp_path)
    adapter = RoboCasaWanAdapter(cfg, payload)
    rows = executed_rows(4, gripper=1.0)
    context = WorldModelContext(
        condition_observations=[observation(i) for i in range(5)],
        condition_actions=list(rows),
    )
    state = {}
    adapter.prepare_history(context, state, rows)
    assert state["history_states"].shape == (5, 16)
    future = executed_rows(20)
    clip = encode_osc_cumulative_actions(
        torch.cat((rows, future)).numpy(),
        state["history_states"].numpy(),
        condition_frame_length=5,
    )
    assert np.array_equal(state["history_actions"].numpy(), clip[:4])
    encoded = adapter.adapt_actions([context], future[None])
    assert np.array_equal(encoded[0].numpy(), clip[4:])
    first = WorldModelContext(condition_observations=[observation()])
    state = {}
    adapter.prepare_history(first, state, torch.empty((0, 12)))
    assert state["history_actions"].shape == (0, 15)


def test_executed_rows_drive_wan_and_carry_into_the_next_chunk(tmp_path):
    cfg, _ = make_robocasa_config(tmp_path)

    class Bridge(torch.nn.Module):
        def rollout_step(self, *, states, actions):
            self.states = copy.deepcopy(states)
            assert actions.shape == (1, 20, 15)
            self.actions = actions.clone()
            start = round(states["history_states"][0, -1, 0].item() * 100)
            obs = []
            for i in range(1, 21):
                item = {IMAGES: _batched_images(observation(start + i))}
                item["wan_native_states"] = native_state(start + i).unsqueeze(0)
                obs.append(item)
            return WorldModelPrediction(observations=obs)

    cfg.update(condition_length=5, target_length=20)  # the worker runtime cfg
    bridge = Bridge()
    model = WanWorldModel(cfg, rollout_bridge=bridge)
    recorded = executed_rows(4, gripper=1.0, mode=-1.0)
    initial = WorldModelContext(
        condition_observations=[observation(i) for i in range(5)],
        condition_actions=list(recorded),
        task_description="open the cabinet",
        metadata={"task": "ArrangeBreadBasket"},
    )
    raw = torch.zeros(1, 20, 12)
    raw[..., 0] = 1.5
    raw[..., 6] = torch.linspace(-1, 1, 20)
    raw[..., 11] = 0.49
    # The env worker steps the model in its declared space.
    executed = executed_osc12(raw)
    first = model.rollout(
        WorldModelRolloutRequest.from_policy_actions([initial], raw, executed_osc12)
    )
    expected = encode_osc_cumulative_actions(
        torch.cat((recorded, executed[0])).numpy(),
        torch.stack([native_state(i) for i in range(5)]).numpy(),
        condition_frame_length=5,
    )
    assert np.array_equal(bridge.states["history_actions"][0].numpy(), expected[:4])
    assert np.array_equal(bridge.actions[0].numpy(), expected[4:])
    # Next contexts keep the policy's raw rows.
    nxt = first.next_contexts[0]
    torch.testing.assert_close(torch.stack(nxt.condition_actions), raw[0, 16:])
    assert first.observations[-1]["states"].shape == (1, 16)
    assert tuple(first.observations[-1][IMAGES]) == CAMERAS
    model.rollout(
        WorldModelRolloutRequest.from_policy_actions(
            first.next_contexts, raw, executed_osc12
        )
    )
    # History re-encodes the same executed rows against the predicted frames.
    assert bridge.states["history_actions"].shape == (1, 4, 15)
    torch.testing.assert_close(
        bridge.states["history_actions"][0, :, 9:], executed[0, 16:][:, 6:]
    )
    assert bridge.states["history_states"][0, -1, 0] == pytest.approx(0.24)
    # The next chunk conditions on predicted frames 20..24, in Saros view order.
    assert model.cameras == CAMERAS
    assert bridge.states["history_frames"].shape == (1, 5, 3, 256, 256, 3)
    for time in range(5):
        for view in range(3):
            assert (
                bridge.states["history_frames"][0, time, view] == 20 + time + view
            ).all()


def test_bridge_passes_no_reference_for_cumulative_rows(tmp_path):
    cfg, _ = make_robocasa_config(tmp_path)
    bridge = object.__new__(SarosRolloutBridge)
    bridge.cfg = cfg
    bridge.adapter = RoboCasaWanAdapter(cfg, {})
    bridge.condition_length, bridge.target_length = 5, 20
    bridge.height = bridge.width = 256
    bridge.domain = cfg["domain"]
    bridge.views = []
    bridge.num_inference_steps, bridge.sigma_shift = 50, 5.0
    from rehearsal.world_models.saros.serving.contract import SarosBranch

    bridge._branch_type = SarosBranch
    branch = bridge._branch(
        0,
        frames=torch.arange(3, dtype=torch.uint8)
        .reshape(1, 1, 3, 1, 1, 1)
        .expand(1, 5, 3, 256, 256, 3)
        .contiguous(),
        history_actions=torch.zeros(1, 4, 15),
        history_mask=torch.ones(1, 4, dtype=torch.bool),
        native_states=torch.stack([native_state()] * 5)[None],
        state_mask=torch.ones(1, 5, dtype=torch.bool),
        future=torch.zeros(1, 20, 15),
        tasks=["open the cabinet"],
        seeds=[0],
    )
    assert branch.reference_pose_xyzw is None
    # Explicit [B,C,V,H,W,3] history becomes the request's [V,C,H,W,3].
    assert branch.condition_images.shape == (3, 5, 256, 256, 3)
    for view in range(3):
        assert (branch.condition_images[view] == view).all()
    assert branch.actions.shape == (24, 15)


def test_yaw_only_base_keeps_the_heading_and_zeroes_roll_and_pitch():
    generator = torch.Generator().manual_seed(0)
    yaw = (torch.rand(64, generator=generator) * 2 - 1) * torch.pi
    native = torch.rand(64, 16, generator=generator)
    zero = torch.zeros(64)
    native[:, 10:14] = torch.stack(
        (zero, zero, torch.sin(yaw / 2), torch.cos(yaw / 2)), -1
    )
    # Saros returns roll and pitch with errors of about 3e-3; a quaternion's
    # sign is free.
    noisy = native.clone()
    noisy[:, 10:12] += (torch.rand(64, 2, generator=generator) * 2 - 1) * 3e-3
    noisy[::2, 10:14] *= -1

    fixed = yaw_only_base(noisy)

    assert torch.equal(fixed[:, 10:12], torch.zeros(64, 2))
    assert torch.equal(fixed[:, :10], noisy[:, :10])
    assert torch.equal(fixed[:, 14:], noisy[:, 14:])
    assert torch.all(fixed[:, 13] >= 0)
    assert torch.allclose(fixed[:, 10:14].norm(dim=-1), torch.ones(64), atol=1e-6)
    assert torch.allclose(2 * torch.atan2(fixed[:, 12], fixed[:, 13]), yaw, atol=1e-4)
    assert torch.allclose(yaw_only_base(native), native, atol=1e-6)


def test_native_observation_gives_the_policy_a_yaw_only_base():
    native = native_state(3).repeat(2, 1)
    native[:, 10:12] = torch.tensor([[2e-3, -3e-3], [-1e-3, 3e-3]])
    obs = {}

    RoboCasaWanAdapter(None, {}).native_observation(obs, native, batch_size=2)

    for key in ("states", "robocasa_native_states"):
        assert torch.equal(obs[key][:, 10:12], torch.zeros(2, 2))
        assert torch.equal(obs[key][:, :10], native[:, :10])
