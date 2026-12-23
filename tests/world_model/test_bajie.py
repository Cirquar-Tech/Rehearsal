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

"""BAJIE on Saros: FK targets, chunk anchoring by field name, native states."""

import json

import numpy as np
import pytest
import torch
from _fakes.bajie import (
    ACTION_FIELDS,
    AXES,
    JOINTS,
    LIFT_AND_PITCH,
    make_bajie_config,
    native_state,
    synthetic_urdf,
)
from scipy.spatial.transform import Rotation

from rehearsal.core.world_model import WorldModelRolloutRequest
from rehearsal.core.world_model_io import WorldModelContext, WorldModelPrediction
from rehearsal.embodiments import get_embodiment
from rehearsal.embodiments.bajie.actions import (
    POLICY_STATE_INDICES,
    action_columns,
    anchored_actions,
)
from rehearsal.embodiments.bajie.kinematics import BAJIEKinematics
from rehearsal.embodiments.bajie.saros_adapter import BAJIESarosAdapter
from rehearsal.embodiments.bajie.saros_contract import NATIVE_STATE
from rehearsal.world_models.saros.contract import validate_saros_config
from rehearsal.world_models.saros.model import WanWorldModel


@pytest.fixture
def kinematics(tmp_path):
    return BAJIEKinematics(synthetic_urdf(tmp_path))


def _pose_matrix(pose):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def _rpy(roll, pitch, yaw):
    """URDF's fixed-axis roll-pitch-yaw rotation, written out."""
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _transform(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, translation
    return matrix


def test_fk_ends_at_objects_link_past_the_fixed_gripper_offsets(kinematics):
    # The synthetic arm by hand: six revolute joints at xyz 0.05 0.02 0.1,
    # rpy 0.1 0 0, then gripper_link (z 0.06) and objects_link (z 0.1,
    # pitch -1.2). The lift joint above arm_base_link is not in the chain.
    expected = np.eye(4)
    for joint, axis in zip(JOINTS, AXES, strict=True):
        expected = expected @ _transform(_rpy(0.1, 0, 0), [0.05, 0.02, 0.1])
        axis = np.array([float(value) for value in axis.split()])
        expected = expected @ _transform(
            Rotation.from_rotvec(axis * joint).as_matrix(), np.zeros(3)
        )
    expected = expected @ _transform(np.eye(3), [0, 0, 0.06])
    expected = expected @ _transform(_rpy(0, -1.2, 0), [0, 0, 0.1])
    np.testing.assert_allclose(
        _pose_matrix(kinematics.poses(JOINTS)), expected, atol=1e-12
    )
    assert kinematics.poses(np.zeros((0, 6))).shape == (0, 7)
    assert kinematics.poses(np.stack([JOINTS] * 3)).shape == (3, 7)


def test_the_urdf_must_hold_the_arm_chain(tmp_path):
    path = synthetic_urdf(tmp_path)
    path.write_text(path.read_text().replace('name="joint3"', 'name="elbow"'))
    with pytest.raises(ValueError, match=r"joint1\.\.joint6"):
        BAJIEKinematics(path)
    path.write_text(path.read_text().replace("objects_link", "tool_link"))
    with pytest.raises(ValueError, match="arm_base_link -> objects_link"):
        BAJIEKinematics(path)


def test_eef_body12_is_the_fk_pose_and_the_other_commands(tmp_path, kinematics):
    cfg, _ = make_bajie_config(tmp_path)
    convert = get_embodiment("bajie").action_converter("eef_body12", cfg)
    actions = torch.tensor(
        [[*JOINTS, 0.8, 0.3, -0.2, 0.05, 0.0], [*(JOINTS + 0.1), 0.1, 0, 0, 0, 0]],
        dtype=torch.float32,
    )
    rows = convert(actions[None])
    assert rows.shape == (1, 2, 12) and rows.dtype == torch.float32
    np.testing.assert_allclose(
        rows[0, :, :7], kinematics.poses(actions[:, :6].numpy()), atol=1e-6
    )
    np.testing.assert_array_equal(rows[0, :, 7:], actions[:, 6:])
    assert convert(torch.empty(0, 11)).shape == (0, 12)


def test_sidecar_fields_are_filled_by_name():
    sidecar = {"dim": 14, "fields": _sidecar_fields(ACTION_FIELDS)}
    np.testing.assert_array_equal(action_columns(sidecar), range(14))
    extended = {"dim": 16, "fields": _sidecar_fields(ACTION_FIELDS + LIFT_AND_PITCH)}
    np.testing.assert_array_equal(action_columns(extended), range(16))
    # Only the head pitch, in another order: the policy fills it from its row.
    reordered = _sidecar_fields(
        (ACTION_FIELDS[0], ACTION_FIELDS[1], LIFT_AND_PITCH[1], ACTION_FIELDS[2])
    )
    np.testing.assert_array_equal(
        action_columns({"dim": 11, "fields": reordered}), [*range(9), 15, 9]
    )
    with pytest.raises(ValueError, match="fill no world-model action field"):
        action_columns(
            {
                "dim": 15,
                "fields": _sidecar_fields((*ACTION_FIELDS, ("torso", 1, "m", None))),
            }
        )
    with pytest.raises(ValueError, match="right_gripper_command"):
        action_columns({"dim": 9, "fields": _sidecar_fields(ACTION_FIELDS[:2])})
    wrong = _sidecar_fields(ACTION_FIELDS)
    wrong[3]["size"] = 2
    with pytest.raises(ValueError, match="body_velocity"):
        action_columns({"dim": 13, "fields": wrong})


def _sidecar_fields(entries):
    fields, start = [], 0
    for name, size, unit, rotation in entries:
        fields.append(
            {
                "name": name,
                "start": start,
                "size": size,
                "unit": unit,
                "rotation": rotation,
            }
        )
        start += size
    return fields


def test_targets_are_relative_to_the_observed_pose(kinematics):
    native = native_state(kinematics, JOINTS)
    pose = kinematics.poses(JOINTS)
    moved = kinematics.poses(JOINTS + 0.05)
    rows = np.stack(
        [
            np.r_[pose, 0.9, 0.4, -0.3, 0.02, 0.01],
            np.r_[moved, 0.1, 0.0, 0.2, 0.0, 0.0],
        ]
    )
    columns = action_columns(
        {"dim": 16, "fields": _sidecar_fields(ACTION_FIELDS + LIFT_AND_PITCH)}
    )
    actions = anchored_actions(rows, native, columns)
    assert actions.dtype == np.float32 and actions.shape == (2, 16)
    # At the observed pose: no translation, the identity rotation.
    np.testing.assert_allclose(actions[0, :9], [0, 0, 0, 1, 0, 0, 0, 1, 0], atol=1e-6)
    np.testing.assert_allclose(actions[0, 9:], [0.9, 0.4, 0, 0, -0.3, 0.02, 0.01])
    relative = np.linalg.inv(_pose_matrix(pose)) @ _pose_matrix(moved)
    np.testing.assert_allclose(actions[1, :3], relative[:3, 3], atol=1e-6)
    np.testing.assert_allclose(
        actions[1, 3:9], np.r_[relative[:3, 0], relative[:3, 1]], atol=1e-6
    )
    # A sidecar that names no lift or head pitch drops those two.
    current = anchored_actions(
        rows,
        native,
        action_columns({"dim": 14, "fields": _sidecar_fields(ACTION_FIELDS)}),
    )
    np.testing.assert_array_equal(current, actions[:, :14])
    assert anchored_actions(rows[:0], native, columns).shape == (0, 16)


def _context(kinematics, joints, *, frames=5):
    observations = [
        {
            "states": torch.zeros(1, 11),
            "extras": {
                NATIVE_STATE: torch.from_numpy(
                    native_state(kinematics, joints + 0.01 * step)
                )[None]
            },
            "images": {
                camera: torch.zeros(1, 240, 320, 3, dtype=torch.uint8)
                for camera in ("head", "right_wrist")
            },
        }
        for step in range(frames)
    ]
    actions = torch.tensor([*joints, 0.5, 0.1, 0.0, 0.0, 0.0], dtype=torch.float32)
    return WorldModelContext(
        condition_observations=observations,
        condition_actions=[actions] * (frames - 1),
        task_description="pass me a can of cola",
        metadata={"step_count": 0},
    )


def test_adapter_reads_the_native_state_for_history_and_the_reference(
    tmp_path, kinematics
):
    cfg, payload = make_bajie_config(tmp_path)
    adapter = BAJIESarosAdapter(cfg, payload)
    assert adapter.embodiment_id == 0
    context = _context(kinematics, JOINTS)
    native = adapter.native_track(context)
    assert native.shape == (5, 28)
    history = torch.from_numpy(
        np.c_[
            kinematics.poses(np.stack([JOINTS] * 4)),
            np.tile([0.5, 0.1, 0, 0, 0], (4, 1)),
        ]
    ).float()
    state = {}
    adapter.prepare_history(context, state, history)
    assert state["history_states"].shape == (5, 28)
    np.testing.assert_allclose(
        state["history_actions"],
        anchored_actions(history.numpy(), native[-1].numpy(), np.arange(14)),
    )
    single = _context(kinematics, JOINTS, frames=1)
    adapter.prepare_history(single, state, torch.empty(0, 12))
    assert state["history_actions"].shape == (0, 14)
    reference = adapter.action_reference(native[-1], True)
    np.testing.assert_array_equal(reference, native[-1, :7])
    with pytest.raises(ValueError, match="valid observed"):
        adapter.action_reference(native[-1], False)


def test_predicted_native_states_carry_the_policy_state(tmp_path, kinematics):
    cfg, payload = make_bajie_config(tmp_path)
    adapter = BAJIESarosAdapter(cfg, payload)
    native = torch.arange(56, dtype=torch.float32).reshape(2, 28)
    observations = [{"wan_native_states": native}]
    adapter.decode_observations(observations, [None, None])
    (observation,) = observations
    assert observation["states"].tolist() == [
        [float(i) for i in POLICY_STATE_INDICES],
        [28.0 + i for i in POLICY_STATE_INDICES],
    ]
    assert torch.equal(observation["extras"][NATIVE_STATE], native)
    with pytest.raises(ValueError, match="28"):
        adapter.decode_observations([{"wan_native_states": native[:, :16]}], [None] * 2)


def test_model_rollout_sends_anchored_rows_and_returns_policy_states(
    tmp_path, kinematics
):
    cfg, _ = make_bajie_config(tmp_path)
    cfg.update(condition_length=5, target_length=20, num_frames=25)
    convert = get_embodiment("bajie").action_converter("eef_body12", cfg)
    context = _context(kinematics, JOINTS)
    predicted = torch.from_numpy(native_state(kinematics, JOINTS + 0.02))
    sent = {}

    class Bridge:
        def rollout_step(self, *, states, actions):
            sent.update(states=states, actions=actions)
            return WorldModelPrediction(
                observations=[{"wan_native_states": predicted[None]}] * 20
            )

    model = WanWorldModel(cfg, rollout_bridge=Bridge())
    commands = torch.tensor([*JOINTS, 0.7, 0.2, -0.1, 0.03, 0.0]).repeat(1, 20, 1)
    request = WorldModelRolloutRequest.from_policy_actions(
        [context], commands, convert=convert
    )
    output = model.rollout(request)
    assert sent["actions"].shape == (1, 20, 14)
    assert sent["states"]["history_states"].shape == (1, 5, 28)
    assert sent["states"]["history_actions"].shape == (1, 4, 14)
    assert bool(sent["states"]["history_action_valid_mask"].all())
    # Body commands: forward velocity, no lateral or vertical velocity, yaw rate.
    np.testing.assert_allclose(sent["actions"][0, :, 9:], [[0.7, 0.2, 0, 0, -0.1]] * 20)
    np.testing.assert_allclose(
        output.final_obs["states"], predicted[list(POLICY_STATE_INDICES)][None]
    )
    assert output.next_contexts[0].metadata["step_count"] == 20


def test_sidecar_contract_is_checked_at_startup(tmp_path):
    cfg, payload = make_bajie_config(tmp_path)
    validate_saros_config(cfg, condition_length=5, target_length=20)
    for change, message in (
        (
            lambda e: e["state"]["fields"][1].update(rotation="quaternion_wxyz"),
            "native state",
        ),
        (
            lambda e: e["state"]["fields"][2].update(unit="native_gripper_position"),
            "native state",
        ),
        (
            lambda e: e["action"]["fields"][2].update(unit="native_gripper_position"),
            "right_gripper_command.*native_gripper_ratio",
        ),
        (
            lambda e: e["action"]["fields"][2].pop("unit"),
            "right_gripper_command.*native_gripper_ratio",
        ),
        (lambda e: e["action"]["fields"][4].update(name="body_turn"), "body_turn"),
        (lambda e: e["chunk_anchor"].update(arm_names=["left"]), "arm_names"),
        (lambda e: e.update(fps=30.0), "fps"),
    ):
        broken = json.loads(json.dumps(payload))
        change(broken["embodiments"]["embodiments"][0])
        with open(cfg["saros_config_path"], "w") as stream:
            json.dump(broken, stream)
        with pytest.raises(ValueError, match=message):
            validate_saros_config(cfg, condition_length=5, target_length=20)
