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

"""RoboDojo pose feedback: branch continuity, target timing, strict and truncating failures."""

import copy

import numpy as np
import pytest
import torch
from _fakes.robodojo import synthetic_geometry

from rehearsal.core.world_model_io import WorldModelContext, advance_contexts
from rehearsal.embodiments.aloha_realworld.actions import endpose_to_reference_actions
from rehearsal.embodiments.robodojo.embodiment import NATIVE_STATE
from rehearsal.embodiments.robodojo.kinematics import RoboDojoKinematics
from rehearsal.embodiments.robodojo.saros_adapter import RoboDojoSarosAdapter
from rehearsal.embodiments.robodojo.saros_contract import geometry_identity


@pytest.fixture
def geometry(tmp_path):
    return synthetic_geometry(tmp_path)


def adapter_for(geometry):
    adapter = RoboDojoSarosAdapter.__new__(RoboDojoSarosAdapter)
    adapter.kinematics = RoboDojoKinematics(geometry)
    adapter.ik = {
        "position_tolerance": 1e-5,
        "rotation_tolerance": 1e-4,
        "max_joint_step": 0.5,
        "max_nfev": 100,
        "max_restarts": 8,
    }
    return adapter


def test_fk_ik_continuity_and_rejects_unreachable(geometry):
    kin = RoboDojoKinematics(geometry)
    seed = np.array([0.2, -0.3, 0.5, 0.2, -0.3, 0.2, 0.4] * 2)
    target = seed.copy()
    target[:6] += 0.015
    target[7:13] -= 0.02
    native = kin.forward(target)
    recovered, residual = kin.inverse(native, seed, **adapter_for(geometry).ik)
    np.testing.assert_allclose(recovered, target, atol=2e-4)
    assert residual[:, 0].max() < 1e-5
    assert recovered[6] == pytest.approx(0.4)
    native[0] += 5
    with pytest.raises(ValueError, match="residual"):
        kin.inverse(native, seed, **adapter_for(geometry).ik)
    native[3:7] = 0
    with pytest.raises(ValueError, match="zero quaternion"):
        kin.inverse(native, seed, **adapter_for(geometry).ik)


def test_sidecar_requires_one_urdf_for_both_arms():
    with pytest.raises(ValueError, match="one shared URDF for both ARX-X5 arms"):
        geometry_identity({}, {"source": {"kinematics": []}})


def test_sidecar_chain_and_rigid_base_are_required(geometry):
    state = {
        "source": {
            "kinematics": [{"base_link": "base_link", "tip_link": "wrong"}],
            "base_transforms": geometry["base_transforms"],
        }
    }
    cfg = {"robodojo_urdf_path": geometry["urdf_path"]}
    with pytest.raises(ValueError, match="tip_link"):
        geometry_identity(cfg, state)
    state["source"]["kinematics"][0]["tip_link"] = "link6"
    assert (
        geometry_identity(cfg, state)["base_transforms"] == geometry["base_transforms"]
    )
    state["source"]["base_transforms"]["left"][0][0] = 7
    with pytest.raises(ValueError, match="base transform"):
        geometry_identity(cfg, state)


def test_solve_returns_the_closest_bounded_pose_and_the_failure(geometry):
    kin = RoboDojoKinematics(geometry)
    options = adapter_for(geometry).ik
    seed = np.array([0.2, -0.3, 0.5, 0.2, -0.3, 0.2, 0.4] * 2)
    target = seed.copy()
    target[:6] += 0.015
    native = kin.forward(target)
    joints, residual, failure = kin.solve(native, seed, **options)
    assert failure is None
    np.testing.assert_array_equal(joints, kin.inverse(native, seed, **options)[0])
    native[8] += 5  # the right arm cannot reach it
    joints, residual, failure = kin.solve(native, seed, **options)
    assert failure["arm"] == 1
    assert failure["residual"] == pytest.approx(residual[1].tolist())
    assert residual[1, 0] > 4 and residual[0, 0] < 1e-5
    assert np.isfinite(joints).all()
    assert np.max(np.abs(joints - seed)) <= options["max_joint_step"] + 1e-6
    np.testing.assert_allclose(joints[:6], target[:6], atol=2e-4)
    with pytest.raises(ValueError, match="arm=1 residual"):
        kin.inverse(native, seed, **options)


def _two_branch_chunk(adapter, frames=3):
    initial = np.array([0.2, -0.3, 0.5, 0.2, -0.3, 0.2, 0.4] * 2, dtype=np.float32)
    starts = [initial, initial + 0.1]
    contexts = [
        WorldModelContext(
            condition_observations=[
                {
                    "states": torch.from_numpy(s)[None],
                    "extras": {
                        NATIVE_STATE: torch.from_numpy(adapter.kinematics.forward(s))[
                            None
                        ]
                    },
                }
            ],
            metadata={"step_count": 0},
        )
        for s in starts
    ]
    expected = [np.stack([s + (i + 1) * 0.005 for s in starts]) for i in range(frames)]
    natives = [adapter.kinematics.forward(q) for q in expected]
    natives[1][1, 0] += 5  # branch 1, frame 1: the left arm cannot follow
    predictions = [{"wan_native_states": torch.from_numpy(n)} for n in natives]
    return contexts, predictions, expected


def test_strict_ik_failure_names_the_frame_and_branch(geometry):
    adapter = adapter_for(geometry)
    contexts, predictions, _ = _two_branch_chunk(adapter)
    with pytest.raises(ValueError, match="frame=1, branch=1: RoboDojo IK arm=0"):
        adapter.decode_observations(predictions, contexts)


def test_truncate_ends_only_the_branch_the_arm_cannot_follow(geometry, caplog):
    adapter = adapter_for(geometry)
    adapter.on_failure = "truncate"
    contexts, predictions, expected = _two_branch_chunk(adapter)
    with caplog.at_level("WARNING"):
        decoded = adapter.decode_observations(predictions, contexts)
    assert decoded.truncations.tolist() == [False, True]
    assert decoded.stats["ik_failed_branches"] == 1.0
    assert decoded.stats["ik_position_residual_max"] > 4
    assert "frame=1, branch=1, arm=0" in caplog.text
    for observation, joints in zip(predictions, expected, strict=True):
        assert observation["states"].shape == (2, 14)
        assert torch.isfinite(observation["states"]).all()
        # The other branch decodes as without the failure.
        np.testing.assert_allclose(observation["states"][0], joints[0], atol=3e-4)
    # The failed frame keeps the closest pose within one joint step of its seed.
    step = (predictions[1]["states"][1] - predictions[0]["states"][1]).abs().max()
    assert step <= adapter.ik["max_joint_step"] + 1e-6
    residual = predictions[1]["extras"]["robodojo_ik_residual"]
    assert residual[1, 0, 0] > 4 and residual[0, 0, 0] < 1e-3


def test_truncate_reports_nothing_when_every_branch_decodes(geometry):
    adapter = adapter_for(geometry)
    adapter.on_failure = "truncate"
    contexts, predictions, _ = _two_branch_chunk(adapter)
    predictions[1]["wan_native_states"] = torch.from_numpy(
        adapter.kinematics.forward(
            np.stack(
                [
                    s + 0.01
                    for s in (
                        c.condition_observations[-1]["states"][0].numpy()
                        for c in contexts
                    )
                ]
            )
        )
    )
    decoded = adapter.decode_observations(predictions, contexts)
    assert decoded.truncations is None
    assert decoded.stats["ik_failed_branches"] == 0.0
    assert decoded.stats["ik_position_residual_max"] < 1e-3


def test_two_chunks_use_predicted_states_and_branch_local_seeds(geometry):
    adapter = adapter_for(geometry)
    initial = np.array([0.2, -0.3, 0.5, 0.2, -0.3, 0.2, 0.4] * 2, dtype=np.float32)
    starts = [initial, initial + 0.1]
    contexts = [
        WorldModelContext(
            condition_observations=[
                {
                    "states": torch.from_numpy(s)[None],
                    "extras": {
                        NATIVE_STATE: torch.from_numpy(adapter.kinematics.forward(s))[
                            None
                        ]
                    },
                }
            ],
            metadata={"step_count": 0, "robodojo_recorded_targets": []},
        )
        for s in starts
    ]
    frozen = copy.deepcopy(contexts)
    for _ in range(2):
        expected = [np.stack([s + (i + 1) * 0.005 for s in starts]) for i in range(6)]
        predictions = [
            {"wan_native_states": torch.from_numpy(adapter.kinematics.forward(q))}
            for q in expected
        ]
        adapter.decode_observations(predictions, contexts)
        for observation, joints in zip(predictions, expected, strict=True):
            np.testing.assert_allclose(observation["states"], joints, atol=3e-4)
            np.testing.assert_allclose(
                observation["extras"][NATIVE_STATE], adapter.kinematics.forward(joints)
            )
        # Deliberately unrelated commands: copying these into states would fail.
        commands = torch.full((2, 6, 14), 0.9)
        contexts = advance_contexts(contexts, commands, predictions, 5)
        history = adapter.kinematics.forward(commands[0, :4].numpy())
        state = {}
        adapter.prepare_history(contexts[0], state, commands[0, :4])
        expected_actions = endpose_to_reference_actions(
            history.reshape(-1, 2, 8),
            adapter.native_track(contexts[0])[-1].reshape(2, 8).numpy(),
        )
        np.testing.assert_allclose(state["history_actions"], expected_actions)
        starts = expected[-1]
    assert frozen[0].metadata["step_count"] == 0
    np.testing.assert_array_equal(
        frozen[0].condition_observations[0]["states"], initial[None]
    )


def test_prepared_history_targets_are_not_shifted_again(geometry):
    adapter = adapter_for(geometry)
    q = np.zeros(14, dtype=np.float32)
    native = adapter.kinematics.forward(q)
    targets = np.tile(native, (4, 1))
    targets[:, 0] += np.arange(4) * 0.1
    context = WorldModelContext(
        condition_observations=[{"extras": {NATIVE_STATE: torch.from_numpy(native)}}]
        * 5,
        metadata={"step_count": 0, "robodojo_recorded_targets": targets.tolist()},
    )
    state = {}
    adapter.prepare_history(context, state, torch.zeros(4, 14))
    np.testing.assert_allclose(
        state["history_actions"],
        endpose_to_reference_actions(targets.reshape(4, 2, 8), native.reshape(2, 8)),
    )
    assert state["history_states"].shape == (5, 16)


def test_model_rollout_routes_native_eef_through_ik(tmp_path):
    from _fakes.robodojo import make_robodojo_config

    from rehearsal.core.world_model import WorldModelRolloutRequest
    from rehearsal.core.world_model_io import WorldModelPrediction
    from rehearsal.world_models.saros.model import WanWorldModel

    cfg, payload = make_robodojo_config(tmp_path)
    cfg.update(condition_length=5, target_length=20, num_frames=25)
    initial = torch.tensor([0.2, -0.3, 0.5, 0.2, -0.3, 0.2, 0.4] * 2)
    native = RoboDojoSarosAdapter(cfg, payload).kinematics.targets(initial)
    contexts = [
        WorldModelContext(
            condition_observations=[
                {
                    "states": initial[None],
                    "extras": {NATIVE_STATE: native[None]},
                    "images": {
                        c: torch.zeros(1, 240, 320, 3, dtype=torch.uint8)
                        for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")
                    },
                }
            ],
            metadata={"step_count": 0},
            task_description="build a tower",
        )
    ]

    class Bridge:
        def rollout_step(self, *, states, actions):
            assert states["history_states"].shape == (1, 5, 16)
            assert actions.shape == (1, 20, 20)
            assert states["history_action_valid_mask"].sum() == 0
            return WorldModelPrediction(
                observations=[{"wan_native_states": native[None]} for _ in range(20)]
            )

    model = WanWorldModel(cfg, rollout_bridge=Bridge())
    commands = torch.ones(1, 20, 14) * 0.7
    request = WorldModelRolloutRequest.from_policy_actions(contexts, commands)
    output = model.rollout(request)
    np.testing.assert_allclose(output.final_obs["states"], initial[None], atol=1e-4)
    assert output.next_contexts[0].metadata["step_count"] == 20


def test_model_truncates_the_chunk_of_a_branch_the_arm_cannot_follow(tmp_path):
    from _fakes.robodojo import make_robodojo_config

    from rehearsal.core.world_model import WorldModelRolloutRequest
    from rehearsal.core.world_model_io import WorldModelPrediction
    from rehearsal.world_models.saros.model import WanWorldModel

    cfg, payload = make_robodojo_config(tmp_path)
    cfg.update(condition_length=5, target_length=20, num_frames=25)
    cfg["ik"]["on_failure"] = "truncate"
    initial = torch.tensor([0.2, -0.3, 0.5, 0.2, -0.3, 0.2, 0.4] * 2)
    native = RoboDojoSarosAdapter(cfg, payload).kinematics.targets(initial)
    unreachable = native.clone()
    unreachable[0] += 5
    context = WorldModelContext(
        condition_observations=[
            {
                "states": initial[None],
                "extras": {NATIVE_STATE: native[None]},
                "images": {
                    c: torch.zeros(1, 240, 320, 3, dtype=torch.uint8)
                    for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")
                },
            }
        ],
        metadata={"step_count": 0},
        task_description="build a tower",
    )

    class Bridge:
        def rollout_step(self, *, states, actions):
            frames = [torch.stack([native, native])] * 20
            frames[7] = torch.stack([native, unreachable])
            return WorldModelPrediction(
                observations=[{"wan_native_states": f} for f in frames]
            )

    model = WanWorldModel(cfg, rollout_bridge=Bridge())
    request = WorldModelRolloutRequest.from_policy_actions(
        [context, context], torch.ones(2, 20, 14) * 0.7
    )
    output = model.rollout(request)
    assert output.truncations.shape == (2, 20)
    assert output.truncations[:, :-1].sum() == 0
    assert output.truncations[:, -1].tolist() == [False, True]
    assert output.metadata["stats"]["ik_failed_branches"] == 1.0
    np.testing.assert_allclose(output.final_obs["states"][0], initial, atol=1e-4)

    cfg["ik"]["on_failure"] = "ignore"
    with pytest.raises(ValueError, match="on_failure"):
        WanWorldModel(cfg, rollout_bridge=Bridge())


def test_multistart_recovers_a_reachable_pose_from_a_singular_seed():
    kin = RoboDojoKinematics.__new__(RoboDojoKinematics)
    kin.lower, kin.upper = np.full(6, -1.0), np.full(6, 1.0)

    def pose(joints, arm):
        del arm
        result = np.eye(4)
        result[0, 3] = joints[0] ** 2
        return result

    kin._arm_pose = pose
    native = np.array([0.04, 0, 0, 1, 0, 0, 0, 0.5] * 2, dtype=np.float32)
    seed = np.zeros(14)
    options = {
        "position_tolerance": 0.002,
        "rotation_tolerance": 0.01,
        "max_joint_step": 0.5,
        "max_nfev": 100,
    }
    with pytest.raises(ValueError, match="diagnostics="):
        kin.inverse(native, seed, max_restarts=0, **options)
    joints, residual = kin.inverse(native, seed, max_restarts=4, **options)
    assert np.max(residual[:, 0]) < options["position_tolerance"]
    assert np.max(residual[:, 1]) < options["rotation_tolerance"]
    np.testing.assert_allclose(np.abs(joints[[0, 7]]), 0.2, atol=1e-3)
    assert np.max(np.abs(joints - seed)) <= 0.5
    again, _ = kin.inverse(native, seed, max_restarts=4, **options)
    np.testing.assert_array_equal(joints, again)
