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

"""RoboDojo on Cosmos3: the rows and state sent, and IK-decoded predictions."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _fakes.robodojo import make_robodojo_config, write_cosmos_checkpoint
from omegaconf import OmegaConf

from rehearsal.core.observation import IMAGES
from rehearsal.core.world_model import WorldModelRolloutRequest
from rehearsal.core.world_model_io import ROLLOUT_CHUNK_INDEX, WorldModelContext
from rehearsal.embodiments.aloha_realworld.actions import endpose_to_reference_actions
from rehearsal.embodiments.robodojo.cosmos_contract import RoboDojoCosmosAdapter
from rehearsal.embodiments.robodojo.embodiment import NATIVE_STATE
from rehearsal.embodiments.robodojo.saros_adapter import RoboDojoSarosAdapter
from rehearsal.world_models.cosmos.model import CosmosWorldModel

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
CHUNK, HEIGHT, WIDTH = 4, 24, 32
JOINTS = np.array([0.2, -0.3, 0.5, 0.2, -0.3, 0.2, 0.4] * 2, dtype=np.float32)


class _Engine:
    """Predicts the input frames and an unmoved EEF state for every step."""

    def __init__(self, checkpoint, **kwargs):
        self.calls = []
        self.sleeping = False

    def health(self):
        return {"alive": True, "responsive": True}

    def rollout(self, branches, *, num_inference_steps, sigma_shift):
        self.calls.append(list(branches))
        return [
            SimpleNamespace(
                frames=np.repeat(branch.frames[:, None], CHUNK + 1, axis=1),
                states=np.repeat(branch.state[None], CHUNK + 1, axis=0),
            )
            for branch in branches
        ]

    def shutdown(self):
        return []


@pytest.fixture
def robodojo(tmp_path):
    cfg, payload = make_robodojo_config(tmp_path)
    checkpoint = write_cosmos_checkpoint(
        tmp_path / "cosmos", payload, height=HEIGHT, width=WIDTH, chunk_length=CHUNK
    )
    cfg = OmegaConf.create(
        {
            **cfg,
            "embodiment": "robodojo",
            "view_padding_y": 0,
            "checkpoint_dir": str(checkpoint),
            "cameras": list(CAMERAS),
            "seed": 3,
            "num_inference_steps": 30,
            "sigma_shift": 5.0,
            "condition_length": 1,
            "target_length": CHUNK,
            "inference_micro_batch_size": 4,
            "serving": {
                "batching_delay_ms": 50.0,
                "reply_timeout_s": 1800.0,
                "release_memory": False,
                "warmup": True,
            },
        }
    )
    return cfg, payload, checkpoint


def _contexts(kinematics, count=2):
    contexts = []
    for branch in range(count):
        joints = JOINTS + 0.05 * branch
        observation = {
            IMAGES: {
                camera: torch.full(
                    (HEIGHT, WIDTH, 3), 10 * branch + view, dtype=torch.uint8
                )
                for view, camera in enumerate(CAMERAS)
            },
            "states": torch.from_numpy(joints)[None],
            "extras": {
                NATIVE_STATE: torch.from_numpy(kinematics.forward(joints))[None]
            },
        }
        contexts.append(
            WorldModelContext(
                condition_observations=[observation],
                condition_actions=[],
                task_description=f"task {branch}",
                metadata={ROLLOUT_CHUNK_INDEX: branch, "step_count": 0},
            )
        )
    return contexts


def test_actions_are_the_saros_anchored_eef_rows(robodojo):
    cfg, payload, checkpoint = robodojo
    contract = json.loads((checkpoint / "cosmos_wm_serving.json").read_text())
    cosmos = RoboDojoCosmosAdapter(cfg, contract, checkpoint)
    saros = RoboDojoSarosAdapter(cfg, payload)
    contexts = _contexts(cosmos.kinematics)
    rng = np.random.default_rng(0)
    joints = torch.from_numpy(
        JOINTS + rng.normal(scale=0.02, size=(2, CHUNK, 14)).astype(np.float32)
    )
    # Compute the old two-step reference independently of the shared adapter.
    targets = saros.kinematics.forward(joints.numpy())
    expected = np.stack(
        [
            endpose_to_reference_actions(
                target.reshape(-1, 2, 8),
                context.condition_observations[-1]["extras"][NATIVE_STATE]
                .reshape(2, 8)
                .numpy(),
            )
            for context, target in zip(contexts, targets, strict=True)
        ]
    )
    for adapter in (saros, cosmos):
        actual = adapter.adapt_actions(contexts, joints)
        assert actual.shape == (2, CHUNK, 20)
        np.testing.assert_array_equal(actual.numpy(), expected)
    np.testing.assert_array_equal(
        cosmos.native_state(contexts[1]),
        contexts[1]
        .condition_observations[-1]["extras"][NATIVE_STATE][0]
        .double()
        .numpy(),
    )


def test_rollout_sends_eef_rows_and_decodes_joint_states(robodojo):
    cfg, _, _ = robodojo
    engines = []

    def factory(path, **kwargs):
        engines.append(_Engine(path, **kwargs))
        return engines[-1]

    model = CosmosWorldModel(cfg, engine_factory=factory)
    contexts = _contexts(model.adapter.kinematics)
    policy = torch.from_numpy(np.repeat(JOINTS[None, None], CHUNK, axis=1).repeat(2, 0))
    output = model.rollout(
        WorldModelRolloutRequest.from_policy_actions(contexts, policy)
    )
    (branches,) = engines[0].calls
    for branch, context in zip(branches, contexts, strict=True):
        assert branch.frames.shape == (3, HEIGHT, WIDTH, 3)
        assert branch.actions.shape == (CHUNK, 20)
        np.testing.assert_array_equal(
            branch.state, context.condition_observations[-1]["extras"][NATIVE_STATE][0]
        )
    assert [branch.seed for branch in branches] == [3, 4]
    # An unmoved EEF pose decodes to the branch's joints (IK seeded with them).
    last = output.observations[-1]
    assert last["states"].shape == (2, 14)
    for branch, context in enumerate(contexts):
        np.testing.assert_allclose(
            last["states"][branch].numpy(),
            context.condition_observations[-1]["states"][0].numpy(),
            atol=1e-4,
        )
    assert last["extras"][NATIVE_STATE].shape == (2, 16)
    assert "cosmos_native_states" not in last
    assert output.truncations is None
    assert output.metadata["stats"]["ik_failed_branches"] == 0.0
    nxt = output.next_contexts[0].condition_observations[-1]
    assert nxt["states"].shape == (14,) and nxt["extras"][NATIVE_STATE].shape == (16,)


def test_a_branch_the_ik_cannot_follow_is_truncated(robodojo):
    cfg, _, _ = robodojo
    cfg.ik.on_failure = "truncate"

    class Unreachable(_Engine):
        def rollout(self, branches, **kwargs):
            predictions = super().rollout(branches, **kwargs)
            predictions[1].states[2:, 0] += 5.0  # branch 1 leaves the workspace
            return predictions

    model = CosmosWorldModel(cfg, engine_factory=Unreachable)
    contexts = _contexts(model.adapter.kinematics)
    policy = torch.from_numpy(np.repeat(JOINTS[None, None], CHUNK, axis=1).repeat(2, 0))
    output = model.rollout(
        WorldModelRolloutRequest.from_policy_actions(contexts, policy)
    )
    assert output.truncations.shape == (2, CHUNK)
    assert output.truncations[:, -1].tolist() == [False, True]
    assert not output.truncations[:, :-1].any()
    assert output.metadata["stats"]["ik_failed_branches"] == 1.0
