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

"""RoboDojo and Aloha on GigaWorld and Aloha on Cosmos3: rows, references, states."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _fakes.gigaworld import write_gigaworld_checkpoint
from _fakes.realworld import make_realworld_config
from _fakes.robodojo import make_robodojo_config
from omegaconf import OmegaConf

from rehearsal.core.observation import IMAGES
from rehearsal.core.world_model import WorldModelRolloutRequest
from rehearsal.core.world_model_io import ROLLOUT_CHUNK_INDEX, WorldModelContext
from rehearsal.embodiments import get_embodiment
from rehearsal.embodiments.aloha_realworld.actions import endpose_xyzw
from rehearsal.embodiments.aloha_realworld.contexts import CAMERAS as ALOHA_CAMERAS
from rehearsal.embodiments.aloha_realworld.saros_adapter import RealWorldWanAdapter
from rehearsal.embodiments.robodojo.embodiment import NATIVE_STATE
from rehearsal.embodiments.robodojo.saros_adapter import RoboDojoSarosAdapter
from rehearsal.world_models.cosmos.adapter import (
    cosmos_embodiment,
    registered_cosmos_embodiments,
)
from rehearsal.world_models.gigaworld.adapter import (
    gigaworld_embodiment,
    registered_gigaworld_embodiments,
)
from rehearsal.world_models.gigaworld.model import GigaWorldWorldModel

ROBODOJO_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
CHUNK, HEIGHT, WIDTH = 4, 32, 64
JOINTS = np.array([0.2, -0.3, 0.5, 0.2, -0.3, 0.2, 0.4] * 2, dtype=np.float32)
SERVING = {
    "batching_delay_ms": 50.0,
    "reply_timeout_s": 1800.0,
    "release_memory": False,
    "compile": False,
    "warmup": True,
}


class _Engine:
    """Predicts the input frames and an unmoved native state for every step."""

    def __init__(self, checkpoint, assets, **kwargs):
        self.calls = []
        self.sleeping = False

    def health(self):
        return {"alive": True, "responsive": True}

    def rollout(self, branches, *, embodiment, num_inference_steps):
        self.calls.append(list(branches))
        return [
            SimpleNamespace(
                frames=np.repeat(branch.frames[:, None], CHUNK, axis=1),
                states=np.repeat(branch.states[-1:], CHUNK, axis=0),
                memory=np.zeros((2, 3, 4, 4), np.float32),
            )
            for branch in branches
        ]

    def shutdown(self):
        return []


def _checkpoint(tmp_path, payload, embodiment):
    """The fake registry's embodiment served at ``HEIGHT x WIDTH``, 2 + ``CHUNK`` frames."""
    return write_gigaworld_checkpoint(
        tmp_path / "gigaworld",
        payload,
        embodiment,
        view_size=(HEIGHT, WIDTH),
        condition_states=2,
        prediction_frames=CHUNK,
    )


def _model_cfg(cfg, checkpoint, embodiment, domain, cameras):
    return OmegaConf.create(
        {
            **cfg,
            "checkpoint_dir": str(checkpoint),
            "assets_dir": str(checkpoint),
            "embodiment": embodiment,
            "domain": domain,
            "cameras": list(cameras),
            "seed": 3,
            "num_inference_steps": 20,
            "condition_length": 2,
            "target_length": CHUNK,
            "inference_micro_batch_size": 4,
            "state_transform": None,
            "serving": SERVING,
        }
    )


def _gigaworld(cfg):
    engines = []

    def factory(path, assets, **kwargs):
        engines.append(_Engine(path, assets, **kwargs))
        return engines[-1]

    return GigaWorldWorldModel(cfg, engine_factory=factory), engines


def _context(observations, branch):
    return WorldModelContext(
        condition_observations=observations,
        condition_actions=[torch.zeros(14)] * (len(observations) - 1),
        task_description=f"task {branch}",
        metadata={ROLLOUT_CHUNK_INDEX: branch, "step_count": 0},
    )


@pytest.mark.parametrize(
    ("resolve", "names"),
    [
        (gigaworld_embodiment, registered_gigaworld_embodiments()),
        (cosmos_embodiment, registered_cosmos_embodiments()),
    ],
)
def test_builtin_embodiment_names(resolve, names):
    assert {"robocasa", "robodojo", "realworld"} <= names
    for name in sorted(names):
        assert resolve({"embodiment": name}).embodiment == name


@pytest.fixture
def robodojo(tmp_path):
    cfg, payload = make_robodojo_config(tmp_path)
    checkpoint = _checkpoint(tmp_path, payload, "robodojo_arx_x5")
    model_cfg = _model_cfg(
        cfg, checkpoint, "robodojo", "robodojo_arx_x5", ROBODOJO_CAMERAS
    )
    return model_cfg, payload


def _robodojo_contexts(kinematics, count=2):
    contexts = []
    for branch in range(count):
        observations = []
        for step in range(2):
            joints = JOINTS + 0.05 * branch + 0.01 * step
            observations.append(
                {
                    IMAGES: {
                        camera: torch.full(
                            (1, 48, 64, 3), 10 * branch + view, dtype=torch.uint8
                        )
                        for view, camera in enumerate(ROBODOJO_CAMERAS)
                    },
                    "states": torch.from_numpy(joints)[None],
                    "extras": {
                        NATIVE_STATE: torch.from_numpy(kinematics.forward(joints))[None]
                    },
                }
            )
        contexts.append(_context(observations, branch))
    return contexts


def test_robodojo_sends_anchored_eef_rows_their_reference_and_eef_states(robodojo):
    cfg, payload = robodojo
    model, (engine,) = _gigaworld(cfg)
    contexts = _robodojo_contexts(model.adapter.kinematics)
    rng = np.random.default_rng(0)
    joints = torch.from_numpy(
        JOINTS + rng.normal(scale=0.02, size=(2, CHUNK, 14)).astype(np.float32)
    )
    output = model.rollout(
        WorldModelRolloutRequest.from_policy_actions(contexts, joints)
    )
    (branches,) = engine.calls
    # The rows Saros reads: FK targets anchored on the current EEF16 pose.
    saros = RoboDojoSarosAdapter(cfg, payload)
    expected = saros.adapt_actions(contexts, joints)
    for branch, context, rows in zip(branches, contexts, expected, strict=True):
        np.testing.assert_array_equal(branch.actions, rows.double().numpy())
        native = torch.stack(
            [obs["extras"][NATIVE_STATE][0] for obs in context.condition_observations]
        )
        np.testing.assert_array_equal(branch.states, native.double().numpy())
        np.testing.assert_array_equal(
            branch.reference, endpose_xyzw(native[-1].reshape(2, 8).numpy())
        )
        # 48x64 recordings are resized to the served 32x64 views.
        assert branch.frames.shape == (3, HEIGHT, WIDTH, 3)
    # An unmoved EEF pose decodes to the branch's joints (IK seeded with them).
    last = output.observations[-1]
    assert last["states"].shape == (2, 14) and "gigaworld_native_states" not in last
    for branch, context in enumerate(contexts):
        np.testing.assert_allclose(
            last["states"][branch].numpy(),
            context.condition_observations[-1]["states"][0].numpy(),
            atol=1e-4,
        )
    assert output.metadata["stats"]["ik_failed_branches"] == 0.0


def test_robodojo_rows_render_the_fk_targets(robodojo):
    # arms renderer recovers the policy's FK targets from the rows
    # and the reference rehearsal sends.
    from rehearsal.world_models.gigaworld.control import arms

    cfg, _ = robodojo
    model, (engine,) = _gigaworld(cfg)
    contexts = _robodojo_contexts(model.adapter.kinematics, count=1)
    joints = torch.from_numpy(JOINTS + np.zeros((1, CHUNK, 14), np.float32) + 0.03)
    model.rollout(WorldModelRolloutRequest.from_policy_actions(contexts, joints))
    (branch,) = engine.calls[0]
    mounts = tuple(
        arms.ArmMount(name, (0, 0, 0), (1, 0, 0, 0), (255, 0, 0), column, 0.0, 1.0)
        for name, column in (("left", 9), ("right", 19))
    )
    camera = arms.ArmCamera("head", "rig", (0, 0, 2), (1, 0, 0, 0), 90.0, 60.0)
    spec = arms.ArmsRenderSpec(
        height=HEIGHT, width=WIDTH, cameras=(camera,), arms=mounts
    )
    targets = arms.arms_targets(spec, branch.reference, branch.actions)
    fk = model.adapter.kinematics.forward(joints[0].numpy()).reshape(CHUNK, 2, 8)
    np.testing.assert_allclose(
        np.swapaxes(targets.eef_rig[:, 1:, :3, 3], 0, 1), fk[..., :3], atol=1e-5
    )


@pytest.fixture
def aloha(tmp_path, monkeypatch):
    cfg, payload = make_realworld_config(tmp_path, monkeypatch)
    return cfg, payload


def _aloha_contexts(count=2):
    contexts = []
    for branch in range(count):
        observations = [
            {
                IMAGES: {
                    camera: torch.full(
                        (1, 480, 640, 3), 10 * branch + view, dtype=torch.uint8
                    )
                    for view, camera in enumerate(ALOHA_CAMERAS)
                },
                "states": torch.from_numpy(JOINTS + 0.05 * branch + 0.01 * step)[None],
            }
            for step in range(2)
        ]
        contexts.append(_context(observations, branch))
    return contexts


def _aloha_targets():
    rng = np.random.default_rng(1)
    joints = JOINTS + rng.normal(scale=0.05, size=(2, CHUNK, 14)).astype(np.float32)
    return torch.from_numpy(joints)


def test_aloha_gigaworld_sends_saros_rows_the_fk_reference_and_joint_states(
    aloha, tmp_path
):
    cfg, payload = aloha
    checkpoint = _checkpoint(tmp_path, payload, "aloha_arx_x5")
    model, (engine,) = _gigaworld(
        _model_cfg(cfg, checkpoint, "realworld", "aloha_arx_x5", ALOHA_CAMERAS)
    )
    contexts = _aloha_contexts()
    to_eef = get_embodiment("realworld").action_converter("eef_world16", cfg)
    joints = _aloha_targets()
    output = model.rollout(
        WorldModelRolloutRequest.from_policy_actions(contexts, joints, to_eef)
    )
    (branches,) = engine.calls
    expected = RealWorldWanAdapter(cfg, payload).adapt_actions(contexts, to_eef(joints))
    fk = model.adapter.fk
    for branch, context, rows in zip(branches, contexts, expected, strict=True):
        np.testing.assert_array_equal(branch.actions, rows.double().numpy())
        current = context.condition_observations[-1]["states"][0].numpy()
        np.testing.assert_array_equal(
            branch.reference, endpose_xyzw(fk.endposes_from_qpos(current))
        )
        assert branch.states.shape == (2, 14) and branch.frames.shape == (
            3,
            HEIGHT,
            WIDTH,
            3,
        )
    last = output.observations[-1]
    np.testing.assert_array_equal(
        last["states"].numpy(),
        np.stack([b.states[-1] for b in branches]).astype(np.float32),
    )
    assert output.truncations is None


def test_aloha_cosmos_sends_the_saros_rows_and_reads_joint_states(aloha, tmp_path):
    cfg, payload = aloha
    checkpoint = tmp_path / "cosmos"
    checkpoint.mkdir()
    (checkpoint / "cosmos_config.json").write_text(
        json.dumps({"embodiments": payload["embodiments"]})
    )
    contract = {"embodiment": "aloha_arx_x5"}
    model = {**cfg, "embodiment": "realworld"}
    entry = cosmos_embodiment(model)
    cosmos = entry.adapter_class()(model, contract, checkpoint)
    contexts = _aloha_contexts()
    to_eef = get_embodiment("realworld").action_converter("eef_world16", cfg)
    targets = to_eef(_aloha_targets())
    expected = RealWorldWanAdapter(cfg, payload).adapt_actions(contexts, targets)
    torch.testing.assert_close(
        cosmos.adapt_actions(contexts, targets), expected, rtol=0, atol=0
    )
    np.testing.assert_array_equal(
        cosmos.native_state(contexts[1]),
        contexts[1].condition_observations[-1]["states"][0].double().numpy(),
    )
    assert (entry.action_space, entry.action_dim, entry.state_dim) == (
        "eef_world16",
        20,
        14,
    )
    assert entry.views(list(ALOHA_CAMERAS)) == [
        f"observation.images.{camera}" for camera in ALOHA_CAMERAS
    ]
