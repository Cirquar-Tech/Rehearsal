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

from contextlib import ExitStack

import pytest
import torch
from _fakes.plugins import CounterBackend
from _fakes.recipe import compose_case, named_run
from _fakes.robodojo import synthetic_geometry
from omegaconf import open_dict

from rehearsal.core.specs import WorldModelSpec
from rehearsal.core.world_model import (
    BaseWorldModel,
    WorldModelRolloutRequest,
)
from rehearsal.core.world_model_io import WorldModelContext, WorldModelEnvOutput
from rehearsal.embodiment_config import EmbodimentConfigs, resolve_config
from rehearsal.embodiments import get_embodiment
from rehearsal.embodiments.robodojo.kinematics import RoboDojoKinematics
from rehearsal.rollout.models import build_world_model


class _FakeWorldModel(BaseWorldModel):
    def rollout(self, request: WorldModelRolloutRequest) -> WorldModelEnvOutput:
        rewards = request.actions.float().sum(dim=-1)
        terminations = torch.zeros(request.actions.shape[0], dtype=torch.bool)
        observations = {"states": request.actions.float()}
        next_contexts = []
        for context in request.contexts:
            metadata = dict(context.metadata)
            metadata["step"] = int(metadata.get("step", 0)) + 1
            next_contexts.append(context.with_metadata(metadata))
        return WorldModelEnvOutput(
            observations=[observations],
            rewards=rewards,
            terminations=terminations,
            next_contexts=next_contexts,
        )


def test_request_converts_future_and_history_but_keeps_policy_actions():
    contexts = [
        WorldModelContext(condition_actions=[torch.full((1, 2), 1.0), torch.ones(2)]),
        WorldModelContext(),
    ]
    policy = torch.arange(8.0).reshape(2, 2, 2)
    request = WorldModelRolloutRequest.from_policy_actions(
        contexts, policy, lambda actions: actions * 10, metadata={"version": 3}
    )

    assert torch.equal(request.actions, policy * 10)
    assert torch.equal(request.policy_actions, policy)
    assert torch.equal(request.history_actions[0], torch.full((2, 2), 10.0))
    assert request.history_actions[1].shape == (0, 2)
    assert request.metadata == {"version": 3}
    unchanged = WorldModelRolloutRequest.from_policy_actions(contexts, policy)
    assert unchanged.actions is policy


def test_base_world_model_rollout_steps_action_conditioned_dynamics():
    model = _FakeWorldModel()
    step_output = model.rollout(
        WorldModelRolloutRequest.from_policy_actions(
            [WorldModelContext()], torch.tensor([[0.25, 0.75]], dtype=torch.float32)
        )
    )

    assert step_output.next_contexts[0].metadata["step"] == 1
    assert torch.equal(step_output.final_obs["states"], torch.tensor([[0.25, 0.75]]))
    assert torch.equal(step_output.rewards, torch.tensor([1.0]))
    assert torch.equal(step_output.terminations, torch.tensor([False]))


class ExternalBackend(CounterBackend):
    """An external backend with no duplicate declaration on its model."""

    def spec(self, cfg):
        robot = get_embodiment(cfg.env.train.env_type)
        space = {"robocasa": "executed_osc12", "robodojo": "eef_world16"}[robot.name]
        return WorldModelSpec(5, 20, space, tuple(robot.cameras))


def external_config(body):
    return compose_case(
        body,
        overrides=[
            "wm=custom",
            f"world_model_env.model.model_type={__name__}:ExternalBackend",
        ],
    )


def test_worker_uses_the_backend_action_space_for_predictions_and_history():
    cfg = external_config("robocasa")
    actions = torch.full((1, 20, 12), 0.2)
    actions[..., 11] = 0.7
    context = WorldModelContext(condition_actions=[actions[0, 0]])
    with ExitStack() as owned:
        model, engine = build_world_model(
            EmbodimentConfigs(resolve_config(named_run(cfg))), owned
        )
        assert engine is None
        convert = model.converts[cfg.env.train.env_type]
        request = WorldModelRolloutRequest.from_policy_actions(
            [context], actions, convert
        )
    assert request.actions[0, 0, [6, 11]].tolist() == [-1.0, 1.0]
    torch.testing.assert_close(request.history_actions[0], request.actions[0, :1])
    torch.testing.assert_close(
        request.policy_actions[0, 0, [6, 11]], torch.tensor([0.2, 0.7])
    )


def test_custom_world_frame_actions_need_only_the_robot_geometry(tmp_path, monkeypatch):
    cfg = external_config("robodojo")
    model = cfg.world_model_env.model
    assert "saros_config_path" not in model and "domain" not in model
    with monkeypatch.context() as early:

        def unexpected_launch(*args):
            pytest.fail("validate the robot geometry before preparing an engine")

        early.setattr(ExternalBackend, "serving_spec", unexpected_launch)
        with (
            ExitStack() as owned,
            pytest.raises(ValueError, match="robodojo_base_transforms"),
        ):
            build_world_model(EmbodimentConfigs(resolve_config(named_run(cfg))), owned)

    geometry = synthetic_geometry(tmp_path)
    with open_dict(model):
        model.robodojo_urdf_path = geometry["urdf_path"]
        model.robodojo_base_transforms = geometry["base_transforms"]
    with ExitStack() as owned:
        model, engine = build_world_model(
            EmbodimentConfigs(resolve_config(named_run(cfg))), owned
        )
        assert engine is None
        convert = model.converts[cfg.env.train.env_type]
        joints = torch.linspace(0, 0.5, 28).reshape(1, 2, 14)
        expected = RoboDojoKinematics(geometry).forward(joints.numpy())
        torch.testing.assert_close(convert(joints), torch.from_numpy(expected))


def test_completed_rollout_requires_next_contexts():
    with pytest.raises(TypeError, match="next_contexts"):
        WorldModelEnvOutput(observations=[])
