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

"""Unitree G1-D algorithms, policy channels and the shared world model inputs."""

import pytest
import torch
from _fakes.recipe import compose_case

from rehearsal.embodiments import get_embodiment
from rehearsal.embodiments.unitree.actions import policy_actions
from rehearsal.rewards import reward_spec


@pytest.mark.parametrize("wm,condition", [("saros", 5), ("cosmos", 1)])
@pytest.mark.parametrize("algorithm", ["ppo", "grpo", "sequence_advantage"])
def test_unitree_algorithms_agree_on_views_and_horizons(algorithm, wm, condition):
    cfg = compose_case("unitree", algorithm, wm)
    robot = get_embodiment(cfg.env.train.env_type)
    assert robot.name == "unitree"
    robot.validate_offline_cfg(cfg)
    assert (
        cfg.reset_sampler.context_length
        == cfg.world_model.condition_length
        == condition
    )
    assert cfg.world_model.target_length == 20
    assert cfg.world_model.num_images_in_input == len(robot.cameras) == 4
    spec = reward_spec(cfg)
    assert spec.cameras == robot.cameras and not spec.needs_native_states
    assert spec.srt.images_per_prompt == (4 if algorithm == "ppo" else 40)
    assert cfg.actor.model.action_dim == robot.policy_action_dim == 19
    assert cfg.actor.model.critic.state_dim == 19
    assert cfg.actor.model.openpi.action_env_dim == 18
    assert tuple(cfg.actor.model.openpi.cameras.values()) == (
        "head_left",
        "wrist_left",
        "wrist_right",
    )
    assert cfg.actor.model.embodiment == "_fakes.policy_configs:unitree"
    assert cfg.world_model_env.model.model_type == wm


def test_unitree_interleaves_grippers_and_preserves_body_channel_semantics():
    robot = get_embodiment("unitree")
    native = torch.arange(20, dtype=torch.float32)[None]
    states = robot.policy_states(None, {"states": native})
    arms = [0, 1, 2, 3, 4, 5, 6, 14, 7, 8, 9, 10, 11, 12, 13, 15]
    assert states.tolist() == [arms + [17, 18, 16]]
    raw = torch.arange(21, dtype=torch.float32)[None]
    actions = policy_actions(raw, torch.tensor([0.125]))
    assert actions.tolist() == [arms + [16, 17, 0.125]]
