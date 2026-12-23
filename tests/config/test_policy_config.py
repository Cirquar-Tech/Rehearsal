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

"""Policy contracts hold across all supported backend and algorithm groups."""

import pytest
from _fakes.mixed import compose_mixed
from _fakes.toy_policy import ToyBackend
from omegaconf import OmegaConf

from rehearsal.core.specs import check_specs
from rehearsal.embodiment_config import (
    EmbodimentConfigs,
    policy_model_cfg,
    resolve_config,
)
from rehearsal.embodiments import get_embodiment
from rehearsal.examples import compose_example
from rehearsal.policies import policy_backend
from rehearsal.policies.openpi import get_policy_config
from rehearsal.rewards import reward_spec
from rehearsal.world_models import world_model_backend


def test_each_combination_uses_a_frozen_world_model_and_openpi(component_cfg):
    cfg = component_cfg
    assert not OmegaConf.missing_keys(cfg)
    embodiment = get_embodiment(cfg.env.train.env_type)
    policy = policy_backend(cfg).spec(cfg)
    world = world_model_backend(cfg).spec(cfg)
    check_specs(world, policy, embodiment)
    assert set(reward_spec(cfg).cameras) <= set(world.cameras)
    assert policy.has_value_head == cfg.actor.model.add_value_head
    config_text = OmegaConf.to_yaml(cfg, resolve=False)
    assert cfg.actor.model.model_type == "openpi"
    assert cfg.world_model_env.model.model_type in ("saros", "cosmos", "gigaworld")
    for removed in ("wan_impl", "wan_pipeline"):
        assert removed not in cfg.world_model_env.model
    assert "num_images_in_input" not in cfg.actor.model.openpi
    assert "add_value_head" not in cfg.actor.model.openpi
    assert "critic" not in cfg.actor.model.openpi
    assert "openvla" not in config_text.lower()


@pytest.mark.parametrize("mixed", [False, True], ids=["single", "mixed"])
@pytest.mark.parametrize("override", [False, True], ids=["inherit", "override"])
def test_openpi_rollout_checkpoint_reaches_every_member(mixed, override):
    raw = compose_mixed() if mixed else compose_example("robodojo/toy")
    if override:
        raw.rollout.model.model_path = "/your/path/rollout"
    robots = EmbodimentConfigs(resolve_config(raw))
    training = policy_model_cfg(robots)
    inference = policy_model_cfg(robots, rollout=True)
    expected = "/your/path/rollout" if override else training.model_path
    assert inference.model_path == expected
    for name, sub in robots.items():
        assert sub.rollout.model == {"model_path": expected}
        assert "precision" not in sub.actor.model
        assert sub.actor.model == training.embodiments[name]
        member = inference.embodiments[name]
        assert member.model_path == expected
        assert member.embodiment == sub.actor.model.embodiment


@pytest.mark.parametrize("mixed", [False, True], ids=["single", "mixed"])
@pytest.mark.parametrize(
    "overrides,chunk,steps",
    [
        ([], 20, 5),
        (["actor.model.num_action_chunks=12", "actor.model.num_steps=7"], 12, 7),
    ],
)
def test_openpi_uses_the_policy_chunk_and_step_settings(mixed, overrides, chunk, steps):
    raw = (
        compose_mixed(overrides=overrides)
        if mixed
        else compose_example("robodojo/toy", overrides)
    )
    robots = EmbodimentConfigs(resolve_config(raw))
    for sub in robots.values():
        assert policy_backend(sub).spec(sub).chunk_length == chunk
        assert "action_chunk" not in sub.actor.model.openpi
        assert "num_steps" not in sub.actor.model.openpi
    for rollout in (False, True):
        model = policy_model_cfg(robots, rollout=rollout)
        for cfg in (model, *model.embodiments.values()):
            policy = get_policy_config(cfg)
            assert (policy.action_chunk, policy.num_steps) == (chunk, steps)


class ExternalPolicy(ToyBackend):
    def model_config(self, configs):
        # The plugin derives its normalization assets while combining the models.
        model = super().model_config(configs)
        model.assets = {
            name: f"{sub.model_path}/assets/{name}" for name, sub in configs.items()
        }
        return model


def test_external_policy_sees_rollout_settings_before_combining_members():
    raw = compose_mixed(
        overrides=[
            f"actor.model.model_type={__name__}:ExternalPolicy",
            "rollout.model.model_path=/your/path/inference",
        ]
    )
    robots = EmbodimentConfigs(resolve_config(raw))
    training = policy_model_cfg(robots)
    assert policy_model_cfg(robots, rollout=True).assets == {
        name: f"/your/path/inference/assets/{name}" for name in robots
    }
    assert policy_model_cfg(robots) == training
