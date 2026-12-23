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

"""Hydra replaces a plugin's whole config, including any per-embodiment assets."""

import pytest
from _fakes.mixed import compose_mixed
from _fakes.recipe import compose_case, named_run

from rehearsal.embodiment_config import EmbodimentConfigs, resolve_config
from rehearsal.examples import compose_example

WM = [
    "wm=custom",
    "world_model_env.model.model_type=my_pkg.wm:Backend",
    "+world_model_env.model.gain=0.25",
]
REWARD = [
    "reward_model=custom",
    "reward_model.type=my_pkg.reward:Backend",
    "+reward_model.scale=0.2",
]


@pytest.mark.parametrize(
    "body", ["robocasa", "robodojo", "aloha", "bajie", "unitree", "mixed"]
)
def test_plugin_groups_replace_builtin_options(body):
    overrides = [*WM, *REWARD]
    if body == "mixed":
        cfg = compose_mixed(overrides=overrides)
    elif body == "robodojo":
        cfg = compose_example("robodojo/toy", overrides)
    else:
        cfg = named_run(compose_case(body, overrides=overrides))
    for sub in EmbodimentConfigs(resolve_config(cfg)).values():
        model = sub.world_model_env.model
        keys = {"model_type", "precision", "image_size", "gain"}
        assert set(model) == keys
        assert model.model_type == "my_pkg.wm:Backend" and model.gain == 0.25
        assert sub.reward_model == {
            "type": "my_pkg.reward:Backend",
            "scale": 0.2,
        }
        # Context and recorded history belong to the selected model too.
        assert sub.world_model.condition_length == 5
        assert sub.reset_sampler.context_length == 5
        assert sub.offline_data.history_frames == 0


def test_either_plugin_can_change_independently():
    cfg = compose_case("aloha", wm="cosmos")
    assert (
        compose_case("aloha", wm="cosmos", overrides=WM).reward_model
        == cfg.reward_model
    )
    other = compose_case("aloha", wm="cosmos", overrides=REWARD)
    assert other.world_model_env == cfg.world_model_env
    assert other.world_model.condition_length == 1


def test_builtin_model_switch_replaces_assets_and_context_lengths():
    cosmos = compose_case("aloha", wm="gigaworld", overrides=["wm=realworld_cosmos"])
    assert (
        cosmos.world_model.condition_length == cosmos.reset_sampler.context_length == 1
    )
    assert cosmos.offline_data.history_frames == 0
    assert cosmos.world_model_env.model.embodiment == "realworld"
    assert "domain" not in cosmos.world_model_env.model
    assert "assets_dir" not in cosmos.world_model_env.model
    assert "saros_config_path" not in cosmos.world_model_env.model
    giga = compose_case("aloha", wm="cosmos", overrides=["wm=realworld_gigaworld"])
    assert giga.world_model.condition_length == giga.reset_sampler.context_length == 5
    assert giga.offline_data.history_frames == 80
    assert giga.world_model_env.model.embodiment == "realworld"
    assert giga.world_model_env.model.domain == "aloha_arx_x5"
    assert "sigma_shift" not in giga.world_model_env.model
