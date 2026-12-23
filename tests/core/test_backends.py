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

"""World-model and policy backends are looked up by ``model_type``."""

import pytest
from omegaconf import OmegaConf

from rehearsal.core.policy import PolicyBackend
from rehearsal.core.world_model import WorldModelBackend
from rehearsal.policies import (
    get_policy_backend,
    policy_backend,
    registered_policies,
)
from rehearsal.world_models import (
    get_world_model_backend,
    registered_world_models,
    world_model_backend,
)


@pytest.mark.parametrize("name", sorted(registered_world_models()))
def test_world_model_backends_register_under_their_name(name):
    backend = get_world_model_backend(name)
    assert isinstance(backend, WorldModelBackend)
    assert backend.name == name


@pytest.mark.parametrize("name", sorted(registered_policies()))
def test_policy_backends_register_under_their_name(name):
    backend = get_policy_backend(name)
    assert isinstance(backend, PolicyBackend)
    assert backend.name == name


def test_recipe_selects_backends_by_model_type():
    cfg = OmegaConf.create(
        {
            "world_model_env": {"model": {"model_type": "saros"}},
            "actor": {"model": {"model_type": "openpi"}},
        }
    )
    assert world_model_backend(cfg).name == "saros"
    assert policy_backend(cfg).name == "openpi"


def test_unknown_backends_are_rejected():
    with pytest.raises(ValueError, match="Unsupported world model 'genie'"):
        get_world_model_backend("genie")
    with pytest.raises(ValueError, match="Unknown policy backend 'octo'"):
        get_policy_backend("octo")


def test_a_policy_backend_outside_the_registry_is_named_by_import_path():
    cfg = OmegaConf.create(
        {"actor": {"model": {"model_type": "_fakes.toy_policy:ToyBackend"}}}
    )
    assert policy_backend(cfg) is get_policy_backend("_fakes.toy_policy:ToyBackend")
    assert isinstance(policy_backend(cfg), PolicyBackend)


def test_world_model_plugins_resolve_without_editing_the_registry():
    path = "rehearsal.world_models.saros.backend:SarosBackend"
    cfg = OmegaConf.create({"world_model_env": {"model": {"model_type": path}}})
    assert type(world_model_backend(cfg)) is type(get_world_model_backend("saros"))
    assert path not in registered_world_models()


def test_removed_world_model_type_is_rejected():
    with pytest.raises(ValueError, match="Unsupported world model 'world_model_wan'"):
        get_world_model_backend("world_model_wan")


@pytest.mark.parametrize("body", ["aloha", "bajie", "robocasa", "robodojo", "unitree"])
@pytest.mark.parametrize("algorithm, critic", [("ppo", True), ("grpo", False)])
def test_backend_specs_fit_their_embodiment(body, algorithm, critic):
    from _fakes.recipe import compose_case

    from rehearsal.core.specs import check_specs
    from rehearsal.embodiments import get_embodiment

    cfg = compose_case(body, algorithm)
    embodiment = get_embodiment(cfg.env.train.env_type)
    world_model = world_model_backend(cfg).spec(cfg)
    policy = policy_backend(cfg).spec(cfg)
    check_specs(world_model, policy, embodiment)
    assert world_model.chunk_length == cfg.world_model.target_length
    assert policy.has_value_head is critic
