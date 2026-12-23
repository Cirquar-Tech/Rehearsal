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

"""Configuration-to-model tests for a package outside rehearsal."""

import pytest
from _fakes.mixed import prepared_mixed_recipe
from _fakes.recipe import named_run
from _fakes.robots import ArmA, ArmB, OffsetArm
from omegaconf import OmegaConf, open_dict

from rehearsal.config import validate_model_based_cfg
from rehearsal.embodiment_config import (
    EmbodimentConfigs,
    policy_model_cfg,
    resolve_config,
)
from rehearsal.embodiments import (
    embodiment_for_cfg,
    get_embodiment,
    registered_embodiments,
)
from rehearsal.rollout.worker import rollout_options
from rehearsal.world_models.saros.embodiments import saros_embodiment


def _plug_in(cfg, original, cls):
    """Reuse a prepared checkpoint, replacing all three references in one overlay."""
    with open_dict(cfg):
        entry = cfg.embodiments.pop(original)
        entry.env.train.env_type = cls.name
        entry.env.train.embodiment_path = f"_fakes.robots:{cls.__name__}"
        entry.actor.model.embodiment = f"_fakes.policy_configs:{cls.name}"
        entry.world_model_env.model.embodiment = f"_fakes.robots:{cls.name}"
        cfg.embodiments[cls.name] = entry


@pytest.mark.parametrize(
    "external_pair", [False, True], ids=["builtin+external", "external+external"]
)
def test_external_robot_reuses_single_recipe_in_either_order(
    tmp_path, monkeypatch, external_pair
):
    from rehearsal.policies.openpi.dataconfig import resolve_config as openpi_config

    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    _plug_in(cfg, "realworld", ArmA)
    if external_pair:
        _plug_in(cfg, "bajie", ArmB)
    # These are also complete single-robot recipes.
    single_options = {}
    for name, sub in EmbodimentConfigs(resolve_config(cfg)).items():
        single = validate_model_based_cfg(named_run(sub))
        single_options[name] = rollout_options(single).embodiments[name]
        assert embodiment_for_cfg(sub).name == name
        assert saros_embodiment(sub.world_model_env.model).embodiment == name

    expected = ["arm_a", "arm_b" if external_pair else "bajie"]
    with open_dict(cfg):
        cfg.embodiments = dict(reversed(list(cfg.embodiments.items())))
    cfg = validate_model_based_cfg(cfg)
    saved = tmp_path / "resolved.yaml"
    OmegaConf.save(cfg, saved)
    loaded = OmegaConf.load(saved)
    assert rollout_options(loaded).embodiments == single_options
    members = EmbodimentConfigs(loaded)
    actor = policy_model_cfg(members)
    rollout = policy_model_cfg(members, rollout=True)
    assert list(actor.embodiments) == list(rollout.embodiments) == expected
    for name, sub in members.items():
        robot = embodiment_for_cfg(sub)
        model = actor.embodiments[name]
        assert model.embodiment == rollout.embodiments[name].embodiment
        policy = openpi_config(model.embodiment)
        saros = saros_embodiment(sub.world_model_env.model)
        assert policy.checkpoint.embodiment == saros.embodiment == robot.name == name
        assert (
            policy.checkpoint.stats_dim == model.action_dim == robot.policy_action_dim
        )
        assert saros.action_space in robot.action_spaces
        assert policy.train.data.assets.asset_id == (
            "test_realworld" if name == "arm_a" else "test_bajie"
        )


def test_explicit_body_does_not_replace_the_builtin():
    registered = registered_embodiments()
    original = get_embodiment("realworld")
    custom = get_embodiment("realworld", path="_fakes.robots:OffsetArm")
    assert type(custom) is OffsetArm
    assert custom.policy_states(None, {"states": 3}) == 4
    assert type(get_embodiment("realworld")) is type(original)
    assert registered_embodiments() == registered
    assert ArmA.name not in registered


@pytest.mark.parametrize(
    ("name", "path", "reason"),
    [
        ("arm_a", None, "arm_a"),
        ("realworld", "", "embodiment_path"),
        ("realworld", "realworld", "embodiment_path"),
        ("realworld", "_fakes.robots:Missing", "Missing"),
        ("arm_a", "_fakes.robots:arm_a", "Embodiment subclass"),
        ("arm_a", "_fakes.robots:ArmB", "arm_b"),
        ("lab.robot:ArmA", "_fakes.robots:ArmA", "short name"),
    ],
)
def test_invalid_body_does_not_fall_back(name, path, reason):
    with pytest.raises(ValueError, match=reason):
        get_embodiment(name, path=path)


def test_embodiment_constructor_preserves_plugin_errors(monkeypatch):
    def broken_init(self):
        raise TypeError("invalid calibration data")

    monkeypatch.setattr(ArmA, "__init__", broken_init)
    with pytest.raises(TypeError, match="invalid calibration data"):
        get_embodiment("arm_a", path="_fakes.robots:ArmA")


def test_rollout_cannot_share_different_checkpoints(tmp_path, monkeypatch):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    cfg.rollout.model.model_path = "${env.train.env_type}"
    with pytest.raises(ValueError, match="rollout.model.model_path"):
        validate_model_based_cfg(cfg)


@pytest.mark.parametrize(
    "key", ["action", "embodiment", "observation/state", "critic_pixels"]
)
def test_camera_inputs_cannot_overwrite_stored_fields(tmp_path, monkeypatch, key):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    _plug_in(cfg, "realworld", ArmA)
    with open_dict(cfg):
        cfg.embodiments.arm_a.actor.model.openpi.cameras[key] = "head"
    with pytest.raises(ValueError, match=f"embodiments.arm_a.*{key}.*reserved"):
        validate_model_based_cfg(cfg)


@pytest.mark.parametrize("wm", ["cosmos", "gigaworld"])
@pytest.mark.parametrize(
    ("reference", "message"),
    [
        (None, "world_model_env.model.embodiment"),
        ("???", "world_model_env.model.embodiment"),
        ("_fakes.robots:Missing", "Missing"),
        ("_fakes.robots:arm_a", "must refer to a .*Embodiment"),
        ("robodojo", "serves 'robodojo', not 'arm_a'"),
    ],
)
def test_bad_world_model_entry_fails_before_checkpoint_access(wm, reference, message):
    from rehearsal.world_models import get_world_model_backend

    cfg = OmegaConf.create({"world_model_env": {"model": {"embodiment": reference}}})
    with pytest.raises(ValueError, match=message):
        get_world_model_backend(wm).validate_offline_cfg(cfg, ArmA())
