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

"""BAJIE protocol, composition, policy checkpoint, rewards, training-only gates."""

import json
from pathlib import Path

import pytest
from _fakes.bajie import bajie_policy_assets, make_bajie_config, write_rubric_files
from _fakes.recipe import compose_case
from omegaconf import OmegaConf

from rehearsal.embodiments import get_embodiment
from rehearsal.offline_config import validate_offline_model_based_cfg
from rehearsal.world_models import get_world_model_backend


def prepared_recipe(tmp_path, name):
    """BAJIE with local world-model, policy, reward and data assets."""
    cfg = compose_case("bajie", name)
    local, _ = make_bajie_config(tmp_path)
    # Validate the shipped camera descriptions against the synthetic sidecar.
    del local["view_metadata"]
    cfg.world_model_env.model = OmegaConf.merge(
        OmegaConf.to_container(cfg.world_model_env.model, resolve=True), local
    )
    cfg.actor.model.model_path = bajie_policy_assets(tmp_path / "policy")
    cfg.reward_model.model.path = str(tmp_path / "reward")
    (tmp_path / "reward").mkdir()
    (tmp_path / "reward/config.json").write_text("{}")
    cfg.offline_data.root = str(tmp_path / "recordings")
    if cfg.reward_model.type == "rubric":
        rubrics, windows = write_rubric_files(tmp_path)
        cfg.reward_model.rubrics_path = str(rubrics)
        cfg.offline_data.windows_path = str(windows)
    return cfg


RECIPES = {
    "ppo": ("gae", 1, "sparse", "fixture_bajie_sparse"),
    "grpo": ("grpo", 4, "rubric", "fixture_bajie_rubric"),
    "sequence_advantage": ("sequence_advantage", 1, "rubric", "fixture_bajie_rubric"),
}


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_algorithms_compose_and_validate(tmp_path, name):
    cfg = validate_offline_model_based_cfg(prepared_recipe(tmp_path, name))
    estimator, group_size, reward, protocol = RECIPES[name]
    assert cfg.algorithm.advantage_fn == f"rehearsal.training.advantages:{estimator}"
    assert cfg.algorithm.group_size == group_size
    assert cfg.reward_model.type == reward
    assert Path(cfg.reward_model.protocol).stem == protocol
    assert cfg.env.train.env_type == "bajie"
    assert cfg.world_model_env.model.embodiment == "bajie_eef"
    assert cfg.world_model.num_images_in_input == 2
    assert (cfg.world_model.condition_length, cfg.world_model.target_length) == (5, 20)
    assert cfg.actor.model.embodiment == "_fakes.policy_configs:bajie"
    assert cfg.actor.model.action_dim == 11
    assert not cfg.runner.eval_at_start and not cfg.runner.imagined_eval_interval
    spec = get_world_model_backend("saros").spec(cfg)
    assert spec.action_space == "eef_body12"
    assert spec.cameras == ("head", "right_wrist")


def test_camera_descriptions_are_case_sensitive(tmp_path):
    cfg = prepared_recipe(tmp_path, "ppo")
    head = cfg.world_model_env.model.view_metadata[0]
    head.description = head.description.lower()
    with pytest.raises(ValueError, match="view_metadata"):
        validate_offline_model_based_cfg(cfg)


def test_rubric_uses_windows():
    for name in ("grpo", "sequence_advantage"):
        cfg = compose_case("bajie", name)
        assert cfg.offline_data.sampling == "windows"
        assert cfg.env.train.max_steps_per_rollout_epoch == 40


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("runner.eval_at_start", True, "no simulator evaluation"),
        ("env.train.max_episode_steps", 100, "recorded episode"),
        ("actor.model.openpi.image_resolution", [256, 256], "image_resolution"),
        (
            "actor.model.embodiment",
            "_fakes.policy_configs:realworld",
            "trained for 'realworld'",
        ),
        ("world_model.num_images_in_input", 3, "every configured view"),
    ],
)
def test_incompatible_configuration_fails_before_workers(tmp_path, key, value, message):
    cfg = prepared_recipe(tmp_path, "ppo")
    OmegaConf.update(cfg, key, value)
    with pytest.raises(ValueError, match=message):
        validate_offline_model_based_cfg(cfg)


def test_bounded_action_statistics_must_match_the_declared_bounds(tmp_path):
    cfg = prepared_recipe(tmp_path, "ppo")
    stats = Path(cfg.actor.model.model_path) / "assets/test_bajie"
    bounds = json.loads((stats / "action_normalization.json").read_text())
    bounds["action_max"][0] = 2.0
    (stats / "action_normalization.json").write_text(json.dumps(bounds))
    with pytest.raises(ValueError, match="action_normalization.json"):
        validate_offline_model_based_cfg(cfg)


@pytest.mark.parametrize("backend", ["cosmos", "gigaworld"])
def test_other_world_models_have_no_builtin_bajie_entry(backend):
    cfg = OmegaConf.create(
        {"world_model_env": {"model": {"model_type": backend, "embodiment": "bajie"}}}
    )
    with pytest.raises(ValueError, match="Unknown .* embodiment 'bajie'"):
        get_world_model_backend(backend).validate_offline_cfg(
            cfg, get_embodiment("bajie")
        )
