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

"""Aloha and BAJIE use shared checkpoints and distinct scoring protocols."""

from pathlib import Path

import pytest
from _fakes.mixed import compose_mixed, prepared_mixed_recipe

from rehearsal.config import validate_model_based_cfg
from rehearsal.embodiment_config import EmbodimentConfigs, resolve_config

PROTOCOLS = {
    "sparse": {
        "realworld": "fixture_realworld_sparse",
        "bajie": "fixture_bajie_sparse",
    },
    "rubric": {
        "realworld": "fixture_realworld_rubric",
        "bajie": "fixture_bajie_rubric",
    },
}
CONFIGS = {
    "realworld": "_fakes.policy_configs:realworld",
    "bajie": "_fakes.policy_configs:bajie",
}


WINDOWS = [
    "reward_model=aloha_bajie_rubric",
    "embodiments.realworld.offline_data.sampling=windows",
    "+embodiments.bajie.offline_data.sampling=windows",
    "+embodiments.realworld.offline_data.windows_path=${paths.realworld.windows}",
    "+embodiments.bajie.offline_data.windows_path=${paths.bajie.windows}",
]


@pytest.mark.parametrize("reward,overrides", [("sparse", []), ("rubric", WINDOWS)])
def test_every_embodiment_uses_the_shared_checkpoints(reward, overrides):
    cfg = compose_mixed(overrides=overrides)
    cfg = resolve_config(cfg)
    assert EmbodimentConfigs(cfg).names == ("bajie", "realworld")
    paths = cfg.paths.aloha_bajie
    rewards = {"sparse": paths.reward_model, "rubric": paths.rubric_reward_model}
    for embodiment, sub in EmbodimentConfigs(cfg).items():
        model = sub.world_model_env.model
        assert model.model_type == "saros"
        assert model.init_checkpoint == paths.world_model
        assert model.saros_config_path == paths.saros_config
        assert sub.actor.model.model_path == paths.policy == cfg.paths.bajie.policy
        assert sub.actor.model.embodiment == CONFIGS[embodiment]
        assert sub.reward_model.type == reward
        assert sub.reward_model.model.path == rewards[reward]
        assert Path(sub.reward_model.protocol).stem == PROTOCOLS[reward][embodiment]
        windows = reward == "rubric"
        assert sub.offline_data.sampling == (
            "windows" if windows else "uniform_anchors"
        )
        if windows:
            assert sub.env.train.max_steps_per_rollout_epoch == 40
            assert sub.offline_data.windows_path == cfg.paths[embodiment].windows
            assert sub.reward_model.rubrics_path == cfg.paths[embodiment].rubrics


@pytest.mark.parametrize(
    "overrides",
    [
        ["algorithm=grpo"],
        [
            "algorithm=sequence_advantage",
            "reward_model.normalize_reward=true",
        ],
    ],
    ids=["grpo", "sequence_advantage"],
)
def test_rubric_algorithms_validate_on_local_assets(tmp_path, monkeypatch, overrides):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch, [*WINDOWS, *overrides])
    cfg = validate_model_based_cfg(cfg)
    protocols = {
        embodiment: Path(sub.reward_model.protocol).stem
        for embodiment, sub in EmbodimentConfigs(cfg).items()
    }
    assert protocols == PROTOCOLS["rubric"]


def test_replay_uses_only_training_assets(tmp_path, monkeypatch):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch, [*WINDOWS, "algorithm=grpo"])
    cfg.rollout.load_dir = str(tmp_path / "saved")
    cfg.rollout.model.model_path = "${env.train.env_type}"
    cfg.rollout.services.world_model.max_concurrency = 0
    for entry in cfg.embodiments.values():
        entry.world_model_env.model.init_checkpoint = str(tmp_path / "missing_wm")
        entry.reward_model.model.path = str(tmp_path / "missing_reward")
        entry.offline_data.windows_path = str(tmp_path / "missing_windows")

    validate_model_based_cfg(cfg)
    with pytest.raises(ValueError, match="model_path"):
        validate_model_based_cfg(cfg, training=False)
    cfg.actor.micro_batch_size = 0
    with pytest.raises(ValueError, match="actor.micro_batch_size"):
        validate_model_based_cfg(cfg)


def test_rollout_only_checks_the_policy_it_loads(tmp_path, monkeypatch):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch, ["algorithm=grpo"])
    root = Path(cfg.embodiments.bajie.actor.model.model_path)
    export = root / "actor/model_state_dict/full_weights.pt"
    export.parent.mkdir(parents=True)
    export.touch()
    (root / "model.safetensors").unlink()
    cfg.rollout.model.model_path = str(root)
    original = str(tmp_path / "absent_actor")
    for entry in cfg.embodiments.values():
        entry.actor.model.model_path = original

    resolved = validate_model_based_cfg(cfg, training=False)
    assert resolved.embodiments.bajie.actor.model.model_path == original
    with pytest.raises(FileNotFoundError, match="absent_actor"):
        validate_model_based_cfg(cfg)


def test_video_fps_is_checked_only_for_recording(tmp_path, monkeypatch):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    cfg.world_model.visualization.fps = 0
    cfg.rollout.save.dir = str(tmp_path / "saved")
    cfg.rollout.save.videos = 0
    validate_model_based_cfg(cfg)
    cfg.rollout.save.videos = 1
    with pytest.raises(ValueError, match="visualization.fps"):
        validate_model_based_cfg(cfg)
