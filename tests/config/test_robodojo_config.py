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

"""RoboDojo toy training, component composition and checkpoint contracts."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from _fakes.gigaworld import write_gigaworld_checkpoint
from _fakes.recipe import compose_case, named_run
from _fakes.robodojo import (
    RUBRIC_ID,
    make_robodojo_config,
    write_cosmos_checkpoint,
    write_rubric_files,
)
from omegaconf import OmegaConf

from rehearsal.config import validate_model_based_cfg
from rehearsal.embodiment_config import EmbodimentConfigs, resolve_config
from rehearsal.examples import compose_example
from rehearsal.offline_config import validate_offline_model_based_cfg
from rehearsal.policies.openpi.contracts import checkpoint_contract


def prepared_recipe(tmp_path, wm="saros", algorithm="ppo"):
    """RoboDojo with synthetic policy, world-model and reward assets."""
    return _with_local_assets(tmp_path, compose_case("robodojo", algorithm, wm))


def _with_local_assets(tmp_path, cfg):
    local, payload = make_robodojo_config(tmp_path)
    if cfg.world_model_env.model.model_type == "cosmos":
        # Cosmos reads the synthetic geometry through the checkpoint's registry.
        checkpoint = write_cosmos_checkpoint(tmp_path / "cosmos", payload)
        local = {
            "checkpoint_dir": str(checkpoint),
            "robodojo_urdf_path": local["robodojo_urdf_path"],
        }
    elif cfg.world_model_env.model.model_type == "gigaworld":
        # GigaWorld reads it through the sidecar's embodiment.
        checkpoint = write_gigaworld_checkpoint(
            tmp_path / "gigaworld", payload, "robodojo_arx_x5"
        )
        local = {
            "checkpoint_dir": str(checkpoint),
            "robodojo_urdf_path": local["robodojo_urdf_path"],
        }
    cfg.world_model_env.model = OmegaConf.merge(
        OmegaConf.to_container(cfg.world_model_env.model, resolve=True), local
    )
    root = tmp_path / "policy"
    contract = checkpoint_contract(cfg.actor.model.embodiment)
    stats = root / contract.norm_stats
    stats.parent.mkdir(parents=True)
    stats.write_text(
        json.dumps(
            {
                "norm_stats": {
                    name: {
                        "mean": [0.0] * 14,
                        "std": [1.0] * 14,
                        "q01": [-1.0] * 14,
                        "q99": [1.0] * 14,
                    }
                    for name in ("state", "actions")
                }
            }
        )
    )
    (root / "model.safetensors").write_bytes(b"header-only test fixture")
    (root / "config.json").write_text(json.dumps(contract.config_json))
    cfg.actor.model.model_path = str(root)
    cfg.reward_model.model.path = str(tmp_path / "reward")
    (tmp_path / "reward").mkdir()
    (tmp_path / "reward/config.json").write_text("{}")
    cfg.offline_data.root = str(tmp_path / "recordings")
    return cfg


def test_only_robodojo_is_built_in():
    from rehearsal.policies.openpi.dataconfig import CONFIGS, get_openpi_config

    assert set(CONFIGS) == {"pi05_robodojo"}
    name = "pi05_robodojo"
    config = get_openpi_config(name)
    contract = checkpoint_contract(name)
    assert config.name == config.data.assets.asset_id == name
    assert contract.norm_stats == "assets/pi05_robodojo/norm_stats.json"
    assert contract.config_json["source_config"] == name
    for lookup in (get_openpi_config, checkpoint_contract):
        with pytest.raises(ValueError, match="Unknown OpenPI config"):
            lookup("unregistered")
        with pytest.raises(ValueError, match="must refer to an OpenPIConfig"):
            lookup("builtins:str")


def test_openpi_config_rejects_inconsistent_normalization_path():
    from rehearsal.policies.openpi.dataconfig import resolve_config as openpi_config

    config = openpi_config("pi05_robodojo")
    other = replace(config.checkpoint, norm_stats="assets/other/norm_stats.json")
    with pytest.raises(ValueError, match="asset_id"):
        replace(config, checkpoint=other)


def test_toy_runs_three_updates_with_critic_free_grpo():
    from rehearsal.rollout.manager import groups_per_step

    cfg = EmbodimentConfigs(resolve_config(compose_example("robodojo/toy"))).first
    assert not OmegaConf.missing_keys(cfg)
    assert cfg.env.train.env_type == "robodojo"
    assert len(set(cfg.offline_data.tasks)) == len(cfg.offline_data.tasks) == 2
    assert cfg.offline_data.sampling == "windows"
    assert cfg.offline_data.windows_path == cfg.paths.robodojo.windows
    assert cfg.world_model_env.model.model_type == "saros"
    assert cfg.world_model_env.model.domain == "robodojo_arx_x5"
    assert cfg.actor.model.action_dim == 14
    assert cfg.actor.model.embodiment == "pi05_robodojo"
    assert cfg.reward_model.type == "rubric"
    assert cfg.reward_model.protocol == "robodojo_toy"
    assert cfg.reward_model.rubrics_path == cfg.paths.robodojo.rubrics
    assert cfg.cluster.num_nodes == 1 and cfg.runner.max_epochs == 3
    assert cfg.runner.save_interval > 0
    assert not cfg.runner.eval_at_start and cfg.runner.imagined_eval_interval == 0
    assert (
        cfg.algorithm.advantage_fn == "rehearsal.training.advantages:grpo"
        and cfg.algorithm.group_size == 4
    )
    assert cfg.algorithm.gamma == 1.0 and not cfg.algorithm.filter_rewards
    assert not cfg.algorithm.normalize_advantages
    assert not cfg.actor.model.add_value_head
    assert groups_per_step(cfg) == 16
    assert cfg.actor.global_batch_size == 64
    assert cfg.actor.fsdp_config.sharding_strategy == "full_shard"
    assert cfg.rollout.phases == [["policy", "world_model"], ["reward"]]
    assert cfg.rollout.services.reward.max_concurrency == 2


@pytest.mark.parametrize(
    "overrides",
    [
        [],
        ["algorithm=sequence_advantage"],
        [
            "actor.ranks=6",
            "rollout.colocated=true",
            "rollout.placement.reward_mode=dedicated",
            "rollout.placement.reward_slots=[6,7]",
            "rollout.placement.policy=[0,1]",
            "rollout.placement.world_model=[2,3,4,5]",
            "rollout.placement.world_model_gpus_per_engine=2",
        ],
    ],
    ids=["default", "sequence_advantage", "dp2-dedicated"],
)
def test_toy_validates_with_local_assets(tmp_path, overrides):
    from rehearsal.rewards import reward_spec

    raw = compose_example("robodojo/toy", overrides)
    raw.paths.robodojo.policy = str(tmp_path / "policy")
    cfg = _with_local_assets(tmp_path, EmbodimentConfigs(resolve_config(raw)).first)
    subtask = {
        "key": RUBRIC_ID,
        "goal": "Pick up the object.",
        "hands": ["left"],
        "object": "item",
    }
    episodes = {
        f"{cfg.offline_data.sources[0]}/{2 * index + offset}": {
            "task": task,
            "windows": [{"frame": 20, "subtask": subtask}],
        }
        for index, task in enumerate(cfg.offline_data.tasks)
        for offset in range(2)
    }
    rubrics, windows = write_rubric_files(
        tmp_path, protocol="robodojo_toy", episodes=episodes
    )
    cfg.reward_model.rubrics_path = str(rubrics)
    cfg.offline_data.windows_path = str(windows)
    run = validate_model_based_cfg(named_run(cfg))
    validated = EmbodimentConfigs(run).first
    spec = reward_spec(validated)
    assert set(spec.cameras) == set(cfg.actor.model.openpi.cameras.values())
    assert not spec.needs_native_states
    assert validated.env.train.max_steps_per_rollout_epoch == 40
    assert validated.env.train.max_imagined_chunks_per_episode == 2
    if "rollout.placement.reward_mode=dedicated" in overrides:
        from rehearsal.ray.deployment import layout
        from rehearsal.ray.placement import Bundle

        plan = layout(run, 8, training=True, colocated=True)
        devices = [Bundle(i, "127.0.0.1", (str(i),), "host") for i in range(8)]
        plan.check_devices(devices)
        assert plan.trainers == tuple(range(6))
        assert plan.engines(devices) == ((2, 3), (4, 5))
        assert plan.reward_groups(devices) == ((6,), (7,))


@pytest.fixture(params=["saros", "cosmos", "gigaworld"])
def config(tmp_path, request):
    return prepared_recipe(tmp_path, request.param)


def test_robodojo_recipe_composes_sparse_ppo_without_simulator(config):
    cfg = validate_offline_model_based_cfg(config)
    assert cfg.algorithm.advantage_fn == "rehearsal.training.advantages:gae"
    assert cfg.actor.model.add_value_head
    assert Path(cfg.reward_model.protocol).stem == "fixture_robodojo_sparse"
    conditions = 1 if cfg.world_model_env.model.model_type == "cosmos" else 5
    from rehearsal.world_models import world_model_backend

    assert world_model_backend(cfg).spec(cfg).action_space == "joint14"
    assert cfg.world_model.condition_length == conditions
    assert cfg.world_model.target_length == 20
    assert not cfg.runner.eval_at_start and not cfg.runner.imagined_eval_interval
    assert cfg.env.eval.get("simulator") is None


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("runner.eval_at_start", True, "training only"),
        ("actor.model.openpi.image_resolution", [512, 512], "image_resolution"),
    ],
)
def test_incompatible_configuration_fails_before_workers(config, key, value, message):
    OmegaConf.update(config, key, value)
    with pytest.raises(ValueError, match=message):
        validate_offline_model_based_cfg(config)


@pytest.mark.parametrize(
    ("key", "value"), [("image_resolution", [512, 512]), ("source_config", "unrelated")]
)
def test_checkpoint_rejects_incompatible_metadata(config, key, value):
    path = Path(config.actor.model.model_path) / "config.json"
    obj = json.loads(path.read_text())
    obj[key] = value
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match=key):
        validate_offline_model_based_cfg(config)


def test_saros_uses_the_robodojo_ik_contract():
    cfg = compose_case("robodojo")
    ik = cfg.world_model_env.model.ik
    assert (ik.position_tolerance, ik.on_failure) == (0.03, "truncate")


def test_cosmos_recipe_steps_cosmos_with_joint_targets(tmp_path):
    from rehearsal.world_models import get_world_model_backend

    cfg = validate_offline_model_based_cfg(prepared_recipe(tmp_path, "cosmos"))
    model = cfg.world_model_env.model
    assert model.model_type == "cosmos" and model.num_inference_steps == 30
    assert cfg.reset_sampler.context_length == 1
    spec = get_world_model_backend("cosmos").spec(cfg)
    assert spec.action_space == "joint14" and spec.chunk_length == 20
    assert model.ik.on_failure == "truncate"


def test_gigaworld_recipe_sends_anchored_rows_and_its_history(tmp_path):
    from rehearsal.world_models import get_world_model_backend

    cfg = validate_offline_model_based_cfg(prepared_recipe(tmp_path, "gigaworld"))
    model = cfg.world_model_env.model
    assert (model.model_type, model.embodiment, model.domain) == (
        "gigaworld",
        "robodojo",
        "robodojo_arx_x5",
    )
    assert cfg.offline_data.history_frames == 80
    # The contexts arrive at the served view size.
    assert list(cfg.offline_data.image_size) == [192, 256]
    assert cfg.reset_sampler.context_length == cfg.world_model.condition_length == 5
    spec = get_world_model_backend("gigaworld").spec(cfg)
    assert spec.action_space == "joint14" and spec.chunk_length == 20
    for key, value, message in (
        ("offline_data.history_frames", 0, "history_frames=80"),
        (
            "world_model_env.model.cameras",
            ["cam_high", "cam_right_wrist", "cam_left_wrist"],
            "views",
        ),
    ):
        broken = prepared_recipe(tmp_path / key, "gigaworld")
        OmegaConf.update(broken, key, value)
        with pytest.raises(ValueError, match=message):
            validate_offline_model_based_cfg(broken)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"embodiment": "robocasa"}, "serves 'robocasa'"),
        ({"embodiment": "aloha_arx_x5"}, "serves 'aloha_arx_x5'"),
        ({"views": ["cam_high", "cam_left_wrist", "cam_right_wrist"]}, "cameras"),
        ({"action_dim": 14}, "action_dim"),
    ],
)
def test_a_cosmos_checkpoint_of_another_contract_is_refused(tmp_path, changes, message):
    cfg = prepared_recipe(tmp_path, "cosmos")
    path = Path(cfg.world_model_env.model.checkpoint_dir) / "cosmos_wm_serving.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))
    with pytest.raises(ValueError, match=message):
        validate_offline_model_based_cfg(cfg)


RUBRIC_RECIPES = {
    "grpo": ("grpo", 4),
    "sequence_advantage": ("sequence_advantage", 1),
}


def rubric_recipe(tmp_path, name):
    cfg = prepared_recipe(tmp_path, algorithm=name)
    rubrics, windows = write_rubric_files(tmp_path)
    cfg.reward_model.rubrics_path = str(rubrics)
    cfg.offline_data.windows_path = str(windows)
    return cfg


@pytest.mark.parametrize("name", sorted(RUBRIC_RECIPES))
def test_rubric_recipes_judge_windows_from_pictures_alone(tmp_path, name):
    cfg = validate_offline_model_based_cfg(rubric_recipe(tmp_path, name))
    estimator, group_size = RUBRIC_RECIPES[name]
    assert cfg.algorithm.advantage_fn == f"rehearsal.training.advantages:{estimator}"
    assert cfg.algorithm.group_size == group_size
    assert cfg.reward_model.type == "rubric"
    assert Path(cfg.reward_model.protocol).stem == "fixture_robodojo_rubric"
    assert cfg.offline_data.sampling == "windows"
    assert cfg.env.train.max_steps_per_rollout_epoch == 40
    assert not cfg.runner.eval_at_start and not cfg.runner.imagined_eval_interval
    # The same IK as sparse PPO (the fixture's geometry replaces it above).
    ik = compose_case("robodojo", name).world_model_env.model.ik
    assert (ik.position_tolerance, ik.on_failure) == (0.03, "truncate")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("window_length", "30-observation windows"),
        ("sampling", "windows"),
    ],
)
def test_rubric_windows_must_match_the_protocol(tmp_path, change, message):
    cfg = rubric_recipe(tmp_path, "grpo")
    windows = Path(cfg.offline_data.windows_path)
    if change == "window_length":
        windows.write_text(
            json.dumps({**json.loads(windows.read_text()), "window_length": 30})
        )
    else:
        cfg.offline_data.sampling = "uniform_anchors"
    with pytest.raises(ValueError, match=message):
        validate_offline_model_based_cfg(cfg)
