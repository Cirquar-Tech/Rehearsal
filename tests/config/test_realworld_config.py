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

"""Realworld composed configuration and immutable artifact boundaries."""

import json
from pathlib import Path

import pytest
from _fakes.gigaworld import write_aloha_cosmos_checkpoint, write_gigaworld_checkpoint
from _fakes.realworld import make_realworld_config
from _fakes.recipe import compose_case, named_run
from omegaconf import OmegaConf

from rehearsal.config import validate_model_based_cfg
from rehearsal.embodiment_config import EmbodimentConfigs, policy_model_cfg
from rehearsal.offline_config import validate_offline_model_based_cfg


@pytest.fixture
def realworld_cfg(tmp_path, monkeypatch):
    return _prepared(tmp_path, monkeypatch)


def _prepared(tmp_path, monkeypatch, wm="saros", overrides=()):
    """Aloha with local world-model, policy, reward and data assets."""
    cfg = compose_case("aloha", wm=wm, overrides=overrides)
    local, payload = make_realworld_config(tmp_path, monkeypatch)
    model_type = cfg.world_model_env.model.model_type
    if model_type == "cosmos":
        checkpoint = write_aloha_cosmos_checkpoint(tmp_path / "cosmos", payload)
        local = {"checkpoint_dir": str(checkpoint), **_aloha_keys(local)}
    elif model_type == "gigaworld":
        checkpoint = write_gigaworld_checkpoint(
            tmp_path / "gigaworld", payload, "aloha_arx_x5"
        )
        local = {"checkpoint_dir": str(checkpoint), **_aloha_keys(local)}
    # A local OpenPI tokenizer cache; never the machine's real one.
    tokenizer = tmp_path / "openpi/big_vision/paligemma_tokenizer.model"
    tokenizer.parent.mkdir(parents=True)
    tokenizer.write_bytes(b"local-tokenizer-fixture")
    monkeypatch.setenv("OPENPI_DATA_HOME", str(tmp_path / "openpi"))
    cfg.world_model_env.model = OmegaConf.merge(
        OmegaConf.to_container(cfg.world_model_env.model, resolve=True), local
    )
    cfg.offline_data.root = str(tmp_path / "recordings")
    cfg.actor.model.model_path = str(tmp_path / "policy")
    stats = Path(cfg.actor.model.model_path) / "assets/test_realworld"
    stats.mkdir(parents=True)
    (stats / "norm_stats.json").write_text(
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
    (Path(cfg.actor.model.model_path) / "model.safetensors").write_bytes(
        b"header-only fixture"
    )
    cfg.reward_model.model.path = str(tmp_path / "reward")
    (tmp_path / "reward").mkdir()
    (tmp_path / "reward/config.json").write_text("{}")
    return cfg


def _aloha_keys(local):
    return {
        key: local[key]
        for key in ("realworld_urdf_path", "realworld_policy_state_source")
    }


@pytest.mark.parametrize(
    ("wm", "space", "conditions"),
    [
        ("cosmos", "eef_world16", 1),
        ("gigaworld", "eef_world16", 5),
    ],
)
def test_aloha_runs_on_cosmos_and_gigaworld(
    tmp_path, monkeypatch, wm, space, conditions
):
    from rehearsal.world_models import get_world_model_backend

    cfg = validate_offline_model_based_cfg(_prepared(tmp_path, monkeypatch, wm))
    model = cfg.world_model_env.model
    spec = get_world_model_backend(model.model_type).spec(cfg)
    assert spec.action_space == space and spec.chunk_length == 20
    assert cfg.world_model.condition_length == conditions
    assert list(model.cameras) == ["head", "left_wrist", "right_wrist"]
    if model.model_type == "gigaworld":
        assert model.domain == "aloha_arx_x5"
        assert cfg.offline_data.history_frames == 80
        assert list(cfg.offline_data.history_image_size) == [192, 256]
    cfg.world_model_env.model.realworld_urdf_path = str(tmp_path / "missing.urdf")
    with pytest.raises(FileNotFoundError, match="URDF"):
        validate_offline_model_based_cfg(cfg)


@pytest.mark.parametrize("wm", ["cosmos", "gigaworld"])
def test_external_robot_policy_and_world_model_share_one_recipe(
    tmp_path, monkeypatch, wm
):
    from _fakes import robots

    from rehearsal.embodiments import embodiment_for_cfg
    from rehearsal.policies.openpi.dataconfig import resolve_config
    from rehearsal.world_models import world_model_backend

    path = f"_fakes.robots:{wm}_arm_a"
    cfg = _prepared(
        tmp_path,
        monkeypatch,
        wm,
        overrides=[
            "env.train.embodiment_path=_fakes.robots:ArmA",
            "actor.model.embodiment=_fakes.policy_configs:arm_a",
            f"world_model_env.model.embodiment={path}",
        ],
    )
    cfg.env.train.env_type = "arm_a"
    run = validate_model_based_cfg(named_run(cfg))
    members = EmbodimentConfigs(run)
    cfg = members["arm_a"]
    robot = embodiment_for_cfg(cfg)
    assert isinstance(robot, robots.ArmA)
    policy = resolve_config(policy_model_cfg(members, rollout=True).embodiment)
    assert policy.checkpoint.embodiment == robot.name
    backend = world_model_backend(cfg)
    assert backend.spec(cfg).action_space == "eef_world16"
    runtime = backend.runtime_cfg(cfg, cfg.world_model_env.model)
    assert runtime.embodiment == path
    model = backend.build(runtime, engine=object())
    entry = getattr(robots, f"{wm}_arm_a")
    assert isinstance(model.adapter, entry.adapter_class())
    if wm == "gigaworld":
        assert model.domain == "aloha_arx_x5"
    else:
        assert model.contract["embodiment"] == "aloha_arx_x5"


def test_realworld_runs_shared_config_checks(realworld_cfg):
    from rehearsal.policies.openpi import get_policy_config

    cfg = validate_offline_model_based_cfg(realworld_cfg)
    policy = get_policy_config(cfg.actor.model)
    assert policy.config_name == "_fakes.policy_configs:realworld"
    assert cfg.reward_model.type == "sparse"
    assert cfg.env.train.max_episode_steps == 0


@pytest.mark.parametrize(
    "key,value",
    [
        ("env.train.max_episode_steps", 400),
        ("runner.eval_at_start", True),
        ("actor.model.embodiment", "_fakes.policy_configs:robocasa"),
        ("world_model_env.model.image_size", [480, 640]),
        ("world_model_env.model.domain", "robocasa_panda_omron"),
        ("world_model_env.model.realworld_policy_state_source", "command_v1"),
    ],
)
def test_realworld_rejects_incompatible_options(realworld_cfg, key, value):
    OmegaConf.update(realworld_cfg, key, value)
    with pytest.raises(ValueError):
        validate_offline_model_based_cfg(realworld_cfg)


@pytest.mark.parametrize(
    "key,value,match",
    [
        # Checks the backends own now, not the realworld embodiment.
        (
            "actor.model.embodiment",
            "_fakes.policy_configs:robocasa",
            "trained for 'robocasa', not 'realworld'",
        ),
        ("actor.model.embodiment", "???", "actor.model.embodiment"),
        ("actor.model.embodiment", "unregistered", "Unknown OpenPI config"),
        (
            "actor.model.openpi.discrete_state_input",
            False,
            "trained with discrete_state_input=True",
        ),
        ("actor.model.openpi.pi05", False, "trained with pi05=True"),
        ("actor.model.openpi.num_images_in_input", 3, "Unknown actor.model.openpi"),
        # Reject removed options.
        (
            "actor.model.openpi.config_name",
            "old_selector",
            "Unknown actor.model.openpi",
        ),
        ("actor.model.openpi.training_precision", "bf16_mixed", "Unknown actor.model"),
        ("actor.model.openpi.value_after_vlm", True, "Unknown actor.model.openpi"),
        ("actor.model.openpi.cameras", {"observation/image": "front"}, "front"),
        ("actor.model.openpi.image_resolution", [224], "image_resolution"),
        ("actor.model.model_type", "octo", "Unknown policy backend 'octo'"),
        (
            "world_model_env.model.image_size",
            [480, 640],
            "training_resolution_buckets",
        ),
        (
            "world_model_env.model.realworld_policy_state_source",
            "command_v1",
            "realworld_policy_state_source",
        ),
        (
            "world_model_env.model.embodiment",
            "unknown_v1",
            "Unknown Saros embodiment",
        ),
        ("world_model_env.model.model_type", "world_model_wan", "Unsupported world"),
    ],
)
def test_realworld_backends_own_policy_and_world_model_contracts(
    realworld_cfg, key, value, match
):
    OmegaConf.update(realworld_cfg, key, value, force_add=True)
    with pytest.raises(ValueError, match=match):
        validate_offline_model_based_cfg(realworld_cfg)


def test_realworld_qwen_critic_validates(realworld_cfg, tmp_path):
    from _fakes.qwen_critic import local_qwen_assets

    realworld_cfg.actor.model.critic.type = "qwen_distributional"
    realworld_cfg.actor.model.critic.model_path = local_qwen_assets(tmp_path / "qwen")
    validate_offline_model_based_cfg(realworld_cfg)


def _write_stats(root, changes):
    stats = {
        name: {
            "mean": [0.0] * 14,
            "std": [1.0] * 14,
            "q01": [-1.0] * 14,
            "q99": [1.0] * 14,
        }
        for name in ("state", "actions")
    }
    for (name, key), value in changes.items():
        if value is None:
            del stats[name][key]
        else:
            stats[name][key] = value
    path = Path(root) / "assets/test_realworld/norm_stats.json"
    path.write_text(json.dumps({"norm_stats": stats}))


@pytest.mark.parametrize(
    "changes",
    [
        {("state", "std"): [1.0] * 13 + [0.0]},
        {("actions", "std"): [1.0] * 13 + [-1.0]},
        {("state", "mean"): [0.0] * 13},
        {("actions", "q99"): [1.0] * 13 + [float("nan")]},
        {("state", "q01"): None},
    ],
)
def test_realworld_checkpoint_requires_positive_finite_14_dim_stats(
    realworld_cfg, changes
):
    from rehearsal.policies.openpi.contracts import (
        checkpoint_contract,
        validate_checkpoint,
    )

    contract = checkpoint_contract("_fakes.policy_configs:realworld")
    assert contract.embodiment == "realworld" and contract.stats_dim == 14
    assert contract.positive_std and contract.config_json is None
    root = realworld_cfg.actor.model.model_path
    validate_checkpoint("_fakes.policy_configs:realworld", root)
    _write_stats(root, changes)
    with pytest.raises((ValueError, KeyError)):
        validate_checkpoint("_fakes.policy_configs:realworld", root)
    with pytest.raises((ValueError, KeyError)):
        validate_offline_model_based_cfg(realworld_cfg)


@pytest.mark.parametrize(
    "missing",
    ["model.safetensors", "assets/test_realworld/norm_stats.json", "tokenizer"],
)
def test_realworld_missing_policy_files_fail_without_download(
    realworld_cfg, tmp_path, missing
):
    if missing == "tokenizer":
        (tmp_path / "openpi/big_vision/paligemma_tokenizer.model").unlink()
        match = "OPENPI_DATA_HOME"
    else:
        (Path(realworld_cfg.actor.model.model_path) / missing).unlink()
        match = "OpenPI checkpoint file missing"
    with pytest.raises(FileNotFoundError, match=match):
        validate_offline_model_based_cfg(realworld_cfg)


def test_rollout_checkpoint_uses_its_own_normalization_assets(realworld_cfg, tmp_path):
    root = tmp_path / "rollout"
    realworld_cfg.rollout.model.model_path = str(root)
    weights = root / "actor/model_state_dict/full_weights.pt"
    weights.parent.mkdir(parents=True)
    weights.touch()
    with pytest.raises(FileNotFoundError, match="rollout/assets/test_realworld"):
        validate_offline_model_based_cfg(realworld_cfg)
    (root / "assets/test_realworld").mkdir(parents=True)
    _write_stats(root, {})
    validate_offline_model_based_cfg(realworld_cfg)


def test_missing_urdf_stops_before_model_workers(realworld_cfg):
    realworld_cfg.world_model_env.model.realworld_urdf_path = None
    with pytest.raises(FileNotFoundError, match=r"paths\.realworld\.urdf"):
        validate_offline_model_based_cfg(realworld_cfg)


#: Aloha PPO scored by the rubric reward on its windows.
RUBRIC = [
    "reward_model=realworld_rubric",
    "embodiments.realworld.offline_data.sampling=windows",
    "env.train.max_steps_per_rollout_epoch=40",
]


def test_the_rubric_reward_judges_alohas_windows(tmp_path, monkeypatch):
    from _fakes.realworld import write_rubric_files

    cfg = _prepared(tmp_path, monkeypatch, overrides=RUBRIC)
    rubrics, windows = write_rubric_files(tmp_path)
    cfg.reward_model.rubrics_path = str(rubrics)
    cfg.offline_data.windows_path = str(windows)
    cfg = validate_offline_model_based_cfg(cfg)
    assert Path(cfg.reward_model.protocol).stem == "fixture_realworld_rubric"
    assert cfg.reward_model.type == "rubric"
    payload = json.loads(rubrics.read_text())
    payload["protocol"]["name"] = "different_protocol"
    rubrics.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Rubric protocol"):
        validate_offline_model_based_cfg(cfg)
    (tmp_path / "other").mkdir()
    other = _prepared(tmp_path / "other", monkeypatch, overrides=RUBRIC[:1])
    other.reward_model.rubrics_path = str(rubrics)
    with pytest.raises(ValueError, match="judges 40 observations"):
        validate_offline_model_based_cfg(other)
