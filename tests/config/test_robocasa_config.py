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

"""Validate RoboCasa component combinations without starting Ray."""

import json
from pathlib import Path

import pytest
import yaml
from _fakes.recipe import compose_case, named_run, server_options
from _fakes.reward_protocols import protocol_path, sparse_protocol
from _fakes.robocasa import (
    make_robocasa_config,
    policy_assets,
    rubric,
    window,
    write_rubrics,
    write_windows,
)
from _paths import REPO_ROOT
from omegaconf import OmegaConf, open_dict

from rehearsal.config import validate_model_based_cfg
from rehearsal.embodiment_config import EmbodimentConfigs, resolve_config
from rehearsal.offline_config import validate_offline_model_based_cfg
from rehearsal.rewards.config import normalize_reward_model_cfg


def _default_roots(monkeypatch):
    """Unset the asset roots: every path takes its default."""
    for name in ("REHEARSAL_DATA_ROOT", "REHEARSAL_MODEL_ROOT"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def cfg():
    return compose_case("robocasa", "grpo")


@pytest.fixture
def single_task_cfg():
    return compose_case(
        "robocasa",
        "grpo",
        overrides=["embodiments.robocasa.offline_data.tasks=[ArrangeBreadBasket]"],
    )


def test_robocasa_grpo_uses_an_image_rubric(cfg):
    assert cfg.algorithm.advantage_fn == "rehearsal.training.advantages:grpo"
    assert not cfg.actor.model.add_value_head
    assert cfg.actor.model.openpi.ignore_last
    assert cfg.actor.model.action_dim == 12
    assert cfg.actor.model.openpi.discrete_state_input is True
    assert cfg.world_model_env.model.domain == "robocasa_panda_omron"
    assert cfg.world_model_env.model.image_size == [256, 256]
    assert "reward" not in cfg.world_model
    assert cfg.reward_model.type == "rubric"
    assert cfg.reward_model.protocol == protocol_path("robocasa", "rubric")
    # Sparse-only image settings never reach the rubric reward model.
    for key in ("image_size", "swap_red_blue", "frame_scope", "emit_terminations"):
        assert key not in cfg.reward_model
    assert not cfg.runner.eval_at_start and cfg.runner.imagined_eval_interval == 0
    assert cfg.actor.model.embodiment == "_fakes.policy_configs:robocasa"
    assert cfg.offline_data.sampling == "windows"
    assert cfg.env.train.env_type == "robocasa"


def test_policy_checkpoint_defaults_to_the_model_root_and_keeps_override(
    cfg, monkeypatch
):
    _default_roots(monkeypatch)
    assert cfg.actor.model.model_path == "models/robocasa/policy"
    monkeypatch.setenv("REHEARSAL_MODEL_ROOT", "/your/path/models")
    assert cfg.actor.model.model_path == "/your/path/models/robocasa/policy"
    # A Hydra override of the entry wins over the root.
    moved = compose_case(
        "robocasa",
        "grpo",
        overrides=["paths.robocasa.policy=/your/path/overrides/robocasa-policy"],
    )
    assert moved.actor.model.model_path == "/your/path/overrides/robocasa-policy"


def test_world_and_reward_models_default_to_the_asset_roots(cfg, monkeypatch):
    _default_roots(monkeypatch)
    model = cfg.world_model_env.model
    assert model.init_checkpoint == "models/robocasa/saros/model.safetensors"
    assert model.saros_config_path == "models/robocasa/saros/saros_config.json"
    assert cfg.reward_model.model.path == "models/robocasa/reward_rubric"
    assert cfg.reward_model.rubrics_path == "data/robocasa/rubric/rubrics.json"
    assert cfg.offline_data.root == "data/robocasa/rollout"
    assert cfg.offline_data.windows_path == "data/robocasa/rubric/windows.json"
    monkeypatch.setenv("REHEARSAL_DATA_ROOT", "/your/path/data")
    monkeypatch.setenv("REHEARSAL_MODEL_ROOT", "/your/path/models")
    assert cfg.reward_model.model.path == "/your/path/models/robocasa/reward_rubric"
    assert (
        cfg.offline_data.windows_path == "/your/path/data/robocasa/rubric/windows.json"
    )
    # A Hydra override of the entry wins over the root.
    moved = compose_case(
        "robocasa",
        "grpo",
        overrides=["paths.robocasa.reward_model=/your/path/overrides/reward-model"],
    )
    assert moved.reward_model.model.path == "/your/path/overrides/reward-model"


def _local_assets(cfg, tmp_path, monkeypatch):
    """Give the policy and the scorer isolated checkpoint directories."""
    cache = tmp_path / "openpi"
    tokenizer = cache / "big_vision/paligemma_tokenizer.model"
    tokenizer.parent.mkdir(parents=True)
    tokenizer.write_bytes(b"local-tokenizer-fixture")
    monkeypatch.setenv("OPENPI_DATA_HOME", str(cache))
    cfg.actor.model.model_path = policy_assets(tmp_path / "policy")
    cfg.offline_data.root = str(tmp_path / "data")
    model = tmp_path / "rm"
    model.mkdir()
    (model / "config.json").write_text("{}")
    cfg.reward_model.model.path = str(model)


def test_full_cpu_validation(single_task_cfg, tmp_path, monkeypatch):
    _composite_assets(tmp_path, monkeypatch, cfg=single_task_cfg)
    run = validate_model_based_cfg(named_run(single_task_cfg))
    assert EmbodimentConfigs(run).first.env.train.max_imagined_chunks_per_episode == 2


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("offline_data.sampling", "uniform_anchors", "sampling=windows"),
        ("world_model_env.model.domain", "aloha_arx_x5", "no domain"),
    ],
)
def test_executed_osc12_bundle_rejects_mixed_protocols(
    single_task_cfg, tmp_path, monkeypatch, key, value, match
):
    _composite_assets(tmp_path, monkeypatch, cfg=single_task_cfg)
    OmegaConf.update(single_task_cfg, key, value)
    with pytest.raises(ValueError, match=match):
        validate_offline_model_based_cfg(single_task_cfg)


def test_protocol_uses_explicit_rubrics(single_task_cfg, tmp_path):
    cfg = single_task_cfg
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    definitions = Path(write_rubrics(tmp_path / "rubrics.json", [rubric()]))
    cfg.offline_data.windows_path = write_windows(
        tmp_path / "windows.json",
        {1700: ("ArrangeBreadBasket", [window()])},
    )
    cfg.reward_model.model.path = str(model)
    cfg.reward_model.rubrics_path = str(definitions)
    with open_dict(cfg):
        normalize_reward_model_cfg(cfg)
    assert cfg.reward_model.type == "rubric"
    assert cfg.reward_model.rubrics_path == str(definitions.resolve())
    assert cfg.reward_model.model.path == str(model.resolve())


def _composite_assets(tmp_path, monkeypatch, tasks=None, *, cfg=None, overrides=()):
    """Attach paired windows and Rubric assets to the selected components."""
    composed = (
        compose_case("robocasa", "grpo", overrides=overrides) if cfg is None else cfg
    )
    if tasks is None:
        tasks = composed.offline_data.tasks
    _local_assets(composed, tmp_path, monkeypatch)
    if composed.world_model_env.model.model_type == "saros":
        local, _ = make_robocasa_config(tmp_path / "wan")
        composed.world_model_env.model = OmegaConf.merge(
            OmegaConf.to_container(composed.world_model_env.model, resolve=True), local
        )
    ids = [f"{task}/OpenCabinet/execute" for task in tasks]
    rubrics = write_rubrics(tmp_path / "rubrics.json", [rubric(i) for i in ids])
    composed.reward_model.rubrics_path = rubrics
    composed.offline_data.windows_path = write_windows(
        tmp_path / "windows.json",
        {
            1700 + 50 * offset: (task, [window(rubric_id=ids[offset])])
            for offset, task in enumerate(tasks)
        },
    )
    return composed


def test_robocasa_full_cpu_validation(tmp_path, monkeypatch):
    cfg = validate_offline_model_based_cfg(_composite_assets(tmp_path, monkeypatch))
    assert cfg.offline_data.sampling == "windows"


def test_retire_full_validates_with_the_rubric_reward(tmp_path, monkeypatch):
    composed = _composite_assets(tmp_path, monkeypatch)
    with open_dict(composed):
        composed.rollout.context.sampler = "retire_full"
        composed.rollout.context.sampler_args = {"patience": 2}
    cfg = validate_offline_model_based_cfg(composed)
    assert cfg.rollout.context.sampler_args == {"patience": 2}


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ("another_protocol", "Rubric protocol"),
        ("rubrics_without_windows", "sampling=windows"),
    ],
)
def test_robocasa_rejects_partial_or_mixed_bundles(
    tmp_path, monkeypatch, change, match
):
    composed = _composite_assets(tmp_path, monkeypatch)
    rubrics = tmp_path / "rubrics.json"
    content = json.loads(rubrics.read_text())
    if change == "another_protocol":
        content["protocol"]["name"] = "different_protocol"
        rubrics.write_text(json.dumps(content))
    elif change == "rubrics_without_windows":
        composed.offline_data.sampling = "uniform_anchors"
        composed.offline_data.windows_path = None
    with pytest.raises(ValueError, match=match):
        validate_offline_model_based_cfg(composed)


@pytest.mark.parametrize(
    "key,value",
    [
        ("reward_model.soft_weight", 0.35),
        ("algorithm.rollout_epoch", 8),
        ("cluster.num_nodes", 2),
        ("world_model_env.total_num_envs", 32),
    ],
)
def test_budget_and_topology_can_be_overridden(tmp_path, monkeypatch, key, value):
    composed = _composite_assets(tmp_path, monkeypatch)
    OmegaConf.update(composed, key, value)
    validate_offline_model_based_cfg(composed)


@pytest.fixture
def composite_cfg(tmp_path, monkeypatch):
    return _composite_assets(tmp_path, monkeypatch)


def test_rubric_normalization_needs_the_server_settings_and_is_idempotent(
    composite_cfg,
):
    missing = composite_cfg.copy()
    missing.reward_model.server.options = None
    with pytest.raises(ValueError, match=r"server\.options must be a mapping"):
        validate_offline_model_based_cfg(missing)
    cfg = validate_offline_model_based_cfg(composite_cfg)
    rubric = cfg.reward_model
    assert rubric.protocol == protocol_path("robocasa", "rubric")
    # The rubric group's settings, with a longer prefill chunk,
    # weights released outside the scoring phase and one GPU per server.
    assert OmegaConf.to_container(rubric.server) == {
        "options": server_options(
            "rubric",
            chunked_prefill_size=16384,
            release_weights=True,
            engine_args={"dtype": "bfloat16", "random_seed": 42, "pp_size": 1},
        ),
        "urls": None,
        "gpus_per_server": 1,
    }
    assert "reward" not in cfg.world_model_env.model
    assert validate_offline_model_based_cfg(cfg).reward_model == rubric


@pytest.mark.parametrize(
    "key,value",
    [
        ("protocol", "missing_protocol"),
        ("protocol", None),
        ("soft_weight", -1),
        ("soft_weight", True),
        ("soft_weight", float("nan")),
        ("soft_weight", float("inf")),
        ("soft_weight", "0.5"),
        ("normalize_reward", 1),
        ("normalize_reward", None),
        ("enable_thinking", True),
        ("hard_weight", 2),
        ("inference_micro_batch_size", 0),
        ("inference_micro_batch_size", True),
        ("max_new_tokens", 0),
        ("max_new_tokens", 1.5),
        ("max_length", 1024),
        ("max_length", False),
        ("model.path", None),
        ("model.path", "/your/path/missing/joint-rubric"),
        ("model.precision", "fp16"),
        ("model.backbone", "qwen3_5"),
        ("engine", {"name": "vllm"}),
        ("model.adapter", "llava_custom"),
        ("backbone", "qwen3_5"),
        ("rubrics_path", ""),
    ],
)
def test_rubric_config_rejects_bad_settings(composite_cfg, key, value):
    OmegaConf.update(composite_cfg, f"reward_model.{key}", value, force_add=True)
    with pytest.raises(
        ValueError,
        match=rf"reward_model\.{key}|RoboCasa {key}|"
        rf"Unknown reward_model settings for type=rubric: \['{key}'\]|"
        rf"Unknown reward_model\.model settings: \['{key.split('.')[-1]}'\]",
    ):
        validate_offline_model_based_cfg(composite_cfg)


@pytest.mark.parametrize(
    "field,value",
    [
        # Removed switches: the reward model is always frozen and enabled.
        ("use_reward_model", False),
        ("trainable", True),
        ("use_rubric_reward", True),
        ("rubric", {"soft_weight": 0.5}),
        ("input_protocol", "unsupported_shape"),
        # Sparse-only settings: the rubric protocol fixes its own inputs.
        ("frame_scope", "window"),
        ("emit_terminations", False),
        ("image_size", [256, 256]),
        ("swap_red_blue", False),
        ("vllm_max_length", 16384),
    ],
)
def test_rubric_config_rejects_removed_or_sparse_settings(composite_cfg, field, value):
    OmegaConf.update(composite_cfg, f"reward_model.{field}", value, force_add=True)
    with pytest.raises(
        ValueError,
        match=rf"Unknown reward_model settings for type=rubric: \['{field}'\]",
    ):
        validate_offline_model_based_cfg(composite_cfg)


@pytest.mark.parametrize(
    "setting,value",
    [
        # Memory is sized by the launch, not configured.
        ("mem_fraction_static", 0.85),
        ("max_total_tokens", 131072),
        ("chunked_prefill_size", 0),
        ("cuda_graph", 1),
        ("cuda_graph", "false"),
        ("engine_args", {"context_length": 4096}),
        # Removed vLLM settings.
        ("gpu_memory_utilization", 0.6),
        ("kv_cache_memory_bytes", 8589934592),
        ("enforce_eager", False),
        ("timeout_seconds", 0),
        ("timeout_seconds", float("inf")),
        ("timeout_seconds", True),
        ("tensor_parallel_size", 2),
        ("dtype", "float16"),
    ],
)
def test_server_rejects_invalid_or_unreviewed_settings(composite_cfg, setting, value):
    OmegaConf.update(
        composite_cfg,
        f"reward_model.server.options.{setting}",
        value,
        force_add=True,
    )
    with pytest.raises(ValueError, match=r"reward_model\.server\.options"):
        validate_offline_model_based_cfg(composite_cfg)


@pytest.mark.parametrize("value", [None, 1, "config"])
def test_server_requires_a_settings_mapping(composite_cfg, value):
    OmegaConf.update(composite_cfg, "reward_model.server", value, force_add=True)
    with pytest.raises(ValueError, match=r"reward_model\.server must be a mapping"):
        validate_offline_model_based_cfg(composite_cfg)


def test_unsupported_openpi_noise_method_is_rejected(composite_cfg):
    composite_cfg.actor.model.openpi.noise_method = "unsupported"
    with pytest.raises(ValueError, match="noise_method"):
        validate_offline_model_based_cfg(composite_cfg)


# --------------------------------------------------------------------------
# Simulator evaluation: the eval pool derived from env.eval.simulator
# --------------------------------------------------------------------------


def _simulator_eval_cfg(tmp_path, monkeypatch):
    composed = _composite_assets(tmp_path, monkeypatch)
    composed.runner.imagined_eval_interval = 5
    return composed


def test_single_member_training_keeps_the_resolved_simulator_tasks(
    tmp_path, monkeypatch
):
    cfg = named_run(_simulator_eval_cfg(tmp_path, monkeypatch))
    assert cfg.env.eval.simulator.tasks is None
    cfg = validate_model_based_cfg(cfg)
    member = EmbodimentConfigs(cfg).first
    assert member.env.eval.simulator.tasks == member.offline_data.tasks


def test_recipe_declares_the_reference_simulator_protocol(cfg, monkeypatch):
    _default_roots(monkeypatch)
    simulator = cfg.env.eval.simulator
    assert simulator.env_script == "models/robocasa/simulator/env.sh"
    assert OmegaConf.to_container(simulator, resolve=True) == {
        "env_script": simulator.env_script,
        "split": "target",
        "seed": 7,
        "numpy_seed": 7,
        "policy_seed": 0,
        "episodes": 50,
        "replan_steps": 20,
        "tasks": None,
        "scene_cache": "data/robocasa/scene_cache",
        "scenes_per_task": 50,
        "slots_per_gpu": 8,
        "episode_attempts": 3,
        "render": "last",
    }
    assert cfg.env.eval.max_steps_per_rollout_epoch == 4360
    moved = compose_case(
        "robocasa",
        "grpo",
        overrides=["paths.robocasa.simulator=/your/path/overrides/env.sh"],
    )
    assert moved.env.eval.simulator.env_script == "/your/path/overrides/env.sh"


@pytest.mark.parametrize("replan", [10, 40])
def test_simulator_eval_replan_must_match_the_policy_chunk(
    tmp_path, monkeypatch, replan
):
    composed = _simulator_eval_cfg(tmp_path, monkeypatch)
    composed.env.eval.simulator.replan_steps = replan
    with pytest.raises(ValueError, match="replan_steps"):
        validate_offline_model_based_cfg(composed)


def test_multitask_eval_without_a_simulator_is_still_rejected(tmp_path, monkeypatch):
    composed = _simulator_eval_cfg(tmp_path, monkeypatch)
    composed.env.eval.simulator = None
    with pytest.raises(ValueError, match="no simulator evaluation"):
        validate_offline_model_based_cfg(composed)


def test_robocasa_grpo_with_a_sparse_reward_model(tmp_path, monkeypatch):
    """No embodiment rule pairs RoboCasa or GRPO with the rubric reward."""
    composed = _composite_assets(tmp_path, monkeypatch)
    checkpoint = tmp_path / "sparse-checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"model_type": "qwen3_5"}')
    protocol = sparse_protocol("realworld")
    protocol["prompt"]["user"] = "Task: {instruction}\nDone? Answer 1 or 0."
    protocol["images"].update(cameras=["left", "right", "wrist"], size=[256, 256])
    (tmp_path / "fixture_robocasa_sparse.yaml").write_text(yaml.safe_dump(protocol))
    sparse = OmegaConf.load(REPO_ROOT / "configs/reward_model/sparse.yaml")
    composed.reward_model = OmegaConf.merge(
        sparse,
        {
            "model": {"path": str(checkpoint)},
            "protocol": str(tmp_path / "fixture_robocasa_sparse.yaml"),
        },
    )
    cfg = validate_offline_model_based_cfg(composed)
    assert cfg.algorithm.advantage_fn == "rehearsal.training.advantages:grpo"
    assert cfg.reward_model.type == "sparse"
    # A protocol may only read cameras this embodiment records.
    protocol["images"]["cameras"] = ["left", "head"]
    (tmp_path / "fixture_robocasa_sparse.yaml").write_text(yaml.safe_dump(protocol))
    composed.reward_model.protocol = str(tmp_path / "fixture_robocasa_sparse.yaml")
    with pytest.raises(ValueError, match="uses cameras \\['head'\\]"):
        validate_offline_model_based_cfg(composed)


def test_a_windows_file_may_cover_more_tasks_than_the_recipe(tmp_path, monkeypatch):
    composed = _composite_assets(
        tmp_path,
        monkeypatch,
        ("ArrangeBreadBasket", "PickPlaceCounterToCabinet", "WashLettuce"),
    )
    validate_offline_model_based_cfg(composed)


def test_robocasa_rollout_must_match_the_rubric_window(tmp_path, monkeypatch):
    composed = _composite_assets(tmp_path, monkeypatch)
    composed.env.train.max_steps_per_rollout_epoch = 60
    with pytest.raises(ValueError, match="judges 40 observations"):
        validate_offline_model_based_cfg(composed)


def test_grpo_advantage_epsilon_is_a_recipe_choice(composite_cfg):
    composite_cfg.algorithm.grpo.advantage_epsilon = 1.0e-4
    cfg = validate_offline_model_based_cfg(composite_cfg)
    assert cfg.algorithm.grpo.advantage_epsilon == 1.0e-4


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("slots_per_gpu", 0, "slots_per_gpu must be at least 1"),
        ("scenes_per_task", 0, "scenes_per_task must be at least 1"),
        ("episode_attempts", 0, "episode_attempts must be at least 1"),
        ("render", "sometimes", "render must be every or last"),
    ],
)
def test_fixed_scene_eval_settings_are_checked(
    tmp_path, monkeypatch, key, value, match
):
    composed = _simulator_eval_cfg(tmp_path, monkeypatch)
    composed.env.eval.simulator[key] = value
    with pytest.raises(ValueError, match=match):
        validate_offline_model_based_cfg(composed)


def test_grpo_retire_full_with_separate_reward_phase(tmp_path, monkeypatch):
    from rehearsal.rollout.manager import groups_per_step
    from rehearsal.rollout.worker import rollout_options

    cfg = validate_offline_model_based_cfg(
        _composite_assets(
            tmp_path,
            monkeypatch,
            overrides=[
                "rollout.context.sampler=retire_full",
                "rollout.phases=[[policy,world_model],[reward]]",
            ],
        )
    )
    assert groups_per_step(cfg) == 4 and cfg.algorithm.group_size == 4
    assert rollout_options(resolve_config(named_run(cfg))).phases == (
        frozenset({"policy", "world_model"}),
        frozenset({"reward"}),
    )
    assert cfg.rollout.context.sampler == "retire_full"
    assert cfg.reward_model.server.options.release_weights
    assert cfg.algorithm.advantage_fn == "rehearsal.training.advantages:grpo"


def test_robocasa_gives_each_gpu_its_own_reward_server(tmp_path, monkeypatch):
    from rehearsal.rewards import reward_spec
    from rehearsal.rewards.sglang.serve import server_arguments

    reward = OmegaConf.to_container(compose_case("robocasa", "grpo").reward_model)
    assert reward["server"]["gpus_per_server"] == 1
    assert reward["server"]["options"]["engine_args"] == {
        "dtype": "bfloat16",
        "random_seed": 42,
        "pp_size": 1,
    }
    assert (reward["inference_micro_batch_size"], reward["max_length"]) == (8, 16384)
    cfg = validate_offline_model_based_cfg(_composite_assets(tmp_path, monkeypatch))
    # The KV pool holds 8 requests of 16,384 tokens: 8 GiB.
    arguments = server_arguments(
        cfg.reward_model, host="h", port=1, shape=reward_spec(cfg).srt
    )

    def value(flag):
        return arguments[arguments.index(flag) + 1]

    assert value("--max-total-tokens") == str(8 * 16384)
    assert value("--context-length") == "16384"
    assert value("--max-running-requests") == "8"
    assert value("--pp-size") == "1"


def test_sequence_advantage_uses_a_subtask_critic_and_normalized_reward(
    tmp_path, monkeypatch
):
    raw = compose_case("robocasa", "sequence_advantage")
    cfg = validate_offline_model_based_cfg(
        _composite_assets(tmp_path, monkeypatch, cfg=raw)
    )
    assert cfg.offline_data.sampling == "windows"
    assert cfg.reward_model.normalize_reward is True
    assert (
        cfg.algorithm.advantage_fn == "rehearsal.training.advantages:sequence_advantage"
    )
    assert cfg.algorithm.gamma == 1.0
    assert cfg.algorithm.group_size == 1 and cfg.algorithm.normalize_advantages
    model = cfg.actor.model
    assert model.add_value_head and model.openpi.noise_method == "flow_sde"
    critic = model.critic
    assert (critic.type, critic.subtask) == ("qwen_distributional", True)
    assert (critic.value_min, critic.value_max) == (0.0, 1.0)


def _cosmos_world_model(cfg, root):
    """Point the selected model at a minimal RoboCasa serving contract."""
    root.mkdir(parents=True)
    contract = {
        "embodiment": "robocasa",
        "views": ["left", "right", "wrist"],
        "height": 256,
        "width": 256,
        "chunk_length": 20,
        "action_dim": 12,
        "state_dim": 16,
    }
    (root / "cosmos_wm_serving.json").write_text(json.dumps(contract))
    cfg.world_model_env.model.checkpoint_dir = str(root)
    return cfg


def _sparse_assets(tmp_path, monkeypatch, wm):
    raw = compose_case("robocasa", wm=wm)
    assert raw.paths.robocasa.success_reward_model.endswith("robocasa/reward_success")
    _local_assets(raw, tmp_path, monkeypatch)
    return raw


def test_cosmos_runs_sparse_ppo(tmp_path, monkeypatch):
    raw = _sparse_assets(tmp_path, monkeypatch, "cosmos")
    assert raw.paths.robocasa.cosmos.endswith("robocasa/cosmos3")
    cfg = validate_offline_model_based_cfg(
        _cosmos_world_model(raw, tmp_path / "cosmos")
    )
    assert (
        cfg.algorithm.advantage_fn == "rehearsal.training.advantages:gae"
        and cfg.actor.model.add_value_head
    )
    assert cfg.actor.model.critic.type == "qwen_distributional"
    assert list(cfg.actor.model.critic.views) == ["left", "right", "wrist"]
    assert cfg.actor.model.critic.state_dim == 16
    reward = cfg.reward_model
    assert (reward.type, Path(reward.protocol).stem) == (
        "sparse",
        "fixture_robocasa_sparse",
    )
    assert reward.server.options.release_weights
    assert reward.server.gpus_per_server == 1
    model = cfg.world_model_env.model
    assert (model.model_type, model.serving.release_memory) == ("cosmos", True)
    assert cfg.world_model.condition_length == cfg.reset_sampler.context_length == 1
    assert cfg.offline_data.sampling == "uniform_anchors"


def test_cosmos_runs_grpo_with_the_same_rubric(tmp_path, monkeypatch):
    raw = compose_case("robocasa", "grpo", "cosmos")
    saros = compose_case("robocasa", "grpo", "saros")
    assert raw.reward_model == saros.reward_model
    assert raw.algorithm == saros.algorithm
    _composite_assets(tmp_path, monkeypatch, cfg=raw)
    cfg = validate_offline_model_based_cfg(
        _cosmos_world_model(raw, tmp_path / "cosmos")
    )
    assert cfg.world_model_env.model.model_type == "cosmos"
    assert (
        cfg.algorithm.advantage_fn == "rehearsal.training.advantages:grpo"
        and cfg.reward_model.type == "rubric"
    )


def test_gigaworld_runs_sparse_ppo_with_recorded_history(tmp_path, monkeypatch):
    import shutil

    from _paths import FIXTURES_DIR

    raw = _sparse_assets(tmp_path, monkeypatch, "gigaworld")
    assert raw.paths.robocasa.gigaworld.endswith("robocasa/gigaworld")
    checkpoint = tmp_path / "gigaworld"
    checkpoint.mkdir()
    shutil.copy(FIXTURES_DIR / "gigaworld/gigaworld_config.json", checkpoint)
    raw.world_model_env.model.checkpoint_dir = str(checkpoint)
    cfg = validate_offline_model_based_cfg(raw)

    model = cfg.world_model_env.model
    assert (model.model_type, model.embodiment, model.domain) == (
        "gigaworld",
        "robocasa",
        "robocasa_osc12",
    )
    from rehearsal.world_models.gigaworld.backend import GigaWorldBackend

    assert GigaWorldBackend().spec(cfg).action_space == "executed_osc12"
    assert model.state_transform == "rehearsal.embodiments.robocasa.poses:yaw_only_base"
    assert model.serving.release_memory and model.serving.compile
    assert cfg.offline_data.history_frames == 80
    assert cfg.offline_data.sampling == "uniform_anchors"
    assert (cfg.world_model.condition_length, cfg.world_model.target_length) == (5, 20)
    assert (
        cfg.algorithm.advantage_fn == "rehearsal.training.advantages:gae"
        and cfg.actor.model.critic.state_dim == 16
    )
    reward = cfg.reward_model
    assert (reward.type, Path(reward.protocol).stem) == (
        "sparse",
        "fixture_robocasa_sparse",
    )
    assert reward.server.gpus_per_server == 1 and reward.server.options.release_weights


def test_gigaworld_refuses_contexts_without_its_history(tmp_path):
    import shutil

    from _paths import FIXTURES_DIR

    from rehearsal.embodiments import get_embodiment
    from rehearsal.world_models.gigaworld.backend import GigaWorldBackend

    cfg = compose_case("robocasa", wm="gigaworld")
    checkpoint = tmp_path / "gigaworld"
    checkpoint.mkdir()
    shutil.copy(FIXTURES_DIR / "gigaworld/gigaworld_config.json", checkpoint)
    cfg.world_model_env.model.checkpoint_dir = str(checkpoint)
    backend, embodiment = GigaWorldBackend(), get_embodiment("robocasa")
    backend.validate_offline_cfg(cfg, embodiment)
    for key, value, message in (
        ("offline_data.history_frames", 0, "history_frames=80"),
        ("world_model.condition_length", 1, "condition_length=5"),
        ("world_model.target_length", 10, "predicts 20 frames"),
        ("world_model_env.model.cameras", ["right", "left", "wrist"], "views"),
        ("world_model_env.model.domain", "???", "world_model_env.model.domain"),
        ("world_model_env.model.domain", 0, "world_model_env.model.domain"),
        ("world_model_env.model.domain", "robocasa_panda_omron", "serves no"),
    ):
        broken = cfg.copy()
        OmegaConf.update(broken, key, value)
        with pytest.raises(ValueError, match=message):
            backend.validate_offline_cfg(broken, embodiment)
    # A matching robot plugin still has to fit the selected checkpoint domain.
    cfg.world_model_env.model.embodiment = "robodojo"
    with pytest.raises(ValueError, match="action width is 12; robodojo sends 20"):
        backend.validate_offline_cfg(cfg, get_embodiment("robodojo"))
