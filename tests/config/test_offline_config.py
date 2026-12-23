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

"""Offline recipes do not normalize unused online workers into existence."""

from dataclasses import replace

import pytest
import yaml
from _fakes.recipe import named_run, on_defaults, reward_defaults
from _fakes.reward_protocols import protocol_path, rubric_protocol
from omegaconf import DictConfig, OmegaConf

from rehearsal.config import validate_model_based_cfg
from rehearsal.offline_config import (
    _check_context_sampler,
    validate_offline_model_based_cfg,
)
from rehearsal.policies import policy_backend
from rehearsal.rewards import reward_spec
from rehearsal.rewards.sparse import load_sparse_protocol
from rehearsal.world_models import world_model_backend

REALWORLD_TASKS = ["handover", "other"]


@pytest.fixture
def offline_cfg(aloha_config_factory, monkeypatch):
    """An Aloha configuration with tiny, isolated model assets."""
    monkeypatch.delenv("REHEARSAL_MODEL_ROOT", raising=False)
    return aloha_config_factory()


def test_multitask_config_preserves_mixed_task_selection(offline_cfg):
    cfg = validate_offline_model_based_cfg(offline_cfg)
    assert list(cfg.offline_data.tasks) == REALWORLD_TASKS
    assert cfg.offline_data.sampling == "uniform_anchors"
    assert cfg.world_model_env.model.model_type == "saros"


@pytest.mark.parametrize(
    "key,value",
    [
        ("tasks", []),
        ("tasks", REALWORLD_TASKS[:1]),
        ("tasks", [*REALWORLD_TASKS, "handover"]),
        ("tasks", "handover"),
        ("tasks", [*REALWORLD_TASKS[:-1], "../outside"]),
        ("tasks", [*REALWORLD_TASKS[:-1], 2]),
        ("sampling", "uniform_anchors_with_replacement"),
    ],
)
def test_multitask_config_rejects_invalid_selection(offline_cfg, key, value):
    offline_cfg.offline_data[key] = value
    with pytest.raises(ValueError, match=r"task|sampling|uniform"):
        validate_offline_model_based_cfg(offline_cfg)


@pytest.mark.parametrize(
    "key,value",
    [("eval_at_start", True), ("imagined_eval_interval", 5)],
)
def test_multitask_config_rejects_eval(offline_cfg, key, value):
    offline_cfg.runner[key] = value
    with pytest.raises(ValueError, match="no simulator evaluation"):
        validate_offline_model_based_cfg(offline_cfg)


def test_offline_config_accepts_world_model_plugin(offline_cfg):
    path = "rehearsal.world_models.saros.backend:SarosBackend"
    offline_cfg.world_model_env.model.model_type = path
    cfg = validate_offline_model_based_cfg(offline_cfg)
    assert cfg.world_model_env.model.model_type == path


def test_policy_plugin_owns_critic_validation(offline_cfg):
    model = offline_cfg.actor.model
    model.critic.type = "linear"
    with pytest.raises(ValueError, match="Unknown critic backend"):
        validate_offline_model_based_cfg(offline_cfg)

    model.model_type = "_fakes.toy_policy:AdapterBackend"
    assert validate_offline_model_based_cfg(offline_cfg) is offline_cfg
    for kind in ("qwen_distributional", "mlp"):
        model.critic.type = kind
        with pytest.raises(ValueError, match="requires a linear critic"):
            validate_offline_model_based_cfg(offline_cfg)


def test_reward_can_require_more_camera_views_than_the_policy(offline_cfg, monkeypatch):
    # Both policy and WM need only the head camera. The scoring protocol
    # still consumes the wrist views, which must be generated for every chunk.
    def head_only(spec):
        return lambda cfg: replace(spec(cfg), cameras=("head",))

    for backend in (world_model_backend(offline_cfg), policy_backend(offline_cfg)):
        monkeypatch.setattr(backend, "spec", head_only(backend.spec))
    with pytest.raises(
        ValueError, match=r"rewards read cameras .*left_wrist.*right_wrist"
    ):
        validate_offline_model_based_cfg(offline_cfg)


@pytest.mark.parametrize("model_type", ["world_model_wan", "genie", None])
def test_offline_config_rejects_unregistered_world_model(offline_cfg, model_type):
    """A model type must be a registered name or an import path."""
    offline_cfg.world_model_env.model.model_type = model_type
    with pytest.raises(ValueError, match="Unsupported world model"):
        validate_offline_model_based_cfg(offline_cfg)


@pytest.mark.parametrize("model_type", ["pi0_fast", None])
def test_offline_config_rejects_unregistered_policy(offline_cfg, model_type):
    """An actor model_type that is neither registered nor an import path fails."""
    offline_cfg.actor.model.model_type = model_type
    with pytest.raises(ValueError, match="Unknown policy backend"):
        validate_offline_model_based_cfg(offline_cfg)


def test_offline_recipe_has_no_removed_wan_selection_keys(offline_cfg):
    """wan_impl/wan_pipeline were replaced by model_type, without an alias."""
    model = offline_cfg.world_model_env.model
    assert model.model_type == "saros"
    assert "wan_impl" not in model and "wan_pipeline" not in model
    assert "num_images_in_input" not in offline_cfg.actor.model.openpi


def test_offline_recipes_default_to_local_logging(offline_cfg: DictConfig) -> None:
    """W&B settings remain available for runs that explicitly enable the backend."""
    cfg = validate_offline_model_based_cfg(offline_cfg)
    logger = cfg.runner.logger
    assert list(logger.logger_backends) == ["tensorboard"]
    assert logger.project_name == "rehearsal"
    assert logger.wandb_mode is None
    assert logger.wandb_init_timeout == 300


@pytest.mark.parametrize("wandb_mode", ["online", "offline"])
def test_offline_recipes_allow_dual_logging_and_explicit_wandb_mode(
    aloha_config_factory, wandb_mode: str
) -> None:
    """Hydra overrides can add W&B without changing MBRL's data source."""
    cfg = aloha_config_factory(
        overrides=[
            "runner.logger.logger_backends=[wandb,tensorboard]",
            f"runner.logger.wandb_mode={wandb_mode}",
        ]
    )
    cfg = validate_offline_model_based_cfg(cfg)
    assert list(cfg.runner.logger.logger_backends) == ["wandb", "tensorboard"]
    assert cfg.runner.logger.wandb_mode == wandb_mode
    assert cfg.runner.logger.project_name == "rehearsal"


def test_ppo_sparse_recipe_validates_without_rubric_assets(
    offline_cfg: DictConfig,
) -> None:
    """PPO with sparse rewards needs no Rubric assets."""
    cfg = validate_offline_model_based_cfg(offline_cfg)
    before = OmegaConf.to_container(cfg, resolve=True)
    assert (
        OmegaConf.to_container(validate_offline_model_based_cfg(cfg), resolve=True)
        == before
    )
    assert cfg.algorithm.advantage_fn == "rehearsal.training.advantages:gae"
    assert cfg.algorithm.group_size == 1 and cfg.actor.model.add_value_head
    assert cfg.actor.model.openpi.ignore_last is True
    assert cfg.reward_model.type == "sparse"
    assert cfg.reward_model.inference_micro_batch_size == 20
    assert "rubrics_path" not in cfg.reward_model
    assert cfg.reward_model.protocol == protocol_path("realworld", "sparse")
    protocol = load_sparse_protocol(cfg.reward_model.protocol)
    assert protocol.frames == "all" and protocol.terminate_on_success
    assert cfg.reward_model.reward == "binary"
    assert cfg.offline_data.sampling == "uniform_anchors"
    assert cfg.offline_data.windows_path is None
    assert list(cfg.offline_data.tasks) == REALWORLD_TASKS
    assert not cfg.runner.eval_at_start and cfg.runner.imagined_eval_interval == 0
    assert cfg.runner.resume_dir is None


@pytest.mark.parametrize(
    "key",
    [
        "algorithm.update_epoch",
        "actor.micro_batch_size",
        "actor.global_batch_size",
        "actor.branches_per_step",
    ],
)
def test_schedule_needs_positive_sizes(offline_cfg, key):
    OmegaConf.update(offline_cfg, key, 0)
    with pytest.raises(ValueError, match=key):
        validate_model_based_cfg(named_run(offline_cfg))


def test_offline_recipe_has_no_trainers_or_online_interpolations(offline_cfg):
    cfg = validate_offline_model_based_cfg(offline_cfg)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert "world_model_trainer" not in resolved
    assert "reward_model_trainer" not in resolved
    assert set(cfg.cluster) == {"num_nodes"}
    assert "reward" not in cfg.world_model_env.model
    assert "reward" not in cfg.world_model
    protocol = load_sparse_protocol(cfg.reward_model.protocol)
    assert protocol.terminate_on_success
    assert protocol.prompt.chat_template_kwargs == {"enable_thinking": False}
    assert protocol.images.cameras == ("head", "left_wrist", "right_wrist")
    assert cfg.reward_model.model.path == "models/aloha/reward_success"
    assert (protocol.positive, protocol.negative) == ("1", "0")
    assert cfg.reward_model.reward == "binary"
    assert protocol.images.swap_red_blue is False
    assert cfg.reward_model.success_threshold == 0.5
    assert protocol.images.size == (240, 320)
    assert protocol.images.layout == "separate"
    assert list(cfg.world_model_env.model.image_size) == [240, 320]
    assert cfg.runner.imagined_eval_interval == 0
    assert not cfg.runner.eval_at_start
    assert cfg.offline_data.anchor_stride == 20


def test_offline_wan_sampling_matches_reference_defaults(offline_cfg):
    """The offline layout uses Saros defaults without changing the policy."""
    policy_steps = offline_cfg.actor.model.num_steps
    cfg = validate_offline_model_based_cfg(offline_cfg)
    assert cfg.world_model_env.model.num_inference_steps == 50
    assert cfg.world_model_env.model.sigma_shift == 5.0
    assert cfg.world_model_env.model.seed == 0
    assert cfg.actor.model.num_steps == policy_steps
    # Rollout inherits the policy's step count even with a separate checkpoint.
    assert "num_steps" not in cfg.rollout.model


@pytest.mark.parametrize(
    "field,value",
    [
        ("num_inference_steps", True),
        ("num_inference_steps", 0),
        ("num_inference_steps", -1),
        ("num_inference_steps", 3.5),
        ("num_inference_steps", "50"),
        ("sigma_shift", 0),
        ("sigma_shift", -1),
        ("sigma_shift", float("inf")),
        ("sigma_shift", float("nan")),
        ("sigma_shift", True),
        ("sigma_shift", "5"),
        ("seed", True),
        ("seed", 1.5),
        ("seed", "0"),
        ("seed", -(2**63) - 1),
        ("seed", 2**64),
    ],
)
def test_offline_wan_sampling_rejects_invalid_values(offline_cfg, field, value):
    OmegaConf.update(offline_cfg, f"world_model_env.model.{field}", value)
    with pytest.raises(ValueError, match=field):
        validate_offline_model_based_cfg(offline_cfg)


def test_offline_wan_sampling_accepts_explicit_experiment_parameters(offline_cfg):
    offline_cfg.world_model_env.model.num_inference_steps = 10
    offline_cfg.world_model_env.model.sigma_shift = 2.0
    offline_cfg.world_model_env.model.seed = 73
    cfg = validate_offline_model_based_cfg(offline_cfg)
    assert cfg.world_model_env.model.num_inference_steps == 10
    assert cfg.world_model_env.model.sigma_shift == 2.0
    assert cfg.world_model_env.model.seed == 73


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("reward_model.trainable", False),
        ("reward_model.inference_micro_batch_size", 0),
        ("reward_model.success_threshold", 2.0),
        ("reward_model.reward", "unknown"),
        ("reward_model.protocol", "robodojo_toy"),
        ("rollout.use_sampling_seed", "false"),
        ("world_model_env.model.domain", "robocasa_panda_omron"),
    ],
)
def test_offline_config_rejects_unsafe_or_online_settings(offline_cfg, key, value):
    OmegaConf.update(offline_cfg, key, value, force_add=True)
    with pytest.raises(ValueError):
        validate_model_based_cfg(named_run(offline_cfg))


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("actor.model.num_action_chunks", 16, "16-action chunks"),
        ("reset_sampler.context_length", 4, "condition lengths differ"),
    ],
)
def test_offline_chunk_geometry_follows_the_world_model(
    offline_cfg, key, value, message
):
    """Chunk, anchor and context lengths follow the world model's spec."""
    OmegaConf.update(offline_cfg, key, value, force_add=True)
    with pytest.raises(ValueError, match=message):
        validate_offline_model_based_cfg(offline_cfg)


@pytest.mark.parametrize("chunks", [1, 3])
def test_offline_imagined_episode_length_is_a_recipe_choice(offline_cfg, chunks):
    offline_cfg.env.train.max_imagined_chunks_per_episode = chunks
    validate_offline_model_based_cfg(offline_cfg)


@pytest.mark.parametrize("direct_entry", [False, True])
def test_unregistered_embodiments_are_rejected(
    offline_cfg: DictConfig, direct_entry: bool
) -> None:
    """Both validation entries reject an unknown name without an external class."""
    offline_cfg.env.train.env_type = "unregistered_sim"
    validate = (
        validate_offline_model_based_cfg if direct_entry else validate_model_based_cfg
    )
    with pytest.raises(ValueError, match="unregistered_sim"):
        validate(offline_cfg if direct_entry else named_run(offline_cfg))


def test_wan_v4_offline_sizes_match_context_and_model(offline_cfg):
    """Realworld recordings stay native 480x640; Saros generates 240x320 views."""
    cfg = validate_offline_model_based_cfg(offline_cfg)
    assert list(cfg.offline_data.native_view_size) == [480, 640]
    assert list(cfg.world_model_env.model.image_size) == [240, 320]
    assert load_sparse_protocol(cfg.reward_model.protocol).images.size == (240, 320)


@pytest.mark.parametrize("image_size", [[480, 640], [320, 240]])
def test_wan_v4_offline_rejects_untrained_image_sizes(offline_cfg, image_size):
    """The sidecar's training buckets, not the embodiment, decide the size."""
    OmegaConf.update(offline_cfg, "world_model_env.model.image_size", image_size)
    with pytest.raises(ValueError, match="training_resolution_buckets"):
        validate_offline_model_based_cfg(offline_cfg)


def test_external_sparse_prompt_renders_the_task(offline_cfg):
    prompt = load_sparse_protocol(offline_cfg.reward_model.protocol).prompt
    assert prompt.images == "before_text"
    assert prompt.user.format(instruction="jump") == "Check: jump"


def test_offline_reward_model_override(offline_cfg, tmp_path):
    model_path = str(tmp_path / "replacement-sft-model")
    offline_cfg.paths.realworld.reward_model = model_path
    cfg = validate_offline_model_based_cfg(offline_cfg)
    assert cfg.reward_model.model.path == model_path
    assert "reward" not in cfg.world_model_env.model


@pytest.mark.parametrize(
    "key",
    [
        "use_rubric_reward",
        "rubric",
        "use_reward_model",
        "enabled",
        "trainable",
        "input_view",
        "extra_inputs",
        "vllm_max_length",
        "backbone",
        "from_pretrained",
        "processor_path",
        "precision",
        "vllm",
    ],
)
def test_reward_model_rejects_removed_settings(offline_cfg, key):
    OmegaConf.update(offline_cfg, f"reward_model.{key}", False, force_add=True)
    with pytest.raises(
        ValueError, match="Unknown reward_model settings for type=sparse"
    ):
        validate_offline_model_based_cfg(offline_cfg)


@pytest.mark.parametrize("value", ["qwen3_5_conditional_generation", "binary", None])
def test_reward_model_rejects_unknown_type(offline_cfg, value):
    offline_cfg.reward_model.type = value
    with pytest.raises(ValueError, match=r"Unknown reward_model\.type"):
        validate_offline_model_based_cfg(offline_cfg)


def test_a_rubric_protocol_must_be_one_the_embodiment_supplies(offline_cfg, tmp_path):
    checkpoint = tmp_path / "rubric-checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (tmp_path / "rubrics.json").write_text("{}")
    offline_cfg.reward_model = {
        **reward_defaults("rubric"),
        "protocol": "robodojo_toy",
        "model": {"path": str(checkpoint)},
        "rubrics_path": str(tmp_path / "rubrics.json"),
    }
    with pytest.raises(ValueError, match="uses cameras"):
        validate_offline_model_based_cfg(offline_cfg)


@pytest.mark.parametrize("key", ["rubrics_path", "soft_weight"])
def test_sparse_reward_model_rejects_rubric_settings(offline_cfg, key):
    """Rubric settings never ride along on a sparse reward model unread."""
    OmegaConf.update(
        offline_cfg,
        f"reward_model.{key}",
        "/your/path/missing/rubric-asset",
        force_add=True,
    )
    with pytest.raises(
        ValueError, match="Unknown reward_model settings for type=sparse"
    ):
        validate_offline_model_based_cfg(offline_cfg)


def test_realworld_runs_grpo_with_its_sparse_reward(aloha_config_factory):
    """Algorithms and reward models combine freely; no embodiment pins them."""
    cfg = validate_offline_model_based_cfg(
        aloha_config_factory(overrides=["algorithm=grpo"])
    )
    assert cfg.algorithm.advantage_fn == "rehearsal.training.advantages:grpo"
    assert cfg.reward_model.type == "sparse"


def _check_retire_full(algorithm="grpo", **reward):
    """Check ``retire_full`` with ``reward`` (a rubric by default)."""
    cfg = on_defaults(
        {
            "rollout": {"context": {"sampler": "retire_full"}},
            "env": {"train": {"env_type": "robocasa"}},
            "reward_model": reward or {"type": "rubric", "protocol": "robodojo_toy"},
        },
        algorithm=algorithm,
    )
    _check_context_sampler(cfg, reward_spec(cfg))


def test_retire_full_accepts_a_single_branch_with_a_full_mark():
    _check_retire_full(algorithm="ppo")


def test_retire_full_needs_full_marks_that_are_the_highest_reward(tmp_path):
    _check_retire_full()
    with pytest.raises(ValueError, match="does not report"):
        _check_retire_full(type="sparse", protocol=protocol_path("robocasa", "sparse"))
    protocol = rubric_protocol("robocasa")
    protocol["aggregation"] = {"method": "weighted_mean"}
    path = tmp_path / "weighted_mean.yaml"
    path.write_text(yaml.safe_dump(protocol))
    with pytest.raises(ValueError, match="highest reward"):
        _check_retire_full(type="rubric", protocol=str(path))
