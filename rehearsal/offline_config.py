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

"""Validate offline policy updates without unused trainer configs."""

from __future__ import annotations

from omegaconf import DictConfig, open_dict

from rehearsal.config import check_algorithm, check_world_model
from rehearsal.core.reward import RewardSpec
from rehearsal.core.specs import PolicySpec, check_specs


def _check_context_sampler(cfg: DictConfig, reward: RewardSpec) -> None:
    """A sampler that reads full marks (``needs_full_marks``) needs whole
    groups and a reward model whose full marks are its highest reward."""
    from rehearsal.registry import resolve
    from rehearsal.rollout.contexts import CONTEXT_SAMPLERS, ContextSpec

    spec = ContextSpec.from_config(cfg.rollout)
    sampler = resolve(spec.sampler, registry=CONTEXT_SAMPLERS, kind="context sampler")
    if not sampler.needs_full_marks:
        return
    marks = reward.full_marks
    if marks == "absent":
        raise ValueError(
            f"rollout.context.sampler={spec.sampler} reads full marks, which the "
            f"{cfg.reward_model.type} reward model does not report."
        )
    if marks != "maximum":
        raise ValueError(
            f"rollout.context.sampler={spec.sampler} needs full marks to be "
            f"the highest reward; {cfg.reward_model.type} does not guarantee it."
        )


def _normalize_simulator_eval(cfg: DictConfig, embodiment) -> None:
    """Fill the evaluated tasks and check the fixed-scene evaluation settings."""
    simulator = cfg.env.eval.simulator
    if simulator is None:
        raise ValueError(
            f"Embodiment {embodiment.name!r} has no simulator evaluation "
            "configured (env.eval.simulator); set runner.eval_at_start=false and "
            "runner.imagined_eval_interval=0."
        )
    with open_dict(cfg):
        if simulator.tasks is None:
            simulator.tasks = embodiment.simulator_tasks(cfg)
        if simulator.replan_steps != cfg.actor.model.num_action_chunks:
            raise ValueError(
                "env.eval.simulator.replan_steps must equal actor.model.num_action_chunks."
            )
        for key in ("scenes_per_task", "slots_per_gpu", "episode_attempts"):
            simulator[key] = int(simulator[key])
            if simulator[key] < 1:
                raise ValueError(f"env.eval.simulator.{key} must be at least 1.")
        if simulator.render not in ("every", "last"):
            raise ValueError("env.eval.simulator.render must be every or last.")


def validate_training_settings(cfg: DictConfig) -> None:
    """Check the run's algorithm and update sizes once, including for replay."""
    check_algorithm(cfg)
    step_size = (
        "global_batch_size"
        if cfg.actor.branches_per_step is None
        else "branches_per_step"
    )
    for name, value in (
        ("algorithm.update_epoch", cfg.algorithm.update_epoch),
        ("actor.micro_batch_size", cfg.actor.micro_batch_size),
        (f"actor.{step_size}", cfg.actor[step_size]),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")


def validate_rollout_settings(cfg: DictConfig) -> None:
    """Check the shared generation settings before starting any workers."""
    from rehearsal.rollout.models import ALL_MODELS, POLICY, WORLD_MODEL
    from rehearsal.services.world_model import WorldModelTransport

    group_size = cfg.algorithm.group_size
    if type(group_size) is not int or group_size < 1:
        raise ValueError("algorithm.group_size must be a positive integer.")
    rollout = cfg.rollout
    if type(rollout.use_sampling_seed) is not bool:
        raise ValueError("rollout.use_sampling_seed must be a boolean.")
    phases = rollout.phases
    names = sorted(name for phase in phases for name in phase)
    if names != sorted(ALL_MODELS) or not {POLICY, WORLD_MODEL} <= set(phases[0]):
        raise ValueError(
            f"rollout.phases must name each of {sorted(ALL_MODELS)} once, "
            f"{POLICY} and {WORLD_MODEL} in the first group; got {phases}."
        )

    for name in ALL_MODELS:
        service = rollout.services[name]
        limits = [service.max_batch]
        if name != POLICY:
            limits.append(service.max_concurrency)
        if (
            any(type(x) is not int or x < 1 for x in limits)
            or type(service.max_delay_ms) not in (int, float)
            or not 0 <= service.max_delay_ms < float("inf")
        ):
            raise ValueError(f"Invalid rollout.services.{name} batching limits.")
    WorldModelTransport.from_config(rollout.services.world_model).validate()


def validate_policy(cfg: DictConfig, embodiment, *, training: bool) -> PolicySpec:
    """The policy and value inputs needed by both replay and live training."""
    from rehearsal.policies import policy_backend

    policy = policy_backend(cfg)
    policy.validate_offline_cfg(cfg, embodiment)
    policy.validate_critic(cfg)
    spec = policy.spec(cfg)
    if cfg.algorithm.bootstrap and not spec.has_value_head:
        raise ValueError("algorithm.bootstrap requires a policy value head.")
    if (
        training
        and spec.has_value_head
        and cfg.algorithm.value_chunks not in {"every", "first"}
    ):
        raise ValueError("algorithm.value_chunks must be 'every' or 'first'.")
    return spec


def validate_offline_model_based_cfg(
    cfg: DictConfig, *, training: bool = True
) -> DictConfig:
    """Validate one embodiment's data, models and interaction during generation."""
    from rehearsal.embodiments import embodiment_for_cfg
    from rehearsal.rewards import reward_spec
    from rehearsal.world_models import world_model_backend

    embodiment = embodiment_for_cfg(cfg)
    check_world_model(cfg)
    embodiment.validate_offline_cfg(cfg)
    if training and (cfg.runner.eval_at_start or cfg.runner.imagined_eval_interval > 0):
        _normalize_simulator_eval(cfg, embodiment)
    if cfg.rollout.save.dir and cfg.rollout.save.videos > 0:
        fps = cfg.world_model.visualization.fps
        if type(fps) is not int or fps < 1:
            raise ValueError(
                "world_model.visualization.fps must be a positive integer."
            )
    micro = cfg.world_model.inference_micro_batch_size
    if type(micro) is not int or micro < 1:
        raise ValueError(
            "world_model.inference_micro_batch_size must be a positive integer."
        )
    world_model = world_model_backend(cfg)
    world_model.validate_offline_cfg(cfg, embodiment)
    world_model_spec = world_model.spec(cfg)
    policy_spec = validate_policy(cfg, embodiment, training=training)
    # One policy chunk is one generated world-model chunk.
    check_specs(world_model_spec, policy_spec, embodiment)
    # Resolve any required kinematics assets before starting workers.
    embodiment.action_converter(
        world_model_spec.action_space, cfg.world_model_env.model
    )
    reward = reward_spec(cfg)
    if not world_model_spec.predicts_states and reward.needs_native_states:
        raise ValueError(
            f"{cfg.reward_model.type} rewards read native states; this world model predicts none."
        )
    missing = sorted(set(reward.cameras) - set(world_model_spec.cameras))
    if missing:
        raise ValueError(
            f"{cfg.reward_model.type} rewards read cameras {missing} "
            "the world model does not generate."
        )
    if world_model_spec.condition_length != cfg.reset_sampler.context_length:
        raise ValueError(
            "The offline context and world-model condition lengths differ."
        )
    _check_context_sampler(cfg, reward)
    return cfg
