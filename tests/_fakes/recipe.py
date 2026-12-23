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

"""Test configs on the recipes' own defaults.

The code reads every key a recipe defines without a default of its own, so a
test's config starts where a recipe does: ``configs/base.yaml`` with an
algorithm group, under the few keys the test sets. Tests use only JSON lines
unless they explicitly set ``runner.logger.logger_backends``.
"""

from __future__ import annotations

import copy
from functools import cache
from pathlib import Path
from typing import Any

from _fakes.reward_protocols import protocol_path
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf, open_dict

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
#: GAE tests select the PPO recipe.
GROUPS = {"gae": "ppo"}


@cache
def _defaults(group: str) -> DictConfig:
    with initialize_config_dir(version_base="1.1", config_dir=str(CONFIGS)):
        cfg = compose(
            config_name="base", overrides=[f"+algorithm={group}", "+wm=saros"]
        )
    OmegaConf.set_struct(cfg, False)
    cfg.runner.logger.logger_backends = []
    return cfg


@cache
def _base_world_model() -> dict[str, Any]:
    return OmegaConf.to_container(OmegaConf.load(CONFIGS / "wm/saros.yaml"))


def saros_sampling() -> dict[str, Any]:
    """Sampling settings from ``configs/wm/saros.yaml``."""
    model = _base_world_model()
    keys = ("num_inference_steps", "sigma_shift", "seed")
    return {key: model[key] for key in keys}


def saros_serving(**options: Any) -> dict[str, Any]:
    """The Saros group's ``serving`` block with
    ``options`` over it."""
    return {**_base_world_model()["serving"], **options}


def reward_defaults(kind: str) -> dict[str, Any]:
    """``configs/reward_model/<kind>.yaml`` as a plain dict (its ``???``
    values left for the test to set)."""
    return OmegaConf.to_container(OmegaConf.load(CONFIGS / f"reward_model/{kind}.yaml"))


def rollout_reward() -> dict[str, Any]:
    """Stand-in scorers need no physical placement or SRT groups."""
    return {"type": "_fakes.plugins:LocalReward"}


def srt_reward() -> dict[str, Any]:
    """Aloha request shape for tests that exercise SRT deployment."""
    return {
        **reward_defaults("sparse"),
        "protocol": protocol_path("realworld", "sparse"),
    }


def server_options(kind: str, **options: Any) -> dict[str, Any]:
    """The group's ``server.options`` with ``options`` over them."""
    return {**reward_defaults(kind)["server"]["options"], **options}


def on_defaults(tree: dict[str, Any], *, algorithm: str = "grpo") -> DictConfig:
    """Overlay the test settings on a composed algorithm recipe."""
    group = GROUPS.get(algorithm, algorithm)
    return OmegaConf.merge(copy.deepcopy(_defaults(group)), tree)


def named_run(cfg: DictConfig) -> DictConfig:
    """Use a test member's settings as the defaults of a one-member run."""
    run = copy.deepcopy(cfg)
    with open_dict(run):
        run.embodiments = {str(cfg.env.train.env_type): {}}
    return run


def algorithm_config(algorithm: str, **overrides: Any) -> dict[str, Any]:
    """Resolved algorithm settings using the same defaults as a recipe."""
    cfg = on_defaults({"algorithm": overrides}, algorithm=algorithm)
    return OmegaConf.to_container(cfg.algorithm, resolve=True)


_TASKS = {
    "robocasa": "[ArrangeBreadBasket,PickPlaceCounterToCabinet]",
    "robodojo": "[stack_bowls]",
    "bajie": "[pass_cola]",
    "unitree": "[store_pen]",
    "aloha": "[handover,other]",
}


def compose_case(
    body: str, algorithm: str = "ppo", wm: str = "saros", overrides=()
) -> DictConfig:
    """Return the one derived member for component tests."""
    from rehearsal.examples import SEARCH_PATH

    group = "realworld" if body == "aloha" else body
    reward = "sparse" if algorithm == "ppo" else "rubric"
    member = f"embodiments.{group}"
    # Append both groups in recipe order. A WM preset can override a
    # member's camera size and history settings.
    wm_group = f"{group}_{wm}"
    other_overrides = []
    for override in overrides:
        if override.startswith("wm="):
            wm_group = override.removeprefix("wm=")
        else:
            other_overrides.append(override)
    settings = [
        SEARCH_PATH,
        f"+embodiment@{member}={'aloha_realworld' if body == 'aloha' else body}",
        f"+wm={wm_group}",
        f"reward_model={group}_{reward}",
        f"algorithm={GROUPS.get(algorithm, algorithm)}",
        f"{member}.offline_data.tasks={_TASKS[body]}",
    ]
    if body != "robodojo":
        settings.append(f"actor.model.embodiment=_fakes.policy_configs:{group}")
    if body == "aloha":
        settings.append(
            f"{member}.offline_data.task_sources={{"
            "handover:[{directory:demo,expected_episodes:1},"
            "{directory:rollout,expected_episodes:1}],"
            "other:[{directory:other,expected_episodes:1}]}"
        )
    if body == "robocasa":
        settings.append(f"{member}.offline_data.expected_episodes=2")
    if reward == "rubric":
        settings.extend(
            [
                f"++{member}.offline_data.sampling=windows",
                f"++{member}.offline_data.windows_path=${{paths.{group}.windows}}",
                f"++{member}.env.train.max_steps_per_rollout_epoch=40",
            ]
        )
    elif body == "robocasa":
        settings.extend(
            [
                f"{member}.offline_data.sampling=uniform_anchors",
                f"{member}.offline_data.windows_path=null",
            ]
        )
    if algorithm == "sequence_advantage":
        settings.extend(
            [
                "reward_model.normalize_reward=true",
                "+actor.model.critic.subtask=true",
            ]
        )
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    with initialize_config_dir(version_base="1.1", config_dir=str(fixtures)):
        cfg = compose(config_name="case", overrides=[*settings, *other_overrides])
    if cfg.reward_model.type in ("sparse", "rubric") and OmegaConf.is_missing(
        cfg.reward_model, "protocol"
    ):
        cfg.reward_model.protocol = protocol_path(group, cfg.reward_model.type)
    # Component fixtures still need to substitute synthetic assets and seeds
    # before resolving the recipe at the entry point.
    with open_dict(cfg):
        entry = cfg.pop("embodiments")[group]
        cfg.merge_with(entry)
    return cfg
