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

"""Frozen reward scorers selected by a short name or package.module:Backend."""

from __future__ import annotations

from functools import cache
from typing import Any

from rehearsal.core.reward import (
    BaseRewardModel,
    RewardBackend,
    RewardModelRequest,
    RewardSpec,
    SRTSpec,
    WorldRewardOutput,
)
from rehearsal.registry import resolve


def _sparse() -> type[RewardBackend]:
    from rehearsal.rewards.sparse import SparseBackend

    return SparseBackend


def _rubric() -> type[RewardBackend]:
    from rehearsal.rewards.rubric import RubricBackend

    return RubricBackend


_LOADERS = {"sparse": _sparse, "rubric": _rubric}


@cache
def _backend_class(name: str) -> type[RewardBackend]:
    # Keep protocol state, processor instances and endpoints local to a run.
    return resolve(name, registry=_LOADERS, kind="reward_model.type")


def reward_backend(cfg: Any) -> RewardBackend:
    """Resolve a no-argument backend class from a single embodiment's recipe."""
    return _backend_class(str(cfg.reward_model.type))()


def reward_spec(cfg: Any) -> RewardSpec:
    return reward_backend(cfg).spec(cfg)


def build_reward_model(cfg: Any, *, urls: tuple[str, ...]) -> BaseRewardModel:
    """Bind a scorer to read-only endpoints. The service host owns residency."""
    return reward_backend(cfg).build(cfg, urls=tuple(urls))


__all__ = [
    "BaseRewardModel",
    "RewardBackend",
    "RewardModelRequest",
    "RewardSpec",
    "SRTSpec",
    "WorldRewardOutput",
    "build_reward_model",
    "reward_backend",
    "reward_spec",
]
