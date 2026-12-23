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

"""Resolve an independent critic by short name or package.module:Backend."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from typing import Any

from rehearsal.core.critic import CriticBackend
from rehearsal.registry import resolve


def _qwen() -> type[CriticBackend]:
    from rehearsal.critics.qwen.backend import QwenCriticBackend

    return QwenCriticBackend


@cache
def get_critic_backend(name: str) -> CriticBackend:
    """Resolve only the selected backend, without loading its weights."""
    factory = resolve(
        name, registry={"qwen_distributional": _qwen}, kind="critic backend"
    )
    if not isinstance(factory, type) or not issubclass(factory, CriticBackend):
        raise ValueError(f"{name!r} must name a CriticBackend class.")
    return factory()


def critic_backend(model_cfg: Any) -> CriticBackend:
    config = model_cfg.critic
    if not isinstance(config, Mapping) or not config.get("type"):
        raise ValueError("A value head requires actor.model.critic.type.")
    return get_critic_backend(str(config["type"]))


def validate_critic(cfg: Any) -> None:
    """Embodiment metadata alone does not enable a value model."""
    model = cfg.actor.model
    if not model.add_value_head:
        return
    backend = critic_backend(model)
    if type(model.critic.get("init_seed")) is not int:
        raise ValueError("actor.model.critic.init_seed must be an integer.")
    backend.validate_config(cfg)
