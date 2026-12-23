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

"""World-model backends: ``world_model_env.model.model_type`` -> backend.

Built-ins use lazy loaders. A recipe may name another WorldModelBackend by
its import path, just like a policy.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, Any

from rehearsal.registry import resolve

if TYPE_CHECKING:
    from rehearsal.core.world_model import WorldModelBackend


def _saros() -> type[WorldModelBackend]:
    from rehearsal.world_models.saros.backend import SarosBackend

    return SarosBackend


def _cosmos() -> type[WorldModelBackend]:
    from rehearsal.world_models.cosmos.backend import CosmosBackend

    return CosmosBackend


def _gigaworld() -> type[WorldModelBackend]:
    from rehearsal.world_models.gigaworld.backend import GigaWorldBackend

    return GigaWorldBackend


_LOADERS: dict[str, Callable[[], type[WorldModelBackend]]] = {
    "saros": _saros,
    "cosmos": _cosmos,
    "gigaworld": _gigaworld,
}


def registered_world_models() -> frozenset[str]:
    return frozenset(_LOADERS)


@cache
def get_world_model_backend(name: str) -> WorldModelBackend:
    """Load a built-in name or a recipe-provided package.module:Backend."""
    if ":" in name:
        return resolve(name, registry=_LOADERS, kind="world model")()
    if name not in _LOADERS:
        raise ValueError(
            f"Unsupported world model {name!r}; expected one of {sorted(_LOADERS)}."
        )
    backend = _LOADERS[name]()()
    if backend.name != name:
        raise RuntimeError(
            f"World model {name!r} registered a backend named {backend.name!r}."
        )
    return backend


def world_model_backend(cfg: Any) -> WorldModelBackend:
    """The backend a recipe selects with ``world_model_env.model.model_type``."""
    return get_world_model_backend(str(cfg.world_model_env.model.model_type))
