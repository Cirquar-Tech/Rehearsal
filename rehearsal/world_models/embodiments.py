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

"""Selection of a world model's per-robot entry, shared by the built-in backends."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, TypeVar

from rehearsal.registry import resolve

Entry = TypeVar("Entry")


def builtin_entries(
    backend: str, packages: Mapping[str, str]
) -> dict[str, Callable[[], Any]]:
    """Load a robot's <backend>_contract module only when selected."""

    def load(package: str) -> Any:
        module = importlib.import_module(
            f"rehearsal.embodiments.{package}.{backend}_contract"
        )
        return getattr(module, backend.upper())

    return {name: partial(load, package) for name, package in packages.items()}


def resolve_entry(
    model_cfg: Mapping[str, Any],
    *,
    backend: str,
    registry: Mapping[str, Callable[[], Any]],
    entry_type: type[Entry],
) -> Entry:
    """Resolve a built-in name or a module attribute of the backend's entry type."""
    name = model_cfg.get("embodiment")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            f"Set world_model_env.model.embodiment to a built-in {backend} name "
            "or a package.module:attribute import path."
        )
    entry = resolve(name, registry=registry, kind=f"{backend} embodiment")
    if not isinstance(entry, entry_type):
        raise ValueError(
            f"world_model_env.model.embodiment {name!r} must refer to a {entry_type.__name__}."
        )
    return entry
