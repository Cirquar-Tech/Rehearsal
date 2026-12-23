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

"""Built-in and external embodiments, selected per recipe by a stable name."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rehearsal.core.embodiment import Embodiment
from rehearsal.registry import resolve


def _robocasa() -> type[Embodiment]:
    from rehearsal.embodiments.robocasa.embodiment import RoboCasaEmbodiment

    return RoboCasaEmbodiment


def _realworld() -> type[Embodiment]:
    from rehearsal.embodiments.aloha_realworld.embodiment import (
        AlohaRealWorldEmbodiment,
    )

    return AlohaRealWorldEmbodiment


def _bajie() -> type[Embodiment]:
    from rehearsal.embodiments.bajie.embodiment import BAJIEEmbodiment

    return BAJIEEmbodiment


def _robodojo() -> type[Embodiment]:
    from rehearsal.embodiments.robodojo.embodiment import RoboDojoEmbodiment

    return RoboDojoEmbodiment


def _unitree() -> type[Embodiment]:
    from rehearsal.embodiments.unitree.embodiment import UnitreeEmbodiment

    return UnitreeEmbodiment


_LOADERS: dict[str, Callable[[], type[Embodiment]]] = {
    "bajie": _bajie,
    "robodojo": _robodojo,
    "unitree": _unitree,
    "robocasa": _robocasa,
    "realworld": _realworld,
}


def registered_embodiments() -> frozenset[str]:
    return frozenset(_LOADERS)


def get_embodiment(name: str, *, path: str | None = None) -> Embodiment:
    """Instantiate the selected class without registering it in other runs."""
    if not isinstance(name, str) or not name.strip() or any(c in name for c in "./:\\"):
        raise ValueError(f"env.train.env_type must be a short name, got {name!r}.")
    if path is None:
        cls = resolve(name, registry=_LOADERS, kind="env.train.env_type")
    else:
        cls = resolve(path, registry={}, kind=f"env.train.embodiment_path for {name!r}")
    if not isinstance(cls, type) or not issubclass(cls, Embodiment):
        raise ValueError(f"{path or name!r} must refer to an Embodiment subclass.")
    if getattr(cls, "name", None) != name:
        raise ValueError(
            f"env.train.env_type={name!r} does not match "
            f"{path or name!r} (name={getattr(cls, 'name', None)!r})."
        )
    return cls()


def embodiment_for_cfg(cfg: Any) -> Embodiment:
    """Resolve the embodiment of one fully composed per-robot config."""
    train = cfg.env.train
    return get_embodiment(train.env_type, path=train.embodiment_path)
