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

"""Per-robot Saros contracts selected by ``world_model_env.model.embodiment``.

A built-in name or a module attribute selects the sidecar datasets, action
space, validation function and lazy adapter class for a single embodiment.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from rehearsal.world_models.embodiments import builtin_entries, resolve_entry


@dataclass(frozen=True)
class SarosEmbodiment:
    """How one embodiment's data meets the Saros sidecar."""

    #: The ``env_type`` of the embodiment this adapter serves.
    embodiment: str
    #: Sidecar embodiment datasets the adapter converts to.
    domains: tuple[str, ...]
    #: The embodiment action space (``Embodiment.action_spaces``) the adapter reads.
    action_space: str
    #: Validate the selected sidecar embodiment; return its ``visual`` spec.
    validate_embodiment: Callable[[Any, Any], Mapping[str, Any]]
    #: The adapter class, imported only when a model is built.
    adapter_class: Callable[[], type]


_LOADERS = builtin_entries(
    "saros",
    {
        "bajie_eef": "bajie",
        "robodojo_eef_v1": "robodojo",
        "aloha_realworld_v1": "aloha_realworld",
        "robocasa_native_v1": "robocasa",
        "unitree_g1d_dex1": "unitree",
    },
)


def registered_saros_embodiments() -> frozenset[str]:
    return frozenset(_LOADERS)


def saros_embodiment(model_cfg: Mapping[str, Any]) -> SarosEmbodiment:
    """Resolve the same entry for validation, action conversion and inference."""
    return resolve_entry(
        model_cfg, backend="Saros", registry=_LOADERS, entry_type=SarosEmbodiment
    )
