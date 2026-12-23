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

"""How an embodiment's observations and actions meet a GigaWorld checkpoint.

A GigaWorld checkpoint's sidecar (``gigaworld_config.json``) describes the
embodiment it serves: its views, native state and action rows, and the
renderer that draws those rows as the control video. Each embodiment
declares, in ``rehearsal/embodiments/<name>/gigaworld_contract.py``, a module-level
``GIGAWORLD`` entry: the embodiment action space the framework converts
policy actions into, the widths of the rows, states and reference it sends,
and the :class:`GigaWorldAdapter` that encodes them and decodes predicted
states. Select the entry by its built-in name or import path in
``world_model_env.model.embodiment``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from rehearsal.core.world_model_io import DecodedChunk, WorldModelContext
from rehearsal.world_models.embodiments import builtin_entries, resolve_entry

#: Observation key the model stores a frame's predicted native states under
#: (``[B,S]``) until the adapter decodes them.
PREDICTED_STATES = "gigaworld_native_states"


class GigaWorldAdapter:
    """Embodiment-specific conversions around one GigaWorld rollout step.

    The defaults serve an embodiment whose world-model actions are the
    converted policy rows, whose observed state is the native state and whose
    renderer reads no reference pose (RoboCasa).

    Args:
        cfg: The world-model runtime config.
        sidecar: The checkpoint's parsed ``gigaworld_config.json``.
        embodiment: The sidecar name or dataset (``world_model_env.model.domain``).
    """

    def __init__(self, cfg: Any, sidecar: dict[str, Any], embodiment: str) -> None:
        del cfg, sidecar, embodiment

    def states(self, context: WorldModelContext) -> np.ndarray:
        """The branch's condition native states ``[n,D]`` (float64), current last."""
        return np.stack(
            [
                torch.as_tensor(obs["states"])
                .detach()
                .cpu()
                .double()
                .reshape(-1)
                .numpy()
                for obs in context.condition_observations
            ]
        )

    def reference(self, context: WorldModelContext) -> np.ndarray | None:
        """The observed EEF poses the action rows are relative to, or None."""
        del context
        return None

    def adapt_actions(
        self, contexts: list[WorldModelContext], actions: torch.Tensor
    ) -> torch.Tensor:
        """Native action rows ``[B,P,A]`` from ``[B,P,*]`` rows of the entry's action space."""
        del contexts
        return actions

    def decode_observations(
        self, observations: list[dict[str, Any]], contexts: list[WorldModelContext]
    ) -> DecodedChunk:
        """Store each frame's predicted native states as the observation's ``states``."""
        del contexts
        for observation in observations:
            observation["states"] = observation.pop(PREDICTED_STATES)
        return DecodedChunk()


@dataclass(frozen=True)
class GigaWorldEmbodiment:
    """How one embodiment meets a GigaWorld checkpoint."""

    #: The ``env_type`` of the embodiment.
    embodiment: str
    #: The embodiment action space (``Embodiment.action_spaces``) the adapter reads.
    action_space: str
    #: Widths of the action rows, native states and reference sent (the sidecar's).
    action_dim: int
    state_dim: int
    reference_dim: int
    #: The adapter class, imported only when a model is built.
    adapter_class: Callable[[], type]
    #: Check the sidecar's embodiment (a ``SidecarEmbodiment``) beyond its widths.
    validate: Callable[[Any, Any], None] = lambda model, embodiment: None


_LOADERS = builtin_entries(
    "gigaworld",
    {
        "realworld": "aloha_realworld",
        "robocasa": "robocasa",
        "robodojo": "robodojo",
    },
)


def registered_gigaworld_embodiments() -> frozenset[str]:
    return frozenset(_LOADERS)


def gigaworld_embodiment(model_cfg: Mapping[str, Any]) -> GigaWorldEmbodiment:
    """Resolve the same entry for validation, action conversion and inference."""
    return resolve_entry(
        model_cfg,
        backend="GigaWorld",
        registry=_LOADERS,
        entry_type=GigaWorldEmbodiment,
    )
