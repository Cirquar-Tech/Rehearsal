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

"""How an embodiment's observations and actions meet a Cosmos3 checkpoint.

Each serving protocol describes one embodiment (``cosmos_wm_serving.json``): its
views and their size, native action rows and native states. Each embodiment
declares, in ``rehearsal/embodiments/<name>/cosmos_contract.py``, a module-level
``COSMOS`` entry: the contract embodiment it serves, the embodiment action
space the framework converts policy actions into, the widths of the rows it
sends, and the :class:`CosmosAdapter` that encodes those rows and the
current state and decodes predicted states. Select the entry by its built-in name or
import path in ``world_model_env.model.embodiment``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rehearsal.core.world_model_io import DecodedChunk, WorldModelContext
from rehearsal.world_models.embodiments import builtin_entries, resolve_entry

#: Observation key the model stores a frame's predicted native states under
#: (``[B,S]``) until the adapter decodes them.
PREDICTED_STATES = "cosmos_native_states"
#: The registry a converted ``cosmos_wm`` checkpoint keeps.
COSMOS_CONFIG = "cosmos_config.json"


def registry_embodiment(contract: dict[str, Any], checkpoint: Path) -> Any:
    """The ``SidecarEmbodiment`` of a ``cosmos_wm`` checkpoint's served embodiment."""
    from rehearsal.world_models.saros.contract import (
        SidecarEmbodiment,
        resolve_embodiment,
    )

    payload = json.loads((Path(checkpoint) / COSMOS_CONFIG).read_text())
    if "embodiment_id" not in contract:
        return resolve_embodiment(payload, contract["embodiment"])
    index = contract["embodiment_id"]
    if type(index) is not int:
        raise ValueError("Cosmos embodiment_id must be an integer.")
    for item in payload["embodiments"]["embodiments"]:
        if item["id"] == index:
            return SidecarEmbodiment(
                index, {k: v for k, v in item.items() if k != "id"}
            )
    raise ValueError(f"Missing Cosmos training entry embodiment_id={index!r}.")


class CosmosAdapter:
    """Embodiment-specific conversions around one Cosmos rollout step.

    The defaults serve an embodiment whose world-model actions are the
    converted policy rows and whose observed state is the native state.

    Args:
        cfg: The world-model runtime config.
        contract: The checkpoint's serving contract.
        checkpoint: The converted checkpoint directory.
    """

    def __init__(self, cfg: Any, contract: dict[str, Any], checkpoint: Path) -> None:
        del cfg, contract, checkpoint

    def native_state(self, context: WorldModelContext) -> np.ndarray:
        """The branch's current native state ``s_0`` (float64)."""
        current = context.condition_observations[-1]
        return (
            torch.as_tensor(current["states"])
            .detach()
            .cpu()
            .double()
            .reshape(-1)
            .numpy()
        )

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
class CosmosEmbodiment:
    """How one embodiment meets a Cosmos3 checkpoint."""

    #: The ``env_type`` of the embodiment.
    embodiment: str
    #: The contract's ``embodiment`` a checkpoint must serve.
    contract_embodiment: str
    #: The embodiment action space (``Embodiment.action_spaces``) the adapter reads.
    action_space: str
    #: Native action and state widths of the rows sent (the contract's).
    action_dim: int
    state_dim: int
    #: The contract's view names of the embodiment's cameras, in their order.
    views: Callable[[Sequence[str]], list[str]]
    #: The adapter class, imported only when a model is built.
    adapter_class: Callable[[], type]
    #: Check the checkpoint's description of the embodiment beyond the contract.
    validate: Callable[[Any, dict[str, Any], Path], None] = lambda model, c, d: None


_LOADERS = builtin_entries(
    "cosmos",
    {
        "realworld": "aloha_realworld",
        "robocasa": "robocasa",
        "robodojo": "robodojo",
        "unitree": "unitree",
    },
)


def registered_cosmos_embodiments() -> frozenset[str]:
    return frozenset(_LOADERS)


def cosmos_embodiment(model_cfg: Mapping[str, Any]) -> CosmosEmbodiment:
    """Resolve the same entry for validation, action conversion and inference."""
    return resolve_entry(
        model_cfg, backend="Cosmos", registry=_LOADERS, entry_type=CosmosEmbodiment
    )
