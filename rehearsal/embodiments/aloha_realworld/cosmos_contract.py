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

"""Aloha on Cosmos3: commanded EEF targets as anchored EEF20 rows, joint14 states.

A converted Aloha checkpoint keeps its ``cosmos_config.json``. Its
``aloha_arx_x5`` entry shares the Saros layout of native joint14 states,
chunk-anchored EEF20 actions and the slave-arm URDF. Cosmos conditions on
one frame. The adapter expresses the policy's world EEF targets
(``eef_world16``) relative to FK of the branch's current joints at that frame
and receives predicted joint states.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from rehearsal.core.world_model_io import WorldModelContext
from rehearsal.embodiments.aloha_realworld.anchoring import AlohaAnchoring
from rehearsal.embodiments.aloha_realworld.saros_contract import (
    DOMAIN,
    validate_realworld_embodiment,
)
from rehearsal.world_models.cosmos.adapter import (
    CosmosAdapter,
    CosmosEmbodiment,
    registry_embodiment,
)


def views(cameras: Sequence[str]) -> list[str]:
    """The registry camera keys of Aloha cameras."""
    return [f"observation.images.{camera}" for camera in cameras]


def validate(model: Any, contract: dict[str, Any], checkpoint: Path) -> None:
    """Check the registry entry as the Saros sidecar's (fields, anchor, URDF)."""
    validate_realworld_embodiment(model, registry_embodiment(contract, checkpoint))


class AlohaCosmosAdapter(AlohaAnchoring, CosmosAdapter):
    """Aloha's Cosmos: world EEF targets anchored on FK of the current joints."""

    def __init__(self, cfg: Any, contract: dict[str, Any], checkpoint: Path) -> None:
        self.configure_anchoring(cfg, registry_embodiment(contract, checkpoint).state)

    def adapt_actions(
        self, contexts: list[WorldModelContext], actions: torch.Tensor
    ) -> torch.Tensor:
        return self.anchored_actions(contexts, actions)


def _adapter_class() -> type:
    return AlohaCosmosAdapter


COSMOS = CosmosEmbodiment(
    embodiment="realworld",
    contract_embodiment=DOMAIN,
    action_space="eef_world16",
    action_dim=20,
    state_dim=14,
    views=views,
    adapter_class=_adapter_class,
    validate=validate,
)
