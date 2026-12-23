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

"""Cosmos3 and Saros share the Unitree G1-D registry and anchor convention."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rehearsal.embodiments.unitree.anchoring import UnitreeAnchoring
from rehearsal.embodiments.unitree.embodiment import CAMERAS, ROBOT_MODEL
from rehearsal.embodiments.unitree.saros_contract import (
    ACTION_DIM,
    DOMAIN,
    SAROS,
    STATE_DIM,
    validate_embodiment,
)
from rehearsal.world_models.cosmos.adapter import (
    CosmosAdapter,
    CosmosEmbodiment,
    registry_embodiment,
)


def views(cameras: Sequence[str]) -> list[str]:
    return [f"observation.images.{camera}" for camera in cameras]


def validate(model: Any, contract: dict[str, Any], checkpoint: Path) -> None:
    entry = registry_embodiment(contract, checkpoint)
    if (
        contract.get("conditioning") != "registry"
        or contract.get("embodiment_id") != entry.id
    ):
        raise ValueError(
            f"{ROBOT_MODEL} requires Cosmos registry conditioning with embodiment_id={entry.id}."
        )
    if list(contract["views"]) != views(CAMERAS):
        raise ValueError(
            f"{ROBOT_MODEL} Cosmos views must follow the trained camera order."
        )
    validate_embodiment(model, entry)


class UnitreeCosmosAdapter(UnitreeAnchoring, CosmosAdapter):
    """Use the current native joints for FK and return predicted state rows directly."""

    def __init__(self, cfg: Any, contract: dict[str, Any], checkpoint: Path) -> None:
        super().__init__(cfg)


def _adapter_class() -> type:
    return UnitreeCosmosAdapter


COSMOS = CosmosEmbodiment(
    embodiment="unitree",
    contract_embodiment=DOMAIN,
    action_space=SAROS.action_space,
    action_dim=ACTION_DIM,
    state_dim=STATE_DIM,
    views=views,
    adapter_class=_adapter_class,
    validate=validate,
)
