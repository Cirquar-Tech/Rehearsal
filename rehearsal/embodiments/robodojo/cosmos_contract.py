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

"""RoboDojo on Cosmos3: joint targets as anchored EEF20 rows, EEF16 states by IK.

A converted RoboDojo checkpoint keeps its ``cosmos_config.json``, whose
registry embodiment (``robodojo_arx_x5``) is the one the Saros sidecar describes:
the same EEF16 state, chunk-anchored EEF20 action and ARX-X5 geometry. The
adapter computes the policy's world EEF targets by FK (the URDF and base
transforms of that entry), anchors them on the branch's current EEF pose
(Cosmos conditions on one frame, the chunk's anchor) and turns predicted EEF
poses into joint states with :class:`~rehearsal.embodiments.robodojo.feedback.RoboDojoFeedback`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rehearsal.core.world_model_io import DecodedChunk, WorldModelContext
from rehearsal.embodiments.robodojo.feedback import RoboDojoFeedback
from rehearsal.embodiments.robodojo.saros_contract import DOMAIN, validate_embodiment
from rehearsal.world_models.cosmos.adapter import (
    PREDICTED_STATES,
    CosmosAdapter,
    CosmosEmbodiment,
    registry_embodiment,
)


def views(cameras: Sequence[str]) -> list[str]:
    """The registry camera keys of RoboDojo cameras."""
    return [f"observation.images.{camera}" for camera in cameras]


def validate(model: Any, contract: dict[str, Any], checkpoint: Path) -> None:
    """Check the registry entry as the Saros sidecar's (fields, anchor, geometry, IK)."""
    validate_embodiment(model, registry_embodiment(contract, checkpoint))


class RoboDojoCosmosAdapter(RoboDojoFeedback, CosmosAdapter):
    """RoboDojo's EEF Cosmos: joint targets in, IK joint states out."""

    def __init__(self, cfg: Any, contract: dict[str, Any], checkpoint: Path) -> None:
        self.configure_feedback(cfg, registry_embodiment(contract, checkpoint).state)

    def native_state(self, context: WorldModelContext) -> np.ndarray:
        return self.native_track(context)[-1].double().numpy()

    def decode_observations(
        self, observations: list[dict[str, Any]], contexts: list[WorldModelContext]
    ) -> DecodedChunk:
        return self.decode_native(observations, contexts, PREDICTED_STATES)


def _adapter_class() -> type:
    return RoboDojoCosmosAdapter


COSMOS = CosmosEmbodiment(
    embodiment="robodojo",
    contract_embodiment=DOMAIN,
    action_space="joint14",
    action_dim=20,
    state_dim=16,
    views=views,
    adapter_class=_adapter_class,
    validate=validate,
)
