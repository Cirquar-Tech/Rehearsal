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

"""RoboDojo on GigaWorld: joint targets as anchored EEF20 rows, EEF16 states by IK.

The sidecar's embodiment (``robodojo_arx_x5``) is the one the Saros sidecar and
the Cosmos registry describe: EEF16 states, chunk-anchored EEF20 rows and the
ARX-X5 geometry, drawn by GigaWorld's fixed-base arms renderer from the observed
EEF poses the rows are relative to. The adapter computes the policy's world
EEF targets by FK, anchors them on the branch's current EEF16 pose (sent as
the reference) and turns predicted EEF poses into joint states with
:class:`~rehearsal.embodiments.robodojo.feedback.RoboDojoFeedback`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rehearsal.core.world_model_io import DecodedChunk, WorldModelContext
from rehearsal.embodiments.aloha_realworld.actions import endpose_xyzw
from rehearsal.embodiments.robodojo.feedback import RoboDojoFeedback
from rehearsal.embodiments.robodojo.saros_contract import validate_embodiment
from rehearsal.world_models.gigaworld.adapter import (
    PREDICTED_STATES,
    GigaWorldAdapter,
    GigaWorldEmbodiment,
)
from rehearsal.world_models.saros.contract import resolve_embodiment


class RoboDojoGigaWorldAdapter(RoboDojoFeedback, GigaWorldAdapter):
    """RoboDojo's EEF GigaWorld: joint targets in, IK joint states out."""

    def __init__(self, cfg: Any, sidecar: dict[str, Any], embodiment: str) -> None:
        self.configure_feedback(cfg, resolve_embodiment(sidecar, embodiment).state)

    def states(self, context: WorldModelContext) -> np.ndarray:
        return self.native_track(context).double().numpy()

    def reference(self, context: WorldModelContext) -> np.ndarray:
        return endpose_xyzw(self.native_track(context)[-1].reshape(2, 8).numpy())

    def decode_observations(
        self, observations: list[dict[str, Any]], contexts: list[WorldModelContext]
    ) -> DecodedChunk:
        return self.decode_native(observations, contexts, PREDICTED_STATES)


def _adapter_class() -> type:
    return RoboDojoGigaWorldAdapter


GIGAWORLD = GigaWorldEmbodiment(
    embodiment="robodojo",
    action_space="joint14",
    action_dim=20,
    state_dim=16,
    reference_dim=14,
    adapter_class=_adapter_class,
    validate=validate_embodiment,
)
