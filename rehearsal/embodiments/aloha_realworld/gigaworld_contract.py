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

"""Aloha on GigaWorld: anchored EEF20 rows, their reference and joint14 states.

The ``aloha_arx_x5`` entry shares the Saros layout of native joint14 states
and chunk-anchored EEF20 rows. The adapter computes the observed EEF poses
by FK of the branch's current joints and anchors the world EEF targets
(``eef_world16``) on those poses. GigaWorld's fixed-base arms renderer uses
the poses as its reference. The model predicts joint states.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from rehearsal.core.world_model_io import WorldModelContext
from rehearsal.embodiments.aloha_realworld.actions import endpose_xyzw
from rehearsal.embodiments.aloha_realworld.anchoring import AlohaAnchoring
from rehearsal.embodiments.aloha_realworld.saros_contract import (
    validate_realworld_embodiment,
)
from rehearsal.world_models.gigaworld.adapter import (
    GigaWorldAdapter,
    GigaWorldEmbodiment,
)
from rehearsal.world_models.saros.contract import resolve_embodiment


class AlohaGigaWorldAdapter(AlohaAnchoring, GigaWorldAdapter):
    """Aloha's GigaWorld: world EEF targets anchored on FK of the current joints."""

    def __init__(self, cfg: Any, sidecar: dict[str, Any], embodiment: str) -> None:
        self.configure_anchoring(cfg, resolve_embodiment(sidecar, embodiment).state)

    def reference(self, context: WorldModelContext) -> np.ndarray:
        return endpose_xyzw(self.reference_endpose(context))

    def adapt_actions(
        self, contexts: list[WorldModelContext], actions: torch.Tensor
    ) -> torch.Tensor:
        return self.anchored_actions(contexts, actions)


def _adapter_class() -> type:
    return AlohaGigaWorldAdapter


GIGAWORLD = GigaWorldEmbodiment(
    embodiment="realworld",
    action_space="eef_world16",
    action_dim=20,
    state_dim=14,
    reference_dim=14,
    adapter_class=_adapter_class,
    validate=validate_realworld_embodiment,
)
