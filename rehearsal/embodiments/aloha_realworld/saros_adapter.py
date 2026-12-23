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

"""Aloha native joint14 states and commanded EEF20 actions for Saros.

The framework sends the commanded joints' world end-effector poses
(``eef_world16``), for history and future actions alike; this adapter
expresses both in the chunk's anchor, the last condition frame
(:class:`~rehearsal.embodiments.aloha_realworld.anchoring.AlohaAnchoring`).
"""

from typing import Any

import torch

from rehearsal.core.world_model_io import WorldModelContext
from rehearsal.embodiments.aloha_realworld.actions import (
    endpose_to_reference_actions,
    endpose_xyzw,
)
from rehearsal.embodiments.aloha_realworld.anchoring import AlohaAnchoring
from rehearsal.world_models.saros.adapter import SarosAdapter
from rehearsal.world_models.saros.contract import resolve_embodiment


class RealWorldWanAdapter(AlohaAnchoring, SarosAdapter):
    def __init__(self, cfg: Any, sidecar: dict[str, Any]) -> None:
        embodiment = resolve_embodiment(sidecar, cfg["domain"])
        self.embodiment_id = embodiment.id
        self.configure_anchoring(cfg, embodiment.state)

    def action_reference(
        self, native_state: torch.Tensor, valid: bool
    ) -> torch.Tensor | None:
        if not valid:
            raise ValueError(
                "Aloha action reference requires a valid current joint state."
            )
        anchor = self.fk.endposes_from_qpos(native_state.numpy())
        return torch.from_numpy(endpose_xyzw(anchor).astype(anchor.dtype))

    def native_observation(
        self, observation: dict[str, Any], native: torch.Tensor, batch_size: int
    ) -> None:
        del batch_size
        observation["states"] = native

    def prepare_history(
        self,
        context: WorldModelContext,
        rollout_state: dict[str, Any],
        history: torch.Tensor,
    ) -> None:
        native = self.native_track(context)
        rollout_state["history_states"] = native
        if len(native) == 1:
            rollout_state["history_actions"] = native.new_empty((0, 20))
            return
        rollout_state["history_actions"] = torch.from_numpy(
            endpose_to_reference_actions(
                history.reshape(-1, 2, 8).numpy(), self.reference_endpose(context)
            )
        )

    def adapt_actions(
        self, contexts: list[WorldModelContext], actions: torch.Tensor
    ) -> torch.Tensor:
        return self.anchored_actions(contexts, actions)
