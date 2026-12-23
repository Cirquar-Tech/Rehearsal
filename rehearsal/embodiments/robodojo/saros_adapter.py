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

"""Recorded target geometry and sequential predicted-state feedback for RoboDojo."""

from __future__ import annotations

from typing import Any

import torch

from rehearsal.core.world_model_io import DecodedChunk, WorldModelContext
from rehearsal.embodiments.aloha_realworld.actions import endpose_to_reference_actions
from rehearsal.embodiments.robodojo.feedback import RoboDojoFeedback
from rehearsal.world_models.saros.adapter import SarosAdapter
from rehearsal.world_models.saros.contract import resolve_embodiment


class RoboDojoSarosAdapter(RoboDojoFeedback, SarosAdapter):
    """RoboDojo's EEF Saros: predicted EEF poses become joint states by IK.

    The feedback (anchoring, IK and ``ik.on_failure``) is
    :class:`~rehearsal.embodiments.robodojo.feedback.RoboDojoFeedback`.
    """

    def __init__(self, cfg: Any, sidecar: dict[str, Any]) -> None:
        selected = resolve_embodiment(sidecar, cfg["domain"])
        self.embodiment_id = selected.id
        self.configure_feedback(cfg, selected.state)

    def action_reference(self, native_state: torch.Tensor, valid: bool) -> torch.Tensor:
        if not valid:
            raise ValueError("RoboDojo needs a valid observed EEF reference.")
        return native_state.reshape(2, 8)[:, [0, 1, 2, 4, 5, 6, 3]].reshape(14)

    def prepare_history(
        self,
        context: WorldModelContext,
        rollout_state: dict[str, Any],
        history: torch.Tensor,
    ) -> None:
        native = self.native_track(context)
        rollout_state["history_states"] = native
        # Prepared targets already include source-specific command timing. Only
        # the initial recorded context uses them; later contexts use policy FK.
        if (
            context.metadata.get("step_count", 0) == 0
            and "robodojo_recorded_targets" in context.metadata
        ):
            history = torch.as_tensor(
                context.metadata["robodojo_recorded_targets"], dtype=torch.float32
            )
        else:
            history = self.kinematics.targets(history)
        if len(history) != len(native) - 1:
            raise ValueError("RoboDojo history must have C-1 targets.")
        rollout_state["history_actions"] = torch.from_numpy(
            endpose_to_reference_actions(
                history.reshape(-1, 2, 8).numpy(), native[-1].reshape(2, 8).numpy()
            )
        )

    def decode_observations(
        self, observations: list[dict[str, Any]], contexts: list[WorldModelContext]
    ) -> DecodedChunk:
        return self.decode_native(observations, contexts, "wan_native_states")
