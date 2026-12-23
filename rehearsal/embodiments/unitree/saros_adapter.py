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

"""Saros history and native-state feedback for Unitree G1-D."""

from __future__ import annotations

from typing import Any

import torch

from rehearsal.core.world_model_io import WorldModelContext
from rehearsal.embodiments.aloha_realworld.actions import endpose_xyzw
from rehearsal.embodiments.unitree.actions import wm_commands
from rehearsal.embodiments.unitree.anchoring import UnitreeAnchoring
from rehearsal.embodiments.unitree.embodiment import ROBOT_MODEL
from rehearsal.embodiments.unitree.saros_contract import STATE_DIM
from rehearsal.world_models.saros.adapter import SarosAdapter
from rehearsal.world_models.saros.contract import resolve_embodiment


class UnitreeSarosAdapter(UnitreeAnchoring, SarosAdapter):
    def __init__(self, cfg: Any, sidecar: dict[str, Any]) -> None:
        super().__init__(cfg)
        self.embodiment_id = resolve_embodiment(sidecar, cfg["domain"]).id

    def action_reference(self, native_state: torch.Tensor, valid: bool) -> torch.Tensor:
        if not valid:
            raise ValueError(f"{ROBOT_MODEL} needs a valid observed arm pose.")
        return torch.from_numpy(endpose_xyzw(self.endposes(native_state)))

    def prepare_history(
        self,
        context: WorldModelContext,
        rollout_state: dict[str, Any],
        history: torch.Tensor,
    ) -> None:
        states = torch.stack(
            [
                torch.as_tensor(obs["states"], dtype=torch.float32).reshape(STATE_DIM)
                for obs in context.condition_observations
            ]
        )
        # The first chunk carries the original issued commands, including the
        # channels the policy does not control. Later history is policy output.
        recorded = context.metadata.get("unitree_recorded_commands")
        if recorded is not None and context.metadata.get("step_count", 0) == 0:
            commands = recorded
        else:
            commands = wm_commands(history, context)
        rollout_state["history_states"] = states
        rollout_state["history_actions"] = self.anchored(commands, states[-1])

    def native_observation(
        self, observation: dict[str, Any], native: torch.Tensor, batch_size: int
    ) -> None:
        if native.shape != (batch_size, STATE_DIM):
            raise ValueError(
                f"Saros must return {ROBOT_MODEL} states [batch, {STATE_DIM}]."
            )
        observation["states"] = native
