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

"""BAJIE's native 28-value states and chunk-anchored actions for Saros.

The framework sends the policy's rows as ``eef_body12`` (joint targets as
end-effector poses by forward kinematics), history and future alike; this
adapter expresses the poses relative to the observed end-effector pose of the
chunk's last condition frame and fills the sidecar's action fields by name.
Predicted native states carry the policy's state directly, with no inverse
kinematics.
"""

from __future__ import annotations

from typing import Any

import torch

from rehearsal.core.world_model_io import WorldModelContext
from rehearsal.embodiments.bajie.actions import (
    NATIVE_STATE_DIM,
    POLICY_STATE_INDICES,
    action_columns,
    anchored_actions,
)
from rehearsal.embodiments.bajie.saros_contract import NATIVE_STATE
from rehearsal.world_models.saros.adapter import SarosAdapter
from rehearsal.world_models.saros.contract import resolve_embodiment


class BAJIESarosAdapter(SarosAdapter):
    def __init__(self, cfg: Any, sidecar: dict[str, Any]) -> None:
        embodiment = resolve_embodiment(sidecar, cfg["domain"])
        self.embodiment_id = embodiment.id
        self.columns = action_columns(embodiment.action)

    @staticmethod
    def native_track(context: WorldModelContext) -> torch.Tensor:
        """The condition observations' native states ``[C, 28]``."""
        return torch.stack(
            [
                torch.as_tensor(observation["extras"][NATIVE_STATE])
                .detach()
                .cpu()
                .float()
                .reshape(NATIVE_STATE_DIM)
                for observation in context.condition_observations
            ]
        )

    def anchored(self, rows: torch.Tensor, context: WorldModelContext) -> torch.Tensor:
        """``eef_body12`` rows ``[T, 12]`` as the context's world-model actions."""
        return torch.from_numpy(
            anchored_actions(
                rows.numpy(), self.native_track(context)[-1].numpy(), self.columns
            )
        )

    def action_reference(self, native_state: torch.Tensor, valid: bool) -> torch.Tensor:
        if not valid:
            raise ValueError("BAJIE needs a valid observed end-effector reference.")
        # The native pose is already x, y, z and an xyzw quaternion.
        return native_state[:7]

    def prepare_history(
        self,
        context: WorldModelContext,
        rollout_state: dict[str, Any],
        history: torch.Tensor,
    ) -> None:
        rollout_state["history_states"] = self.native_track(context)
        rollout_state["history_actions"] = self.anchored(history, context)

    def adapt_actions(
        self, contexts: list[WorldModelContext], actions: torch.Tensor
    ) -> torch.Tensor:
        return torch.stack(
            [
                self.anchored(chunk, context)
                for context, chunk in zip(contexts, actions, strict=True)
            ]
        )

    def native_observation(
        self, observation: dict[str, Any], native: torch.Tensor, batch_size: int
    ) -> None:
        if native.shape != (batch_size, NATIVE_STATE_DIM):
            raise ValueError(
                f"Saros must predict [batch, {NATIVE_STATE_DIM}] BAJIE native states, "
                f"got {tuple(native.shape)}."
            )
        observation["states"] = native[:, list(POLICY_STATE_INDICES)]
        observation["extras"] = {NATIVE_STATE: native}
