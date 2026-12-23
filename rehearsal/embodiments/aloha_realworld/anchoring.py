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

"""Aloha's chunk-anchored EEF actions, shared by its world-model adapters.

The world models read commanded EEF20 rows relative to the branch's observed
EEF at its current frame and predict native joint14 states. The framework
converts policy joints into world EEF targets (``eef_world16``, URDF FK); the
observed EEF is FK of the branch's current joints.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from rehearsal.core.world_model_io import WorldModelContext
from rehearsal.embodiments.aloha_realworld.actions import endpose_to_reference_actions
from rehearsal.embodiments.aloha_realworld.kinematics import AlohaForwardKinematics
from rehearsal.embodiments.aloha_realworld.saros_contract import (
    realworld_geometry_identity,
)


class AlohaAnchoring:
    """Observed EEF references and anchored actions of Aloha branches."""

    fk: AlohaForwardKinematics
    geometry: dict[str, Any]

    def configure_anchoring(self, cfg: Any, state: dict[str, Any]) -> None:
        """Load the configured URDF for the arm chains in the registry."""
        self.geometry = realworld_geometry_identity(cfg, state)
        self.fk = AlohaForwardKinematics(self.geometry["urdf_path"])

    @staticmethod
    def native_track(context: WorldModelContext) -> torch.Tensor:
        """The condition observations' native joint14 states ``[C,14]``."""
        return torch.stack(
            [
                torch.as_tensor(observation["states"])
                .detach()
                .cpu()
                .float()
                .reshape(14)
                for observation in context.condition_observations
            ]
        )

    def reference_endpose(self, context: WorldModelContext) -> np.ndarray:
        """The observed ``[2, 8]`` EEF (xyz/wxyz/gripper) at the branch's current frame."""
        return self.fk.endposes_from_qpos(self.native_track(context)[-1].numpy())

    def anchored_actions(
        self, contexts: list[WorldModelContext], targets: torch.Tensor
    ) -> torch.Tensor:
        """World EEF16 targets ``[B,P,16]`` relative to each branch's observed EEF."""
        return torch.stack(
            [
                torch.from_numpy(
                    endpose_to_reference_actions(
                        chunk.reshape(-1, 2, 8).numpy(), self.reference_endpose(context)
                    )
                )
                for context, chunk in zip(contexts, targets, strict=True)
            ]
        )
