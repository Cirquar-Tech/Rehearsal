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

"""Unitree G1-D arm targets and chassis commands in the training window's frame."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from rehearsal.core.world_model_io import WorldModelContext
from rehearsal.embodiments.aloha_realworld.actions import endpose_to_reference_actions
from rehearsal.embodiments.aloha_realworld.kinematics import UrdfChain
from rehearsal.embodiments.unitree.actions import wm_commands
from rehearsal.embodiments.unitree.embodiment import ROBOT_MODEL
from rehearsal.embodiments.unitree.saros_contract import ARMS, BASE, TIP

JOINTS = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
)


class UnitreeAnchoring:
    """Anchor both arms at the last measured or predicted pose of this chunk."""

    def __init__(self, cfg: Any) -> None:
        self.chains = []
        for side in ARMS:
            chain = UrdfChain(
                cfg["unitree_urdf_path"], base_link=BASE, tip_link=f"{side}_{TIP}"
            )
            if chain.joints != [f"{side}_{name}_joint" for name in JOINTS]:
                raise ValueError(
                    f"Unexpected {ROBOT_MODEL} {side} arm joint order: {chain.joints}."
                )
            self.chains.append(chain)

    def endposes(self, rows: torch.Tensor) -> np.ndarray:
        """Both native states and commands start with 14 joints and two grippers."""
        values = rows.detach().cpu().numpy()
        result = np.empty((*values.shape[:-1], 2, 8), dtype=np.float32)
        for row, pair in zip(
            values.reshape(-1, values.shape[-1]), result.reshape(-1, 2, 8), strict=True
        ):
            for arm, chain in enumerate(self.chains):
                transform = chain.pose(row[arm * 7 : (arm + 1) * 7])
                pair[arm, :3] = transform[:3, 3]
                pair[arm, 3:7] = Rotation.from_matrix(transform[:3, :3]).as_quat(
                    canonical=True, scalar_first=True
                )
                pair[arm, 7] = row[14 + arm]
        return result

    def anchored(self, commands: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """Encode both EEF targets, carrying AGV and waist controls through unchanged."""
        targets = self.endposes(commands)
        anchor = self.endposes(reference)
        arms = torch.from_numpy(endpose_to_reference_actions(targets, anchor))
        return torch.cat((arms, commands[:, 16:]), dim=-1)

    def adapt_actions(
        self, contexts: list[WorldModelContext], actions: torch.Tensor
    ) -> torch.Tensor:
        return torch.stack(
            [
                self.anchored(
                    wm_commands(chunk, context),
                    torch.as_tensor(
                        context.condition_observations[-1]["states"]
                    ).reshape(-1),
                )
                for context, chunk in zip(contexts, actions, strict=True)
            ]
        )
