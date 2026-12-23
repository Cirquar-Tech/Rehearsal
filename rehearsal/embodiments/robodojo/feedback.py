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

"""RoboDojo's EEF world-model feedback, shared by its three built-in adapters.

The world models are stepped in chunk-anchored EEF20 actions and predict native
EEF16 states; the policy acts and observes in joint14. Joint targets reach the
models as world EEF targets (ARX-X5 FK) re-expressed relative to the branch's last
observed EEF pose, and predicted EEF poses become joint states by bounded IK
seeded with each branch's previous joint state.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import torch

from rehearsal.core.world_model_io import DecodedChunk, WorldModelContext
from rehearsal.embodiments.aloha_realworld.actions import endpose_to_reference_actions
from rehearsal.embodiments.robodojo.embodiment import NATIVE_STATE
from rehearsal.embodiments.robodojo.kinematics import RoboDojoKinematics
from rehearsal.embodiments.robodojo.saros_contract import geometry_identity

logger = logging.getLogger(__name__)


class RoboDojoFeedback:
    """Anchored EEF actions and IK-decoded joint states of RoboDojo branches.

    ``ik.on_failure`` decides what a predicted frame outside the IK tolerances
    does: ``raise`` stops the rollout with the diagnostics; ``truncate`` keeps
    the closest bounded solution as the frame's state (and seeds the branch's
    later frames with it), logs the diagnostics, and truncates the branch at
    the end of the chunk. Malformed predictions always raise.
    """

    #: ``ik.on_failure`` (adapters built without ``__init__`` keep the strict default).
    on_failure = "raise"
    kinematics: RoboDojoKinematics
    ik: dict[str, Any]

    def configure_feedback(self, cfg: Any, state: dict[str, Any]) -> None:
        """Load ARX-X5 geometry from ``state`` and IK settings from ``cfg``."""
        self.kinematics = RoboDojoKinematics(geometry_identity(cfg, state))
        ik = dict(cfg["ik"])
        self.on_failure = ik.pop("on_failure")
        self.ik = ik

    @staticmethod
    def native_track(context: WorldModelContext) -> torch.Tensor:
        """The condition observations' native EEF16 states ``[C,16]``."""
        return torch.stack(
            [
                torch.as_tensor(obs["extras"][NATIVE_STATE])
                .detach()
                .cpu()
                .float()
                .reshape(16)
                for obs in context.condition_observations
            ]
        )

    def adapt_actions(
        self, contexts: list[WorldModelContext], actions: torch.Tensor
    ) -> torch.Tensor:
        """Joint14 commands as anchored EEF20 rows in each branch's last pose."""
        targets = self.kinematics.targets(actions)
        return torch.stack(
            [
                torch.from_numpy(
                    endpose_to_reference_actions(
                        chunk.reshape(-1, 2, 8).numpy(),
                        self.native_track(context)[-1].reshape(2, 8).numpy(),
                    )
                )
                for context, chunk in zip(contexts, targets, strict=True)
            ]
        )

    def decode_native(
        self,
        observations: list[dict[str, Any]],
        contexts: list[WorldModelContext],
        key: str,
    ) -> DecodedChunk:
        """Replace each frame's predicted EEF16 ``observation[key]`` by IK joint states."""
        seeds = [
            torch.as_tensor(c.condition_observations[-1]["states"]).reshape(14).numpy()
            for c in contexts
        ]
        failed = torch.zeros(len(contexts), dtype=torch.bool)
        worst = np.zeros(2)
        for frame, observation in enumerate(observations):
            native = torch.as_tensor(observation.pop(key)).detach().cpu().float()
            if native.shape != (len(contexts), 16):
                raise ValueError(
                    "RoboDojo world models must return [batch,16] EEF states."
                )
            states, residuals = [], []
            for branch, seed in enumerate(seeds):
                try:
                    if self.on_failure == "truncate":
                        state, residual, failure = self.kinematics.solve(
                            native[branch].numpy(), seed, **self.ik
                        )
                    else:
                        state, residual = self.kinematics.inverse(
                            native[branch].numpy(), seed, **self.ik
                        )
                        failure = None
                except ValueError as error:
                    raise ValueError(
                        f"RoboDojo predicted frame={frame}, branch={branch}: {error}"
                    ) from error
                if failure is not None and not failed[branch]:
                    failed[branch] = True
                    logger.warning(
                        "RoboDojo IK outside the tolerances at frame=%d, branch=%d, "
                        "arm=%d, residual m/rad=%s (limits %s/%s); the branch is "
                        "truncated after this chunk. diagnostics=%s",
                        frame,
                        branch,
                        failure["arm"],
                        failure["residual"],
                        self.ik["position_tolerance"],
                        self.ik["rotation_tolerance"],
                        json.dumps(failure, sort_keys=True),
                    )
                worst = np.maximum(worst, residual.max(axis=0))
                seeds[branch] = state
                states.append(torch.from_numpy(state))
                residuals.append(torch.from_numpy(residual))
            observation["states"] = torch.stack(states)
            observation["extras"] = {
                NATIVE_STATE: native,
                "robodojo_ik_residual": torch.stack(residuals),
            }
        return DecodedChunk(
            truncations=failed if bool(failed.any()) else None,
            stats={
                "ik_failed_branches": float(failed.sum()),
                "ik_position_residual_max": float(worst[0]),
                "ik_rotation_residual_max": float(worst[1]),
            },
        )
