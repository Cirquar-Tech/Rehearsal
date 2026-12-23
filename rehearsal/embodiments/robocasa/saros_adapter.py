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

"""RoboCasa native states and delta-EEF actions accumulated from executed OSC12.

The framework sends the embodiment's ``executed_osc12`` rows, and recorded
history rows are the executed ``action.osc`` inputs. This adapter encodes both
relative to the chunk's last condition frame with training encoder.
"""

from typing import Any

import torch

from rehearsal.core.world_model_io import WorldModelContext
from rehearsal.embodiments.robocasa.poses import yaw_only_base
from rehearsal.world_models.saros.adapter import SarosAdapter


def _encode(
    osc: torch.Tensor, states: torch.Tensor, condition_frame_length: int
) -> torch.Tensor:
    from rehearsal.world_models.saros.core.data.osc_cumulative import (
        encode_osc_cumulative_actions,
    )

    return torch.from_numpy(
        encode_osc_cumulative_actions(
            osc.detach().cpu().numpy(),
            states.detach().cpu().numpy(),
            condition_frame_length=condition_frame_length,
        )
    )


class RoboCasaWanAdapter(SarosAdapter):
    """Preserve native16 feedback and encode executed OSC12 at each boundary."""

    def __init__(self, cfg: Any, sidecar: dict) -> None:
        del cfg, sidecar

    def native_observation(
        self, observation: dict[str, Any], native: torch.Tensor, batch_size: int
    ) -> None:
        del batch_size
        # Also the condition state of the next chunk (native_track).
        native = yaw_only_base(native)
        observation["states"] = native
        observation["robocasa_native_states"] = native

    @staticmethod
    def native_track(context: WorldModelContext) -> torch.Tensor:
        rows = [
            torch.as_tensor(obs["states"]).detach().cpu().float().reshape(-1)
            for obs in context.condition_observations
        ]
        return torch.stack(rows)

    def prepare_history(
        self,
        context: WorldModelContext,
        rollout_state: dict,
        history: torch.Tensor,
    ) -> None:
        native = self.native_track(context)
        rollout_state["history_states"] = native
        # Row t follows frame t, so n observed frames have n - 1 historical rows.
        rows = history[len(history) - len(native) + 1 :]
        rollout_state["history_actions"] = _encode(rows, native, len(native))

    def adapt_actions(
        self, contexts: list[WorldModelContext], actions: torch.Tensor
    ) -> torch.Tensor:
        """Accumulate each branch's rows from its last condition state."""
        # No normalization or clipping of channels: the pipeline normalizes once.
        return torch.stack(
            [
                _encode(chunk, self.native_track(context)[-1:], 1)
                for context, chunk in zip(contexts, actions, strict=True)
            ]
        )
