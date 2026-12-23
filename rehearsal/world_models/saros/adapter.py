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

"""How an embodiment's actions and recordings meet the Saros world model.

Saros consumes native states and actions in its sidecar embodiment's spaces. The
framework converts policy actions into the embodiment action space the Saros
entry declares (``SarosEmbodiment.action_space``); an adapter encodes those
rows and recorded contexts as the sidecar embodiment (reference frames, Rot6D) and
stores predicted native states in observations. Each embodiment implements
one adapter in ``rehearsal/embodiments/<name>/saros_adapter.py``.
"""

from __future__ import annotations

from typing import Any

import torch

from rehearsal.core.world_model_io import DecodedChunk, WorldModelContext


class SarosAdapter:
    """Embodiment-specific conversions around one Saros rollout step.

    Subclasses implement the three abstract conversions; the default covers
    embodiments without an action reference.
    """

    def prepare_history(
        self,
        context: WorldModelContext,
        rollout_state: dict[str, Any],
        history: torch.Tensor,
    ) -> None:
        """Fill the branch's native ``history_states`` [n,D] and embodiment history actions.

        ``history`` holds the context's condition actions in the entry's
        action space, recorded and generated alike. The model pads both to
        the condition length.
        """
        raise NotImplementedError

    def adapt_actions(
        self, contexts: list[WorldModelContext], actions: torch.Tensor
    ) -> torch.Tensor:
        """Encode ``[B,P,*]`` rows of the entry's action space as embodiment actions."""
        raise NotImplementedError

    def action_reference(
        self, native_state: torch.Tensor, valid: bool
    ) -> torch.Tensor | None:
        """Return the chunk-anchor reference pose (xyzw) for the last native state."""
        return None

    def decode_observations(
        self, observations: list[dict[str, Any]], contexts: list[WorldModelContext]
    ) -> DecodedChunk:
        """Decode a complete predicted chunk; adapters may keep per-branch state
        (RoboDojo seeds each branch's IK with its last solution)."""
        for observation in observations:
            native = observation.pop("wan_native_states", None)
            if native is None:
                raise ValueError("Saros must return predicted native states.")
            native = torch.as_tensor(native).detach().cpu().float()
            self.native_observation(observation, native, len(contexts))
        return DecodedChunk()

    def native_observation(
        self, observation: dict[str, Any], native: torch.Tensor, batch_size: int
    ) -> None:
        """Validate predicted native states [B,D] and store them in ``observation``."""
        raise NotImplementedError


def build_saros_adapter(cfg: Any, sidecar: dict[str, Any]) -> SarosAdapter:
    """Build the adapter selected by ``world_model_env.model.embodiment``."""
    from rehearsal.world_models.saros.embodiments import saros_embodiment

    return saros_embodiment(cfg).adapter_class()(cfg, sidecar)
