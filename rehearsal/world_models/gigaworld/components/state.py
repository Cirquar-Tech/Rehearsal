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

"""Native-state tokens of the GigaWorld world model.

One token per raw video frame: the clean condition states, then the noised
future states. Values arrive normalized and encoded by the embodiment's
``StateSpec`` (rotations as 6D) and zero-padded to ``max_state_dim``, together
with a mask of their valid channels. The design follows Saros' joint
video/state model, reimplemented here because packages never import each
other's model code:

* input: values and channel mask, concatenated and projected, plus an
  embodiment embedding, a state-modality embedding and a continuous-time
  embedding of the frame's timestamp;
* output: a separate head (layer norm, timestep modulation, projection)
  predicting the flow velocity of every channel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..architecture import StateStreamConfig

__all__ = ["StateInputs", "StateStreamConfig", "StateEmbedder", "StateHead"]


@dataclass(frozen=True)
class StateInputs:
    """State tokens of one batch, in frame order.

    Attributes:
        values: ``[B, F, max_state_dim]`` normalized encoded states; channels
            outside ``field_mask`` are ignored (noise for future frames is fine).
        field_mask: ``[B, F, max_state_dim]`` valid channels; all-false rows
            are padding frames.
        timestamps: ``[B, F]`` seconds relative to the current frame.
        positions: ``[F]`` or ``[B, F]`` RoPE time positions in latent units.
        timesteps: ``[B, F]`` diffusion timesteps (0 for condition states).
        embodiment_ids: ``[B]`` registry rows.
    """

    values: torch.Tensor
    field_mask: torch.Tensor
    timestamps: torch.Tensor
    positions: torch.Tensor
    timesteps: torch.Tensor
    embodiment_ids: torch.Tensor

    def validate(self, batch: int, config: StateStreamConfig) -> int:
        """Check shapes against the batch and architecture; return the frame count."""
        if self.values.ndim != 3 or self.values.shape[0] != batch:
            raise ValueError(
                f"state values must be [{batch}, F, D], got {tuple(self.values.shape)}"
            )
        frames = self.values.shape[1]
        if self.values.shape[2] != config.max_state_dim:
            raise ValueError(
                f"state values must have {config.max_state_dim} channels, "
                f"got {self.values.shape[2]}"
            )
        if self.field_mask.shape != self.values.shape:
            raise ValueError("state field_mask must match the values")
        for name in ("timestamps", "timesteps"):
            if getattr(self, name).shape != (batch, frames):
                raise ValueError(f"state {name} must be [{batch}, {frames}]")
        if self.positions.shape not in ((frames,), (batch, frames)):
            raise ValueError(
                f"state positions must be [{frames}] or [{batch}, {frames}]"
            )
        if self.embodiment_ids.shape != (batch,):
            raise ValueError(f"embodiment_ids must be [{batch}]")
        if bool(
            (self.embodiment_ids < 0).any()
            | (self.embodiment_ids >= config.max_embodiments).any()
        ):
            raise ValueError("embodiment_ids must index the embodiment embedding")
        return frames


class _ContinuousTime(nn.Module):
    """Parameter-free Fourier features of a timestamp followed by a projection."""

    def __init__(self, config: StateStreamConfig, dim: int) -> None:
        super().__init__()
        self.config = config
        self.projection = nn.Linear(config.time_fourier_dim, dim)

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        config = self.config
        frequencies = torch.exp(
            torch.linspace(
                math.log(config.time_min_frequency),
                math.log(config.time_max_frequency),
                config.time_fourier_dim // 2,
                device=timestamps.device,
                dtype=torch.float32,
            )
        )
        angles = timestamps.float().unsqueeze(-1) * frequencies * (2.0 * math.pi)
        features = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return self.projection(features.to(self.projection.weight.dtype))


class StateEmbedder(nn.Module):
    """Project state tokens into the transformer width.

    Args:
        config: State stream architecture.
        dim: Transformer width.
    """

    def __init__(self, config: StateStreamConfig, dim: int) -> None:
        super().__init__()
        self.config = config
        self.input_projection = nn.Linear(2 * config.max_state_dim, dim)
        self.embodiment_embedding = nn.Embedding(config.max_embodiments, dim)
        self.modality_embedding = nn.Embedding(1, dim)
        self.time_embedding = _ContinuousTime(config, dim)
        nn.init.normal_(self.embodiment_embedding.weight, std=dim**-0.5)
        nn.init.normal_(self.modality_embedding.weight, std=dim**-0.5)

    def forward(self, state: StateInputs) -> torch.Tensor:
        """``[B, F, dim]`` token embeddings in the projection dtype."""
        mask = state.field_mask.to(torch.bool)
        dtype = self.input_projection.weight.dtype
        # masked_fill, not multiplication: masked channels may hold NaN or noise.
        values = state.values.to(dtype).masked_fill(~mask, 0)
        features = torch.cat((values, mask.to(dtype)), dim=-1)
        identity = self.embodiment_embedding(state.embodiment_ids)[:, None]
        modality = self.modality_embedding.weight[0]
        return (
            self.input_projection(features)
            + identity.to(dtype)
            + modality.to(dtype)
            + self.time_embedding(state.timestamps).to(dtype)
        )


class StateHead(nn.Module):
    """Per-token state velocity: layer norm, timestep modulation, projection.

    Args:
        config: State stream architecture.
        dim: Transformer width.
        eps: Layer-norm epsilon.
    """

    def __init__(self, config: StateStreamConfig, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)
        self.projection = nn.Linear(dim, config.max_state_dim)

    def forward(self, hidden: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        """``[B, F, max_state_dim]`` velocity from hidden ``[B, F, dim]`` and temb ``[B, F, dim]``."""
        table = self.scale_shift_table.float().unsqueeze(0) + temb.float().unsqueeze(2)
        shift, scale = table.unbind(2)
        normed = F.layer_norm(hidden.float(), (hidden.shape[-1],), eps=self.eps)
        modulated = (normed * (1 + scale) + shift).to(self.projection.weight.dtype)
        return self.projection(modulated)
