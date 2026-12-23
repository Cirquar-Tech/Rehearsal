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

"""Numeric state tokens for joint Wan video/state flow matching.

This module never normalizes raw robot observations. Values and field masks
must already follow the checkpoint's embodiment state spec.
"""

from dataclasses import asdict, dataclass
from typing import Mapping

import torch
from torch import nn

from .action_conditioner import ContinuousTimeFourierEmbedding


@dataclass(frozen=True)
class SarosStateConfig:
    max_state_dim: int = 64
    max_embodiments: int = 32

    def __post_init__(self):
        for name in ("max_state_dim", "max_embodiments"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_value(cls, value=None):
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("state_config must be a SarosStateConfig or mapping.")
        unknown = set(value) - {"max_state_dim", "max_embodiments"}
        if unknown:
            raise ValueError(f"Unknown state architecture fields: {sorted(unknown)}.")
        return cls(**value)


class SarosStateHead(nn.Module):
    """One independent state-velocity vector per original video frame."""

    def __init__(self, dim, state_dim, eps=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)
        self.projection = nn.Linear(dim, state_dim)

    def forward(self, hidden, time_embeddings):
        if hidden.ndim != 2 or time_embeddings.shape != hidden.shape:
            raise ValueError(
                "State head requires matching [sum(F),H] hidden/time tensors."
            )
        shift, scale = (
            self.modulation.to(device=hidden.device, dtype=hidden.dtype)
            + time_embeddings.unsqueeze(1)
        ).unbind(1)
        return self.projection(self.norm(hidden) * (1 + scale) + shift)


class SarosStateConditioner(nn.Module):
    """Shared numeric projection, embodiment identity and state modality identity."""

    def __init__(self, dim, config: SarosStateConfig):
        super().__init__()
        self.config = config
        self.input_projection = nn.Linear(2 * config.max_state_dim, dim)
        self.embodiment_embedding = nn.Embedding(config.max_embodiments, dim)
        self.modality_embedding = nn.Embedding(1, dim)
        nn.init.normal_(self.embodiment_embedding.weight, std=dim**-0.5)
        nn.init.normal_(self.modality_embedding.weight, std=dim**-0.5)
        self.time_embedding = ContinuousTimeFourierEmbedding(32, dim, 1.0, 1024.0)
        self.head = SarosStateHead(dim, config.max_state_dim)

    def forward(self, states, valid_mask, embodiment_ids, timestamps):
        if states.ndim != 2 or states.shape[-1] != self.config.max_state_dim:
            raise ValueError("State encoder expects [sum(F),max_state_dim].")
        if valid_mask.shape != states.shape or embodiment_ids.shape != states.shape[:1]:
            raise ValueError(
                "State field masks and per-frame embodiment IDs must match states."
            )
        if timestamps.shape != states.shape[:1]:
            raise ValueError("State timestamps must provide one value per state token.")
        valid_mask = valid_mask.to(device=states.device, dtype=torch.bool)
        # masked_fill, not multiplication: unknown fields may carry NaNs and
        # must have neither numerical influence nor input gradients.
        values = states.masked_fill(~valid_mask, 0)
        features = torch.cat((values, valid_mask.to(dtype=states.dtype)), dim=-1)
        return (
            self.input_projection(features)
            + self.embodiment_embedding(embodiment_ids)
            + self.modality_embedding(torch.zeros_like(embodiment_ids))
            + self.time_embedding(timestamps)
        )
