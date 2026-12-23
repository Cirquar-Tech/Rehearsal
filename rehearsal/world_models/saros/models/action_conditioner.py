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

"""Action conditioning modules for Saros models.

The public contract in this module is deliberately transition based: an input
with ``L`` temporal latent tokens must contain exactly ``4 * (L - 1)`` actions.
Action ``i`` describes the transition from video frame ``i`` to ``i + 1``.

This file contains no dataset-specific normalization.  Actions are expected to
have already been normalized according to the embodiment registry
stored alongside the world-model checkpoint.
"""

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

ACTION_CONDITIONER_VERSION = "dual_v2"

__all__ = [
    "ACTION_CONDITIONER_VERSION",
    "ActionRMSNorm",
    "ContinuousTimeFourierEmbedding",
    "DomainAwareLinear",
    "SarosActionConfig",
    "SarosActionConditioner",
]


@dataclass(frozen=True)
class SarosActionConfig:
    """Versioned, checkpointable architecture config for Saros action injection."""

    # Match Cosmos' fixed channel envelope so 2D through 57D public robot
    # embodiments can share one checkpoint architecture without resizing weights.
    max_action_dim: int = 64
    max_embodiments: int = 32
    model_hidden_dim: int = 3072
    action_hidden_dim: int = 256
    injection: str = ACTION_CONDITIONER_VERSION
    visibility: str = "causal_prefix_v1"

    def __post_init__(self):
        if self.injection != ACTION_CONDITIONER_VERSION:
            raise ValueError(
                "Unsupported Saros action conditioner version "
                f"{self.injection!r}; expected {ACTION_CONDITIONER_VERSION!r}."
            )
        if self.visibility not in ("causal_prefix_v1", "full_sample_v1"):
            raise ValueError(
                f"Unsupported Saros action visibility {self.visibility!r}; "
                "expected 'causal_prefix_v1' or 'full_sample_v1'."
            )
        for name in (
            "max_action_dim",
            "max_embodiments",
            "model_hidden_dim",
            "action_hidden_dim",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}.")
        if self.action_hidden_dim % 2:
            raise ValueError("action_hidden_dim must be even for Fourier features.")

    @classmethod
    def from_value(
        cls, value: Union["SarosActionConfig", Mapping[str, Any]]
    ) -> "SarosActionConfig":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping) and hasattr(value, "to_dict"):
            value = value.to_dict()
        if not isinstance(value, Mapping):
            raise TypeError(
                f"action_config must be a SarosActionConfig or mapping, got {type(value).__name__}."
            )
        values = dict(value)
        allowed = set(cls.__dataclass_fields__)
        missing = sorted(allowed - set(values))
        unknown = sorted(set(values) - allowed)
        if missing:
            raise ValueError(f"Missing Saros action config fields: {missing}.")
        if unknown:
            raise ValueError(f"Unknown Saros action config fields: {unknown}.")
        return cls(**values)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ActionRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_float = x.float()
        normalized = x_float * torch.rsqrt(
            x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        weight = self.weight.to(device=x.device, dtype=dtype)
        return normalized.to(dtype=dtype) * weight


class DomainAwareLinear(nn.Module):
    """A full affine action projection selected independently per domain.

    The parameterization is equivalent to ``N`` independent ``D -> H`` linear
    layers.  Unlike a factorized adapter, two domains with the same raw action
    dimension may learn completely different coordinate conventions.
    """

    def __init__(self, max_domains: int, max_action_dim: int, output_dim: int):
        super().__init__()
        self.max_domains = int(max_domains)
        self.max_action_dim = int(max_action_dim)
        self.output_dim = int(output_dim)
        self.weight = nn.Parameter(
            torch.empty(self.max_domains, self.max_action_dim, self.output_dim)
        )
        self.bias = nn.Parameter(torch.empty(self.max_domains, self.output_dim))
        self.reset_parameters()

    def reset_parameters(self):
        for weight in self.weight.unbind(0):
            nn.init.xavier_uniform_(weight)
        nn.init.zeros_(self.bias)

    def forward(
        self, actions: torch.Tensor, embodiment_ids: torch.Tensor
    ) -> torch.Tensor:
        if actions.ndim != 3:
            raise ValueError(
                f"Wan actions must have shape [B, T, D], got {tuple(actions.shape)}."
            )
        batch_size, _, action_dim = actions.shape
        if action_dim <= 0 or action_dim > self.max_action_dim:
            raise ValueError(
                f"Action dimension must be in [1, {self.max_action_dim}], got {action_dim}."
            )
        if embodiment_ids.ndim == 0:
            embodiment_ids = embodiment_ids.expand(batch_size)
        if embodiment_ids.ndim != 1 or embodiment_ids.shape[0] != batch_size:
            raise ValueError(
                f"embodiment_ids must have shape [B], got {tuple(embodiment_ids.shape)} for B={batch_size}."
            )
        embodiment_ids = embodiment_ids.to(dtype=torch.long)
        if embodiment_ids.numel():
            min_id = int(embodiment_ids.min().item())
            max_id = int(embodiment_ids.max().item())
            if min_id < 0 or max_id >= self.max_domains:
                raise ValueError(
                    f"embodiment_ids must be in [0, {self.max_domains - 1}], got "
                    f"range [{min_id}, {max_id}]."
                )

        actions = actions.to(dtype=self.weight.dtype)
        if action_dim < self.max_action_dim:
            actions = F.pad(actions, (0, self.max_action_dim - action_dim))
        # VRAM-managed inference may intentionally keep this custom module on
        # CPU while action tensors live on the computation device.  Select only
        # the domains used by this batch before transferring them; in ordinary
        # training the transfers below are no-ops and gradients remain intact.
        lookup_ids = embodiment_ids.to(device=self.weight.device)
        domain_weight = self.weight.index_select(0, lookup_ids).to(
            device=actions.device, dtype=actions.dtype
        )
        domain_bias = self.bias.index_select(0, lookup_ids).to(
            device=actions.device, dtype=actions.dtype
        )
        return torch.bmm(actions, domain_weight) + domain_bias.unsqueeze(1)


class ContinuousTimeFourierEmbedding(nn.Module):
    """Parameter-free Fourier features followed by a learned projection."""

    def __init__(
        self,
        fourier_dim: int,
        output_dim: int,
        min_frequency: float,
        max_frequency: float,
    ):
        super().__init__()
        self.fourier_dim = int(fourier_dim)
        self.min_frequency = float(min_frequency)
        self.max_frequency = float(max_frequency)
        self.projection = nn.Linear(fourier_dim, output_dim)

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        frequencies = torch.exp(
            torch.linspace(
                math.log(self.min_frequency),
                math.log(self.max_frequency),
                self.fourier_dim // 2,
                device=timestamps.device,
                dtype=torch.float32,
            )
        )
        angles = timestamps.float().unsqueeze(-1) * frequencies * (2.0 * math.pi)
        features = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return self.projection(features.to(dtype=self.projection.weight.dtype))


class SarosActionConditioner(nn.Module):
    """Shared action stem with token and latent-aligned conditioning paths."""

    actions_per_latent: int = 4

    def __init__(self, model_dim: int, config: SarosActionConfig):
        super().__init__()
        self.model_dim = int(model_dim)
        self.config = config
        if self.model_dim != config.model_hidden_dim:
            raise ValueError(
                "Action config model_hidden_dim does not match Wan model dim: "
                f"{config.model_hidden_dim} != {self.model_dim}."
            )
        hidden_dim = config.action_hidden_dim

        self.domain_projection = DomainAwareLinear(
            config.max_embodiments, config.max_action_dim, self.model_dim
        )
        self.feature_norm = ActionRMSNorm(self.model_dim)
        self.modality_embedding = nn.Parameter(torch.empty(self.model_dim))
        nn.init.normal_(self.modality_embedding, std=self.model_dim**-0.5)
        self.time_embedding = ContinuousTimeFourierEmbedding(
            config.action_hidden_dim,
            self.model_dim,
            1.0,
            1024.0,
        )

        self.modulation_reduce = nn.Sequential(
            nn.Linear(self.model_dim, hidden_dim),
            nn.SiLU(),
        )
        grouped_dim = self.actions_per_latent * (hidden_dim + 1)
        self.modulation_pool = nn.Sequential(
            nn.LayerNorm(grouped_dim),
            nn.Linear(grouped_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.modulation_output = nn.Linear(hidden_dim, self.model_dim)

        # Only gates are zero initialized.  All action heads use their normal
        # initialization so the gates receive a useful gradient on step one.
        self.modulation_gate = nn.Parameter(torch.zeros(self.model_dim))

    @property
    def architecture_config(self) -> Dict[str, Any]:
        return self.config.to_dict()

    def _normalize_inputs(
        self,
        actions: torch.Tensor,
        action_valid_mask: Optional[torch.Tensor],
        embodiment_id: torch.Tensor,
        action_timestamps: Optional[torch.Tensor],
        fps: Optional[Union[float, torch.Tensor]],
        latent_length: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if actions.ndim != 3:
            raise ValueError(
                f"Transition actions must have shape [B, F-1, D], got {tuple(actions.shape)}."
            )
        batch_size, action_length, _ = actions.shape
        latent_length = int(latent_length)
        if latent_length < 1:
            raise ValueError(f"latent_length must be positive, got {latent_length}.")
        expected_actions = self.actions_per_latent * (latent_length - 1)
        if action_length != expected_actions:
            raise ValueError(
                "Wan transition action length must equal 4 * (L - 1), got "
                f"T={action_length}, L={latent_length}, expected={expected_actions}."
            )
        if action_length == 0:
            raise ValueError(
                "dual_v2 requires at least one predicted transition (L >= 2)."
            )

        if action_valid_mask is None:
            action_valid_mask = torch.ones(
                (batch_size, action_length),
                device=actions.device,
                dtype=torch.bool,
            )
        else:
            action_valid_mask = torch.as_tensor(
                action_valid_mask, device=actions.device, dtype=torch.bool
            )
            if action_valid_mask.shape != actions.shape[:2]:
                raise ValueError(
                    "action_valid_mask must have shape [B, F-1], got "
                    f"{tuple(action_valid_mask.shape)} for actions "
                    f"{tuple(actions.shape)}."
                )

        embodiment_id = torch.as_tensor(
            embodiment_id, device=actions.device, dtype=torch.long
        )
        if embodiment_id.ndim == 0:
            embodiment_id = embodiment_id.expand(batch_size)

        if action_timestamps is None:
            target_frame_index = (
                torch.arange(
                    1, action_length + 1, device=actions.device, dtype=torch.float32
                )
                .unsqueeze(0)
                .expand(batch_size, -1)
            )
            if fps is None:
                fps = 1.0
            fps_tensor = torch.as_tensor(
                fps, device=actions.device, dtype=torch.float32
            )
            if fps_tensor.ndim == 0:
                fps_tensor = fps_tensor.expand(batch_size)
            if fps_tensor.ndim != 1 or fps_tensor.shape[0] != batch_size:
                raise ValueError(
                    f"fps must be scalar or [B], got {tuple(fps_tensor.shape)}."
                )
            if fps_tensor.device.type == "cpu" and torch.any(fps_tensor <= 0):
                raise ValueError("fps must be positive.")
            action_timestamps = target_frame_index / fps_tensor.unsqueeze(1)
        else:
            action_timestamps = torch.as_tensor(
                action_timestamps, device=actions.device, dtype=torch.float32
            )
            if action_timestamps.shape != actions.shape[:2]:
                raise ValueError(
                    "action_timestamps must have shape [B, F-1], got "
                    f"{tuple(action_timestamps.shape)}."
                )

        return actions, action_valid_mask, embodiment_id, action_timestamps

    def forward(
        self,
        actions: torch.Tensor,
        action_valid_mask: Optional[torch.Tensor],
        embodiment_id: torch.Tensor,
        action_timestamps: Optional[torch.Tensor],
        latent_length: int,
        fps: Optional[Union[float, torch.Tensor]] = None,
        apply_modulation_gate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        (
            actions,
            action_valid_mask,
            embodiment_id,
            action_timestamps,
        ) = self._normalize_inputs(
            actions,
            action_valid_mask,
            embodiment_id,
            action_timestamps,
            fps,
            latent_length,
        )

        shared_features = self.feature_norm(
            self.domain_projection(actions, embodiment_id)
        )
        action_tokens = (
            shared_features
            + self.modality_embedding.to(
                device=shared_features.device, dtype=shared_features.dtype
            ).view(1, 1, -1)
            + self.time_embedding(action_timestamps)
        )

        valid = action_valid_mask.unsqueeze(-1)
        reduced = self.modulation_reduce(shared_features) * valid.to(
            dtype=shared_features.dtype
        )
        ordered_slots = torch.cat(
            (reduced, valid.to(dtype=reduced.dtype)), dim=-1
        ).reshape(actions.shape[0], latent_length - 1, -1)
        latent_delta = self.modulation_output(self.modulation_pool(ordered_slots))
        group_valid = action_valid_mask.reshape(
            actions.shape[0], latent_length - 1, self.actions_per_latent
        ).any(dim=-1, keepdim=True)
        latent_delta = latent_delta * group_valid.to(dtype=latent_delta.dtype)
        latent_delta = torch.cat(
            (latent_delta.new_zeros(actions.shape[0], 1, self.model_dim), latent_delta),
            dim=1,
        )
        if apply_modulation_gate:
            # Keep this direct Parameter access inside ``Module.__call__`` so
            # training CPU-offload hooks retain it on the compute device until
            # the conditioner's backward has completed.
            latent_delta = self.gated_latent_delta(latent_delta)
        return action_tokens, latent_delta

    def gated_latent_delta(self, latent_delta: torch.Tensor) -> torch.Tensor:
        if latent_delta.ndim != 3 or latent_delta.shape[-1] != self.model_dim:
            raise ValueError(
                f"latent_delta must have shape [B, L, H], got {tuple(latent_delta.shape)}."
            )
        gate = self.modulation_gate.to(
            device=latent_delta.device, dtype=latent_delta.dtype
        )
        return latent_delta * torch.tanh(gate).view(1, 1, -1)
