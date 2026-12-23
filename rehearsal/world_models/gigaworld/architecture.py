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

"""Architecture descriptions of the GigaWorld model, importable without Torch."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = ["StateStreamConfig", "TransformerConfig"]

# Upstream configuration values this implementation reproduces.
_REQUIRED_DIFFUSERS_FLAGS: dict[str, Any] = {
    "guidance_cross_attn": True,
    "zero_history_timestep": True,
    "has_multi_term_memory_patch": True,
    "restrict_self_attn": False,
    "restrict_lora": False,
    "is_amplify_history": False,
    "is_use_gan": False,
    "added_kv_proj_dim": None,
    "image_dim": None,
    "qk_norm": "rms_norm_across_heads",
    "cross_attn_norm": True,
}
_MEMORY_CHANNELS = {"wan2.2_5b": 48, "wan2.2": 16, "wan2.1": 16}


@dataclass(frozen=True)
class TransformerConfig:
    """Architecture of the GigaWorld DiT.

    The defaults are GigaWorld-1 Pro (Wan2.2-5B Fun-Control).

    Attributes:
        in_channels: Channels of the current-window input: noisy latents, control
            latents, mask and image channels.
        out_channels: Latent channels of the prediction.
        memory_channels: Latent channels of the memory.
        num_layers: Transformer blocks.
        num_attention_heads: Attention heads.
        attention_head_dim: Channels per head.
        ffn_dim: Hidden width of the feed-forward network.
        text_dim: Width of the text encoder's hidden states.
        freq_dim: Width of the sinusoidal timestep embedding.
        eps: Epsilon of every normalization.
        patch_size: Patch of the current window; only ``(1, 2, 2)`` is supported.
        rope_dim: Head channels rotated by time, height and width.
        rope_theta: RoPE base.
    """

    in_channels: int = 148
    out_channels: int = 48
    memory_channels: int = 48
    num_layers: int = 30
    num_attention_heads: int = 24
    attention_head_dim: int = 128
    ffn_dim: int = 14336
    text_dim: int = 4096
    freq_dim: int = 256
    eps: float = 1e-6
    patch_size: tuple[int, int, int] = (1, 2, 2)
    rope_dim: tuple[int, int, int] = (44, 42, 42)
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "patch_size", tuple(int(v) for v in self.patch_size))
        object.__setattr__(self, "rope_dim", tuple(int(v) for v in self.rope_dim))
        if self.patch_size != (1, 2, 2):
            raise ValueError(
                f"Only patch size (1, 2, 2) is supported, got {self.patch_size}."
            )
        if len(self.rope_dim) != 3 or any(d <= 0 or d % 2 for d in self.rope_dim):
            raise ValueError(
                f"rope_dim needs three positive even sizes, got {self.rope_dim}."
            )
        if sum(self.rope_dim) != self.attention_head_dim:
            raise ValueError(
                f"rope_dim {self.rope_dim} must sum to attention_head_dim "
                f"{self.attention_head_dim}."
            )
        if self.freq_dim % 2:
            raise ValueError(f"freq_dim must be even, got {self.freq_dim}.")

    @property
    def inner_dim(self) -> int:
        """Hidden width of the transformer."""
        return self.num_attention_heads * self.attention_head_dim

    def to_dict(self) -> dict[str, Any]:
        """Serializable form."""
        data = asdict(self)
        data["patch_size"] = list(self.patch_size)
        data["rope_dim"] = list(self.rope_dim)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TransformerConfig:
        """Inverse of :meth:`to_dict`; unknown or missing keys are errors."""
        names = set(cls.__dataclass_fields__)
        if set(data) != names:
            raise ValueError(
                f"Transformer config keys differ: missing {sorted(names - set(data))}, "
                f"unknown {sorted(set(data) - names)}"
            )
        return cls(**dict(data))

    @classmethod
    def from_diffusers(cls, config: Mapping[str, Any]) -> TransformerConfig:
        """Read an upstream diffusers ``config.json``.

        Args:
            config: Parsed ``transformer/config.json`` of a GigaWorld-1 checkpoint.

        Returns:
            The matching configuration.

        Raises:
            ValueError: If the checkpoint uses a feature this implementation
                does not reproduce.
        """
        for key, expected in _REQUIRED_DIFFUSERS_FLAGS.items():
            if key not in config or config[key] != expected:
                raise ValueError(
                    f"Unsupported GigaWorld transformer config: {key}={config.get(key)!r} "
                    f"(expected {expected!r})."
                )
        model_type = config.get("model_type")
        if model_type not in _MEMORY_CHANNELS:
            raise ValueError(f"Unsupported GigaWorld model_type {model_type!r}.")
        return cls(
            in_channels=int(config["in_channels"]),
            out_channels=int(config["out_channels"]),
            memory_channels=_MEMORY_CHANNELS[model_type],
            num_layers=int(config["num_layers"]),
            num_attention_heads=int(config["num_attention_heads"]),
            attention_head_dim=int(config["attention_head_dim"]),
            ffn_dim=int(config["ffn_dim"]),
            text_dim=int(config["text_dim"]),
            freq_dim=int(config["freq_dim"]),
            eps=float(config["eps"]),
            patch_size=tuple(config["patch_size"]),
            rope_dim=tuple(config["rope_dim"]),
            rope_theta=float(config["rope_theta"]),
        )


@dataclass(frozen=True)
class StateStreamConfig:
    """Architecture of the state stream.

    Attributes:
        max_state_dim: Encoded state width; narrower embodiments are zero-padded.
        max_embodiments: Rows of the embodiment embedding (registry capacity).
        time_fourier_dim: Fourier features of the continuous timestamp.
        time_min_frequency: Lowest Fourier frequency, cycles per second.
        time_max_frequency: Highest Fourier frequency, cycles per second.
    """

    max_state_dim: int = 64
    max_embodiments: int = 32
    time_fourier_dim: int = 32
    time_min_frequency: float = 1.0
    time_max_frequency: float = 1024.0

    def __post_init__(self) -> None:
        for name in ("max_state_dim", "max_embodiments", "time_fourier_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.time_fourier_dim % 2:
            raise ValueError("time_fourier_dim must be even")
        if not 0 < self.time_min_frequency <= self.time_max_frequency:
            raise ValueError("time frequencies must satisfy 0 < min <= max")

    def to_dict(self) -> dict[str, object]:
        """Serializable form."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> StateStreamConfig:
        """Inverse of :meth:`to_dict`; unknown keys are errors."""
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown state stream fields: {sorted(unknown)}")
        return cls(**data)
