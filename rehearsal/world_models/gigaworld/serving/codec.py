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

"""GigaWorld's VAE and text conventions on SGLang's components.

GigaWorld serves on SGLang's ``AutoencoderKLWan`` (the Wan2.2 VAE) and
``UMT5EncoderModel``, loaded by SGLang's loaders from the GigaWorld-1 diffusers
assets. This module keeps GigaWorld's conventions around them:

* :class:`SGLangVideoCodec` is the pipeline's
  :class:`~rehearsal.world_models.gigaworld.components.codecs.LatentCodec` with the normalization and
  pixel conversion of :class:`~rehearsal.world_models.gigaworld.components.codecs.WanVideoVAE`;
* :class:`GigaWorldUMT5Config` tokenizes as
  :class:`~rehearsal.world_models.gigaworld.components.codecs.UMT5TextEncoder` does (prompt cleanup,
  padding to ``max_text_tokens``) and :func:`masked_hidden_state` zeroes the
  hidden states after each prompt's tokens. The pipeline runs UMT5 in FP32
  (``text_encoder_precisions``); the DiT receives the hidden states in BF16.

"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from sglang.multimodal_gen.configs.models.encoders.base import (
    BaseEncoderOutput,
    TextEncoderArchConfig,
)
from sglang.multimodal_gen.configs.models.encoders.t5 import T5ArchConfig, T5Config

from ..components.codecs import clean_prompt

__all__ = [
    "GigaWorldUMT5ArchConfig",
    "GigaWorldUMT5Config",
    "SGLangVideoCodec",
    "clean_prompt",
    "masked_hidden_state",
]


class SGLangVideoCodec:
    """GigaWorld's latent codec over the pipeline's SGLang ``AutoencoderKLWan``.

    Encoding and decoding follow :class:`~rehearsal.world_models.gigaworld.components.codecs.WanVideoVAE`:
    uint8 pixels are cast to the VAE dtype before ``/ 127.5 - 1``; latents are
    the posterior mode, normalized in FP32 as ``(z - mean) / std``; decoded
    pixels are clamped and rounded to uint8. One call encodes or decodes the
    whole batch.

    Args:
        vae: The pipeline's loaded ``AutoencoderKLWan``.
    """

    def __init__(self, vae: Any) -> None:
        self.model = vae
        self.channels = int(vae.z_dim)
        self._mean = torch.tensor(vae.latents_mean, dtype=torch.float32).view(
            1, -1, 1, 1, 1
        )
        self._std = torch.tensor(vae.latents_std, dtype=torch.float32).view(
            1, -1, 1, 1, 1
        )

    @property
    def device(self) -> torch.device:
        """Device of the VAE parameters."""
        return next(self.model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        """Dtype of the VAE parameters."""
        return next(self.model.parameters()).dtype

    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """Normalized FP32 latents of a uint8 ``[B, T, H, W, 3]`` video."""
        if video.dtype != torch.uint8 or video.ndim != 5 or video.shape[-1] != 3:
            raise ValueError(
                f"video must be uint8 [B, T, H, W, 3], got {video.dtype} {tuple(video.shape)}"
            )
        pixels = (
            video.to(self.device).permute(0, 4, 1, 2, 3).to(self.dtype) / 127.5 - 1.0
        )
        posterior = self.model.encode(pixels)
        latents = getattr(posterior, "latent_dist", posterior).mode().float()
        return (latents - self._mean.to(latents.device)) / self._std.to(latents.device)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Uint8 ``[B, T, H, W, 3]`` video of normalized latents ``[B, C, T', h, w]``."""
        latents = latents.to(self.device, torch.float32)
        raw = latents * self._std.to(latents.device) + self._mean.to(latents.device)
        decoded = self.model.decode(raw.to(self.dtype))
        decoded = getattr(decoded, "sample", decoded)
        pixels = decoded.float().clamp(-1.0, 1.0)
        return ((pixels + 1.0) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 4, 1)


def masked_hidden_state(outputs: BaseEncoderOutput, text_inputs: Any) -> torch.Tensor:
    """UMT5's hidden states with zeros after each prompt's tokens, as GigaWorld feeds them."""
    hidden = outputs.last_hidden_state
    mask = text_inputs["attention_mask"].to(device=hidden.device, dtype=hidden.dtype)
    return hidden * mask[..., None]


@dataclass
class GigaWorldUMT5ArchConfig(T5ArchConfig):
    """UMT5 padded (and truncated) to GigaWorld's 226 tokens."""

    text_len: int = 226


@dataclass
class GigaWorldUMT5Config(T5Config):
    """SGLang UMT5 encoder configuration of the GigaWorld pipeline."""

    arch_config: TextEncoderArchConfig = field(default_factory=GigaWorldUMT5ArchConfig)
