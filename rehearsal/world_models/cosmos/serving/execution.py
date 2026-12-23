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

"""Worker-side helpers of grouped Cosmos3 world-model requests (Torch, no SGLang imports).

The stages of :mod:`rehearsal.world_models.cosmos.serving.stages` run one scheduler group as
one batched rollout, following ``OmniMoTModel.generate_samples_from_batch`` for
this checkpoint; this module holds what they share: the request type of a
group, the replica's modules, contract and conditioner (:class:`Runtime`,
:mod:`.conditioners`), the latent
normalization of the in-process VAE interface (:func:`encode_frames`,
:func:`decode_views`) and the token layout of a branch (:func:`branch_layout`).

Each branch's text K/V runs on that branch alone, attention never crosses
branches, the VAE encodes and decodes each branch separately (batching the
clips of a group measured no faster), and the remaining GEMMs are row-independent,
so for a given group size a branch's result does not depend on the content of
the other branches. Kernel selection depends on the group size, so the same
branch in groups of different sizes agrees to bf16 rounding, not bitwise (see
the validation).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from . import layout as lay
from .contract import quantize_video


@dataclass(frozen=True)
class Protocol:
    """A checkpoint's conditioning and decoding rules, bound once per group."""

    contract: Mapping[str, Any]
    conditioner: Any


@dataclass(frozen=True)
class Runtime:
    """Loaded modules of one serving replica.

    Attributes:
        transformer: SGLang's Cosmos3 DiT subclass ``CosmosWMTransformer``.
        vae: SGLang's ``AutoencoderKLWan``.
        tokenizer: The checkpoint's text tokenizer.
        protocols: Each serving contract paired with its own conditioner.
    """

    transformer: Any
    vae: Any
    tokenizer: Any
    protocols: Mapping[str, Protocol]

    @property
    def device(self) -> torch.device:
        """The replica's CUDA device."""
        return next(self.transformer.parameters()).device


def _latent_stats(vae: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """``(mean, 1/std)`` in bfloat16 as the in-process ``Wan2pt2VAEInterface`` holds them."""
    mean = torch.tensor(vae.config.latents_mean, dtype=torch.bfloat16, device=device)
    std = torch.tensor(vae.config.latents_std, dtype=torch.bfloat16, device=device)
    return mean.view(1, -1, 1, 1, 1), (1.0 / std).view(1, -1, 1, 1, 1)


def _vae_dtype(vae: Any) -> torch.dtype:
    return next(vae.parameters()).dtype


@torch.no_grad()
def encode_frames(vae: Any, frames: np.ndarray, device: torch.device) -> torch.Tensor:
    """uint8 ``[N,H,W,3]`` -> normalized float32 latents ``[N,C,1,h,w]`` (one VAE call)."""
    pixels = torch.from_numpy(np.ascontiguousarray(frames)).to(device)
    pixels = (
        pixels.permute(0, 3, 1, 2).unsqueeze(2).float() / 127.5 - 1.0
    )  # [V,3,1,H,W]
    posterior = vae.encode(pixels.to(_vae_dtype(vae)))
    latent = (
        posterior.latent_dist.mode()
        if hasattr(posterior, "latent_dist")
        else posterior.mode()
    )
    mean, inv_std = _latent_stats(vae, device)
    return ((latent.to(torch.bfloat16) - mean) * inv_std).float()


@torch.no_grad()
def decode_views(vae: Any, latents: torch.Tensor) -> torch.Tensor:
    """Normalized latents ``[N,C,T,h,w]`` -> uint8 video ``[N,F,H,W,3]`` (one VAE call)."""
    mean, inv_std = _latent_stats(vae, latents.device)
    z = latents.to(torch.bfloat16) / inv_std + mean
    video = vae.decode(z.to(_vae_dtype(vae)))
    if hasattr(video, "sample"):
        video = video.sample
    elif isinstance(video, tuple):
        video = video[0]
    return quantize_video(video)


def branch_layout(
    contract: Mapping[str, Any], latent_size: tuple[int, int]
) -> lay.BranchLayout:
    """Token layout of the served checkpoint's branches on ``(h, w)`` latents per view frame."""
    chunk = int(contract["chunk_length"])
    tcf = int(contract["temporal_compression_factor"])
    patch_h, patch_w = lay.patch_grid(latent_size)
    return lay.BranchLayout(
        views=len(contract["views"]),
        latent_frames=chunk // tcf + 1,
        patch_h=patch_h,
        patch_w=patch_w,
        action_tokens=chunk,
        state_tokens=chunk + 1,
    )
