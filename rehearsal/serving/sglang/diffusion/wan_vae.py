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

"""Normalized Wan2.x video latents through SGLang's ``AutoencoderKLWan``.

World models condition on and predict normalized latents ``(mu - mean) / std``
(per channel, the Wan VAE's published statistics), the convention of Wan's
official VAE and of SGLang's Wan pipelines. :class:`WanLatentCodec` wraps the
SGLang VAE loaded by the pipeline with that convention and with bounded
micro-batches: a video is encoded or decoded together only with the videos of
its own micro-batch, so a micro-batch of one keeps every video's result
independent of the rest of its group.
"""

from __future__ import annotations

from typing import Any

import torch


class WanLatentCodec:
    """Encode and decode normalized latents with an SGLang ``AutoencoderKLWan``.

    Args:
        vae: The pipeline's loaded ``AutoencoderKLWan``.
        encode_micro_batch: Videos per encoder call.
        decode_micro_batch: Videos per decoder call.

    Raises:
        ValueError: A micro-batch size is not a positive integer.
    """

    def __init__(
        self, vae: Any, *, encode_micro_batch: int = 1, decode_micro_batch: int = 1
    ):
        for name, value in (
            ("encode_micro_batch", encode_micro_batch),
            ("decode_micro_batch", decode_micro_batch),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.vae = vae
        self.encode_micro_batch = encode_micro_batch
        self.decode_micro_batch = decode_micro_batch
        self._statistics: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def dtype(self) -> torch.dtype:
        """The VAE's parameter dtype."""
        return next(self.vae.parameters()).dtype

    @property
    def device(self) -> torch.device:
        """The VAE's device."""
        return next(self.vae.parameters()).device

    def statistics(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Float32 ``(mean, std)`` shaped ``[1, C, 1, 1, 1]`` on ``device``."""
        cached = self._statistics.get(device)
        if cached is None:
            shape = (1, -1, 1, 1, 1)
            cached = (
                torch.tensor(
                    self.vae.latents_mean, dtype=torch.float32, device=device
                ).view(shape),
                torch.tensor(
                    self.vae.latents_std, dtype=torch.float32, device=device
                ).view(shape),
            )
            self._statistics[device] = cached
        return cached

    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """Normalized posterior means of ``[N, 3, T, H, W]`` videos in ``[-1, 1]``.

        Returns:
            ``[N, C, L, H / s, W / s]`` latents in the VAE's dtype, encoded
            ``encode_micro_batch`` videos per call.
        """
        if video.ndim != 5:
            raise ValueError(f"video must be [N,3,T,H,W], got {tuple(video.shape)}")
        return torch.cat(
            [self.encode_batch(chunk) for chunk in video.split(self.encode_micro_batch)]
        )

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Float32 ``[N, 3, T, H, W]`` pixels in ``[-1, 1]``, ``decode_micro_batch`` per call."""
        if latents.ndim != 5:
            raise ValueError(f"latents must be [N,C,L,H,W], got {tuple(latents.shape)}")
        return torch.cat(
            [
                self.decode_batch(chunk)
                for chunk in latents.split(self.decode_micro_batch)
            ]
        )

    @torch.no_grad()
    def encode_batch(self, video: torch.Tensor) -> torch.Tensor:
        """:meth:`encode` of all of ``video`` in one VAE call."""
        mean, std = self.statistics(self.device)
        posterior = self.vae.encode(video.to(device=self.device, dtype=self.dtype))
        mode = getattr(posterior, "latent_dist", posterior).mode()
        return ((mode.float() - mean) / std).to(self.dtype)

    @torch.no_grad()
    def decode_batch(self, latents: torch.Tensor) -> torch.Tensor:
        """:meth:`decode` of all of ``latents`` in one VAE call."""
        mean, std = self.statistics(self.device)
        raw = latents.to(device=self.device, dtype=torch.float32) * std + mean
        return self.vae.decode(raw.to(self.dtype)).float()
