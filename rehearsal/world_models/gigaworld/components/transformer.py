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

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LatentMemory:
    """Memory latents of one batch, each term oldest first.

    All terms share the spatial size of the current window's latents. A term
    whose length is not a multiple of its patch is padded by repeating its
    last latent, as upstream does.

    Attributes:
        long: ``[B, C, T_long, H, W]`` oldest memory, patched ``4x8x8``.
        mid: ``[B, C, T_mid, H, W]``, patched ``2x4x4``.
        short: ``[B, C, T_short, H, W]``, patched ``1x2x2``. Upstream puts the
            episode's first-frame latent first, followed by the newest history
            latent.
        long_positions: ``[T_long]`` or ``[B, T_long]`` RoPE time positions.
        mid_positions: ``[T_mid]`` or ``[B, T_mid]`` RoPE time positions.
        short_positions: ``[T_short]`` or ``[B, T_short]`` RoPE time positions.
    """

    long: torch.Tensor
    mid: torch.Tensor
    short: torch.Tensor
    long_positions: torch.Tensor
    mid_positions: torch.Tensor
    short_positions: torch.Tensor
