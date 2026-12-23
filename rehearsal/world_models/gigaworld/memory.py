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

"""Latent memory of a GigaWorld rollout.

A branch's memory is one tensor ``[C, 1 + H, h, w]``: the episode's first-frame
latent ``x0`` followed by the ``H`` most recent history latents, oldest first,
zero where the episode is shorter. History latents are the generated (or
encoded) latents of earlier chunks, never re-encoded decodes, so the caller
can hand the tensor back unchanged with the next request.

The model sees it in GigaWorld's three terms (:class:`MemoryLayout`): the
oldest ``long`` latents, then ``mid``, then ``short`` together with ``x0``.
RoPE time positions follow the upstream convention: ``x0`` at 0, the history
at ``1..H`` and the current window from ``H + 1``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .components.transformer import LatentMemory

__all__ = ["MemoryLayout", "append_history", "assemble_memory", "empty_memory"]


@dataclass(frozen=True)
class MemoryLayout:
    """Lengths of the three memory terms (GigaWorld-1: 16, 2, 1).

    Attributes:
        long: Oldest history latents, patched ``4x8x8``.
        mid: Next history latents, patched ``2x4x4``.
        short: Newest history latents, patched ``1x2x2`` after ``x0``.
    """

    long: int = 16
    mid: int = 2
    short: int = 1

    def __post_init__(self) -> None:
        for name in ("long", "mid", "short"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"memory {name} must be a positive integer")

    @property
    def history(self) -> int:
        """History latents kept, excluding ``x0``."""
        return self.long + self.mid + self.short

    @property
    def window_start(self) -> int:
        """RoPE time position of the current window's first latent."""
        return 1 + self.history

    def window_positions(
        self, latents: int, device: torch.device | None = None
    ) -> torch.Tensor:
        """RoPE time positions ``[latents]`` of the current window."""
        return torch.arange(
            self.window_start, self.window_start + latents, device=device
        )


def empty_memory(
    batch: int,
    channels: int,
    size: tuple[int, int],
    layout: MemoryLayout,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """All-zero memory ``[B, C, 1 + H, h, w]``: no first frame, no history."""
    return torch.zeros(
        batch, channels, 1 + layout.history, *size, dtype=dtype, device=device
    )


def _check(memory: torch.Tensor, layout: MemoryLayout) -> None:
    if memory.ndim != 5 or memory.shape[2] != 1 + layout.history:
        raise ValueError(
            f"memory must be [B, C, {1 + layout.history}, h, w], got {tuple(memory.shape)}"
        )


def append_history(
    memory: torch.Tensor, latents: torch.Tensor, layout: MemoryLayout
) -> torch.Tensor:
    """Append new history latents, keeping ``x0`` and the newest ``H``.

    Args:
        memory: ``[B, C, 1 + H, h, w]``.
        latents: ``[B, C, N, h, w]`` new latents, oldest first.
        layout: Memory layout.

    Returns:
        The updated memory in the dtype of ``memory``.
    """
    _check(memory, layout)
    if (
        latents.ndim != 5
        or latents.shape[:2] != memory.shape[:2]
        or latents.shape[3:] != memory.shape[3:]
    ):
        raise ValueError("new latents must match the memory's batch, channels and size")
    history = torch.cat([memory[:, :, 1:], latents.to(memory.dtype)], dim=2)
    return torch.cat([memory[:, :, :1], history[:, :, -layout.history :]], dim=2)


def assemble_memory(memory: torch.Tensor, layout: MemoryLayout) -> LatentMemory:
    """Split a memory tensor into the transformer's three terms with positions."""
    _check(memory, layout)
    device = memory.device
    first, history = memory[:, :, :1], memory[:, :, 1:]
    long = history[:, :, : layout.long]
    mid = history[:, :, layout.long : layout.long + layout.mid]
    newest = history[:, :, layout.long + layout.mid :]
    positions = torch.arange(1, 1 + layout.history, device=device)
    return LatentMemory(
        long=long,
        mid=mid,
        short=torch.cat([first, newest], dim=2),
        long_positions=positions[: layout.long],
        mid_positions=positions[layout.long : layout.long + layout.mid],
        short_positions=torch.cat(
            [
                torch.zeros(1, dtype=positions.dtype, device=device),
                positions[layout.long + layout.mid :],
            ]
        ),
    )
