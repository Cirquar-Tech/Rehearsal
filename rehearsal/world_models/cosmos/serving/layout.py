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

"""Token layout and 3D mRoPE positions of one RoboCasa Cosmos3 branch (Torch only).

The in-process model packs every sample as ``[text | vision | action]``
(``cosmos_framework.data.generator.sequence_packing``); this module rebuilds the
same layout for one branch, so the server reproduces the training positions:

* text: ``L`` tokens (chat-templated caption, EOS, ``<|vision_start|>``) on
  positions ``0..L-1`` of all three axes;
* vision: the camera-major latent ``[C, V*T, H, W]`` patchified to
  ``V*T*(H/2)*(W/2)`` tokens. With ``align_temporal_positions_across_views``
  every view restarts at the vision temporal offset (period ``T``); with
  ``multiview_views_side_by_side`` view ``v`` shifts its width index by
  ``v * W/2``. Temporal positions are fps-modulated:
  ``offset + frame / (fps / tcf) * (base_fps / tcf)``;
* action payload ``[a_1..a_N | s_0..s_N]``: actions run at frame rate starting
  at frame 1, the trailing state tokens restart at frame 0 (``action_state_tokens``),
  both scaled by the video's compression factor; spatial indices are 0.

The vision temporal offset is ``L + temporal_modality_margin``. SGLang's own
Cosmos3 DiT lays vision out as one ``T``-frame clip and has no state tokens,
which is why the server computes positions here.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import torch

#: Pixels per latent row/column of the video VAE, and latent rows/columns per patch.
VAE_STRIDE = 16
PATCH = 2


def patch_grid(latent_size: tuple[int, int]) -> tuple[int, int]:
    """Patch rows and columns of a ``(h, w)`` latent; odd sides are zero-padded by one."""
    return math.ceil(latent_size[0] / PATCH), math.ceil(latent_size[1] / PATCH)


class BranchLayout(NamedTuple):
    """Sizes of one branch's packed sequence.

    Attributes:
        views: Camera views ``V``.
        latent_frames: Latent frames per view ``T``.
        patch_h: Patch rows per frame.
        patch_w: Patch columns per frame.
        action_tokens: Action rows (the chunk length ``N``).
        state_tokens: State rows (``N + 1``).
    """

    views: int
    latent_frames: int
    patch_h: int
    patch_w: int
    action_tokens: int
    state_tokens: int

    @property
    def vision_tokens(self) -> int:
        """Vision tokens ``V*T*patch_h*patch_w``."""
        return self.views * self.latent_frames * self.patch_h * self.patch_w

    @property
    def payload_rows(self) -> int:
        """Rows of the action payload (actions plus states)."""
        return self.action_tokens + self.state_tokens

    @property
    def gen_tokens(self) -> int:
        """Generation-pathway tokens (vision plus payload)."""
        return self.vision_tokens + self.payload_rows


def _grid_temporal(
    frames: int,
    *,
    offset: float,
    fps: float,
    base_fps: float,
    compression: int,
    base_compression: int,
    start: int,
    period: int | None = None,
) -> torch.Tensor:
    """FPS-modulated temporal positions, op for op as ``get_3d_mrope_ids_vae_tokens``."""
    tps = fps / compression
    base_tps = base_fps / base_compression
    index = torch.arange(frames, dtype=torch.float32)
    if period is not None:
        index = index.remainder(period)
    return (index + start) / tps * base_tps + offset


def text_positions(length: int) -> torch.Tensor:
    """Float positions ``[3, L]`` of the text tokens."""
    ids = torch.arange(length, dtype=torch.float32)
    return ids.unsqueeze(0).expand(3, -1).contiguous()


def gen_positions(
    layout: BranchLayout,
    text_length: int,
    *,
    fps: float,
    base_fps: float,
    temporal_compression: int,
    margin: int,
) -> torch.Tensor:
    """Float positions ``[3, V*T*h*w + payload]`` of one branch's GEN tokens.

    Args:
        layout: The branch's token layout.
        text_length: Text tokens of this branch (sets the temporal offset).
        fps: Frame rate of the clip and the actions.
        base_fps: The model's base frame rate.
        temporal_compression: The VAE's temporal compression factor.
        margin: ``unified_3d_mrope_temporal_modality_margin``.
    """
    offset = text_length + margin
    t_lat, h, w = layout.latent_frames, layout.patch_h, layout.patch_w
    frames = layout.views * t_lat
    t_vision = _grid_temporal(
        frames,
        offset=offset,
        fps=fps,
        base_fps=base_fps,
        compression=temporal_compression,
        base_compression=temporal_compression,
        start=0,
        period=t_lat,
    )
    t_index = t_vision.view(-1, 1).expand(-1, h * w).flatten()
    h_index = torch.arange(h).view(1, -1, 1).expand(frames, -1, w).flatten()
    w_index = torch.arange(w).view(1, 1, -1).expand(frames, h, -1).flatten()
    view_index = torch.arange(frames) // t_lat
    w_index = w_index + (view_index * w).view(-1, 1).expand(-1, h * w).flatten()
    vision = torch.stack([t_index, h_index.float(), w_index.float()])

    def rows(count: int, start: int) -> torch.Tensor:
        return _grid_temporal(
            count,
            offset=offset,
            fps=fps,
            base_fps=base_fps,
            compression=1,
            base_compression=temporal_compression,
            start=start,
        )

    t_payload = torch.cat([rows(layout.action_tokens, 1), rows(layout.state_tokens, 0)])
    zeros = torch.zeros_like(t_payload)
    payload = torch.stack([t_payload, zeros, zeros])
    return torch.cat([vision, payload], dim=1)


def vision_noisy_frames(layout: BranchLayout) -> torch.Tensor:
    """Bool ``[V*T]``: latent frames that are generated (every view's frame 0 is given)."""
    mask = torch.ones(layout.views * layout.latent_frames, dtype=torch.bool)
    mask[:: layout.latent_frames] = False
    return mask


def payload_noisy_rows(layout: BranchLayout) -> torch.Tensor:
    """Bool ``[payload]``: generated payload rows (``s_1..s_N``)."""
    mask = torch.zeros(layout.payload_rows, dtype=torch.bool)
    mask[layout.action_tokens + 1 :] = True
    return mask


class PackedLayout(NamedTuple):
    """Varlen key layout of one group.

    Attributes:
        batch: Branches ``B``.
        gen_tokens: GEN tokens per branch ``N``.
        cu_q: Query boundaries ``[B+1]`` (int32).
        cu_k: Key boundaries ``[B+1]`` (int32); branch ``b`` owns
            ``[text_b | gen_b]``.
        max_k: Longest key segment.
        total_k: Key rows.
        text_rows: Packed rows of every branch's text keys, in branch order.
        gen_rows: Packed rows of every branch's GEN keys, in branch order.
    """

    batch: int
    gen_tokens: int
    cu_q: torch.Tensor
    cu_k: torch.Tensor
    max_k: int
    total_k: int
    text_rows: torch.Tensor
    gen_rows: torch.Tensor


def packed_layout(
    text_lengths: Sequence[int], gen_tokens: int, device: torch.device
) -> PackedLayout:
    """Build the varlen layout of a group."""
    batch = len(text_lengths)
    seg = [length + gen_tokens for length in text_lengths]
    cu_k = [0]
    text_rows: list[torch.Tensor] = []
    gen_rows: list[torch.Tensor] = []
    for length, size in zip(text_lengths, seg):
        start = cu_k[-1]
        text_rows.append(torch.arange(start, start + length))
        gen_rows.append(torch.arange(start + length, start + size))
        cu_k.append(start + size)
    return PackedLayout(
        batch=batch,
        gen_tokens=gen_tokens,
        cu_q=torch.arange(
            0, (batch + 1) * gen_tokens, gen_tokens, dtype=torch.int32, device=device
        ),
        cu_k=torch.tensor(cu_k, dtype=torch.int32, device=device),
        max_k=max(seg),
        total_k=cu_k[-1],
        text_rows=torch.cat(text_rows).to(device),
        gen_rows=torch.cat(gen_rows).to(device),
    )
