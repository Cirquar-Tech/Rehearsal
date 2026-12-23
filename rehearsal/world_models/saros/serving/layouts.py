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

"""Static-shape plans of the Saros SGLang DiT's cross-attention.

Everything a block of :class:`~rehearsal.world_models.saros.serving.dit.SarosWanTransformer3DModel`
reads from the text and the actions is prepared outside the block, with shapes
that depend only on the visual layout, the group size and a text-length bucket:

* Text K/V. The text context is constant over the denoising steps, so each
  block's ``norm_k(k(context))`` and ``v(context)`` are computed at the real
  text length once per rollout (inside the model's ``rollout_cache``; outside
  it, once per DiT call) and zero-padded at the end of the packed buffer to
  ``segments * bucket`` tokens. The real ``text_cu_seqlens`` are kept, so
  padding is never attended, and the kernel gets
  ``max_seqlen_k = min(segments * bucket, max_length)``.
* Text buckets (:func:`text_buckets`). A group with ``G`` text segments (every
  view plus the state prompt of every branch) and ``T`` text tokens uses the
  smallest per-segment bucket ``b`` of ``64, 128, ..., max_length`` (the text
  encoder's per-prompt cap, 512 for UMT5) with ``G * b >= T``. Prompts of short
  task strings land in the first bucket; any text the encoder can produce lands
  in some bucket. Padding costs no attention work (the varlen kernel stops at
  the real boundaries), only K/V memory, at most twice the real size above the
  first bucket.
* Action K/V. Saros compacts the valid actions and gathers one key prefix per
  query group, so its key count follows the action valid mask. The gathered
  prefixes of all blocks are built in one pass per DiT call and padded with the
  zeroed dummy key to ``groups * longest_action_sequence`` keys, a bound that
  depends only on the request signature (:func:`action_plan`).

Compiled blocks (``compile_blocks``) therefore specialize only on the visual
layout and the text bucket: the pipeline warms every request shape x group
size x text bucket at startup, so serving never recompiles, whatever the task
texts or action masks.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Optional, Sequence

import torch
import torch.nn.functional as F

#: Smallest per-segment text bucket; prompts of short task strings fit in it.
TEXT_BUCKET_FLOOR = 64
#: The text encoder's per-prompt token cap (``SarosConfig.text.max_length``).
DEFAULT_TEXT_MAX_LENGTH = 512


class SelfLayout(NamedTuple):
    """Packed self-attention layout (sample boundaries)."""

    cu_seqlens: torch.Tensor
    max_seqlen: int
    total: int


class TextLayout(NamedTuple):
    """Packed text cross-attention layout with a bucketed key buffer.

    Attributes:
        view_cu_seqlens: Query boundaries, one segment per view/state group.
        max_view_seqlen: Longest query segment.
        view_total: Query token count.
        text_cu_seqlens: Real key boundaries; keys past the last one are padding.
        max_text_seqlen: Bucketed key length bound passed to the kernel.
        text_total: Padded key token count.
    """

    view_cu_seqlens: torch.Tensor
    max_view_seqlen: int
    view_total: int
    text_cu_seqlens: torch.Tensor
    max_text_seqlen: int
    text_total: int


class ActionLayout(NamedTuple):
    """Packed action cross-attention layout with a padded key buffer.

    Attributes:
        query_indices: Visual tokens in query-group order.
        restore_indices: Inverse of ``query_indices``.
        query_has_valid: Whether a token's group sees at least one valid action.
        query_cu_seqlens: Query group boundaries.
        max_query_seqlen: Longest query group.
        query_total: Query token count.
        key_cu_seqlens: Real key prefix boundaries; keys past the last are padding.
        max_key_seqlen: Key length bound (the longest action sequence).
        key_total: Padded key token count.
    """

    query_indices: torch.Tensor
    restore_indices: torch.Tensor
    query_has_valid: torch.Tensor
    query_cu_seqlens: torch.Tensor
    max_query_seqlen: int
    query_total: int
    key_cu_seqlens: torch.Tensor
    max_key_seqlen: int
    key_total: int


class TextPlan(NamedTuple):
    """Text layout and the padded ``(key, value)`` of every block."""

    layout: TextLayout
    kv: tuple[tuple[torch.Tensor, torch.Tensor], ...]


class ActionPlan(NamedTuple):
    """Action layout and the padded ``(key, value)`` prefixes of every block."""

    layout: ActionLayout
    kv: tuple[tuple[torch.Tensor, torch.Tensor], ...]


def text_buckets(max_length: int = DEFAULT_TEXT_MAX_LENGTH) -> tuple[int, ...]:
    """Per-segment text buckets: ``64, 128, ...`` doubling, capped at ``max_length``.

    Args:
        max_length: The text encoder's per-prompt token cap.

    Returns:
        Increasing bucket sizes; the last one is ``max_length``.

    Raises:
        ValueError: ``max_length`` is not positive.
    """
    max_length = int(max_length)
    if max_length < 1:
        raise ValueError("max_length must be positive")
    buckets = []
    size = TEXT_BUCKET_FLOOR
    while size < max_length:
        buckets.append(size)
        size *= 2
    buckets.append(max_length)
    return tuple(buckets)


def text_bucket_layout(
    boundaries: Sequence[int], buckets: Sequence[int], forced: Optional[int] = None
) -> tuple[int, int, bool]:
    """Choose the padded key buffer of one packed text layout.

    Args:
        boundaries: Host text ``cu_seqlens`` (``G + 1`` entries, ``G >= 1``).
        buckets: The model's :func:`text_buckets`.
        forced: Use this per-segment bucket instead of the smallest that fits.

    Returns:
        ``(padded_total, max_seqlen_k, synthetic)``: the padded key count, the
        key length bound passed to the kernel, and whether the real text does
        not fit ``forced`` (warm-up only: the caller then attends a synthetic
        layout). Text outside the configuration (a prompt longer than
        ``max_length``) keeps its exact size and compiles a graph of its own.
    """
    segments = len(boundaries) - 1
    total = int(boundaries[-1])
    longest = max(int(b) - int(a) for a, b in zip(boundaries[:-1], boundaries[1:]))
    cap = int(buckets[-1])
    if forced is not None:
        padded = segments * int(forced)
        bound = min(padded, cap)
        return padded, bound, total > padded or longest > bound
    if longest <= cap:
        for bucket in buckets:
            if segments * bucket >= total:
                return segments * bucket, min(segments * bucket, cap), False
    return total, longest, False


def recompile_budget(
    layouts: int, text_max_length: int = DEFAULT_TEXT_MAX_LENGTH
) -> int:
    """Dynamo recompile limit for ``layouts`` warmed shape x group-size layouts.

    Each layout compiles one block graph per text bucket; the budget doubles
    that and adds a small margin.
    """
    return 2 * max(1, int(layouts)) * len(text_buckets(text_max_length)) + 8


def pad_tokens(tensor: torch.Tensor, total: int) -> torch.Tensor:
    """Zero-pad (or truncate) ``[1, N, D]`` tokens to ``total`` tokens."""
    length = tensor.shape[1]
    if length == total:
        return tensor
    if length > total:
        return tensor[:, :total].contiguous()
    return F.pad(tensor, (0, 0, 0, total - length))


def action_plan(
    blocks: Sequence[Any],
    action_tokens: Optional[torch.Tensor],
    action_kv_cache: Any,
    packed: Any,
    action_layout: Any,
) -> Optional[ActionPlan]:
    """The padded action layout and per-block ``(key, value)`` prefixes of one DiT call.

    Args:
        blocks: The model's blocks (``action_cross_gate``, ``prepare_action_kv``).
        action_tokens: Compact action tokens, or ``None`` with a K/V cache.
        action_kv_cache: Per-block ``(key, value)`` of the compact actions.
        packed: The packed batch (action boundaries, total tokens).
        action_layout: Saros' causal action layout of the packed batch.

    Returns:
        ``None`` without actions; otherwise keys and values gathered into one
        prefix per query group and padded to a bound that depends only on the
        request signature, so action masks change values, never shapes.

    Raises:
        RuntimeError: A block is not configured for action conditioning.
        ValueError: The layout is missing or a K/V tensor has the wrong shape.
    """
    if action_tokens is None and action_kv_cache is None:
        return None
    if any(block.action_cross_gate is None for block in blocks):
        raise RuntimeError(
            "Action context was provided to a DiT block that has not been "
            "configured for dual_v2 action conditioning."
        )
    if action_layout is None:
        raise ValueError("Action attention requires an explicit causal action layout.")
    if action_kv_cache is None:
        action_kv_cache = tuple(
            block.prepare_action_kv(action_tokens) for block in blocks
        )
    groups = int(action_layout.query_cu_seqlens.numel()) - 1
    if packed.action_cu_seqlens is not None:
        bounds = packed._boundaries("action")
        longest = max(b - a for a, b in zip(bounds[:-1], bounds[1:]))
    else:
        longest = int(action_layout.source_total)
    # A key prefix holds at most its sample's actions, or the single dummy key.
    longest = max(int(longest), int(action_layout.max_seqlen), 1)
    total = max(groups * longest, int(action_layout.prefix_total))
    prefix = action_layout.prefix_indices
    if total > prefix.numel():
        # Pad with the dummy key; it is zeroed below and never attended.
        dummy = int(action_layout.total_tokens) - 1
        prefix = torch.cat((prefix, prefix.new_full((total - prefix.numel(),), dummy)))
    not_real = ~action_layout.key_is_real[None, None, :, None]
    gathered = []
    for index in (0, 1):
        stacked = torch.stack([pair[index] for pair in action_kv_cache])
        if stacked.ndim != 4 or tuple(stacked.shape[1:3]) != (
            1,
            action_layout.total_tokens,
        ):
            raise ValueError(
                f"Compact action tensor must be [1,{action_layout.total_tokens},D]."
            )
        gathered.append(
            stacked.masked_fill(not_real, 0.0).index_select(2, prefix).unbind(0)
        )
    layout = ActionLayout(
        action_layout.query_indices,
        action_layout.restore_indices,
        action_layout.query_has_valid,
        action_layout.query_cu_seqlens,
        int(action_layout.max_query_seqlen),
        int(packed.total_tokens),
        action_layout.cu_seqlens,
        int(longest),
        int(total),
    )
    return ActionPlan(layout, tuple(zip(*gathered)))
