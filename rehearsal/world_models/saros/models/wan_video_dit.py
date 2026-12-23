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
#
# This file includes third-party code used under the Apache License,
# Version 2.0 (licenses/LICENSE-Apache-2.0.txt; see THIRD_PARTY_NOTICES.md),
# and keeps their notices:
# Portions derived from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio),
# licensed under the Apache License, Version 2.0.
# This file has been modified from its original version by Cirquar Technologies.

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from einops import rearrange


def packed_seq_params(seq_lens, device=None) -> Tuple[torch.Tensor, int]:
    """Return ``(cu_seqlens, max_seqlen)`` describing one packed batch.

    ``cu_seqlens`` is the int32 prefix-sum layout shared by FlashAttention and
    ``torch.nn.attention.varlen``: entry ``i`` is the index of the first token
    of sequence ``i`` inside the packed sequence, and the last entry is the
    total token count.
    """
    lengths = torch.as_tensor(seq_lens, dtype=torch.long).reshape(-1).cpu()
    if lengths.numel() == 0:
        raise ValueError("A packed batch must contain at least one sequence.")
    if bool(torch.any(lengths <= 0)):
        raise ValueError(
            f"Packed sequence lengths must be positive, got {lengths.tolist()}."
        )
    cu_seqlens = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])
    return cu_seqlens.to(device=device, dtype=torch.int32), int(lengths.max())


def packed_sample_ids(cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Map every token of a packed sequence to the sequence that owns it."""
    boundaries = cu_seqlens.to(dtype=torch.long)
    lengths = boundaries[1:] - boundaries[:-1]
    return torch.repeat_interleave(
        torch.arange(lengths.numel(), device=cu_seqlens.device), lengths
    )


def reference_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
) -> torch.Tensor:
    """Torch reference for CPU and float32 attention. Each sequence is independent.

    Half precision CUDA requests use SGLang's variable-length kernel instead.
    """
    heads, head_dim = query.shape[-2:]
    q, k, v = (
        x.reshape(-1, heads, head_dim).transpose(0, 1) for x in (query, key, value)
    )
    queries, keys = cu_q.tolist(), cu_k.tolist()
    outputs = [
        F.scaled_dot_product_attention(
            q[:, start:end], k[:, keys[i] : keys[i + 1]], v[:, keys[i] : keys[i + 1]]
        )
        for i, (start, end) in enumerate(zip(queries, queries[1:]))
    ]
    return torch.cat(outputs, dim=1).transpose(0, 1).reshape(1, -1, heads * head_dim)


def packed_rope_freqs(freqs, grid_sizes, device=None) -> torch.Tensor:
    """Concatenate per-sample 3D RoPE frequencies into one packed table.

    ``grid_sizes`` holds the ``(F, H, W)`` patch counts of every sample.  The
    result has shape ``[sum(F*H*W), 1, C]``, which broadcasts against packed
    query/key tensors exactly like the dense table does.
    """
    tables = []
    for grid in grid_sizes:
        f, h, w = (int(value) for value in grid)
        if min(f, h, w) < 1:
            raise ValueError(f"RoPE grid sizes must be positive, got {(f, h, w)}.")
        tables.append(
            torch.cat(
                [
                    freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                    freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                    freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
                ],
                dim=-1,
            ).reshape(f * h * w, 1, -1)
        )
    if not tables:
        raise ValueError("packed_rope_freqs needs at least one grid size.")
    packed = torch.cat(tables, dim=0)
    return packed if device is None else packed.to(device)


@dataclass(frozen=True)
class PackedSequence:
    """Token layout of a packed batch, threaded through the DiT blocks.

    A packed batch stores every sample's tokens back to back in a single
    ``[1, T, C]`` tensor.  This descriptor is the only thing the blocks need in
    order to keep the samples from attending to each other; passing ``None``
    instead selects the unchanged dense path.

    ``cu_seqlens`` is sample-level and is used by self-attention. Action
    boundaries here describe the original transition sequences; causal action
    attention uses its own sample/latent boundaries in ``PackedActionLayout``.
    ``view_cu_seqlens`` describes each view's visual tokens;
    paired with ``text_cu_seqlens`` it confines text cross-attention to the
    matching view.  The two sides intentionally have independent totals and
    lengths.  All boundaries live on the accelerator because the attention
    kernels read them there, but token counts and token-to-owner maps are
    needed on the host.
    Deriving them from the device tensor stalls the host on the CUDA queue, and
    a block asks for them several times, so a thirty-layer DiT would drain the
    pipeline hundreds of times per step -- measurably more than packing saves.
    They are therefore derived once and cached on the descriptor, which is
    frozen and shared by every block of one forward pass.
    """

    cu_seqlens: torch.Tensor
    max_seqlen: int
    action_cu_seqlens: Optional[torch.Tensor] = None
    view_cu_seqlens: Optional[torch.Tensor] = None
    max_view_seqlen: Optional[int] = None
    text_cu_seqlens: Optional[torch.Tensor] = None
    max_text_seqlen: Optional[int] = None

    def __post_init__(self):
        object.__setattr__(self, "_host_cache", {})

    def _boundaries(self, key: str) -> List[int]:
        cached = self._host_cache.get(key)
        if cached is None:
            sources = {
                "video": self.cu_seqlens,
                "action": self.action_cu_seqlens,
                "view": self.view_cu_seqlens,
                "text": self.text_cu_seqlens,
            }
            source = sources[key]
            if source is None:
                raise ValueError(f"This packed layout carries no {key} sequences.")
            cached = [int(value) for value in source.detach().cpu().tolist()]
            self._host_cache[key] = cached
        return cached

    @classmethod
    def from_lengths(
        cls,
        seq_lens,
        action_lens=None,
        view_lens=None,
        text_lens=None,
        device=None,
    ) -> "PackedSequence":
        cu_seqlens, max_seqlen = packed_seq_params(seq_lens, device=device)
        action_cu_seqlens = None
        if action_lens is not None:
            action_cu_seqlens, _ = packed_seq_params(action_lens, device=device)
            if action_cu_seqlens.numel() != cu_seqlens.numel():
                raise ValueError(
                    "Video and action packing must describe the same number of "
                    f"samples, got {cu_seqlens.numel() - 1} and "
                    f"{action_cu_seqlens.numel() - 1}."
                )
        view_cu_seqlens = None
        max_view_seqlen = None
        if view_lens is not None:
            view_cu_seqlens, max_view_seqlen = packed_seq_params(
                view_lens, device=device
            )
            if int(torch.as_tensor(view_lens).sum().item()) != int(
                torch.as_tensor(seq_lens).sum().item()
            ):
                raise ValueError(
                    "View token lengths must sum to the packed video token count."
                )
        text_cu_seqlens = None
        max_text_seqlen = None
        if text_lens is not None:
            if view_lens is None:
                raise ValueError("Text packing requires explicit visual view lengths.")
            text_cu_seqlens, max_text_seqlen = packed_seq_params(
                text_lens, device=device
            )
            if text_cu_seqlens.numel() != view_cu_seqlens.numel():
                raise ValueError(
                    "Visual view and text packing must describe the same "
                    f"number of views, got {view_cu_seqlens.numel() - 1} and "
                    f"{text_cu_seqlens.numel() - 1}."
                )
        packed = cls(
            cu_seqlens,
            max_seqlen,
            action_cu_seqlens,
            view_cu_seqlens,
            max_view_seqlen,
            text_cu_seqlens,
            max_text_seqlen,
        )
        # The lengths arrived on the host, so seed the cache from them and the
        # descriptor never has to read its own layout back off the device.
        packed._seed_host_cache(seq_lens, action_lens, view_lens, text_lens)
        return packed

    def _seed_host_cache(
        self, seq_lens, action_lens=None, view_lens=None, text_lens=None
    ):
        for key, lengths in (
            ("video", seq_lens),
            ("action", action_lens),
            ("view", view_lens),
            ("text", text_lens),
        ):
            if lengths is None:
                continue
            values = torch.as_tensor(lengths).reshape(-1).tolist()
            boundaries = [0]
            for length in values:
                boundaries.append(boundaries[-1] + int(length))
            self._host_cache[key] = boundaries

    @property
    def num_samples(self) -> int:
        return int(self.cu_seqlens.numel()) - 1

    @property
    def total_tokens(self) -> int:
        return self._boundaries("video")[-1]

    @property
    def action_total_tokens(self) -> Optional[int]:
        """Packed action token count, or ``None`` when actions are absent."""
        if self.action_cu_seqlens is None:
            return None
        return self._boundaries("action")[-1]

    @property
    def view_total_tokens(self) -> Optional[int]:
        if self.view_cu_seqlens is None:
            return None
        return self._boundaries("view")[-1]

    @property
    def text_total_tokens(self) -> Optional[int]:
        if self.text_cu_seqlens is None:
            return None
        return self._boundaries("text")[-1]

    def sample_ids(self, device=None) -> torch.Tensor:
        """Map every packed video token to the sample that owns it."""
        return self._sample_ids("video", device)

    def action_sample_ids(self, device=None) -> torch.Tensor:
        """Map every packed action token to the sample that owns it."""
        if self.action_cu_seqlens is None:
            raise ValueError("This packed layout carries no action sequences.")
        return self._sample_ids("action", device)

    def view_ids(self, device=None) -> torch.Tensor:
        """Map every packed visual token to the view that owns it."""
        if self.view_cu_seqlens is None:
            raise ValueError("This packed layout carries no view sequences.")
        return self._sample_ids("view", device)

    def text_view_ids(self, device=None) -> torch.Tensor:
        """Map every packed text token to the view it describes."""
        if self.text_cu_seqlens is None:
            raise ValueError("This packed layout carries no text sequences.")
        return self._sample_ids("text", device)

    def _sample_ids(self, key: str, device) -> torch.Tensor:
        cache_key = (key, str(device))
        cached = self._host_cache.get(cache_key)
        if cached is None:
            boundaries = self._boundaries(key)
            lengths = torch.tensor(
                [
                    boundaries[index + 1] - boundaries[index]
                    for index in range(len(boundaries) - 1)
                ],
                dtype=torch.long,
            )
            cached = torch.repeat_interleave(
                torch.arange(lengths.numel(), dtype=torch.long), lengths
            )
            if device is not None:
                cached = cached.to(device)
            self._host_cache[cache_key] = cached
        return cached

    def seq_lens(self) -> torch.Tensor:
        boundaries = self.cu_seqlens.to(dtype=torch.long)
        return boundaries[1:] - boundaries[:-1]

    def to(self, device) -> "PackedSequence":
        moved = PackedSequence(
            self.cu_seqlens.to(device),
            self.max_seqlen,
            None
            if self.action_cu_seqlens is None
            else self.action_cu_seqlens.to(device),
            None if self.view_cu_seqlens is None else self.view_cu_seqlens.to(device),
            self.max_view_seqlen,
            None if self.text_cu_seqlens is None else self.text_cu_seqlens.to(device),
            self.max_text_seqlen,
        )
        # Moving the layout does not change it, so carry the host view across
        # rather than reading it back from the new device.
        for key in ("video", "action", "view", "text"):
            boundaries = self._host_cache.get(key)
            if boundaries is not None:
                moved._host_cache[key] = boundaries
        return moved


@dataclass(frozen=True)
class PackedActionLayout:
    """Forward-local compaction for causal-prefix or full-sample attention."""

    source_total: int
    key_indices: torch.Tensor
    key_is_real: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int
    total_tokens: int
    query_has_valid: torch.Tensor
    query_indices: torch.Tensor
    restore_indices: torch.Tensor
    query_cu_seqlens: torch.Tensor
    max_query_seqlen: int
    prefix_indices: torch.Tensor
    prefix_total: int

    @classmethod
    def from_full_sample_mask(
        cls, sample_lens, action_lens, valid_mask, *, device=None
    ):
        """All joint video/state tokens see their sample's complete action plan."""
        sample_lens = tuple(int(value) for value in sample_lens)
        action_lens = tuple(int(value) for value in action_lens)
        if (
            not sample_lens
            or len(sample_lens) != len(action_lens)
            or min(sample_lens + action_lens) < 1
        ):
            raise ValueError(
                "Full-sample action layout needs matching positive sequence lengths."
            )
        source_total = sum(action_lens)
        if valid_mask is None:
            host_mask = torch.ones(source_total, dtype=torch.bool)
        else:
            if tuple(valid_mask.shape) != (1, source_total):
                raise ValueError(f"Action mask must be [1,{source_total}].")
            host_mask = valid_mask.detach().to(device="cpu", dtype=torch.bool)[0]
        indices = host_mask.nonzero().flatten().tolist()
        compact_ids = {original: compact for compact, original in enumerate(indices)}
        dummy = len(indices)
        indices.append(0)
        prefix_indices, prefix_lens, query_valid = [], [], []
        offset = 0
        for query_length, action_length in zip(sample_lens, action_lens):
            keys = [
                compact_ids[j]
                for j in range(offset, offset + action_length)
                if j in compact_ids
            ]
            query_valid.extend([bool(keys)] * query_length)
            keys = keys or [dummy]
            prefix_indices.extend(keys)
            prefix_lens.append(len(keys))
            offset += action_length
        query_cu, max_query = packed_seq_params(sample_lens, device=device)
        key_cu, max_key = packed_seq_params(prefix_lens, device=device)
        query_order = torch.arange(sum(sample_lens), device=device, dtype=torch.long)
        return cls(
            source_total=source_total,
            key_indices=torch.tensor(indices, device=device, dtype=torch.long),
            key_is_real=torch.tensor(
                [True] * dummy + [False], device=device, dtype=torch.bool
            ),
            cu_seqlens=key_cu,
            max_seqlen=max_key,
            total_tokens=len(indices),
            query_has_valid=torch.tensor(query_valid, device=device, dtype=torch.bool),
            query_indices=query_order,
            restore_indices=query_order,
            query_cu_seqlens=query_cu,
            max_query_seqlen=max_query,
            prefix_indices=torch.tensor(
                prefix_indices, device=device, dtype=torch.long
            ),
            prefix_total=len(prefix_indices),
        )

    @classmethod
    def from_mask(
        cls,
        sample_lens,
        action_lens,
        valid_mask,
        *,
        grid_sizes,
        view_sample_ids,
        latent_lengths,
        device=None,
    ):
        sample_lens = tuple(int(x) for x in sample_lens)
        action_lens = tuple(int(x) for x in action_lens)
        latent_lengths = tuple(int(x) for x in latent_lengths)
        if not sample_lens or not (
            len(sample_lens) == len(action_lens) == len(latent_lengths)
        ):
            raise ValueError(
                "Causal action layout needs matching non-empty sample lengths."
            )
        if min(sample_lens + action_lens) < 1 or any(
            actions != 4 * (latents - 1)
            for actions, latents in zip(action_lens, latent_lengths)
        ):
            raise ValueError("Causal actions must have length 4 * (L - 1).")
        if len(grid_sizes) != len(view_sample_ids):
            raise ValueError("Causal layout needs one sample owner per view grid.")
        source_total = sum(action_lens)
        if valid_mask is None:
            host_mask = torch.ones(source_total, dtype=torch.bool)
        else:
            if tuple(valid_mask.shape) != (1, source_total):
                raise ValueError(f"Action mask must be [1,{source_total}].")
            # At most one device read, outside checkpointed blocks.
            host_mask = valid_mask.detach().to(device="cpu", dtype=torch.bool)[0]

        # Project valid actions once. One shared dummy keeps empty prefixes in
        # the same varlen call, including when every action is invalid.
        indices = host_mask.nonzero().flatten().tolist()
        compact_ids = {original: compact for compact, original in enumerate(indices)}
        dummy = len(indices)
        indices.append(0)
        real = [True] * dummy + [False]
        groups = [[[] for _ in range(length)] for length in latent_lengths]
        observed_lens = [0] * len(sample_lens)
        offset = 0
        previous_owner = -1
        for grid, owner in zip(grid_sizes, view_sample_ids):
            owner = int(owner)
            f, h, w = (int(x) for x in grid)
            if not 0 <= owner < len(sample_lens) or owner < previous_owner:
                raise ValueError("Causal views must be in sample-major order.")
            if f != latent_lengths[owner] or min(f, h, w) < 1:
                raise ValueError("Causal view grid disagrees with latent lengths.")
            for latent in range(f):
                start = offset + latent * h * w
                groups[owner][latent].extend(range(start, start + h * w))
            offset += f * h * w
            observed_lens[owner] += f * h * w
            previous_owner = owner
        if tuple(observed_lens) != sample_lens:
            raise ValueError("Causal view grids disagree with sample token lengths.")

        query_indices, prefix_indices, query_lens, prefix_lens = [], [], [], []
        query_valid = torch.zeros(sum(sample_lens), dtype=torch.bool)
        action_offset = 0
        for sample, temporal_groups in enumerate(groups):
            for latent, queries in enumerate(temporal_groups):
                # Filter original transition slots, never compacted positions.
                prefix = [
                    compact_ids[j]
                    for j in range(action_offset, action_offset + 4 * latent)
                    if j in compact_ids
                ]
                if prefix:
                    query_valid[queries] = True
                else:
                    prefix = [dummy]
                query_indices.extend(queries)
                prefix_indices.extend(prefix)
                query_lens.append(len(queries))
                prefix_lens.append(len(prefix))
            action_offset += action_lens[sample]
        query_order = torch.tensor(query_indices, dtype=torch.long)
        restore_order = torch.empty_like(query_order)
        restore_order[query_order] = torch.arange(query_order.numel())
        query_cu, max_query = packed_seq_params(query_lens, device=device)
        key_cu, max_key = packed_seq_params(prefix_lens, device=device)
        return cls(
            source_total=source_total,
            key_indices=torch.tensor(indices, dtype=torch.long, device=device),
            key_is_real=torch.tensor(real, dtype=torch.bool, device=device),
            cu_seqlens=key_cu,
            max_seqlen=max_key,
            total_tokens=len(indices),
            query_has_valid=query_valid.to(device=device),
            query_indices=query_order.to(device=device),
            restore_indices=restore_order.to(device=device),
            query_cu_seqlens=query_cu,
            max_query_seqlen=max_query,
            prefix_indices=torch.tensor(
                prefix_indices, dtype=torch.long, device=device
            ),
            prefix_total=len(prefix_indices),
        )

    def compact(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim != 3 or tensor.shape[:2] != (1, self.source_total):
            raise ValueError(
                f"Uncompacted action tensor must be [1,{self.source_total},D]."
            )
        return self.mask_dummy(tensor.index_select(1, self.key_indices))

    def mask_dummy(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim != 3 or tensor.shape[:2] != (1, self.total_tokens):
            raise ValueError(
                f"Compact action tensor must be [1,{self.total_tokens},D]."
            )
        return tensor.masked_fill(~self.key_is_real[None, :, None], 0.0)


@dataclass(frozen=True)
class PackedModulationLayout:
    """Map tokens to compact sample/latent rows without a [Q,6,D] expansion."""

    token_latent_ids: torch.Tensor
    latent_lengths: Tuple[int, ...]
    total_latents: int
    total_tokens: int

    @classmethod
    def from_grids(cls, grid_sizes, view_sample_ids, latent_lengths, *, device=None):
        latent_lengths = tuple(int(length) for length in latent_lengths)
        if not latent_lengths or min(latent_lengths) < 1:
            raise ValueError("Compact modulation needs positive latent lengths.")
        if len(grid_sizes) != len(view_sample_ids):
            raise ValueError("Compact modulation needs one owner per view grid.")
        offsets = [0]
        for length in latent_lengths:
            offsets.append(offsets[-1] + length)
        ids = []
        for grid, sample_index in zip(grid_sizes, view_sample_ids):
            frames, height, width = (int(value) for value in grid)
            if not 0 <= sample_index < len(latent_lengths):
                raise ValueError("Compact modulation view owner is outside the batch.")
            if frames != latent_lengths[sample_index] or min(height, width) < 1:
                raise ValueError(
                    "Compact modulation grid disagrees with latent lengths."
                )
            ids.append(
                torch.arange(
                    offsets[sample_index], offsets[sample_index + 1], dtype=torch.long
                ).repeat_interleave(height * width)
            )
        if not ids:
            raise ValueError("Compact modulation needs at least one view grid.")
        token_ids = torch.cat(ids).to(device=device)
        return cls(token_ids, latent_lengths, offsets[-1], token_ids.numel())

    def gather(self, component: torch.Tensor) -> torch.Tensor:
        if component.ndim != 2 or component.shape[0] != self.total_latents:
            raise ValueError(
                f"Compact modulation components must be [sum(L),D], got {tuple(component.shape)}."
            )
        return component.index_select(0, self.token_latent_ids).unsqueeze(0)


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(
        position.type(torch.float64),
        torch.pow(
            10000,
            -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(
                dim // 2
            ),
        ),
    )
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    # 1d rope precompute
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


class WanModel(torch.nn.Module):
    _repeated_blocks = ["DiTBlock"]

    def prepare_action_condition(
        self,
        actions: torch.Tensor,
        action_valid_mask: Optional[torch.Tensor],
        embodiment_id: torch.Tensor,
        action_timestamps: Optional[torch.Tensor],
        latent_length: int,
        fps: Optional[Union[float, torch.Tensor]] = None,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build shared action tokens and one delta per temporal latent.

        The returned latent delta already includes the zero-initialized
        modulation gate. Applying it inside the conditioner's hooked forward
        keeps optimizer CPU-offload device transitions correct.
        """
        if self.action_conditioner is None:
            raise RuntimeError(
                "Action conditioning is disabled. Call configure_action_conditioner(config) first."
            )
        target_device = (
            next(self.patch_embedding.parameters()).device if device is None else device
        )
        actions = torch.as_tensor(actions, device=target_device)
        if dtype is not None:
            actions = actions.to(dtype=dtype)
        action_tokens, latent_delta = self.action_conditioner(
            actions=actions,
            action_valid_mask=action_valid_mask,
            embodiment_id=embodiment_id,
            action_timestamps=action_timestamps,
            latent_length=latent_length,
            fps=fps,
            apply_modulation_gate=True,
        )
        if dtype is not None:
            action_tokens = action_tokens.to(dtype=dtype)
            latent_delta = latent_delta.to(dtype=dtype)
        return action_tokens, latent_delta

    def fuse_action_time_embedding(
        self,
        time_embedding: torch.Tensor,
        latent_delta: torch.Tensor,
    ) -> torch.Tensor:
        """Add gated per-latent action features without spatial materialization.

        ``time_embedding`` may be ``[B, L, H]`` or flattened
        ``[B, L*S, H]``.  In the latter case each delta is broadcast across its
        spatial tokens; no ``repeat`` allocation is used.
        """
        if self.action_conditioner is None:
            raise RuntimeError("Action conditioning is disabled.")
        squeeze_batch = False
        if time_embedding.ndim == 2:
            time_embedding = time_embedding.unsqueeze(0)
            squeeze_batch = True
        if time_embedding.ndim != 3:
            raise ValueError(
                f"time_embedding must have shape [B, N, H], got {tuple(time_embedding.shape)}."
            )
        if latent_delta.ndim != 3:
            raise ValueError(
                f"latent_delta must be [B, L, H], got {tuple(latent_delta.shape)}."
            )
        if (
            time_embedding.shape[0] != latent_delta.shape[0]
            or time_embedding.shape[-1] != latent_delta.shape[-1]
        ):
            raise ValueError(
                "time_embedding and latent_delta batch/hidden dimensions differ: "
                f"{tuple(time_embedding.shape)} vs {tuple(latent_delta.shape)}."
            )
        latent_length = latent_delta.shape[1]
        if time_embedding.shape[1] % latent_length:
            raise ValueError(
                "time token count must be divisible by latent length, got "
                f"N={time_embedding.shape[1]}, L={latent_length}."
            )
        spatial_tokens = time_embedding.shape[1] // latent_length
        fused = time_embedding.unflatten(1, (latent_length, spatial_tokens))
        fused = fused + latent_delta.unsqueeze(2)
        fused = fused.flatten(1, 2)
        return fused.squeeze(0) if squeeze_batch else fused

    def prepare_action_kv_cache(
        self, action_tokens: torch.Tensor
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
        """Precompute per-layer action K/V once for an inference chunk."""
        if self.action_conditioner is None:
            raise RuntimeError("Action conditioning is disabled.")
        return tuple(block.prepare_action_kv(action_tokens) for block in self.blocks)

    def build_temporal_timestep(
        self,
        timestep: torch.Tensor,
        *,
        batch_size: int,
        latent_length: int,
        condition_latent_length: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Build the shared clean-prefix/noisy-future timestep contract."""
        condition_latent_length = int(condition_latent_length)
        latent_length = int(latent_length)
        if not 1 <= condition_latent_length < latent_length:
            raise ValueError(
                "condition_latent_length must leave future latent tokens, got "
                f"{condition_latent_length} of {latent_length}."
            )
        timestep = torch.as_tensor(timestep, dtype=dtype, device=device)
        if timestep.ndim == 2:
            if tuple(timestep.shape) != (int(batch_size), latent_length):
                raise ValueError(
                    f"Temporal timestep must have shape [B,L], got {tuple(timestep.shape)}."
                )
            if torch.count_nonzero(timestep[:, :condition_latent_length]).item() != 0:
                raise ValueError("condition latent timesteps must be exactly zero.")
            return timestep
        if timestep.ndim == 0 or timestep.numel() == 1:
            timestep = timestep.reshape(1).expand(int(batch_size))
        if timestep.ndim != 1 or timestep.shape[0] != int(batch_size):
            raise ValueError(
                f"Future timestep must be scalar, [1], or [B], got {tuple(timestep.shape)}."
            )
        latent_ids = torch.arange(latent_length, device=device).unsqueeze(0)
        return torch.where(
            latent_ids < condition_latent_length,
            torch.zeros((int(batch_size), 1), dtype=dtype, device=device),
            timestep.unsqueeze(1),
        )

    def _pad_spatial_for_patch_grid(self, x: torch.Tensor):
        """Right/bottom-pad latent space to the DiT's spatial patch grid.

        Wan's VAE only requires pixels to be divisible by its 16x spatial
        factor. Padding here keeps an odd final latent row/column instead of
        letting the strided patch convolution silently drop it.
        """

        height, width = (int(value) for value in x.shape[-2:])
        patch_height, patch_width = (int(value) for value in self.patch_size[-2:])
        pad_height = (-height) % patch_height
        pad_width = (-width) % patch_width
        if pad_height or pad_width:
            x = F.pad(x, (0, pad_width, 0, pad_height))
        return x, (height, width)

    def unpatchify(
        self,
        x: torch.Tensor,
        grid_size: torch.Tensor,
        output_spatial_shape: Optional[Tuple[int, int]] = None,
    ):
        output = rearrange(
            x,
            "b (f h w) (x y z c) -> b c (f x) (h y) (w z)",
            f=grid_size[0],
            h=grid_size[1],
            w=grid_size[2],
            x=self.patch_size[0],
            y=self.patch_size[1],
            z=self.patch_size[2],
        )
        if output_spatial_shape is not None:
            height, width = (int(value) for value in output_spatial_shape)
            output = output[..., :height, :width]
        return output

    @staticmethod
    def _packed_per_sample(value, num_samples: int, name: str):
        """Broadcast a scalar, or validate a per-sample sequence, to length B."""
        if value is None:
            return [None] * num_samples
        if isinstance(value, torch.Tensor):
            if value.ndim == 0:
                return [value] * num_samples
            values = list(value.unbind(0))
        elif isinstance(value, (list, tuple)):
            values = list(value)
        else:
            return [value] * num_samples
        if len(values) != num_samples:
            raise ValueError(
                f"{name} must provide one entry per packed sample, got "
                f"{len(values)} for {num_samples} samples."
            )
        return values

    def _packed_patchify(self, samples):
        """Patchify explicit views without joining images.

        Grouping matters beyond kernel-launch overhead: under ZeRO-3 every call
        re-gathers the sharded patch-embedding weight, so a per-sample loop
        would pay that cost B times.  Explicit samples have shape
        ``[V, C, F, H, W]`` and are flattened in sample/view order before
        grouping; every view is padded and convolved independently.
        """
        ranks = {getattr(sample, "ndim", None) for sample in samples}
        if ranks != {5}:
            shapes = [tuple(getattr(sample, "shape", ())) for sample in samples]
            raise ValueError(
                f"Packed Wan inputs must be [V,C,F,H,W] explicit-view tensors, got {shapes}."
            )
        view_counts = []
        view_sample_ids = []
        views = []
        for sample_index, sample in enumerate(samples):
            sample_views = list(sample.unbind(0))
            if not sample_views:
                raise ValueError(
                    f"Explicit-view sample {sample_index} must contain a view."
                )
            view_counts.append(len(sample_views))
            views.extend(sample_views)
            view_sample_ids.extend([sample_index] * len(sample_views))

        groups: Dict[Tuple[int, ...], list] = {}
        padded_views = [None] * len(views)
        spatial_shapes = [None] * len(views)
        for index, view in enumerate(views):
            padded, spatial_shape = self._pad_spatial_for_patch_grid(view)
            padded_views[index] = padded
            spatial_shapes[index] = spatial_shape
            groups.setdefault(tuple(padded.shape), []).append(index)
        tokens = [None] * len(views)
        grid_sizes = [None] * len(views)
        for indices in groups.values():
            embedded = self.patchify(torch.stack([padded_views[i] for i in indices]))
            f, h, w = (int(value) for value in embedded.shape[2:])
            flat = rearrange(embedded, "b c f h w -> b (f h w) c").contiguous()
            for slot, index in enumerate(indices):
                tokens[index] = flat[slot : slot + 1]
                grid_sizes[index] = (f, h, w)
        return (
            tokens,
            grid_sizes,
            spatial_shapes,
            view_counts,
            view_sample_ids,
        )

    def _packed_text_context(
        self, context, view_counts, *, dtype: torch.dtype, device: torch.device
    ):
        """Embed and pack one variable-length prompt for every visual view.

        The dense form is ``[B,V,T,D]``. Ragged input is an outer sample list
        whose entries are ``[V,T,D]`` tensors or sequences of exactly ``V``
        tensors shaped ``[T_v,D]``. A clip-level prompt is never broadcast:
        camera metadata is part of every v3 text condition.
        """
        if context is None:
            return None, None
        num_samples = len(view_counts)
        if isinstance(context, torch.Tensor):
            if context.ndim == 4:
                if context.shape[0] != num_samples:
                    raise ValueError(
                        "Packed context must provide one entry per packed "
                        f"sample, got {context.shape[0]} for {num_samples}."
                    )
                per_sample = list(context.unbind(0))
            else:
                raise ValueError(
                    "Packed context must be [B,V,T,D] or a per-sample "
                    "ragged sequence with one prompt per view."
                )
        elif isinstance(context, (list, tuple)):
            per_sample = list(context)
            if len(per_sample) != num_samples:
                raise ValueError(
                    "context must provide one entry per packed sample, got "
                    f"{len(per_sample)} for {num_samples} samples."
                )
        else:
            raise ValueError("Packed context must be a tensor or sequence.")

        raw_views = []
        for sample_index, (sample_context, view_count) in enumerate(
            zip(per_sample, view_counts)
        ):
            if isinstance(sample_context, torch.Tensor):
                if sample_context.ndim == 3:
                    if sample_context.shape[0] != view_count:
                        raise ValueError(
                            f"Context sample {sample_index} has "
                            f"{sample_context.shape[0]} views, expected "
                            f"{view_count}."
                        )
                    sample_views = list(sample_context.unbind(0))
                else:
                    raise ValueError(
                        "Each packed context entry must be [V,T,D] or a "
                        "sequence of V tensors shaped [T_v,D]."
                    )
            elif isinstance(sample_context, (list, tuple)):
                sample_views = list(sample_context)
                if len(sample_views) != view_count:
                    raise ValueError(
                        f"Context sample {sample_index} has {len(sample_views)} "
                        f"views, expected {view_count}."
                    )
            else:
                raise ValueError(
                    f"Context sample {sample_index} must be a tensor or sequence."
                )
            for view_index, value in enumerate(sample_views):
                tensor = torch.as_tensor(value, device=device, dtype=dtype)
                if tensor.ndim == 3 and tensor.shape[0] == 1:
                    tensor = tensor[0]
                if tensor.ndim != 2 or tensor.shape[-1] != self.text_dim:
                    raise ValueError(
                        "Each view context must have shape [T, text_dim], got "
                        f"{tuple(tensor.shape)} for sample {sample_index}, "
                        f"view {view_index}."
                    )
                if tensor.shape[0] == 0:
                    raise ValueError("Each view context must contain a text token.")
                raw_views.append(tensor)
        text_lens = [int(value.shape[0]) for value in raw_views]
        embedded = self.text_embedding(torch.cat(raw_views, dim=0)).unsqueeze(0)
        return embedded, text_lens

    def _packed_view_embeddings(
        self, value, view_counts, *, dtype: torch.dtype, device: torch.device
    ):
        """Normalize optional model-width embeddings to flattened view order."""
        if value is None:
            return None
        num_samples = len(view_counts)
        if isinstance(value, torch.Tensor):
            if value.ndim != 3 or value.shape[0] != num_samples:
                raise ValueError(
                    "view_embeddings must be [B,V,H] or a per-sample sequence of [V,H] tensors."
                )
            per_sample = list(value.unbind(0))
        elif isinstance(value, (list, tuple)):
            per_sample = list(value)
            if len(per_sample) != num_samples:
                raise ValueError(
                    "view_embeddings must provide one entry per packed sample."
                )
        else:
            raise ValueError("view_embeddings must be a tensor or sequence.")
        flattened = []
        for sample_index, (sample_value, view_count) in enumerate(
            zip(per_sample, view_counts)
        ):
            tensor = torch.as_tensor(sample_value, device=device, dtype=dtype)
            if tuple(tensor.shape) != (view_count, self.dim):
                raise ValueError(
                    f"view_embeddings sample {sample_index} must have shape "
                    f"[{view_count},{self.dim}], got {tuple(tensor.shape)}."
                )
            flattened.extend(tensor.unbind(0))
        return flattened

    def _packed_time_tokens(
        self,
        timestep,
        grid_sizes,
        view_sample_ids,
        num_samples,
        condition_latent_lengths,
        action_conditioned: bool,
        dtype,
        device,
    ):
        """Build compact time rows with one parameterized call for the batch.

        All views in a sample share its temporal timestep.  Embedding each view
        in a Python loop is also invalid under ZeRO-3: auxiliary-view dropout
        can give ranks different view counts, hence different parameter-gather
        collective sequences.  Embed each sample once, then broadcast its
        result over that sample's views and spatial positions only when a
        block consumes one modulation component. Projection stays compact.
        """
        timesteps = self._packed_per_sample(timestep, num_samples, "timestep")
        sample_latent_lengths = [None] * num_samples
        for grid, sample_index in zip(grid_sizes, view_sample_ids):
            latent_length = int(grid[0])
            previous = sample_latent_lengths[sample_index]
            if previous is not None and previous != latent_length:
                raise ValueError(
                    "All views in a packed sample must share one temporal "
                    f"latent length; sample {sample_index} has {previous} and "
                    f"{latent_length}."
                )
            sample_latent_lengths[sample_index] = latent_length

        per_sample_timesteps = []
        for sample_index, latent_length in enumerate(sample_latent_lengths):
            if latent_length is None:
                raise ValueError(f"Packed sample {sample_index} has no surviving view.")
            sample_timestep = timesteps[sample_index]
            if action_conditioned:
                sample_timestep = torch.as_tensor(
                    sample_timestep, dtype=dtype, device=device
                )
                if (
                    sample_timestep.ndim == 1
                    and sample_timestep.numel() == latent_length
                ):
                    sample_timestep = sample_timestep.unsqueeze(0)
                per_latent = self.build_temporal_timestep(
                    sample_timestep,
                    batch_size=1,
                    latent_length=latent_length,
                    condition_latent_length=condition_latent_lengths[sample_index],
                    dtype=dtype,
                    device=device,
                )
            else:
                per_latent = torch.as_tensor(
                    sample_timestep, dtype=dtype, device=device
                ).reshape(-1)
                if per_latent.numel() == 1:
                    per_latent = per_latent.expand(latent_length).reshape(1, -1)
                elif per_latent.numel() == latent_length:
                    per_latent = per_latent.reshape(1, -1)
                else:
                    raise ValueError(
                        "Packed timestep entries must be scalar or [L], got "
                        f"{per_latent.numel()} values for L={latent_length}."
                    )
            per_sample_timesteps.append(per_latent.reshape(-1))

        embedded_batch = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, torch.cat(per_sample_timesteps)).to(
                dtype
            )
        )
        sample_embeddings = [
            value.reshape(1, latent_length, self.dim)
            for value, latent_length in zip(
                embedded_batch.split(sample_latent_lengths),
                sample_latent_lengths,
            )
        ]

        return sample_embeddings

    def _packed_action_condition(
        self,
        actions,
        action_valid_mask,
        embodiment_id,
        action_timestamps,
        latent_lengths,
        fps,
        dtype,
        device,
    ):
        """Run the action conditioner grouped by latent length.

        ``SarosActionConditioner`` is defined on a single latent length: it
        requires ``4 * (L - 1)`` transitions and folds them into ``L - 1``
        groups.  Samples are therefore batched by ``L`` and reassembled in the
        caller's order.
        """
        num_samples = len(latent_lengths)
        masks = self._packed_per_sample(
            action_valid_mask, num_samples, "action_valid_mask"
        )
        embodiment_ids = self._packed_per_sample(
            embodiment_id, num_samples, "embodiment_id"
        )
        timestamps = self._packed_per_sample(
            action_timestamps, num_samples, "action_timestamps"
        )
        fps_values = self._packed_per_sample(fps, num_samples, "fps")

        max_action_dim = int(self.action_conditioner.config.max_action_dim)
        prepared = []
        for index, sample_actions in enumerate(actions):
            tensor = torch.as_tensor(sample_actions, device=device)
            if tensor.ndim == 3 and tensor.shape[0] == 1:
                tensor = tensor[0]
            if tensor.ndim != 2:
                raise ValueError(
                    "Each packed action tensor must have shape [T, D], got "
                    f"{tuple(tensor.shape)} at index {index}."
                )
            action_dim = int(tensor.shape[-1])
            if not 1 <= action_dim <= max_action_dim:
                raise ValueError(
                    f"Packed action dimension must be in [1, {max_action_dim}], "
                    f"got {action_dim} at index {index}."
                )
            if action_dim < max_action_dim:
                tensor = F.pad(tensor, (0, max_action_dim - action_dim))
            prepared.append(tensor)

        # Request preparation already emits max_action_dim, but padding here
        # keeps the public packed API safe too.  The number of parameterized
        # conditioner calls now depends only on synchronized temporal buckets,
        # never on rank-local embodiment/action dimensions.
        groups: Dict[int, list] = {}
        for index in range(num_samples):
            groups.setdefault(int(latent_lengths[index]), []).append(index)

        action_tokens = [None] * num_samples
        latent_deltas = [None] * num_samples
        for latent_length, indices in groups.items():
            group_actions = torch.stack([prepared[i] for i in indices])
            group_masks = (
                None
                if any(masks[i] is None for i in indices)
                else torch.stack(
                    [
                        torch.as_tensor(masks[i], device=device).reshape(-1)
                        for i in indices
                    ]
                )
            )
            group_timestamps = (
                None
                if any(timestamps[i] is None for i in indices)
                else torch.stack(
                    [
                        torch.as_tensor(
                            timestamps[i], device=device, dtype=torch.float32
                        ).reshape(-1)
                        for i in indices
                    ]
                )
            )
            group_fps = (
                None
                if any(fps_values[i] is None for i in indices)
                else torch.as_tensor(
                    [float(fps_values[i]) for i in indices],
                    device=device,
                    dtype=torch.float32,
                )
            )
            group_embodiment = torch.as_tensor(
                [int(embodiment_ids[i]) for i in indices],
                device=device,
                dtype=torch.long,
            )
            tokens, delta = self.prepare_action_condition(
                actions=group_actions,
                action_valid_mask=group_masks,
                embodiment_id=group_embodiment,
                action_timestamps=group_timestamps,
                latent_length=latent_length,
                fps=group_fps,
                dtype=dtype,
                device=device,
            )
            for slot, index in enumerate(indices):
                action_tokens[index] = tokens[slot : slot + 1]
                latent_deltas[index] = delta[slot : slot + 1]
        return action_tokens, latent_deltas

    def _packed_action_kv_cache(self, cache, *, num_samples: int, action_lens):
        """Convert a dense ``[B,A,H]`` inference cache to packed token order.

        Public inference prepares action K/V once before the denoising loop.
        A dense explicit-view input still enters the packed visual path, so a
        multi-sample cache must lose its batch axis in exactly the same
        sample-major order as ``action_tokens``.
        """
        if cache is None:
            return None
        if not action_lens:
            raise ValueError(
                "action_kv_cache requires actions in a packed Wan forward."
            )
        total = sum(action_lens)
        packed_cache = []
        for block_index, entry in enumerate(cache):
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError(
                    "Each action_kv_cache entry must be a (key, value) pair."
                )
            pair = []
            for name, tensor in zip(("key", "value"), entry):
                if tensor.ndim != 3:
                    raise ValueError(
                        f"Cached action {name} at block {block_index} must be "
                        f"[B,A,H] or [1,sum(A),H], got {tuple(tensor.shape)}."
                    )
                if tensor.shape[0] == 1 and tensor.shape[1] == total:
                    packed_tensor = tensor
                elif tensor.shape[0] == num_samples and all(
                    length <= tensor.shape[1] for length in action_lens
                ):
                    packed_tensor = torch.cat(
                        [
                            tensor[index : index + 1, :length]
                            for index, length in enumerate(action_lens)
                        ],
                        dim=1,
                    )
                else:
                    raise ValueError(
                        f"Cached action {name} at block {block_index} cannot "
                        f"represent {action_lens}; got {tuple(tensor.shape)}."
                    )
                pair.append(packed_tensor)
            packed_cache.append(tuple(pair))
        return tuple(packed_cache)

    def _packed_unpatchify(self, x, grid_sizes, spatial_shapes, view_counts):
        view_outputs = []
        offset = 0
        for grid, spatial_shape in zip(grid_sizes, spatial_shapes):
            length = grid[0] * grid[1] * grid[2]
            view_outputs.append(
                self.unpatchify(
                    x[:, offset : offset + length],
                    grid,
                    output_spatial_shape=spatial_shape,
                )[0]
            )
            offset += length
        if offset != x.shape[1]:
            raise RuntimeError(
                f"Packed head produced {x.shape[1]} tokens for {offset} grid tokens."
            )
        outputs = []
        offset = 0
        for view_count in view_counts:
            sample_views = view_outputs[offset : offset + view_count]
            outputs.append(torch.stack(sample_views, dim=0))
            offset += view_count
        return outputs

    def _joint_state_inputs(
        self, kwargs, latent_lengths, condition_lengths, *, dtype, device
    ):
        """Validate/flatten state inputs once, not once per camera or DiT block."""
        if self.state_conditioner is None:
            raise RuntimeError(
                "Joint state prediction requires configure_state_conditioner()."
            )
        count = len(latent_lengths)
        values = self._packed_per_sample(kwargs["states"], count, "states")
        masks = self._packed_per_sample(
            kwargs.get("state_valid_mask"), count, "state_valid_mask"
        )
        embodiments = self._packed_per_sample(
            kwargs.get("embodiment_id"), count, "embodiment_id"
        )
        times = self._packed_per_sample(
            kwargs.get("state_timestamps"), count, "state_timestamps"
        )
        prefixes = self._packed_per_sample(
            kwargs.get("condition_state_length"), count, "condition_state_length"
        )
        rates = self._packed_per_sample(kwargs.get("fps"), count, "fps")
        timestep = self._packed_per_sample(
            kwargs["state_timestep"], count, "state_timestep"
        )
        state_dim = self.state_conditioner.config.max_state_dim
        prepared, valid, ids, timestamps, noise_times, lengths = [], [], [], [], [], []
        for index, latent_length in enumerate(latent_lengths):
            length = 4 * (latent_length - 1) + 1
            prefix = 4 * (condition_lengths[index] - 1) + 1
            if prefixes[index] is not None and int(prefixes[index]) != prefix:
                raise ValueError(
                    "condition_state_length must match the full-rate visual condition prefix."
                )
            state = torch.as_tensor(values[index], device=device, dtype=dtype)
            if state.ndim == 3 and state.shape[0] == 1:
                state = state[0]
            if tuple(state.shape) != (length, state_dim):
                raise ValueError(
                    f"State sample {index} must be [{length},{state_dim}], got {tuple(state.shape)}."
                )
            mask = (
                torch.ones_like(state, dtype=torch.bool)
                if masks[index] is None
                else torch.as_tensor(masks[index], device=device, dtype=torch.bool)
            )
            if mask.ndim == 3 and mask.shape[0] == 1:
                mask = mask[0]
            if mask.shape != state.shape:
                raise ValueError(
                    "state_valid_mask must provide one boolean per state field and frame."
                )
            if embodiments[index] is None:
                raise ValueError(
                    "embodiment_id is required for joint state prediction."
                )
            embodiment = int(embodiments[index])
            if not 0 <= embodiment < self.state_conditioner.config.max_embodiments:
                raise ValueError(
                    "embodiment_id is outside the configured embodiment capacity."
                )
            if times[index] is None:
                rate = 1.0 if rates[index] is None else float(rates[index])
                if not math.isfinite(rate) or rate <= 0:
                    raise ValueError("State frame rate must be finite and positive.")
                time = torch.arange(length, device=device, dtype=torch.float32) / rate
            else:
                time = torch.as_tensor(
                    times[index], device=device, dtype=torch.float32
                ).reshape(-1)
                if time.shape != (length,) or not bool(torch.isfinite(time).all()):
                    raise ValueError("State timestamps must contain F finite values.")
                if length > 1 and not bool((time[1:] > time[:-1]).all()):
                    raise ValueError("State timestamps must increase strictly.")
            if not bool(torch.isfinite(state.masked_fill(~mask, 0)).all()):
                raise ValueError("Valid state fields must be finite.")
            tau = torch.as_tensor(timestep[index], device=device, dtype=dtype).reshape(
                -1
            )
            if tau.numel() == 1:
                tau = tau.expand(length)
            elif tau.numel() != length:
                raise ValueError(
                    "state_timestep must be scalar per sample or full-rate [F]."
                )
            tau = torch.where(torch.arange(length, device=device) < prefix, 0, tau)
            prepared.append(state)
            valid.append(mask)
            ids.append(
                torch.full((length,), embodiment, device=device, dtype=torch.long)
            )
            timestamps.append(time)
            noise_times.append(tau)
            lengths.append(length)
        # All ranks execute the same parameterized modules regardless of their
        # local view counts, missing fields, or mixture of embodiments.
        embedded = self.state_conditioner(
            torch.cat(prepared), torch.cat(valid), torch.cat(ids), torch.cat(timestamps)
        )
        time_embeddings = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, torch.cat(noise_times)).to(dtype)
        )
        return (
            list(embedded.split(lengths)),
            list(time_embeddings.split(lengths)),
            valid,
            lengths,
        )

    def _joint_text_context(
        self, context, state_context, view_counts, *, dtype, device
    ):
        """Route each camera prompt to its video, and each task prompt to state.

        The existing cross-attention boundary descriptor describes generic
        query groups here: V camera groups plus one state group per sample.
        State is never assigned a camera ID or duplicated once per camera.
        An absent individual modality context uses a single explicit null
        embedding; when both modalities omit text, text attention is disabled.
        """
        if context is None and state_context is None:
            return None, None
        count = len(view_counts)
        visual = self._packed_per_sample(context, count, "context")
        state = self._packed_per_sample(state_context, count, "state_context")
        groups = []
        for sample, (video_text, state_text, views) in enumerate(
            zip(visual, state, view_counts)
        ):
            null = torch.zeros(1, self.text_dim, device=device, dtype=dtype)
            if video_text is None:
                video_groups = [null] * views
            elif isinstance(video_text, torch.Tensor) and video_text.ndim == 3:
                video_groups = list(video_text.unbind(0))
            elif isinstance(video_text, (list, tuple)):
                video_groups = list(video_text)
            else:
                raise ValueError(
                    "Joint visual text must retain one context sequence per view."
                )
            if len(video_groups) != views:
                raise ValueError(
                    f"Joint text sample {sample} has an incorrect view count."
                )
            groups.append(video_groups + [null if state_text is None else state_text])
        return self._packed_text_context(
            groups, [views + 1 for views in view_counts], dtype=dtype, device=device
        )

    def _forward_joint_packed(
        self,
        x,
        timestep,
        context,
        **kwargs,
    ):
        """Joint bidirectional video/state denoising with full action plans.

        Within each packed sample: [view0 video, ..., viewN video, F states].
        All modalities share every pretrained self-attention/FFN block. Only
        numeric input/output projections differ. State has one token per raw
        frame, while visual tokens retain Wan's four-frame VAE compression.
        """
        if any(
            kwargs.get(name) is not None
            for name in ("clip_feature", "y", "control_camera_latents_input")
        ):
            raise ValueError(
                "Joint packed Wan does not support image-input/control adapters."
            )
        dense = isinstance(x, torch.Tensor)
        samples = list(x.unbind(0)) if dense else list(x)
        if not samples:
            raise ValueError("Joint packed Wan requires at least one sample.")
        tokens, grids, spatial_shapes, view_counts, view_owners = self._packed_patchify(
            samples
        )
        dtype, device = tokens[0].dtype, tokens[0].device
        count = len(samples)
        latent_lengths = [int(sample.shape[2]) for sample in samples]
        condition_lengths = self._packed_condition_latent_lengths(
            kwargs, count, latent_lengths
        )
        view_embeddings = self._packed_view_embeddings(
            kwargs.get("view_embeddings"), view_counts, dtype=dtype, device=device
        )
        if view_embeddings is not None:
            tokens = [
                value + embedding.reshape(1, 1, self.dim)
                for value, embedding in zip(tokens, view_embeddings)
            ]
        video_times = self._packed_time_tokens(
            timestep, grids, view_owners, count, condition_lengths, True, dtype, device
        )
        state_tokens, state_times, state_masks, state_lengths = (
            self._joint_state_inputs(
                {
                    **kwargs,
                    "state_timestep": timestep
                    if kwargs.get("state_timestep") is None
                    else kwargs["state_timestep"],
                },
                latent_lengths,
                condition_lengths,
                dtype=dtype,
                device=device,
            )
        )
        packed_context, text_lengths = self._joint_text_context(
            context,
            kwargs.get("state_context"),
            view_counts,
            dtype=dtype,
            device=device,
        )
        action_tokens = action_mask = None
        action_lengths = None
        if kwargs.get("actions") is not None:
            if self.action_conditioner is None:
                raise RuntimeError(
                    "Joint action inputs require configure_action_conditioner()."
                )
            per_actions, deltas = self._packed_action_condition(
                actions=self._packed_per_sample(kwargs["actions"], count, "actions"),
                action_valid_mask=kwargs.get("action_valid_mask"),
                embodiment_id=kwargs.get("embodiment_id"),
                action_timestamps=kwargs.get("action_timestamps"),
                latent_lengths=latent_lengths,
                fps=kwargs.get("fps"),
                dtype=dtype,
                device=device,
            )
            video_times = [
                self.fuse_action_time_embedding(t, delta)
                for t, delta in zip(video_times, deltas)
            ]
            # The same four-transition modulation group conditions its four
            # state frames. This path is intentionally bidirectional, not a
            # frame-causal dynamics model.
            state_times = [
                t
                + delta[0].index_select(
                    0, (torch.arange(length, device=device) + 3) // 4
                )
                for t, delta, length in zip(state_times, deltas, state_lengths)
            ]
            action_lengths = [int(value.shape[1]) for value in per_actions]
            action_tokens = torch.cat(per_actions, dim=1)
            supplied_masks = self._packed_per_sample(
                kwargs.get("action_valid_mask"), count, "action_valid_mask"
            )
            action_mask = torch.cat(
                [
                    torch.ones(length, device=device, dtype=torch.bool)
                    if mask is None
                    else torch.as_tensor(mask, device=device, dtype=torch.bool).reshape(
                        -1
                    )
                    for length, mask in zip(action_lengths, supplied_masks)
                ]
            ).unsqueeze(0)
        action_cache = self._packed_action_kv_cache(
            kwargs.get("action_kv_cache"),
            num_samples=count,
            action_lens=action_lengths or (),
        )
        visual_freqs = packed_rope_freqs(self.freqs, grids, device=device)
        joint_tokens, joint_freqs, joint_times, modulation_ids = [], [], [], []
        visual_indices, state_indices, sample_lengths, group_lengths = [], [], [], []
        token_offset = visual_offset = view_offset = time_offset = 0
        frequency = torch.angle(self.freqs[0][1]).to(device=device)
        spatial_frequency_dim = self.freqs[1].shape[-1] + self.freqs[2].shape[-1]
        for index, (views, frames, latent_length) in enumerate(
            zip(view_counts, state_lengths, latent_lengths)
        ):
            sample_length = 0
            joint_times.extend((video_times[index][0], state_times[index]))
            for slot in range(view_offset, view_offset + views):
                grid = grids[slot]
                length = math.prod(grid)
                joint_tokens.append(tokens[slot])
                joint_freqs.append(visual_freqs[visual_offset : visual_offset + length])
                visual_indices.extend(range(token_offset, token_offset + length))
                modulation_ids.append(
                    torch.arange(latent_length, device=device).repeat_interleave(
                        grid[1] * grid[2]
                    )
                    + time_offset
                )
                group_lengths.append(length)
                token_offset += length
                visual_offset += length
                sample_length += length
            joint_tokens.append(state_tokens[index].unsqueeze(0))
            angles = (
                torch.arange(frames, device=device, dtype=frequency.dtype) / 4
            ).unsqueeze(-1) * frequency
            temporal = torch.polar(torch.ones_like(angles), angles)
            spatial = torch.ones(
                frames, spatial_frequency_dim, device=device, dtype=temporal.dtype
            )
            joint_freqs.append(torch.cat((temporal, spatial), dim=-1).unsqueeze(1))
            state_indices.extend(range(token_offset, token_offset + frames))
            modulation_ids.append(
                torch.arange(frames, device=device) + time_offset + latent_length
            )
            group_lengths.append(frames)
            sample_lengths.append(sample_length + frames)
            token_offset += frames
            time_offset += latent_length + frames
            view_offset += views
        packed = PackedSequence.from_lengths(
            sample_lengths,
            action_lens=action_lengths,
            view_lens=group_lengths,
            text_lens=text_lengths,
            device=device,
        )
        action_layout = None
        if action_tokens is not None:
            action_layout = PackedActionLayout.from_full_sample_mask(
                sample_lengths, action_lengths, action_mask, device=device
            )
            action_tokens = action_layout.compact(action_tokens)
            if action_cache is not None:
                action_cache = tuple(
                    tuple(action_layout.compact(value) for value in pair)
                    for pair in action_cache
                )
        modulation = PackedModulationLayout(
            token_latent_ids=torch.cat(modulation_ids).long(),
            latent_lengths=tuple(a + b for a, b in zip(latent_lengths, state_lengths)),
            total_latents=time_offset,
            total_tokens=token_offset,
        )
        t = torch.cat(joint_times)
        hidden = self._run_dit_blocks(
            torch.cat(joint_tokens, dim=1),
            packed_context,
            self.time_projection(t).unflatten(1, (6, self.dim)),
            torch.cat(joint_freqs),
            action_tokens=action_tokens,
            action_mask=action_mask,
            action_kv_cache=action_cache,
            packed=packed,
            action_layout=action_layout,
            modulation_layout=modulation,
        )
        visual_hidden = hidden.index_select(
            1, torch.tensor(visual_indices, device=device, dtype=torch.long)
        )
        state_hidden = hidden.index_select(
            1, torch.tensor(state_indices, device=device, dtype=torch.long)
        )[0]
        visual_modulation = PackedModulationLayout.from_grids(
            grids, view_owners, latent_lengths, device=device
        )
        video_outputs = self._packed_unpatchify(
            self.head(
                visual_hidden,
                torch.cat(video_times, dim=1)[0],
                modulation_layout=visual_modulation,
            ),
            grids,
            spatial_shapes,
            view_counts,
        )
        state_outputs = self.state_conditioner.head(
            state_hidden, torch.cat(state_times)
        )
        state_outputs = [
            value.masked_fill(~mask, 0)
            for value, mask in zip(state_outputs.split(state_lengths), state_masks)
        ]
        return {
            "video": torch.stack(video_outputs) if dense else video_outputs,
            "state": torch.stack(state_outputs) if dense else state_outputs,
        }

    def forward_packed(
        self,
        x,
        timestep: torch.Tensor,
        context=None,
        **kwargs,
    ):
        """Run one batch whose samples differ in resolution and/or length.

        ``x`` is either a ragged sequence of explicit ``[V,C,F,H,W]`` samples
        or a dense ``[B,V,C,F,H,W]`` tensor. Tokens are ordered sample/view/time/height/
        width. Self-attention is confined only at the sample boundary, so all
        views in a clip exchange information; 3D RoPE and text boundaries
        reset independently for every view.

        The per-sample outputs are identical to running the dense path once per
        sample; packing changes only how the samples share kernels.
        """
        if kwargs.get("states") is not None:
            return self._forward_joint_packed(
                x,
                timestep,
                context,
                **kwargs,
            )
        dense_input = isinstance(x, torch.Tensor)
        samples = list(x.unbind(0)) if dense_input else list(x)
        if not samples:
            raise ValueError("A packed Wan batch must contain at least one sample.")
        for name in ("clip_feature", "y", "control_camera_latents_input"):
            if kwargs.get(name) is not None:
                raise ValueError(f"Packed Wan batches do not support {name}.")

        (
            tokens,
            grid_sizes,
            spatial_shapes,
            view_counts,
            view_sample_ids,
        ) = self._packed_patchify(samples)
        num_samples = len(samples)
        dtype, device = tokens[0].dtype, tokens[0].device
        view_lens = [grid[0] * grid[1] * grid[2] for grid in grid_sizes]
        sample_lens = []
        latent_lengths = []
        offset = 0
        for sample_index, view_count in enumerate(view_counts):
            sample_grids = grid_sizes[offset : offset + view_count]
            temporal_lengths = {grid[0] for grid in sample_grids}
            if len(temporal_lengths) != 1:
                raise ValueError(
                    "All views in an explicit sample must share one temporal "
                    f"latent length; sample {sample_index} has "
                    f"{sorted(temporal_lengths)}."
                )
            latent_lengths.append(next(iter(temporal_lengths)))
            sample_lens.append(sum(view_lens[offset : offset + view_count]))
            offset += view_count

        view_embeddings = self._packed_view_embeddings(
            kwargs.get("view_embeddings"),
            view_counts,
            dtype=dtype,
            device=device,
        )
        if view_embeddings is not None:
            tokens = [
                token + embedding.reshape(1, 1, self.dim)
                for token, embedding in zip(tokens, view_embeddings)
            ]
        packed_context, text_lens = self._packed_text_context(
            context, view_counts, dtype=dtype, device=device
        )

        actions = kwargs.get("actions")

        condition_latent_lengths = None
        if actions is not None:
            condition_latent_lengths = self._packed_condition_latent_lengths(
                kwargs, num_samples, latent_lengths
            )

        time_tokens = self._packed_time_tokens(
            timestep,
            grid_sizes,
            view_sample_ids,
            num_samples,
            condition_latent_lengths,
            actions is not None,
            dtype,
            device,
        )

        action_tokens = None
        action_mask = None
        action_lens = None
        if actions is not None:
            per_sample_tokens, per_sample_deltas = self._packed_action_condition(
                actions=self._packed_per_sample(actions, num_samples, "actions"),
                action_valid_mask=kwargs.get("action_valid_mask"),
                embodiment_id=kwargs.get("embodiment_id"),
                action_timestamps=kwargs.get("action_timestamps"),
                latent_lengths=latent_lengths,
                fps=kwargs.get("fps"),
                dtype=dtype,
                device=device,
            )
            time_tokens = [
                self.fuse_action_time_embedding(time_token, delta)
                for time_token, delta in zip(time_tokens, per_sample_deltas)
            ]
            action_lens = [int(token.shape[1]) for token in per_sample_tokens]
            action_tokens = torch.cat(per_sample_tokens, dim=1)
            supplied_masks = self._packed_per_sample(
                kwargs.get("action_valid_mask"), num_samples, "action_valid_mask"
            )
            action_mask = torch.cat(
                [
                    torch.ones(1, length, device=device, dtype=torch.bool)
                    if mask is None
                    else torch.as_tensor(mask, device=device, dtype=torch.bool).reshape(
                        1, -1
                    )
                    for mask, length in zip(supplied_masks, action_lens)
                ],
                dim=1,
            )

        action_kv_cache = self._packed_action_kv_cache(
            kwargs.get("action_kv_cache"),
            num_samples=num_samples,
            action_lens=action_lens or (),
        )

        packed = PackedSequence.from_lengths(
            sample_lens,
            action_lens=action_lens,
            view_lens=view_lens,
            text_lens=text_lens,
            device=device,
        )
        action_layout = None
        if action_tokens is not None:
            if self.action_config["visibility"] == "full_sample_v1":
                action_layout = PackedActionLayout.from_full_sample_mask(
                    sample_lens, action_lens, action_mask, device=device
                )
            else:
                action_layout = PackedActionLayout.from_mask(
                    sample_lens,
                    action_lens,
                    action_mask,
                    grid_sizes=grid_sizes,
                    view_sample_ids=view_sample_ids,
                    latent_lengths=latent_lengths,
                    device=device,
                )
            action_tokens = action_layout.compact(action_tokens)
            if action_kv_cache is not None:
                # The public cache remains in its original canonical shape.
                # Only this forward-local copy is compacted, exactly once.
                action_kv_cache = tuple(
                    tuple(action_layout.compact(value) for value in pair)
                    for pair in action_kv_cache
                )
        modulation_layout = PackedModulationLayout.from_grids(
            grid_sizes, view_sample_ids, latent_lengths, device=device
        )
        t = torch.cat(time_tokens, dim=1).squeeze(0)
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        freqs = packed_rope_freqs(self.freqs, grid_sizes, device=device)

        hidden = self._run_dit_blocks(
            torch.cat(tokens, dim=1),
            packed_context,
            t_mod,
            freqs,
            action_tokens=action_tokens,
            action_mask=action_mask,
            action_kv_cache=action_kv_cache,
            packed=packed,
            action_layout=action_layout,
            modulation_layout=modulation_layout,
        )
        outputs = self._packed_unpatchify(
            self.head(hidden, t, modulation_layout=modulation_layout),
            grid_sizes,
            spatial_shapes,
            view_counts,
        )
        return torch.stack(outputs, dim=0) if dense_input else outputs

    def _packed_condition_latent_lengths(self, kwargs, num_samples, latent_lengths):
        supplied = kwargs.get("condition_latent_length")
        if supplied is None:
            raise ValueError(
                "Action-conditioned explicit-view batches require condition_latent_length."
            )
        lengths = [
            int(value)
            for value in self._packed_per_sample(
                supplied, num_samples, "condition_latent_length"
            )
        ]
        for index, (length, latent_length) in enumerate(zip(lengths, latent_lengths)):
            if not 1 <= length < latent_length:
                raise ValueError(
                    "condition_latent_length must leave future latent tokens, "
                    f"got {length} of {latent_length} for packed sample {index}."
                )
        return lengths
