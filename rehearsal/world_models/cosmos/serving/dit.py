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

"""RoboCasa Cosmos3 forward dynamics on SGLang's fused Cosmos3 DiT.

SGLang 0.5.22's ``Cosmos3OmniTransformer`` (``runtime/models/dits/cosmos3video.py``)
holds the weights and kernels: the UND language model that turns text into
per-layer K/V once per rollout, the GEN decoder layers (merged QKV projection,
fused QK-RMSNorm + RoPE, fused residual-add RMSNorm, squared-ReLU MLP kernel),
the timestep embedder, the latent projections and the domain-aware action
projections. :class:`CosmosWMTransformer` subclasses it, adds no parameters,
and replaces only what this checkpoint needs differently. It is registered in
SGLang's ``ModelRegistry``: the model directory the engine writes
(:mod:`~rehearsal.world_models.cosmos.serving.manifest`) names it as the transformer's
``_class_name``, so SGLang's loader builds it directly from the converted
checkpoint's weights.

* positions: per-branch 3D mRoPE of a camera-major multiview latent and a
  ``[actions | states]`` payload (:mod:`.layout`) instead of one clip plus
  actions;
* conditioning masks: per-token timestep masks for the clean frame 0 of every
  view and the clean actions and ``s_0``;
* batching: one group of branches with different text lengths runs as one
  forward. SGLang's GEN cross-attention attends a dense, unmasked
  ``[text | gen]`` key block and therefore requires equal text lengths
  (``Cosmos3TokenizationStage`` refuses otherwise); here every branch's keys are
  ``[its text K/V | its GEN K/V]`` in a packed varlen FlashAttention-3 call, so
  no branch attends another branch's tokens or padding;
* text K/V: computed per branch (batch 1) and reused by every denoising step.

``num_splits=1`` keeps the attention reduction order independent of the other
branches' lengths.
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import torch
from sglang.multimodal_gen.runtime.models.dits.cosmos3video import (
    Cosmos3OmniTransformer,
    _apply_qwen3_qk_norm_rope,
)

from .layout import PackedLayout


class TextCache(NamedTuple):
    """Per-layer text K/V of a group, packed in branch order.

    Attributes:
        lengths: Text tokens per branch.
        kv: ``(K, V)`` of every layer, each ``[sum(lengths), H_kv, D]``.
    """

    lengths: tuple[int, ...]
    kv: tuple[tuple[torch.Tensor, torch.Tensor], ...]


def _varlen_attention(q, k, v, layout: PackedLayout) -> torch.Tensor:
    from sgl_kernel.flash_attn import flash_attn_varlen_func

    out = flash_attn_varlen_func(
        q,
        k,
        v,
        layout.cu_q,
        layout.cu_k,
        max_seqlen_q=layout.gen_tokens,
        max_seqlen_k=layout.max_k,
        causal=False,
        num_splits=1,
    )
    return out[0] if isinstance(out, tuple) else out


class CosmosWMTransformer(Cosmos3OmniTransformer):
    """SGLang's Cosmos3 DiT with multiview/state positions and varlen batching.

    It has exactly the parameters of ``Cosmos3OmniTransformer``; SGLang's
    loader fills them from the converted checkpoint.
    """

    @torch.no_grad()
    def encode_text(self, token_ids: Sequence[Sequence[int]]) -> TextCache:
        """Run the UND pathway once per branch and pack the per-layer K/V."""
        device = next(self.parameters()).device
        per_branch = []
        lengths = []
        for ids in token_ids:
            ids_t = torch.tensor([list(ids)], dtype=torch.long, device=device)
            mask = torch.ones_like(ids_t)
            positions = torch.arange(ids_t.shape[1], dtype=torch.float32, device=device)
            positions = positions.view(1, 1, -1).expand(3, 1, -1)
            per_branch.append(self.language_model(ids_t, mask, positions))
            lengths.append(ids_t.shape[1])
        layers = []
        for index in range(len(self.gen_layers)):
            k = torch.cat([branch[index][0][0] for branch in per_branch])
            v = torch.cat([branch[index][1][0] for branch in per_branch])
            layers.append((k.contiguous(), v.contiguous()))
        return TextCache(tuple(lengths), tuple(layers))

    @torch.no_grad()
    def rope_cache(
        self, gen_positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(cos_sin, rows)`` for GEN positions ``[3, B, N]`` (SGLang's mRoPE cache)."""
        return self.language_model.rotary_emb.build_rope_cache_inputs(
            gen_positions, cache_dtype=dtype
        )

    def _gen_attention(
        self, attn, hidden, text_kv, rope, layout: PackedLayout
    ) -> torch.Tensor:
        batch, tokens = hidden.shape[:2]
        heads, kv_heads, dim = (
            attn.local_num_attention_heads,
            attn.local_num_key_value_heads,
            attn.head_dim,
        )
        qkv, _ = attn.to_qkv(hidden)
        qkv = qkv.view(batch, tokens, heads + 2 * kv_heads, dim)
        q = qkv[:, :, :heads, :]
        k = qkv[:, :, heads : heads + kv_heads, :]
        v = qkv[:, :, heads + kv_heads :, :]
        q, k = _apply_qwen3_qk_norm_rope(
            q, k, attn.norm_q, attn.norm_k, dim, rope[0], rope[1]
        )
        text_k, text_v = text_kv
        keys = k.new_empty((layout.total_k, kv_heads, dim))
        values = v.new_empty((layout.total_k, kv_heads, dim))
        keys[layout.text_rows] = text_k
        values[layout.text_rows] = text_v
        keys[layout.gen_rows] = k.reshape(batch * tokens, kv_heads, dim)
        values[layout.gen_rows] = v.reshape(batch * tokens, kv_heads, dim)
        out = _varlen_attention(
            q.reshape(batch * tokens, heads, dim), keys, values, layout
        )
        out, _ = attn.to_out(out.reshape(batch, tokens, heads * dim))
        return out

    def forward_branches(
        self,
        latents: torch.Tensor,
        payload: torch.Tensor,
        timestep: torch.Tensor,
        *,
        text: TextCache,
        rope: tuple[torch.Tensor, torch.Tensor],
        layout: PackedLayout,
        vision_noisy: torch.Tensor,
        payload_noisy: torch.Tensor,
        domain_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Velocity of a group of branches.

        Args:
            latents: Noisy camera-major latents ``[B, C, V*T, H, W]``.
            payload: Noisy payload ``[B, rows, action_dim]``.
            timestep: Timestep per branch ``[B]`` (0..1000 scale).
            text: Packed text K/V from :meth:`encode_text`.
            rope: GEN mRoPE cache from :meth:`rope_cache`.
            layout: Varlen layout from :func:`packed_layout`.
            vision_noisy: Bool ``[V*T]``: frames that receive the timestep embedding.
            payload_noisy: Bool ``[rows]``: payload rows that receive it.
            domain_ids: Embodiment domain per branch ``[B]``.

        Returns:
            ``(video [B, C, V*T, H, W], payload [B, rows, action_dim])`` velocities.
        """
        dtype = self.proj_in.weight.dtype
        batch, _, frames, height, width = latents.shape
        hp, wp, _, _ = self._pad_to_patch_size(height, width)
        temb = self.time_embedder(timestep.float()).to(dtype)  # [B,D]
        vision = self.proj_in(self.patchify(latents.to(dtype), frames, height, width))[
            0
        ]
        vision_mask = vision_noisy.to(dtype).repeat_interleave(hp * wp).view(1, -1, 1)
        vision = vision + temb.unsqueeze(1) * vision_mask
        action = self.action_proj_in(payload.to(dtype), domain_ids)
        action = action + self.action_modality_embed.to(dtype)
        action = action + temb.unsqueeze(1) * payload_noisy.to(dtype).view(1, -1, 1)
        hidden = torch.cat([vision, action], dim=1)
        vision_tokens = vision.shape[1]

        residual = None
        for index, layer in enumerate(self.gen_layers):
            if residual is None:
                residual = hidden
                hidden = layer.input_layernorm(hidden)
            else:
                hidden, residual = layer.input_layernorm(hidden, residual)
            hidden = self._gen_attention(
                layer.cross_attention, hidden, text.kv[index], rope, layout
            )
            hidden, residual = layer.post_attention_layernorm(hidden, residual)
            hidden = layer.mlp(hidden)
        hidden = self.norm_moe_gen(hidden + residual)
        video, _ = self.proj_out(hidden[:, :vision_tokens])
        video = self.unpatchify(video, frames, height, width)
        action = self.action_proj_out(hidden[:, vision_tokens:], domain_ids)
        return video, action


EntryClass = CosmosWMTransformer
