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

"""Saros' joint video/state DiT as an SGLang Diffusion Wan transformer.

:class:`SarosWanTransformer3DModel` is SGLang's ``WanTransformer3DModel`` with
Saros' world-model conditioning. SGLang's modules compute the Wan2.2 backbone:

* patch embedding (``PatchEmbed``), timestep and text embedders and the
  timestep modulation projection (``WanTimeTextImageEmbedding``);
* every block's QKV/output projections, q/k RMSNorm across heads, the fused
  LayerNorm + modulation and residual + LayerNorm kernels, and the FFN of
  ``WanTransformerBlock`` (``_qkv`` runs unchanged; :func:`saros_block`
  follows ``_cross_and_ffn`` line for line);
* RoPE through SGLang's flashinfer kernel and attention through SGLang's
  FlashAttention-3 variable-length kernel;
* the output norm, modulation table and projection.

Saros' own code supplies what is specific to the world model, reused from the
training model unchanged: the packed multi-view/state token layout, per-latent
timesteps with a clean prefix, view geometry, the action and state
conditioners, and the packed RoPE table. The packing methods are
:class:`~rehearsal.world_models.saros.models.wan_video_dit.WanModel`'s own; they reach the backbone only
through ``patchify``, ``text_embedding``, ``time_embedding``,
``time_projection``, ``head`` and ``_run_dit_blocks``, which this class
implements with SGLang's modules.

Attention keeps Saros' packed layout: self-attention is confined to each
sample, text cross-attention to each view (and the state group) and gated
action cross-attention to each sample's action prefix. SGLang's ``USPAttention``
has no variable-length entry point, so the blocks call SGLang's varlen kernel
directly. The static-shape plans of :mod:`~rehearsal.world_models.saros.serving.layouts`
(text K/V computed once per rollout and padded to a length bucket, action K/V
gathered into padded prefixes) keep every block shape a function of the visual
layout, the group size and the text bucket, so the blocks compile once per
warmed layout and never while serving.

The model serves inference only. Weights are Saros' portable checkpoint,
renamed on load by :data:`SAROS_TO_SGLANG_PARAM_NAMES`; the class marks every
parameter ``missing_param_init = "error"`` so a mapping gap fails the load
instead of silently zero-filling a tensor.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

import torch
from sglang.multimodal_gen.configs.models.dits.base import DiTArchConfig
from sglang.multimodal_gen.configs.models.dits.wanvideo import (
    WanVideoArchConfig,
    WanVideoConfig,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding.utils import (
    apply_flashinfer_rope_qk_inplace,
)
from sglang.multimodal_gen.runtime.models.dits.wanvideo import (
    WanTransformer3DModel,
    WanTransformerBlock,
)
from torch import nn

from ..models import wan_video_dit as _wan
from ..models.action_conditioner import SarosActionConditioner, SarosActionConfig
from ..models.state_conditioner import SarosStateConditioner, SarosStateConfig
from ..models.wan_video_dit import WanModel, precompute_freqs_cis_3d
from . import layouts

#: Saros checkpoint name -> SGLang parameter name. Saros' own modules
#: (``action_conditioner``, ``state_conditioner``, ``blocks.N.action_cross_gate``)
#: keep their names. The composition of Saros' diffusers conversion
#: (``rehearsal.world_models.saros.utils.state_dict_converters.wan_video_dit``) and SGLang's
#: ``WanVideoArchConfig.param_names_mapping`` gives the same names (tested).
SAROS_TO_SGLANG_PARAM_NAMES: dict[str, str] = {
    r"^patch_embedding\.(weight|bias)$": r"patch_embedding.proj.\1",
    r"^text_embedding\.0\.(weight|bias)$": r"condition_embedder.text_embedder.fc_in.\1",
    r"^text_embedding\.2\.(weight|bias)$": r"condition_embedder.text_embedder.fc_out.\1",
    r"^time_embedding\.0\.(weight|bias)$": r"condition_embedder.time_embedder.mlp.fc_in.\1",
    r"^time_embedding\.2\.(weight|bias)$": r"condition_embedder.time_embedder.mlp.fc_out.\1",
    r"^time_projection\.1\.(weight|bias)$": r"condition_embedder.time_modulation.linear.\1",
    r"^blocks\.(\d+)\.self_attn\.q\.(weight|bias)$": r"blocks.\1.to_q.\2",
    r"^blocks\.(\d+)\.self_attn\.k\.(weight|bias)$": r"blocks.\1.to_k.\2",
    r"^blocks\.(\d+)\.self_attn\.v\.(weight|bias)$": r"blocks.\1.to_v.\2",
    r"^blocks\.(\d+)\.self_attn\.o\.(weight|bias)$": r"blocks.\1.to_out.\2",
    r"^blocks\.(\d+)\.self_attn\.norm_q\.weight$": r"blocks.\1.norm_q.weight",
    r"^blocks\.(\d+)\.self_attn\.norm_k\.weight$": r"blocks.\1.norm_k.weight",
    r"^blocks\.(\d+)\.cross_attn\.q\.(weight|bias)$": r"blocks.\1.attn2.to_q.\2",
    r"^blocks\.(\d+)\.cross_attn\.k\.(weight|bias)$": r"blocks.\1.attn2.to_k.\2",
    r"^blocks\.(\d+)\.cross_attn\.v\.(weight|bias)$": r"blocks.\1.attn2.to_v.\2",
    r"^blocks\.(\d+)\.cross_attn\.o\.(weight|bias)$": r"blocks.\1.attn2.to_out.\2",
    r"^blocks\.(\d+)\.cross_attn\.norm_q\.weight$": r"blocks.\1.attn2.norm_q.weight",
    r"^blocks\.(\d+)\.cross_attn\.norm_k\.weight$": r"blocks.\1.attn2.norm_k.weight",
    r"^blocks\.(\d+)\.norm3\.(weight|bias)$": r"blocks.\1.self_attn_residual_norm.norm.\2",
    r"^blocks\.(\d+)\.ffn\.0\.(weight|bias)$": r"blocks.\1.ffn.fc_in.\2",
    r"^blocks\.(\d+)\.ffn\.2\.(weight|bias)$": r"blocks.\1.ffn.fc_out.\2",
    r"^blocks\.(\d+)\.modulation$": r"blocks.\1.scale_shift_table",
    r"^head\.head\.(weight|bias)$": r"proj_out.\1",
    r"^head\.modulation$": r"scale_shift_table",
}


@dataclass
class SarosWanArchConfig(WanVideoArchConfig):
    """Wan2.2-TI2V-5B architecture plus Saros' conditioner configurations.

    Attributes:
        saros_action_config: ``SarosConfig.action_model_config()``.
        saros_state_config: ``SarosConfig.state_model_config()``, or ``None``
            for a video-only checkpoint.
    """

    param_names_mapping: dict = field(
        default_factory=lambda: dict(SAROS_TO_SGLANG_PARAM_NAMES)
    )
    reverse_param_names_mapping: dict = field(default_factory=dict)
    lora_param_names_mapping: dict = field(default_factory=dict)
    patch_size: tuple[int, int, int] = (1, 2, 2)
    num_attention_heads: int = 24
    attention_head_dim: int = 128
    in_channels: int = 48
    out_channels: int = 48
    text_dim: int = 4096
    freq_dim: int = 256
    ffn_dim: int = 14336
    num_layers: int = 30
    eps: float = 1e-6
    saros_action_config: Optional[dict] = None
    saros_state_config: Optional[dict] = None


@dataclass
class SarosWanVideoConfig(WanVideoConfig):
    """SGLang DiT configuration of the Saros transformer."""

    arch_config: DiTArchConfig = field(default_factory=SarosWanArchConfig)
    prefix: str = "SarosWan"


class SarosWanTransformerBlock(WanTransformerBlock):
    """SGLang's Wan block with Saros' gated action cross-attention.

    The text and action cross-attention share ``attn2``'s projections, as in
    Saros' training block; the scalar ``action_cross_gate`` scales the action
    branch before the shared output projection.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.register_parameter("action_cross_gate", None)

    def configure_action_conditioner(self) -> None:
        """Add the scalar action gate (checkpoint name ``blocks.N.action_cross_gate``)."""
        if self.action_cross_gate is None:
            self.action_cross_gate = nn.Parameter(self.scale_shift_table.new_zeros(()))

    def prepare_action_kv(
        self, action_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project action tokens to this block's cross-attention key and value."""
        attention = self.attn2
        key, _ = attention.to_k(action_tokens)
        value, _ = attention.to_v(action_tokens)
        return attention.norm_k(key), value


def _attention(q, k, v, cu_q, cu_k, max_q, max_k, total_q, total_k):
    """Packed varlen attention on ``[1, T, H, Dh]`` queries and ``[T, H, Dh]``-shaped keys.

    CUDA half precision runs SGLang's FlashAttention-3 varlen kernel; anything
    else runs Saros' exact per-sequence fallback (CPU tests, fp32 references).
    """
    heads, head_dim = q.shape[-2], q.shape[-1]
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func

        out = flash_attn_varlen_func(
            q.reshape(-1, heads, head_dim),
            k.reshape(-1, heads, head_dim),
            v.reshape(-1, heads, head_dim),
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
        )
        if isinstance(out, tuple):
            out = out[0]
        return out.reshape(1, -1, heads * head_dim)
    return _wan.reference_attention(q, k, v, cu_q, cu_k)


def _cross_attention(
    block: SarosWanTransformerBlock,
    x: torch.Tensor,
    text_layout: Optional[layouts.TextLayout],
    text_kv: Any,
    action_layout: Optional[layouts.ActionLayout],
    action_kv: Any,
) -> torch.Tensor:
    """Saros' text + gated action cross-attention with ``attn2``'s projections."""
    attention = block.attn2
    heads, head_dim = block.local_num_heads, block.dim_head
    query, _ = attention.to_q(x)
    query = attention.norm_q(query).unflatten(2, (heads, head_dim))
    base = None
    if text_layout is not None:
        key, value = text_kv
        base = _attention(
            query,
            key.unflatten(2, (heads, head_dim)),
            value.unflatten(2, (heads, head_dim)),
            text_layout.view_cu_seqlens,
            text_layout.text_cu_seqlens,
            text_layout.max_view_seqlen,
            text_layout.max_text_seqlen,
            text_layout.view_total,
            text_layout.text_total,
        )
    if action_layout is None:
        if base is None:
            return torch.zeros_like(x)
        out, _ = attention.to_out(base)
        return out
    key, value = action_kv
    hidden = _attention(
        query.index_select(1, action_layout.query_indices),
        key.unflatten(2, (heads, head_dim)),
        value.unflatten(2, (heads, head_dim)),
        action_layout.query_cu_seqlens,
        action_layout.key_cu_seqlens,
        action_layout.max_query_seqlen,
        action_layout.max_key_seqlen,
        action_layout.query_total,
        action_layout.key_total,
    )
    hidden = hidden.index_select(1, action_layout.restore_indices).masked_fill(
        ~action_layout.query_has_valid[None, :, None], 0.0
    )
    gate = torch.tanh(
        block.action_cross_gate.to(device=hidden.device, dtype=hidden.dtype)
    )
    if base is not None:
        # Saros fuses both branches before the shared projection:
        # o(text) + g * (o(action) - bias) == o(text + g * action).
        out, _ = attention.to_out(base + gate * hidden)
        return out
    out, _ = attention.to_out(hidden)
    if attention.to_out.bias is not None:
        out = out - attention.to_out.bias.to(device=out.device, dtype=out.dtype)
    return gate * out


def saros_block(
    block: SarosWanTransformerBlock,
    x: torch.Tensor,
    modulation: tuple[torch.Tensor, ...],
    cos_sin: torch.Tensor,
    self_layout: layouts.SelfLayout,
    text_layout: Optional[layouts.TextLayout],
    text_kv: Any,
    action_layout: Optional[layouts.ActionLayout],
    action_kv: Any,
) -> torch.Tensor:
    """One block on Saros' packed layout; every shape is static for a given layout.

    The residual, norm and FFN path is ``WanTransformerBlock._cross_and_ffn``
    line for line (the contract tests pin its source); only the attention calls
    differ: packed varlen self-attention and Saros' text + gated action
    cross-attention in place of ``attn1``/``attn2``'s dense ``USPAttention``.

    Args:
        block: The block.
        x: ``[1, Q, D]`` packed tokens.
        modulation: The six ``[1, Q, D]`` per-token modulation components
            ``(shift, scale, gate, c_shift, c_scale, c_gate)``.
        cos_sin: ``[Q, Dh]`` float32 RoPE cache (cosines, then sines).
        self_layout: Sample boundaries of self-attention.
        text_layout: Text cross-attention layout, or ``None``.
        text_kv: This block's padded text ``(key, value)``.
        action_layout: Action cross-attention layout, or ``None``.
        action_kv: This block's padded action ``(key, value)`` prefixes.
    """
    shift, scale, gate, c_shift, c_scale, c_gate = modulation
    orig_dtype = x.dtype
    hidden = block.norm1(x, shift, scale)
    query, key, value = block._qkv(hidden, block.local_num_heads)
    query, key = apply_flashinfer_rope_qk_inplace(query, key, cos_sin, is_neox=False)
    attn = _attention(
        query,
        key,
        value,
        self_layout.cu_seqlens,
        self_layout.cu_seqlens,
        self_layout.max_seqlen,
        self_layout.max_seqlen,
        self_layout.total,
        self_layout.total,
    )
    attn, _ = block.to_out(attn)
    null = torch.zeros((1,), device=x.device, dtype=x.dtype)
    hidden, x = block.self_attn_residual_norm(x, attn, gate, null, null)
    hidden, x = hidden.to(orig_dtype), x.to(orig_dtype)
    cross = _cross_attention(
        block, hidden, text_layout, text_kv, action_layout, action_kv
    )
    hidden, x = block.cross_attn_residual_norm(x, cross, 1, c_shift, c_scale)
    hidden, x = hidden.to(orig_dtype), x.to(orig_dtype)
    return block.mlp_residual(block.ffn(hidden), c_gate, x).to(orig_dtype)


class SarosWanTransformer3DModel(WanTransformer3DModel):
    """SGLang's Wan transformer running Saros' joint video/state world model.

    ``forward`` takes the arguments of Saros' ``WanModel.forward`` for packed
    explicit-view batches (``saros_forward`` calls it unchanged) and returns
    the same video (and, for joint checkpoints, state) predictions.
    """

    param_names_mapping = SAROS_TO_SGLANG_PARAM_NAMES
    reverse_param_names_mapping: dict = {}
    lora_param_names_mapping: dict = {}

    # Apply the checkpoint's token packing to SGLang's modules.
    _packed_per_sample = staticmethod(WanModel._packed_per_sample)
    _pad_spatial_for_patch_grid = WanModel._pad_spatial_for_patch_grid
    unpatchify = WanModel.unpatchify
    prepare_action_condition = WanModel.prepare_action_condition
    fuse_action_time_embedding = WanModel.fuse_action_time_embedding
    prepare_action_kv_cache = WanModel.prepare_action_kv_cache
    build_temporal_timestep = WanModel.build_temporal_timestep
    _packed_patchify = WanModel._packed_patchify
    _packed_text_context = WanModel._packed_text_context
    _packed_view_embeddings = WanModel._packed_view_embeddings
    _packed_time_tokens = WanModel._packed_time_tokens
    _packed_action_condition = WanModel._packed_action_condition
    _packed_action_kv_cache = WanModel._packed_action_kv_cache
    _packed_unpatchify = WanModel._packed_unpatchify
    _packed_condition_latent_lengths = WanModel._packed_condition_latent_lengths
    _joint_state_inputs = WanModel._joint_state_inputs
    _joint_text_context = WanModel._joint_text_context
    _forward_joint_packed = WanModel._forward_joint_packed
    forward_packed = WanModel.forward_packed

    def __init__(
        self,
        config: WanVideoConfig,
        hf_config: dict[str, Any],
        quant_config: Any = None,
    ) -> None:
        super().__init__(config=config, hf_config=hf_config, quant_config=quant_config)
        arch = config.arch_config
        self.dim = int(self.hidden_size)
        self.text_dim = int(arch.text_dim)
        self.freq_dim = int(arch.freq_dim)
        # Saros' complex RoPE table, built on the CPU even under a meta-device
        # construction context (it is not a parameter or buffer).
        with torch.device("cpu"):
            self.freqs = precompute_freqs_cis_3d(self.dim // self.num_attention_heads)
        self.action_conditioner = None
        self.action_config = None
        self.state_conditioner = None
        self.state_config = None
        action = hf_config.get(
            "saros_action_config", getattr(arch, "saros_action_config", None)
        )
        state = hf_config.get(
            "saros_state_config", getattr(arch, "saros_state_config", None)
        )
        if action is not None:
            parsed = SarosActionConfig.from_value(action)
            self.action_conditioner = SarosActionConditioner(self.dim, parsed)
            self.action_config = parsed.to_dict()
            for block in self.blocks:
                block.configure_action_conditioner()
        if state is not None:
            parsed = SarosStateConfig.from_value(state)
            self.state_conditioner = SarosStateConditioner(self.dim, parsed)
            self.state_config = parsed.to_dict()
        for parameter in self.parameters():
            parameter.missing_param_init = "error"
        max_length = int(
            hf_config.get("saros_text_max_length", layouts.DEFAULT_TEXT_MAX_LENGTH)
        )
        self._saros_state = {
            "block": saros_block,
            "compiled": False,
            "text_buckets": layouts.text_buckets(max_length),
            "text_cache": None,
            "forced_bucket": None,
            "last_text_bucket": None,
        }

    def _make_block(
        self, *, index: int, config: WanVideoConfig, quant_config: Any
    ) -> nn.Module:
        from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

        return SarosWanTransformerBlock(
            config.num_attention_heads * config.attention_head_dim,
            config.ffn_dim,
            config.num_attention_heads,
            config.qk_norm,
            config.cross_attn_norm,
            config.eps,
            config.added_kv_proj_dim,
            self._supported_attention_backends
            | {AttentionBackendEnum.VIDEO_SPARSE_ATTN},
            prefix=f"blocks.{index}",
            attention_type=config.attention_type,
            sla_topk=config.sla_topk,
            quant_config=quant_config,
        )

    # ------------------------------------------------------------ backbone hooks
    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """``[N, C, F, H, W]`` latents to ``[N, D, F', H', W']`` patch embeddings."""
        return self.patch_embedding(x)

    def text_embedding(self, context: torch.Tensor) -> torch.Tensor:
        """UMT5 features to model width (SGLang's text embedder)."""
        return self.condition_embedder.text_embedder(context)

    def time_embedding(self, sinusoid: torch.Tensor) -> torch.Tensor:
        """Saros' sinusoidal timestep features through SGLang's timestep MLP."""
        return self.condition_embedder.time_embedder.mlp(sinusoid)

    def time_projection(self, embedding: torch.Tensor) -> torch.Tensor:
        """Timestep embeddings to the six block modulation components."""
        return self.condition_embedder.time_modulation(embedding)

    def head(
        self, x: torch.Tensor, t_mod: torch.Tensor, *, modulation_layout: Any = None
    ) -> torch.Tensor:
        """Output norm, per-latent modulation and projection of packed visual tokens."""
        if modulation_layout is None:
            raise ValueError("the Saros SGLang head serves packed batches only")
        shift, scale = (
            self.scale_shift_table.to(dtype=t_mod.dtype, device=t_mod.device)
            + t_mod.unsqueeze(1)
        ).unbind(1)
        hidden = self.norm_out(
            x, modulation_layout.gather(shift), modulation_layout.gather(scale)
        )
        out, _ = self.proj_out(hidden)
        return out

    def forward(
        self,
        x: Any,
        timestep: torch.Tensor,
        context: Any = None,
        clip_feature: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Any:
        """Predict packed explicit-view batches with Saros' ``WanModel.forward`` contract.

        Raises:
            ValueError: ``x`` is not a packed ``[B,V,C,L,H,W]`` tensor or a
                sequence of ``[V,C,L,H,W]`` samples.
        """
        if not (
            isinstance(x, (list, tuple))
            or (isinstance(x, torch.Tensor) and x.ndim == 6)
        ):
            raise ValueError(
                "the Saros SGLang transformer serves explicit-view batches only"
            )
        return self.forward_packed(
            x, timestep, context, clip_feature=clip_feature, y=y, **kwargs
        )

    def _run_dit_blocks(
        self,
        x: torch.Tensor,
        context: Any,
        t_mod: torch.Tensor,
        freqs: torch.Tensor,
        action_tokens: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
        action_kv_cache: Any = None,
        packed: Any = None,
        action_layout: Any = None,
        modulation_layout: Any = None,
    ) -> torch.Tensor:
        """All blocks on a packed batch (inference only)."""
        if packed is None or modulation_layout is None:
            raise ValueError("the Saros SGLang transformer serves packed batches only")
        if torch.is_grad_enabled():
            raise RuntimeError("the Saros SGLang transformer is inference-only")
        blocks = self.blocks
        if action_kv_cache is not None and len(action_kv_cache) != len(blocks):
            raise ValueError("action_kv_cache must contain one entry per DiT block")
        state = self._saros_state
        ids = modulation_layout.token_latent_ids
        angles = freqs.reshape(freqs.shape[0], -1)  # complex [Q, Dh/2]
        cos_sin = torch.cat((angles.real, angles.imag), dim=-1).float().contiguous()
        self_layout = layouts.SelfLayout(
            packed.cu_seqlens, int(packed.max_seqlen), int(packed.total_tokens)
        )
        text = self._text_plan(context, packed)
        action = layouts.action_plan(
            blocks, action_tokens, action_kv_cache, packed, action_layout
        )
        block_fn = state["block"]
        for index, block in enumerate(blocks):
            # Compact [sum(L), 6, D] rows, gathered per token one component at a time.
            rows = (
                block.scale_shift_table.to(dtype=t_mod.dtype, device=t_mod.device)
                + t_mod
            )
            modulation = tuple(
                rows[:, component].index_select(0, ids).unsqueeze(0)
                for component in range(6)
            )
            x = block_fn(
                block,
                x,
                modulation,
                cos_sin,
                self_layout,
                None if text is None else text.layout,
                None if text is None else text.kv[index],
                None if action is None else action.layout,
                None if action is None else action.kv[index],
            )
        return x

    def _text_plan(self, context: Any, packed: Any) -> Optional[layouts.TextPlan]:
        """Bucketed text layout and every block's padded text ``(key, value)``."""
        if context is None or context.shape[1] == 0:
            return None
        if packed.view_cu_seqlens is None or packed.text_cu_seqlens is None:
            raise ValueError(
                "Packed text cross-attention requires view and text sequence boundaries."
            )
        state = self._saros_state
        boundaries = tuple(packed._boundaries("text"))
        forced = state["forced_bucket"]
        cache = state["text_cache"]
        key = (
            boundaries,
            tuple(context.shape),
            context.dtype,
            str(context.device),
            forced,
        )
        if cache is not None and key in cache:
            return cache[key]
        padded, bound, synthetic = layouts.text_bucket_layout(
            boundaries, state["text_buckets"], forced
        )
        bucket, remainder = divmod(padded, len(boundaries) - 1)
        state["last_text_bucket"] = (
            bucket if remainder == 0 and bucket in state["text_buckets"] else None
        )
        text_cu_seqlens = packed.text_cu_seqlens
        if synthetic:
            # Warm-up of a bucket the warm-up text does not fit: compile the same
            # shapes with one key per segment. The outputs are discarded.
            text_cu_seqlens = torch.arange(
                len(boundaries),
                device=text_cu_seqlens.device,
                dtype=text_cu_seqlens.dtype,
            )
        layout = layouts.TextLayout(
            packed.view_cu_seqlens,
            int(packed.max_view_seqlen),
            int(packed.view_total_tokens),
            text_cu_seqlens,
            int(bound),
            int(padded),
        )
        kv = []
        for block in self.blocks:
            attention = block.attn2
            text_key, _ = attention.to_k(context)
            text_value, _ = attention.to_v(context)
            kv.append(
                (
                    layouts.pad_tokens(attention.norm_k(text_key), padded),
                    layouts.pad_tokens(text_value, padded),
                )
            )
        plan = layouts.TextPlan(layout, tuple(kv))
        if cache is not None:
            cache[key] = plan
        return plan

    # ------------------------------------------------------------ serving controls
    def compile_blocks(
        self, *, recompile_limit: Optional[int] = None, backend: Any = "inductor"
    ) -> None:
        """Compile the block function as one static-shape region (``dynamic=False``)."""
        if recompile_limit is not None:
            import torch._dynamo.config as dynamo_config

            dynamo_config.recompile_limit = max(
                dynamo_config.recompile_limit, recompile_limit
            )
            dynamo_config.accumulated_recompile_limit = max(
                dynamo_config.accumulated_recompile_limit, 4 * recompile_limit
            )
        self._saros_state["block"] = torch.compile(
            saros_block, dynamic=False, backend=backend
        )
        self._saros_state["compiled"] = True

    @property
    def text_buckets(self) -> tuple[int, ...]:
        """Per-segment text buckets of the padded text K/V."""
        return self._saros_state["text_buckets"]

    def compiled_text_buckets(self) -> tuple[Optional[int], ...]:
        """Text buckets a compile warm-up must cover; ``(None,)`` when eager."""
        return (
            self._saros_state["text_buckets"]
            if self._saros_state["compiled"]
            else (None,)
        )

    def last_text_bucket(self) -> Optional[int]:
        """Per-segment text bucket of the latest DiT call (``None`` if unbucketed)."""
        return self._saros_state["last_text_bucket"]

    @contextlib.contextmanager
    def rollout_cache(self) -> Iterator[None]:
        """Compute each block's text K/V once for every DiT call in this scope.

        Use it around the denoising steps of one group, whose task texts are fixed.
        """
        state = self._saros_state
        outer = state["text_cache"]
        if outer is None:
            state["text_cache"] = {}
        try:
            yield
        finally:
            if outer is None:
                state["text_cache"] = None

    @contextlib.contextmanager
    def forced_text_bucket(self, bucket: Optional[int]) -> Iterator[None]:
        """Run every DiT call in this scope with one text bucket (compile warm-up).

        Raises:
            ValueError: ``bucket`` is not one of :attr:`text_buckets`.
        """
        if bucket is None:
            yield
            return
        state = self._saros_state
        if bucket not in state["text_buckets"]:
            raise ValueError(
                f"text bucket {bucket} is not one of {state['text_buckets']}"
            )
        previous, state["forced_bucket"] = state["forced_bucket"], int(bucket)
        try:
            yield
        finally:
            state["forced_bucket"] = previous


EntryClass = SarosWanTransformer3DModel
