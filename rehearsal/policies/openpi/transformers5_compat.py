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
# Copyright 2024 Google Inc. HuggingFace Inc. team. All rights reserved.
# Portions derived from openpi (Physical Intelligence),
# licensed under the Apache License, Version 2.0.
# This file has been modified from its original version by Cirquar Technologies.

"""OpenPI model components ported to the pinned Transformers 5 runtime.

The upstream OpenPI PyTorch model replaces parts of Transformers 4.53.2 in
``site-packages``.  REHEARSAL also needs the native Qwen3.5 implementation shipped
by Transformers 5.19.0, so replacing that package is not viable.  This module
keeps the small OpenPI-specific semantic surface private to REHEARSAL:

* adaptive RMS normalization used by the pi0.5 action expert;
* gated residuals and a read-only prefix KV cache;
* the historical SigLIP/PaliGemma module tree used by existing checkpoints;
* OpenPI's explicit activation precision conversions.

RoPE follows OpenPI's JAX Gemma (``openpi/models/gemma.py``, ``_apply_rope``):
angles and rotation in FP32, rounded once to the input dtype. Attention runs
in ``scaled_dot_product_attention`` with OpenPI's additive masks and a
read-only prefix cache.

Class names and registered-module paths intentionally match the OpenPI
Transformers 4.53.2 implementation because FSDP wrapping and checkpoint keys
depend on them.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
)
from transformers.models.auto import CONFIG_MAPPING
from transformers.models.gemma import modeling_gemma as hf_gemma
from transformers.models.siglip.modeling_siglip import (
    SiglipEncoder,
    SiglipMultiheadAttentionPoolingHead,
    SiglipVisionEmbeddings,
)


class GemmaRMSNorm(nn.Module):
    """Gemma RMSNorm with OpenPI's optional adaptive modulation."""

    def __init__(self, dim: int, eps: float = 1e-6, cond_dim: int | None = None):
        super().__init__()
        self.eps = eps
        self.dim = dim
        self.cond_dim = cond_dim
        if cond_dim is None:
            self.weight = nn.Parameter(torch.zeros(dim, dtype=torch.bfloat16))
            self.dense = None
        else:
            self.dense = nn.Linear(cond_dim, dim * 3, bias=True)
            nn.init.zeros_(self.dense.weight)
            nn.init.zeros_(self.dense.bias)

    def _norm(self, value: torch.Tensor) -> torch.Tensor:
        variance = torch.mean(torch.square(value.float()), dim=-1, keepdim=True)
        return value * torch.rsqrt(variance + self.eps)

    def forward(
        self, value: torch.Tensor, cond: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Normalize ``value`` and return the optional residual gate."""

        original_dtype = value.dtype
        normalized = self._norm(value)
        if cond is None or self.dense is None:
            if not hasattr(self, "weight"):
                raise ValueError("Adaptive GemmaRMSNorm requires a condition tensor.")
            normalized = normalized * (1.0 + self.weight.float())
            return normalized.to(original_dtype), None

        if cond.shape[-1] != self.cond_dim:
            raise ValueError(
                f"Expected condition dimension {self.cond_dim}, got {cond.shape[-1]}."
            )
        modulation = self.dense(cond)
        if value.ndim == 3:
            modulation = modulation.unsqueeze(1)
        scale, shift, gate = torch.chunk(modulation, 3, dim=-1)
        normalized = normalized * (1 + scale.float()) + shift.float()
        return normalized.to(original_dtype), gate.to(original_dtype)

    def extra_repr(self) -> str:
        if self.dense is not None:
            return f"dim={self.dim}, eps={self.eps}, cond_dim={self.cond_dim}"
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


GemmaMLP = hf_gemma.GemmaMLP


class GemmaRotaryEmbedding(nn.Module):
    """OpenPI's RoPE angles in FP32, independent of module-wide dtype casts."""

    def __init__(self, config: Any):
        super().__init__()
        self.head_dim = config.head_dim
        if config.rope_parameters["rope_type"] != "default":
            raise ValueError("OpenPI supports only default Gemma RoPE.")
        self.max_wavelength = config.rope_parameters["rope_theta"]

    @torch.no_grad()
    def forward(
        self, value: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Recompute in FP32: a registered frequency buffer would be rounded by
        # the backbone's .to(bfloat16), even if forward later upcast it.
        with torch.autocast(device_type=value.device.type, enabled=False):
            exponents = (2.0 / self.head_dim) * torch.arange(
                self.head_dim // 2, dtype=torch.float32, device=value.device
            )
            timescale = self.max_wavelength**exponents
            radians = position_ids[..., None].float() / timescale[None, None, :]
            return radians.cos(), radians.sin()


def _apply_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate Q/K in FP32, rounding only the completed result to input dtype."""
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    with torch.autocast(device_type=query.device.type, enabled=False):
        q1, q2 = query.float().chunk(2, dim=-1)
        k1, k2 = key.float().chunk(2, dim=-1)
        query_rotated = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], -1)
        key_rotated = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], -1)
    return query_rotated.to(query.dtype), key_rotated.to(key.dtype)


def _gated_residual(
    residual: torch.Tensor | None,
    value: torch.Tensor | None,
    gate: torch.Tensor | None,
) -> torch.Tensor | None:
    """Apply OpenPI's gated residual connection."""

    if residual is None or value is None:
        return residual if value is None else value
    if gate is None:
        return residual + value
    return residual + value * gate


def _sdpa_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Grouped-query attention with OpenPI's masks in one fused kernel.

    ``attention_mask`` is boolean visibility or OpenPI's additive mask (0 where
    visible). Hidden keys get the dtype's lowest value rather than ``-inf``, so
    a query that sees nothing (a padding row) attends uniformly instead of
    producing NaN. Returns ``[B, T, H, D]``.
    """
    mask = None
    if attention_mask is not None:
        visible = attention_mask[..., : key.shape[-2]]
        if visible.dtype != torch.bool:
            visible = visible == 0
        mask = torch.zeros(visible.shape, dtype=query.dtype, device=query.device)
        mask.masked_fill_(~visible, torch.finfo(query.dtype).min)
    output = nn.functional.scaled_dot_product_attention(
        query,
        key.to(query.dtype),
        value.to(query.dtype),
        attn_mask=mask,
        dropout_p=module.attention_dropout if module.training else 0.0,
        scale=module.scaling,
        enable_gqa=key.shape[1] != query.shape[1],
    )
    return output.transpose(1, 2).contiguous()


def _merge_attention_heads(output: torch.Tensor) -> torch.Tensor:
    """Flatten attention heads into the hidden dimension."""

    return output.reshape(*output.shape[:-2], -1)


class GemmaAttention(nn.Module):
    """Gemma attention that can consume a prefix cache without mutating it."""

    def __init__(self, config: Any, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.num_key_value_groups = (
            config.num_attention_heads // config.num_key_value_heads
        )
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_value: Cache | None = None,
        cache_position: torch.LongTensor | None = None,
        use_cache: bool = False,
        **_: Any,
    ) -> tuple[torch.Tensor, None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        query, key = _apply_rotary_pos_emb(query, key, cos, sin)

        if past_key_value is not None:
            if use_cache:
                key, value = past_key_value.update(
                    key,
                    value,
                    self.layer_idx,
                    {"sin": sin, "cos": cos, "cache_position": cache_position},
                )
            else:
                if self.layer_idx >= len(past_key_value.layers):
                    raise ValueError(f"Prefix cache has no layer {self.layer_idx}.")
                cache_layer = past_key_value.layers[self.layer_idx]
                if not cache_layer.is_initialized:
                    raise ValueError(
                        f"Prefix cache layer {self.layer_idx} is uninitialized."
                    )
                key = torch.cat([cache_layer.keys, key], dim=2)
                value = torch.cat([cache_layer.values, value], dim=2)

        output = _merge_attention_heads(
            _sdpa_attention_forward(self, query, key, value, attention_mask)
        )
        return self.o_proj(output), None


class GemmaDecoderLayer(nn.Module):
    """OpenPI-compatible Gemma decoder layer."""

    def __init__(self, config: Any, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = GemmaAttention(config, layer_idx)
        self.mlp = GemmaMLP(config)
        cond_dim = (
            getattr(config, "adarms_cond_dim", None)
            if getattr(config, "use_adarms", False)
            else None
        )
        self.input_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, cond_dim=cond_dim
        )
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, cond_dim=cond_dim
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        past_key_value: Cache | None = None,
        use_cache: bool = False,
        cache_position: torch.LongTensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        adarms_cond: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor]:
        residual = hidden_states
        hidden_states, gate = self.input_layernorm(hidden_states, adarms_cond)
        hidden_states, _ = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = _gated_residual(residual, hidden_states, gate)
        residual = hidden_states
        hidden_states, gate = self.post_attention_layernorm(hidden_states, adarms_cond)
        hidden_states = self.mlp(hidden_states)
        hidden_states = _gated_residual(residual, hidden_states, gate)
        return (hidden_states,)


class GemmaModel(nn.Module):
    """Minimal Gemma model retaining OpenPI's historical parameter tree."""

    def __init__(self, config: Any):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )
        self.layers = nn.ModuleList(
            GemmaDecoderLayer(config, layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        )
        cond_dim = (
            getattr(config, "adarms_cond_dim", None)
            if getattr(config, "use_adarms", False)
            else None
        )
        self.norm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, cond_dim=cond_dim
        )
        self.rotary_emb = GemmaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        adarms_cond: torch.Tensor | None = None,
        **_: Any,
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds.")
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if inputs_embeds is None:
            if self.embed_tokens is None:
                raise ValueError("This action expert has no token embedding table.")
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        past_length = (
            past_key_values.get_seq_length() if past_key_values is not None else 0
        )
        cache_position = torch.arange(
            past_length,
            past_length + inputs_embeds.shape[1],
            device=inputs_embeds.device,
        )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        if attention_mask is not None and attention_mask.ndim == 4:
            causal_mask = attention_mask
        else:
            causal_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )

        hidden_states = inputs_embeds
        if (
            self.layers
            and self.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16
        ):
            hidden_states = hidden_states.to(torch.bfloat16)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=causal_mask,
                past_key_value=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                adarms_cond=adarms_cond,
            )[0]
        hidden_states, _ = self.norm(hidden_states, adarms_cond)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


class GemmaForCausalLM(nn.Module):
    """Minimal causal-LM container used by OpenPI."""

    def __init__(self, config: Any):
        super().__init__()
        self.config = config
        self.model = GemmaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)


class SiglipVisionTransformer(nn.Module):
    """TF5 SigLIP encoder with the TF4 wrapper and dtype behavior."""

    def __init__(self, config: Any):
        super().__init__()
        self.config = config
        self.embeddings = SiglipVisionEmbeddings(config)
        self.encoder = SiglipEncoder(config)
        self.post_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.use_head = getattr(config, "vision_use_head", True)
        if self.use_head:
            self.head = SiglipMultiheadAttentionPoolingHead(config)

    def forward(
        self,
        pixel_values: torch.Tensor,
        *,
        interpolate_pos_encoding: bool = False,
        **kwargs: Any,
    ) -> BaseModelOutputWithPooling:
        hidden_states = self.embeddings(
            pixel_values, interpolate_pos_encoding=interpolate_pos_encoding
        )
        if (
            self.encoder.layers
            and self.encoder.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16
        ):
            hidden_states = hidden_states.to(torch.bfloat16)
        encoder_outputs = self.encoder(inputs_embeds=hidden_states, **kwargs)
        last_hidden_state = self.post_layernorm(encoder_outputs.last_hidden_state)
        pooled = self.head(last_hidden_state) if self.use_head else None
        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


class SiglipVisionModel(nn.Module):
    """Compatibility wrapper preserving ``vision_model`` in state keys."""

    def __init__(self, config: Any):
        super().__init__()
        self.config = config
        self.vision_model = SiglipVisionTransformer(config)
        self.gradient_checkpointing = False

    def forward(self, pixel_values: torch.Tensor, **kwargs: Any):
        return self.vision_model(pixel_values, **kwargs)


class PaliGemmaMultiModalProjector(nn.Module):
    """PaliGemma image-to-language projection."""

    def __init__(self, config: Any):
        super().__init__()
        self.linear = nn.Linear(
            config.vision_config.hidden_size,
            config.vision_config.projection_dim,
            bias=True,
        )

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        return self.linear(image_features)


class PaliGemmaModel(nn.Module):
    """Minimal vision/language container used by OpenPI."""

    def __init__(self, config: Any):
        super().__init__()
        self.config = config
        self.vision_tower = SiglipVisionModel(config.vision_config)
        self.multi_modal_projector = PaliGemmaMultiModalProjector(config)
        self.language_model = GemmaModel(config.text_config)

    def get_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        image_outputs = self.vision_tower(pixel_values)
        return self.multi_modal_projector(image_outputs.last_hidden_state)


class PaliGemmaForConditionalGeneration(nn.Module):
    """Minimal conditional-generation container used by OpenPI."""

    def __init__(self, config: Any):
        super().__init__()
        self.config = config
        self.model = PaliGemmaModel(config)
        self.lm_head = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.vocab_size,
            bias=False,
        )
        # The converted checkpoints store only lm_head.weight for this tied
        # parameter. Keeping the alias preserves both inference semantics and
        # the historical state tree.
        self.model.language_model.embed_tokens.weight = self.lm_head.weight

    @property
    def language_model(self) -> GemmaModel:
        return self.model.language_model

    @property
    def vision_tower(self) -> SiglipVisionModel:
        return self.model.vision_tower


class PaliGemmaWithExpertModel(nn.Module):
    """PaliGemma VLM and Gemma action expert with shared attention."""

    def __init__(
        self,
        vlm_config: Any,
        action_expert_config: Any,
        use_adarms: list[bool] | None = None,
        precision: str = "float32",
    ):
        super().__init__()
        use_adarms = use_adarms or [False, False]

        paligemma_config = CONFIG_MAPPING["paligemma"]()
        paligemma_config._vocab_size = 257152
        paligemma_config.image_token_index = 257152
        text_config = paligemma_config.text_config
        text_config.hidden_size = vlm_config.width
        text_config.intermediate_size = vlm_config.mlp_dim
        text_config.num_attention_heads = vlm_config.num_heads
        text_config.head_dim = vlm_config.head_dim
        text_config.num_hidden_layers = vlm_config.depth
        text_config.num_key_value_heads = vlm_config.num_kv_heads
        text_config.hidden_act = "gelu_pytorch_tanh"
        text_config.dtype = "float32"
        text_config.vocab_size = 257152
        text_config.use_adarms = use_adarms[0]
        text_config.adarms_cond_dim = vlm_config.width if use_adarms[0] else None
        text_config._attn_implementation = "eager"
        vision_config = paligemma_config.vision_config
        vision_config.intermediate_size = 4304
        vision_config.projection_dim = vlm_config.width
        vision_config.projector_hidden_act = "gelu_fast"
        vision_config.dtype = "float32"
        vision_config.vision_use_head = False
        vision_config._attn_implementation = "sdpa"

        expert_config = CONFIG_MAPPING["gemma"](
            head_dim=action_expert_config.head_dim,
            hidden_size=action_expert_config.width,
            intermediate_size=action_expert_config.mlp_dim,
            num_attention_heads=action_expert_config.num_heads,
            num_hidden_layers=action_expert_config.depth,
            num_key_value_heads=action_expert_config.num_kv_heads,
            vocab_size=257152,
            hidden_act="gelu_pytorch_tanh",
            dtype="float32",
            use_adarms=use_adarms[1],
            adarms_cond_dim=(action_expert_config.width if use_adarms[1] else None),
        )
        expert_config._attn_implementation = "eager"

        self.paligemma = PaliGemmaForConditionalGeneration(paligemma_config)
        self.gemma_expert = GemmaForCausalLM(expert_config)
        self.gemma_expert.model.embed_tokens = None
        self.to_bfloat16_for_selected_params(precision)

    def to_bfloat16_for_selected_params(self, precision: str = "bfloat16") -> None:
        """Apply OpenPI's model-parameter precision policy."""

        if precision == "float32":
            self.to(dtype=torch.float32)
            return
        if precision != "bfloat16":
            raise ValueError(f"Invalid precision: {precision}")
        self.to(dtype=torch.bfloat16)
        keep_float32 = (
            "vision_tower.vision_model.embeddings.patch_embedding.weight",
            "vision_tower.vision_model.embeddings.patch_embedding.bias",
            "vision_tower.vision_model.embeddings.position_embedding.weight",
            "input_layernorm",
            "post_attention_layernorm",
            "model.norm",
        )
        for name, parameter in self.named_parameters():
            if any(selector in name for selector in keep_float32):
                parameter.data = parameter.data.to(dtype=torch.float32)

    def embed_image(self, image: torch.Tensor) -> torch.Tensor:
        return self.paligemma.model.get_image_features(image)

    def embed_language_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.paligemma.language_model.embed_tokens(tokens)

    def forward(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: list[torch.Tensor | None] | None = None,
        use_cache: bool | None = None,
        adarms_cond: list[torch.Tensor | None] | None = None,
    ) -> tuple[list[torch.Tensor | None], Cache | None]:
        if inputs_embeds is None:
            raise ValueError("inputs_embeds is required.")
        adarms_cond = adarms_cond or [None, None]
        prefix_embeds, suffix_embeds = inputs_embeds
        if suffix_embeds is None:
            output = self.paligemma.language_model(
                inputs_embeds=prefix_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[0],
            )
            return [output.last_hidden_state, None], output.past_key_values
        if prefix_embeds is None:
            output = self.gemma_expert.model(
                inputs_embeds=suffix_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[1],
            )
            return [None, output.last_hidden_state], None

        models = [self.paligemma.language_model, self.gemma_expert.model]
        hidden_parts = [prefix_embeds, suffix_embeds]
        num_layers = self.paligemma.config.text_config.num_hidden_layers
        for layer_idx in range(num_layers):
            queries = []
            keys = []
            values = []
            gates = []
            for index, hidden_states in enumerate(hidden_parts):
                layer = models[index].layers[layer_idx]
                hidden_states, gate = layer.input_layernorm(
                    hidden_states, adarms_cond[index]
                )
                gates.append(gate)
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
                queries.append(
                    layer.self_attn.q_proj(hidden_states)
                    .view(hidden_shape)
                    .transpose(1, 2)
                )
                keys.append(
                    layer.self_attn.k_proj(hidden_states)
                    .view(hidden_shape)
                    .transpose(1, 2)
                )
                values.append(
                    layer.self_attn.v_proj(hidden_states)
                    .view(hidden_shape)
                    .transpose(1, 2)
                )
            query = torch.cat(queries, dim=2)
            key = torch.cat(keys, dim=2)
            value = torch.cat(values, dim=2)
            dummy = torch.zeros(
                query.shape[0],
                query.shape[2],
                query.shape[-1],
                device=query.device,
                dtype=query.dtype,
            )
            cos, sin = models[0].rotary_emb(dummy, position_ids)
            query, key = _apply_rotary_pos_emb(query, key, cos, sin)
            attention_output = _sdpa_attention_forward(
                models[0].layers[layer_idx].self_attn,
                query,
                key,
                value,
                attention_mask,
            )
            attention_output = _merge_attention_heads(attention_output)
            output_parts = []
            start = 0
            for index, hidden_states in enumerate(hidden_parts):
                layer = models[index].layers[layer_idx]
                end = start + hidden_states.shape[1]
                part = attention_output[:, start:end]
                if part.dtype != layer.self_attn.o_proj.weight.dtype:
                    part = part.to(layer.self_attn.o_proj.weight.dtype)
                part = layer.self_attn.o_proj(part)
                part = _gated_residual(hidden_states, part, gates[index])
                residual = part
                part, gate = layer.post_attention_layernorm(part, adarms_cond[index])
                if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
                    part = part.to(torch.bfloat16)
                part = layer.mlp(part)
                output_parts.append(_gated_residual(residual, part, gate))
                start = end
            hidden_parts = output_parts

        outputs = []
        for index, hidden_states in enumerate(hidden_parts):
            output, _ = models[index].norm(hidden_states, adarms_cond[index])
            outputs.append(output)
        return outputs, None
