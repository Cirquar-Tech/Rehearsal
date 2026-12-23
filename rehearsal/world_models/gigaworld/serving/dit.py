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

"""GigaWorld-1's DiT as an SGLang Diffusion Helios transformer.

:class:`GigaWorldHeliosTransformer` is SGLang's ``HeliosTransformer3DModel`` with
GigaWorld's conditioning. SGLang's modules compute the Helios backbone:

* the 148-channel patch embedding and the 3D RoPE tables;
* the timestep embedder, the timestep modulation projection and the text
  embedder, with the text K/V of every block computed once per request
  (``_get_cross_attn_key_values``);
* every block: self-attention with SGLang's fused RoPE, the text
  cross-attention of the current tokens, the FFN and the fused LayerNorm +
  modulation kernels (:class:`HeliosTransformerBlock`, unchanged);
* the output norm and projection.

GigaWorld's code supplies what SGLang's Helios forward does not have:

* the three memory patches over the memory latents (SGLang builds them over
  ``in_channels``; GigaWorld's memory has the VAE's 48 channels);
* a timestep per latent frame of the current window (a clean current frame at
  0 precedes the frames being denoised) and per state token, embedded once per
  slot and gathered per token into the blocks' 4-D modulation;
* the native-state stream (:class:`~rehearsal.world_models.gigaworld.components.state.StateEmbedder` and
  :class:`~rehearsal.world_models.gigaworld.components.state.StateHead`), appended after the window's
  video tokens with time-only RoPE and text cross-attention;
* FP32 parameters where GigaWorld (and upstream) keep them: the timestep
  embedder and every scale-shift table.

:meth:`GigaWorldHeliosTransformer.forward` has the signature of
:class:`~rehearsal.world_models.gigaworld.components.transformer.GigaWorldTransformer`, so
:class:`~rehearsal.world_models.gigaworld.pipeline.GigaWorldPipeline` runs either. The model serves
inference only. Its parameters are the portable checkpoint's, renamed on load by
Helios' ``param_names_mapping``; every parameter is marked
``missing_param_init = "error"`` so a mapping gap fails the load.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch
from sglang.multimodal_gen.configs.models.dits.base import DiTArchConfig
from sglang.multimodal_gen.configs.models.dits.helios import (
    HeliosArchConfig,
    HeliosConfig,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.models.dits.helios import (
    HeliosTransformer3DModel,
    center_down_sample_3d,
    pad_for_3d_conv,
)
from torch import nn

from ..architecture import StateStreamConfig
from ..components.state import StateEmbedder, StateHead, StateInputs
from ..components.transformer import LatentMemory

#: Memory terms, oldest first: name and patch scale (of the ``1x2x2`` patch).
_MEMORY_TERMS = (("long", 4), ("mid", 2), ("short", 1))


@dataclass
class GigaWorldHeliosArchConfig(HeliosArchConfig):
    """GigaWorld-1 Pro in SGLang's Helios terms, plus GigaWorld's extras.

    Attributes:
        gigaworld_memory_channels: Latent channels of the memory patches.
        gigaworld_state_stream: ``StateStreamConfig.to_dict()``, or ``None``.
    """

    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_len: int = 226
    num_attention_heads: int = 24
    attention_head_dim: int = 128
    in_channels: int = 148
    out_channels: int = 48
    text_dim: int = 4096
    freq_dim: int = 256
    ffn_dim: int = 14336
    num_layers: int = 30
    eps: float = 1e-6
    gigaworld_memory_channels: int = 48
    gigaworld_state_stream: Optional[dict] = None


@dataclass
class GigaWorldHeliosConfig(HeliosConfig):
    """SGLang DiT configuration of the GigaWorld transformer."""

    arch_config: DiTArchConfig = field(default_factory=GigaWorldHeliosArchConfig)
    prefix: str = "GigaWorldHelios"


def _batch_positions(positions: torch.Tensor, batch: int, length: int) -> torch.Tensor:
    if positions.ndim == 1:
        positions = positions[None].expand(batch, -1)
    if tuple(positions.shape) != (batch, length):
        raise ValueError(
            f"Positions must have shape [{length}] or [{batch}, {length}], "
            f"got {tuple(positions.shape)}."
        )
    return positions


class GigaWorldHeliosTransformer(HeliosTransformer3DModel):
    """SGLang's Helios DiT with GigaWorld's memory, per-frame timesteps and state stream.

    Args:
        config: The SGLang DiT configuration (:class:`GigaWorldHeliosConfig`).
        hf_config: The model directory's ``transformer/config.json``.
        quant_config: SGLang quantization configuration (unused by GigaWorld).
    """

    def __init__(
        self, config: Any, hf_config: dict[str, Any], quant_config: Any = None
    ) -> None:
        super().__init__(config, hf_config, quant_config)
        if tuple(self.patch_size) != (1, 2, 2):
            raise ValueError(
                f"GigaWorld supports patch size (1, 2, 2), got {self.patch_size}"
            )
        if self.sp_size != 1:
            raise ValueError("GigaWorld serving does not support sequence parallelism")
        arch = getattr(config, "arch_config", config)
        memory_channels = int(
            hf_config.get(
                "gigaworld_memory_channels",
                getattr(arch, "gigaworld_memory_channels", 48),
            )
        )
        patch = tuple(int(size) for size in self.patch_size)
        for name, scale in _MEMORY_TERMS:
            kernel = tuple(scale * size for size in patch)
            conv = nn.Conv3d(
                memory_channels, self.inner_dim, kernel_size=kernel, stride=kernel
            )
            setattr(self, f"patch_{name}", conv)
        state = hf_config.get(
            "gigaworld_state_stream", getattr(arch, "gigaworld_state_stream", None)
        )
        self.state_stream: Optional[StateStreamConfig] = None
        if state is not None:
            self.state_stream = StateStreamConfig.from_dict(dict(state))
            self.state_embedder = StateEmbedder(self.state_stream, self.inner_dim)
            self.state_head = StateHead(
                self.state_stream, self.inner_dim, float(arch.eps)
            )
        # GigaWorld keeps these in FP32 (its FP32_PARAMETER_PATTERNS); the loader
        # casts every checkpoint tensor to its parameter's dtype.
        self.condition_embedder.time_embedder.float()
        tables = [block.scale_shift_table for block in self.blocks]
        tables.append(self.norm_out.scale_shift_table)
        if self.state_stream is not None:
            tables.append(self.state_head.scale_shift_table)
        for table in tables:
            table.data = table.data.float()
        for parameter in self.parameters():
            parameter.missing_param_init = "error"

    def _embed_time(
        self, timesteps: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``[N]`` timesteps to the ``[N, D]`` embedding and the ``[N, 6, D]`` modulation."""
        embedder = self.condition_embedder
        temb = embedder.time_embedder(timesteps).to(dtype)
        return temb, embedder.time_modulation(temb).unflatten(-1, (6, -1))

    def _embed_memory(
        self, memory: LatentMemory, dtype: torch.dtype, size: tuple[int, int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Memory tokens (oldest term first) and their ``[B, M, 256]`` RoPE table."""
        tokens, rotary = [], []
        height, width = size[0] // 2, size[1] // 2
        for name, scale in _MEMORY_TERMS:
            latents = getattr(memory, name)
            if latents.ndim != 5 or tuple(latents.shape[-2:]) != tuple(size):
                raise ValueError(
                    f"Memory term {name} must be [B, C, T, {size[0]}, {size[1]}], "
                    f"got {tuple(latents.shape)}."
                )
            conv = getattr(self, f"patch_{name}")
            patched = conv(
                pad_for_3d_conv(latents.to(conv.weight.dtype), conv.kernel_size)
            )
            tokens.append(patched.flatten(2).transpose(1, 2).to(dtype))
            positions = _batch_positions(
                getattr(memory, f"{name}_positions"), latents.shape[0], latents.shape[2]
            )
            table = self.rope(
                frame_indices=positions,
                height=height,
                width=width,
                device=latents.device,
            )
            if scale > 1:
                pool = (scale,) * 3
                table = center_down_sample_3d(pad_for_3d_conv(table, pool), pool)
            rotary.append(table.flatten(2).transpose(1, 2))
        return torch.cat(tokens, dim=1), torch.cat(rotary, dim=1)

    def _state_rotary(self, positions: torch.Tensor) -> torch.Tensor:
        """``[B, F, 256]`` RoPE table of state tokens: time rotation only."""
        rope = self.rope
        rope._ensure_freqs_base(positions.device)
        angles = positions.float()[..., None] * rope._freqs_base_t
        angles = angles.repeat_interleave(2, dim=-1)
        ones = torch.ones(
            positions.shape + (rope.DY + rope.DX,),
            dtype=torch.float32,
            device=positions.device,
        )
        return torch.cat(
            [angles.cos(), ones, angles.sin(), torch.zeros_like(ones)], dim=-1
        )

    def forward(
        self,
        video: torch.Tensor,
        timesteps: torch.Tensor,
        text: torch.Tensor,
        video_positions: torch.Tensor,
        memory: Optional[LatentMemory] = None,
        state: Optional[StateInputs] = None,
        **kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict the flow velocity of the current window.

        Arguments and returns are those of
        :meth:`~rehearsal.world_models.gigaworld.components.transformer.GigaWorldTransformer.forward`.
        Runs inside SGLang's forward context (``set_forward_context``); with a
        forward batch the text K/V are computed once per request.

        Raises:
            RuntimeError: Gradients are enabled, or state tokens arrive without
                a state stream.
            ValueError: An input has the wrong shape.
        """
        if torch.is_grad_enabled():
            raise RuntimeError("the GigaWorld SGLang transformer is inference-only")
        batch, _, frames, height, width = video.shape
        if timesteps.ndim == 1:
            timesteps = timesteps[:, None].expand(batch, frames)
        if tuple(timesteps.shape) != (batch, frames):
            raise ValueError(
                f"timesteps must be [{batch}] or [{batch}, {frames}], got {tuple(timesteps.shape)}."
            )
        positions = _batch_positions(video_positions, batch, frames)
        dtype = text.dtype

        tokens = self.patch_embedding(video.to(self.patch_embedding.proj.weight.dtype))
        _, _, grid_t, grid_h, grid_w = tokens.shape
        tokens = tokens.flatten(2).transpose(1, 2).to(dtype)
        rotary = self.rope(
            frame_indices=positions, height=grid_h, width=grid_w, device=tokens.device
        )
        rotary = rotary.flatten(2).transpose(1, 2)
        num_memory = 0
        if memory is not None:
            memory_tokens, memory_rotary = self._embed_memory(
                memory, dtype, (height, width)
            )
            num_memory = memory_tokens.shape[1]
            tokens = torch.cat([memory_tokens, tokens], dim=1)
            rotary = torch.cat([memory_rotary, rotary], dim=1)
        num_video = grid_t * grid_h * grid_w
        state_frames = 0
        if state is not None:
            if self.state_stream is None:
                raise RuntimeError(
                    "state tokens need a transformer with a state stream"
                )
            state_frames = state.validate(batch, self.state_stream)
            state_positions = _batch_positions(state.positions, batch, state_frames)
            tokens = torch.cat([tokens, self.state_embedder(state).to(dtype)], dim=1)
            rotary = torch.cat([rotary, self._state_rotary(state_positions)], dim=1)

        # Slot 0 is timestep 0 for memory tokens; slot 1 + f is window frame f;
        # slot 1 + T + k is state token k.
        slot_values = [timesteps.new_zeros(batch, 1), timesteps]
        if state is not None:
            slot_values.append(state.timesteps.to(timesteps.dtype))
        slots = torch.cat(slot_values, dim=1)
        temb, modulation = self._embed_time(slots.flatten(), dtype)
        temb = temb.unflatten(0, (batch, -1))
        modulation = modulation.unflatten(0, (batch, -1))
        device = tokens.device
        slot_index = torch.cat(
            [
                torch.zeros(num_memory, dtype=torch.long, device=device),
                torch.arange(1, grid_t + 1, device=device).repeat_interleave(
                    grid_h * grid_w
                ),
                torch.arange(state_frames, device=device) + 1 + grid_t,
            ]
        )
        token_modulation = modulation[:, slot_index].contiguous()

        context = get_forward_context_or_none()
        key_values = self._get_cross_attn_key_values(
            text, None if context is None else context.forward_batch
        )
        current = num_video + state_frames
        tokens = tokens.contiguous()
        rotary = rotary.contiguous()
        text = text.contiguous()
        for block, key_value in zip(self.blocks, key_values):
            tokens = block(
                tokens,
                text,
                token_modulation,
                rotary,
                current,
                cross_attn_key_value=key_value,
            )

        video_slice = slice(num_memory, num_memory + num_video)
        hidden = self.norm_out(
            tokens[:, video_slice], temb[:, slot_index[video_slice]], num_video
        )
        hidden, _ = self.proj_out(hidden)
        pt, ph, pw = (int(size) for size in self.patch_size)
        hidden = hidden.reshape(batch, grid_t, grid_h, grid_w, pt, ph, pw, -1)
        hidden = hidden.permute(0, 7, 1, 4, 2, 5, 3, 6)
        video_out = hidden.flatten(6, 7).flatten(4, 5).flatten(2, 3)
        if state is None:
            return video_out
        state_slice = slice(num_memory + num_video, None)
        state_out = self.state_head(
            tokens[:, state_slice], temb[:, slot_index[state_slice]]
        )
        return video_out, state_out.masked_fill(~state.field_mask.to(torch.bool), 0)


EntryClass = GigaWorldHeliosTransformer
