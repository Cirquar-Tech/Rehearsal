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

"""The SGLang model directory of a served Saros checkpoint.

Imports neither Torch nor SGLang: the engine writes the directory before it
starts the server. The DiT configuration is Wan2.2-TI2V-5B's (the only backbone
Saros supports) plus the checkpoint's action/state conditioner configurations
from its sidecar; the VAE, UMT5 encoder and tokenizer are the diffusers-layout
Wan2.2-TI2V-5B assets, linked as they are; the scheduler is SGLang's
flow-matching Euler scheduler (the per-request shift and Saros' sigma grid are
set when a group is denoised). The DiT's weights are the portable checkpoint,
linked into ``transformer/``.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Mapping, Optional

from rehearsal.serving.sglang.diffusion import manifest as components

from ..world_model import SarosConfig
from .contract import PIPELINE_NAME, SarosServingAssets

#: ``ModelRegistry`` architecture (``transformer/config.json`` ``_class_name``).
SAROS_DIT_CLASS_NAME = "SarosWanTransformer3DModel"
#: Module and class SGLang imports lazily for :data:`SAROS_DIT_CLASS_NAME`.
SAROS_DIT_ENTRY = "rehearsal.world_models.saros.serving.dit:SarosWanTransformer3DModel"

#: Wan2.2-TI2V-5B in SGLang's ``WanVideoArchConfig`` terms; equals Saros'
#: ``WAN_22_TI2V_5B_DIT_CONFIG`` (tested).
WAN_22_TI2V_5B_SGLANG_ARCH: dict[str, Any] = {
    "patch_size": [1, 2, 2],
    "num_attention_heads": 24,
    "attention_head_dim": 128,
    "in_channels": 48,
    "out_channels": 48,
    "text_dim": 4096,
    "freq_dim": 256,
    "ffn_dim": 14336,
    "num_layers": 30,
    "eps": 1e-6,
    "cross_attn_norm": True,
    "qk_norm": "rms_norm_across_heads",
}

#: The pipeline's scheduler; ``shift`` and sigmas are set per group.
SCHEDULER_CONFIG: dict[str, Any] = {
    "_class_name": "FlowMatchEulerDiscreteScheduler",
    "_diffusers_version": components.DIFFUSERS_VERSION,
    "num_train_timesteps": 1000,
    "shift": 5.0,
}


def transformer_config(config: SarosConfig) -> dict[str, Any]:
    """``transformer/config.json`` of a checkpoint with this sidecar."""
    return {
        "_class_name": SAROS_DIT_CLASS_NAME,
        **WAN_22_TI2V_5B_SGLANG_ARCH,
        "saros_action_config": dict(config.action_model_config()),
        "saros_state_config": (
            dict(config.state_model_config()) if config.joint_state else None
        ),
        "saros_text_max_length": int(config.text.max_length),
    }


def write_model_directory(
    checkpoint: str | Path,
    config: SarosConfig,
    assets: SarosServingAssets,
    *,
    cache_root: Optional[str | Path] = None,
) -> AbstractContextManager[Path]:
    """Prepare the SGLang model directory serving ``checkpoint``.

    Args:
        checkpoint: The portable ``model.safetensors``.
        config: Its sidecar.
        assets: The diffusers-layout VAE, UMT5 and tokenizer.
        cache_root: Where model directories live
            (:func:`~rehearsal.serving.sglang.diffusion.manifest.default_cache_root`).

    Returns:
        A context manager yielding the engine's temporary model directory.
    """
    assets = assets.resolved()
    entries: Mapping[str, components.Component] = {
        "transformer": components.Component(
            "diffusers",
            SAROS_DIT_CLASS_NAME,
            config=transformer_config(config),
            files={"diffusion_pytorch_model.safetensors": str(checkpoint)},
        ),
        "vae": components.Component("diffusers", "AutoencoderKLWan", source=assets.vae),
        "text_encoder": components.Component(
            "transformers", "UMT5EncoderModel", source=assets.text_encoder
        ),
        "tokenizer": components.Component(
            "transformers", "T5TokenizerFast", source=assets.tokenizer
        ),
        "scheduler": components.Component(
            "diffusers",
            "FlowMatchEulerDiscreteScheduler",
            config=SCHEDULER_CONFIG,
            config_file="scheduler_config.json",
        ),
    }
    return components.write_model_directory(
        components.default_cache_root() if cache_root is None else cache_root,
        pipeline_class_name=PIPELINE_NAME,
        components=entries,
    )
