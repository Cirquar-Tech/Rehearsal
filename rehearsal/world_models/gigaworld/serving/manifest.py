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

"""The SGLang model directory of a served GigaWorld checkpoint.

Imports neither Torch nor SGLang: the engine writes the directory before it
starts the server. The DiT configuration is the checkpoint's transformer and
state stream (``gigaworld_config.json``) in SGLang's Helios terms, with
``_class_name`` naming :class:`~rehearsal.world_models.gigaworld.serving.dit.GigaWorldHeliosTransformer`
and the portable ``model.safetensors`` linked as its weights; the VAE, UMT5
encoder and tokenizer are the GigaWorld-1 diffusers assets, linked as they
are; the scheduler is SGLang's ``FlowUniPCMultistepScheduler`` without shift,
stepped on GigaWorld's released sigma grid. No weight is copied or converted.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Mapping, Optional

from rehearsal.serving.sglang.diffusion import manifest as components

from ..config import GIGAWORLD_CONFIG_FILENAME, MODEL_FILENAME, GigaWorldConfig
from .contract import PIPELINE_NAME

#: ``ModelRegistry`` architecture (``transformer/config.json`` ``_class_name``).
DIT_CLASS_NAME = "GigaWorldHeliosTransformer"
#: Module and class SGLang imports lazily for :data:`DIT_CLASS_NAME`.
DIT_ENTRY = "rehearsal.world_models.gigaworld.serving.dit:GigaWorldHeliosTransformer"
#: Folders of the GigaWorld-1 diffusers assets the server loads.
ASSET_FOLDERS = ("vae", "text_encoder", "tokenizer")

#: The pipeline's scheduler: the sigmas GigaWorld releases are set per group
#: (:func:`~rehearsal.world_models.gigaworld.serving.stages.released_sigmas`), so no shift.
SCHEDULER_CONFIG: dict[str, Any] = {
    "_class_name": "FlowUniPCMultistepScheduler",
    "_diffusers_version": components.DIFFUSERS_VERSION,
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "use_dynamic_shifting": False,
}

#: Helios features GigaWorld-1 uses (and the ones it does not).
_HELIOS_FLAGS: dict[str, Any] = {
    "cross_attn_norm": True,
    "qk_norm": "rms_norm_across_heads",
    "guidance_cross_attn": True,
    "zero_history_timestep": True,
    "has_multi_term_memory_patch": True,
    "is_amplify_history": False,
}


def transformer_config(config: GigaWorldConfig) -> dict[str, Any]:
    """``transformer/config.json`` of a checkpoint with this sidecar."""
    model = config.model.transformer
    return {
        "_class_name": DIT_CLASS_NAME,
        "patch_size": list(model.patch_size),
        "num_attention_heads": model.num_attention_heads,
        "attention_head_dim": model.attention_head_dim,
        "in_channels": model.in_channels,
        "out_channels": model.out_channels,
        "text_dim": model.text_dim,
        "freq_dim": model.freq_dim,
        "ffn_dim": model.ffn_dim,
        "num_layers": model.num_layers,
        "eps": model.eps,
        "rope_dim": list(model.rope_dim),
        "rope_theta": model.rope_theta,
        "text_len": config.temporal.max_text_tokens,
        **_HELIOS_FLAGS,
        "gigaworld_memory_channels": model.memory_channels,
        "gigaworld_state_stream": config.model.state_stream.to_dict(),
    }


def checkpoint_directory(checkpoint: str | Path) -> Path:
    """The portable checkpoint directory of ``checkpoint`` (it or its ``model.safetensors``)."""
    path = Path(checkpoint).expanduser().resolve(strict=True)
    return path if path.is_dir() else path.parent


def write_model_directory(
    checkpoint: str | Path,
    assets: str | Path,
    *,
    cache_root: Optional[str | Path] = None,
) -> AbstractContextManager[Path]:
    """Prepare the SGLang model directory serving a portable GigaWorld checkpoint.

    Args:
        checkpoint: The checkpoint directory (``model.safetensors`` and
            ``gigaworld_config.json``) or its ``model.safetensors``.
        assets: GigaWorld-1 diffusers root holding ``vae/``, ``text_encoder/``
            and ``tokenizer/``.
        cache_root: Where model directories live
            (:func:`~rehearsal.serving.sglang.diffusion.manifest.default_cache_root`).

    Returns:
        A context manager yielding the engine's temporary model directory.

    Raises:
        FileNotFoundError: The checkpoint or an asset folder is missing.
    """
    directory = checkpoint_directory(checkpoint)
    weights = directory / MODEL_FILENAME
    if not weights.is_file():
        raise FileNotFoundError(f"{weights} is missing")
    config = GigaWorldConfig.load(directory / GIGAWORLD_CONFIG_FILENAME)
    assets = Path(assets).expanduser().resolve(strict=True)
    missing = [name for name in ASSET_FOLDERS if not (assets / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"{assets} lacks the GigaWorld-1 folders {missing}")
    entries: Mapping[str, components.Component] = {
        "transformer": components.Component(
            "diffusers",
            DIT_CLASS_NAME,
            config=transformer_config(config),
            files={"diffusion_pytorch_model.safetensors": str(weights)},
        ),
        "vae": components.Component(
            "diffusers", "AutoencoderKLWan", source=str(assets / "vae")
        ),
        "text_encoder": components.Component(
            "transformers", "UMT5EncoderModel", source=str(assets / "text_encoder")
        ),
        "tokenizer": components.Component(
            "transformers", "T5TokenizerFast", source=str(assets / "tokenizer")
        ),
        "scheduler": components.Component(
            "diffusers",
            "FlowUniPCMultistepScheduler",
            config=SCHEDULER_CONFIG,
            config_file="scheduler_config.json",
        ),
    }
    return components.write_model_directory(
        components.default_cache_root() if cache_root is None else cache_root,
        pipeline_class_name=PIPELINE_NAME,
        components=entries,
    )
