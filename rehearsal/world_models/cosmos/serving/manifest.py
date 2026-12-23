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

"""The SGLang model directory of a served Cosmos3 world-model checkpoint.

Imports neither Torch nor SGLang: the engine writes the directory before it
starts the server. The directory links the components of a converted
checkpoint (:mod:`rehearsal.world_models.cosmos.config`) as they are, with two generated
entries:

* ``transformer/config.json`` is the checkpoint's own with ``_class_name``
  naming :class:`~rehearsal.world_models.cosmos.serving.dit.CosmosWMTransformer`, the
  subclass registered in SGLang's ``ModelRegistry``; the weight shards and their
  index are linked beside it;
* the scheduler is SGLang's ``FlowUniPCMultistepScheduler`` with the settings
  the in-process sampler builds it with (1000 training timesteps, shift 1, no
  dynamic shifting); the per-request shift is set when a group is denoised.
  The checkpoint's own ``scheduler/`` describes the base model's text-to-video
  sampler and is not used.

No weight is copied or converted.
"""

from __future__ import annotations

import json
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Mapping, Optional

from rehearsal.serving.sglang.diffusion import manifest as components

from .contract import PIPELINE_NAME

#: ``ModelRegistry`` architecture (``transformer/config.json`` ``_class_name``).
DIT_CLASS_NAME = "CosmosWMTransformer"
#: Module and class SGLang imports lazily for :data:`DIT_CLASS_NAME`.
DIT_ENTRY = "rehearsal.world_models.cosmos.serving.dit:CosmosWMTransformer"

#: The pipeline's scheduler, as ``UniPCSampler`` constructs it in-process.
SCHEDULER_CONFIG: dict[str, Any] = {
    "_class_name": "FlowUniPCMultistepScheduler",
    "_diffusers_version": components.DIFFUSERS_VERSION,
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "use_dynamic_shifting": False,
}


def transformer_config(checkpoint: str | Path) -> dict[str, Any]:
    """The converted checkpoint's ``transformer/config.json`` naming :data:`DIT_CLASS_NAME`."""
    config = json.loads((Path(checkpoint) / "transformer" / "config.json").read_text())
    return {**config, "_class_name": DIT_CLASS_NAME}


def write_model_directory(
    checkpoint: str | Path, *, cache_root: Optional[str | Path] = None
) -> AbstractContextManager[Path]:
    """Prepare the SGLang model directory serving a converted checkpoint.

    Args:
        checkpoint: The converted diffusers-layout checkpoint directory.
        cache_root: Where model directories live
            (:func:`~rehearsal.serving.sglang.diffusion.manifest.default_cache_root`).

    Returns:
        A context manager yielding the engine's temporary model directory.

    Raises:
        FileNotFoundError: The checkpoint lacks a component or transformer weights.
    """
    checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    index = json.loads((checkpoint / "model_index.json").read_text())
    transformer = checkpoint / "transformer"
    weights = {
        path.name: str(path)
        for path in sorted(transformer.iterdir())
        if path.is_file() and path.name != "config.json"
    }
    if not any(name.endswith(".safetensors") for name in weights):
        raise FileNotFoundError(f"{transformer} holds no safetensors weights")
    entries: Mapping[str, components.Component] = {
        "transformer": components.Component(
            "diffusers",
            DIT_CLASS_NAME,
            config=transformer_config(checkpoint),
            files=weights,
        ),
        "vae": components.Component(*index["vae"], source=str(checkpoint / "vae")),
        "text_tokenizer": components.Component(
            *index["text_tokenizer"], source=str(checkpoint / "text_tokenizer")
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
