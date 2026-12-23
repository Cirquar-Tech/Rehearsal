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

"""Bind Saros window preparation and decoding to SGLang's DiT and VAE.

SGLang places and manages the weights. The runtime keeps the checkpoint schema
and handles pixel conversion, camera geometry, state encoding and decoding.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch

from rehearsal.serving.sglang.diffusion.wan_vae import WanLatentCodec

from ..pipelines.world_model import SarosPipeline
from ..world_model import SarosConfig


class SarosServingRuntime(SarosPipeline):
    """A weightless ``SarosPipeline`` whose VAE and DiT are SGLang components.

    Args:
        world_model_config: The served checkpoint's validated sidecar
            for the world model.
        transformer: The pipeline's loaded SGLang Saros DiT.
        vae: The pipeline's loaded SGLang ``AutoencoderKLWan``.
        device: Device of intermediate tensors.
        performance: VAE encode/decode micro-batch sizes.
    """

    def __init__(
        self,
        world_model_config: SarosConfig,
        *,
        transformer: torch.nn.Module,
        vae: torch.nn.Module,
        device: str | torch.device,
        performance: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(device=device, torch_dtype=torch.bfloat16)
        self.world_model_config = world_model_config
        # SGLang owns both modules and controls their device placement.
        options = dict(performance or {})
        codec = WanLatentCodec(
            vae,
            encode_micro_batch=options.pop("vae_encode_micro_batch_size", 4),
            decode_micro_batch=options.pop("vae_decode_micro_batch_size", 1),
        )
        if options:
            raise ValueError(f"Unknown Saros performance options: {sorted(options)}")
        object.__setattr__(self, "dit", transformer)
        self.codec = codec
        self.eval()

    @property
    def transformer(self) -> torch.nn.Module:
        """The SGLang Saros DiT."""
        return self.__dict__["dit"]
