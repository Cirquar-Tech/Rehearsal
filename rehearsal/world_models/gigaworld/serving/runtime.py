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

"""GigaWorld's request, memory and decoding code on SGLang's model components.

:class:`GigaWorldServingRuntime` is a :class:`~rehearsal.world_models.gigaworld.pipeline.GigaWorldPipeline`
without weights of its own. It runs GigaWorld's world-model logic (request
validation, condition states, control-video rendering, memory encoding and
assembly, denoising inputs and noise, the transformer inputs of every step,
decoding into frames, native states and the updated memory) while every model
computation runs on the components the SGLang pipeline loaded: the VAE (through
:class:`~rehearsal.world_models.gigaworld.serving.codec.SGLangVideoCodec`) and the DiT
(:class:`~rehearsal.world_models.gigaworld.serving.dit.GigaWorldHeliosTransformer`). Text
encoding and denoising run in their own pipeline stages.
"""

from __future__ import annotations

import torch

from ..config import GigaWorldConfig
from ..memory import MemoryLayout
from ..pipeline import GigaWorldPipeline
from .codec import SGLangVideoCodec


class GigaWorldServingRuntime(GigaWorldPipeline):
    """A weightless ``GigaWorldPipeline`` whose DiT and VAE are SGLang components.

    Args:
        config: The served checkpoint's validated sidecar.
        transformer: The pipeline's loaded SGLang GigaWorld DiT.
        vae: The pipeline's SGLang VAE codec.
        dtype: Compute dtype of the transformer inputs.

    Raises:
        ValueError: The DiT's state stream or the VAE's channels disagree with
            the configuration.
    """

    def __init__(
        self,
        config: GigaWorldConfig,
        *,
        transformer: torch.nn.Module,
        vae: SGLangVideoCodec,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        # GigaWorldPipeline.__init__ compares the transformer with GigaWorld's
        # own module tree; the SGLang DiT carries its architecture in SGLang's
        # configuration, so the checks that apply are made here.
        if transformer.state_stream != config.model.state_stream:
            raise ValueError(
                "the SGLang DiT's state stream differs from the configuration"
            )
        if vae.channels != config.model.transformer.out_channels:
            raise ValueError("VAE latent channels differ from the transformer's")
        self.config = config
        self.transformer = transformer
        self.vae = vae
        self.text_encoder = None
        self.dtype = dtype
        temporal = config.temporal
        self.layout = MemoryLayout(
            temporal.memory_long, temporal.memory_mid, temporal.memory_short
        )
