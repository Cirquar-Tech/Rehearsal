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

"""Saros request and latent processing. SGLang owns the model components."""

from __future__ import annotations

from pathlib import Path

import torch

from ..world_model import SAROS_CONFIG_VERSION, SarosConfig
from ._world_model.encoding import EncodingMixin
from ._world_model.inference import InferenceMixin
from ._world_model.requests import RequestMixin


class SarosPipeline(EncodingMixin, RequestMixin, InferenceMixin, torch.nn.Module):
    height_division_factor = width_division_factor = 16

    def __init__(self, device, torch_dtype):
        super().__init__()
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype

    @property
    def joint_state_enabled(self) -> bool:
        return self.world_model_config.joint_state

    @staticmethod
    def _load_world_config(value: SarosConfig | str | Path) -> SarosConfig:
        config = value if isinstance(value, SarosConfig) else SarosConfig.load(value)
        if config.backbone != "Wan2.2-TI2V-5B":
            raise ValueError(f"Unsupported Saros backbone {config.backbone!r}")
        if config.version != SAROS_CONFIG_VERSION:
            raise ValueError(
                f"Expected a v{SAROS_CONFIG_VERSION} Saros sidecar, got v{config.version}"
            )
        return config
