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

"""Shared three-camera transforms for the Aloha and Unitree G1-D policies."""

from __future__ import annotations

import dataclasses
import pathlib

from openpi import transforms
from openpi.models.model import BaseModelConfig
from openpi.training.config import DataConfig, DataConfigFactory, ModelTransformFactory

from rehearsal.policies.openpi.policies import aloha_policy


@dataclasses.dataclass(frozen=True, kw_only=True)
class DualArmDataConfig(DataConfigFactory):
    """The delta mask covers every command, including absolute channels."""

    delta_mask: tuple[bool, ...]

    def create(
        self, assets_dirs: pathlib.Path, model_config: BaseModelConfig
    ) -> DataConfig:
        mask = self.delta_mask
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=transforms.Group(
                inputs=(aloha_policy.ThreeViewInputs(), transforms.DeltaActions(mask)),
                outputs=(
                    transforms.AbsoluteActions(mask),
                    aloha_policy.DualArmOutputs(len(mask)),
                ),
            ),
            model_transforms=ModelTransformFactory()(model_config),
        )
