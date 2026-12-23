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

"""RoboCasa SFT transforms and checkpoint-local z-score stats."""

import dataclasses
from pathlib import Path

from openpi import transforms
from openpi.models.model import BaseModelConfig
from openpi.training.config import DataConfig, DataConfigFactory, ModelTransformFactory

from rehearsal.policies.openpi.policies.robocasa_policy import (
    RoboCasaInputs,
    RoboCasaOutputs,
)


@dataclasses.dataclass(frozen=True)
class RoboCasaDataConfig(DataConfigFactory):
    """Use original observation names, all three cameras and padded z-score data."""

    def create(self, assets_dirs: Path, model_config: BaseModelConfig) -> DataConfig:
        from rehearsal.policies.openpi.contracts import openpi_tokenizer_path

        openpi_tokenizer_path()
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            # OpenPI's generic PI05 factory defaults to quantile normalization.
            # This checkpoint explicitly used z-score and has no q01/q99.
            use_quantile_norm=False,
            repack_transforms=transforms.Group(),
            data_transforms=transforms.Group(
                inputs=[RoboCasaInputs()], outputs=[RoboCasaOutputs()]
            ),
            model_transforms=ModelTransformFactory()(model_config),
        )
