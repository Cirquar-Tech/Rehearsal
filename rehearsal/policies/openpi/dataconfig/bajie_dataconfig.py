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

"""Input and output transforms for a BAJIE π0.5 policy.

The six arm joints are delta-encoded against the current state and decoded
back after sampling; the gripper and the four body commands stay as they are.
The state is quantile-normalized; the actions come back from their bounded
min/max (the checkpoint contract's ``bounded_actions``).
"""

from __future__ import annotations

import dataclasses
import pathlib

from openpi import transforms
from openpi.models.model import BaseModelConfig
from openpi.training.config import DataConfig, DataConfigFactory, ModelTransformFactory

from rehearsal.policies.openpi.policies import bajie_policy


@dataclasses.dataclass(frozen=True)
class BAJIEDataConfig(DataConfigFactory):
    """BAJIE's head and right-wrist cameras and state11 for pi0.5."""

    def create(
        self, assets_dirs: pathlib.Path, model_config: BaseModelConfig
    ) -> DataConfig:
        mask = transforms.make_bool_mask(6, -(bajie_policy.BAJIE_ACTION_DIM - 6))
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=transforms.Group(
                inputs=(bajie_policy.BAJIEInputs(), transforms.DeltaActions(mask)),
                outputs=(
                    transforms.AbsoluteActions(mask),
                    bajie_policy.BAJIEOutputs(),
                ),
            ),
            model_transforms=ModelTransformFactory()(model_config).push(
                inputs=[bajie_policy.BAJIEFloat32()]
            ),
        )
