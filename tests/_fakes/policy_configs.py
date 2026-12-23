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

"""Small external OpenPI configs for checking the embodiment adapters."""

from dataclasses import replace

from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.training.config import AssetsConfig, DataConfig, TrainConfig

from rehearsal.policies.openpi.contracts import CheckpointContract
from rehearsal.policies.openpi.dataconfig import OpenPIConfig
from rehearsal.policies.openpi.dataconfig.bajie_dataconfig import BAJIEDataConfig
from rehearsal.policies.openpi.dataconfig.realworld_aloha_dataconfig import (
    DualArmDataConfig,
)
from rehearsal.policies.openpi.dataconfig.robocasa_dataconfig import RoboCasaDataConfig


def _policy(body, width, factory, *, mask=None, bounded=False, quantiles=True):
    asset = f"test_{body}"
    stats = f"assets/{asset}/norm_stats.json"
    data = factory(
        repo_id=asset,
        base_config=DataConfig(prompt_from_task=True),
        assets=AssetsConfig(asset_id=asset),
        **({"delta_mask": transforms.make_bool_mask(*mask)} if mask else {}),
    )
    return OpenPIConfig(
        train=TrainConfig(
            name=asset,
            model=Pi0Config(pi05=True, action_horizon=20, discrete_state_input=True),
            data=data,
        ),
        checkpoint=CheckpointContract(
            embodiment=body,
            norm_stats=stats,
            stats_dim=width,
            stats_keys=("mean", "std", "q01", "q99") if quantiles else ("mean", "std"),
            positive_std=not bounded and quantiles,
            image_resolution=(224, 224),
            bounded_actions=bounded,
            config_json=None
            if quantiles
            else {
                "normalization": {"file": stats, "use_quantile_norm": False},
            },
        ),
    )


realworld = _policy("realworld", 14, DualArmDataConfig, mask=(6, -1, 6, -1))
unitree = _policy("unitree", 19, DualArmDataConfig, mask=(7, -1, 7, -4))
bajie = _policy("bajie", 11, BAJIEDataConfig, bounded=True)
robocasa = _policy("robocasa", 32, RoboCasaDataConfig, quantiles=False)

# External robots reuse these checkpoints with the same statistics and transforms.
arm_a = replace(realworld, checkpoint=replace(realworld.checkpoint, embodiment="arm_a"))
arm_b = replace(bajie, checkpoint=replace(bajie.checkpoint, embodiment="arm_b"))
