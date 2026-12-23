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

"""OpenPI training configurations paired with their checkpoint requirements."""

from __future__ import annotations

import dataclasses
from functools import cache
from pathlib import Path
from typing import Any

from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.training.config import AssetsConfig, DataConfig, TrainConfig

from rehearsal.policies.openpi.contracts import CheckpointContract
from rehearsal.policies.openpi.dataconfig.realworld_aloha_dataconfig import (
    DualArmDataConfig,
)
from rehearsal.registry import resolve


@dataclasses.dataclass(frozen=True)
class OpenPIConfig:
    """An OpenPI training config and the checkpoint its transforms consume."""

    train: TrainConfig
    checkpoint: CheckpointContract

    def __post_init__(self) -> None:
        asset_id = self.train.data.assets.asset_id
        if (
            not asset_id
            or self.checkpoint.norm_stats != f"assets/{asset_id}/norm_stats.json"
        ):
            raise ValueError("OpenPI asset_id and checkpoint norm_stats must match.")


ROBODOJO = "pi05_robodojo"


@cache
def _robodojo() -> OpenPIConfig:
    model = Pi0Config(pi05=True, action_horizon=20, discrete_state_input=True)
    return OpenPIConfig(
        train=TrainConfig(
            name=ROBODOJO,
            model=model,
            data=DualArmDataConfig(
                delta_mask=transforms.make_bool_mask(6, -1, 6, -1),
                repo_id=ROBODOJO,
                base_config=DataConfig(prompt_from_task=True),
                assets=AssetsConfig(asset_id=ROBODOJO),
            ),
        ),
        checkpoint=CheckpointContract(
            embodiment="robodojo",
            image_resolution=(224, 224),
            norm_stats=f"assets/{ROBODOJO}/norm_stats.json",
            stats_dim=14,
            stats_keys=("mean", "std", "q01", "q99"),
            positive_std=False,
            config_json={
                "action_dim": model.action_dim,
                "action_horizon": model.action_horizon,
                "precision": "float32",
                "paligemma_variant": model.paligemma_variant,
                "action_expert_variant": model.action_expert_variant,
                "source_config": ROBODOJO,
                "image_resolution": [224, 224],
                "discrete_state_input": model.discrete_state_input,
            },
        ),
    )


CONFIGS = {ROBODOJO: _robodojo}


def resolve_config(name: str) -> OpenPIConfig:
    """Resolve a built-in name or a module attribute holding an OpenPIConfig."""
    config = resolve(name, registry=CONFIGS, kind="OpenPI config")
    if not isinstance(config, OpenPIConfig):
        raise ValueError(f"{name!r} must refer to an OpenPIConfig.")
    return config


def get_openpi_config(
    config_name: str,
    model_path: str | None = None,
    data_kwargs: dict[str, Any] | None = None,
) -> TrainConfig:
    """The config ``config_name``, its assets (normalization statistics) and
    weights rooted at ``model_path`` when given, and its data config with
    ``data_kwargs`` replaced."""
    config = resolve_config(config_name).train
    if model_path is not None:
        data = dataclasses.replace(
            config.data,
            # OpenPI SFT checkpoints keep normalization statistics under assets/.
            assets=dataclasses.replace(
                config.data.assets, assets_dir=str(Path(model_path) / "assets")
            ),
        )
        config = dataclasses.replace(config, data=data, pytorch_weight_path=model_path)
    if data_kwargs is not None:
        config = dataclasses.replace(
            config, data=dataclasses.replace(config.data, **data_kwargs)
        )
    return config
