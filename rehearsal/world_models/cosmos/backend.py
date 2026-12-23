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

"""Cosmos3 as a world-model backend."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omegaconf import open_dict

from rehearsal.core.specs import WorldModelSpec
from rehearsal.core.world_model import BaseWorldModel, WorldModelBackend

if TYPE_CHECKING:
    from rehearsal.serving.sglang.diffusion.launch import DiffusionClient, DiffusionSpec

#: Keys a recipe sets under ``world_model_env.model``.
REQUIRED_KEYS = ("checkpoint_dir", "cameras")


class CosmosBackend(WorldModelBackend):
    name = "cosmos"
    supports_data_parallelism = True

    def validate_embodiments(self, cfgs: Mapping[str, Any]) -> None:
        from .contracts import load_protocols

        first, *others = cfgs.values()
        model = first.world_model_env.model
        checkpoint = Path(model.checkpoint_dir).expanduser().resolve()
        for cfg in others:
            other = cfg.world_model_env.model
            if Path(other.checkpoint_dir).expanduser().resolve() != checkpoint:
                raise ValueError("One Cosmos engine requires the same checkpoint_dir.")
            if other.serving != model.serving:
                raise ValueError(
                    "One Cosmos engine requires identical serving settings."
                )

        missing = sorted(cfgs.keys() - load_protocols(checkpoint).keys())
        if missing:
            raise ValueError(f"Cosmos requires a joint serving contract for {missing}.")

    def embodiments_serving_spec(self, model_cfgs: Mapping[str, Any]) -> DiffusionSpec:
        """One scheduler reads the complete protocol table from the validated checkpoint."""
        return self.serving_spec(next(iter(model_cfgs.values())))

    def build_embodiments(
        self,
        model_cfgs: Mapping[str, Any],
        torch_dtype: Any = None,
        *,
        engine: DiffusionClient | None = None,
    ) -> dict[str, BaseWorldModel]:
        if engine is None:
            raise ValueError("Multi-embodiment Cosmos requires one shared engine.")
        return {
            name: self.build(cfg, torch_dtype, engine=engine)
            for name, cfg in model_cfgs.items()
        }

    def serving_spec(self, model_cfg: Any) -> DiffusionSpec:
        from rehearsal.world_models.cosmos.model import cosmos_serving_spec

        return cosmos_serving_spec(model_cfg)

    def build(
        self,
        model_cfg: Any,
        torch_dtype: Any = None,
        *,
        engine: DiffusionClient | None = None,
    ) -> BaseWorldModel:
        from rehearsal.world_models.cosmos.model import CosmosWorldModel

        del torch_dtype  # SGLang loads the DiT in bfloat16.
        return CosmosWorldModel(model_cfg, engine=engine)

    def runtime_cfg(self, cfg: Any, model_cfg: Any) -> Any:
        """Add the temporal and batching settings for Cosmos."""
        with open_dict(model_cfg):
            model_cfg.condition_length = int(cfg.world_model.condition_length)
            model_cfg.target_length = int(cfg.world_model.target_length)
            model_cfg.inference_micro_batch_size = int(
                cfg.world_model.inference_micro_batch_size
            )
        return model_cfg

    def validate_offline_cfg(self, cfg: Any, embodiment: Any) -> None:
        from rehearsal.world_models.cosmos.adapter import cosmos_embodiment
        from rehearsal.world_models.cosmos.model import (
            cosmos_serving_options,
            load_cosmos_contract,
        )

        model = cfg.world_model_env.model
        entry = cosmos_embodiment(model)
        if entry.embodiment != embodiment.name:
            raise ValueError(
                f"Cosmos embodiment {model.embodiment!r} serves "
                f"{entry.embodiment!r}, not {embodiment.name!r}."
            )
        for key in REQUIRED_KEYS:
            if model.get(key) in (None, ""):
                raise ValueError(f"Cosmos needs world_model_env.model.{key}.")
        cosmos_serving_options(model.serving)
        contract = load_cosmos_contract(model.checkpoint_dir, entry.embodiment)
        if contract["embodiment"] != entry.contract_embodiment:
            raise ValueError(
                f"The Cosmos checkpoint serves {contract['embodiment']!r}, "
                f"not {entry.contract_embodiment!r} ({embodiment.name})."
            )
        if entry.views(list(model.cameras)) != list(contract["views"]):
            raise ValueError(
                f"world_model_env.model.cameras must be the cameras of the "
                f"checkpoint's views {contract['views']}."
            )
        pad = model.view_padding_y
        if type(pad) is not int or pad < 0:
            raise ValueError("Cosmos view_padding_y must be a non-negative integer.")
        if pad:
            height, width = model.image_size
            if (height + 2 * pad, width) != (contract["height"], contract["width"]):
                raise ValueError(
                    "Cosmos image_size with view_padding_y on both sides must match "
                    f"the checkpoint's view size {[contract['height'], contract['width']]}."
                )
        # Cosmos conditions on the current frame and state only.
        if cfg.world_model.condition_length != 1:
            raise ValueError(
                "Cosmos conditions on one frame: set world_model.condition_length=1."
            )
        if cfg.world_model.target_length != contract["chunk_length"]:
            raise ValueError(
                f"The Cosmos checkpoint predicts {contract['chunk_length']} frames "
                "per chunk (world_model.target_length)."
            )
        for key in ("action_dim", "state_dim"):
            if getattr(entry, key) != contract[key]:
                raise ValueError(
                    f"The Cosmos checkpoint's {key} is {contract[key]}; "
                    f"{embodiment.name} sends {getattr(entry, key)}."
                )
        if cfg.world_model.num_images_in_input != len(model.cameras):
            raise ValueError("The world model reads every configured camera.")
        entry.validate(model, contract, Path(str(model.checkpoint_dir)))

    def spec(self, cfg: Any) -> WorldModelSpec:
        from rehearsal.world_models.cosmos.adapter import cosmos_embodiment

        model = cfg.world_model_env.model
        return WorldModelSpec(
            condition_length=int(cfg.world_model.condition_length),
            chunk_length=int(cfg.world_model.target_length),
            action_space=cosmos_embodiment(model).action_space,
            cameras=tuple(str(camera) for camera in model.cameras),
        )
