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

"""Saros as a world-model backend."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omegaconf import OmegaConf, open_dict

from rehearsal.core.specs import WorldModelSpec
from rehearsal.core.world_model import BaseWorldModel, WorldModelBackend

if TYPE_CHECKING:
    from rehearsal.serving.sglang.diffusion.launch import DiffusionClient, DiffusionSpec

#: What one SGLang engine fixes for every embodiment it serves: its weights,
#: sidecar and Wan components, its serving and batching, and the temporal
#: windows of its requests.
ENGINE_FILES = (
    "world_model_env.model.init_checkpoint",
    "world_model_env.model.saros_config_path",
    "world_model_env.model.vae_path",
    "world_model_env.model.text_encoder_path",
    "world_model_env.model.tokenizer_path",
)
ENGINE_SETTINGS = (
    "world_model_env.model.serving",
    "world_model.condition_length",
    "world_model.target_length",
)


def _engine_values(cfg: Any) -> dict[str, Any]:
    values = {
        key: str(Path(str(OmegaConf.select(cfg, key))).expanduser().resolve())
        for key in ENGINE_FILES
    }
    for key in ENGINE_SETTINGS:
        value = OmegaConf.select(cfg, key)
        values[key] = (
            OmegaConf.to_container(value, resolve=True)
            if OmegaConf.is_config(value)
            else value
        )
    return values


class SarosBackend(WorldModelBackend):
    name = "saros"
    supports_data_parallelism = True

    def serving_spec(self, model_cfg: Any) -> DiffusionSpec:
        from rehearsal.world_models.saros.bridge import saros_serving_spec

        return saros_serving_spec([model_cfg])

    def embodiments_serving_spec(self, model_cfgs: Mapping[str, Any]) -> DiffusionSpec:
        from rehearsal.world_models.saros.bridge import saros_serving_spec

        return saros_serving_spec(list(model_cfgs.values()))

    def build(
        self,
        model_cfg: Any,
        torch_dtype: Any = None,
        *,
        engine: DiffusionClient | None = None,
    ) -> BaseWorldModel:
        from rehearsal.world_models.saros.model import WanWorldModel

        del torch_dtype
        return WanWorldModel(model_cfg, engine=engine)

    def runtime_cfg(self, cfg: Any, model_cfg: Any) -> Any:
        """Add the temporal fields Saros derives from ``world_model``."""

        condition_length = int(cfg.world_model.condition_length)
        target_length = int(cfg.world_model.target_length)
        with open_dict(model_cfg):
            model_cfg.condition_length = condition_length
            model_cfg.target_length = target_length
            model_cfg.inference_micro_batch_size = (
                cfg.world_model.inference_micro_batch_size
            )
        return model_cfg

    def validate_offline_cfg(self, cfg: Any, embodiment: Any) -> None:
        from rehearsal.world_models.saros.contract import (
            saros_serving_options,
            validate_saros_config,
            validate_wan_rollout_sampling_config,
            validate_wan_temporal_config,
        )
        from rehearsal.world_models.saros.embodiments import saros_embodiment

        validate_wan_rollout_sampling_config(cfg)
        model = cfg.world_model_env.model
        saros_serving_options(model.serving)
        adapter = saros_embodiment(model)
        if adapter.embodiment != embodiment.name:
            raise ValueError(
                f"Saros embodiment {model.embodiment!r} serves "
                f"{adapter.embodiment!r}, not {embodiment.name!r}."
            )
        validate_saros_config(
            model,
            condition_length=cfg.world_model.condition_length,
            target_length=cfg.world_model.target_length,
        )
        if cfg.world_model.num_images_in_input != len(model.view_metadata):
            raise ValueError("The world model reads every configured view.")
        validate_wan_temporal_config(
            num_frames=cfg.world_model.condition_length + cfg.world_model.target_length,
            condition_frame_length=cfg.world_model.condition_length,
            chunk=cfg.world_model.target_length,
        )

    def validate_embodiments(self, cfgs: Mapping[str, Any]) -> None:
        """One SGLang engine serves every embodiment: the same checkpoint and
        sidecar, Wan assets, serving, batching and temporal windows. Each
        config's own check finds its domain in the sidecar, so the shared
        sidecar names every embodiment."""
        (first_name, first), *others = cfgs.items()
        expected = _engine_values(first)
        for name, cfg in others:
            values = _engine_values(cfg)
            differ = [key for key in expected if values[key] != expected[key]]
            if differ:
                raise ValueError(
                    "One Saros engine serves every embodiment; the configs of "
                    f"{first_name} and {name} differ in {differ}."
                )

    def build_embodiments(
        self,
        model_cfgs: Mapping[str, Any],
        torch_dtype: Any = None,
        *,
        engine: DiffusionClient | None = None,
    ) -> dict[str, BaseWorldModel]:
        """Build all embodiment adapters with one shared inference client."""
        if engine is None:
            raise ValueError("Multi-embodiment Saros requires one shared engine.")
        return {
            name: self.build(cfg, torch_dtype, engine=engine)
            for name, cfg in model_cfgs.items()
        }

    def spec(self, cfg: Any) -> WorldModelSpec:
        from rehearsal.world_models.saros.data import saros_cameras
        from rehearsal.world_models.saros.embodiments import saros_embodiment

        model = cfg.world_model_env.model
        return WorldModelSpec(
            condition_length=int(cfg.world_model.condition_length),
            chunk_length=int(cfg.world_model.target_length),
            action_space=saros_embodiment(model).action_space,
            cameras=saros_cameras(model.view_metadata),
        )
