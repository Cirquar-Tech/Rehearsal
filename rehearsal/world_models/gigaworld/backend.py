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

"""GigaWorld-1 as a world-model backend."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omegaconf import open_dict

from rehearsal.core.observation import CAMERA_KEY_PREFIX
from rehearsal.core.specs import WorldModelSpec
from rehearsal.core.world_model import BaseWorldModel, WorldModelBackend

if TYPE_CHECKING:
    from rehearsal.serving.sglang.diffusion.launch import DiffusionClient, DiffusionSpec

#: Keys a recipe sets under ``world_model_env.model``.
REQUIRED_KEYS = ("checkpoint_dir", "assets_dir", "cameras")


class GigaWorldBackend(WorldModelBackend):
    name = "gigaworld"
    supports_data_parallelism = True

    def validate_embodiments(self, cfgs: Mapping[str, Any]) -> None:
        """All adapters share one checkpoint, its encoders and its scheduler."""
        (first_name, first), *others = cfgs.items()
        reference = first.world_model_env.model
        for name, cfg in others:
            model = cfg.world_model_env.model
            for key in ("checkpoint_dir", "assets_dir"):
                if (
                    Path(model[key]).expanduser().resolve()
                    != Path(reference[key]).expanduser().resolve()
                ):
                    raise ValueError(
                        f"GigaWorld {key} differs for {first_name} and {name}."
                    )
            if model.serving != reference.serving:
                raise ValueError(
                    "One GigaWorld engine requires identical serving settings."
                )

    def embodiments_serving_spec(self, model_cfgs: Mapping[str, Any]) -> DiffusionSpec:
        """The engine reads all renderers and registry entries from the shared sidecar."""
        return self.serving_spec(next(iter(model_cfgs.values())))

    def build_embodiments(
        self,
        model_cfgs: Mapping[str, Any],
        torch_dtype: Any = None,
        *,
        engine: DiffusionClient | None = None,
    ) -> dict[str, BaseWorldModel]:
        if engine is None:
            raise ValueError("Multi-embodiment GigaWorld requires one shared engine.")
        return {
            name: self.build(cfg, torch_dtype, engine=engine)
            for name, cfg in model_cfgs.items()
        }

    def serving_spec(self, model_cfg: Any) -> DiffusionSpec:
        from rehearsal.world_models.gigaworld.model import gigaworld_serving_spec

        return gigaworld_serving_spec(model_cfg)

    def build(
        self,
        model_cfg: Any,
        torch_dtype: Any = None,
        *,
        engine: DiffusionClient | None = None,
    ) -> BaseWorldModel:
        from rehearsal.world_models.gigaworld.model import GigaWorldWorldModel

        del torch_dtype  # SGLang loads the DiT in bfloat16.
        return GigaWorldWorldModel(model_cfg, engine=engine)

    def runtime_cfg(self, cfg: Any, model_cfg: Any) -> Any:
        """Add the temporal and batching settings for GigaWorld."""
        with open_dict(model_cfg):
            model_cfg.condition_length = int(cfg.world_model.condition_length)
            model_cfg.target_length = int(cfg.world_model.target_length)
            model_cfg.inference_micro_batch_size = int(
                cfg.world_model.inference_micro_batch_size
            )
        return model_cfg

    def validate_offline_cfg(self, cfg: Any, embodiment: Any) -> None:
        from rehearsal.world_models.gigaworld.adapter import gigaworld_embodiment
        from rehearsal.world_models.gigaworld.model import (
            gigaworld_serving_options,
            load_gigaworld_config,
            load_sidecar,
            resolve_state_transform,
        )
        from rehearsal.world_models.saros.contract import resolve_embodiment

        model = cfg.world_model_env.model
        entry = gigaworld_embodiment(model)
        if entry.embodiment != embodiment.name:
            raise ValueError(
                f"GigaWorld embodiment {model.embodiment!r} serves "
                f"{entry.embodiment!r}, not {embodiment.name!r}."
            )
        for key in REQUIRED_KEYS:
            if model.get(key) in (None, ""):
                raise ValueError(f"GigaWorld needs world_model_env.model.{key}.")
        domain = model.get("domain")
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError(
                "Set world_model_env.model.domain to a GigaWorld checkpoint "
                "embodiment name or dataset."
            )
        gigaworld_serving_options(model.serving)
        resolve_state_transform(model.state_transform)
        config = load_gigaworld_config(model.checkpoint_dir)
        try:
            index = config.resolve(domain)
        except KeyError as error:
            raise ValueError(
                f"The GigaWorld checkpoint serves no embodiment {domain!r}."
            ) from error
        spec = config.embodiments.get(index)
        control = config.controls[index]
        temporal = config.temporal
        keys = [f"{CAMERA_KEY_PREFIX}{camera}" for camera in model.cameras]
        if keys != list(control.camera_keys):
            raise ValueError(
                "world_model_env.model.cameras must be the checkpoint's views "
                f"{list(control.camera_keys)} in order."
            )
        if cfg.world_model.condition_length != temporal.condition_states:
            raise ValueError(
                f"GigaWorld conditions on {temporal.condition_states} states: set "
                f"world_model.condition_length={temporal.condition_states}."
            )
        if cfg.world_model.target_length != temporal.prediction_frames:
            raise ValueError(
                f"The GigaWorld checkpoint predicts {temporal.prediction_frames} "
                "frames per chunk (world_model.target_length)."
            )
        # The memory is encoded from the recorded history, as in training.
        history = cfg.offline_data.history_frames
        if history != temporal.history_frames:
            raise ValueError(
                f"GigaWorld encodes its memory from {temporal.history_frames} recorded "
                f"frames: set offline_data.history_frames={temporal.history_frames} "
                f"(an embodiment whose contexts carry history), got {history!r}."
            )
        for label, sent, served in (
            ("action", entry.action_dim, spec.action.dim),
            ("native state", entry.state_dim, spec.state.dim),
            ("reference", entry.reference_dim, control.render.reference_dim),
        ):
            if sent != served:
                raise ValueError(
                    f"The GigaWorld checkpoint's {label} width is {served}; "
                    f"{embodiment.name} sends {sent}."
                )
        # Frames of another size are resized to the served views by the model.
        if cfg.world_model.num_images_in_input != len(model.cameras):
            raise ValueError("The world model reads every configured camera.")
        entry.validate(
            model,
            resolve_embodiment(load_sidecar(model.checkpoint_dir), domain),
        )

    def spec(self, cfg: Any) -> WorldModelSpec:
        from rehearsal.world_models.gigaworld.adapter import gigaworld_embodiment

        model = cfg.world_model_env.model
        return WorldModelSpec(
            condition_length=int(cfg.world_model.condition_length),
            chunk_length=int(cfg.world_model.target_length),
            action_space=gigaworld_embodiment(model).action_space,
            cameras=tuple(str(camera) for camera in model.cameras),
        )
