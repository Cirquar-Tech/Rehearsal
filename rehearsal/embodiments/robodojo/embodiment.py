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

"""Training-only RoboDojo with joint14 actions and optional world-frame FK."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from rehearsal.core.embodiment import Embodiment

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
NATIVE_STATE = "robodojo_native_eef"


def validate_base_transforms(bases: Mapping[str, Any]) -> None:
    """Both arm bases are rigid transforms into the same world frame."""
    if not isinstance(bases, Mapping) or set(bases) != {"left", "right"}:
        raise ValueError("RoboDojo requires left and right base transforms.")
    for arm, value in bases.items():
        matrix = np.asarray(value, dtype=np.float64)
        if (
            matrix.shape != (4, 4)
            or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1)
        ):
            raise ValueError(f"Invalid {arm} base transform.")


class RoboDojoEmbodiment(Embodiment):
    name = "robodojo"
    policy_action_dim = 14
    policy_action_space = "joint14"
    action_spaces: ClassVar[dict[str, int]] = {"joint14": 14, "eef_world16": 16}
    cameras = CAMERAS

    def validate_offline_cfg(self, cfg: Any) -> None:
        from rehearsal.embodiments.robodojo.contexts import validate_data

        validate_data(cfg.offline_data)
        if cfg.runner.eval_at_start or cfg.runner.imagined_eval_interval:
            raise ValueError(
                "RoboDojo supports training only; all evaluation intervals must be zero."
            )
        if cfg.env.train.max_episode_steps != 0:
            raise ValueError("RoboDojo horizons come from each recorded episode.")

    def offline_input_roots(self, cfg: Any) -> list[Path]:
        return [
            Path(cfg.offline_data.root) / source for source in cfg.offline_data.sources
        ]

    def build_context_dataset(
        self, data_cfg: Any, context_length: int, rollout_steps: int
    ) -> Any:
        from rehearsal.embodiments.robodojo.contexts import RoboDojoContextDataset

        return RoboDojoContextDataset(
            data_cfg, context_length=context_length, rollout_steps=rollout_steps
        )

    def rubric_reward_class(self) -> type:
        from rehearsal.embodiments.robodojo.rubric_reward import (
            RoboDojoRubricRewardModel,
        )

        return RoboDojoRubricRewardModel

    def validate_rubric_reward(self, cfg: Any) -> None:
        from rehearsal.embodiments.robodojo.rubric import RUBRICS

        RUBRICS.validate(cfg, self.rubric_reward_class())

    def action_converter(
        self, space: str, model_cfg: Any = None
    ) -> Callable[[Any], Any]:
        if space != "eef_world16":
            return super().action_converter(space, model_cfg)
        from rehearsal.embodiments.robodojo.kinematics import RoboDojoKinematics

        if model_cfg is None or not {
            "robodojo_urdf_path",
            "robodojo_base_transforms",
        } <= set(model_cfg):
            raise ValueError(
                "RoboDojo eef_world16 requires robodojo_urdf_path and "
                "robodojo_base_transforms in world_model_env.model."
            )
        bases = model_cfg["robodojo_base_transforms"]
        validate_base_transforms(bases)
        kinematics = RoboDojoKinematics(
            {
                "urdf_path": Path(model_cfg["robodojo_urdf_path"]).expanduser(),
                "base_transforms": bases,
            }
        )
        return kinematics.targets
