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

"""BAJIE: a single-arm mobile robot, its joint11 policy and EEF Saros dynamics.

Training only: there is no simulator.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from rehearsal.core.embodiment import Embodiment
from rehearsal.embodiments.bajie.saros_contract import CAMERAS


class BAJIEEmbodiment(Embodiment):
    name = "bajie"
    policy_action_dim = 11
    #: Right-arm joint targets, gripper, base forward velocity and yaw rate,
    #: lift velocity and head-pitch velocity (``actions.POLICY_ACTIONS``).
    policy_action_space = "joint11"
    #: ``eef_body12``: the joint targets' end-effector pose in ``arm_base_link``
    #: (``[x, y, z, qw, qx, qy, qz]``), then the policy's other five values.
    action_spaces = {"joint11": 11, "eef_body12": 12}
    cameras = CAMERAS

    def validate_offline_cfg(self, cfg: Any) -> None:
        from rehearsal.embodiments.bajie.contexts import validate_data

        validate_data(cfg.offline_data)
        if cfg.env.train.max_episode_steps != 0:
            raise ValueError("BAJIE horizons come from each recorded episode.")

    def offline_input_roots(self, cfg: Any) -> list[Path]:
        root = Path(cfg.offline_data.root).expanduser().resolve()
        return [root / task for task in cfg.offline_data.tasks]

    def build_context_dataset(
        self, data_cfg: Any, context_length: int, rollout_steps: int
    ) -> Any:
        from rehearsal.embodiments.bajie.contexts import BAJIEContextDataset

        return BAJIEContextDataset(
            data_cfg, context_length=context_length, rollout_steps=rollout_steps
        )

    def rubric_reward_class(self) -> type:
        from rehearsal.embodiments.bajie.rubric_reward import BAJIERubricRewardModel

        return BAJIERubricRewardModel

    def validate_rubric_reward(self, cfg: Any) -> None:
        from rehearsal.embodiments.bajie.rubric import RUBRICS

        RUBRICS.validate(cfg, self.rubric_reward_class())

    def action_converter(
        self, space: str, model_cfg: Any = None
    ) -> Callable[[Any], Any]:
        if space != "eef_body12":
            return super().action_converter(space, model_cfg)
        import torch

        from rehearsal.embodiments.bajie.actions import eef_body_rows
        from rehearsal.embodiments.bajie.kinematics import BAJIEKinematics

        kinematics = BAJIEKinematics(model_cfg["bajie_urdf_path"])

        def convert(actions: Any) -> torch.Tensor:
            rows = torch.as_tensor(actions).detach().cpu().float().numpy()
            return torch.from_numpy(
                eef_body_rows(kinematics.poses(rows[..., :6]), rows)
            )

        return convert
