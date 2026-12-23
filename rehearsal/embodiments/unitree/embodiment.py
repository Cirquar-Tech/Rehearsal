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

"""Unitree G1-D with Dex1 grippers and the mobile policy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rehearsal.core.embodiment import Embodiment

ROBOT_MODEL = "Unitree G1-D"
CAMERAS = ("head_left", "head_right", "wrist_left", "wrist_right")


class UnitreeEmbodiment(Embodiment):
    name = "unitree"
    cameras = CAMERAS
    policy_action_space = "unitree19"
    policy_action_dim = 19
    action_spaces = {policy_action_space: policy_action_dim}

    def policy_states(self, cfg: Any, observation: dict) -> Any:
        from rehearsal.embodiments.unitree.actions import policy_states

        return policy_states(observation["states"])

    def validate_offline_cfg(self, cfg: Any) -> None:
        from rehearsal.embodiments.unitree.config import validate_unitree_offline_cfg

        validate_unitree_offline_cfg(cfg)

    def offline_input_roots(self, cfg: Any) -> list[Path]:
        root = Path(cfg.offline_data.root).expanduser().resolve()
        return [root / f"{task}_clean" for task in cfg.offline_data.tasks]

    def build_context_dataset(
        self, data_cfg: Any, context_length: int, rollout_steps: int
    ) -> Any:
        from rehearsal.embodiments.unitree.contexts import UnitreeOfflineContextDataset

        return UnitreeOfflineContextDataset(
            data_cfg, context_length=context_length, rollout_steps=rollout_steps
        )

    def rubric_reward_class(self) -> type:
        from rehearsal.embodiments.unitree.rubric_reward import UnitreeRubricRewardModel

        return UnitreeRubricRewardModel

    def validate_rubric_reward(self, cfg: Any) -> None:
        from rehearsal.embodiments.unitree.rubric import RUBRICS

        RUBRICS.validate(cfg, self.rubric_reward_class())
