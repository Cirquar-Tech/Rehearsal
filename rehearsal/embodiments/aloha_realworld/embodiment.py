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

"""Real-world Aloha: LeRobot v3 recordings and a qpos14 policy."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from rehearsal.core.embodiment import (
    Embodiment,
    TransitionLayout,
)
from rehearsal.embodiments.aloha_realworld.contexts import CAMERAS


class AlohaRealWorldEmbodiment(Embodiment):
    name = "realworld"
    policy_action_dim = 14
    cameras = CAMERAS
    #: Commanded joints per arm: six joints and the gripper, left arm first.
    policy_action_space = "joint14"
    #: ``eef_world16``: the commanded joints' URDF end-effector poses per arm,
    #: ``[x, y, z, qw, qx, qy, qz, gripper]`` in the slave base frame.
    action_spaces = {"joint14": 14, "eef_world16": 16}

    def action_converter(
        self, space: str, model_cfg: Any = None
    ) -> Callable[[Any], Any]:
        if space != "eef_world16":
            return super().action_converter(space, model_cfg)
        import torch

        from rehearsal.embodiments.aloha_realworld.kinematics import (
            AlohaForwardKinematics,
        )

        fk = AlohaForwardKinematics(model_cfg["realworld_urdf_path"])

        def convert(actions: Any) -> Any:
            joints = torch.as_tensor(actions).detach().cpu().float().numpy()
            poses = torch.from_numpy(fk.endposes_from_qpos(joints))
            return poses.reshape(*joints.shape[:-1], 16)

        return convert

    def transition_layout(self, cfg: Any) -> TransitionLayout:
        return TransitionLayout(
            cameras=CAMERAS,
            # Full-view PIL-bilinear copies; no crop, pad or colour change.
            image_size=(240, 320),
            resize=True,
            image_preprocessing="rgb_pil_bilinear_resize_v1",
            policy_state="policy_qpos14",
            world_model_state="wm_joint14",
            state_dim=14,
        )

    def transition_metadata(self, cfg: Any, *, chunk_idx: int) -> dict[str, Any]:
        from rehearsal.embodiments.aloha_realworld.contexts import (
            realworld_transition_state_schema,
        )

        return {
            "realworld_policy_state_source": "predicted_native_joint14_v1",
            "state_schema": realworld_transition_state_schema(chunk_idx=chunk_idx),
        }

    def validate_offline_cfg(self, cfg: Any) -> None:
        from rehearsal.embodiments.aloha_realworld.config import (
            validate_realworld_offline_cfg,
        )

        validate_realworld_offline_cfg(cfg)

    def rubric_reward_class(self) -> type:
        from rehearsal.embodiments.aloha_realworld.rubric_reward import (
            AlohaRealWorldRubricRewardModel,
        )

        return AlohaRealWorldRubricRewardModel

    def validate_rubric_reward(self, cfg: Any) -> None:
        from rehearsal.embodiments.aloha_realworld.rubric import RUBRICS

        RUBRICS.validate(cfg, self.rubric_reward_class())

    def offline_input_roots(self, cfg: Any) -> list[Path]:
        from rehearsal.embodiments.aloha_realworld.contexts import (
            validate_realworld_task_selection,
        )

        dataset_root = Path(str(cfg.offline_data.root)).expanduser().resolve()
        tasks = validate_realworld_task_selection(cfg.offline_data)
        return [dataset_root] + [
            (dataset_root / source.directory).resolve()
            for task in tasks
            for source in cfg.offline_data.task_sources[task]
        ]

    def build_context_dataset(
        self, data_cfg: Any, context_length: int, rollout_steps: int
    ) -> Any:
        del rollout_steps  # Failed episodes end at their recorded length.
        from rehearsal.embodiments.aloha_realworld.contexts import (
            RealWorldOfflineContextDataset,
        )

        return RealWorldOfflineContextDataset(data_cfg, context_length=context_length)
