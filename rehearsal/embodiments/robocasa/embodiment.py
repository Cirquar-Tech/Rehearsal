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

"""RoboCasa: LeRobot v3 rollouts, official window40 anchors and an OSC12 policy."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from rehearsal.core.embodiment import (
    Embodiment,
    TransitionLayout,
)
from rehearsal.embodiments.robocasa.saros_contract import ACTION_PROTOCOL, CAMERAS


class RoboCasaEmbodiment(Embodiment):
    name = "robocasa"
    policy_action_dim = 12
    cameras = CAMERAS
    #: Raw OSC12 controller inputs: eef xyz and rotvec, gripper, base and torso, mode.
    policy_action_space = "osc12"
    #: ``executed_osc12``: the rows the simulator executes (gripper and base
    #: mode snapped to -1/+1).
    action_spaces = {"osc12": 12, "executed_osc12": 12}

    def action_converter(
        self, space: str, model_cfg: Any = None
    ) -> Callable[[Any], Any]:
        if space != "executed_osc12":
            return super().action_converter(space, model_cfg)
        from rehearsal.embodiments.robocasa.actions import executed_osc12

        return executed_osc12

    def validate_offline_cfg(self, cfg: Any) -> None:
        from rehearsal.embodiments.robocasa.config import validate_robocasa_offline_cfg

        validate_robocasa_offline_cfg(cfg)

    def simulator_tasks(self, cfg: Any) -> list[str]:
        tasks = cfg.env.eval.simulator.tasks
        if tasks is None:
            tasks = cfg.offline_data.tasks
        return [str(task) for task in tasks]

    def export_recordings(
        self, recordings: list[dict[str, Any]], root: Path, *, receipt: dict
    ) -> Path:
        from rehearsal.embodiments.robocasa.recording import (
            RecordedEpisode,
            export_lerobot_v3,
        )

        return export_lerobot_v3(
            [
                RecordedEpisode(
                    path=Path(item["path"]),
                    task=item["task"],
                    task_class_index=int(item["task_index"]),
                )
                for item in recordings
            ],
            root,
            receipt=receipt,
        )

    def evaluation_schedule(self, cfg: Any, *, num_processes: int) -> dict[str, Any]:
        """The reference protocol: fixed tasks, seeds and consecutive resets."""
        simulator = OmegaConf.to_container(cfg.env.eval.simulator, resolve=True)
        return {
            "version": 1,
            "mode": "robocasa_simulator_consecutive_resets_v1",
            "tasks": simulator["tasks"],
            "split": simulator["split"],
            "seed": simulator["seed"],
            "numpy_seed": simulator["numpy_seed"],
            "policy_seed": simulator["policy_seed"],
            "episodes": simulator["episodes"],
            "replan_steps": simulator["replan_steps"],
            "max_steps": int(cfg.env.eval.max_steps_per_rollout_epoch),
            "num_processes": num_processes,
        }

    def scene_plan(self, cfg: Any) -> Any:
        from rehearsal.embodiments.robocasa.scene_eval import scene_plan

        return scene_plan(cfg, self.simulator_tasks(cfg))

    def make_scene_simulator(
        self, simulator_cfg: Any, *, render_device: int, log_path: Path | None
    ) -> Any:
        from rehearsal.embodiments.robocasa.simulator import RoboCasaSceneSimulator

        simulator = simulator_cfg
        return RoboCasaSceneSimulator(
            env_script=str(simulator.env_script),
            scene_cache=str(simulator.scene_cache),
            split=str(simulator.split),
            seed=int(simulator.seed),
            numpy_seed=int(simulator.numpy_seed),
            render=str(simulator.render),
            render_device=render_device,
            log_path=log_path,
        )

    def make_simulator(
        self,
        simulator_cfg: Any,
        task: str,
        *,
        render_device: int,
        log_path: Path | None,
    ) -> Any:
        from rehearsal.embodiments.robocasa.simulator import RoboCasaSimulator

        simulator = simulator_cfg
        return RoboCasaSimulator(
            task=task,
            env_script=str(simulator.env_script),
            split=str(simulator.split),
            seed=int(simulator.seed),
            numpy_seed=int(simulator.numpy_seed),
            render_device=render_device,
            log_path=log_path,
        )

    def policy_states(self, cfg: Any, observation: dict[str, Any]) -> Any:
        from rehearsal.embodiments.robocasa.policy_observation import (
            robocasa_policy_states,
        )

        del cfg
        return robocasa_policy_states(observation)

    def transition_layout(self, cfg: Any) -> TransitionLayout:
        return TransitionLayout(
            cameras=CAMERAS,
            image_size=(256, 256),
            resize=False,
            image_preprocessing="native_rgb256_v1",
            policy_state="policy_hand16",
            world_model_state="wm_native16",
            state_dim=16,
        )

    def transition_metadata(self, cfg: Any, *, chunk_idx: int) -> dict[str, Any]:
        from rehearsal.embodiments.robocasa.policy_observation import (
            robocasa_transition_state_schema,
        )

        return {
            "action_protocol": ACTION_PROTOCOL,
            "policy_action_type": "raw_osc12",
            "state_schema": robocasa_transition_state_schema(chunk_idx=chunk_idx),
        }

    def transition_policy_states(
        self, generated_observations: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        from rehearsal.embodiments.robocasa.poses import native_to_policy_state

        # Wan predicts grip-site states; the policy reads hand-body states.
        return [
            {"states": native_to_policy_state(obs["states"].detach().cpu())}
            for obs in generated_observations
        ]

    def rubric_reward_class(self) -> type:
        from rehearsal.embodiments.robocasa.rubric_reward import (
            RoboCasaRubricRewardModel,
        )

        return RoboCasaRubricRewardModel

    def validate_rubric_reward(self, cfg: Any) -> None:
        from rehearsal.embodiments.robocasa.config import validate_robocasa_rubrics

        validate_robocasa_rubrics(cfg)

    def offline_input_roots(self, cfg: Any) -> list[Path]:
        return [Path(str(cfg.offline_data.root)).expanduser().resolve()]

    def build_context_dataset(
        self, data_cfg: Any, context_length: int, rollout_steps: int
    ) -> Any:
        from rehearsal.embodiments.robocasa.contexts import (
            RoboCasaOfflineContextDataset,
        )

        return RoboCasaOfflineContextDataset(
            data_cfg, context_length=context_length, rollout_steps=rollout_steps
        )
