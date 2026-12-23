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

"""Recipe checks for the Unitree G1-D task archives."""

from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig

from rehearsal.data.anchors import WINDOWS, sampling_mode
from rehearsal.embodiments.unitree.embodiment import ROBOT_MODEL


def validate_unitree_offline_cfg(cfg: DictConfig) -> None:
    data = cfg.offline_data
    tasks = data.tasks
    if (
        not isinstance(tasks, Sequence)
        or isinstance(tasks, str)
        or not tasks
        or any(
            not isinstance(task, str)
            or task in ("", ".", "..")
            or Path(task).name != task
            or task.endswith("_clean")
            for task in tasks
        )
        or len(set(tasks)) != len(tasks)
    ):
        raise ValueError(
            f"{ROBOT_MODEL} offline_data.tasks must list unique task names without _clean."
        )
    size = data.image_size
    if (
        not isinstance(size, Sequence)
        or len(size) != 2
        or any(type(side) is not int or side < 1 for side in size)
    ):
        raise ValueError(
            f"{ROBOT_MODEL} offline_data.image_size must be positive [H, W]."
        )
    if sampling_mode(data) != WINDOWS and (
        type(data.anchor_stride) is not int or data.anchor_stride < 1
    ):
        raise ValueError(f"{ROBOT_MODEL} offline_data.anchor_stride must be positive.")
    if cfg.env.train.max_episode_steps != 0:
        raise ValueError(
            f"{ROBOT_MODEL} horizons come from the recorded episode lengths."
        )
