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

"""Realworld-only recipe gates."""

from omegaconf import DictConfig

from rehearsal.embodiments.aloha_realworld.contexts import (
    validate_realworld_task_selection,
)


def validate_realworld_offline_cfg(cfg: DictConfig) -> None:
    data = cfg.offline_data
    validate_realworld_task_selection(data)
    if cfg.env.train.max_episode_steps != 0:
        raise ValueError(
            "Realworld successful trajectories must have no global time cap."
        )
    history = data.history_frames
    if isinstance(history, bool) or not isinstance(history, int) or history < 0:
        raise ValueError("offline_data.history_frames must be a non-negative integer.")
    size = data.history_image_size
    if len(size) != 2 or any(type(side) is not int or side < 1 for side in size):
        raise ValueError("offline_data.history_image_size must be positive [H, W].")
