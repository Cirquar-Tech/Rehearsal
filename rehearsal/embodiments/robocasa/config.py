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

"""RoboCasa recipe checks: data contract and rubric coverage."""

from typing import Any


def validate_robocasa_offline_cfg(cfg: Any) -> None:
    """Require RoboCasa's data contract.

    Tasks, episode counts, chunk and rollout lengths, the reward model and
    the topology are recipe choices; the policy checkpoint, the world-model
    sidecar and the data itself check what they were made for.
    """
    from rehearsal.embodiments.robocasa.contexts import selected_tasks

    selected_tasks(cfg.offline_data)
    if cfg.env.train.max_episode_steps != 0:
        raise ValueError("RoboCasa episodes keep their recorded length.")
    history = cfg.offline_data.history_frames
    if isinstance(history, bool) or not isinstance(history, int) or history < 0:
        raise ValueError("offline_data.history_frames must be a non-negative integer.")


def validate_robocasa_rubrics(cfg: Any) -> None:
    """Require the protocol's windows, and the rubric files that go with them,
    before any worker starts.

    The rubric reward judges the windows of ``windows.json``, each naming its
    rubric by ``rubric_id``; :mod:`rehearsal.rewards.rubric_files` ties the files
    to the protocol and the rollout.
    """
    from rehearsal.embodiments.robocasa.contexts import read_windows
    from rehearsal.embodiments.robocasa.rubric_protocol import rubric_set
    from rehearsal.embodiments.robocasa.rubric_reward import RoboCasaRubricRewardModel
    from rehearsal.rewards.rubric_files import (
        check_rubric_protocol,
        check_window_rollout,
    )

    reward = cfg.reward_model
    protocol = RoboCasaRubricRewardModel.check_protocol(reward)
    check_window_rollout(cfg, protocol, "RoboCasa")
    rubrics = rubric_set(reward.rubrics_path)
    windows_path = cfg.offline_data.windows_path
    windows = read_windows(windows_path)
    check_rubric_protocol(protocol, rubrics)
    if windows["window_length"] != protocol.window_length:
        raise ValueError(
            f"{windows_path} must use {protocol.window_length}-observation windows."
        )
