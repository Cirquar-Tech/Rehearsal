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

"""RoboDojo windows for the rubric reward: the three views only."""

from rehearsal.embodiments.robodojo.embodiment import CAMERAS
from rehearsal.embodiments.robodojo.rubric import RUBRICS
from rehearsal.rewards.window_rubric import WindowRubricRewardModel


class RoboDojoRubricRewardModel(WindowRubricRewardModel):
    """RoboDojo observations, judged from their pictures alone.

    No gripper record or other measurement enters the prompt: a world model's
    RoboDojo state carries no fingertip opening, so the reward model judges
    holds from the wrist views.
    """

    cameras = CAMERAS

    def _load_rubrics(self, path: str) -> dict:
        # By template id.
        return RUBRICS.load(path)
