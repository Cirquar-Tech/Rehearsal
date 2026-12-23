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

"""Judge Unitree G1-D subtask windows from synchronized head and wrist images."""

from rehearsal.embodiments.unitree.embodiment import CAMERAS
from rehearsal.embodiments.unitree.rubric import RUBRICS
from rehearsal.rewards.window_rubric import WindowRubricRewardModel


class UnitreeRubricRewardModel(WindowRubricRewardModel):
    cameras = CAMERAS

    def _load_rubrics(self, path: str) -> dict:
        return RUBRICS.load(path)
