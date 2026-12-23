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

"""RoboCasa rubric windows use the left, right and wrist camera views."""

from rehearsal.embodiments.robocasa.rubric_protocol import load_robocasa_rubrics
from rehearsal.embodiments.robocasa.saros_contract import CAMERAS
from rehearsal.rewards.window_rubric import WindowRubricRewardModel


class RoboCasaRubricRewardModel(WindowRubricRewardModel):
    """Judge RoboCasa windows against their official step rubrics."""

    cameras = CAMERAS

    def _load_rubrics(self, path: str) -> dict:
        return load_robocasa_rubrics(path)
