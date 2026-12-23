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

"""RoboDojo's rubric file and windows file.

The reward model sees only pictures and text conditions: the task instruction,
the window's subtask, its rubric and the 40 observations. Nothing measured
(gripper commands, fingertip openings, simulator facts) enters the prompt.

The rubric file (``robodojo_rubric_set``) holds one rubric per subtask
template; the windows file (``robodojo_windows``) keys its episodes
``<source>/<episode_index>`` of the training data. Both formats are
:class:`~rehearsal.rewards.rubric_files.TemplateRubrics`'.
"""

from rehearsal.rewards.rubric_files import TemplateRubrics

RUBRICS = TemplateRubrics(
    embodiment="RoboDojo",
    rubric_set_format="robodojo_rubric_set",
    windows_format="robodojo_windows",
)
