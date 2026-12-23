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

"""Aloha's rubric file and windows file.

The reward model sees only pictures and text conditions: the task instruction,
the window's subtask, its rubric and the 40 observations (head, left-wrist and
right-wrist views). The rubric file (``realworld_rubric_set``) holds one rubric
per subtask template; the windows file (``realworld_windows``) keys its
episodes ``<directory>/<episode_index>`` of the source directories. Both
formats are :class:`~rehearsal.rewards.rubric_files.TemplateRubrics`', as
RoboDojo's.
"""

from rehearsal.rewards.rubric_files import TemplateRubrics

RUBRICS = TemplateRubrics(
    embodiment="Aloha",
    rubric_set_format="realworld_rubric_set",
    windows_format="realworld_windows",
)
