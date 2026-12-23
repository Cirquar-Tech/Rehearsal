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

"""Unitree G1-D subtask templates and windows keyed by <task>/<HDF5 stem>."""

from rehearsal.embodiments.unitree.embodiment import ROBOT_MODEL
from rehearsal.rewards.rubric_files import TemplateRubrics

RUBRICS = TemplateRubrics(
    embodiment=ROBOT_MODEL,
    rubric_set_format="unitree_rubric_set",
    windows_format="unitree_windows",
)
