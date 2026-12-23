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

"""RoboCasa step rubrics for scoring windows of camera images.

The rubric file (rubric_data ``robocasa/rubric/rubrics.json``) holds one
rubric per official step, keyed by ``rubric_id``: ``Task/OfficialName/stage``,
or ``...#variant`` where one step has several rubrics. A window names its
rubric by id (``windows.json``); the window's goal fills the rubric's goal
fields when it is rendered.
"""

import copy
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from rehearsal.rewards.rubric_protocol import criterion_kinds, strict_json

#: ``format`` of the rubric file.
RUBRIC_SET_FORMAT = "robocasa_rubric_set"
RUBRIC_ID = re.compile(r"[A-Za-z0-9]+/[A-Za-z0-9]+/[a-z_]+(#[a-z0-9_]+)?")
_ITEM_FIELDS = {
    "id",
    "kind",
    "name",
    "goal",
    "definition",
    "score_anchors",
    "rules",
    "activation_condition",
    "observation_focus",
    "phase_condition",
    "role_rule",
}


def rubric_set(path: str | Path) -> dict[str, Any]:
    """The whole rubric file, every rubric validated."""
    payload = strict_json(Path(path).expanduser().read_text())
    if payload.get("format") != RUBRIC_SET_FORMAT:
        raise ValueError(f"RoboCasa rubrics_path must be a {RUBRIC_SET_FORMAT} file.")
    for rubric_id, rubric in payload["rubrics"].items():
        _check_rubric(rubric_id, rubric)
    return payload


def _check_rubric(rubric_id: str, rubric: dict) -> None:
    step, subtask = rubric["step"], rubric["subtask"]
    task, step_id = rubric_id.split("#")[0].split("/", 1)
    if (
        not RUBRIC_ID.fullmatch(rubric_id)
        or rubric["rubric_id"] != rubric_id
        or rubric["task"] != task
        or step_id != f"{step['official_name']}/{step['stage']}"
        or subtask["id"] != step_id
        or (subtask["name"], subtask["stage"]) != (step["official_name"], step["stage"])
    ):
        raise ValueError(f"RoboCasa rubric {rubric_id} names another step.")
    kinds = criterion_kinds(rubric)
    if len(rubric["hard_criteria"]) != 1 or not rubric["items"]:
        raise ValueError(f"RoboCasa rubric {rubric_id} needs one HARD criterion.")
    if [item["id"] for item in rubric["items"]] != rubric["criterion_order"]:
        raise ValueError(f"RoboCasa rubric {rubric_id}: items differ from their order.")
    for item in rubric["items"]:
        if set(item) - _ITEM_FIELDS or set(item["score_anchors"]) != {"0", "1"}:
            raise ValueError(
                f"RoboCasa rubric {rubric_id}: unknown item fields or nonbinary anchors."
            )
        if kinds[item["id"]] != item["kind"].lower():
            raise ValueError(f"RoboCasa rubric {rubric_id}: item kind mismatch.")


def load_robocasa_rubrics(
    path: str | Path, tasks: Iterable[str] | None = None
) -> dict[str, dict]:
    """The rubrics of ``tasks`` (all with None) by ``rubric_id``: what the
    prompt and the answer check read (subtask, items, object roles and
    criteria), copied."""
    owners = None if tasks is None else set(tasks)
    return {
        rubric_id: {
            name: copy.deepcopy(rubric[name])
            for name in (
                "subtask",
                "items",
                "object_roles",
                "hard_criteria",
                "soft_criteria",
                "criterion_order",
            )
        }
        for rubric_id, rubric in rubric_set(path)["rubrics"].items()
        if owners is None or rubric["task"] in owners
    }
