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

"""Checks every embodiment's window rubric reward shares, before workers start.

Each window names a rubric. The files must use the embodiment's formats
and the window length must match the reward protocol and the rollout.

:class:`TemplateRubrics` reads the rubric and windows files of embodiments
whose rubrics are subtask templates judged from pictures alone (RoboDojo,
Aloha, BAJIE, Unitree G1-D).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rehearsal.data.anchors import WINDOWS
from rehearsal.rewards.rubric_protocol import criterion_kinds, strict_json


def check_window_rollout(cfg: Any, protocol: Any, embodiment: str) -> None:
    """A branch rolls out one whole window from a window anchor, in whole chunks."""
    rollout = cfg.env.train.max_steps_per_rollout_epoch
    chunks = cfg.env.train.max_imagined_chunks_per_episode
    chunk = cfg.world_model.target_length
    if (
        type(chunks) is not int
        or protocol.window_length != rollout
        or chunks * chunk != rollout
    ):
        raise ValueError(
            f"Rubric protocol {protocol.name} judges {protocol.window_length} "
            f"observations. {embodiment} needs both max_steps_per_rollout_epoch "
            f"({rollout}) and max_imagined_chunks_per_episode × target_length "
            f"({chunks} × {chunk}) to match the window."
        )
    if cfg.offline_data.sampling != WINDOWS:
        raise ValueError(
            f"The {embodiment} rubric reward needs offline_data.sampling=windows: "
            "only windows name their rubric."
        )


def check_rubric_protocol(protocol: Any, rubrics: dict) -> None:
    """Reject a declared protocol name that conflicts with the scoring protocol."""
    name = rubrics.get("protocol", {}).get("name")
    if name is not None and name != protocol.name:
        raise ValueError(f"Rubric protocol {name!r} does not match {protocol.name!r}.")


#: A template rubric's subtask fields, in order.
TEMPLATE_SUBTASK_FIELDS = ("id", "name", "stage", "goal")
#: The fields of a template rubric the prompt reads.
TEMPLATE_PROMPT_FIELDS = (
    "subtask",
    "items",
    "soft_rules",
    "precision_rule",
    "hard_criteria",
    "soft_criteria",
    "criterion_order",
)


@dataclass(frozen=True)
class TemplateRubrics:
    """An embodiment's rubric file of subtask templates and its windows file.

    The reward model sees only pictures and text conditions: the task
    instruction, the window's subtask, its rubric and the observations.

    Rubric file (``rubric_set_format``): one rubric per subtask template, keyed
    by its id (``T00-S02``), each with one HARD criterion and binary score
    anchors::

        {"format": <rubric_set_format>,
         "protocol": {"name": ...},
         "rubrics": {id: {"rubric_id", "task", "subtask": {"id", "name", "stage", "goal"},
                          "items", "soft_rules", "precision_rule",
                          "hard_criteria", "soft_criteria", "criterion_order"}}}

    Windows file (``windows_format``), read by
    :func:`rehearsal.data.anchors.read_windows`; the embodiment keys its
    episodes::

        {"format": <windows_format>,
         "window_length": 40,
         "episodes": {<episode key>: {"task": ..., "windows": [
             {"frame": F, "subtask": {"key": rubric id, "goal": ..., "hands": [...], "object": ...}}]}}}

    A window's ``hands`` and ``object`` follow its rubric's subtask fields in
    the prompt; its ``goal`` replaces the rubric's.

    Attributes:
        embodiment: The embodiment's name in messages (``RoboDojo``).
        rubric_set_format: The rubric file's ``format``.
        windows_format: The windows file's ``format``.
    """

    embodiment: str
    rubric_set_format: str
    windows_format: str

    def rubric_set(self, path: str | Path) -> dict[str, Any]:
        """The whole rubric file, every rubric validated."""
        payload = strict_json(Path(path).expanduser().read_text())
        if payload.get("format") != self.rubric_set_format:
            raise ValueError(
                f"{self.embodiment} rubrics_path must be a "
                f"{self.rubric_set_format} file."
            )
        for rubric_id, rubric in payload["rubrics"].items():
            self._check_rubric(rubric_id, rubric)
        return payload

    def _check_rubric(self, rubric_id: str, rubric: dict) -> None:
        name = f"{self.embodiment} rubric {rubric_id}"
        missing = [
            key
            for key in ("rubric_id", "task", *TEMPLATE_PROMPT_FIELDS)
            if key not in rubric
        ]
        if missing:
            raise ValueError(f"{name} lacks {missing}.")
        subtask = rubric["subtask"]
        if (
            rubric["rubric_id"] != rubric_id
            or list(subtask) != list(TEMPLATE_SUBTASK_FIELDS)
            or subtask["id"] != rubric_id
        ):
            raise ValueError(f"{name} names another subtask.")
        kinds = criterion_kinds(rubric)
        if len(rubric["hard_criteria"]) != 1 or not rubric["items"]:
            raise ValueError(f"{name} needs one HARD criterion.")
        if [item["id"] for item in rubric["items"]] != rubric["criterion_order"]:
            raise ValueError(f"{name}: items differ from their order.")
        for item in rubric["items"]:
            if set(item["score_anchors"]) != {"0", "1"}:
                raise ValueError(f"{name}: nonbinary score anchors.")
            if kinds[item["id"]] != item["kind"].lower():
                raise ValueError(f"{name}: item kind mismatch.")

    def load(self, path: str | Path) -> dict[str, dict]:
        """Every rubric by id: the fields the prompt and the answer check read, copied."""
        return {
            rubric_id: {
                name: copy.deepcopy(rubric[name]) for name in TEMPLATE_PROMPT_FIELDS
            }
            for rubric_id, rubric in self.rubric_set(path)["rubrics"].items()
        }

    def windows(self, path: str | Path) -> dict[str, Any]:
        """The windows file, its format checked."""
        payload = json.loads(Path(path).expanduser().read_text())
        if payload.get("format") != self.windows_format:
            raise ValueError(
                f"{self.embodiment} windows_path must be a {self.windows_format} file."
            )
        return payload

    def validate(self, cfg: Any, reward_class: Any) -> None:
        """Require the protocol's windows and the rubric file that goes with
        them before any worker starts; ``reward_class`` is the embodiment's
        rubric reward model, which checks the protocol."""
        reward = cfg.reward_model
        protocol = reward_class.check_protocol(reward)
        check_window_rollout(cfg, protocol, self.embodiment)
        rubrics = self.rubric_set(reward.rubrics_path)
        windows_path = cfg.offline_data.windows_path
        windows = self.windows(windows_path)
        if windows["window_length"] != protocol.window_length:
            raise ValueError(
                f"{windows_path} holds {windows['window_length']}-observation "
                f"windows; protocol {protocol.name} judges {protocol.window_length}."
            )
        check_rubric_protocol(protocol, rubrics)
