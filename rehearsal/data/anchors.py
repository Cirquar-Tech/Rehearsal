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

"""Where offline rollouts start: anchor selection shared by every embodiment.

``offline_data.sampling`` chooses the anchors:

- ``uniform_anchors``: every ``anchor_stride`` recorded frames of each
  episode, from frame 0, wherever the episode has the recorded frames the
  embodiment needs after an anchor.
- ``windows``: the frames a windows file (``offline_data.windows_path``)
  lists. A window may name its rubric and goal (``{"key", "goal"}``), which
  a rubric reward judges it by.

Either way a run with several tasks samples a task uniformly, then one of its
anchors uniformly, with replacement; one task samples its anchors uniformly.
Embodiments only read their recordings and decide which episodes and frames
are eligible.

Each dataset also lists its anchors as :class:`AnchorRef` rows, so that the
native rollout can filter, select and track anchors by a key that survives
renumbering of the data.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from typing import Any

#: Context metadata naming an anchor's window subtask: {"key", "goal"}.
SUBTASK = "rubric_subtask"
UNIFORM_ANCHORS = "uniform_anchors"
WINDOWS = "windows"
SAMPLING_MODES = (UNIFORM_ANCHORS, WINDOWS)


@dataclass(frozen=True)
class AnchorRef:
    """One place an imagined rollout may start.

    Attributes:
        key: Stable identity of the anchor: the same recorded episode and frame
            keep their key across runs and across renumbering of the data.
            Sampler state, logs and saved rollouts refer to anchors by key.
        task: The task the anchor belongs to.
        task_id: Position in the dataset's local task list or, after combining
            sources, the run's table of ``(embodiment, task)`` pairs.
        index: Position of the anchor in its dataset, for building its
            context; not stable across data versions.
        attrs: What the dataset knows about the anchor before any rollout
            (episode, frame, recorded length, success label, subtask...).
        embodiment: Robot name assigned by the combined context source.
            Local dataset anchors have no name until then.
    """

    key: str
    task: str
    task_id: int
    index: int
    attrs: Mapping[str, Any] = field(default_factory=dict)
    embodiment: str | None = None


def source_files(root: Path, paths: Iterable[Path]) -> list[list[str | int]]:
    """File metadata for comparing workers and restoring a sampler.

    Store relative names, sizes and modification times. These cannot detect
    changes that preserve both size and timestamp.
    """
    files = []
    for path in sorted(set(paths)):
        stat = path.stat()
        files.append([os.path.relpath(path, root), stat.st_size, stat.st_mtime_ns])
    return files


def anchor_key(episode: str, frame: int) -> str:
    """The key of the anchor at ``frame`` of the episode named ``episode``."""
    return f"{episode}@{int(frame)}"


def checked_anchor_refs(refs: list[AnchorRef]) -> list[AnchorRef]:
    """``refs``, after checking that their keys are unique."""
    counts = Counter(ref.key for ref in refs)
    duplicates = [key for key, count in counts.items() if count > 1]
    if duplicates:
        raise ValueError(f"Anchor keys must be unique; repeated: {duplicates[:5]}.")
    return refs


def sampling_mode(data: Mapping[str, Any]) -> str:
    """The anchor mode of ``offline_data``."""
    mode = data["sampling"]
    if mode not in SAMPLING_MODES:
        raise ValueError(f"offline_data.sampling must be one of {SAMPLING_MODES}.")
    if mode == WINDOWS and not data["windows_path"]:
        raise ValueError(
            "offline_data.sampling=windows needs offline_data.windows_path."
        )
    return mode


def anchor_frames(length: int, *, stride: int, frames_after: int) -> range:
    """Every ``stride``-th frame from 0 with ``frames_after`` recorded frames after it."""
    return range(0, max(length - frames_after, 0), stride)


def read_windows(path: str | Path) -> dict[str, list[dict]]:
    """Episode key -> its windows, each with an integer ``frame``.

    The file is ``{"episodes": {key: {"windows": [{"frame": F, ...}]}}}``; the
    embodiment defines the episode keys. A window may name its ``subtask``
    as ``{"key": rubric key, "goal": text}``.
    """
    export = json.loads(Path(path).expanduser().read_text())
    return {key: episode["windows"] for key, episode in export["episodes"].items()}


class TaskAnchorSampler:
    """Uniform over tasks, then over that task's anchors (one task: its anchors).

    Anchors are numbered task by task, in task order; ``counts`` gives each
    task's anchor count.
    """

    def __init__(self, tasks: Sequence[str], counts: Sequence[int]) -> None:
        empty = [task for task, count in zip(tasks, counts) if count < 1]
        if empty:
            raise ValueError(f"No eligible anchors for {empty}.")
        self.tasks = tuple(tasks)
        self.offsets = [0]
        for count in counts:
            self.offsets.append(self.offsets[-1] + count)

    def __len__(self) -> int:
        return self.offsets[-1]

    def sample(self, rng: Random) -> int:
        if len(self.tasks) == 1:
            return rng.randrange(len(self))
        task = rng.randrange(len(self.tasks))
        start, stop = self.offsets[task], self.offsets[task + 1]
        return start + rng.randrange(stop - start)

    def counts(self) -> dict[str, int]:
        return {
            task: self.offsets[i + 1] - self.offsets[i]
            for i, task in enumerate(self.tasks)
        }
