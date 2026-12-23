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

"""BAJIE contexts from LeRobot v3 recordings, one dataset directory per task.

``offline_data.root/<task>/`` is a LeRobot v3 dataset at 20 fps with the
features ``observation.state.native`` (the 28 native values in the Saros
sidecar's order, quaternion ``[x, y, z, w]``), ``action`` (the policy's 11
values, :data:`~rehearsal.embodiments.bajie.actions.POLICY_ACTIONS`, with
absolute joint targets) and the ``observation.images.head`` and
``observation.images.right_wrist`` videos; ``meta/tasks.parquet`` holds the
instructions (``task_index``, ``task``). docs/data.md describes the layout.

Anchors are every ``anchor_stride`` recorded frames (``uniform_anchors``) or
the windows of a ``bajie_windows`` file (``windows``,
:mod:`rehearsal.embodiments.bajie.rubric`), keyed ``<task>/<episode_index>``,
each carrying the subtask its rubric reward judges. Every anchor leaves room
for the whole rollout before the episode's last frame. Frames are resized to
``offline_data.image_size`` (PIL bilinear) when read. With ``history_frames``
> 0 a context past frame 0 also carries up to that many recorded frames
before the anchor and the episode's frame 0 (``HISTORY_FRAMES``,
``FIRST_FRAME``).
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from random import Random
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from rehearsal.core.observation import CAMERA_KEY_PREFIX, IMAGES
from rehearsal.core.world_model_io import FIRST_FRAME, HISTORY_FRAMES, WorldModelContext
from rehearsal.data.anchors import (
    SUBTASK,
    WINDOWS,
    AnchorRef,
    TaskAnchorSampler,
    anchor_frames,
    anchor_key,
    checked_anchor_refs,
    sampling_mode,
    source_files,
)
from rehearsal.data.video import read_video_frames
from rehearsal.embodiments.bajie.actions import (
    NATIVE_STATE_DIM,
    POLICY_ACTIONS,
    POLICY_STATE_INDICES,
)
from rehearsal.embodiments.bajie.rubric import RUBRICS
from rehearsal.embodiments.bajie.saros_contract import CAMERAS, FPS, NATIVE_STATE

#: Each branch's time limit: its source episode's recorded length.
HORIZON = "recorded_episode_length"
STATE_KEY = "observation.state.native"
ACTION_KEY = "action"


def validate_data(data: Mapping[str, Any]) -> None:
    """Check ``offline_data`` of a BAJIE recipe."""
    tasks = data["tasks"]
    if (
        isinstance(tasks, str)
        or not tasks
        or len(set(tasks)) != len(tasks)
        or any(
            not isinstance(task, str)
            or task in ("", ".", "..")
            or Path(task).name != task
            for task in tasks
        )
    ):
        raise ValueError(
            "BAJIE offline_data.tasks must list unique task directory names."
        )
    image_size = data["image_size"]
    if (
        not isinstance(image_size, Sequence)
        or isinstance(image_size, str)
        or len(image_size) != 2
        or any(type(side) is not int or side < 1 for side in image_size)
    ):
        raise ValueError("BAJIE offline_data.image_size must be positive [H, W].")
    if sampling_mode(data) != WINDOWS and (
        type(data["anchor_stride"]) is not int or data["anchor_stride"] < 1
    ):
        raise ValueError("BAJIE offline_data.anchor_stride must be positive.")
    history = data["history_frames"]
    if type(history) is not int or history < 0:
        raise ValueError(
            "BAJIE offline_data.history_frames must be a non-negative integer."
        )


def _task_records(root: Path, task: str) -> tuple[dict, dict, list[dict], list[Path]]:
    """One task directory's info, instructions, episodes and metadata files."""
    base = root / task
    info_path, tasks_path = base / "meta/info.json", base / "meta/tasks.parquet"
    info = json.loads(info_path.read_text())
    features = info["features"]
    if (
        info.get("codebase_version") != "v3.0"
        or info.get("fps") != FPS
        or features[STATE_KEY]["shape"] != [NATIVE_STATE_DIM]
        or features[ACTION_KEY]["shape"] != [len(POLICY_ACTIONS)]
        or any(
            features[CAMERA_KEY_PREFIX + camera]["dtype"] != "video"
            for camera in CAMERAS
        )
    ):
        raise ValueError(
            f"{base}: BAJIE recordings are LeRobot v3 at {FPS} fps with "
            f"{STATE_KEY} [{NATIVE_STATE_DIM}], {ACTION_KEY} [{len(POLICY_ACTIONS)}] "
            f"and the videos of {list(CAMERAS)}."
        )
    instructions = {
        int(row["task_index"]): row["task"]
        for row in pq.read_table(tasks_path, columns=["task_index", "task"]).to_pylist()
    }
    metadata = [info_path, tasks_path]
    episodes = []
    for path in sorted((base / "meta/episodes").rglob("*.parquet")):
        metadata.append(path)
        columns = [
            name
            for name in pq.ParquetFile(path).schema_arrow.names
            if not name.startswith("stats/")
        ]
        episodes += pq.read_table(path, columns=columns).to_pylist()
    episodes.sort(key=lambda episode: episode["episode_index"])
    return info, instructions, episodes, metadata


class BAJIEContextDataset:
    """Task-uniform, past-only contexts whose horizon is the recorded length.

    Windows whose rollout does not fit before the episode's last frame are
    left out and counted; windows of episodes outside the selected tasks are
    counted as unselected.
    """

    def __init__(
        self,
        data: Mapping[str, Any],
        *,
        context_length: int = 5,
        rollout_steps: int = 40,
    ) -> None:
        self.root = Path(data["root"]).expanduser().resolve()
        self.tasks = tuple(data["tasks"])
        self.context_length = context_length
        self.image_size = tuple(data["image_size"])
        self.history_frames = data["history_frames"]
        self.cache_size = data["cache_size"]
        self.sampling = sampling_mode(data)
        self._cache: OrderedDict[int, WorldModelContext] = OrderedDict()
        self.infos, self.instructions, self.episodes = {}, {}, []
        metadata = []
        for task in self.tasks:
            info, instructions, episodes, paths = _task_records(self.root, task)
            self.infos[task], self.instructions[task] = info, instructions
            self.episodes += [{**episode, "task": task} for episode in episodes]
            metadata += paths
        windows = None
        self.unselected_windows = 0
        if self.sampling == WINDOWS:
            windows_path = Path(data["windows_path"]).expanduser().resolve()
            metadata.append(windows_path)
            windows = {
                key: episode["windows"]
                for key, episode in RUBRICS.windows(windows_path)["episodes"].items()
            }
            selected = {self._identity(episode) for episode in self.episodes}
            self.unselected_windows = sum(
                len(rows) for key, rows in windows.items() if key not in selected
            )
        files = set(metadata)
        self.anchors: list[tuple[int, int]] = []
        self._subtasks: dict[int, dict] = {}
        self.excluded_incomplete_windows = 0
        counts = []
        for task in self.tasks:
            before = len(self.anchors)
            for eid, episode in enumerate(self.episodes):
                if episode["task"] != task:
                    continue
                files.add(self._data_path(episode))
                files.update(self._video_path(episode, camera) for camera in CAMERAS)
                length = int(episode["length"])
                if windows is None:
                    self.anchors += [
                        (eid, frame)
                        for frame in anchor_frames(
                            length,
                            stride=data["anchor_stride"],
                            frames_after=rollout_steps,
                        )
                    ]
                    continue
                for window in windows.get(self._identity(episode), ()):
                    frame = int(window["frame"])
                    if frame + rollout_steps >= length:
                        self.excluded_incomplete_windows += 1
                        continue
                    self._subtasks[len(self.anchors)] = dict(window["subtask"])
                    self.anchors.append((eid, frame))
            counts.append(len(self.anchors) - before)
        self._sampler = TaskAnchorSampler(self.tasks, counts)
        self.identity = {
            "files": source_files(self.root, files),
            "format": "bajie_lerobot_v3",
            "tasks": self.tasks,
            "context_length": context_length,
            "image_size": self.image_size,
            "image_resize": "pil_bilinear",
            "rollout_steps": rollout_steps,
            "stride": data["anchor_stride"],
            "horizon": HORIZON,
            "sampling": self.sampling,
            "history_frames": self.history_frames,
        }

    @staticmethod
    def _identity(episode: dict) -> str:
        return f"{episode['task']}/{episode['episode_index']}"

    def _data_path(self, episode: dict) -> Path:
        task = episode["task"]
        return (
            self.root
            / task
            / self.infos[task]["data_path"].format(
                chunk_index=int(episode["data/chunk_index"]),
                file_index=int(episode["data/file_index"]),
            )
        )

    def _video_path(self, episode: dict, camera: str) -> Path:
        task, key = episode["task"], CAMERA_KEY_PREFIX + camera
        return (
            self.root
            / task
            / self.infos[task]["video_path"].format(
                video_key=key,
                chunk_index=int(episode[f"videos/{key}/chunk_index"]),
                file_index=int(episode[f"videos/{key}/file_index"]),
            )
        )

    def _image(self, frame: np.ndarray) -> torch.Tensor:
        """A frame as uint8 ``[H, W, 3]`` at ``image_size``."""
        if frame.shape[:2] != self.image_size:
            height, width = self.image_size
            frame = np.array(
                Image.fromarray(frame).resize(
                    (width, height), resample=Image.Resampling.BILINEAR
                )
            )
        return torch.from_numpy(frame)

    def __len__(self) -> int:
        return len(self.anchors)

    def sample_index(self, rng: Random) -> int:
        return self._sampler.sample(rng)

    def anchor_refs(self) -> list[AnchorRef]:
        """Every anchor in dataset order, keyed ``<task>/<episode_index>@<frame>``."""
        task_ids = {task: index for index, task in enumerate(self.tasks)}
        refs = []
        for index, (eid, frame) in enumerate(self.anchors):
            episode = self.episodes[eid]
            identity = self._identity(episode)
            attrs = {
                "episode": identity,
                "frame": int(frame),
                "length": int(episode["length"]),
            }
            if index in self._subtasks:
                attrs["subtask"] = self._subtasks[index]["key"]
            refs.append(
                AnchorRef(
                    key=anchor_key(identity, frame),
                    task=episode["task"],
                    task_id=task_ids[episode["task"]],
                    index=index,
                    attrs=attrs,
                )
            )
        return checked_anchor_refs(refs)

    def summary(self) -> dict[str, Any]:
        return {
            "tasks": list(self.tasks),
            "episodes": len(self.episodes),
            "anchor_count": len(self),
            "sampling": self.sampling,
            "excluded_incomplete_windows": self.excluded_incomplete_windows,
            "unselected_windows": self.unselected_windows,
            "task_anchor_counts": self._sampler.counts(),
            "episode_identities": [self._identity(e) for e in self.episodes],
        }

    def __getitem__(self, index: int) -> WorldModelContext:
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index in self._cache:
            context = self._cache.pop(index)
            self._cache[index] = context
            return context.with_metadata(context.metadata)
        eid, anchor = self.anchors[index]
        episode = self.episodes[eid]
        task = episode["task"]
        start = max(0, anchor - self.context_length + 1)
        rows = pq.read_table(
            self._data_path(episode),
            columns=["frame_index", "task_index", STATE_KEY, ACTION_KEY],
            filters=[
                ("episode_index", "=", episode["episode_index"]),
                ("frame_index", ">=", start),
                ("frame_index", "<=", anchor),
            ],
        ).to_pylist()
        if [row["frame_index"] for row in rows] != list(range(start, anchor + 1)):
            raise ValueError(
                f"BAJIE episode {self._identity(episode)} lacks frames "
                f"{start}..{anchor} in order."
            )
        # The history a long-memory world model reads is decoded in the same
        # pass as the condition frames (they overlap).
        earliest = (
            max(0, anchor - self.history_frames) if self.history_frames else start
        )
        views, first_frames = {}, {}
        for camera in CAMERAS:
            path = self._video_path(episode, camera)
            offset = episode[f"videos/{CAMERA_KEY_PREFIX}{camera}/from_timestamp"]
            views[camera] = read_video_frames(
                path, timestamps=[offset + i / FPS for i in range(earliest, anchor + 1)]
            )
            if self.history_frames and anchor > 0:
                first_frames[camera] = (
                    views[camera][0]
                    if earliest == 0
                    else read_video_frames(path, timestamps=[offset])[0]
                )
        instructions = self.instructions[task]
        observations = []
        for position, row in enumerate(rows, start=start - earliest):
            native = np.asarray(row[STATE_KEY], dtype=np.float32)
            observations.append(
                {
                    "states": torch.from_numpy(native[list(POLICY_STATE_INDICES)])[
                        None
                    ],
                    IMAGES: {
                        camera: self._image(views[camera][position])[None]
                        for camera in CAMERAS
                    },
                    "task_descriptions": [instructions[int(row["task_index"])]],
                    "extras": {NATIVE_STATE: torch.from_numpy(native)[None]},
                }
            )
        length = int(episode["length"])
        horizon = {
            "mode": HORIZON,
            "max_episode_steps": length,
            "source_length": length,
            "source_success": None,
            "truncation": "chunk_boundary",
        }
        identity = self._identity(episode)
        provenance = {
            "dataset_root": str(self.root),
            "directory": task,
            "episode_id": episode["episode_index"],
            "episode_identity": identity,
            "task": task,
            "anchor_frame": anchor,
            "action_source": ACTION_KEY,
            "episode_horizon": dict(horizon),
        }
        context = WorldModelContext(
            condition_observations=observations,
            # Row t is the recorded command of transition t, in the policy's space.
            condition_actions=[
                torch.tensor(row[ACTION_KEY], dtype=torch.float32) for row in rows[:-1]
            ],
            task_description=observations[-1]["task_descriptions"][0],
            metadata={
                "source_type": "offline",
                "is_real": True,
                "task": task,
                "episode_id": episode["episode_index"],
                "offline_source": provenance,
                "offline_anchor_index": index,
                "offline_anchor_frame": anchor,
                "episode_horizon": horizon,
                "episode_elapsed_steps": anchor,
                "context_start_step": start,
                "context_end_step": anchor + 1,
                "step_count": 0,
            },
        )
        if index in self._subtasks:
            context.metadata[SUBTASK] = dict(self._subtasks[index])
        if first_frames:
            context.metadata[HISTORY_FRAMES] = {
                camera: torch.stack(
                    [self._image(frame) for frame in views[camera][: anchor - earliest]]
                )
                for camera in CAMERAS
            }
            context.metadata[FIRST_FRAME] = {
                camera: self._image(frame) for camera, frame in first_frames.items()
            }
        if self.cache_size:
            self._cache[index] = context
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return context.with_metadata(context.metadata)

    def close(self) -> None:
        self._cache.clear()
