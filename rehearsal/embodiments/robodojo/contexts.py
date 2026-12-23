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

"""Train-split RoboDojo LeRobot v3 contexts, preserving recorded time alignment.

Anchors are every ``anchor_stride`` recorded frames (``uniform_anchors``) or
the windows of a ``robodojo_windows`` file (``windows``,
:mod:`rehearsal.embodiments.robodojo.rubric`), each carrying the subtask its
rubric reward judges. With ``history_frames`` > 0 a context past frame 0 also
carries up to that many recorded frames before the anchor and the episode's
frame 0 (``HISTORY_FRAMES``, ``FIRST_FRAME``) for a long-memory world model.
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

from rehearsal.core.world_model_io import FIRST_FRAME, HISTORY_FRAMES, WorldModelContext
from rehearsal.data.anchors import (
    SUBTASK,
    WINDOWS,
    AnchorRef,
    TaskAnchorSampler,
    anchor_frames,
    anchor_key,
    checked_anchor_refs,
    source_files,
)
from rehearsal.data.video import read_video_frames
from rehearsal.embodiments.robodojo.embodiment import CAMERAS, NATIVE_STATE
from rehearsal.embodiments.robodojo.rubric import RUBRICS

HORIZON = "recorded_episode_length_complete_rollout_v1"


def validate_data(data: Mapping[str, Any]) -> None:
    tasks, sources = data["tasks"], data["sources"]
    if isinstance(tasks, str) or not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("RoboDojo offline_data.tasks must list unique tasks.")
    if (
        not sources
        or isinstance(sources, str)
        or len(set(sources)) != len(sources)
        or not set(sources) <= {"expert", "rollout"}
    ):
        raise ValueError("RoboDojo sources must select expert and/or rollout once.")
    image_size = data["image_size"]
    if (
        not isinstance(image_size, Sequence)
        or isinstance(image_size, str)
        or len(image_size) != 2
        or any(type(dim) is not int or dim < 1 for dim in image_size)
    ):
        raise ValueError("RoboDojo offline_data.image_size must be positive [H, W].")
    sampling = data["sampling"]
    if sampling not in ("uniform_anchors", WINDOWS):
        raise ValueError(
            "RoboDojo offline_data.sampling must be 'uniform_anchors' or 'windows'."
        )
    if sampling == WINDOWS:
        if not isinstance(data["windows_path"], str) or not data["windows_path"]:
            raise ValueError(
                "RoboDojo windows sampling needs offline_data.windows_path."
            )
    elif type(data["anchor_stride"]) is not int or data["anchor_stride"] <= 0:
        raise ValueError("RoboDojo anchor_stride must be positive.")
    if type(data["history_frames"]) is not int or data["history_frames"] < 0:
        raise ValueError(
            "RoboDojo offline_data.history_frames must be a non-negative integer."
        )


def source_records(
    data: Mapping[str, Any],
) -> tuple[Path, list[dict], dict, dict, list[Path]]:
    """Read metadata only; no video decoding or tensor weights."""
    validate_data(data)
    root = Path(data["root"]).expanduser().resolve()
    records, infos, tasks, metadata = [], {}, {}, []
    for source in data["sources"]:
        base = root / source
        info_path, tasks_path = base / "meta/info.json", base / "meta/tasks.parquet"
        info = json.loads(info_path.read_text())
        if info.get("codebase_version") != "v3.0" or info.get("fps") != 25:
            raise ValueError(f"{base}: expected LeRobot v3 at 25 Hz.")
        for camera in CAMERAS:
            if info["features"][f"observation.images.{camera}"]["dtype"] != "video":
                raise ValueError("RoboDojo requires native RGB video features.")
        metadata += [info_path, tasks_path]
        infos[source] = info
        task_rows = pq.read_table(tasks_path).to_pylist()
        text_key = "task" if source == "expert" else "__index_level_0__"
        tasks[source] = {int(row["task_index"]): row[text_key] for row in task_rows}
        if len(tasks[source]) != len(task_rows) or any(
            not isinstance(v, str) or not v.strip() for v in tasks[source].values()
        ):
            raise ValueError("Invalid RoboDojo task table.")
        for path in sorted((base / "meta/episodes").rglob("*.parquet")):
            metadata.append(path)
            columns = [
                c
                for c in pq.ParquetFile(path).schema_arrow.names
                if not c.startswith("stats/")
            ]
            for row in pq.read_table(path, columns=columns).to_pylist():
                if (
                    row["split"] != "train"
                    or row["base_task"] not in data["tasks"]
                    or row.get("excluded_reason")
                ):
                    continue
                records.append({**row, "source": source})
    identities = [(row["source"], row["episode_index"]) for row in records]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate RoboDojo episode identity.")
    records.sort(
        key=lambda e: (
            list(data["tasks"]).index(e["base_task"]),
            e["source"],
            e["episode_index"],
        )
    )
    return root, records, infos, tasks, metadata


class RoboDojoContextDataset:
    """Task-uniform, past-only resets with a recorded-length horizon for every source.

    Expert metadata has no success bit; no success label is inferred. All
    anchors must fit the requested rollout before the source terminal frame;
    windows that do not are left out and counted. Windows of episodes outside
    the selection (other tasks, other splits, excluded episodes) are left out
    and counted too.
    """

    def __init__(
        self,
        data: Mapping[str, Any],
        *,
        context_length: int = 5,
        rollout_steps: int = 40,
    ) -> None:
        self.root, self.episodes, self.infos, self.task_text, metadata = source_records(
            data
        )
        self.tasks = tuple(data["tasks"])
        self.context_length = context_length
        self.image_size = tuple(data["image_size"])
        self.history_frames = data["history_frames"]
        self.cache_size = data["cache_size"]
        self.sampling = data["sampling"]
        self._cache = OrderedDict()
        self.anchors, counts = [], []
        self._subtasks: dict[int, dict] = {}
        self.excluded_incomplete_windows = 0
        self.unselected_windows = 0
        windows = None
        if self.sampling == WINDOWS:
            windows_path = Path(data["windows_path"]).expanduser().resolve()
            metadata = [*metadata, windows_path]
            windows = {
                key: episode["windows"]
                for key, episode in RUBRICS.windows(windows_path)["episodes"].items()
            }
            selected = {f"{e['source']}/{e['episode_index']}" for e in self.episodes}
            self.unselected_windows = sum(
                len(rows) for key, rows in windows.items() if key not in selected
            )
        files = set(metadata)
        for task in self.tasks:
            before = len(self.anchors)
            for eid, episode in enumerate(self.episodes):
                if episode["base_task"] != task:
                    continue
                files.add(self._data_path(episode))
                files.update(self._video_path(episode, camera) for camera in CAMERAS)
                if windows is None:
                    self.anchors.extend(
                        (eid, frame)
                        for frame in anchor_frames(
                            episode["length"],
                            stride=data["anchor_stride"],
                            frames_after=rollout_steps,
                        )
                    )
                    continue
                key = f"{episode['source']}/{episode['episode_index']}"
                for window in windows.get(key, ()):
                    frame = int(window["frame"])
                    # As uniform anchors: the whole rollout before the terminal.
                    if frame + rollout_steps >= episode["length"]:
                        self.excluded_incomplete_windows += 1
                        continue
                    # The window's rubric and subtask; no labels or future records.
                    self._subtasks[len(self.anchors)] = dict(window["subtask"])
                    self.anchors.append((eid, frame))
            counts.append(len(self.anchors) - before)
        self._sampler = TaskAnchorSampler(self.tasks, counts)
        self.identity = {
            "files": source_files(self.root, files),
            "format": "robodojo_prepared_eef_v1",
            "tasks": self.tasks,
            "sources": list(data["sources"]),
            "split": "train",
            "context_length": context_length,
            "image_size": self.image_size,
            "image_resize": "pil_bilinear_v1",
            "rollout_steps": rollout_steps,
            "stride": data["anchor_stride"],
            "horizon": HORIZON,
            "sampling": self.sampling,
            "history_frames": self.history_frames,
        }

    def _data_path(self, episode: dict) -> Path:
        return (
            self.root
            / episode["source"]
            / self.infos[episode["source"]]["data_path"].format(
                chunk_index=int(episode["data/chunk_index"]),
                file_index=int(episode["data/file_index"]),
            )
        )

    def _video_path(self, episode: dict, camera: str) -> Path:
        key = f"observation.images.{camera}"
        return (
            self.root
            / episode["source"]
            / self.infos[episode["source"]]["video_path"].format(
                video_key=key,
                chunk_index=int(episode[f"videos/{key}/chunk_index"]),
                file_index=int(episode[f"videos/{key}/file_index"]),
            )
        )

    def _image_tensor(self, frame: np.ndarray) -> torch.Tensor:
        """Canonicalize expert/rollout views before the shared reset batch."""
        if frame.shape[:2] != self.image_size:
            height, width = self.image_size
            frame = np.array(
                Image.fromarray(frame).resize(
                    (width, height), resample=Image.Resampling.BILINEAR
                )
            )
        return torch.from_numpy(frame)[None]

    def __len__(self) -> int:
        return len(self.anchors)

    def sample_index(self, rng: Random) -> int:
        return self._sampler.sample(rng)

    def anchor_refs(self) -> list[AnchorRef]:
        """Every anchor in dataset order, keyed ``<task>/<source>/<episode>@<frame>``."""
        task_ids = {task: index for index, task in enumerate(self.tasks)}
        refs = []
        for index, (eid, frame) in enumerate(self.anchors):
            episode = self.episodes[eid]
            task = episode["base_task"]
            identity = f"{episode['source']}/{episode['episode_index']}"
            attrs = {
                "episode": identity,
                "source": episode["source"],
                "frame": int(frame),
                "length": int(episode["length"]),
            }
            if index in self._subtasks:
                attrs["subtask"] = self._subtasks[index]["key"]
            refs.append(
                AnchorRef(
                    key=anchor_key(f"{task}/{identity}", frame),
                    task=task,
                    task_id=task_ids[task],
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
            "split": "train",
            "task_anchor_counts": self._sampler.counts(),
            "episode_identities": [
                f"{e['source']}/{e['episode_index']}" for e in self.episodes
            ],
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
        source, task = episode["source"], episode["base_task"]
        start = max(0, anchor - self.context_length + 1)
        action_key = "action.commanded" if source == "rollout" else "action"
        columns = [
            "episode_index",
            "frame_index",
            "task_index",
            "observation.state",
            "observation.state.native",
            action_key,
            "action_valid",
            "action.eef_target_pose_xyzw",
            "action.step_delta_eef_legacy",
        ]
        rows = pq.read_table(
            self._data_path(episode),
            columns=columns,
            filters=[
                ("episode_index", "=", episode["episode_index"]),
                ("frame_index", ">=", start),
                ("frame_index", "<=", anchor),
            ],
        ).to_pylist()
        if [row["frame_index"] for row in rows] != list(
            range(start, anchor + 1)
        ) or not all(row["action_valid"] for row in rows[:-1]):
            raise ValueError(
                "RoboDojo context has missing/reordered frames or invalid past commands."
            )
        # The history a long-memory world model reads is decoded in the same
        # pass as the condition frames (they overlap).
        earliest = (
            max(0, anchor - self.history_frames) if self.history_frames else start
        )
        views, first_frames = {}, {}
        for camera in CAMERAS:
            path = self._video_path(episode, camera)
            offset = episode[f"videos/observation.images.{camera}/from_timestamp"]
            views[camera] = read_video_frames(
                path, timestamps=[offset + i / 25 for i in range(earliest, anchor + 1)]
            )
            if self.history_frames and anchor > 0:
                first_frames[camera] = (
                    views[camera][0]
                    if earliest == 0
                    else read_video_frames(path, timestamps=[offset])[0]
                )
        observations, targets = [], []
        for pos, row in enumerate(rows, start=start - earliest):
            qpos = np.asarray(row["observation.state"], dtype=np.float32)
            native = np.asarray(row["observation.state.native"], dtype=np.float32)
            if (
                qpos.shape != (14,)
                or native.shape != (16,)
                or not np.isfinite(qpos).all()
                or not np.isfinite(native).all()
            ):
                raise ValueError("Invalid RoboDojo recorded state.")
            observations.append(
                {
                    "states": torch.from_numpy(qpos)[None],
                    "images": {c: self._image_tensor(views[c][pos]) for c in CAMERAS},
                    "task_descriptions": [
                        self.task_text[source][int(row["task_index"])]
                    ],
                    "extras": {
                        NATIVE_STATE: torch.from_numpy(native)[None],
                        "robodojo_ik_residual": torch.zeros(1, 2, 2),
                    },
                }
            )
            if pos < anchor - earliest:
                pose = np.asarray(
                    row["action.eef_target_pose_xyzw"], dtype=np.float32
                ).reshape(2, 7)
                grip = np.asarray(
                    row["action.step_delta_eef_legacy"], dtype=np.float32
                )[[9, 19]]
                targets.append(
                    np.concatenate(
                        [pose[:, [0, 1, 2, 6, 3, 4, 5]], grip[:, None]], axis=-1
                    )
                    .reshape(16)
                    .tolist()
                )
        horizon = {
            "mode": HORIZON,
            "max_episode_steps": episode["length"],
            "source_length": episode["length"],
            "source_success": episode.get("success"),
            "truncation": "chunk_boundary_v1",
        }
        provenance = {
            "dataset_root": str(self.root),
            "directory": source,
            "episode_id": episode["episode_index"],
            "episode_identity": f"{source}/{episode['episode_index']}",
            "task": task,
            "anchor_frame": anchor,
            "action_source": action_key,
            "target_source": "action.eef_target_pose_xyzw",
            "episode_horizon": dict(horizon),
        }
        context = WorldModelContext(
            condition_observations=observations,
            condition_actions=[
                torch.tensor(row[action_key], dtype=torch.float32) for row in rows[:-1]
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
                "robodojo_recorded_targets": targets,
            },
        )
        if index in self._subtasks:
            context.metadata[SUBTASK] = dict(self._subtasks[index])
        if first_frames:
            context.metadata[HISTORY_FRAMES] = {
                camera: torch.cat(
                    [
                        self._image_tensor(frame)
                        for frame in views[camera][: anchor - earliest]
                    ]
                )
                for camera in CAMERAS
            }
            context.metadata[FIRST_FRAME] = {
                camera: self._image_tensor(frame)[0]
                for camera, frame in first_frames.items()
            }
        if self.cache_size:
            self._cache[index] = context
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return context.with_metadata(context.metadata)

    def close(self) -> None:
        self._cache.clear()
