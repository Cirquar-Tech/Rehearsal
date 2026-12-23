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

"""Read-only LeRobot v3 resets for recorded Aloha tasks (embedded RGB Parquet).

Observations keep native RGB; each model resizes its own copies. With
``history_frames`` > 0 a context past frame 0 also carries up to that many
recorded frames before the anchor and the episode's frame 0
(``HISTORY_FRAMES``, ``FIRST_FRAME``) for a long-memory world model, resized
to ``history_image_size`` (PIL bilinear) so they stay small.
"""

from __future__ import annotations

import io
import json
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import pairwise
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
    read_windows,
    sampling_mode,
    source_files,
)
from rehearsal.embodiments.aloha_realworld.actions import GRIPPER_UNIT

EPISODE_HORIZON = "success_unbounded_failure_episode_length_v1"
#: Head, left-wrist and right-wrist cameras, in observation order.
CAMERAS = ("head", "left_wrist", "right_wrist")


def validate_realworld_task_selection(data: Mapping[str, Any]) -> tuple[str, ...]:
    tasks = data["tasks"]
    if not tasks or isinstance(tasks, (str, bytes)):
        raise ValueError("Realworld requires explicit tasks and task=null.")
    if len(set(tasks)) != len(tasks):
        raise ValueError("Duplicate realworld tasks.")
    sources = data["task_sources"]
    if not isinstance(sources, Mapping) or set(sources) != set(tasks):
        raise ValueError("task_sources must describe exactly the selected tasks.")
    directories = []
    for task in tasks:
        if (
            not isinstance(task, str)
            or Path(task).name != task
            or task in {"", ".", ".."}
        ):
            raise ValueError("Invalid logical task name.")
        if not sources[task]:
            raise ValueError(f"No sources for {task}.")
        for source in sources[task]:
            if not isinstance(source, Mapping) or set(source) != {
                "directory",
                "expected_episodes",
            }:
                raise ValueError("Each source needs directory and expected_episodes.")
            name, count = source["directory"], source["expected_episodes"]
            if (
                not isinstance(name, str)
                or Path(name).name != name
                or name in {"", ".", ".."}
            ):
                raise ValueError("Each source must be one directory name.")
            if type(count) is not int or count < 1:
                raise ValueError("Each source requires a positive episode count.")
            directories.append(name)
    if len(set(directories)) != len(directories):
        raise ValueError("Realworld sources cannot be pooled twice.")
    sampling_mode(data)
    return tuple(tasks)


@dataclass(frozen=True)
class LeRobotEpisode:
    task: str
    directory: str
    episode_id: int
    num_frames: int
    success: bool
    instruction: str
    source_episode_id: str
    # (file, local start, local stop); source episodes may span multiple files.
    segments: tuple[tuple[Path, int, int], ...]


class RealWorldOfflineContextDataset:
    """Past-only contexts at anchors of recorded episodes (see rehearsal.data.anchors).

    A windows file keys episodes by ``<directory>/<episode_index>``.
    """

    def __init__(self, data: Mapping[str, Any], *, context_length: int = 5) -> None:
        # Config validation already checked the task selection.
        self.tasks = tuple(data["tasks"])
        self.sampling = sampling_mode(data)
        self.root = Path(data["root"]).expanduser().resolve()
        self.context_length = context_length
        self.cache_size = data["cache_size"]
        stride = data["anchor_stride"]
        # The recordings' camera size; each source's info.json must match it.
        self.native_view_size = tuple(data["native_view_size"])
        self.history_frames = data["history_frames"]
        self.history_image_size = tuple(data["history_image_size"])
        self._cache = OrderedDict()
        self._files: set[Path] = set()
        windows = None
        if self.sampling == WINDOWS:
            windows_path = Path(data["windows_path"]).expanduser().resolve()
            self._files.add(windows_path)
            windows = read_windows(windows_path)
        self.episodes = []
        self.anchors = []
        self._subtasks = {}
        self.excluded_incomplete_windows = 0
        counts = []
        for task in self.tasks:
            first = len(self.anchors)
            for source in data["task_sources"][task]:
                for episode in self._index_source(task, source):
                    episode_index = len(self.episodes)
                    self.episodes.append(episode)
                    if windows is None:
                        # The terminal frame has no next transition.
                        self.anchors.extend(
                            (episode_index, row)
                            for row in anchor_frames(
                                episode.num_frames, stride=stride, frames_after=1
                            )
                        )
                        continue
                    key = f"{episode.directory}/{episode.episode_id}"
                    for window in windows.get(key, ()):
                        if window["frame"] >= episode.num_frames - 1:
                            self.excluded_incomplete_windows += 1
                            continue
                        if window.get("subtask") is not None:
                            self._subtasks[len(self.anchors)] = window["subtask"]
                        self.anchors.append((episode_index, window["frame"]))
            counts.append(len(self.anchors) - first)
        if windows is not None:
            known = {f"{e.directory}/{e.episode_id}" for e in self.episodes}
            unknown = sorted(set(windows) - known)
            if unknown:
                raise ValueError(f"Windows name unselected episodes: {unknown[:5]}.")
        self._sampler = TaskAnchorSampler(self.tasks, counts)
        identity = {
            "format": "lerobot_v3_embedded_rgb_v1",
            "files": source_files(self.root, self._files),
            "tasks": self.tasks,
            "sources": {
                task: [dict(s) for s in data["task_sources"][task]]
                for task in self.tasks
            },
            "sampling": self.sampling,
            "context_length": context_length,
            "anchor_stride": stride,
            "episode_horizon": EPISODE_HORIZON,
            # Native RGB; each model resizes its own copies.
            "images": "native_rgb_v1",
            "native_view_size": list(self.native_view_size),
        }
        if self.history_frames:
            identity["history_frames"] = self.history_frames
            identity["history_image_size"] = list(self.history_image_size)
        if windows is not None:
            del identity["anchor_stride"]
        self.identity = identity
        self.episodes = tuple(self.episodes)
        self.anchors = tuple(self.anchors)

    def _index_source(
        self, task: str, source: Mapping[str, Any]
    ) -> Iterator[LeRobotEpisode]:
        directory = source["directory"]
        root = self.root / directory
        info_path, tasks_path = root / "meta/info.json", root / "meta/tasks.parquet"
        self._files.update((info_path, tasks_path))
        info = json.loads(info_path.read_text())
        for camera in CAMERAS:
            if info["features"][CAMERA_KEY_PREFIX + camera]["shape"] != [
                *self.native_view_size,
                3,
            ]:
                raise ValueError(f"{directory}: {camera} is not native_view_size.")
        tasks = {
            row["task_index"]: row["task"]
            for row in pq.read_table(tasks_path).to_pylist()
        }
        for path in sorted((root / "meta/episodes").rglob("*.parquet")):
            self._files.add(path)
        segments, labels = {}, {}
        columns = ["episode_index", "task_index", "task_success", "source_episode_id"]
        for path in sorted((root / "data").rglob("*.parquet")):
            self._files.add(path)
            arrays = {
                name: column.to_numpy()
                for name, column in zip(
                    columns, pq.read_table(path, columns=columns).columns, strict=True
                )
            }
            ids = arrays["episode_index"]
            cuts = [0, *(np.flatnonzero(ids[1:] != ids[:-1]) + 1).tolist(), len(ids)]
            # Rows are in episode order; labels are constant within an episode.
            for start, stop in pairwise(cuts):
                eid = int(ids[start])
                segments.setdefault(eid, []).append((path, start, stop))
                labels[eid] = (
                    bool(arrays["task_success"][start]),
                    tasks[int(arrays["task_index"][start])],
                    str(arrays["source_episode_id"][start]),
                )
        for eid in sorted(segments):
            length = sum(stop - start for _, start, stop in segments[eid])
            success, instruction, sid = labels[eid]
            yield LeRobotEpisode(
                task,
                directory,
                eid,
                length,
                success,
                instruction,
                sid,
                tuple(segments[eid]),
            )

    def __len__(self) -> int:
        return len(self.anchors)

    def sample_index(self, rng: Random) -> int:
        return self._sampler.sample(rng)

    def anchor_refs(self) -> list[AnchorRef]:
        """Every anchor in dataset order, keyed ``<task>/<directory>/<episode>@<frame>``."""
        task_ids = {task: index for index, task in enumerate(self.tasks)}
        refs = []
        for index, (eid, frame) in enumerate(self.anchors):
            episode = self.episodes[eid]
            identity = f"{episode.directory}/{episode.episode_id}"
            attrs = {
                "episode": identity,
                "frame": int(frame),
                "length": int(episode.num_frames),
                "success": bool(episode.success),
            }
            subtask = self._subtasks.get(index)
            if subtask is not None:
                attrs["subtask"] = subtask["key"]
            refs.append(
                AnchorRef(
                    key=anchor_key(f"{episode.task}/{identity}", frame),
                    task=episode.task,
                    task_id=task_ids[episode.task],
                    index=index,
                    attrs=attrs,
                )
            )
        return checked_anchor_refs(refs)

    def summary(self) -> dict[str, Any]:
        return {
            "tasks": list(self.tasks),
            "num_tasks": len(self.tasks),
            "episodes": len(self.episodes),
            "anchor_count": len(self),
            "success_episodes": sum(e.success for e in self.episodes),
            "failed_episodes": sum(not e.success for e in self.episodes),
            "total_frames": sum(e.num_frames for e in self.episodes),
            "sampling": self.sampling,
            "task_anchor_counts": self._sampler.counts(),
            "excluded_incomplete_windows": self.excluded_incomplete_windows,
            "episode_identities": [
                f"{e.directory}/{e.episode_id}" for e in self.episodes
            ],
        }

    def __getitem__(self, index: int) -> WorldModelContext:
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index in self._cache:
            context = self._cache.pop(index)
            self._cache[index] = context
            return context.with_metadata(context.metadata)
        episode_index, anchor = self.anchors[index]
        episode = self.episodes[episode_index]
        start, stop = max(0, anchor - self.context_length + 1), anchor + 1
        image_columns = [CAMERA_KEY_PREFIX + camera for camera in CAMERAS]
        rows = self._rows(
            episode, start, stop, ["observation.state", "action", *image_columns]
        )
        observations = []
        for row in rows:
            observation = {
                "states": torch.tensor([row["observation.state"]], dtype=torch.float32),
                "task_descriptions": [episode.instruction],
            }
            images = {}
            for camera in CAMERAS:
                encoded = row[CAMERA_KEY_PREFIX + camera]
                with Image.open(io.BytesIO(encoded["bytes"])) as image:
                    images[camera] = torch.from_numpy(np.array(image, dtype=np.uint8))[
                        None
                    ]
            observation[IMAGES] = images
            observations.append(observation)
        history = {}
        if self.history_frames and anchor > 0:
            earliest = max(0, anchor - self.history_frames)
            past = self._rows(episode, earliest, anchor, image_columns)
            first = (
                past[0]
                if earliest == 0
                else self._rows(episode, 0, 1, image_columns)[0]
            )
            history[HISTORY_FRAMES] = {
                camera: torch.stack([self._history_image(row, camera) for row in past])
                for camera in CAMERAS
            }
            history[FIRST_FRAME] = {
                camera: self._history_image(first, camera) for camera in CAMERAS
            }
        horizon = {
            "mode": EPISODE_HORIZON,
            "max_episode_steps": None if episode.success else episode.num_frames,
            "source_success": episode.success,
            "source_length": episode.num_frames,
            "truncation": "chunk_boundary_v1",
        }
        source = {
            "dataset_root": str(self.root),
            "directory": episode.directory,
            "task": episode.task,
            "episode_id": episode.episode_id,
            "source_episode_id": episode.source_episode_id,
            "episode_identity": f"{episode.directory}/{episode.episode_id}",
            "parquet_paths": [str(p) for p, _, _ in episode.segments],
            "anchor_frame": anchor,
            "camera_dataset_keys": {
                camera: CAMERA_KEY_PREFIX + camera for camera in CAMERAS
            },
            "episode_horizon": dict(horizon),
        }
        context = WorldModelContext(
            condition_observations=observations,
            # Row t is the recorded command for transition t; never use state as action.
            condition_actions=[
                torch.tensor(row["action"], dtype=torch.float32) for row in rows[:-1]
            ],
            task_description=episode.instruction,
            metadata={
                "source_type": "offline",
                "is_real": True,
                "task": episode.task,
                "episode_id": episode.episode_id,
                "offline_source": source,
                "offline_anchor_index": index,
                "offline_anchor_frame": anchor,
                "episode_horizon": horizon,
                "episode_elapsed_steps": anchor,
                "context_start_step": start,
                "context_end_step": stop,
                "step_count": 0,
                **(
                    {SUBTASK: dict(self._subtasks[index])}
                    if index in self._subtasks
                    else {}
                ),
                **history,
            },
        )
        if self.cache_size:
            self._cache[index] = context
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
            return context.with_metadata(context.metadata)
        return context

    def _rows(
        self, episode: LeRobotEpisode, start: int, stop: int, columns: list[str]
    ) -> list[dict[str, Any]]:
        """Episode rows ``start..stop-1`` of ``columns``, read by intersecting row group."""
        rows, offset = [], 0
        for path, lo, hi in episode.segments:
            a, b = max(start - offset, 0), min(stop - offset, hi - lo)
            if a < b:
                # Read only intersecting row groups; decode images only after slicing.
                with pq.ParquetFile(path) as file:
                    group_offset = 0
                    for group in range(file.num_row_groups):
                        count = file.metadata.row_group(group).num_rows
                        left, right = (
                            max(lo + a - group_offset, 0),
                            min(lo + b - group_offset, count),
                        )
                        if left < right:
                            rows.extend(
                                file.read_row_group(group, columns=columns)
                                .slice(left, right - left)
                                .to_pylist()
                            )
                        group_offset += count
            offset += hi - lo
        return rows

    def _history_image(self, row: dict[str, Any], camera: str) -> torch.Tensor:
        """A recorded frame as uint8 ``[H, W, 3]`` at ``history_image_size``."""
        height, width = self.history_image_size
        with Image.open(io.BytesIO(row[CAMERA_KEY_PREFIX + camera]["bytes"])) as image:
            resized = image.convert("RGB").resize(
                (width, height), Image.Resampling.BILINEAR
            )
        return torch.from_numpy(np.array(resized, dtype=np.uint8))

    def close(self) -> None:
        self._cache.clear()


def realworld_transition_state_schema(*, chunk_idx: int) -> dict[str, Any]:
    """Describe observations actually consumed by the policy and next WM chunk."""
    layout = [
        name
        for arm in ("left", "right")
        for name in (*(f"{arm}_joint_{i}" for i in range(1, 7)), f"{arm}_gripper")
    ]
    common = {
        "source": {
            "frame_0": "offline_dataset.observation.state"
            if chunk_idx == 0
            else "previous_chunk.observations[-1].states",
            "frames_1_20": "world_model_output.observations[*].states",
        },
        "layout": layout,
        "units": (["rad"] * 6 + [GRIPPER_UNIT]) * 2,
        "normalization": "unnormalized_native_joint_space",
        "generated_semantics": "predicted_native_slave_joint_state",
        "gripper_semantics": "SDK_native_position_unclipped",
        "frame_alignment": {
            "frame_0": "last_condition_observation",
            "frames_1_20": "generated_observations_0_19",
        },
    }
    return {
        "policy_qpos14": {
            **common,
            "type": "aloha_policy_qpos14",
            "policy_state_source": "predicted_native_joint14_v1",
        },
        "wm_joint14": {**common, "type": "aloha_native_joint14"},
    }
