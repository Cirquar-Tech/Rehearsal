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

"""Read-only RoboCasa LeRobot v3 windows with past-only C5 and source identities."""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from random import Random
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from rehearsal.core.observation import CAMERA_KEY_PREFIX, EXTRAS, IMAGES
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
from rehearsal.embodiments.robocasa.policy_observation import POLICY_STATE_DIM
from rehearsal.embodiments.robocasa.saros_contract import CAMERAS as SAROS_CAMERAS

#: ``format`` of the windows file (rubric_data ``robocasa/rubric/windows.json``).
WINDOWS_FORMAT = "robocasa_windows"
#: The windows file's source the offline data root holds (its ``rollout``
#: episodes, numbered as the rollout dataset numbers them).
WINDOW_SOURCE = "rollout"
#: A branch rolls out only where the recorded episode covers the whole rollout.
HORIZON = "recorded_episode_length_complete_rollout_v1"
#: Wan history rows are the recorded executed OSC12 inputs (``action.osc``).
DEFAULT_POLICY_STATE_FEATURE = "source.hdf.observations.state"
#: Recording column -> observation camera name, in observation order.
CAMERAS = {f"{CAMERA_KEY_PREFIX}{name}": name for name in SAROS_CAMERAS}
NUMERIC_COLUMNS = (
    "episode_index",
    "frame_index",
    "index",
    "prompt",
    "observation.state",
    "action.osc",
)


def _policy_state_feature(info: Mapping[str, Any]) -> str:
    """Resolve the dataset's declared policy state, without guessing columns."""
    metadata = info.get("rehearsal", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("RoboCasa meta/info.json rehearsal must be a mapping.")
    feature = metadata.get("policy_state_feature", DEFAULT_POLICY_STATE_FEATURE)
    if not isinstance(feature, str) or not feature.strip():
        raise ValueError("RoboCasa rehearsal.policy_state_feature must name a column.")
    descriptor = info["features"].get(feature)
    if descriptor is not None and descriptor.get("shape") != [POLICY_STATE_DIM]:
        raise ValueError(f"RoboCasa policy state feature {feature!r} must be state16.")
    return feature


def _validate_policy_state_shard(path: Path, feature: str) -> None:
    """Validate actual policy columns, reading one column in batches."""
    parquet = pq.ParquetFile(path)
    if feature not in parquet.schema_arrow.names:
        raise ValueError(
            f"RoboCasa policy state feature {feature!r} is missing: {path}"
        )
    dtype = parquet.schema_arrow.field(feature).type
    if not (
        pa.types.is_list(dtype)
        or pa.types.is_large_list(dtype)
        or pa.types.is_fixed_size_list(dtype)
    ) or not (
        pa.types.is_floating(dtype.value_type) or pa.types.is_integer(dtype.value_type)
    ):
        raise ValueError(
            f"RoboCasa policy state feature {feature!r} must be numeric state16: {path}"
        )
    for batch in parquet.iter_batches(columns=[feature], use_threads=False):
        states = batch.column(0)
        values = pc.list_flatten(states)
        if (
            states.null_count
            or values.null_count
            or not pc.all(
                pc.equal(pc.list_value_length(states), POLICY_STATE_DIM)
            ).as_py()
            or not pc.all(
                pc.is_finite(pc.cast(values, pa.float32(), safe=False))
            ).as_py()
        ):
            raise ValueError(
                f"RoboCasa policy state feature {feature!r} must be finite state16: {path}"
            )


def read_windows(path: str | Path) -> dict[str, Any]:
    """The windows file."""
    export = json.loads(Path(path).expanduser().read_text())
    if export.get("format") != WINDOWS_FORMAT:
        raise ValueError(f"RoboCasa windows_path must be a {WINDOWS_FORMAT} file.")
    return export


def window_episodes(export: Mapping[str, Any]) -> dict[int, dict]:
    """The episodes of a windows file's rollout source, by episode index; each
    names its task and lists its windows (``frame``, ``goal``, ``rubric_id``
    among others)."""
    episodes = export["sources"][WINDOW_SOURCE]["episodes"]
    return {int(key): episode for key, episode in episodes.items()}


def selected_tasks(data: Mapping[str, Any]) -> list[str]:
    """The unique tasks ``offline_data.tasks`` lists."""
    tasks = data["tasks"]
    names = [] if isinstance(tasks, (str, Mapping)) else list(tasks)
    if (
        not names
        or len(set(names)) != len(names)
        or not all(
            isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9]+", name)
            for name in names
        )
    ):
        raise ValueError("RoboCasa offline_data.tasks must list unique tasks.")
    return names


def selected_episodes(data: Mapping[str, Any]) -> list[dict]:
    """Lightly validate the selected tasks and episode/video metadata.

    With ``sampling=windows`` the selected tasks' episodes are those the
    windows file describes; otherwise every episode of each task, whose count
    ``expected_episodes`` pins. Episodes are ordered by task, then source
    episode.
    """
    tasks = selected_tasks(data)
    windows = sampling_mode(data) == WINDOWS
    root = Path(data["root"]).expanduser().resolve()
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v3.0":
        raise ValueError("RoboCasa requires a LeRobot v3 export.")
    size = [*data["native_view_size"], 3]
    if any(info["features"][camera]["shape"] != size for camera in CAMERAS):
        raise ValueError(f"RoboCasa videos must be {size}, the native_view_size.")
    policy_state_feature = _policy_state_feature(info)
    records = []
    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        columns = [
            name
            for name in pq.ParquetFile(path).schema_arrow.names
            if not name.startswith("stats/")
        ]
        records.extend(
            row
            for row in pq.read_table(path, columns=columns).to_pylist()
            if row["source_task"] in tasks
        )
    if windows:
        described = {
            index: episode
            for index, episode in window_episodes(
                read_windows(data["windows_path"])
            ).items()
            if episode["task"] in tasks
        }
        without = sorted(set(tasks) - {e["task"] for e in described.values()})
        if without:
            raise ValueError(f"The RoboCasa windows file has no windows for {without}.")
        by_index = {row["episode_index"]: row for row in records}
        if any(
            by_index.get(index, {}).get("source_task") != episode["task"]
            for index, episode in described.items()
        ):
            raise ValueError("RoboCasa windows name episodes the data does not hold.")
        records = [by_index[index] for index in described]
    else:
        for task in tasks:
            count = sum(row["source_task"] == task for row in records)
            if count != data["expected_episodes"]:
                raise ValueError(f"RoboCasa {task} episode count differs from data.")
    records.sort(
        key=lambda row: (tasks.index(row["source_task"]), row["source_episode_index"])
    )
    validated_shards = set()
    for row in records:
        for camera in CAMERAS:
            name = info["video_path"].format(
                video_key=camera,
                chunk_index=row[f"videos/{camera}/chunk_index"],
                file_index=row[f"videos/{camera}/file_index"],
            )
            if not (root / name).is_file():
                raise FileNotFoundError(root / name)
        name = info["data_path"].format(
            chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
        )
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
        if name not in validated_shards:
            _validate_policy_state_shard(root / name, policy_state_feature)
            validated_shards.add(name)
    return records


class RoboCasaOfflineContextDataset:
    """Sample rollout anchors without exposing their future sensor data.

    Anchors are the official windows (``sampling=windows``, each naming its
    subtask) or every ``anchor_stride`` frames (``uniform_anchors``), always
    with the whole ``rollout_steps`` rollout recorded; see rehearsal.data.anchors.
    Contexts are the ``context_length`` recorded observations up to the
    anchor. A task list samples a task uniformly, then one of its anchors;
    ``task`` is then None and each context names its own task. With
    ``history_frames`` > 0 a context past frame 0 also carries up to that many
    recorded frames before the anchor and the episode's frame 0
    (``HISTORY_FRAMES``, ``FIRST_FRAME``), for a long-memory world model.
    """

    def __init__(
        self,
        data: Mapping[str, Any],
        *,
        context_length: int = 5,
        rollout_steps: int = 40,
    ) -> None:
        self.tasks = tuple(selected_tasks(data))
        self.sampling = sampling_mode(data)
        self.rollout_steps = rollout_steps
        self.root = Path(data["root"]).expanduser().resolve()
        self.context_length = context_length
        self.history_frames = int(data["history_frames"])
        self.cache_size = int(data["cache_size"])
        self.episodes = selected_episodes(data)
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.policy_state_feature = _policy_state_feature(self.info)
        files = set((self.root / "meta").rglob("*.parquet"))
        self._cache: OrderedDict[int, WorldModelContext] = OrderedDict()
        files.add(self.root / "meta/info.json")
        # Recorded columns are read, as they are, only for sampled contexts.
        for episode in self.episodes:
            files.add(self._data_path(episode))
            files.update(self._video_path(episode, camera) for camera in CAMERAS)
        if self.sampling == WINDOWS:
            annotation = Path(data["windows_path"]).expanduser().resolve()
            files.add(annotation)
            excluded = self._window_anchors(annotation)
        else:
            annotation, excluded = None, 0
            stride = data["anchor_stride"]
            self.anchors = [
                (idx, frame, None)
                for idx, episode in enumerate(self.episodes)
                for frame in anchor_frames(
                    episode["length"], stride=stride, frames_after=rollout_steps - 1
                )
            ]
        # Episodes, and therefore anchors, are grouped by task in list order.
        self._sampler = TaskAnchorSampler(
            self.tasks,
            [
                sum(
                    self.episodes[idx]["source_task"] == task
                    for idx, _, _ in self.anchors
                )
                for task in self.tasks
            ],
        )
        self.excluded_incomplete_windows = excluded
        identity = {
            "files": source_files(self.root, files),
            "tasks": list(self.tasks),
            "episodes": [
                [e["source_task"], e["source_episode_index"], e["episode_index"]]
                for e in self.episodes
            ],
            "sampling": self.sampling,
            "horizon": HORIZON,
            "context_length": self.context_length,
            "rollout_steps": rollout_steps,
        }
        if annotation is None:
            identity["anchor_stride"] = data["anchor_stride"]
        identity["policy_state_feature"] = self.policy_state_feature
        identity["history_frames"] = self.history_frames
        self.identity = identity

    def _window_anchors(self, annotation: Path) -> int:
        """Anchor at every window with its whole rollout recorded.

        Returns how many windows were left out because the recording ends
        before their rollout does.
        """
        described = window_episodes(read_windows(annotation))
        self.anchors = []
        excluded = 0
        for idx, episode in enumerate(self.episodes):
            for window in described[episode["episode_index"]]["windows"]:
                frame = window["frame"]
                if frame + self.rollout_steps > episode["length"]:
                    excluded += 1
                    continue
                # The window's rubric and goal; no labels or future records.
                self.anchors.append(
                    (idx, frame, {"key": window["rubric_id"], "goal": window["goal"]})
                )
        if not self.anchors:
            raise ValueError("No RoboCasa window has its whole rollout recorded.")
        return excluded

    def _data_path(self, episode: dict) -> Path:
        return self.root / self.info["data_path"].format(
            chunk_index=episode["data/chunk_index"],
            file_index=episode["data/file_index"],
        )

    def _video_path(self, episode: dict, camera: str) -> Path:
        return self.root / self.info["video_path"].format(
            video_key=camera,
            chunk_index=episode[f"videos/{camera}/chunk_index"],
            file_index=episode[f"videos/{camera}/file_index"],
        )

    def __len__(self) -> int:
        return len(self.anchors)

    def sample_index(self, rng: Random) -> int:
        return self._sampler.sample(rng)

    def anchor_refs(self) -> list[AnchorRef]:
        """Every anchor in dataset order, keyed ``<task>/<source episode>@<frame>``."""
        task_ids = {task: index for index, task in enumerate(self.tasks)}
        refs = []
        for index, (eid, frame, subtask) in enumerate(self.anchors):
            episode = self.episodes[eid]
            task = episode["source_task"]
            identity = f"{task}/{episode['source_episode_index']}"
            attrs = {
                "episode": identity,
                "frame": int(frame),
                "length": int(episode["length"]),
                "success": episode["source_success"],
            }
            if subtask is not None:
                attrs["subtask"] = subtask["key"]
            refs.append(
                AnchorRef(
                    key=anchor_key(identity, frame),
                    task=task,
                    task_id=task_ids[task],
                    index=index,
                    attrs=attrs,
                )
            )
        return checked_anchor_refs(refs)

    def summary(self) -> dict:
        result = {
            "tasks": list(self.tasks),
            "episodes": len(self.episodes),
            "episode_identities": [
                f"{episode['source_task']}/{episode['source_episode_index']}"
                for episode in self.episodes
            ],
            "anchor_count": len(self),
            "sampling": self.sampling,
            "excluded_incomplete_windows": self.excluded_incomplete_windows,
        }
        result["task_anchor_counts"] = self._sampler.counts()
        return result

    def __getitem__(self, index: int) -> WorldModelContext:
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index in self._cache:
            context = self._cache.pop(index)
            self._cache[index] = context
            return context.with_metadata(context.metadata)
        eid, anchor, subtask = self.anchors[index]
        episode = self.episodes[eid]
        task = episode["source_task"]
        start = max(0, anchor - self.context_length + 1)
        path = self._data_path(episode)
        rows = pq.read_table(
            path,
            columns=[*NUMERIC_COLUMNS, self.policy_state_feature],
            filters=[
                ("episode_index", "=", episode["episode_index"]),
                ("frame_index", ">=", start),
                ("frame_index", "<=", anchor),
            ],
        ).to_pylist()
        # The history a long-memory world model reads is decoded in the same
        # pass as the condition frames (they overlap).
        earliest = (
            max(0, anchor - self.history_frames) if self.history_frames else start
        )
        views, first_frames = {}, {}
        for camera, key in CAMERAS.items():
            path = self._video_path(episode, camera)
            offset = episode[f"videos/{camera}/from_timestamp"]
            views[key] = read_video_frames(
                path,
                timestamps=[
                    offset + i / self.info["fps"] for i in range(earliest, anchor + 1)
                ],
            )
            if self.history_frames and anchor > 0:
                first_frames[key] = (
                    views[key][0]
                    if earliest == 0
                    else read_video_frames(path, timestamps=[offset])[0]
                )
        observations = []
        for pos, row in enumerate(rows, start=start - earliest):
            obs = {
                "states": torch.tensor([row["observation.state"]], dtype=torch.float32),
                IMAGES: {
                    name: torch.from_numpy(views[name][pos])[None]
                    for name in CAMERAS.values()
                },
                "task_descriptions": [episode["tasks"][0]],
                # The selected dataset feature may be recorded or preparation-derived.
                EXTRAS: {
                    "policy_states": torch.tensor(
                        [row[self.policy_state_feature]], dtype=torch.float32
                    )
                },
            }
            observations.append(obs)
        horizon = {
            "mode": HORIZON,
            "max_episode_steps": episode["length"],
            "source_length": episode["length"],
            "source_success": episode["source_success"],
            "truncation": "chunk_boundary_v1",
        }
        source = {
            "dataset_root": str(self.root),
            "task": task,
            "episode_id": episode["episode_index"],
            "source_episode_id": episode["source_episode_index"],
            "episode_identity": f"{task}/{episode['source_episode_index']}",
            "anchor_frame": anchor,
            "episode_horizon": dict(horizon),
        }
        if self.policy_state_feature != DEFAULT_POLICY_STATE_FEATURE:
            source["policy_state_feature"] = self.policy_state_feature
        metadata = {
            "source_type": "offline",
            "is_real": True,
            "task": task,
            "episode_id": episode["episode_index"],
            "offline_source": source,
            "offline_anchor_index": index,
            "offline_anchor_frame": anchor,
            "episode_horizon": horizon,
            "episode_elapsed_steps": anchor,
            "context_start_step": start,
            "context_end_step": anchor + 1,
            "step_count": 0,
        }
        if subtask is not None:
            metadata[SUBTASK] = dict(subtask)
        if first_frames:
            metadata[HISTORY_FRAMES] = {
                name: torch.stack(
                    [
                        torch.from_numpy(frame)
                        for frame in views[name][: anchor - earliest]
                    ]
                )
                for name in CAMERAS.values()
            }
            metadata[FIRST_FRAME] = {
                name: torch.from_numpy(frame) for name, frame in first_frames.items()
            }
        context = WorldModelContext(
            condition_observations=observations,
            condition_actions=[
                torch.tensor(row["action.osc"], dtype=torch.float32)
                for row in rows[:-1]
            ],
            task_description=episode["tasks"][0],
            metadata=metadata,
        )
        if self.cache_size:
            self._cache[index] = context
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return context.with_metadata(context.metadata)

    def close(self) -> None:
        self._cache.clear()
