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

"""Unitree G1-D resets from task manifests and their HDF5 recordings.

Each anchor reads up to C observations ending at the anchor and the C-1
commands between them. Keep the anchor's waist pitch setpoint for the rollout.
The first world-model call also needs the original recorded body commands.
"""

from __future__ import annotations

import io
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from random import Random
from typing import Any

import h5py
import numpy as np
import torch
from PIL import Image

from rehearsal.core.observation import IMAGES
from rehearsal.core.world_model_io import WorldModelContext
from rehearsal.data.anchors import (
    SUBTASK,
    WINDOWS,
    AnchorRef,
    TaskAnchorSampler,
    anchor_frames,
    anchor_key,
    checked_anchor_refs,
    read_windows,
    source_files,
)
from rehearsal.embodiments.unitree.actions import policy_actions
from rehearsal.embodiments.unitree.embodiment import CAMERAS, ROBOT_MODEL


@dataclass(frozen=True)
class _Episode:
    task: str
    path: Path
    length: int
    success: bool

    @property
    def key(self) -> str:
        return f"{self.task}/{self.path.stem}"


def _native_states(h: h5py.File, frames: slice) -> torch.Tensor:
    """Measured joints, openings, lift height, waist angles and pitch velocity."""
    states = np.column_stack(
        [
            h[key][frames]
            for key in (
                "joint_states",
                "gripper_state",
                "lift_height",
                "waist_state",
                "waist_pitch_velocity",
            )
        ]
    ).astype(np.float32)
    valid = np.isfinite(states)
    if "source_valid" in h:
        sources = h["source_valid"][frames].astype(bool)
        valid[:, :14] &= sources[:, :1]
        valid[:, 16] &= sources[:, 3]
    if states.shape[1] != 20 or not valid[:, :14].all():
        raise ValueError(f"{h.filename}: invalid {ROBOT_MODEL} state or arm geometry.")
    # The training export zeroes unavailable auxiliary feedback.
    states[~valid] = 0
    return torch.from_numpy(states)


def _commands(h: h5py.File, transitions: slice) -> torch.Tensor:
    """Issued commands, with the same row alignment as the training export."""
    rows = np.column_stack(
        [
            h[key][transitions]
            for key in (
                "actions",
                "gripper_action",
                "agv_cmd",
                "waist_pitch_action",
                "waist_pitch_action_velocity",
            )
        ]
    ).astype(np.float32)
    if rows.shape[1] != 21 or not np.isfinite(rows).all():
        raise ValueError(f"{h.filename}: invalid {ROBOT_MODEL} recorded commands.")
    return torch.from_numpy(rows)


def _image(encoded: np.ndarray, size: tuple[int, int]) -> torch.Tensor:
    """Decode a single compressed camera payload as a batched uint8 RGB frame."""
    with Image.open(io.BytesIO(bytes(encoded))) as image:
        rgb = image.convert("RGB").resize(size[::-1], Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(rgb))[None]


class UnitreeOfflineContextDataset:
    """Sample tasks uniformly, then starts that leave room for the full rollout."""

    def __init__(
        self, data: Mapping[str, Any], *, context_length: int, rollout_steps: int
    ) -> None:
        self.root = Path(data["root"]).expanduser().resolve()
        self.tasks = tuple(data["tasks"])
        self.context_length = context_length
        self.image_size = tuple(data["image_size"])
        self.sampling = data["sampling"]
        self.episodes: list[_Episode] = []
        self.anchors: list[tuple[int, int]] = []
        self._subtasks: dict[int, dict] = {}
        self.excluded_incomplete_windows = 0
        files = set()
        windows = {}
        if self.sampling == WINDOWS:
            path = Path(data["windows_path"]).expanduser().resolve()
            windows = read_windows(path)
            files.add(path)
        counts = []
        for task in self.tasks:
            before = len(self.anchors)
            directory = self.root / f"{task}_clean"
            manifest = directory / "manifest.json"
            files.add(manifest)
            payload = json.loads(manifest.read_text())
            if payload["task"] != task:
                raise ValueError(f"{directory}: manifest belongs to another task.")
            for row in payload["episodes"]:
                path = directory / row["path"]
                files.add(path)
                episode = _Episode(task, path, row["frame_count"], row["success"])
                eid = len(self.episodes)
                self.episodes.append(episode)
                if self.sampling == WINDOWS:
                    for window in windows.pop(episode.key, ()):
                        frame = int(window["frame"])
                        if frame < 0 or frame + rollout_steps >= episode.length:
                            self.excluded_incomplete_windows += 1
                            continue
                        self._subtasks[len(self.anchors)] = window["subtask"]
                        self.anchors.append((eid, frame))
                else:
                    self.anchors.extend(
                        (eid, frame)
                        for frame in anchor_frames(
                            episode.length,
                            stride=data["anchor_stride"],
                            frames_after=rollout_steps,
                        )
                    )
            counts.append(len(self.anchors) - before)
        self.unselected_windows = sum(map(len, windows.values()))
        self._sampler = TaskAnchorSampler(self.tasks, counts)
        self.identity = {
            "format": "unitree_g1d_hdf5_v1",
            "files": source_files(self.root, files),
            "tasks": self.tasks,
            "image_size": self.image_size,
            "context_length": context_length,
            "rollout_steps": rollout_steps,
            "sampling": self.sampling,
            "stride": data["anchor_stride"],
        }
        self._cached = lru_cache(maxsize=data["cache_size"])(self._read)

    def __len__(self) -> int:
        return len(self.anchors)

    def sample_index(self, rng: Random) -> int:
        return self._sampler.sample(rng)

    def anchor_refs(self) -> list[AnchorRef]:
        task_ids = {task: i for i, task in enumerate(self.tasks)}
        refs = []
        for index, (eid, frame) in enumerate(self.anchors):
            episode = self.episodes[eid]
            attrs = {
                "episode": episode.key,
                "frame": frame,
                "length": episode.length,
                "success": episode.success,
            }
            if index in self._subtasks:
                attrs["subtask"] = self._subtasks[index]["key"]
            refs.append(
                AnchorRef(
                    key=anchor_key(episode.key, frame),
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
            "episodes": len(self.episodes),
            "anchor_count": len(self),
            "sampling": self.sampling,
            "excluded_incomplete_windows": self.excluded_incomplete_windows,
            "unselected_windows": self.unselected_windows,
            "task_anchor_counts": self._sampler.counts(),
            "episode_identities": [episode.key for episode in self.episodes],
        }

    def __getitem__(self, index: int) -> WorldModelContext:
        if not 0 <= index < len(self):
            raise IndexError(index)
        context = self._cached(index)
        return context.with_metadata(context.metadata)

    def _read(self, index: int) -> WorldModelContext:
        eid, anchor = self.anchors[index]
        episode = self.episodes[eid]
        start = max(0, anchor + 1 - self.context_length)
        frames = slice(start, anchor + 1)
        with h5py.File(episode.path, "r") as h:
            if len(h["joint_states"]) != episode.length:
                raise ValueError(f"{episode.path}: frame count differs from manifest.")
            instruction = h.attrs["task_text"]
            if isinstance(instruction, bytes):
                instruction = instruction.decode()
            native = _native_states(h, frames)
            commands = _commands(h, slice(start, anchor))
            # The held setpoint is independent of the policy command.
            waist_pitch_target = float(h["waist_pitch_action"][anchor])
            if not np.isfinite(waist_pitch_target):
                raise ValueError(
                    f"{episode.path}: invalid {ROBOT_MODEL} waist pitch target."
                )
            cameras = {name: h["cameras"][name][frames] for name in CAMERAS}
            observations = [
                {
                    "states": state[None],
                    IMAGES: {
                        name: _image(images[i], self.image_size)
                        for name, images in cameras.items()
                    },
                    "task_descriptions": [instruction],
                }
                for i, state in enumerate(native)
            ]
        horizon = {
            "mode": "recorded_episode_length",
            "max_episode_steps": episode.length,
            "source_length": episode.length,
            "source_success": episode.success,
            "truncation": "chunk_boundary",
        }
        metadata = {
            "source_type": "offline",
            "is_real": True,
            "task": episode.task,
            "episode_id": episode.path.stem,
            "offline_source": {
                "dataset_root": str(self.root),
                "episode_identity": episode.key,
                "episode_id": episode.path.stem,
                "task": episode.task,
                "anchor_frame": anchor,
                "episode_horizon": dict(horizon),
            },
            "offline_anchor_index": index,
            "offline_anchor_frame": anchor,
            "episode_horizon": horizon,
            "episode_elapsed_steps": anchor,
            "context_start_step": start,
            "context_end_step": anchor + 1,
            "step_count": 0,
            "unitree_recorded_commands": commands,
            "unitree_waist_pitch_target": waist_pitch_target,
        }
        if index in self._subtasks:
            metadata[SUBTASK] = dict(self._subtasks[index])
        return WorldModelContext(
            condition_observations=observations,
            # Row t holds the lift height measured at t, before the transition.
            condition_actions=list(policy_actions(commands, native[:-1, 16]).unbind()),
            task_description=instruction,
            metadata=metadata,
        )

    def close(self) -> None:
        self._cached.cache_clear()
