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

"""Videos of imagined branches.

Each frame stacks the observation's cameras vertically; a video tiles the
recorded branches of one worker and one step side by side, each branch
running from its anchor's last recorded frame through every generated frame
(a branch that ended keeps showing its last frame).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from PIL import Image

from rehearsal.core.observation import IMAGES
from rehearsal.core.world_model_io import index_nested

if TYPE_CHECKING:
    from rehearsal.rollout.imagined import ChunkRecord


def frames_for_batch_index(frames: Any, batch_idx: int) -> list[Any]:
    if frames is None:
        return []
    if isinstance(frames, torch.Tensor):
        if frames.ndim >= 4 and frames.shape[0] > batch_idx:
            return [index_nested(frames, batch_idx, keepdim=False)]
        return [frames]
    if isinstance(frames, (list, tuple)):
        if not frames:
            return []
        if len(frames) > batch_idx and isinstance(frames[batch_idx], list):
            return list(frames[batch_idx])
        if len(frames) > batch_idx and isinstance(frames[batch_idx], tuple):
            return list(frames[batch_idx])
        if len(frames) > batch_idx:
            return [frames[batch_idx]]
    return [frames]


def video_frame_to_uint8(frame: Any) -> np.ndarray:
    """One RGB ``[H, W, 3]`` uint8 frame from a tensor or array."""
    if isinstance(frame, torch.Tensor):
        array = frame.detach().cpu().numpy()
    else:
        array = np.asarray(frame)
    if array.ndim == 4:
        if array.shape[0] != 1:
            raise ValueError(
                "Expected a single video frame, got a temporal or batched "
                f"array with shape {array.shape}."
            )
        array = array[0]
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=-1)
    if array.ndim == 3 and array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
        array = np.transpose(array, (1, 2, 0))
    if array.dtype == np.uint8:
        uint8_array = array.copy()
    else:
        if np.issubdtype(array.dtype, np.floating):
            if array.size and array.min() >= -1.01 and array.max() <= 1.01:
                array = (array + 1.0) / 2.0 if array.min() < 0 else array
                array = array * 255.0
        uint8_array = np.clip(array, 0, 255).astype(np.uint8)
    if uint8_array.ndim == 3 and uint8_array.shape[-1] == 1:
        uint8_array = np.repeat(uint8_array, 3, axis=-1)
    if uint8_array.ndim == 3 and uint8_array.shape[-1] == 4:
        uint8_array = uint8_array[..., :3]
    return np.ascontiguousarray(uint8_array)


def video_value_to_uint8_frames(frame: Any) -> list[np.ndarray]:
    """Every frame of a value that may hold several (``[T, H, W, 3]``...)."""
    if frame is None:
        return []
    if isinstance(frame, torch.Tensor):
        array = frame.detach().cpu().numpy()
    else:
        array = np.asarray(frame)
    if array.ndim >= 5:
        if array.shape[0] == 1:
            return video_value_to_uint8_frames(array[0])
        frames = []
        for item in array:
            frames.extend(video_value_to_uint8_frames(item))
        return frames
    if array.ndim == 4:
        return [video_frame_to_uint8(item) for item in array]
    if (
        array.ndim == 3
        and array.shape[0] not in (1, 3, 4)
        and array.shape[-1] not in (1, 3, 4)
    ):
        return [video_frame_to_uint8(item) for item in array]
    return [video_frame_to_uint8(array)]


def video_frames_for_value(value: Any, batch_idx: int) -> list[np.ndarray]:
    frames = []
    for frame in frames_for_batch_index(value, batch_idx):
        frames.extend(video_value_to_uint8_frames(frame))
    return frames


def pad_video_frame_to_size(frame: Any, *, height: int, width: int) -> np.ndarray:
    image = video_frame_to_uint8(frame)
    if int(image.shape[0]) == int(height) and int(image.shape[1]) == int(width):
        return np.ascontiguousarray(image)
    padded = np.zeros((int(height), int(width), 3), dtype=image.dtype)
    padded[: image.shape[0], : image.shape[1], :] = image
    return np.ascontiguousarray(padded)


def pad_video_frames_to_common_size(frames: list[Any]) -> list[np.ndarray]:
    if not frames:
        return []
    uint8_frames = [video_frame_to_uint8(frame) for frame in frames]
    height = max(int(frame.shape[0]) for frame in uint8_frames)
    width = max(int(frame.shape[1]) for frame in uint8_frames)
    return [
        pad_video_frame_to_size(frame, height=height, width=width)
        for frame in uint8_frames
    ]


def composite_view_frames(
    observation: dict[str, Any],
    *,
    batch_idx: int,
    view_size: tuple[int, int] | None = None,
) -> list[np.ndarray]:
    """Stack the named cameras vertically, in observation order.

    ``view_size`` resizes every view (PIL bilinear) so recorded frames tile
    like the world model's generated ones.
    """
    view_sequences = []
    for image in (observation.get(IMAGES) or {}).values():
        frames = video_frames_for_value(image, batch_idx)
        if view_size is not None:
            height, width = view_size
            frames = [
                frame
                if frame.shape[:2] == (height, width)
                else np.asarray(
                    Image.fromarray(frame).resize(
                        (width, height), Image.Resampling.BILINEAR
                    ),
                    dtype=np.uint8,
                )
                for frame in frames
            ]
        if frames:
            view_sequences.append(frames)
    if not view_sequences:
        return []
    max_frame_count = max(len(frames) for frames in view_sequences)
    composite_frames = []
    for frame_idx in range(max_frame_count):
        timestep_views = [
            frames[min(frame_idx, len(frames) - 1)] for frames in view_sequences
        ]
        max_width = max(int(frame.shape[1]) for frame in timestep_views)
        padded_views = [
            pad_video_frame_to_size(frame, height=int(frame.shape[0]), width=max_width)
            for frame in timestep_views
        ]
        composite_frames.append(np.ascontiguousarray(np.concatenate(padded_views)))
    return composite_frames


def tile_grid(frames: list[np.ndarray], rows: int) -> np.ndarray:
    """``frames`` in a grid of ``rows`` rows, filled column by column.

    Each cell is as large as the largest frame; a smaller frame sits in its
    cell's top-left corner and empty cells stay black.
    """
    height = max(frame.shape[0] for frame in frames)
    width = max(frame.shape[1] for frame in frames)
    columns = math.ceil(len(frames) / rows)
    grid = np.zeros((rows * height, columns * width, 3), dtype=np.uint8)
    for index, frame in enumerate(frames):
        top, left = (index % rows) * height, (index // rows) * width
        grid[top : top + frame.shape[0], left : left + frame.shape[1]] = frame
    return grid


def tiled_video(sequences: list[list[np.ndarray]]) -> list[np.ndarray]:
    """One video tiling the frame sequences in a square-ish grid."""
    sequences = [sequence for sequence in sequences if sequence]
    if not sequences:
        return []
    count = max(len(frames) for frames in sequences)
    nrows = max(1, math.ceil(math.sqrt(len(sequences))))
    tiled = []
    for index in range(count):
        frames = [
            video_frame_to_uint8(frames[min(index, len(frames) - 1)])
            for frames in sequences
        ]
        tile = tile_grid(frames, rows=nrows) if len(frames) > 1 else frames[0]
        tiled.append(video_frame_to_uint8(tile))
    return pad_video_frames_to_common_size(tiled)


@dataclass
class _Clip:
    """One branch on its robot's clock."""

    fps: int
    frames: list[np.ndarray] = field(default_factory=list)

    def at_fps(self, fps: int) -> list[np.ndarray]:
        """Hold each frame until the next source timestamp."""
        count = math.ceil(len(self.frames) * fps / self.fps)
        return [self.frames[i * self.fps // fps] for i in range(count)]


class VideoRecorder:
    """Tile the first branches of each step at the highest recorded frame rate."""

    def __init__(self, *, branches: int) -> None:
        self.branches = int(branches)
        self._clips: dict[tuple[tuple[int, int], int], _Clip | None] = {}

    def begin(self, plans: list[Any]) -> None:
        """Choose this step's branches: the first members in plan order."""
        keys = [
            (tuple(plan.group_id), member)
            for plan in plans
            for member in range(plan.size)
        ]
        self._clips = dict.fromkeys(keys[: self.branches])

    def on_chunk(self, record: ChunkRecord) -> None:
        key = (tuple(record.plan.group_id), record.member)
        if key not in self._clips:
            return
        clip = self._clips[key]
        if clip is None:
            clip = self._clips[key] = _Clip(record.options.video_fps)
            clip.frames.extend(
                composite_view_frames(
                    record.observation,
                    batch_idx=0,
                    view_size=record.options.video_view_size,
                )
            )
        for observation in record.imagined.observations:
            clip.frames.extend(composite_view_frames(observation, batch_idx=0))

    def finish(self, directory: str | Path, name: str) -> Path | None:
        """Write the step's video as ``directory/name.mp4``; ``None`` if empty."""
        import imageio

        clips = [clip for clip in self._clips.values() if clip and clip.frames]
        self._clips.clear()
        if not clips:
            return None
        fps = max(clip.fps for clip in clips)
        tiled = tiled_video([clip.at_fps(fps) for clip in clips])
        path = Path(directory) / f"{name}.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(path, fps=fps) as writer:
            for frame in tiled:
                writer.append_data(frame)
        return path
