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

"""Export recorded RoboCasa simulator episodes as LeRobot v3 offline data.

The simulator server records each episode with the reference recorder
(``robocasa_step_hdf5_v1``: one HDF5 file per episode). This writes those
files in the layout of the RoboCasa rollout dataset the recipes train on
(``robocasa_rollout_lerobot_v3_export_v1``): the same features, dtypes and
derived columns, every recorded field kept as ``source.hdf.*``, and one
lossless RGB video per episode and camera.

Derived columns (all checked against that dataset's ``source.hdf.*`` fields):

- ``observation.state``: observed grip-site EEF in the base frame, observed
  base world pose, gripper qpos (16).
- ``action``: ``inverse(observed EEF) @ commanded EEF`` as local xyz and
  column-major rot6d (9), then the executed gripper, base/torso and mode (6).
- ``action.osc``: the executed 12 OSC inputs (gripper/mode thresholded).
- ``next.done``: terminated or truncated or the episode's last row.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FPS = 20
CAMERAS = ("left", "right", "wrist")
FORMAT = "robocasa_rollout_lerobot_v3_export_v1"
SOURCE_FORMAT = "robocasa_step_hdf5_v1"

STATE_NAMES = [
    *(f"eef_base_position_{axis}" for axis in "xyz"),
    *(f"eef_base_quaternion_{axis}" for axis in "xyzw"),
    *(f"base_world_position_{axis}" for axis in "xyz"),
    *(f"base_world_quaternion_{axis}" for axis in "xyzw"),
    "gripper_left_qpos",
    "gripper_right_qpos",
]
ACTION_NAMES = [
    *(f"command_delta_position_local_{axis}" for axis in "xyz"),
    *(f"command_delta_rotation_rot6d_{index}" for index in range(6)),
    "gripper_command",
    "base_x_command",
    "base_y_command",
    "base_yaw_command",
    "torso_command",
    "control_mode",
]


@dataclass(frozen=True)
class RecordedEpisode:
    """One recorded episode file and where it belongs in the dataset."""

    path: Path
    task: str
    task_class_index: int
    split: str = "train"


def _source_columns(handle: Any) -> dict[str, np.ndarray]:
    """Every recorded per-step field except images, as ``source.hdf.*``."""
    columns: dict[str, np.ndarray] = {}

    def visit(name: str, item: Any) -> None:
        import h5py

        if not isinstance(item, h5py.Dataset) or name.startswith(
            ("observations/images/", "initial_scene/")
        ):
            return
        value = item[()]
        if item.dtype.kind == "O":
            value = np.array(
                [v.decode() if isinstance(v, bytes) else str(v) for v in value],
                dtype=object,
            )
        columns["source.hdf." + name.replace("/", ".")] = value

    handle.visititems(visit)
    return columns


def episode_columns(
    path: str | Path,
    *,
    episode_index: int,
    start_index: int,
    task: str,
    task_index: int,
    task_class_index: int,
    split: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Rows, camera frames and episode metadata of one recorded episode."""
    import h5py

    with h5py.File(path, "r") as handle:
        attrs = handle.attrs
        if attrs.get("format") != SOURCE_FORMAT or not bool(attrs.get("complete")):
            raise ValueError(f"Not a complete {SOURCE_FORMAT} episode: {path}")
        source = _source_columns(handle)
        frames = {
            camera: handle[f"observations/images/{camera}"][()] for camera in CAMERAS
        }
        meta = {
            "success": bool(attrs["success"]),
            "layout_id": int(attrs["layout_id"]),
            "style_id": int(attrs["style_id"]),
        }
    length = len(source["source.hdf.step"])
    if not bool(np.all(source["source.hdf.step_complete"])) or not bool(
        np.all(source["source.hdf.eef.trace_complete"])
    ):
        raise ValueError(f"Recorded episode has incomplete steps: {path}")
    raw_state = source["source.hdf.observations.state"]
    executed = source["source.hdf.executed_action"]
    end = np.zeros(length, dtype=bool)
    end[-1] = True
    terminated = source["source.hdf.terminated"].astype(bool)
    truncated = source["source.hdf.truncated"].astype(bool)
    frame_index = np.arange(length, dtype=np.int64)
    rows = {
        **source,
        "observation.eef_world_pose": source[
            "source.hdf.eef.observed_policy_world_xyzw"
        ],
        "action.eef_world_target_pose": source["source.hdf.eef.commanded_world_xyzw"],
        "observation.state.eef_base_pose": source[
            "source.hdf.eef.observed_policy_base_xyzw"
        ],
        "observation.state.base_world_pose": raw_state[:, 7:14].astype(np.float32),
        "observation.state.gripper_qpos": raw_state[:, 14:16].astype(np.float32),
        "action.gripper": executed[:, 6].astype(np.float64),
        "action.base_motion": executed[:, 7:11].astype(np.float64),
        "action.control_mode": executed[:, 11].astype(np.float64),
        "episode_index": np.full(length, episode_index, dtype=np.int64),
        "frame_index": frame_index,
        "index": start_index + frame_index,
        "task_index": np.full(length, task_index, dtype=np.int64),
        "timestamp": frame_index / float(FPS),
        "prompt": source["source.hdf.prompt"],
        "source.task": np.array([task] * length, dtype=object),
        "source.success": np.full(length, meta["success"], dtype=bool),
        "source.episode_index": np.full(length, episode_index, dtype=np.int64),
        "observation.state": np.concatenate(
            (
                source["source.hdf.eef.observed_policy_base_xyzw"],
                raw_state[:, 7:].astype(np.float64),
            ),
            axis=1,
        ),
        "action": np.concatenate(
            (
                source["source.hdf.eef.delta_command_observed_local_rot6d"],
                executed[:, 6:12].astype(np.float64),
            ),
            axis=1,
        ),
        "action.osc": executed.astype(np.float64),
        "next.done": terminated | truncated | end,
        "next.terminated": terminated,
        "next.truncated": truncated,
        "next.success": source["source.hdf.success"].astype(bool),
        "next.reward": source["source.hdf.reward"].astype(np.float64),
        "episode.end": end,
        "source.split": np.array([split] * length, dtype=object),
        "source.task_class_index": np.full(length, task_class_index, dtype=np.int64),
    }
    return rows, frames, meta


def _arrow_column(value: np.ndarray):
    import pyarrow as pa

    if value.dtype == object:
        return pa.array(value.tolist(), type=pa.string())
    if value.ndim == 1:
        return pa.array(value)
    flat = pa.array(value.reshape(-1))
    return pa.FixedSizeListArray.from_arrays(flat, value.shape[1])


def _feature(name: str, value: np.ndarray) -> dict[str, Any]:
    dtype = "string" if value.dtype == object else str(value.dtype)
    shape = [1] if value.ndim == 1 else [int(value.shape[1])]
    names = {"observation.state": STATE_NAMES, "action": ACTION_NAMES}.get(name)
    return {"dtype": dtype, "shape": shape, "names": names}


def write_video(path: Path, frames: np.ndarray) -> None:
    """Lossless RGB H.264 (libx264rgb, CRF 0, gbrp), like the source dataset."""
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264rgb", rate=FPS)
        stream.width, stream.height = int(frames.shape[2]), int(frames.shape[1])
        # libx264rgb takes RGB and stores it as planar gbrp, losslessly.
        stream.pix_fmt = "rgb24"
        stream.options = {"crf": "0"}
        for frame in frames:
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(frame, format="rgb24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def export_lerobot_v3(
    episodes: Sequence[RecordedEpisode],
    root: str | Path,
    *,
    robot_type: str = "robocasa_panda_omron",
    receipt: dict[str, Any] | None = None,
) -> Path:
    """Write ``episodes`` as one LeRobot v3 dataset under a new ``root``."""
    import shutil

    final = Path(root)
    if final.exists() and any(final.iterdir()):
        raise FileExistsError(f"Dataset root is not empty: {final}")
    # Build beside the destination and move it in only when complete.
    root = final.with_name(f".{final.name}.partial")
    shutil.rmtree(root, ignore_errors=True)
    try:
        _write_dataset(episodes, root, robot_type=robot_type, receipt=receipt)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    if final.exists():
        final.rmdir()
    root.rename(final)
    return final


def _write_dataset(
    episodes: Sequence[RecordedEpisode],
    root: Path,
    *,
    robot_type: str,
    receipt: dict[str, Any] | None,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    tasks: dict[str, int] = {}
    tables, episode_rows, features, frame_shape = [], [], None, None
    start = 0
    outcomes = {"success": 0, "failure": 0}
    for episode_index, episode in enumerate(episodes):
        task_index = tasks.setdefault(_first_prompt(episode.path), len(tasks))
        rows, frames, meta = episode_columns(
            episode.path,
            episode_index=episode_index,
            start_index=start,
            task=episode.task,
            task_index=task_index,
            task_class_index=episode.task_class_index,
            split=episode.split,
        )
        length = len(rows["frame_index"])
        shapes = {frames[camera].shape[1:] for camera in CAMERAS}
        if frame_shape is None:
            frame_shape = shapes
        if shapes != frame_shape or len(shapes) != 1:
            raise ValueError(f"Recorded frames differ in size: {episode.path}")
        if features is None:
            features = {name: _feature(name, value) for name, value in rows.items()}
        tables.append(
            pa.table({name: _arrow_column(value) for name, value in rows.items()})
        )
        chunk, file = divmod(episode_index, 1000)
        video_meta = {}
        for camera in CAMERAS:
            key = f"observation.images.{camera}"
            write_video(
                root / f"videos/{key}/chunk-{chunk:03d}/file-{file:03d}.mp4",
                frames[camera],
            )
            video_meta.update(
                {
                    f"videos/{key}/chunk_index": chunk,
                    f"videos/{key}/file_index": file,
                    f"videos/{key}/from_timestamp": 0.0,
                    f"videos/{key}/to_timestamp": length / float(FPS),
                }
            )
        episode_rows.append(
            {
                "episode_index": episode_index,
                "tasks": [str(rows["prompt"][0])],
                "length": length,
                "dataset_from_index": start,
                "dataset_to_index": start + length,
                "data/chunk_index": 0,
                "data/file_index": 0,
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
                "source_task": episode.task,
                "source_episode_index": episode_index,
                "source_success": meta["success"],
                "source_split": episode.split,
                "layout_id": meta["layout_id"],
                "style_id": meta["style_id"],
                **video_meta,
            }
        )
        outcomes["success" if meta["success"] else "failure"] += 1
        start += length
    if not tables:
        raise ValueError("No recorded episodes to export.")
    data = root / "data/chunk-000/file-000.parquet"
    data.parent.mkdir(parents=True)
    pq.write_table(pa.concat_tables(tables), data, compression="zstd")
    meta_dir = root / "meta"
    (meta_dir / "episodes/chunk-000").mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(episode_rows),
        meta_dir / "episodes/chunk-000/file-000.parquet",
    )
    pq.write_table(
        pa.table({"task": list(tasks), "task_index": list(tasks.values())}),
        meta_dir / "tasks.parquet",
    )
    height, width = frames["left"].shape[1:3]
    for camera in CAMERAS:
        features[f"observation.images.{camera}"] = {
            "dtype": "video",
            "shape": [int(height), int(width), 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": int(height),
                "video.width": int(width),
                "video.codec": "h264",
                "video.pix_fmt": "gbrp",
                "video.fps": float(FPS),
                "video.channels": 3,
                "has_audio": False,
            },
        }
    info = {
        "codebase_version": "v3.0",
        "robot_type": robot_type,
        "fps": FPS,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 500,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "total_episodes": len(episode_rows),
        "total_frames": start,
        "total_tasks": len(tasks),
        "total_videos": len(episode_rows) * len(CAMERAS),
        "splits": {"train": f"0:{len(episode_rows)}"},
        "features": features,
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    (meta_dir / "export.json").write_text(
        json.dumps(
            {
                "format": FORMAT,
                "source_format": SOURCE_FORMAT,
                "complete": True,
                "episodes": len(episode_rows),
                "frames": start,
                "outcomes": outcomes,
                "fps": FPS,
                **(receipt or {}),
            },
            indent=2,
        )
        + "\n"
    )


def _first_prompt(path: Path) -> str:
    """The prompt of an episode file's first step (its task string)."""
    import h5py

    with h5py.File(path, "r") as handle:
        value = handle["prompt"][0]
    return value.decode() if isinstance(value, bytes) else str(value)
