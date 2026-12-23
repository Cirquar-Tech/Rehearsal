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

"""Recorded RoboCasa simulator episodes export as the rollout dataset's layout.

The synthetic files follow the reference recorder's ``robocasa_step_hdf5_v1``
layout (``examples/robocasa/rollout_recorder.py`` of the evaluation install).
One test rebuilds recorder files from the real rollout dataset, when present,
and requires the export to reproduce its rows, types, features and frames.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest

from rehearsal.embodiments import get_embodiment
from rehearsal.embodiments.robocasa.recording import (
    ACTION_NAMES,
    CAMERAS,
    FPS,
    STATE_NAMES,
    RecordedEpisode,
    episode_columns,
    export_lerobot_v3,
    write_video,
)

av = pytest.importorskip("av")

EEF_POSES = (
    "observed_policy_world_xyzw",
    "observed_policy_base_xyzw",
    "observed_fresh_world_xyzw",
    "base_fresh_world_xyzw",
    "base_first_control_tick_world_xyzw",
    "controller_origin_old_world_xyzw",
    "controller_origin_new_world_xyzw",
    "controller_prior_goal_local_xyzw",
    "controller_goal_local_xyzw",
    "commanded_world_xyzw",
    "commanded_base_xyzw",
)
HEIGHT, WIDTH = 16, 24


def write_recording(
    path,
    *,
    length,
    prompt,
    success=False,
    seed=0,
    layout_id=3,
    style_id=4,
    complete=True,
    terminated_at=None,
    truncated_at=None,
    step_complete=True,
):
    """A recorder-format episode with random but well-typed values."""
    rng = np.random.default_rng(seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs.update(
            format="robocasa_step_hdf5_v1",
            complete=complete,
            success=success,
            layout_id=layout_id,
            style_id=style_id,
            metadata_json="{}",
        )
        handle.create_dataset(
            "initial_scene/model_xml", data="<mujoco/>", dtype=h5py.string_dtype()
        )
        handle.create_dataset("initial_scene/sim_state", data=rng.normal(size=5))
        handle["observations/state"] = rng.normal(size=(length, 16)).astype(np.float32)
        for camera in CAMERAS:
            handle[f"observations/images/{camera}"] = rng.integers(
                0, 256, size=(length, HEIGHT, WIDTH, 3), dtype=np.uint8
            )
        for key in ("action", "simulator_action"):
            handle[key] = rng.normal(size=(length, 12))
        executed = rng.normal(size=(length, 12))
        executed[:, 6] = np.sign(executed[:, 6])
        executed[:, 11] = np.sign(executed[:, 11])
        handle["executed_action"] = executed
        handle.create_dataset(
            "prompt",
            data=np.array([prompt] * length, dtype=object),
            dtype=h5py.string_dtype("utf-8"),
        )
        handle["step"] = np.arange(length, dtype=np.int64)
        handle["time_seconds"] = np.arange(length, dtype=np.float64) / FPS
        handle["policy_query_step"] = (np.arange(length) // 20 * 20).astype(np.int64)
        handle["chunk_index"] = (np.arange(length) % 20).astype(np.int64)
        handle["reward"] = rng.normal(size=length)
        terminated = np.zeros(length, dtype=bool)
        truncated = np.zeros(length, dtype=bool)
        if terminated_at is not None:
            terminated[terminated_at] = True
        if truncated_at is not None:
            truncated[truncated_at] = True
        handle["terminated"] = terminated
        handle["truncated"] = truncated
        handle["success"] = np.arange(length) == length - 1 if success else terminated
        handle["step_complete"] = np.full(length, step_complete)
        for name in EEF_POSES:
            handle[f"eef/{name}"] = rng.normal(size=(length, 7))
        for name, width in (
            ("delta_command_observed_local_rot6d", 9),
            ("delta_position_world", 3),
            ("delta_position_base", 3),
            ("delta_rotation_xyzw", 4),
        ):
            handle[f"eef/{name}"] = rng.normal(size=(length, width))
        handle["eef/set_goal_sim_time"] = rng.normal(size=length)
        handle["eef/first_control_tick_sim_time"] = rng.normal(size=length)
        handle["eef/controller_prior_goal_valid"] = rng.random(length) > 0.5
        handle["eef/goal_update_is_desired"] = rng.random(length) > 0.5
        handle["eef/trace_complete"] = np.ones(length, dtype=bool)
    return path


def _decode(path):
    with av.open(str(path)) as container:
        return np.stack(
            [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
        )


def test_episode_columns_derive_the_dataset_fields(tmp_path):
    path = write_recording(
        tmp_path / "a.hdf5", length=7, prompt="open it", terminated_at=2, seed=1
    )
    rows, frames, meta = episode_columns(
        path,
        episode_index=4,
        start_index=100,
        task="OpenDrawer",
        task_index=2,
        task_class_index=9,
        split="target",
    )
    with h5py.File(path) as handle:
        state = handle["observations/state"][()]
        executed = handle["executed_action"][()]
        observed_base = handle["eef/observed_policy_base_xyzw"][()]
        delta = handle["eef/delta_command_observed_local_rot6d"][()]
        images = {
            camera: handle[f"observations/images/{camera}"][()] for camera in CAMERAS
        }
    # Every recorded per-step field, never images or the initial scene.
    source = [name for name in rows if name.startswith("source.hdf.")]
    assert list(rows)[: len(source)] == source
    assert "source.hdf.observations.state" in source
    assert "source.hdf.eef.trace_complete" in source
    assert not any("images" in name or "initial_scene" in name for name in source)
    assert rows["source.hdf.observations.state"].dtype == np.float32
    assert list(rows["source.hdf.prompt"]) == ["open it"] * 7
    np.testing.assert_array_equal(
        rows["observation.state"],
        np.concatenate((observed_base, state[:, 7:].astype(np.float64)), axis=1),
    )
    assert rows["observation.state"].dtype == np.float64
    assert rows["observation.state"].shape == (7, 16)
    np.testing.assert_array_equal(
        rows["action"], np.concatenate((delta, executed[:, 6:12]), axis=1)
    )
    assert rows["action"].shape == (7, 15)
    np.testing.assert_array_equal(rows["action.osc"], executed)
    np.testing.assert_array_equal(rows["action.gripper"], executed[:, 6])
    np.testing.assert_array_equal(rows["action.base_motion"], executed[:, 7:11])
    np.testing.assert_array_equal(rows["action.control_mode"], executed[:, 11])
    assert rows["observation.state.base_world_pose"].dtype == np.float32
    np.testing.assert_array_equal(
        rows["observation.state.gripper_qpos"], state[:, 14:16]
    )
    # Terminated, truncated or the last row.
    assert rows["next.done"].tolist() == [False, False, True, False, False, False, True]
    assert rows["episode.end"].tolist() == [False] * 6 + [True]
    assert rows["next.terminated"].tolist()[2] is True
    assert rows["episode_index"].tolist() == [4] * 7
    assert rows["index"].tolist() == list(range(100, 107))
    assert rows["frame_index"].tolist() == list(range(7))
    np.testing.assert_allclose(rows["timestamp"], np.arange(7) / FPS)
    assert rows["task_index"].tolist() == [2] * 7
    assert rows["source.task_class_index"].tolist() == [9] * 7
    assert list(rows["source.task"]) == ["OpenDrawer"] * 7
    assert list(rows["source.split"]) == ["target"] * 7
    assert meta == {"success": False, "layout_id": 3, "style_id": 4}
    for camera in CAMERAS:
        np.testing.assert_array_equal(frames[camera], images[camera])


def _export(tmp_path, episodes, **kwargs):
    return export_lerobot_v3(episodes, tmp_path / "dataset", **kwargs)


def test_export_writes_a_lerobot_v3_dataset(tmp_path):
    files = [
        write_recording(tmp_path / "r/0.hdf5", length=5, prompt="p one", seed=1),
        write_recording(
            tmp_path / "r/1.hdf5",
            length=8,
            prompt="p two",
            success=True,
            seed=2,
            layout_id=6,
            style_id=7,
            truncated_at=3,
        ),
        write_recording(tmp_path / "r/2.hdf5", length=3, prompt="p one", seed=3),
    ]
    episodes = [
        RecordedEpisode(path=files[0], task="TaskA", task_class_index=0),
        RecordedEpisode(path=files[1], task="TaskB", task_class_index=5),
        RecordedEpisode(path=files[2], task="TaskA", task_class_index=0),
    ]
    root = _export(tmp_path, episodes, receipt={"recipe": "r", "checkpoint": None})
    assert root == tmp_path / "dataset"

    data = pq.read_table(root / "data/chunk-000/file-000.parquet")
    table = data.to_pydict()
    assert data.num_rows == 16
    assert table["episode_index"] == [0] * 5 + [1] * 8 + [2] * 3
    assert table["index"] == list(range(16))
    assert table["frame_index"] == [*range(5), *range(8), *range(3)]
    # Tasks are the episodes' prompts, numbered in order of first appearance.
    assert table["task_index"] == [0] * 5 + [1] * 8 + [0] * 3
    assert table["source.task_class_index"] == [0] * 5 + [5] * 8 + [0] * 3
    assert table["episode.end"] == (
        [False] * 4 + [True] + [False] * 7 + [True] + [False] * 2 + [True]
    )
    assert table["next.done"][5:13] == [False] * 3 + [True] + [False] * 3 + [True]
    assert table["source.success"] == [False] * 5 + [True] * 8 + [False] * 3
    assert str(data.schema.field("observation.state").type) == (
        "fixed_size_list<element: double>[16]"
    )
    assert str(data.schema.field("source.hdf.observations.state").type) == (
        "fixed_size_list<element: float>[16]"
    )
    assert str(data.schema.field("prompt").type) == "string"
    assert str(data.schema.field("next.done").type) == "bool"

    tasks = pq.read_table(root / "meta/tasks.parquet").to_pydict()
    assert tasks == {"task": ["p one", "p two"], "task_index": [0, 1]}

    episodes_meta = pq.read_table(
        root / "meta/episodes/chunk-000/file-000.parquet"
    ).to_pylist()
    assert [row["episode_index"] for row in episodes_meta] == [0, 1, 2]
    assert [row["length"] for row in episodes_meta] == [5, 8, 3]
    assert [row["dataset_from_index"] for row in episodes_meta] == [0, 5, 13]
    assert [row["dataset_to_index"] for row in episodes_meta] == [5, 13, 16]
    assert [row["tasks"] for row in episodes_meta] == [["p one"], ["p two"], ["p one"]]
    assert [row["source_task"] for row in episodes_meta] == ["TaskA", "TaskB", "TaskA"]
    assert [row["source_success"] for row in episodes_meta] == [False, True, False]
    assert (episodes_meta[1]["layout_id"], episodes_meta[1]["style_id"]) == (6, 7)
    for row in episodes_meta:
        for camera in CAMERAS:
            key = f"videos/observation.images.{camera}"
            assert row[f"{key}/chunk_index"] == 0
            assert row[f"{key}/file_index"] == row["episode_index"]
            assert row[f"{key}/from_timestamp"] == 0.0
            assert row[f"{key}/to_timestamp"] == row["length"] / FPS

    info = json.loads((root / "meta/info.json").read_text())
    assert info["codebase_version"] == "v3.0" and info["fps"] == FPS
    assert (info["total_episodes"], info["total_frames"], info["total_tasks"]) == (
        3,
        16,
        2,
    )
    assert info["total_videos"] == 9
    features = info["features"]
    names = list(features)
    source = [name for name in names if name.startswith("source.hdf.")]
    assert names[: len(source)] == source
    assert names[-3:] == [f"observation.images.{camera}" for camera in CAMERAS]
    assert names == [*data.schema.names, *names[-3:]]
    assert features["observation.state"] == {
        "dtype": "float64",
        "shape": [16],
        "names": STATE_NAMES,
    }
    assert features["action"] == {
        "dtype": "float64",
        "shape": [15],
        "names": ACTION_NAMES,
    }
    assert features["prompt"] == {"dtype": "string", "shape": [1], "names": None}
    assert features["source.hdf.observations.state"]["dtype"] == "float32"
    assert features["observation.images.left"]["shape"] == [HEIGHT, WIDTH, 3]
    assert features["observation.images.left"]["info"]["video.pix_fmt"] == "gbrp"

    export = json.loads((root / "meta/export.json").read_text())
    assert export["format"] == "robocasa_rollout_lerobot_v3_export_v1"
    assert export["complete"] is True
    assert (export["episodes"], export["frames"]) == (3, 16)
    assert export["outcomes"] == {"success": 1, "failure": 2}
    assert export["recipe"] == "r" and export["checkpoint"] is None

    # Videos are lossless: decoded frames equal the recorded ones.
    for index, path in enumerate(files):
        with h5py.File(path) as handle:
            for camera in CAMERAS:
                video = root / (
                    f"videos/observation.images.{camera}/chunk-000/file-{index:03d}.mp4"
                )
                np.testing.assert_array_equal(
                    _decode(video), handle[f"observations/images/{camera}"][()]
                )


def test_write_video_is_lossless(tmp_path):
    frames = np.random.default_rng(5).integers(0, 256, (9, 32, 48, 3), dtype=np.uint8)
    path = tmp_path / "v/clip.mp4"
    write_video(path, frames)
    np.testing.assert_array_equal(_decode(path), frames)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.pix_fmt == "gbrp"
        assert float(stream.average_rate) == FPS


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"complete": False}, "Not a complete robocasa_step_hdf5_v1 episode"),
        ({"step_complete": False}, "incomplete steps"),
    ],
)
def test_export_refuses_incomplete_recordings(tmp_path, kwargs, match):
    path = write_recording(tmp_path / "bad.hdf5", length=4, prompt="p", **kwargs)
    with pytest.raises(ValueError, match=match):
        _export(tmp_path, [RecordedEpisode(path=path, task="T", task_class_index=0)])


def test_export_refuses_another_format(tmp_path):
    path = write_recording(tmp_path / "bad.hdf5", length=4, prompt="p")
    with h5py.File(path, "a") as handle:
        handle.attrs["format"] = "something_else"
    with pytest.raises(ValueError, match="Not a complete"):
        _export(tmp_path, [RecordedEpisode(path=path, task="T", task_class_index=0)])


def test_export_refuses_incomplete_eef_traces(tmp_path):
    path = write_recording(tmp_path / "bad.hdf5", length=4, prompt="p")
    with h5py.File(path, "a") as handle:
        handle["eef/trace_complete"][2] = False
    with pytest.raises(ValueError, match="incomplete steps"):
        _export(tmp_path, [RecordedEpisode(path=path, task="T", task_class_index=0)])


def test_export_refuses_a_non_empty_root_and_no_episodes(tmp_path):
    path = write_recording(tmp_path / "ok.hdf5", length=3, prompt="p")
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "keep").write_text("x")
    with pytest.raises(FileExistsError, match="not empty"):
        export_lerobot_v3(
            [RecordedEpisode(path=path, task="T", task_class_index=0)], root
        )
    assert sorted(item.name for item in root.iterdir()) == ["keep"]
    with pytest.raises(ValueError, match="No recorded episodes"):
        export_lerobot_v3([], tmp_path / "empty")
    # An existing empty root is fine.
    empty = tmp_path / "empty-root"
    empty.mkdir()
    export_lerobot_v3([RecordedEpisode(path=path, task="T", task_class_index=0)], empty)
    assert (empty / "meta/info.json").is_file()


def test_a_failed_export_leaves_no_partial_dataset(tmp_path):
    good = write_recording(tmp_path / "good.hdf5", length=3, prompt="p", seed=1)
    bad = write_recording(tmp_path / "bad.hdf5", length=3, prompt="p", complete=False)
    root = tmp_path / "dataset"
    with pytest.raises(ValueError, match="complete"):
        export_lerobot_v3(
            [
                RecordedEpisode(path=good, task="T", task_class_index=0),
                RecordedEpisode(path=bad, task="T", task_class_index=0),
            ],
            root,
        )
    # Nothing is left behind, so the same export can simply be rerun.
    assert not root.exists()
    assert sorted(item.name for item in tmp_path.iterdir()) == ["bad.hdf5", "good.hdf5"]
    export_lerobot_v3([RecordedEpisode(path=good, task="T", task_class_index=0)], root)
    assert (root / "meta/info.json").is_file()


def test_export_refuses_frames_of_different_sizes(tmp_path):
    first = write_recording(tmp_path / "a.hdf5", length=3, prompt="p", seed=1)
    second = write_recording(tmp_path / "b.hdf5", length=3, prompt="p", seed=2)
    with h5py.File(second, "a") as handle:
        del handle["observations/images/left"]
        handle["observations/images/left"] = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="differ in size"):
        export_lerobot_v3(
            [
                RecordedEpisode(path=first, task="T", task_class_index=0),
                RecordedEpisode(path=second, task="T", task_class_index=0),
            ],
            tmp_path / "dataset",
        )
    assert not (tmp_path / "dataset").exists()


def test_robocasa_embodiment_exports_cli_recordings(tmp_path):
    files = [
        write_recording(tmp_path / f"r/{index}.hdf5", length=3, prompt="p", seed=index)
        for index in range(2)
    ]
    recordings = [
        {"path": str(files[0]), "task": "TaskA", "task_index": 3},
        {"path": str(files[1]), "task": "TaskB", "task_index": 7},
    ]
    root = get_embodiment("robocasa").export_recordings(
        recordings, tmp_path / "dataset", receipt={"recipe": "x"}
    )
    table = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pydict()
    assert table["source.task_class_index"] == [3] * 3 + [7] * 3
    assert table["source.task"] == ["TaskA"] * 3 + ["TaskB"] * 3
    assert table["source.split"] == ["train"] * 6
    assert json.loads((root / "meta/export.json").read_text())["recipe"] == "x"


def test_embodiments_without_recordings_refuse(tmp_path):
    with pytest.raises(ValueError, match="has no simulator recordings"):
        get_embodiment("realworld").export_recordings([], tmp_path, receipt={})


# --------------------------------------------------------------------------
# The real rollout dataset, rebuilt into recorder files and exported again
# --------------------------------------------------------------------------

#: A RoboCasa rollout dataset (LeRobot v3) to round-trip; the test runs only when set.
SOURCE = Path(
    os.environ.get("REHEARSAL_TEST_ROBOCASA_ROLLOUT", "/your/path/robocasa/rollout")
)
IGNORED = {"episode_index", "index", "task_index", "source.episode_index"}


def _source_video(meta, episode, camera):
    key = f"videos/observation.images.{camera}"
    row = meta.loc[episode]
    path = SOURCE / (
        f"{key}/chunk-{row[f'{key}/chunk_index']:03d}/"
        f"file-{row[f'{key}/file_index']:03d}.mp4"
    )
    frames = _decode(path)
    first = round(row[f"{key}/from_timestamp"] * FPS)
    return frames[first : first + int(row["length"])]


@pytest.mark.real_data
@pytest.mark.skipif(
    not (SOURCE / "meta/info.json").is_file(), reason="RoboCasa rollout data absent"
)
def test_export_reproduces_the_rollout_dataset(tmp_path):
    data_file = SOURCE / "data/chunk-000/file-000.parquet"
    table = pq.read_table(data_file)
    meta = (
        pq.read_table(SOURCE / "meta/episodes/chunk-000/file-000.parquet")
        .to_pandas()
        .set_index("episode_index")
    )
    inside = meta[
        (meta["data/chunk_index"] == 0)
        & (meta["data/file_index"] == 0)
        & (meta["dataset_to_index"] <= table.num_rows)
    ]
    # The shortest successful and failed episodes of the first data file.
    chosen = [
        int(inside[inside["source_success"] == outcome]["length"].idxmin())
        for outcome in (True, False)
    ]
    source_rows, recorded = {}, []
    for episode in chosen:
        row = meta.loc[episode]
        rows = table.slice(
            int(row["dataset_from_index"]) - int(inside["dataset_from_index"].min()),
            int(row["length"]),
        ).to_pydict()
        assert rows["episode_index"][0] == episode
        source_rows[episode] = rows
        path = tmp_path / f"hdf5/episode_{episode:03d}.hdf5"
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle.attrs.update(
                format="robocasa_step_hdf5_v1",
                complete=True,
                success=bool(row["source_success"]),
                layout_id=int(row["layout_id"]),
                style_id=int(row["style_id"]),
            )
            for key, values in rows.items():
                if not key.startswith("source.hdf."):
                    continue
                name = key[len("source.hdf.") :]
                if name.startswith(("eef.", "observations.")):
                    name = name.replace(".", "/", 1)
                if isinstance(values[0], str):
                    handle.create_dataset(
                        name,
                        data=np.array(values, dtype=object),
                        dtype=h5py.string_dtype("utf-8"),
                    )
                    continue
                array = np.asarray(values)
                if str(table.schema.field(key).type).startswith(
                    "fixed_size_list<element: float>"
                ):
                    array = array.astype(np.float32)
                handle.create_dataset(name, data=array)
            for camera in CAMERAS:
                handle.create_dataset(
                    f"observations/images/{camera}",
                    data=_source_video(meta, episode, camera),
                )
        recorded.append(
            RecordedEpisode(
                path=path,
                task=str(row["source_task"]),
                task_class_index=int(rows["source.task_class_index"][0]),
                split=str(row["source_split"]),
            )
        )
    root = export_lerobot_v3(recorded, tmp_path / "lerobot")
    exported = pq.read_table(root / "data/chunk-000/file-000.parquet")

    # Same columns, order and Arrow types.
    assert exported.schema.names == table.schema.names
    for field in table.schema:
        assert exported.schema.field(field.name).type == field.type, field.name
    start = 0
    for index, episode in enumerate(chosen):
        rows = source_rows[episode]
        length = len(rows["frame_index"])
        new = exported.slice(start, length).to_pydict()
        for key, values in rows.items():
            if key in IGNORED:
                continue
            if isinstance(values[0], str):
                assert new[key] == values, (episode, key)
                continue
            expected, actual = np.asarray(values), np.asarray(new[key])
            # Bit-exact, NaNs included.
            assert actual.dtype == expected.dtype, (episode, key)
            assert actual.tobytes() == expected.tobytes(), (episode, key)
        assert new["episode_index"] == [index] * length
        for camera in CAMERAS:
            video = root / (
                f"videos/observation.images.{camera}/chunk-000/file-{index:03d}.mp4"
            )
            np.testing.assert_array_equal(
                _decode(video), _source_video(meta, episode, camera)
            )
        start += length

    source_features = json.loads((SOURCE / "meta/info.json").read_text())["features"]
    features = json.loads((root / "meta/info.json").read_text())["features"]
    assert list(features) == list(source_features)
    for name, spec in source_features.items():
        expected = {key: value for key, value in spec.items() if key != "description"}
        assert features[name] == expected, name
