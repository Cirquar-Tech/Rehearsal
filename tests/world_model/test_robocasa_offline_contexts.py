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

"""Read-only global/source IDs, past-only frames and no future-label leakage."""

import json
from random import Random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from _fakes.robocasa import native_state, window, write_windows

from rehearsal.core.world_model_io import FIRST_FRAME, HISTORY_FRAMES
from rehearsal.embodiments.robocasa.contexts import (
    CAMERAS,
    RoboCasaOfflineContextDataset,
    selected_episodes,
)
from rehearsal.embodiments.robocasa.policy_observation import robocasa_policy_states
from rehearsal.embodiments.robocasa.poses import native_to_policy_state


@pytest.fixture
def data(tmp_path, monkeypatch):
    cfg, annotation, decoded = _source(
        tmp_path,
        monkeypatch,
        [
            ("ArrangeBreadBasket", idx, 1700 + idx, length)
            for idx, length in enumerate((50, 60))
        ],
    )
    return cfg, annotation, decoded


@pytest.fixture
def multitask(tmp_path, monkeypatch):
    """Two tasks in list order; the windows describe one of two ArrangeBreadBasket episodes."""
    cfg, annotation, _ = _source(
        tmp_path,
        monkeypatch,
        [
            ("ArrangeBreadBasket", 0, 1700, 50),
            ("ArrangeBreadBasket", 1, 1701, 60),
            ("ArrangeTea", 0, 1750, 50),
            ("ArrangeTea", 1, 1751, 45),
        ],
    )
    content = json.loads(annotation.read_text())
    del content["sources"]["rollout"]["episodes"]["1700"]
    annotation.write_text(json.dumps(content))
    cfg.update(task=None, tasks=["ArrangeTea", "ArrangeBreadBasket"])
    return cfg, annotation


def _source(tmp_path, monkeypatch, specs):
    """Write a LeRobot v3 source; each spec is (task, source id, global id, length)."""
    root = tmp_path / "data"
    (root / "meta/episodes").mkdir(parents=True)
    (root / "data").mkdir()
    info = {
        "codebase_version": "v3.0",
        "fps": 20,
        "features": {camera: {"shape": [256, 256, 3]} for camera in CAMERAS},
        "data_path": "data/file-{file_index}.parquet",
        "video_path": "videos/{video_key}/{file_index}.mp4",
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    rows, episodes, windows = [], [], {}
    for idx, (task, source, global_id, length) in enumerate(specs):
        episode = {
            "source_task": task,
            "source_episode_index": source,
            "episode_index": global_id,
            "length": length,
            "tasks": [f"instruction {idx}"],
            "source_success": bool(idx),
            "data/chunk_index": 0,
            "data/file_index": idx,
            "dataset_from_index": len(rows),
            "dataset_to_index": len(rows) + length,
        }
        for camera in CAMERAS:
            path = root / f"videos/{camera}/{idx}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"decoder stub")
            for key, value in (
                ("chunk_index", 0),
                ("file_index", idx),
                ("from_timestamp", 2.5),
            ):
                episode[f"videos/{camera}/{key}"] = value
        episode_rows = []
        for frame in range(length):
            state = native_state(frame).numpy()
            row = {
                "episode_index": global_id,
                "frame_index": frame,
                "index": len(rows),
                "prompt": f"instruction {idx}",
                "observation.state": state.tolist(),
                "source.hdf.observations.state": native_to_policy_state(state).tolist(),
                "action.osc": [frame / 100, *[0.0] * 5, 1.0 if frame % 2 else -1.0]
                + [0.0] * 4
                + [-1.0],
            }
            rows.append(row)
            episode_rows.append(row)
        pq.write_table(
            pa.Table.from_pylist(episode_rows), root / f"data/file-{idx}.parquet"
        )
        episodes.append(episode)
        windows[global_id] = (
            task,
            [
                {
                    **window(
                        start,
                        rubric_id=f"{task}/OpenCabinet/execute",
                        goal="open cabinet",
                    ),
                    # Labels never reach a context.
                    "gold_reward": 999,
                    "future_gripper": "forbidden",
                }
                for start in (0, 8, length - 39)
            ],
        )
    pq.write_table(pa.Table.from_pylist(episodes), root / "meta/episodes/file.parquet")
    annotation = tmp_path / "windows.json"
    write_windows(annotation, windows)
    decoded = []

    def decode(path, *, timestamps):
        decoded.append((str(path), timestamps))
        return [
            np.full((256, 256, 3), round((t - 2.5) * 20), np.uint8) for t in timestamps
        ]

    monkeypatch.setattr(
        "rehearsal.embodiments.robocasa.contexts.read_video_frames", decode
    )
    cfg = {
        "tasks": ["ArrangeBreadBasket"],
        "root": str(root),
        "expected_episodes": 2,
        "windows_path": str(annotation),
        "sampling": "windows",
        "native_view_size": [256, 256],
        "history_frames": 0,
        "cache_size": 1,
    }
    return cfg, annotation, decoded


def test_uniform_anchors_start_every_stride_with_a_complete_window(data):
    cfg, _, _ = data
    cfg.update(sampling="uniform_anchors", windows_path=None, anchor_stride=20)
    reader = RoboCasaOfflineContextDataset(cfg)
    lengths = [episode["length"] for episode in reader.episodes]
    assert [(idx, frame) for idx, frame, _ in reader.anchors] == [
        (idx, frame)
        for idx, length in enumerate(lengths)
        for frame in range(0, length - 39, 20)
    ]
    assert reader.summary()["sampling"] == "uniform_anchors"
    assert "rubric_subtask" not in reader[0].metadata
    cfg["windows_path"] = str(data[1])
    cfg["sampling"] = "windows"
    assert RoboCasaOfflineContextDataset(cfg).identity != reader.identity


def test_condition_observations_carry_named_native_cameras_and_policy_states(data):
    cfg, _, _ = data
    assert CAMERAS == {
        "observation.images.left": "left",
        "observation.images.right": "right",
        "observation.images.wrist": "wrist",
    }
    context = RoboCasaOfflineContextDataset(cfg)[1]
    for frame, obs in zip(range(4, 9), context.condition_observations, strict=True):
        assert set(obs) == {"images", "states", "task_descriptions", "extras"}
        assert list(obs["images"]) == ["left", "right", "wrist"]
        for image in obs["images"].values():
            assert image.shape == (1, 256, 256, 3) and image.dtype == torch.uint8
            assert (image == frame).all()
        native = native_state(frame)
        torch.testing.assert_close(obs["states"], native[None])
        recorded = torch.from_numpy(native_to_policy_state(native.numpy()))[None]
        assert set(obs["extras"]) == {"policy_states"}
        torch.testing.assert_close(obs["extras"]["policy_states"], recorded)
        # The policy reads exactly the recorded hand-body states.
        torch.testing.assert_close(robocasa_policy_states(obs), recorded)


def _prepared_policy_states(cfg, *, keep_recorded=False):
    """Create the prepared-data contract without relabeling it as recorded HDF."""
    from pathlib import Path

    root = Path(cfg["root"])
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["rehearsal"] = {"policy_state_feature": "observation.state.policy"}
    info["features"]["observation.state.policy"] = {"shape": [16], "dtype": "float32"}
    info_path.write_text(json.dumps(info))
    for path in sorted((root / "data").glob("*.parquet")):
        table = pq.read_table(path)
        values = np.asarray(
            table["source.hdf.observations.state"].to_pylist(), np.float32
        )
        # Make the declared values distinct from both native16 and recorded HDF.
        values[:, 0] += 123.0
        table = table.append_column(
            "observation.state.policy",
            pa.array(values.tolist(), type=pa.list_(pa.float32(), 16)),
        )
        if not keep_recorded:
            table = table.drop(["source.hdf.observations.state"])
        pq.write_table(table, path)
    return root


@pytest.mark.parametrize("keep_recorded", [False, True])
def test_declared_prepared_policy_states_are_read_verbatim_without_hdf_relabeling(
    data, keep_recorded
):
    cfg, _, _ = data
    root = _prepared_policy_states(cfg, keep_recorded=keep_recorded)
    paths = [root / "meta/info.json", *sorted((root / "data").glob("*.parquet"))]
    before = {path: path.read_bytes() for path in paths}
    assert len(selected_episodes(cfg)) == 2
    reader = RoboCasaOfflineContextDataset(cfg)
    context = reader[1]
    rows = pq.read_table(root / "data/file-0.parquet").to_pylist()
    for frame, observation in zip(
        range(4, 9), context.condition_observations, strict=True
    ):
        expected = torch.tensor(
            [rows[frame]["observation.state.policy"]], dtype=torch.float32
        )
        assert torch.equal(robocasa_policy_states(observation), expected)
        assert not torch.equal(
            expected, torch.tensor(native_to_policy_state(native_state(frame))[None])
        )
    assert (
        context.metadata["offline_source"]["policy_state_feature"]
        == "observation.state.policy"
    )
    assert {path: path.read_bytes() for path in paths} == before
    if not keep_recorded:
        assert (
            "source.hdf.observations.state"
            not in pq.ParquetFile(root / "data/file-0.parquet").schema_arrow.names
        )


def test_declared_policy_state_missing_column_fails_without_fallback(data):
    cfg, _, _ = data
    root = _prepared_policy_states(cfg, keep_recorded=True)
    path = root / "data/file-0.parquet"
    pq.write_table(pq.read_table(path).drop(["observation.state.policy"]), path)
    with pytest.raises(
        ValueError, match="policy state feature 'observation.state.policy' is missing"
    ):
        selected_episodes(cfg)


def test_prepared_column_is_not_guessed_without_a_declaration(data):
    cfg, _, _ = data
    root = _prepared_policy_states(cfg)
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    del info["rehearsal"]["policy_state_feature"]
    path.write_text(json.dumps(info))
    with pytest.raises(
        ValueError,
        match="policy state feature 'source.hdf.observations.state' is missing",
    ):
        selected_episodes(cfg)


@pytest.mark.parametrize("feature", [None, "", ["observation.state.policy"]])
def test_invalid_policy_state_feature_declaration_fails_before_ray(data, feature):
    cfg, _, _ = data
    root = _prepared_policy_states(cfg)
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    info["rehearsal"]["policy_state_feature"] = feature
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="policy_state_feature must name a column"):
        selected_episodes(cfg)


@pytest.mark.parametrize("bad_state", [[0.0] * 15, [float("nan")] + [0.0] * 15, None])
def test_invalid_declared_policy_state_values_fail_before_ray(data, bad_state):
    cfg, _, _ = data
    root = _prepared_policy_states(cfg)
    path = root / "data/file-0.parquet"
    table = pq.read_table(path)
    values = table["observation.state.policy"].to_pylist()
    values[0] = bad_state
    index = table.schema.get_field_index("observation.state.policy")
    table = table.set_column(
        index, "observation.state.policy", pa.array(values, type=pa.list_(pa.float32()))
    )
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="must be finite state16"):
        selected_episodes(cfg)


def test_past_only_same_row_actions_and_source_identity(data):
    cfg, _, decoded = data
    reader = RoboCasaOfflineContextDataset(cfg)
    assert len(reader) == 4 and reader.excluded_incomplete_windows == 2
    context = reader[1]
    assert context.metadata["episode_id"] == 1700
    assert context.metadata["offline_source"]["source_episode_id"] == 0
    assert len(context.condition_observations) == 5
    # History rows are the recorded executed OSC12 inputs of frames 4..7.
    assert [float(value[0]) for value in context.condition_actions] == pytest.approx(
        [0.04, 0.05, 0.06, 0.07]
    )
    assert len(decoded) == 3
    assert all(times == [2.5 + i / 20 for i in range(4, 9)] for _, times in decoded)
    assert context.metadata["rubric_subtask"] == {
        "key": "ArrangeBreadBasket/OpenCabinet/execute",
        "goal": "open cabinet",
    }
    assert "gold_reward" not in str(context.metadata) and "future_gripper" not in str(
        context.metadata
    )
    assert len(decoded) == 3
    assert len(reader[0].condition_observations) == 1
    assert reader[2].metadata["episode_horizon"]["max_episode_steps"] == 60
    assert reader[2].metadata["episode_horizon"]["source_length"] == 60
    assert reader.summary()["episode_identities"] == [
        "ArrangeBreadBasket/0",
        "ArrangeBreadBasket/1",
    ]
    assert context.metadata["episode_horizon"]["max_episode_steps"] == 50
    first, second = Random(42), Random(42)
    assert [reader.sample_index(first) for _ in range(10)] == [
        reader.sample_index(second) for _ in range(10)
    ]
    reader.close()


def test_history_rows_are_the_recorded_executed_osc12(data):
    cfg, _, _ = data
    context = RoboCasaOfflineContextDataset(cfg)[1]
    actions = [value.tolist() for value in context.condition_actions]
    assert [row[0] for row in actions] == pytest.approx([0.04, 0.05, 0.06, 0.07])
    assert [row[6] for row in actions] == [-1.0, 1.0, -1.0, 1.0]
    assert all(len(row) == 12 and row[11] == -1.0 for row in actions)


def test_task_lists_sample_tasks_uniformly_and_name_each_context_task(multitask):
    cfg, annotation = multitask
    reader = RoboCasaOfflineContextDataset(cfg)
    assert reader.tasks == ("ArrangeTea", "ArrangeBreadBasket")
    summary = reader.summary()
    # Episodes follow list order; the undescribed ArrangeBreadBasket/0 is not selected.
    assert summary["episode_identities"] == [
        "ArrangeTea/0",
        "ArrangeTea/1",
        "ArrangeBreadBasket/1",
    ]
    assert summary["tasks"] == ["ArrangeTea", "ArrangeBreadBasket"]
    assert summary["task_anchor_counts"] == {"ArrangeTea": 3, "ArrangeBreadBasket": 2}
    assert summary["sampling"] == "windows"
    assert len(reader) == 5 and reader.excluded_incomplete_windows == 4
    context = reader[3]
    assert context.metadata["task"] == "ArrangeBreadBasket"
    assert context.metadata["episode_id"] == 1701
    assert context.metadata["offline_source"]["task"] == "ArrangeBreadBasket"
    assert (
        context.metadata["offline_source"]["episode_identity"] == "ArrangeBreadBasket/1"
    )
    assert context.metadata["rubric_subtask"] == {
        "key": "ArrangeBreadBasket/OpenCabinet/execute",
        "goal": "open cabinet",
    }
    assert reader[0].metadata["rubric_subtask"]["key"] == (
        "ArrangeTea/OpenCabinet/execute"
    )
    # Tasks are drawn equally often although ArrangeTea has more windows.
    rng = Random(0)
    draws = [reader.sample_index(rng) for _ in range(4000)]
    assert set(draws) == set(range(5))
    assert abs(sum(index >= 3 for index in draws) - 2000) < 150
    first, second = Random(42), Random(42)
    assert [reader.sample_index(first) for _ in range(10)] == [
        reader.sample_index(second) for _ in range(10)
    ]
    # A task list reads only its tasks' windows of the file.
    cfg = {**cfg, "tasks": ["ArrangeTea"]}
    assert RoboCasaOfflineContextDataset(cfg).summary()["episode_identities"] == [
        "ArrangeTea/0",
        "ArrangeTea/1",
    ]


def test_anchor_refs_name_each_anchor_by_task_episode_and_frame(multitask):
    cfg, _ = multitask
    reader = RoboCasaOfflineContextDataset(cfg)
    refs = reader.anchor_refs()
    assert [ref.index for ref in refs] == list(range(len(reader)))
    assert [ref.task_id for ref in refs] == [0, 0, 0, 1, 1]
    for ref in refs:
        context = reader[ref.index]
        assert ref.task == context.metadata["task"]
        assert ref.key == (
            f"{context.metadata['offline_source']['episode_identity']}"
            f"@{context.metadata['offline_anchor_frame']}"
        )
        assert ref.attrs["subtask"] == context.metadata["rubric_subtask"]["key"]
        assert ref.attrs["frame"] == context.metadata["offline_anchor_frame"]
    assert refs[3].attrs["episode"] == "ArrangeBreadBasket/1"
    assert isinstance(refs[3].attrs["success"], bool)
    assert isinstance(refs[3].attrs["length"], int)


@pytest.mark.parametrize(
    "corruption",
    [
        "format",
        "task_mismatch",
        "task_without_windows",
        "single_sampling",
    ],
)
def test_task_lists_fail_closed(multitask, corruption):
    cfg, annotation = multitask
    content = json.loads(annotation.read_text())
    if corruption == "format":
        content.pop("format")
    elif corruption == "task_mismatch":
        content["sources"]["rollout"]["episodes"]["1701"]["task"] = "ArrangeTea"
    elif corruption == "task_without_windows":
        cfg["tasks"] = ["ArrangeTea", "WashLettuce"]
    else:
        cfg["sampling"] = "uniform_official_windows_v1"
    annotation.write_text(json.dumps(content))
    with pytest.raises(ValueError):
        RoboCasaOfflineContextDataset(cfg)


def test_context_and_rollout_lengths_are_the_recipes(data):
    cfg, _, _ = data
    reader = RoboCasaOfflineContextDataset(cfg, context_length=3, rollout_steps=20)
    eid, anchor, _ = reader.anchors[1]
    context = reader[1]
    assert len(context.condition_observations) == 3
    assert context.metadata["context_start_step"] == anchor - 2
    # A shorter rollout keeps windows whose 40 frames run past the recording.
    longer = RoboCasaOfflineContextDataset(cfg, rollout_steps=60)
    assert len(longer) < len(reader)


def test_history_frames_carry_the_recorded_past_and_frame_zero(data):
    """GigaWorld's memory input: up to history_frames frames before the anchor,
    decoded with the condition frames in one pass, and the episode's frame 0."""
    cfg, _, decoded = data
    cfg.update(sampling="uniform_anchors", windows_path=None, anchor_stride=10)
    plain = RoboCasaOfflineContextDataset(cfg)
    cfg["history_frames"] = 15
    reader = RoboCasaOfflineContextDataset(cfg)
    assert reader.identity != plain.identity
    by_frame = {frame: index for index, (_, frame, _) in enumerate(reader.anchors)}

    decoded.clear()
    context = reader[by_frame[0]]
    # Frame 0 has no past: neither key, and only the condition frame is read.
    assert (
        HISTORY_FRAMES not in context.metadata and FIRST_FRAME not in context.metadata
    )
    assert [len(timestamps) for _, timestamps in decoded] == [1, 1, 1]

    decoded.clear()
    context = reader[by_frame[10]]
    history, first = context.metadata[HISTORY_FRAMES], context.metadata[FIRST_FRAME]
    assert list(history) == list(first) == ["left", "right", "wrist"]
    for camera in history:
        assert history[camera].shape == (10, 256, 256, 3)
        assert history[camera].dtype == torch.uint8
        assert [int(frame[0, 0, 0]) for frame in history[camera]] == list(range(10))
        assert (first[camera] == 0).all() and first[camera].shape == (256, 256, 3)
    # One read per camera covers frames 0..10; frame 0 is part of it.
    assert [len(timestamps) for _, timestamps in decoded] == [11, 11, 11]
    for frame, obs in zip(range(6, 11), context.condition_observations, strict=True):
        assert (obs["images"]["left"] == frame).all()
        torch.testing.assert_close(obs["states"], native_state(frame)[None])

    decoded.clear()
    context = reader[by_frame[20]]
    history = context.metadata[HISTORY_FRAMES]["wrist"]
    assert [int(frame[0, 0, 0]) for frame in history] == list(range(5, 20))
    assert (context.metadata[FIRST_FRAME]["wrist"] == 0).all()
    # Frames 5..20, then frame 0 alone.
    assert [len(timestamps) for _, timestamps in decoded] == [16, 1] * 3
    assert len(context.condition_observations) == 5
