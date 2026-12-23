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

"""BAJIE contexts: a LeRobot v3 directory per task, past-only, native and policy states."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from _fakes.bajie import RUBRIC_ID, write_recordings, write_rubric_files

from rehearsal.core.world_model_io import FIRST_FRAME, HISTORY_FRAMES
from rehearsal.data.anchors import SUBTASK
from rehearsal.embodiments import get_embodiment
from rehearsal.embodiments.bajie import contexts
from rehearsal.embodiments.bajie.actions import POLICY_STATE_INDICES
from rehearsal.embodiments.bajie.contexts import BAJIEContextDataset, validate_data
from rehearsal.embodiments.bajie.saros_contract import CAMERAS, NATIVE_STATE


def config(root, **changes):
    return {
        "root": str(root),
        "tasks": ["pass_cola", "collect_doll"],
        "image_size": [4, 6],
        "sampling": "uniform_anchors",
        "windows_path": None,
        "anchor_stride": 20,
        "cache_size": 32,
        "history_frames": 0,
        **changes,
    }


@pytest.fixture
def recordings(tmp_path, monkeypatch):
    for task in ("pass_cola", "collect_doll"):
        write_recordings(tmp_path, task)
    calls = []

    def decode(path, *, timestamps):
        calls.append((path, timestamps))
        # Pixel value: the frame index of the timestamp, at the recorded size.
        return [
            np.full((8, 12, 3), round((t - 0.5) * 20), dtype=np.uint8)
            for t in timestamps
        ]

    monkeypatch.setattr(contexts, "read_video_frames", decode)
    return tmp_path, calls


def test_contexts_hold_past_frames_native_and_policy_states(recordings):
    root, calls = recordings
    dataset = BAJIEContextDataset(config(root), rollout_steps=40)
    assert dataset.summary()["episode_identities"] == [
        "pass_cola/0",
        "pass_cola/1",
        "collect_doll/0",
        "collect_doll/1",
    ]
    # Every anchor leaves 40 recorded frames after it in 61-frame episodes.
    assert dataset.anchors[:2] == [(0, 0), (0, 20)]
    assert dataset.summary()["task_anchor_counts"] == {
        "pass_cola": 4,
        "collect_doll": 4,
    }
    context = dataset[3]  # pass_cola/1 at frame 20
    assert len(context.condition_observations) == 5
    assert context.task_description == "do pass_cola"
    last = context.condition_observations[-1]
    native = last["extras"][NATIVE_STATE]
    assert native.shape == (1, 28)
    assert native[0, 0].item() == pytest.approx(1.2)
    np.testing.assert_array_equal(last["states"], native[:, list(POLICY_STATE_INDICES)])
    assert last["images"][CAMERAS[0]].shape == (1, 4, 6, 3)
    assert [
        int(o["images"]["head"][0, 0, 0, 0]) for o in context.condition_observations
    ] == [
        16,
        17,
        18,
        19,
        20,
    ]
    # Recorded commands in the policy's space, one per transition.
    assert len(context.condition_actions) == 4
    np.testing.assert_allclose(context.condition_actions[0], [2.16] * 11, rtol=1e-6)
    assert calls[-1][1] == pytest.approx([0.5 + i / 20 for i in range(16, 21)])
    horizon = context.metadata["episode_horizon"]
    assert horizon["max_episode_steps"] == 61 and horizon["source_success"] is None
    assert context.metadata["episode_elapsed_steps"] == 20
    first = dataset[0]
    assert len(first.condition_observations) == 1 and first.condition_actions == []
    assert first.task_description == "an old instruction"


def test_anchor_keys_name_task_episode_and_frame(recordings):
    root, _ = recordings
    refs = BAJIEContextDataset(config(root), rollout_steps=40).anchor_refs()
    assert [ref.key for ref in refs[:2]] == ["pass_cola/0@0", "pass_cola/0@20"]
    assert refs[-1].key == "collect_doll/1@20" and refs[-1].task_id == 1
    assert refs[0].attrs == {"episode": "pass_cola/0", "frame": 0, "length": 61}


def test_windows_carry_their_subtask_and_skip_what_does_not_fit(recordings):
    root, _ = recordings
    rubrics, windows = write_rubric_files(
        root,
        episodes={
            "pass_cola/0": {
                "task": "pass_cola",
                "windows": [
                    {"frame": 10, "subtask": {"key": RUBRIC_ID, "goal": "Grasp."}},
                    {"frame": 30, "subtask": {"key": RUBRIC_ID, "goal": "Late."}},
                ],
            },
            "collect_doll/1": {
                "task": "collect_doll",
                "windows": [{"frame": 0, "subtask": {"key": RUBRIC_ID, "goal": "Go."}}],
            },
            "put_garbage/0": {
                "task": "put_garbage",
                "windows": [{"frame": 0, "subtask": {"key": RUBRIC_ID, "goal": "No."}}],
            },
        },
    )
    del rubrics
    dataset = BAJIEContextDataset(
        config(root, sampling="windows", windows_path=str(windows)), rollout_steps=40
    )
    assert dataset.anchors == [(0, 10), (3, 0)]
    assert dataset.excluded_incomplete_windows == 1
    assert dataset.unselected_windows == 1
    assert dataset[0].metadata[SUBTASK] == {"key": RUBRIC_ID, "goal": "Grasp."}
    assert dataset.anchor_refs()[1].attrs["subtask"] == RUBRIC_ID
    windows.write_text(json.dumps({**json.loads(windows.read_text()), "format": "x"}))
    with pytest.raises(ValueError, match="bajie_windows"):
        BAJIEContextDataset(
            config(root, sampling="windows", windows_path=str(windows)),
            rollout_steps=40,
        )


def test_history_frames_carry_the_recorded_past_and_frame_zero(recordings):
    root, _ = recordings
    plain = BAJIEContextDataset(config(root), rollout_steps=40)
    dataset = BAJIEContextDataset(config(root, history_frames=12), rollout_steps=40)
    assert dataset.identity != plain.identity
    assert BAJIEContextDataset(config(root), rollout_steps=40).identity == (
        plain.identity
    )
    context = dataset[1]  # frame 20: frames 8..19 and frame 0
    for camera in CAMERAS:
        history = context.metadata[HISTORY_FRAMES][camera]
        assert history.shape == (12, 4, 6, 3)
        assert history[:, 0, 0, 0].tolist() == list(range(8, 20))
        assert (context.metadata[FIRST_FRAME][camera] == 0).all()
    assert HISTORY_FRAMES not in dataset[0].metadata


def test_a_dataset_of_another_layout_is_refused(recordings):
    root, _ = recordings
    info_path = root / "pass_cola/meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["action"]["shape"] = [14]
    info_path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match=r"action \[11\]"):
        BAJIEContextDataset(config(root), rollout_steps=40)


def test_missing_frames_are_refused(recordings):
    root, _ = recordings
    dataset = BAJIEContextDataset(config(root), rollout_steps=40)
    path = root / "pass_cola/data/chunk-000/file-000.parquet"
    rows = [row for row in pq.read_table(path).to_pylist() if row["frame_index"] != 18]
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match="lacks frames 16..20"):
        dataset[1]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"tasks": "pass_cola"}, "task directory names"),
        ({"tasks": ["pass_cola", "pass_cola"]}, "task directory names"),
        ({"tasks": ["a/b"]}, "task directory names"),
        ({"image_size": [4]}, "image_size"),
        ({"anchor_stride": 0}, "anchor_stride"),
        ({"history_frames": -1}, "history_frames"),
        ({"sampling": "windows"}, "windows_path"),
    ],
)
def test_offline_data_is_checked(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        validate_data(config(tmp_path, **changes))


def test_offline_input_roots_are_the_task_directories(tmp_path):
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({"offline_data": config(tmp_path)})
    assert get_embodiment("bajie").offline_input_roots(cfg) == [
        tmp_path.resolve() / "pass_cola",
        tmp_path.resolve() / "collect_doll",
    ]
