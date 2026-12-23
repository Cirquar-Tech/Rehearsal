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

"""Train split, source-scoped commands, original timestamps and past-only C5."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rehearsal.core.world_model_io import FIRST_FRAME, HISTORY_FRAMES
from rehearsal.embodiments.robodojo import contexts
from rehearsal.embodiments.robodojo.contexts import RoboDojoContextDataset
from rehearsal.embodiments.robodojo.embodiment import CAMERAS


def write_source(root, source):
    base = root / source
    (base / "meta/episodes/chunk-000").mkdir(parents=True)
    (base / "data/chunk-000").mkdir(parents=True)
    info = {
        "codebase_version": "v3.0",
        "fps": 25,
        "features": {f"observation.images.{c}": {"dtype": "video"} for c in CAMERAS},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/{file_index}.mp4",
    }
    (base / "meta/info.json").write_text(json.dumps(info))
    text_key = "task" if source == "expert" else "__index_level_0__"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"task_index": 0, text_key: "old instruction"},
                {"task_index": 1, text_key: "current instruction"},
            ]
        ),
        base / "meta/tasks.parquet",
    )
    episodes, rows = [], []
    for eid, split in enumerate(("train", "val", "test")):
        episode = {
            "episode_index": eid,
            "length": 61,
            "split": split,
            "base_task": "build_tower",
            "data/chunk_index": 0,
            "data/file_index": 0,
        }
        for c in CAMERAS:
            prefix = f"videos/observation.images.{c}"
            episode.update(
                {
                    f"{prefix}/chunk_index": 0,
                    f"{prefix}/file_index": eid,
                    f"{prefix}/from_timestamp": 0.04,
                }
            )
            path = base / f"videos/observation.images.{c}/{eid}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic-decoder-stub")
        episodes.append(episode)
        for frame in range(61):
            row = {
                "episode_index": eid,
                "frame_index": frame,
                "task_index": int(frame >= 20),
                "observation.state": [frame / 100] * 14,
                "observation.state.native": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
                * 2,
                "action": [frame / 100 + 1] * 14,
                "action_valid": frame < 60,
                "action.eef_target_pose_xyzw": [
                    frame / 100,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ]
                * 2,
                "action.step_delta_eef_legacy": [0.0] * 9 + [0.3] + [0.0] * 9 + [0.7],
            }
            if source == "rollout":
                row["action.commanded"] = [frame / 100 + 2] * 14
            rows.append(row)
    pq.write_table(
        pa.Table.from_pylist(episodes),
        base / "meta/episodes/chunk-000/file-000.parquet",
    )
    pq.write_table(pa.Table.from_pylist(rows), base / "data/chunk-000/file-000.parquet")


def config(root):
    return {
        "root": str(root),
        "sources": ["expert", "rollout"],
        "tasks": ["build_tower"],
        "task": None,
        "image_size": [4, 6],
        "sampling": "uniform_anchors",
        "anchor_stride": 20,
        "cache_size": 32,
        "history_frames": 0,
    }


def test_train_only_past_frames_command_provenance_and_prompt(tmp_path, monkeypatch):
    for source in ("expert", "rollout"):
        write_source(tmp_path, source)
    calls = []

    def decode(path, *, timestamps):
        calls.append((path, timestamps))
        return [np.zeros((4, 6, 3), dtype=np.uint8) for _ in timestamps]

    monkeypatch.setattr(contexts, "read_video_frames", decode)
    dataset = RoboDojoContextDataset(config(tmp_path), rollout_steps=40)
    assert len(dataset.episodes) == 2
    assert dataset.summary()["episode_identities"] == ["expert/0", "rollout/0"]
    assert dataset.anchors == [(0, 0), (0, 20), (1, 0), (1, 20)]
    for index, offset in ((1, 1), (3, 2)):
        ctx = dataset[index]
        assert len(ctx.condition_observations) == 5
        assert ctx.task_description == "current instruction"
        np.testing.assert_allclose(ctx.condition_actions[0], offset + 0.16)
        np.testing.assert_allclose(
            ctx.metadata["robodojo_recorded_targets"][0][0], 0.16
        )
        assert ctx.metadata["episode_horizon"]["max_episode_steps"] == 61
        assert ctx.metadata["episode_horizon"]["source_success"] is None
        assert calls[-1][1] == pytest.approx([0.04 + i / 25 for i in range(16, 21)])
    assert len(dataset[0].condition_observations) == 1
    assert dataset[0].condition_actions == []
    # A future source row cannot change the context at frame 20.
    path = dataset._data_path(dataset.episodes[0])
    table = pq.read_table(path).to_pylist()
    table[40]["observation.state"] = [999.0] * 14
    pq.write_table(pa.Table.from_pylist(table), path)
    dataset.close()
    assert dataset[1].condition_observations[-1]["states"][
        0, 0
    ].item() == pytest.approx(0.2)


def test_history_frames_carry_the_recorded_past_and_frame_zero(tmp_path, monkeypatch):
    for source in ("expert", "rollout"):
        write_source(tmp_path, source)

    def decode(path, *, timestamps):
        # Pixel value: the frame index of the timestamp.
        return [
            np.full((4, 6, 3), round((t - 0.04) * 25), dtype=np.uint8)
            for t in timestamps
        ]

    monkeypatch.setattr(contexts, "read_video_frames", decode)
    plain = RoboDojoContextDataset(config(tmp_path), rollout_steps=40)
    cfg = config(tmp_path)
    cfg.update(history_frames=12, image_size=[2, 3])
    dataset = RoboDojoContextDataset(cfg, rollout_steps=40)
    assert dataset.identity != plain.identity
    assert RoboDojoContextDataset(config(tmp_path), rollout_steps=40).identity == (
        plain.identity
    )
    ctx = dataset[1]  # anchor 20: frames 8..19 and frame 0
    for camera in CAMERAS:
        history = ctx.metadata[HISTORY_FRAMES][camera]
        assert history.shape == (12, 2, 3, 3)
        assert history[:, 0, 0, 0].tolist() == list(range(8, 20))
        assert ctx.metadata[FIRST_FRAME][camera].shape == (2, 3, 3)
        assert (ctx.metadata[FIRST_FRAME][camera] == 0).all()
    assert [
        int(obs["images"][CAMERAS[0]][0, 0, 0, 0]) for obs in ctx.condition_observations
    ] == [
        16,
        17,
        18,
        19,
        20,
    ]
    np.testing.assert_allclose(ctx.metadata["robodojo_recorded_targets"][0][0], 0.16)
    assert len(ctx.metadata["robodojo_recorded_targets"]) == 4
    assert HISTORY_FRAMES not in dataset[0].metadata  # anchor at frame 0


def test_anchor_refs_name_each_anchor_by_task_source_episode_and_frame(tmp_path):
    for source in ("expert", "rollout"):
        write_source(tmp_path, source)
    dataset = RoboDojoContextDataset(config(tmp_path), rollout_steps=40)
    refs = dataset.anchor_refs()
    task = dataset.tasks[0]
    assert [ref.key for ref in refs] == [
        f"{task}/expert/0@0",
        f"{task}/expert/0@20",
        f"{task}/rollout/0@0",
        f"{task}/rollout/0@20",
    ]
    assert [ref.index for ref in refs] == [0, 1, 2, 3]
    assert {ref.task_id for ref in refs} == {0}
    assert refs[2].attrs == {
        "episode": "rollout/0",
        "source": "rollout",
        "frame": 0,
        "length": dataset.episodes[1]["length"],
    }


def test_tasks_come_from_the_config_and_must_be_unique(tmp_path):
    cfg = config(tmp_path)
    cfg["tasks"] = ["stack_bowls", "stack_bowls"]
    with pytest.raises(ValueError, match="unique tasks"):
        RoboDojoContextDataset(cfg)


def test_rollout_length_selects_the_worker_anchors(tmp_path):
    from _fakes.recipe import compose_case

    from rehearsal.embodiments.robodojo.embodiment import RoboDojoEmbodiment

    for source in ("expert", "rollout"):
        write_source(tmp_path, source)
    cfg = compose_case("robodojo")
    cfg.offline_data.root = str(tmp_path)
    cfg.offline_data.tasks = ["build_tower"]
    embodiment = RoboDojoEmbodiment()

    def build():
        return embodiment.build_context_dataset(
            cfg.offline_data,
            context_length=int(cfg.reset_sampler.context_length),
            rollout_steps=int(cfg.env.train.max_steps_per_rollout_epoch),
        )

    dataset = build()
    assert len(dataset) == 4
    assert dataset.anchors == [(0, 0), (0, 20), (1, 0), (1, 20)]
    # A rollout-length override changes the anchors the worker indexes.
    cfg.env.train.max_steps_per_rollout_epoch = 800
    with pytest.raises(ValueError, match="No eligible anchors"):
        build()


def test_mixed_source_resolutions_stack_into_one_reset_batch(tmp_path, monkeypatch):
    from rehearsal.core.world_model_io import stack_nested

    for source in ("expert", "rollout"):
        write_source(tmp_path, source)

    def decode(path, *, timestamps):
        expert = "expert" in path.parts
        shape, value = ((8, 12, 3), 63) if expert else ((4, 6, 3), 127)
        return [np.full(shape, value, dtype=np.uint8) for _ in timestamps]

    monkeypatch.setattr(contexts, "read_video_frames", decode)
    dataset = RoboDojoContextDataset(config(tmp_path), rollout_steps=40)
    mixed = stack_nested(
        [dataset[index].condition_observations[-1] for index in (1, 3)]
    )
    assert mixed["states"].shape == (2, 14)
    for camera in CAMERAS:
        images = mixed["images"][camera].numpy()
        assert images.shape == (2, 4, 6, 3) and images.dtype == np.uint8
        assert np.all(images[0] == 63) and np.all(images[1] == 127)
    first = dataset.identity
    resized_cfg = config(tmp_path)
    resized_cfg["image_size"] = [2, 3]
    assert RoboDojoContextDataset(resized_cfg).identity != first


def test_windows_anchor_at_selected_complete_windows_with_their_subtask(
    tmp_path, monkeypatch
):
    from rehearsal.data.anchors import SUBTASK

    for source in ("expert", "rollout"):
        write_source(tmp_path, source)
    monkeypatch.setattr(
        contexts,
        "read_video_frames",
        lambda path, *, timestamps: [np.zeros((4, 6, 3), np.uint8) for _ in timestamps],
    )
    subtask = {
        "key": "T01-S02",
        "goal": "Lift block 2.",
        "hands": ["left"],
        "object": "block_2",
    }
    windows = tmp_path / "windows.json"
    windows.write_text(
        json.dumps(
            {
                "format": "robodojo_windows",
                "window_length": 40,
                "episodes": {
                    # Frame 21 cannot hold a 40-step rollout before frame 60.
                    "rollout/0": {
                        "task": "build_tower",
                        "windows": [
                            {"frame": 5, "subtask": subtask},
                            {"frame": 21, "subtask": subtask},
                        ],
                    },
                    "expert/0": {
                        "task": "build_tower",
                        "windows": [
                            {"frame": 10, "subtask": dict(subtask, key="T01-S01")}
                        ],
                    },
                    # A validation episode and one the data does not hold.
                    "rollout/1": {
                        "task": "build_tower",
                        "windows": [{"frame": 3, "subtask": subtask}],
                    },
                    "rollout/9": {
                        "task": "build_tower",
                        "windows": [{"frame": 3, "subtask": subtask}],
                    },
                },
            }
        )
    )
    uniform = RoboDojoContextDataset(config(tmp_path), rollout_steps=40)
    dataset = RoboDojoContextDataset(
        dict(config(tmp_path), sampling="windows", windows_path=str(windows)),
        rollout_steps=40,
    )
    assert dataset.anchors == [(0, 10), (1, 5)]
    summary = dataset.summary()
    assert summary["sampling"] == "windows"
    assert (summary["excluded_incomplete_windows"], summary["unselected_windows"]) == (
        1,
        2,
    )
    assert dataset.identity != uniform.identity
    assert dataset[1].metadata[SUBTASK] == subtask
    assert dataset[0].metadata[SUBTASK]["key"] == "T01-S01"
    assert SUBTASK not in uniform[0].metadata
    assert [ref.attrs["subtask"] for ref in dataset.anchor_refs()] == [
        "T01-S01",
        "T01-S02",
    ]
    windows.write_text(json.dumps({"format": "robocasa_windows"}))
    with pytest.raises(ValueError, match="robodojo_windows"):
        RoboDojoContextDataset(
            dict(config(tmp_path), sampling="windows", windows_path=str(windows)),
            rollout_steps=40,
        )
