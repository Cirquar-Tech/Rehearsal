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

"""Rollout videos: frame tiling and the step video file."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import imageio
import numpy as np

from rehearsal.rollout.imagined import EmbodimentOptions
from rehearsal.rollout.videos import VideoRecorder, tile_grid, tiled_video


def frame(value: int, height: int = 4, width: int = 6) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def test_tile_grid_fills_columns_and_leaves_empty_cells_black():
    grid = tile_grid([frame(1), frame(2), frame(3)], rows=2)

    assert grid.shape == (8, 12, 3)
    assert (grid[:4, :6] == 1).all() and (grid[4:, :6] == 2).all()
    assert (grid[:4, 6:] == 3).all() and (grid[4:, 6:] == 0).all()


def test_tile_grid_puts_smaller_frames_in_the_top_left_of_their_cell():
    grid = tile_grid([frame(1), frame(2, height=2, width=3)], rows=1)

    assert grid.shape == (4, 12, 3)
    assert (grid[:2, 6:9] == 2).all() and (grid[2:, 6:] == 0).all()


def test_tiled_video_holds_the_last_frame_of_shorter_sequences():
    video = tiled_video([[frame(1), frame(5)], [frame(2)], [], [frame(3)]])

    assert len(video) == 2
    # Three sequences in a two-row grid; the second sequence repeats frame 2.
    assert video[1].shape == (8, 12, 3)
    assert (video[1][4:, :6] == 2).all() and (video[1][:4, :6] == 5).all()


def test_recorder_uses_the_fastest_recorded_clock_without_speeding_up_others(
    tmp_path, monkeypatch
):
    recorded = []

    @contextmanager
    def writer(path, fps):
        assert fps == 5
        yield SimpleNamespace(append_data=recorded.append)

    monkeypatch.setattr(imageio, "get_writer", writer)
    recorder = VideoRecorder(branches=2)
    plans = [SimpleNamespace(group_id=(0, index), size=1) for index in range(3)]
    recorder.begin(plans)

    def observation(value):
        return {"images": {"head": frame(value)[None]}}

    for plan, fps in zip(plans, (3, 5, 10), strict=True):
        recorder.on_chunk(
            SimpleNamespace(
                plan=plan,
                member=0,
                chunk=0,
                options=EmbodimentOptions(1, 0, None, fps),
                observation=observation(0),
                imagined=SimpleNamespace(
                    observations=[observation(i) for i in range(1, fps)]
                ),
            )
        )
    assert recorder.finish(tmp_path, "video") == tmp_path / "video.mp4"
    assert [tile[0, 0, 0] for tile in recorded] == [0, 0, 1, 1, 2]
    assert [tile[4, 0, 0] for tile in recorded] == [0, 1, 2, 3, 4]
