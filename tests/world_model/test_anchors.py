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

"""Shared offline anchor selection."""

from random import Random

import pytest

from rehearsal.data.anchors import (
    TaskAnchorSampler,
    anchor_frames,
    read_windows,
    sampling_mode,
)


def test_task_then_anchor_draws_match_the_previous_samplers():
    counts = [3, 7, 1, 5]
    sampler = TaskAnchorSampler(["a", "b", "c", "d"], counts)
    ranges = [(0, 3), (3, 10), (10, 11), (11, 16)]
    new, old = Random(7), Random(7)
    for _ in range(500):
        start, stop = ranges[old.randrange(len(ranges))]
        assert sampler.sample(new) == old.randrange(start, stop)
    # One task draws only its anchor, as the single-task RoboCasa sampler did.
    single, old = TaskAnchorSampler(["a"], [9]), Random(3)
    new = Random(3)
    assert [single.sample(new) for _ in range(50)] == [
        old.randrange(9) for _ in range(50)
    ]
    assert sampler.counts() == dict(zip("abcd", counts)) and len(sampler) == 16
    with pytest.raises(ValueError, match="No eligible anchors"):
        TaskAnchorSampler(["a", "b"], [2, 0])


def test_uniform_anchors_keep_the_frames_after_them():
    # Realworld: the terminal frame has no next transition.
    assert list(anchor_frames(61, stride=20, frames_after=1)) == [0, 20, 40]
    assert list(anchor_frames(60, stride=20, frames_after=1)) == [0, 20, 40]
    # RoboCasa: all 40 window frames recorded (frame + 40 <= length).
    assert list(anchor_frames(80, stride=20, frames_after=39)) == [0, 20, 40]
    assert list(anchor_frames(79, stride=20, frames_after=39)) == [0, 20]
    assert list(anchor_frames(30, stride=20, frames_after=39)) == []


def test_sampling_modes_and_windows_files(tmp_path):
    assert sampling_mode({"sampling": "uniform_anchors"}) == "uniform_anchors"
    with pytest.raises(ValueError, match="windows_path"):
        sampling_mode({"sampling": "windows", "windows_path": None})
    with pytest.raises(ValueError, match="one of"):
        sampling_mode({"sampling": "uniform_tasks_then_anchors_v1"})
    path = tmp_path / "windows.json"
    path.write_text(
        '{"episodes": {"sort_blocks/3": {"windows": [{"frame": 20, '
        '"subtask": {"key": "sort/pick", "goal": "pick the block"}}]}}}'
    )
    assert read_windows(path) == {
        "sort_blocks/3": [
            {"frame": 20, "subtask": {"key": "sort/pick", "goal": "pick the block"}}
        ]
    }
