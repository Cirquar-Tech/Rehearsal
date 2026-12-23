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

"""BAJIE's rewards: two views per frame, rubric windows judged from pictures alone."""

import json

import numpy as np
import pytest
import torch
from _fakes.bajie import RUBRIC_ID, write_rubric_files
from _fakes.reward_protocols import protocol_path

from rehearsal.core.observation import IMAGES
from rehearsal.embodiments import get_embodiment
from rehearsal.embodiments.bajie.rubric import RUBRICS
from rehearsal.embodiments.bajie.rubric_reward import BAJIERubricRewardModel
from rehearsal.rewards.rubric_spec import load_protocol
from rehearsal.rewards.sparse import load_sparse_protocol

CAMERAS = ("head", "right_wrist")


def test_success_protocol_reads_the_two_views():
    protocol = load_sparse_protocol(protocol_path("bajie", "sparse"))
    assert protocol.images.cameras == CAMERAS
    assert protocol.images.layout == "separate"
    assert set(protocol.images.cameras) <= set(get_embodiment("bajie").cameras)


def test_each_window_observation_is_two_views_side_by_side():
    protocol = load_protocol(protocol_path("bajie", "rubric"))
    checked = BAJIERubricRewardModel.check_protocol(
        {"protocol": protocol_path("bajie", "rubric")}
    )
    assert checked.cameras == CAMERAS
    judge = BAJIERubricRewardModel.__new__(BAJIERubricRewardModel)
    judge.protocol, judge.image_spec = protocol, protocol.images
    views = {
        camera: torch.full((240, 320, 3), 40 * (index + 1), dtype=torch.uint8)
        for index, camera in enumerate(CAMERAS)
    }
    (picture,) = judge.prompt_images({IMAGES: views})
    assert picture.size == (512, 256)
    pixels = np.asarray(picture)
    assert (pixels[32:224, :256] == 40).all() and (pixels[32:224, 256:] == 80).all()
    assert not pixels[:32].any() and not pixels[224:].any()


def test_rubric_files_are_bajie_files(tmp_path):
    rubrics, windows = write_rubric_files(tmp_path)
    assert RUBRICS.load(rubrics)[RUBRIC_ID]["subtask"]["id"] == RUBRIC_ID
    assert RUBRICS.windows(windows)["window_length"] == 40
    payload = json.loads(rubrics.read_text())
    payload["format"] = "robodojo_rubric_set"
    rubrics.write_text(json.dumps(payload))
    with pytest.raises(
        ValueError, match="BAJIE rubrics_path must be a bajie_rubric_set"
    ):
        RUBRICS.rubric_set(rubrics)
