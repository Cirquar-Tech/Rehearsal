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

"""Four synchronized Unitree G1-D views per frame, with no sensor inputs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _fakes.reward_protocols import protocol_path
from _fakes.robodojo import RUBRIC_ID, robodojo_rubric

from rehearsal.core.observation import IMAGES
from rehearsal.embodiments import get_embodiment
from rehearsal.embodiments.unitree.rubric_reward import UnitreeRubricRewardModel
from rehearsal.rewards import reward_spec
from rehearsal.rewards.protocol import message_images
from rehearsal.rewards.rubric_spec import parse_response
from rehearsal.rewards.sparse import load_sparse_protocol

CAMERAS = ("head_left", "head_right", "wrist_left", "wrist_right")


def test_success_scores_four_separate_views_of_every_frame():
    reward = SimpleNamespace(type="sparse", protocol=protocol_path("unitree", "sparse"))
    spec = reward_spec(SimpleNamespace(reward_model=reward))
    assert spec.cameras == CAMERAS == get_embodiment("unitree").cameras
    assert spec.srt.images_per_prompt == 4
    assert not spec.needs_native_states
    protocol = load_sparse_protocol(reward.protocol)
    assert (protocol.positive, protocol.negative, protocol.frames) == ("1", "0", "all")
    assert protocol.images.size == (240, 320)


def test_window_shows_four_views_per_image_and_only_visual_evidence(tmp_path):
    model = get_embodiment("unitree").rubric_reward_class()
    assert model is UnitreeRubricRewardModel
    judge = model.__new__(model)
    judge.protocol = model.check_protocol(
        {"protocol": protocol_path("unitree", "rubric")}
    )
    assert judge.protocol.cameras == CAMERAS
    assert judge.protocol.images_per_prompt == 40
    judge.image_spec = judge.protocol.images
    judge.adapter = SimpleNamespace(fit_images=lambda images: images)
    path = tmp_path / "rubrics.json"
    path.write_text(
        json.dumps(
            {
                "format": "unitree_rubric_set",
                "rubrics": {RUBRIC_ID: robodojo_rubric()},
            }
        )
    )
    judge.rubrics = judge._load_rubrics(path)

    views = {
        key: torch.full((12, 16, 3), value, dtype=torch.uint8)
        for value, key in enumerate(CAMERAS, start=1)
    }
    frame = judge.window_observation({IMAGES: views, "states": "hidden"})
    assert set(frame) == {IMAGES}
    selection = {
        "key": RUBRIC_ID,
        "goal": "Lift the blue bowl.",
        "hands": ["right"],
        "object": "blue bowl",
        "actions": "hidden",
    }
    messages = judge._messages("Stack the bowls.", [frame] * 40, selection)
    strips = message_images(messages)
    assert len(strips) == 40
    assert strips[0].size == (768, 144)
    for value, tile in enumerate(np.hsplit(np.asarray(strips[0]), 4), start=1):
        assert (tile == value).all()
    text = "".join(part.get("text", "") for part in messages[-1]["content"])
    assert selection["goal"] in text and "hidden" not in text
    assert "Frame 39" in text and "activation_mask" in text


def test_window_scores_binary_criteria_from_json():
    protocol = UnitreeRubricRewardModel.check_protocol(
        {"protocol": protocol_path("unitree", "rubric")}
    )
    rubric = robodojo_rubric()
    answer = {
        "criterion_order": rubric["criterion_order"],
        "activation_mask": [1, 1],
        "score_vector": [1, 1],
    }
    result = parse_response(protocol, json.dumps(answer), rubric, soft_weight=0.2)
    assert result["weighted_reward"] == pytest.approx(1.2)
