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

"""The public RoboDojo toy scores a whole window with one JSON rating."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _fakes.robodojo import RUBRIC_ID, robodojo_rubric, write_rubric_files

from rehearsal.core.observation import IMAGES
from rehearsal.core.reward import FULL_MARKS, RewardModelRequest
from rehearsal.core.world_model_io import ROLLOUT_CHUNK_INDEX, WorldModelEnvOutput
from rehearsal.data.anchors import SUBTASK
from rehearsal.embodiments.robodojo.rubric import RUBRICS
from rehearsal.embodiments.robodojo.rubric_reward import RoboDojoRubricRewardModel
from rehearsal.rewards.adapters import HfChatAdapter
from rehearsal.rewards.protocol import message_images
from rehearsal.rewards.rubric import RubricGeneration
from rehearsal.rewards.rubric_spec import load_protocol, parse_response

PROTOCOL = load_protocol("robodojo_toy")
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def make_judge(rubrics):
    judge = RoboDojoRubricRewardModel.__new__(RoboDojoRubricRewardModel)
    torch.nn.Module.__init__(judge)
    judge.protocol = PROTOCOL
    judge.image_spec, judge.prompt_spec = PROTOCOL.images, PROTOCOL.prompt
    judge.adapter = HfChatAdapter.__new__(HfChatAdapter)
    judge.adapter.images = PROTOCOL.images
    judge.adapter.fit_images = lambda images: images
    judge.rubrics = rubrics
    judge.soft_weight = 0.2
    judge.best_rewards = None
    judge.inference_micro_batch_size = 1
    return judge


def test_two_chunks_render_the_toy_and_score_only_the_complete_window():
    rubric = robodojo_rubric()
    judge = make_judge({RUBRIC_ID: rubric})
    selection = {"key": RUBRIC_ID, "goal": "Raise the bowl.", "state": "HIDDEN"}
    ctx = SimpleNamespace(metadata={SUBTASK: selection})
    instruction = "Stack two bowls."
    chats = []

    def generate(messages):
        chats.extend(messages)
        return [RubricGeneration('{"rating": 1}', 5, False)]

    def frame(i):
        return {
            IMAGES: {
                c: torch.full((1, 4, 6, 3), i + j, dtype=torch.uint8)
                for j, c in enumerate(CAMERAS)
            }
        }

    judge._generate_batch = generate
    actions = torch.zeros(1, 20, 14)
    for chunk in range(2):
        ctx.metadata[ROLLOUT_CHUNK_INDEX] = chunk
        start = chunk * actions.shape[1]
        output = WorldModelEnvOutput(
            observations=[frame(start + i + 1) for i in range(actions.shape[1])],
            next_contexts=[SimpleNamespace(metadata=dict(ctx.metadata))],
        )
        metadata = judge.request_metadata(
            current_obs=frame(start),
            actions=actions,
            output=output,
            contexts=[ctx],
            scoring_indices=[0],
        )
        ctx = output.next_contexts[0]
        result = judge.score(
            RewardModelRequest(
                embodiment="robodojo",
                observations={},
                next_observations=output.observations,
                actions=actions,
                task_descriptions=[instruction],
                metadata=metadata,
            )
        )
        if chunk == 0:
            assert not chats and result.pending.item()
            assert result.aux[FULL_MARKS] == [None]

    assert result.valid.item() and not result.pending.item()
    assert result.rewards[0, -1].item() == 0.5
    assert result.aux[FULL_MARKS] == [False]
    (chat,) = chats
    pictures = message_images(chat)
    assert len(pictures) == PROTOCOL.window_length
    height, width = PROTOCOL.images.size
    for i, picture in enumerate(pictures):
        assert picture.size == (width * len(CAMERAS), height)
        assert np.asarray(picture)[0, ::width, 0].tolist() == [i, i + 1, i + 2]
    text = "".join(item.get("text", "") for item in chat[-1]["content"])
    assert instruction in text and selection["goal"] in text and "HIDDEN" not in text
    assert '"rating"' in text
    payload = json.loads(text.split("Rubric: ", 1)[1].splitlines()[0])
    assert list(payload) == ["items"]
    assert payload["items"][0]["goal"] == selection["goal"]
    assert rubric == robodojo_rubric()


def test_rubric_files_are_validated(tmp_path):
    rubrics, _ = write_rubric_files(tmp_path, protocol=PROTOCOL.name)
    assert RUBRICS.rubric_set(rubrics)["rubrics"][RUBRIC_ID]["task"] == "stack_bowls"
    loaded = RUBRICS.load(rubrics)[RUBRIC_ID]
    assert "rubric_id" not in loaded and loaded["subtask"]["id"] == RUBRIC_ID
    payload = json.loads(rubrics.read_text())
    payload["rubrics"][RUBRIC_ID]["items"][1]["score_anchors"]["2"] = "best"
    rubrics.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="nonbinary"):
        RUBRICS.rubric_set(rubrics)
    payload["rubrics"][RUBRIC_ID] = robodojo_rubric(rubric_id="T25-S02")
    rubrics.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="another subtask"):
        RUBRICS.rubric_set(rubrics)


@pytest.mark.parametrize("rating, reward", [(0, 0.0), (1, 0.5), (2, 1.0)])
def test_toy_rating(rating, reward):
    result = parse_response(
        PROTOCOL, json.dumps({"rating": rating}), robodojo_rubric(), 0.2
    )
    assert result["weighted_reward"] == reward
    assert result["full_marks"] == (rating == 2)


@pytest.mark.parametrize(
    "answer",
    [
        '{"rating": 3}',
        '{"rating": true}',
        '{"extra": 0}',
        "invalid",
        "1",
        "null",
        '[{"rating": 1}]',
    ],
)
def test_toy_rejects_invalid_ratings(answer):
    with pytest.raises(ValueError):
        parse_response(PROTOCOL, answer, robodojo_rubric(), 0.2)
