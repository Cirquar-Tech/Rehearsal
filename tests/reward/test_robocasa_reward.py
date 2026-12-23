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

"""Image-only observations, strict vectors and delayed window rewards."""

import asyncio
import json
from types import SimpleNamespace

import pytest
import torch
from _fakes.reward_protocols import protocol_path
from _fakes.robocasa import (
    RUBRIC_ID,
    executed_rows,
    observation,
    rubric,
    write_rubrics,
)
from PIL import Image

from rehearsal.core.observation import IMAGES
from rehearsal.core.reward import FULL_MARKS, REWARD_STATE, RewardModelRequest
from rehearsal.core.world_model_io import ROLLOUT_CHUNK_INDEX, WorldModelContext
from rehearsal.data.anchors import SUBTASK
from rehearsal.embodiments.robocasa.rubric_protocol import load_robocasa_rubrics
from rehearsal.embodiments.robocasa.rubric_reward import RoboCasaRubricRewardModel
from rehearsal.rewards.adapters import HfChatAdapter
from rehearsal.rewards.rubric import RubricGeneration
from rehearsal.rewards.rubric_spec import (
    best_reward,
    load_protocol,
    parse_response,
    render_messages,
)
from rehearsal.services.reward import RewardService
from rehearsal.services.world_model import WorldModelStep

PROTOCOL = load_protocol(protocol_path("robocasa", "rubric"))

# The judge processor's resize bounds and patch size.
VISION = SimpleNamespace(
    size=SimpleNamespace(shortest_edge=4096, longest_edge=524288), patch_size=16
)


def make_judge(rubrics=None):
    judge = RoboCasaRubricRewardModel.__new__(RoboCasaRubricRewardModel)
    torch.nn.Module.__init__(judge)
    judge.protocol = PROTOCOL
    judge.image_spec, judge.prompt_spec = PROTOCOL.images, PROTOCOL.prompt
    judge.adapter = HfChatAdapter.__new__(HfChatAdapter)
    judge.adapter.images = PROTOCOL.images
    judge.rubrics = rubrics or {}
    judge.soft_weight = 0.5
    judge.best_rewards = None
    judge.inference_micro_batch_size = 1
    return judge


def parse_answer(suffix, value, weight):
    return parse_response(PROTOCOL, suffix, value, weight)


def _suffix():
    return (
        "H01\nView: O0 to O39.\nNote: Progress.\nPair: 1/1\n\n"
        "S01\nView: Not seen.\nNote: Skip.\nPair: 0/null\n"
        "</notes>\n"
        + json.dumps(
            {
                "criterion_order": ["H01", "S01"],
                "activation_mask": [1, 0],
                "score_vector": [1, None],
            }
        )
    )


def _complete():
    return [{IMAGES: observation(i)[IMAGES]} for i in range(PROTOCOL.window_length)]


def test_composite_has_exact_rgb_view_order_and_no_resize():
    colors = {"left": (255, 0, 0), "right": (0, 255, 0), "wrist": (0, 0, 255)}
    views = {
        name: torch.tensor(color, dtype=torch.uint8).expand(256, 256, 3)
        for name, color in colors.items()
    }
    (output,) = make_judge().prompt_images({IMAGES: views})
    assert output.size == (768, 256)
    for i, color in enumerate(colors.values()):
        assert output.getpixel((i * 256 + 100, 100)) == color


def test_request_whitelists_labels_and_preserves_subtask_goal():
    value = rubric()
    value["gold_score"] = "MUST_NOT_APPEAR"
    images = [[Image.new("RGB", (768, 256))] for _ in range(40)]
    messages = render_messages(
        PROTOCOL,
        instruction="original instruction",
        rubric=value,
        images=images,
        goal="open the left cabinet",
    )
    content = messages[1]["content"]
    text = "".join(item.get("text", "") for item in content)
    task, subtask, payload, *_ = text.splitlines()
    assert task == "original instruction"
    assert json.loads(subtask)["goal"] == "open the left cabinet"
    assert list(json.loads(payload)) == ["items"]
    assert json.loads(payload)["items"][0]["goal"] == "open the left cabinet"
    assert sum(item["type"] == "image" for item in content) == 40
    assert "MUST_NOT_APPEAR" not in text
    assert '"goal":"open the left cabinet"' in text
    assert "Frame 39: " in text
    assert "Frame 40" not in text
    # The window's goal fills a copy; the rubric's goals stay null.
    assert value["subtask"]["goal"] is None and value["items"][0]["goal"] is None


def test_the_loader_validates_every_rubric(tmp_path):
    value = rubric()
    path = write_rubrics(tmp_path / "rubrics.json", [value])
    prompt_fields = (
        "subtask",
        "items",
        "object_roles",
        "hard_criteria",
        "soft_criteria",
        "criterion_order",
    )
    assert load_robocasa_rubrics(path) == {
        RUBRIC_ID: {name: value[name] for name in prompt_fields}
    }
    value["items"][1]["score_anchors"]["2"] = "bad"
    write_rubrics(tmp_path / "rubrics.json", [value])
    with pytest.raises(ValueError, match="nonbinary"):
        load_robocasa_rubrics(path)


def test_parser_excludes_inactive_items_and_checks_compact_decisions():
    result = parse_answer(_suffix(), rubric(), 0.5)
    assert result["score_vector"] == [1, None]
    assert result["weighted_reward"] == 1
    for suffix in (
        _suffix().replace("1/1", "1/0"),
        _suffix().replace('"score_vector": [1, null]', '"score_vector": [1, 0]'),
        _suffix().replace("</notes>", ""),
        _suffix().replace("0/null", "0/2"),
    ):
        with pytest.raises(ValueError):
            parse_answer(suffix, rubric(), 0.5)


@pytest.mark.parametrize(
    "suffix",
    [
        _suffix().replace("\n\n", "\n"),
        _suffix().replace("\n", " \r\n\r\n  "),
        _suffix().replace("O0 to O39.", "O0 to\nO39."),
        _suffix().replace("Note: Progress.", "Note: Progress\nin this window."),
    ],
)
def test_explanation_whitespace_does_not_change_scores_or_raw_response(suffix):
    result = parse_answer(suffix, rubric(), 0.5)
    assert result["criterion_order"] == ["H01", "S01"]
    assert result["activation_mask"] == [1, 0]
    assert result["score_vector"] == [1, None]
    assert result["weighted_reward"] == 1
    assert result["raw_response"] == suffix
    assert result["fallback_applied"] is False


def test_explicit_inactive_reason_may_omit_redundant_decision():
    suffix = _suffix().replace("\nPair: 0/null", "")
    result = parse_answer(suffix, rubric(), 0.5)
    assert result["activation_mask"] == [1, 0]
    assert result["score_vector"] == [1, None]
    assert result["weighted_reward"] == 1
    assert result["explanation_omitted_inactive_decisions"] == ["S01"]
    assert result["raw_response"] == suffix
    assert result["fallback_applied"] is False
    assert (
        parse_answer(_suffix(), rubric(), 0.5)["explanation_omitted_inactive_decisions"]
        == []
    )


def test_h02_response_with_middle_inactive_decision_omitted():
    value = rubric()
    value["subtask"]["id"] = value["items"][0]["id"] = "H02"
    value["hard_criteria"][0]["criterion_id"] = "H02"
    value["items"].append({**value["items"][1], "id": "S02"})
    value["soft_criteria"].append({"criterion_id": "S02"})
    value["criterion_order"] = ["H02", "S01", "S02"]
    suffix = (
        "H02\nView: The block is visible.\n"
        "Note: The block stays in place.\n"
        "Pair: 1/0\n\n"
        "S01\nView: No contact is visible.\n"
        "Note: Skip.\n\n"
        "S02\nView: The block is on the shelf.\n"
        "Note: The block stays upright.\n"
        "Pair: 1/1\n</notes>\n\n"
        '{"criterion_order":["H02","S01","S02"],"activation_mask":[1,0,1],"score_vector":[0,null,1]}'
    )
    result = parse_answer(suffix, value, 0.5)
    assert result["criterion_order"] == ["H02", "S01", "S02"]
    assert result["score_vector"] == [0, None, 1]
    assert result["weighted_reward"] == 0.5
    assert result["explanation_omitted_inactive_decisions"] == ["S01"]
    assert result["fallback_applied"] is False
    assert result["raw_response"] == suffix


def test_active_criterion_may_omit_decision_that_restates_the_json():
    suffix = _suffix().replace("\nPair: 1/1", "")
    result = parse_answer(suffix, rubric(), 0.5)
    assert result["activation_mask"] == [1, 0]
    assert result["score_vector"] == [1, None]
    assert result["weighted_reward"] == 1
    assert result["explanation_omitted_active_decisions"] == ["H01"]
    assert result["explanation_omitted_inactive_decisions"] == []
    assert result["fallback_applied"] is False
    assert (
        parse_answer(_suffix(), rubric(), 0.5)["explanation_omitted_active_decisions"]
        == []
    )


def _soft_suffix(score: int) -> str:
    """:func:`_suffix` with S01 active at ``score``."""
    return (
        _suffix()
        .replace(
            "S01\nView: Not seen.\nNote: Skip.\nPair: 0/null",
            f"S01\nView: Seen.\nNote: Done.\nPair: 1/{score}",
        )
        .replace('"activation_mask": [1, 0]', '"activation_mask": [1, 1]')
        .replace('"score_vector": [1, null]', f'"score_vector": [1, {score}]')
    )


def test_weighted_reward_is_split_into_hard_and_soft_parts():
    result = parse_answer(_soft_suffix(1), rubric(), 0.2)
    assert result["hard_reward"] == 1.0
    assert result["soft_reward"] == pytest.approx(0.2)
    assert result["weighted_reward"] == pytest.approx(
        result["hard_reward"] + result["soft_reward"]
    )
    inactive = parse_answer(_suffix(), rubric(), 0.2)
    assert (inactive["hard_reward"], inactive["soft_reward"]) == (1.0, 0.0)


def test_full_marks_need_every_criterion_active_at_one():
    assert parse_answer(_soft_suffix(1), rubric(), 0.2)["full_marks"] is True
    # The inactive S01 can still add 0.2: not the rubric's highest reward.
    assert parse_answer(_suffix(), rubric(), 0.2)["full_marks"] is False
    assert parse_answer(_soft_suffix(0), rubric(), 0.2)["full_marks"] is False


def test_each_branch_reports_full_marks_and_open_windows_none():
    judge = make_judge({RUBRIC_ID: rubric()})
    judge.processor = judge.adapter.processor = SimpleNamespace(
        apply_chat_template=lambda messages, **kwargs: (
            PROTOCOL.prompt.generation_prompt
        ),
        image_processor=VISION,
    )
    replies = iter([_soft_suffix(1), _soft_suffix(0)])
    judge._generate_batch = lambda messages: [
        RubricGeneration(next(replies), 80, False) for _ in messages
    ]
    output = judge.score(
        RewardModelRequest(
            embodiment="robocasa",
            observations={},
            next_observations=[],
            actions=executed_rows().unsqueeze(0).repeat(3, 1, 1),
            task_descriptions=["instruction"] * 3,
            metadata={
                "rubric_windows": [_complete(), _complete(), None],
                "rubric_selections": [{"key": RUBRIC_ID, "goal": "open the cabinet"}]
                * 3,
            },
        )
    )
    assert output.aux[FULL_MARKS] == [True, False, None]
    assert output.metrics["scored_frame_count"] == 2 * PROTOCOL.window_length


def test_a_normalized_reward_is_the_reward_over_full_marks():
    # H01 and S01, both scored 0/1: full marks are 1 + 0.2.
    assert best_reward(PROTOCOL, rubric(), 0.2) == pytest.approx(1.2)
    judge = make_judge({RUBRIC_ID: rubric()})
    judge.soft_weight = 0.2
    judge.processor = judge.adapter.processor = SimpleNamespace(
        apply_chat_template=lambda messages, **kwargs: (
            PROTOCOL.prompt.generation_prompt
        ),
        image_processor=VISION,
    )

    def score(normalized):
        judge.best_rewards = {RUBRIC_ID: 1.2} if normalized else None
        replies = iter([_soft_suffix(1), _suffix()])
        judge._generate_batch = lambda messages: [
            RubricGeneration(next(replies), 80, False) for _ in messages
        ]
        return judge.score(
            RewardModelRequest(
                embodiment="robocasa",
                observations={},
                next_observations=[],
                actions=executed_rows().unsqueeze(0).repeat(2, 1, 1),
                task_descriptions=["instruction"] * 2,
                metadata={
                    "rubric_windows": [_complete(), _complete()],
                    "rubric_selections": [
                        {"key": RUBRIC_ID, "goal": "open the cabinet"}
                    ]
                    * 2,
                },
            )
        ).rewards[:, -1]

    torch.testing.assert_close(score(False), torch.tensor([1.2, 1.0]))
    torch.testing.assert_close(score(True), torch.tensor([1.0, 1.0 / 1.2]))


def test_multi_item_response_without_active_decision_scores_its_json():
    value = rubric()
    value["items"].append({**value["items"][1], "id": "S02"})
    value["soft_criteria"].append({"criterion_id": "S02"})
    value["criterion_order"] = ["H01", "S01", "S02"]
    suffix = (
        "H01\nView: The cabinet is visible.\n"
        "Note: The door opens.\n"
        "S01\nView: No contact is visible.\n"
        "Note: Skip.\n"
        "S02\nView: No other object is visible.\n"
        "Note: Skip.\n"
        "</notes>\n\n"
        '{"criterion_order":["H01","S01","S02"],"activation_mask":[1,0,0],"score_vector":[1,null,null]}'
    )
    result = parse_answer(suffix, value, 0.5)
    assert result["score_vector"] == [1, None, None]
    assert result["weighted_reward"] == 1
    assert result["explanation_omitted_active_decisions"] == ["H01"]
    assert result["explanation_omitted_inactive_decisions"] == ["S01", "S02"]
    assert result["raw_response"] == suffix


@pytest.mark.parametrize(
    "suffix",
    [
        # An active criterion without its Decision still needs a score reason.
        _suffix().replace("\nPair: 1/1", "").replace("Note: Progress.", "Note: Skip."),
        _suffix()
        .replace("\nPair: 0/null", "")
        .replace("Note: Skip.", "Note: Not seen."),
        _suffix()
        .replace("\nPair: 0/null", "")
        .replace('"activation_mask": [1, 0]', '"activation_mask": [1, 1]')
        .replace('"score_vector": [1, null]', '"score_vector": [1, 0]'),
        _suffix().replace("\nPair: 0/null", "\nPair: invalid"),
        _suffix().replace(
            "Pair: 0/null",
            "Pair: 0/null\nPair: 0/null",
        ),
    ],
)
def test_omitted_decision_cannot_override_vectors_or_invalid_reason(suffix):
    with pytest.raises(ValueError):
        parse_answer(suffix, rubric(), 0.5)


@pytest.mark.parametrize(
    "suffix",
    [
        _suffix().replace("Note: Progress.", "Note: Progress.\nNote: Other."),
        _suffix().replace("Pair: 1/1", "Pair: 1/2"),
        _suffix().replace("Pair: 1/1", "Pair: 0/null"),
        _suffix().replace("\n\nS01\n", "\n\nS99\n"),
        _suffix().replace("View: Not seen.", "View: \n\n"),
        _suffix().replace("\n</notes>", "\nUnexpected trailing content\n</notes>"),
    ],
)
def test_explanation_layout_tolerance_does_not_salvage_invalid_content(suffix):
    with pytest.raises(ValueError):
        parse_answer(suffix, rubric(), 0.5)


def test_rubrics_load_by_id_and_by_task(tmp_path):
    variant = "WashFruitColander/PickPlaceCounterToSink/place#colander_to_sink"
    values = [rubric(), rubric("ArrangeTea/OpenCabinet/execute"), rubric(variant)]
    path = write_rubrics(tmp_path / "rubrics.json", values)
    assert list(load_robocasa_rubrics(path)) == [v["rubric_id"] for v in values]
    assert list(load_robocasa_rubrics(path, ["ArrangeTea"])) == [
        "ArrangeTea/OpenCabinet/execute"
    ]
    # Every rubric is checked, whichever tasks are selected.
    values[1]["subtask"]["id"] = "OpenCabinet/pick"
    write_rubrics(tmp_path / "rubrics.json", values)
    with pytest.raises(ValueError, match="names another step"):
        load_robocasa_rubrics(path, ["ArrangeBreadBasket"])
    (tmp_path / "rubrics.json").write_text(json.dumps({RUBRIC_ID: values[0]}))
    with pytest.raises(ValueError, match="robocasa_rubric_set"):
        load_robocasa_rubrics(path)


@pytest.mark.parametrize("awake", [True, False])
def test_only_the_anchor_and_39_predicted_images_reach_the_judge(awake):
    judge = make_judge({RUBRIC_ID: rubric()})
    judge.adapter.fit_images = lambda images: images
    judge.executor = SimpleNamespace(consume_timing=lambda: {})
    chats = []

    def generate(messages):
        chats.extend(messages)
        return [RubricGeneration(_suffix(), 80, False) for _ in messages]

    def frame(i, with_state):
        views = {
            key: torch.full((1, 2, 2, 3), i, dtype=torch.uint8)
            for key in PROTOCOL.cameras
        }
        views["unused"] = torch.zeros(1, 2, 2, 3, dtype=torch.uint8)
        obs = {IMAGES: views}
        if with_state:
            obs["states"] = torch.full((1, 16), float("nan"))
        return obs

    judge._generate_batch = generate
    service = RewardService(judge, max_batch=1, max_delay_s=0)
    service.awake = awake

    async def run(with_state):
        selection = {"key": RUBRIC_ID, "goal": "open the cabinet"}
        context = WorldModelContext(
            task_description="instruction",
            metadata={SUBTASK: selection, "embodiment": "robocasa"},
        )
        futures = []
        for chunk in range(2):
            context.metadata[ROLLOUT_CHUNK_INDEX] = chunk
            step = WorldModelStep(
                observations=[
                    frame(i, with_state) for i in range(20 * chunk + 1, 20 * chunk + 21)
                ],
                next_context=context.with_metadata(dict(context.metadata)),
            )
            future = await service.request(
                observation=frame(20 * chunk, with_state),
                policy_actions=executed_rows(gripper=1.0 if with_state else -1.0),
                step=step,
                context=context,
            )
            futures.append(future)
            context = step.next_context
            if chunk == 0:
                pending = context.metadata[REWARD_STATE]
                assert len(pending) == 21
                for obs in pending:
                    assert set(obs) == {IMAGES}
                    assert tuple(obs[IMAGES]) == PROTOCOL.cameras
        assert REWARD_STATE not in context.metadata
        if not awake:
            await service.flush()
        first, last = await asyncio.gather(*futures)
        assert first.pending and not last.pending
        assert last.valid and last.rewards[-1] == 1

    async def main():
        await run(with_state=False)
        await run(with_state=True)

    try:
        asyncio.run(main())
    finally:
        service.close()
    assert len(chats) == 2
    assert chats[0] == chats[1]
    content = chats[0][1]["content"]
    pictures = [item["image"] for item in content if item["type"] == "image"]
    assert [image.getpixel((0, 0))[0] for image in pictures] == list(range(40))


def test_an_invalid_answer_is_ignored_with_its_text_kept(caplog):
    """An answer outside the protocol, or cut at the token limit, scores no
    reward and marks its branch invalid instead of failing the run."""
    judge = make_judge({RUBRIC_ID: rubric()})
    judge.processor = judge.adapter.processor = SimpleNamespace(
        apply_chat_template=lambda messages, **kwargs: (
            PROTOCOL.prompt.generation_prompt
        ),
        image_processor=VISION,
    )
    answers = [
        RubricGeneration(_suffix(), 80, False),
        RubricGeneration("H01\nView: twice\nView: twice", 9, False),
        RubricGeneration(_suffix(), 2048, True),
    ]
    replies = iter(answers)
    judge._generate_batch = lambda messages: [next(replies) for _ in messages]
    request = RewardModelRequest(
        embodiment="robocasa",
        observations={},
        next_observations=[],
        actions=executed_rows().unsqueeze(0).repeat(3, 1, 1),
        task_descriptions=["instruction"] * 3,
        metadata={
            "rubric_windows": [_complete(), _complete(), _complete()],
            "rubric_selections": [{"key": RUBRIC_ID, "goal": "open the cabinet"}] * 3,
        },
    )
    with caplog.at_level("WARNING"):
        output = judge.score(request)
    assert output.valid.tolist() == [True, False, False]
    assert output.rewards[0, -1] == 1
    assert output.rewards[1:].abs().sum() == 0
    assert output.metrics["rubric_invalid_window_count"] == 2
    assert output.metrics["scored_frame_count"] == 3 * PROTOCOL.window_length
    results = output.aux["rubric_results"]
    assert [result["parsing_status"] for result in results[1:]] == [
        "invalid_output"
    ] * 2
    assert results[1]["generated_response"] == answers[1].response
    assert "token limit" in results[2]["error"]
    assert "View: twice" in caplog.text
    # An invalid answer scored nothing, so it reports no full marks either way.
    assert output.aux[FULL_MARKS] == [False, None, None]
