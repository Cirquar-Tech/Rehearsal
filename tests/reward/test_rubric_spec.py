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

"""Rubric protocol files: prompts, answer formats and aggregation, on CPU."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
import yaml
from _fakes.recipe import compose_case
from _fakes.reward_protocols import protocol_path

from rehearsal.embodiments import get_embodiment
from rehearsal.rewards import reward_spec
from rehearsal.rewards.rubric_files import check_window_rollout
from rehearsal.rewards.rubric_spec import (
    answer_schema,
    load_protocol,
    parse_response,
    render_messages,
)

BASE = {
    "type": "rubric",
    "prompt": {
        "system": "Judge {window_length} observations.",
        "user": "Task: {instruction}\nRubric: {rubric}\n{answer_schema}\n",
        "observation_prefix": "O{index}: ",
        "observation_suffix": "\n",
        "rubric_fields": ["hard_criteria", "soft_criteria"],
        "generation_prompt": "<|im_start|>assistant\n",
    },
    "images": {"cameras": ["head"], "layout": "side_by_side"},
    "window": {"observations": 2},
    "answer": {
        "kinds": {"hard": [0, 1], "soft": [0, 1, 2]},
        "format": "vectors",
        "reasoning": {"style": "none"},
        "require_active_linked_hard": True,
    },
    "aggregation": {
        "method": "weighted_sum",
        "weights": {"hard": 1.0, "soft": "soft_weight"},
    },
}


def merge(base, update):
    result = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        elif value is None:
            result.pop(key, None)
        else:
            result[key] = value
    return result


@pytest.fixture
def protocol(tmp_path):
    def make(**update):
        path = tmp_path / f"protocol{len(list(tmp_path.iterdir()))}.yaml"
        path.write_text(yaml.safe_dump(merge(BASE, update)))
        return load_protocol(str(path))

    return make


@pytest.fixture
def rubric():
    return {
        "task_name": "test_task",
        "canonical_instruction": {"canonical_instruction": "Move the object."},
        "representative_outcome": "SECRET_OUTCOME",
        "hard_criteria": [
            {
                "criterion_id": "S_hard",
                "kind": "hard",
                "name": "Progress",
                "pass_anchor": "Visible progress",
                "fail_anchor": "Visible failure",
            },
            {"criterion_id": "hard2", "name": "Place"},
        ],
        "soft_criteria": [
            {
                "criterion_id": "H_soft",
                "linked_hard_criterion_ids": ["S_hard"],
                "score_0_anchor": "Poor",
                "score_2_anchor": "Good",
            },
        ],
        "criterion_order": ["S_hard", "hard2", "H_soft"],
    }


def _target(mask=None, scores=None):
    return {
        "criterion_order": ["S_hard", "hard2", "H_soft"],
        "activation_mask": [1, 0, 1] if mask is None else mask,
        "score_vector": [1, None, 2] if scores is None else scores,
    }


def test_weighted_sum_uses_membership_and_skips_inactive(protocol, rubric):
    spec = protocol()
    parse = lambda target, weight=0.5: parse_response(  # noqa: E731
        spec, json.dumps(target), rubric, weight
    )
    assert parse(_target())["weighted_reward"] == 2.0
    assert parse(_target(), 0.25)["weighted_reward"] == 1.5
    assert parse(_target(), 0)["weighted_reward"] == 1.0
    assert parse(_target([1, 1, 1], [0, 1, 1]))["weighted_reward"] == 1.5
    inactive = parse(_target([0, 0, 0], [None, None, None]))
    assert inactive["weighted_reward"] == 0
    assert inactive["score_vector"] == [None, None, None]
    result = parse(_target(), 0.25)
    assert (result["hard_reward"], result["soft_reward"]) == (1.0, 0.5)


def test_full_marks_are_every_criterion_active_at_its_best_anchor(protocol, rubric):
    anchors = {"0": "no", "1": "yes"}
    rubric["items"] = [
        {"id": key, "score_anchors": anchors} for key in rubric["criterion_order"]
    ]
    spec = protocol()
    marks = lambda mask, scores: parse_response(  # noqa: E731
        spec, json.dumps(_target(mask, scores)), rubric, 0.5
    )["full_marks"]
    assert marks([1, 1, 1], [1, 1, 1]) is True
    assert marks([1, 1, 1], [1, 0, 1]) is False
    # An inactive criterion is not at its best, even when the others are.
    assert marks([1, 0, 1], [1, None, 1]) is False
    # The protocol accepts SOFT 2, above this rubric's anchors.
    assert marks([1, 1, 1], [1, 1, 2]) is False
    del rubric["items"]
    assert marks([1, 1, 1], [1, 1, 1]) is False


def test_weighted_sum_rejects_float_overflow(protocol, rubric):
    with pytest.raises(ValueError, match="must be finite"):
        parse_response(protocol(), json.dumps(_target()), rubric, 1e308)


@pytest.mark.parametrize("weight", [-1, float("nan"), float("inf"), True, "0.5"])
def test_invalid_weight_rejected(protocol, rubric, weight):
    with pytest.raises(ValueError, match="soft_weight"):
        parse_response(protocol(), json.dumps(_target()), rubric, weight)


@pytest.mark.parametrize(
    "target",
    [
        _target([True, 0, 1]),
        _target([1, 0]),
        _target(scores=[2, None, 2]),
        _target(scores=[1, 0, 2]),
        _target(scores=[1, None, 3]),
        _target(scores=[1.0, None, 2]),
        _target(scores=[True, None, 2]),
        _target(scores=[None, None, 2]),
        {**_target(), "criterion_order": ["hard2", "S_hard", "H_soft"]},
        {**_target(), "explanation": "unexpected"},
    ],
)
@pytest.mark.parametrize("linked", [True, False])
def test_malformed_or_inconsistent_vectors_fail(protocol, rubric, target, linked):
    spec = protocol(answer={"require_active_linked_hard": linked})
    with pytest.raises(ValueError):
        parse_response(spec, json.dumps(target), rubric, 0.5)


def test_linked_hard_policy_is_the_protocols(protocol, rubric):
    target = _target([0, 1, 1], [None, 1, 2])
    with pytest.raises(ValueError, match="linked HARD"):
        parse_response(protocol(), json.dumps(target), rubric, 0.5)
    spec = protocol(answer={"require_active_linked_hard": False})
    assert parse_response(spec, json.dumps(target), rubric, 0.5)["weighted_reward"] == 2


@pytest.mark.parametrize(
    "response",
    [
        "",
        "```json\n{}\n```",
        "<think>reasoning</think>{}",
        "{}{}",
        '{"criterion_order":[],"criterion_order":[]}',
        '{"value":NaN}',
        "[]",
    ],
)
def test_strict_json_never_repairs_or_silently_defaults(protocol, rubric, response):
    with pytest.raises(ValueError):
        parse_response(protocol(), response, rubric, 0.5)


def test_items_rows_rebuild_the_vectors(protocol, rubric):
    spec = protocol(answer={"format": "items", "item_fields": ["reason"]})
    rows = [
        {"criterion_id": "S_hard", "active": 1, "score": 1, "reason": "moved"},
        {"criterion_id": "hard2", "active": 0, "score": None, "reason": "unseen"},
        {"criterion_id": "H_soft", "active": 1, "score": 2, "reason": "smooth"},
    ]
    result = parse_response(spec, json.dumps({"criteria": rows}), rubric, 0.5)
    assert result["activation_mask"] == [1, 0, 1]
    assert result["score_vector"] == [1, None, 2]
    assert result["weighted_reward"] == 2.0
    assert result["criteria"] == rows
    for broken in (
        rows[::-1],
        rows[:2],
        [{**rows[0], "extra": 1}, *rows[1:]],
        [{k: v for k, v in rows[0].items() if k != "reason"}, *rows[1:]],
        [{**rows[0], "score": None}, *rows[1:]],
    ):
        with pytest.raises(ValueError):
            parse_response(spec, json.dumps({"criteria": broken}), rubric, 0.5)


def test_normalized_mean_is_bounded_by_one(protocol, rubric):
    spec = protocol(aggregation={"method": "normalized_mean"})
    parse = lambda target: parse_response(  # noqa: E731
        spec, json.dumps(target), rubric, 0.5
    )
    assert parse(_target([1, 1, 1], [1, 1, 2]))["weighted_reward"] == 1.0
    # Hard mean 1/2 (weight 1), soft mean 1/2 (weight 0.5).
    result = parse(_target([1, 1, 1], [1, 0, 1]))
    assert result["weighted_reward"] == pytest.approx(0.5)
    assert result["hard_reward"] == pytest.approx(1 / 3)
    assert parse(_target([1, 0, 0], [1, None, None]))["weighted_reward"] == 1.0
    assert parse(_target([0, 0, 0], [None] * 3))["weighted_reward"] == 0.0


def test_weighted_mean_uses_each_criterions_weight_and_pitfalls(protocol, rubric):
    spec = protocol(
        answer={"require_active_linked_hard": False},
        aggregation={"method": "weighted_mean", "weights": None},
    )
    with pytest.raises(ValueError, match="finite weight"):
        parse_response(spec, json.dumps(_target()), rubric, 0.5)
    rubric["hard_criteria"][0]["weight"] = 3
    rubric["hard_criteria"][1]["weight"] = 1
    # A pitfall: satisfied (score 2) it lowers the reward.
    rubric["soft_criteria"][0]["weight"] = -1
    parse = lambda target: parse_response(  # noqa: E731
        spec, json.dumps(target), rubric, 0.5
    )["weighted_reward"]
    assert parse(_target([1, 1, 1], [1, 1, 0])) == 1.0
    assert parse(_target([1, 1, 1], [1, 0, 0])) == 0.75
    assert parse(_target([1, 1, 1], [1, 1, 2])) == 0.75
    assert parse(_target([1, 0, 1], [1, None, 1])) == pytest.approx(0.5 / 3 * 5)
    assert parse(_target([0, 0, 1], [None, None, 2])) == 0.0


def test_rating_answer_is_rescaled(protocol, rubric):
    spec = protocol(
        answer={"format": "rating", "rating": {"min": 1, "max": 10}},
        aggregation={"method": "rating", "weights": None},
    )
    result = parse_response(spec, '{"rating": 10}', rubric, 0.5)
    assert result["weighted_reward"] == 1.0 and result["rating"] == 10
    assert result["full_marks"] is True
    lowest = parse_response(spec, '{"rating": 1}', rubric, 0.5)
    assert lowest["weighted_reward"] == 0 and lowest["full_marks"] is False
    for response in ('{"rating": 11}', '{"rating": 2.5}', '{"rating": 3, "x": 1}'):
        with pytest.raises(ValueError):
            parse_response(spec, response, rubric, 0.5)
    with pytest.raises(ValueError, match="rating"):
        protocol(
            answer={"format": "rating", "rating": {"min": 1, "max": 10}},
            aggregation={"weights": None},
        )


def test_free_reasoning_needs_one_block_before_the_json(protocol, rubric):
    spec = protocol(
        prompt={"generation_prompt": "<|im_start|>assistant\n<think>\n"},
        answer={"prefix": "<think>\n", "reasoning": {"style": "free"}},
    )
    answer = "Anything at all.\n</think>\n" + json.dumps(_target())
    result = parse_response(spec, answer, rubric, 0.5)
    assert result["reasoning_content"] == "Anything at all."
    assert result["raw_response"] == answer
    for broken in (json.dumps(_target()), answer + "</think>"):
        with pytest.raises(ValueError, match="reasoning block"):
            parse_response(spec, broken, rubric, 0.5)


def test_criterion_blocks_follow_the_protocols_labels(protocol, rubric):
    spec = protocol(
        prompt={"generation_prompt": "<|im_start|>assistant\n<reasoning>"},
        answer={
            "prefix": "<reasoning>",
            "reasoning": {
                "style": "criterion_blocks",
                "open": "<reasoning>",
                "close": "</reasoning>",
                "fields": ["Evidence"],
                "decision": "Verdict {active}/{score}",
            },
        },
    )
    blocks = (
        "\nS_hard\nEvidence: moved.\nVerdict 1/1\n\n"
        "hard2\nEvidence: unseen.\nVerdict 0/null\n\n"
        "H_soft\nEvidence: smooth.\nVerdict 1/2\n</reasoning>"
    )
    result = parse_response(spec, blocks + json.dumps(_target()), rubric, 0.5)
    assert result["weighted_reward"] == 2.0
    with pytest.raises(ValueError, match="disagree"):
        parse_response(
            spec,
            blocks.replace("Verdict 1/2", "Verdict 1/1") + json.dumps(_target()),
            rubric,
            0.5,
        )
    with pytest.raises(ValueError, match="format mismatch"):
        parse_response(
            spec,
            blocks.replace("\nVerdict 0/null", "") + json.dumps(_target()),
            rubric,
            0.5,
        )


def test_messages_fill_every_field_and_the_generated_answer_schema(protocol, rubric):
    spec = protocol()
    messages = render_messages(
        spec, instruction="Move it.", rubric=rubric, images=[["a"], ["b"]]
    )
    assert messages[0] == {"role": "system", "content": "Judge 2 observations."}
    content = messages[1]["content"]
    assert [part.get("image") for part in content if part["type"] == "image"] == [
        "a",
        "b",
    ]
    text = content[0]["text"]
    assert "SECRET_OUTCOME" not in text
    assert answer_schema(spec, rubric) in text
    assert '"criterion_order":["S_hard","hard2","H_soft"]' in text
    assert "hard 0 or 1; soft 0 or 1 or 2" in text
    assert [part["text"] for part in content[1:] if part["type"] == "text"] == [
        "O0: ",
        "\n",
        "O1: ",
        "\n",
    ]
    with pytest.raises(ValueError, match="observations"):
        render_messages(spec, instruction="Move it.", rubric=rubric, images=[["a"]])


def test_subtask_fields_are_the_rubrics_subtask_with_the_windows_goal(protocol, rubric):
    spec = protocol(prompt={"user": "{instruction} {subtask} {goal} {rubric}"})
    rubric["subtask"] = {"id": "H01", "goal": "open it"}
    messages = render_messages(
        spec,
        instruction="x",
        rubric=rubric,
        images=[["a"], ["b"]],
        goal="open the left door",
    )
    assert messages[1]["content"][0]["text"].startswith(
        'x {"id":"H01","goal":"open the left door"} open the left door'
    )
    assert rubric["subtask"]["goal"] == "open it"


def test_separate_layout_puts_every_camera_after_its_prefix(protocol, rubric):
    spec = protocol(images={"cameras": ["head", "wrist"], "layout": "separate"})
    assert spec.images_per_prompt == 4
    content = render_messages(
        spec, instruction="x", rubric=rubric, images=[["h0", "w0"], ["h1", "w1"]]
    )[1]["content"]
    assert [part.get("image", part.get("text")) for part in content[1:]] == [
        "O0: ",
        "h0",
        "w0",
        "\n",
        "O1: ",
        "h1",
        "w1",
        "\n",
    ]


@pytest.mark.parametrize(
    "update,match",
    [
        ({"images": {"layout": "grid"}}, "layout"),
        ({"answer": {"format": "prose"}}, "format"),
        ({"answer": {"reasoning": {"style": "verbose"}}}, "style"),
        ({"aggregation": {"method": "max"}}, "method"),
        ({"aggregation": {"weights": {"soft": None}}}, "every criterion kind"),
    ],
)
def test_protocol_choices_are_checked(protocol, update, match):
    with pytest.raises(ValueError, match=match):
        protocol(**update)


def test_bundled_protocols_load_by_name():
    assert load_protocol("robodojo_toy").window_length == 40
    with pytest.raises(ValueError, match="robodojo_toy"):
        load_protocol("missing_protocol")


@pytest.mark.parametrize(
    "name", ["robocasa", "robodojo", "realworld", "bajie", "unitree"]
)
def test_rubric_only_requires_protocol_cameras(name):
    reward = SimpleNamespace(type="rubric", protocol=protocol_path(name, "rubric"))
    spec = reward_spec(SimpleNamespace(reward_model=reward))
    assert spec.cameras == load_protocol(reward.protocol).cameras
    assert not spec.needs_native_states


@pytest.mark.parametrize("chunks", [1, 3])
def test_rubric_rejects_a_branch_shorter_or_longer_than_the_window(chunks):
    cfg = compose_case(
        "unitree",
        "grpo",
        overrides=[f"env.train.max_imagined_chunks_per_episode={chunks}"],
    )
    with pytest.raises(ValueError, match="max_imagined_chunks_per_episode"):
        get_embodiment("unitree").validate_rubric_reward(cfg)


@pytest.mark.parametrize("chunks, length", [(2, 20), (4, 10)])
def test_rubric_accepts_any_whole_chunks_covering_one_window(chunks, length):
    cfg = compose_case("unitree", "grpo")
    cfg.env.train.max_imagined_chunks_per_episode = chunks
    cfg.world_model.target_length = length
    check_window_rollout(cfg, load_protocol(cfg.reward_model.protocol), "Unitree G1-D")


def test_sensor_placeholders_are_rejected_when_loading_the_protocol(protocol):
    with pytest.raises(ValueError, match="gripper_record"):
        protocol(prompt={"user": "{instruction} {gripper_record}"})
