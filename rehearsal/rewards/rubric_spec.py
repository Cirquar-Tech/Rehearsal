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

"""Rubric protocol files: how one rubric reward model is prompted and read.

A rubric reward model is trained on one prompt and one answer format. Its
protocol file (``reward_model.protocol``, ``type: rubric``) states both, so
another reward model needs another file, not new code. ``prompt`` and
``images`` are shared with every protocol (:mod:`rehearsal.rewards.protocol`):

- ``prompt``: system and user templates, the text around each observation's
  images, the rubric fields shown, and the chat-template arguments.
- ``images``: the cameras of each observation, how they are laid out and how
  they were prepared in training.
- ``window``: how many consecutive observations one prompt judges.
- ``answer``: criterion kinds and their scores, the final JSON format and the
  format of the reasoning before it.
- ``aggregation``: how the parsed scores become one reward.

The model labels criteria (or gives one overall rating); the reward is always
computed here. Answers are parsed strictly: a malformed answer raises and never
becomes a reward.
"""

from __future__ import annotations

import copy
import json
import math
import re
import string
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from rehearsal.rewards.protocol import ImageSpec, PromptSpec, read_protocol
from rehearsal.rewards.rubric_protocol import (
    TARGET_KEYS,
    criterion_kinds,
    strict_json,
    validate_soft_weight,
)

#: Template fields every window provides.
WINDOW_FIELDS = (
    "instruction",
    "rubric",
    "window_length",
    "last_index",
    "answer_schema",
    "subtask",
    "goal",
)
CHOICES = {
    "answer.format": ("vectors", "items", "rating"),
    "answer.reasoning.style": ("none", "free", "criterion_blocks"),
    # weighted_sum / normalized_mean weigh criterion kinds, weighted_mean each
    # criterion by its rubric ``weight``, rating rescales one overall rating.
    "aggregation.method": (
        "weighted_sum",
        "normalized_mean",
        "weighted_mean",
        "rating",
    ),
}
#: A kind weight that takes ``reward_model.soft_weight``.
SOFT_WEIGHT = "soft_weight"


def template_fields(template: str) -> set[str]:
    """The field names a str.format template uses."""
    return {
        re.split(r"[.\[]", name, maxsplit=1)[0]
        for _, name, _, _ in string.Formatter().parse(template)
        if name is not None
    }


@dataclass(frozen=True)
class Reasoning:
    style: str = "none"
    open: str = "<think>"
    close: str = "</think>"
    #: criterion_blocks: the labelled lines of each block, then the decision.
    fields: tuple[str, ...] = ()
    decision: str | None = None
    decision_optional: bool = False
    not_applicable: dict = field(default_factory=dict)  # {"field", "text"}


@dataclass(frozen=True)
class RubricProtocol:
    """One protocol file; see the module docstring and the bundled toy example."""

    name: str
    path: str
    prompt: PromptSpec
    images: ImageSpec
    rubric_fields: tuple[str, ...]
    window_length: int
    kinds: dict  # kind -> allowed scores
    format: str
    reasoning: Reasoning
    aggregation: str
    item_fields: tuple[str, ...] = ()
    answer_prefix: str = ""
    require_active_linked_hard: bool = False
    weights: dict = field(default_factory=dict)  # kind -> number or SOFT_WEIGHT
    rating: tuple[int, int] | None = None  # format=rating: (lowest, highest)

    @property
    def cameras(self) -> tuple[str, ...]:
        return self.images.cameras

    @property
    def images_per_prompt(self) -> int:
        return self.window_length * self.images.images_per_observation

    def check_fields(self) -> None:
        """Fail before any model loads if a template uses a field no window has."""
        used = template_fields(self.prompt.system or "") | template_fields(
            self.prompt.user
        )
        missing = sorted(used - set(WINDOW_FIELDS))
        if missing:
            raise ValueError(
                f"Rubric protocol {self.name} uses fields no window provides: "
                f"{missing}; available: {sorted(WINDOW_FIELDS)}."
            )

    def kind_weights(self, soft_weight: float) -> dict[str, float]:
        return {
            kind: float(soft_weight if weight == SOFT_WEIGHT else weight)
            for kind, weight in self.weights.items()
        }


def load_protocol(value: Any) -> RubricProtocol:
    """Read one rubric protocol file (a bundled name or a path)."""
    path, data = read_protocol(value, "rubric")
    prompt, answer, aggregation = data["prompt"], data["answer"], data["aggregation"]
    rating = answer.get("rating")
    protocol = RubricProtocol(
        name=path.stem,
        path=str(path),
        prompt=PromptSpec.parse(prompt),
        images=ImageSpec.parse(data["images"]),
        rubric_fields=tuple(prompt["rubric_fields"]),
        window_length=int(data["window"]["observations"]),
        kinds={kind: tuple(scores) for kind, scores in answer["kinds"].items()},
        format=answer["format"],
        item_fields=tuple(answer.get("item_fields") or ()),
        reasoning=Reasoning(**answer.get("reasoning", {})),
        answer_prefix=answer.get("prefix", ""),
        require_active_linked_hard=answer.get("require_active_linked_hard", False),
        aggregation=aggregation["method"],
        weights=dict(aggregation.get("weights") or {}),
        rating=None if rating is None else (rating["min"], rating["max"]),
    )
    values = {
        "answer.format": protocol.format,
        "answer.reasoning.style": protocol.reasoning.style,
        "aggregation.method": protocol.aggregation,
    }
    for key, choice in values.items():
        if choice not in CHOICES[key]:
            raise ValueError(f"Rubric protocol {key} must be one of {CHOICES[key]}.")
    if (protocol.format == "rating") != (protocol.aggregation == "rating"):
        raise ValueError("answer.format=rating goes with aggregation.method=rating.")
    if protocol.aggregation in ("weighted_sum", "normalized_mean") and set(
        protocol.weights
    ) != set(protocol.kinds):
        raise ValueError("aggregation.weights must weigh every criterion kind.")
    protocol.check_fields()
    return protocol


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def check_rubric(rubric: dict, protocol: RubricProtocol) -> dict[str, str]:
    """Validate one rubric against the protocol; return each criterion's kind."""
    kinds = criterion_kinds(rubric, tuple(protocol.kinds))
    missing = [name for name in protocol.rubric_fields if name not in rubric]
    if missing:
        raise ValueError(f"The rubric lacks prompt fields {missing}.")
    if protocol.aggregation == "weighted_mean":
        criterion_weights(rubric, protocol)
    return kinds


def criterion_weights(rubric: dict, protocol: RubricProtocol) -> dict[str, float]:
    """Each criterion's own ``weight``; a negative one marks a pitfall."""
    result = {}
    for kind in protocol.kinds:
        for definition in rubric[f"{kind}_criteria"]:
            weight = definition.get("weight")
            if not isinstance(weight, int | float) or not math.isfinite(weight):
                raise ValueError(
                    f"weighted_mean needs a finite weight on {definition['criterion_id']}."
                )
            result[definition["criterion_id"]] = float(weight)
    return result


def with_goal(
    rubric: dict, goal: str | None, subtask_fields: Mapping[str, Any] | None = None
) -> dict:
    """The rubric of one window: its own subtask goal replaces the subtask's,
    and ``subtask_fields`` (the window's own, such as the hands and object it
    names) follow the subtask's fields."""
    rubric = copy.deepcopy(rubric)
    if subtask_fields:
        rubric["subtask"].update(subtask_fields)
    if goal is not None:
        if isinstance(rubric.get("subtask"), dict):
            rubric["subtask"]["goal"] = goal
        for item in rubric.get("items") or ():
            if "goal" in item:
                item["goal"] = goal
    return rubric


def answer_schema(protocol: RubricProtocol, rubric: dict) -> str:
    """Describe the expected answer, generated from the protocol and the rubric."""
    reasoning = protocol.reasoning
    block = f"{reasoning.open}...{reasoning.close}"
    if protocol.format == "rating":
        low, high = protocol.rating
        lines = [f"Rate the window against the rubric as a whole, {low} to {high}."]
        if reasoning.style != "none":
            lines.append(f"Reason first in one {block} block.")
        lines.append('Then return only this JSON object, filled in: {"rating":RATING}')
        return "\n".join(lines)
    order = rubric["criterion_order"]
    kinds = criterion_kinds(rubric, tuple(protocol.kinds))
    lines = [
        "Criteria in rubric order: "
        + ", ".join(f"{key} ({kinds[key]})" for key in order)
        + ".",
        "Scores of an active criterion: "
        + "; ".join(
            f"{kind} " + " or ".join(map(str, scores))
            for kind, scores in protocol.kinds.items()
        )
        + ". An inactive criterion has activation 0 and score null.",
    ]
    if reasoning.style == "free":
        lines.append(f"Reason first in one {block} block.")
    elif reasoning.style == "criterion_blocks":
        lines.append(
            f"Reason first in one {block} block, one block per criterion in "
            "rubric order, separated by a blank line:"
        )
        lines.append("CRITERION_ID")
        lines.extend(f"{name}: ..." for name in reasoning.fields)
        if reasoning.decision:
            lines.append(reasoning.decision.format(active="BIT", score="SCORE"))
    if protocol.format == "vectors":
        example = {
            "criterion_order": order,
            "activation_mask": ["BIT"] * len(order),
            "score_vector": ["SCORE"] * len(order),
        }
    else:
        example = {
            "criteria": [
                {
                    "criterion_id": key,
                    "active": "BIT",
                    "score": "SCORE",
                    **dict.fromkeys(protocol.item_fields, "..."),
                }
                for key in order
            ]
        }
    lines.append("Then return only this JSON object, filled in:")
    lines.append(compact(example).replace('"BIT"', "BIT").replace('"SCORE"', "SCORE"))
    return "\n".join(lines)


def render_messages(
    protocol: RubricProtocol,
    *,
    instruction: str,
    rubric: dict,
    images: list[list[Any]],
    goal: str | None = None,
    subtask_fields: Mapping[str, Any] | None = None,
) -> list[dict]:
    """The chat messages of one window: ``images`` holds each observation's
    images, ``goal`` the window's goal, which fills the rubric's goal fields,
    and ``subtask_fields`` the window's other subtask fields."""
    if len(images) != protocol.window_length:
        raise ValueError(
            f"Rubric protocol {protocol.name} takes {protocol.window_length} "
            "observations."
        )
    rubric = with_goal(rubric, goal, subtask_fields)
    fields = {
        "instruction": instruction,
        "rubric": compact({name: rubric[name] for name in protocol.rubric_fields}),
        "window_length": protocol.window_length,
        "last_index": protocol.window_length - 1,
        "answer_schema": answer_schema(protocol, rubric),
        "subtask": compact(rubric.get("subtask")),
        "goal": goal,
    }
    return protocol.prompt.messages(fields, images)


def _labels(protocol: RubricProtocol, target: Any, order: list) -> tuple:
    """(activation mask, scores, item rows) of the final JSON, in rubric order."""
    if protocol.format == "vectors":
        if not isinstance(target, dict) or set(target) != set(TARGET_KEYS):
            raise ValueError(
                "Rubric response must contain exactly the three target keys."
            )
        if target["criterion_order"] != order:
            raise ValueError("Response criterion_order differs from task rubric.")
        mask, scores = target["activation_mask"], target["score_vector"]
        if (
            not isinstance(mask, list)
            or not isinstance(scores, list)
            or len(mask) != len(order)
            or len(scores) != len(order)
        ):
            raise ValueError(
                "Rubric activation/score vectors must match criterion_order."
            )
        return mask, scores, None
    items = target.get("criteria") if isinstance(target, dict) else None
    if set(target or ()) != {"criteria"} or not isinstance(items, list):
        raise ValueError('Rubric response must be {"criteria": [...]}.')
    expected = {"criterion_id", "active", "score", *protocol.item_fields}
    if [isinstance(item, dict) and set(item) == expected for item in items] != [
        True
    ] * len(order) or [item["criterion_id"] for item in items] != order:
        raise ValueError(
            f"Response criteria must be the rubric's, in order, with {sorted(expected)}."
        )
    return [item["active"] for item in items], [item["score"] for item in items], items


def _aggregate(protocol, rubric, kinds, order, mask, scores, soft_weight) -> dict:
    """Validate the labels and aggregate active scores."""
    weights = protocol.kind_weights(soft_weight)
    own = (
        criterion_weights(rubric, protocol)
        if protocol.aggregation == "weighted_mean"
        else None
    )
    sums = dict.fromkeys(protocol.kinds, 0)
    counts = dict.fromkeys(protocol.kinds, 0)
    numerators = dict.fromkeys(protocol.kinds, 0.0)
    active, total, positive = set(), 0.0, 0.0
    for key, bit, score in zip(order, mask, scores):
        if type(bit) is not int or bit not in (0, 1):
            raise ValueError(f"Invalid activation bit for {key}.")
        if bit == 0:
            if score is not None:
                raise ValueError(f"Inactive score must be null: {key}.")
            continue
        kind = kinds[key]
        if type(score) is not int or score not in protocol.kinds[kind]:
            raise ValueError(f"Active {kind} score outside domain: {key}.")
        active.add(key)
        sums[kind] += score
        counts[kind] += 1
        if own is None:
            total += score * weights[kind]
        else:
            numerators[kind] += own[key] * score / max(protocol.kinds[kind])
            positive += max(own[key], 0.0)
    if protocol.aggregation == "weighted_sum":
        kind_rewards = {kind: float(sums[kind]) * weights[kind] for kind in sums}
    elif protocol.aggregation == "weighted_mean":
        # sum(w_j s_j / best) over active criteria, over their positive weights:
        # 1 when every rewarded criterion is at its best; a satisfied pitfall
        # (negative weight) lowers it.
        kind_rewards = {
            kind: value / positive if positive else 0.0
            for kind, value in numerators.items()
        }
        total = sum(kind_rewards.values())
    else:  # normalized_mean: each kind's mean score / best, weighted by kind.
        means = {
            kind: sums[kind] / (counts[kind] * max(protocol.kinds[kind]))
            for kind in sums
            if counts[kind]
        }
        norm = sum(weights[kind] for kind in means)
        kind_rewards = {
            kind: weights[kind] * means[kind] / norm if kind in means and norm else 0.0
            for kind in sums
        }
        total = sum(kind_rewards.values())
    if not math.isfinite(total):
        raise ValueError("Weighted rubric reward must be finite.")
    if protocol.require_active_linked_hard:
        for definition in rubric.get("soft_criteria") or ():
            links = definition.get("linked_hard_criterion_ids", [])
            if (
                definition["criterion_id"] in active
                and links
                and not active.intersection(links)
            ):
                raise ValueError("Active SOFT criterion has no active linked HARD.")
    return {"weighted_reward": total, "kind_rewards": kind_rewards}


def _criterion_blocks(protocol, reasoning_text, order, mask, scores) -> tuple:
    """Check one reasoning block per criterion; return the omitted decisions."""
    spec = protocol.reasoning
    # Accept blank lines, CRLF, indentation and wrapped prose while checking
    # every field and criterion.
    lines = [line.strip() for line in reasoning_text.splitlines() if line.strip()]
    ids = "|".join(map(re.escape, sorted(order, key=len, reverse=True)))
    blocks = re.split(rf"\n(?=(?:{ids})\n)", "\n".join(lines))
    labels = [f"{name}:" for name in spec.fields]
    pattern = rf"({ids})" + "".join(rf"\n{re.escape(label)} (.+?)" for label in labels)
    if spec.decision:
        decision = (
            re.escape(spec.decision)
            .replace(re.escape("{active}"), "([01])")
            .replace(re.escape("{score}"), r"(null|-?\d+)")
        )
        pattern += rf"(?:\n{decision})" + ("?" if spec.decision_optional else "")
    matches = [re.fullmatch(pattern, text, re.DOTALL) for text in blocks]
    unique = all(
        sum(line.startswith(label) for line in text.splitlines()) == 1
        for text in blocks
        for label in labels
    )
    if not matches or None in matches or not unique:
        raise ValueError("Rubric explanation format mismatch.")
    if [match[1] for match in matches] != order:
        raise ValueError("Rubric explanation decisions disagree with score vectors.")
    omitted_inactive, omitted_active = [], []
    if not spec.decision:
        return omitted_inactive, omitted_active
    start = spec.decision.split("{", 1)[0].strip()
    first = 2 + len(labels)
    reason = spec.not_applicable.get("field")
    reason = None if reason is None else 2 + spec.fields.index(reason)
    not_applicable = spec.not_applicable.get("text")
    for text, match, active, score in zip(blocks, matches, mask, scores, strict=True):
        bit = match[first]
        if sum(line.startswith(start) for line in text.splitlines()) != int(
            bit is not None
        ):
            raise ValueError("Rubric explanation format mismatch.")
        if bit is None:
            # A Decision line only restates the final JSON: an explicit
            # not-applicable reason may omit the inactive one, and an active
            # criterion with a score reason may omit its own.
            stated = None if reason is None else match[reason]
            if active == 1 and score is not None and stated != not_applicable:
                omitted_active.append(match[1])
                continue
            if active != 0 or score is not None or stated != not_applicable:
                raise ValueError("Rubric explanation missing required Decision line.")
            omitted_inactive.append(match[1])
        elif (
            int(bit) != active
            or (None if match[first + 1] == "null" else int(match[first + 1])) != score
        ):
            raise ValueError(
                "Rubric explanation decisions disagree with score vectors."
            )
    return omitted_inactive, omitted_active


def full_marks(rubric: dict, mask: list, scores: list) -> bool:
    """Every criterion of ``rubric`` is active at the highest of its score anchors.

    With the ``weighted_sum`` and ``normalized_mean`` aggregations, whose
    weights are not negative, that is the highest reward the rubric gives. A
    rubric without items, whose score anchors these are, has no full marks.
    """
    best = {
        item["id"]: max(int(anchor) for anchor in item["score_anchors"])
        for item in rubric.get("items") or ()
    }
    return bool(best) and all(
        bit == 1 and score == best.get(key)
        for key, bit, score in zip(rubric["criterion_order"], mask, scores, strict=True)
    )


def best_reward(protocol: RubricProtocol, rubric: dict, soft_weight: float) -> float:
    """The reward of full marks (:func:`full_marks`): every criterion active at
    the highest of its score anchors, the highest reward of a ``weighted_sum``
    or ``normalized_mean`` rubric."""
    kinds = check_rubric(rubric, protocol)
    order = rubric["criterion_order"]
    best = {
        item["id"]: max(int(anchor) for anchor in item["score_anchors"])
        for item in rubric["items"]
    }
    scored = _aggregate(
        protocol,
        rubric,
        kinds,
        order,
        [1] * len(order),
        [best[key] for key in order],
        validate_soft_weight(soft_weight),
    )
    return scored["weighted_reward"]


def parse_response(
    protocol: RubricProtocol, generated: str, rubric: dict, soft_weight: float
) -> dict:
    """Parse one generated answer strictly and compute its reward."""
    weight = validate_soft_weight(soft_weight)
    kinds = check_rubric(rubric, protocol)
    order = rubric["criterion_order"]
    text = protocol.answer_prefix + generated
    spec = protocol.reasoning
    reasoning, final = "", text
    if spec.style != "none":
        if text.count(spec.open) != 1 or text.count(spec.close) != 1:
            raise ValueError("Rubric answer requires one complete reasoning block.")
        before, rest = text.split(spec.open, 1)
        if before.strip():
            raise ValueError("Rubric answer must start with its reasoning block.")
        reasoning, final = rest.split(spec.close, 1)
    final = final.strip()
    if not final:
        raise ValueError("Rubric response must be nonempty JSON text.")
    target = strict_json(final)
    result = {
        "response": final,
        "raw_response": generated,
        "generation_prefix": protocol.answer_prefix,
        "reasoning_content": reasoning.strip(),
        "final_response": final,
        "scored": True,
        "parsing_status": "parsed",
        "fallback_applied": False,
    }
    if protocol.format == "rating":
        low, high = protocol.rating
        rating = target.get("rating") if isinstance(target, dict) else None
        if (
            type(rating) is not int
            or not low <= rating <= high
            or set(target) != {"rating"}
        ):
            raise ValueError(f'Rubric response must be {{"rating": {low}..{high}}}.')
        return {
            **result,
            "rating": rating,
            "weighted_reward": (rating - low) / (high - low),
            "full_marks": rating == high,
        }
    mask, scores, items = _labels(protocol, target, order)
    scored = _aggregate(protocol, rubric, kinds, order, mask, scores, weight)
    omitted_inactive, omitted_active = [], []
    if spec.style == "criterion_blocks":
        omitted_inactive, omitted_active = _criterion_blocks(
            protocol, reasoning, order, mask, scores
        )
    result.update(
        criterion_order=list(order),
        activation_mask=mask,
        score_vector=scores,
        weighted_reward=scored["weighted_reward"],
        full_marks=full_marks(rubric, mask, scores),
        kind_rewards=scored["kind_rewards"],
        **{f"{kind}_reward": value for kind, value in scored["kind_rewards"].items()},
        explanation_omitted_inactive_decisions=omitted_inactive,
        explanation_omitted_active_decisions=omitted_active,
    )
    if items is not None:
        result["criteria"] = items
    return result
