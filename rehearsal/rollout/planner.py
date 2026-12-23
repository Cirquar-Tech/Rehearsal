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

"""The rollout manager's side of the extension points.

:class:`ContextPlanner` runs the per-step cycle of section 2.5: the sampler
draws groups (:meth:`~ContextPlanner.plan`), the rollout runs them, then the
group filters judge each finished group and the sampler observes all of them
(:meth:`~ContextPlanner.review`). It owns everything that must stay the same
for every sampler: group ids, member seeds, the check that draws come from
the filtered anchors, and the ordered anchor keys saved with the sampler.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from rehearsal.rollout.contexts import (
    AnchorFilter,
    AnchorRef,
    ContextSampler,
    GroupFilter,
    GroupOutcome,
    GroupPlan,
)
from rehearsal.rollout.sample import Sample


def member_seed(seed: int, group_id: tuple[int, int], member: int) -> int:
    """A 31-bit seed for one member of a group, the same in every process."""
    text = f"{int(seed)}:{group_id[0]}:{group_id[1]}:{int(member)}"
    digest = hashlib.blake2b(text.encode(), digest_size=4).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def group_outcome(
    plan: GroupPlan, samples: Sequence[Sample], dropped: str | None = None
) -> GroupOutcome:
    """Summarize a finished group, whose samples are in member order."""
    return GroupOutcome(
        plan=plan,
        scores=tuple(sample.score for sample in samples),
        chunk_rewards=tuple(
            tuple(step.reward for step in sample.steps) for sample in samples
        ),
        ends=tuple(sample.end for sample in samples),
        reward_info=tuple(
            tuple(sample.metadata.get("reward_info", ())) for sample in samples
        ),
        reward_valid=tuple(sample.reward_valid for sample in samples),
        dropped=dropped,
    )


@dataclass
class Review:
    """What :meth:`ContextPlanner.review` decided for one step.

    Attributes:
        kept: The samples of the kept groups, in plan order.
        outcomes: Every group's outcome, dropped ones included.
        metrics: Group counts, drop reasons and the sampler's metrics.
    """

    kept: list[Sample]
    outcomes: list[GroupOutcome]
    metrics: dict[str, float]


class ContextPlanner:
    """Plans each step's groups and feeds their outcomes back.

    Args:
        anchors: The source's anchors.
        source_identity: Source and sampling options restored with the sampler.
        sampler: Builds the sampler: ``sampler(anchors, group_size=,
            seed=)`` with the filtered anchors.
        filters: Anchor filters, applied in order.
        group_filters: Group filters, applied in order; the first that
            drops a group names the reason.
        group_size: Branches per group.
        seed: The run's sampling seed.
    """

    def __init__(
        self,
        anchors: Sequence[AnchorRef],
        *,
        source_identity: Mapping[str, Any],
        sampler: Callable[..., ContextSampler],
        filters: Sequence[AnchorFilter] = (),
        group_filters: Sequence[GroupFilter] = (),
        group_size: int,
        seed: int,
    ) -> None:
        self.group_size = int(group_size)
        self.seed = int(seed)
        self.source_anchor_count = len(anchors)
        for anchor_filter in filters:
            anchors = list(anchor_filter(list(anchors)))
        if not anchors:
            raise ValueError("The anchor filters left no anchor to start from.")
        self.anchors = tuple(anchors)
        # Match the JSON representation used in checkpoint state (including tuples).
        self.source_identity = json.loads(json.dumps(source_identity, allow_nan=False))
        self.sampler = sampler(self.anchors, group_size=self.group_size, seed=seed)
        self.group_filters = list(group_filters)
        self._step: int | None = None
        self._next_index = 0

    def plan(self, step: int, num_groups: int) -> list[GroupPlan]:
        """Draw ``num_groups`` groups for ``step`` (may raise ``ContextsExhausted``)."""
        step = int(step)
        draws = self.sampler.sample(step, int(num_groups))
        if step != self._step:
            self._step, self._next_index = step, 0
        plans = []
        for draw in draws:
            group_id = (step, self._next_index)
            self._next_index += 1
            plans.append(
                GroupPlan(
                    group_id=group_id,
                    anchor=draw.anchor,
                    seeds=tuple(
                        member_seed(self.seed, group_id, member)
                        for member in range(self.group_size)
                    ),
                    tags=dict(draw.tags),
                )
            )
        return plans

    def review(
        self,
        step: int,
        plans: Sequence[GroupPlan],
        groups: Sequence[Sequence[Sample]],
    ) -> Review:
        """Judge each finished group, then let the sampler observe them all."""
        kept: list[Sample] = []
        outcomes = []
        reasons: Counter[str] = Counter()
        for plan, samples in zip(plans, groups, strict=True):
            outcome = group_outcome(plan, samples)
            for group_filter in self.group_filters:
                verdict = group_filter(outcome)
                if not verdict.keep:
                    outcome = replace(outcome, dropped=verdict.reason or "dropped")
                    break
            if outcome.dropped is None:
                kept.extend(samples)
            else:
                reasons[outcome.dropped] += 1
            outcomes.append(outcome)
        self.sampler.observe(int(step), outcomes)
        metrics = {
            "rollout/groups": float(len(plans)),
            **{
                f"rollout/filter/drop_{reason}": float(n)
                for reason, n in reasons.items()
            },
            **{
                f"rollout/sampler/{k}": float(v)
                for k, v in self.sampler.metrics().items()
            },
        }
        return Review(kept=kept, outcomes=outcomes, metrics=metrics)

    def _selection(self) -> dict[str, Any]:
        return {
            "source": self.source_identity,
            "seed": self.seed,
            "group_size": self.group_size,
            "anchors": [anchor.key for anchor in self.anchors],
        }

    def state_dict(self) -> dict[str, Any]:
        """Bind the sampler's state to the options and ordered anchors it learned on."""
        return {"selection": self._selection(), "sampler": self.sampler.state_dict()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("selection") != self._selection():
            raise ValueError(
                "The saved sampler state belongs to other anchors or sampling settings. "
                "Start a new run."
            )
        self.sampler.load_state_dict(state["sampler"])

    def summary(self) -> dict[str, Any]:
        return {
            "source_anchors": self.source_anchor_count,
            "anchors": len(self.anchors),
            "tasks": len({anchor.task_id for anchor in self.anchors}),
        }
