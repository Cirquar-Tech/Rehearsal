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

"""Built-in context samplers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from random import Random
from typing import Any

from rehearsal.core.reward import FULL_MARKS
from rehearsal.rollout.contexts import (
    AnchorRef,
    ContextSampler,
    ContextsExhausted,
    Draw,
    GroupOutcome,
)


def draw_task_uniform(
    tasks: Sequence[Sequence[AnchorRef]], anchors: Sequence[AnchorRef], rng: Random
) -> AnchorRef:
    """A uniform task, then a uniform anchor of it; with one task, a uniform
    anchor."""
    if len(tasks) == 1:
        return anchors[rng.randrange(len(anchors))]
    task = tasks[rng.randrange(len(tasks))]
    return task[rng.randrange(len(task))]


def draw_anchor_uniform(
    tasks: Sequence[Sequence[AnchorRef]], anchors: Sequence[AnchorRef], rng: Random
) -> AnchorRef:
    """A uniform anchor: each task (and embodiment) as often as it has anchors."""
    del tasks
    return anchors[rng.randrange(len(anchors))]


#: How a sampler draws one group's anchor, by name.
DRAWS = {"task_uniform": draw_task_uniform, "anchor_uniform": draw_anchor_uniform}


class TaskUniformSampler(ContextSampler):
    """Uniform over tasks, then over the task's anchors, with replacement.

    Step ``s`` draws from ``random.Random(seed + s)``; further calls within one
    step (refills) draw from their own streams. With a single task, an anchor
    is drawn directly. It learns nothing from outcomes.

    Args:
        anchors: The anchors, grouped by task as their source lists them.
        group_size: Branches per group.
        seed: The sampler's seed.
    """

    #: The draw (:data:`DRAWS`); it also names a step's refill streams.
    draw = "task_uniform"

    def __init__(
        self, anchors: Sequence[AnchorRef], *, group_size: int, seed: int
    ) -> None:
        super().__init__(anchors, group_size=group_size, seed=seed)
        self._draw_from(self.anchors)
        self._step: int | None = None
        self._calls = 0

    def _draw_from(self, anchors: Sequence[AnchorRef]) -> None:
        """Draw from ``anchors`` (grouped by task, in their order) from now on."""
        by_task: dict[int, list[AnchorRef]] = {}
        for anchor in anchors:
            by_task.setdefault(anchor.task_id, []).append(anchor)
        self._tasks = [by_task[task_id] for task_id in sorted(by_task)]
        self._flat = [anchor for task in self._tasks for anchor in task]

    def _draw(self, rng: Random) -> AnchorRef:
        return DRAWS[self.draw](self._tasks, self._flat, rng)

    def sample(self, step: int, num_groups: int) -> list[Draw]:
        step, num_groups = int(step), int(num_groups)
        if step != self._step:
            self._step, self._calls = step, 0
        call = self._calls
        self._calls += 1
        rng = Random(
            self.seed + step if call == 0 else f"{self.draw}:{self.seed}:{step}:{call}"
        )
        return [Draw(self._draw(rng)) for _ in range(num_groups)]


class AnchorUniformSampler(TaskUniformSampler):
    """Uniform over every anchor, with replacement: a task, and in a run over
    several embodiments an embodiment, is drawn as often as it has anchors.

    Its steps and refills draw from ``task_uniform``'s streams of their own;
    with one task the two samplers draw alike.
    """

    draw = "anchor_uniform"


def full_marks(outcome: GroupOutcome) -> bool:
    """Every member's reward-model verdicts reached full marks.

    A member reaches them when the reward model scored at least one of its
    chunks and every chunk it scored got :data:`rehearsal.core.reward.FULL_MARKS`;
    chunks it did not score (``None``) do not count.
    """
    for chunks in outcome.reward_info:
        marks = [info.get(FULL_MARKS) for info in chunks]
        if False in marks or True not in marks:
            return False
    return True


class RetireFullSampler(TaskUniformSampler):
    """``task_uniform`` over the anchors left: an anchor whose groups score
    full marks ``patience`` times in a row is never drawn again.

    A group scores full marks when every member does (:func:`full_marks`). A
    group with an invalid reward-model verdict says nothing about its anchor.
    The groups of an anchor in one step count together, whatever their
    order: if one falls short the anchor's streak restarts, otherwise each
    adds one, and at ``patience`` the anchor is retired for the rest of the
    run. Draws are ``draw``'s (``task_uniform`` or ``anchor_uniform``), from
    the anchors left: group for group the same until the first retirement; a
    task whose anchors are all retired is no longer drawn; with no anchor left
    :meth:`sample` raises :class:`ContextsExhausted`.

    Args:
        anchors: The anchors, grouped by task as their source lists them.
        group_size: Branches per group.
        seed: The sampler's seed.
        patience: Full-mark groups in a row that retire an anchor.
        draw: How a group's anchor is drawn from the anchors left
            (:data:`DRAWS`).
    """

    needs_full_marks = True

    def __init__(
        self,
        anchors: Sequence[AnchorRef],
        *,
        group_size: int,
        seed: int,
        patience: int = 1,
        draw: str = "task_uniform",
    ) -> None:
        super().__init__(anchors, group_size=group_size, seed=seed)
        if int(patience) < 1:
            raise ValueError("retire_full patience must be at least 1.")
        if draw not in DRAWS:
            raise ValueError(f"retire_full draw must be one of {sorted(DRAWS)}.")
        self.draw = draw
        self.patience = int(patience)
        #: Retired anchor key -> the step whose groups retired it.
        self.retired: dict[str, int] = {}
        #: Anchor key -> full-mark groups in a row, for anchors not retired yet.
        self.streak: dict[str, int] = {}
        self._full_groups = 0
        self._retired_step = 0

    def sample(self, step: int, num_groups: int) -> list[Draw]:
        if not self._flat:
            raise ContextsExhausted(
                f"retire_full retired all {len(self.anchors)} anchors."
            )
        return super().sample(step, num_groups)

    def observe(self, step: int, outcomes: Sequence[GroupOutcome]) -> None:
        verdicts: dict[str, list[bool]] = {}
        for outcome in outcomes:
            if all(outcome.reward_valid):
                verdicts.setdefault(outcome.plan.anchor.key, []).append(
                    full_marks(outcome)
                )
        self._full_groups = sum(groups.count(True) for groups in verdicts.values())
        self._retired_step = 0
        for key, groups in verdicts.items():
            streak = self.streak.pop(key, 0)
            if not all(groups):
                continue
            streak += len(groups)
            if streak >= self.patience:
                self.retired[key] = int(step)
                self._retired_step += 1
            else:
                self.streak[key] = streak
        if self._retired_step:
            self._draw_left()

    def _draw_left(self) -> None:
        self._draw_from([a for a in self.anchors if a.key not in self.retired])

    def state_dict(self) -> dict[str, Any]:
        return {"retired": dict(self.retired), "streak": dict(self.streak)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Resume from :meth:`state_dict`. An empty state, from a new run or a
        sampler that keeps none (``task_uniform``), retires nothing; the
        planner has checked that the state belongs to these anchors."""
        if set(state) - {"retired", "streak"}:
            raise ValueError(f"Not a retire_full state: keys {sorted(state)}.")
        self.retired = {str(k): int(v) for k, v in state.get("retired", {}).items()}
        self.streak = {str(k): int(v) for k, v in state.get("streak", {}).items()}
        self._draw_left()

    def metrics(self) -> dict[str, float]:
        return {
            "retired": float(len(self.retired)),
            "retired_step": float(self._retired_step),
            "remaining_anchors": float(len(self._flat)),
            "remaining_tasks": float(len(self._tasks)),
            "full_groups": float(self._full_groups),
        }
