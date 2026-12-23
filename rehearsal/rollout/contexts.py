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

"""Where imagined rollouts start: the extension points.

Four pluggable pieces decide the starting contexts of every step (see
Starts and samplers in ``docs/architecture.md``):

- a :class:`ContextSource` lists the anchors (:meth:`~ContextSource.anchors`)
  and builds an anchor's context where its frames are read
  (:meth:`~ContextSource.build`);
- anchor filters, ``(anchors) -> anchors``, narrow the list once at start;
- a :class:`ContextSampler` draws each step's groups and learns from how
  they went (:meth:`~ContextSampler.observe`), keeping everything it learns
  in :meth:`~ContextSampler.state_dict`;
- group filters, ``(GroupOutcome) -> Verdict``, keep or drop each finished
  group before training.

Every piece is named in the config by a registered name or by an import path
``package.module:attribute``. The defaults (the ``embodiment`` source, no
filters, the ``task_uniform`` sampler) draw uniformly over tasks. Every source
is built once per embodiment. :class:`MultiEmbodimentContextSource` combines
the anchors and labels each context. ``anchor_uniform`` draws uniformly over
all anchors, so the mix follows the data.
"""

from __future__ import annotations

import functools
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any

from omegaconf import OmegaConf

from rehearsal.core.world_model_io import EMBODIMENT, WorldModelContext
from rehearsal.data.anchors import AnchorRef
from rehearsal.registry import resolve
from rehearsal.rollout.sample import SampleEnd

__all__ = [
    "AnchorRef",
    "ContextSampler",
    "ContextSource",
    "ContextSpec",
    "ContextsExhausted",
    "Draw",
    "EmbodimentContextSource",
    "GroupOutcome",
    "GroupPlan",
    "MultiEmbodimentContextSource",
    "Verdict",
    "build_context_source",
    "resolve_anchor_filters",
    "resolve_group_filters",
    "resolve_sampler",
]


class ContextsExhausted(Exception):
    """A sampler has no anchor left to start a group from.

    The training loop commits its checkpoint and ends the run cleanly.
    """


@dataclass(frozen=True)
class Draw:
    """One group a sampler chose: where it starts, and the sampler's notes.

    Attributes:
        anchor: The group's anchor, one of the sampler's anchors.
        tags: Anything the sampler wants back in :meth:`ContextSampler.observe`
            (a curriculum stage, a draw reason...). Written into each branch's
            ``Sample.metadata``.
    """

    anchor: AnchorRef
    tags: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GroupPlan:
    """A group to roll out: ``len(seeds)`` branches from one anchor.

    Attributes:
        group_id: ``(step, index)``: unique within a run.
        anchor: Where every branch of the group starts.
        seeds: One seed per member, recorded in ``Sample.metadata``. World
            models seed their noise with the branch's chunk index instead, so
            the members of a group share it and differ by the policy's noise.
        tags: The sampler's notes from :class:`Draw`.
    """

    group_id: tuple[int, int]
    anchor: AnchorRef
    seeds: tuple[int, ...]
    tags: Mapping[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.seeds)


@dataclass(frozen=True)
class GroupOutcome:
    """How a group went, in the form samplers and group filters read it.

    Attributes:
        plan: The group's plan.
        scores: Each member's score (``Sample.score``), in member order.
        chunk_rewards: Each member's per-chunk rewards.
        ends: How each member's episode ended.
        reward_info: Each member's per-chunk reward-model outputs (for a
            rubric, the result of each window).
        reward_valid: Whether each member's reward-model verdicts were all
            valid (``Sample.reward_valid``); training ignores the others.
        dropped: Why a group filter dropped the group, or ``None``.
    """

    plan: GroupPlan
    scores: tuple[float, ...]
    chunk_rewards: tuple[tuple[float, ...], ...]
    ends: tuple[SampleEnd, ...]
    reward_info: tuple[tuple[Mapping[str, Any], ...], ...]
    reward_valid: tuple[bool, ...]
    dropped: str | None = None


@dataclass(frozen=True)
class Verdict:
    """A group filter's decision on one group."""

    keep: bool
    reason: str | None = None


AnchorFilter = Callable[[Sequence[AnchorRef]], Sequence[AnchorRef]]
GroupFilter = Callable[[GroupOutcome], Verdict]


class ContextSource(ABC):
    """The anchors rollouts may start from, and how to build their contexts.

    Built from an embodiment's merged config on the rollout manager (for
    :meth:`anchors`) and every worker (for :meth:`build`). Both must list the
    same local anchors. The framework adds the robot name and global task ids.
    """

    @abstractmethod
    def anchors(self) -> Sequence[AnchorRef]:
        """Every anchor, deterministically: the same list in every process."""

    @abstractmethod
    def identity(self) -> Mapping[str, Any]:
        """JSON-serializable source settings compared across workers and on resume."""

    @abstractmethod
    def build(self, anchor: AnchorRef) -> WorldModelContext:
        """The context a branch starts from at ``anchor``.

        It may read files and need not be thread-safe: the rollout calls it
        from one thread at a time.
        """

    def close(self) -> None:
        """Release caches and file handles."""


class ContextSampler(ABC):
    """Draws each step's groups and learns from how they went.

    Contract:

    - :meth:`sample` depends only on the seed, the step and the state;
      not on the number of rollout workers.
    - It may be called more than once in a step, each call returning new
      groups (reserved for refilling dropped groups; the loop calls it once).
    - It returns exactly ``num_groups`` draws or raises
      :class:`ContextsExhausted`.
    - :meth:`observe` gets every group of the step, dropped ones included,
      before the next step's :meth:`sample`.
    - Everything learned lives in :meth:`state_dict`, which is saved with the
      checkpoint; a sampler must resume from it exactly.

    Args:
        anchors: The anchors to draw from, after the anchor filters.
        group_size: Branches per group.
        seed: The run's sampling seed.
    """

    #: It reads :data:`rehearsal.core.reward.FULL_MARKS` from ``reward_info``: the
    #: config check then requires a reward model that
    #: reports full marks.
    needs_full_marks: bool = False

    def __init__(
        self, anchors: Sequence[AnchorRef], *, group_size: int, seed: int
    ) -> None:
        self.anchors = tuple(anchors)
        self.group_size = int(group_size)
        self.seed = int(seed)

    @abstractmethod
    def sample(self, step: int, num_groups: int) -> list[Draw]:
        """Draw ``num_groups`` groups for ``step``."""

    def observe(self, step: int, outcomes: Sequence[GroupOutcome]) -> None:
        """Learn from the step's groups. The default learns nothing."""
        del step, outcomes

    def state_dict(self) -> dict[str, Any]:
        """Everything the sampler learned, to resume from."""
        return {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state:
            raise ValueError(f"{type(self).__name__} keeps no state, got {state}.")

    def metrics(self) -> dict[str, float]:
        """Scalars to log after each step."""
        return {}


class EmbodimentContextSource(ContextSource):
    """The anchors of the embodiment's offline dataset (the default source).

    Reads ``env.train``, ``offline_data``,
    ``reset_sampler.context_length`` and
    ``env.train.max_steps_per_rollout_epoch``.
    """

    def __init__(self, cfg: Any) -> None:
        from rehearsal.embodiments import embodiment_for_cfg

        self.dataset = embodiment_for_cfg(cfg).build_context_dataset(
            cfg.offline_data,
            context_length=int(cfg.reset_sampler.context_length),
            rollout_steps=int(cfg.env.train.max_steps_per_rollout_epoch),
        )
        self._anchors = tuple(self.dataset.anchor_refs())

    def anchors(self) -> Sequence[AnchorRef]:
        return self._anchors

    def identity(self) -> Mapping[str, Any]:
        return self.dataset.identity

    def build(self, anchor: AnchorRef) -> WorldModelContext:
        known = (
            self._anchors[anchor.index]
            if 0 <= anchor.index < len(self._anchors)
            else None
        )
        if known is None or known.key != anchor.key:
            raise KeyError(f"Anchor {anchor.key!r} is not in this dataset.")
        return self.dataset[anchor.index]

    def close(self) -> None:
        self.dataset.close()


class MultiEmbodimentContextSource(ContextSource):
    """The anchors of every embodiment, one source each.

    Anchors are listed embodiment by embodiment (sorted by name), each
    embodiment's in its source's order; a key is the embodiment's key under
    ``<embodiment>/``. Task ids number one task table over ``(embodiment,
    task)`` pairs (:attr:`tasks`), so tasks of the same name in two
    embodiments stay apart. A built context names its embodiment
    (:data:`~rehearsal.core.world_model_io.EMBODIMENT`).

    Args:
        sources: Each embodiment's source, by name.
    """

    def __init__(self, sources: Mapping[str, ContextSource]) -> None:
        self.sources = dict(sorted(sources.items()))
        table: dict[tuple[str, int], int] = {}
        tasks: list[tuple[str, str]] = []
        self._members: list[tuple[str, AnchorRef]] = []
        anchors = []
        for name, source in self.sources.items():
            members = list(source.anchors())
            for task_id, task in sorted({(a.task_id, a.task) for a in members}):
                table[(name, task_id)] = len(tasks)
                tasks.append((name, task))
            for anchor in members:
                anchors.append(
                    AnchorRef(
                        key=f"{name}/{anchor.key}",
                        task=anchor.task,
                        task_id=table[(name, anchor.task_id)],
                        index=len(anchors),
                        attrs=anchor.attrs,
                        embodiment=name,
                    )
                )
                self._members.append((name, anchor))
        #: ``(embodiment, task)`` of each task id.
        self.tasks = tuple(tasks)
        self._anchors = tuple(anchors)

    def anchors(self) -> Sequence[AnchorRef]:
        return self._anchors

    def identity(self) -> Mapping[str, Any]:
        return {name: source.identity() for name, source in self.sources.items()}

    def build(self, anchor: AnchorRef) -> WorldModelContext:
        known = (
            self._anchors[anchor.index]
            if 0 <= anchor.index < len(self._anchors)
            else None
        )
        if known is None or known.key != anchor.key:
            raise KeyError(f"Anchor {anchor.key!r} is not in this source.")
        name, member = self._members[anchor.index]
        context = self.sources[name].build(member)
        return context.with_metadata({**context.metadata, EMBODIMENT: name})

    def close(self) -> None:
        for source in self.sources.values():
            source.close()


def _task_uniform() -> type[ContextSampler]:
    from rehearsal.rollout.samplers import TaskUniformSampler

    return TaskUniformSampler


def _anchor_uniform() -> type[ContextSampler]:
    from rehearsal.rollout.samplers import AnchorUniformSampler

    return AnchorUniformSampler


def _retire_full() -> type[ContextSampler]:
    from rehearsal.rollout.samplers import RetireFullSampler

    return RetireFullSampler


CONTEXT_SOURCES: dict[str, Callable[[], Any]] = {
    "embodiment": lambda: EmbodimentContextSource,
}
CONTEXT_SAMPLERS: dict[str, Callable[[], Any]] = {
    "task_uniform": _task_uniform,
    "anchor_uniform": _anchor_uniform,
    "retire_full": _retire_full,
}
#: No built-in anchor or group filters: a recipe names its own by import path.
ANCHOR_FILTERS: dict[str, Callable[[], Any]] = {}
GROUP_FILTERS: dict[str, Callable[[], Any]] = {}


@dataclass(frozen=True)
class ContextSpec:
    """Run-wide source selection, filters and sampling.

    The source factory takes each robot's own ``rollout.context.source_args``.
    A filter entry is a name or import path, or ``{"name": ..., "args": {...}}``
    to bind keyword arguments.
    """

    source: str = "embodiment"
    filters: tuple[Any, ...] = ()
    sampler: str = "task_uniform"
    sampler_args: Mapping[str, Any] = field(default_factory=dict)
    group_filters: tuple[Any, ...] = ()

    @classmethod
    def from_config(cls, rollout: Any) -> ContextSpec:
        """Read the spec from a ``rollout`` config section."""
        context = _plain(rollout["context"])
        unknown = set(context) - {
            "source",
            "source_args",
            "filters",
            "sampler",
            "sampler_args",
        }
        if unknown:
            raise ValueError(f"Unknown rollout.context keys: {sorted(unknown)}.")
        return cls(
            source=context["source"],
            filters=tuple(context["filters"]),
            sampler=context["sampler"],
            sampler_args=dict(context["sampler_args"]),
            group_filters=tuple(_plain(rollout["group_filters"])),
        )


def _plain(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value)
    return value


def build_context_source(
    spec: ContextSpec, robots: Mapping[str, Any]
) -> MultiEmbodimentContextSource:
    """Build each robot's local source and combine their anchors in name order."""
    factory = resolve(spec.source, registry=CONTEXT_SOURCES, kind="context source")
    with ExitStack() as stack:
        sources = {}
        for name, cfg in robots.items():
            source = factory(cfg, **_plain(cfg.rollout.context.source_args))
            stack.callback(source.close)
            sources[name] = source
        combined = MultiEmbodimentContextSource(sources)
        stack.pop_all()
        return combined


def resolve_sampler(spec: ContextSpec) -> Callable[..., ContextSampler]:
    """The configured sampler class, with ``sampler_args`` bound."""
    cls = resolve(spec.sampler, registry=CONTEXT_SAMPLERS, kind="context sampler")
    return functools.partial(cls, **dict(spec.sampler_args))


def _bound(entry: Any, registry: Mapping[str, Callable[[], Any]], kind: str):
    entry = _plain(entry)
    if isinstance(entry, str):
        return resolve(entry, registry=registry, kind=kind)
    if (
        isinstance(entry, Mapping)
        and set(entry) <= {"name", "args"}
        and "name" in entry
    ):
        function = resolve(entry["name"], registry=registry, kind=kind)
        return functools.partial(function, **dict(entry.get("args") or {}))
    raise ValueError(
        f"A {kind} entry is a name, an import path or "
        f"{{'name': ..., 'args': {{...}}}}; got {entry!r}."
    )


def resolve_anchor_filters(spec: ContextSpec) -> list[AnchorFilter]:
    return [_bound(e, ANCHOR_FILTERS, "anchor filter") for e in spec.filters]


def resolve_group_filters(spec: ContextSpec) -> list[GroupFilter]:
    return [_bound(e, GROUP_FILTERS, "group filter") for e in spec.group_filters]
