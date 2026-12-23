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

"""The default rollout function: imagined branches from offline anchors.

Each branch runs on its own as a coroutine: policy chunk, world-model chunk,
reward, repeat, until its episode ends or its chunk budget runs out. The
services batch whatever branches are waiting at the same time, so a branch
never waits for the slowest branch of a fixed batch. A group's members start
from one context, built once.

Per branch:

- the branch starts from its context's last condition observation;
- the policy sees the shared observation fields, states mapped into its
  space by the embodiment;
- the reward model scores the chunk unless the world model did;
- the context carries the count of chunks the branch has stepped, which
  seeds the world model's noise;
- when ``algorithm.bootstrap`` is enabled, a branch that did not terminate
  gets the value of its last observation.

A branch waits for its chunk's score only while the reward model is awake
(it shares the generation phase of ``rollout.phases``). Otherwise the chunk's
request waits for the reward model's own phase, so a branch ends on the world
model's flags and the time limit alone. Once every chunk is scored,
:func:`settle_sample` applies the scores and cuts the branch at its first
chunk that ends the episode. No frame depends on its own chunk's reward, so
the settled sample is the one scoring as it goes gives; a reward that ends
episodes (sparse success) only costs the chunks generated past the end.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch

from rehearsal.core.observation import EMBODIMENTS, SUBTASK_DESCRIPTIONS, shared_fields
from rehearsal.core.world_model_io import (
    EMBODIMENT,
    ROLLOUT_CHUNK_INDEX,
    WorldModelContext,
)
from rehearsal.data.anchors import SUBTASK
from rehearsal.rollout.contexts import ContextSource, GroupPlan
from rehearsal.rollout.episode import horizon_truncations, initial_observation
from rehearsal.rollout.sample import ChunkStep, Sample
from rehearsal.services.policy import PolicyAct
from rehearsal.services.reward import RewardScore
from rehearsal.services.world_model import WorldModelStep
from rehearsal.utils.seeding import derive_seed


class PolicyClient(Protocol):
    async def act(
        self, observation: dict[str, Any], *, sampling_seed: int | None = None
    ) -> PolicyAct: ...

    async def value(self, observation: dict[str, Any]) -> torch.Tensor: ...


class WorldModelSteps(Protocol):
    async def step(
        self,
        context: WorldModelContext,
        policy_actions: torch.Tensor,
        *,
        branch_id: str,
        seed: int,
    ) -> WorldModelStep: ...


class RewardClient(Protocol):
    """Takes a chunk's request now; its score comes as soon as the reward
    model is ``awake`` (:class:`~rehearsal.services.reward.RewardService`)."""

    awake: bool

    async def request(
        self,
        *,
        observation: dict[str, Any],
        policy_actions: torch.Tensor,
        step: WorldModelStep,
        context: WorldModelContext,
    ) -> asyncio.Future[RewardScore]: ...


@dataclass(frozen=True)
class EmbodimentOptions:
    """Branch limits and recorded frame size for one robot.

    Attributes:
        max_chunks: Chunk budget of a branch.
        max_episode_steps: Time limit for contexts without a recorded
            horizon; ``0`` for none.
        video_view_size: Resize the recorded frame to this (height, width)
            for videos. ``None`` keeps its original size.
        video_fps: Frame rate of this robot's recorded and generated frames.
    """

    max_chunks: int
    max_episode_steps: int
    video_view_size: tuple[int, int] | None
    video_fps: int


@dataclass(frozen=True)
class EmbodimentRollout:
    """One robot's rollout options and native-to-policy state transform."""

    options: EmbodimentOptions
    policy_states: Callable[[dict[str, Any]], Any] | None = None


@dataclass
class RolloutEnv:
    """What an imagined rollout runs on.

    Attributes:
        source: Builds each group's starting context.
        policy: The rollout policy.
        world_model: The world model.
        reward: The reward model; ``None`` if the world model scores.
        embodiments: Branch settings and state transforms by robot name.
        bootstrap: Ask the critic for the value after a branch's last chunk.
        use_sampling_seed: Give each action request a branch- and chunk-specific seed.
        observers: Called after every chunk (videos, transition dumps).
        pending: Per uid of a branch whose chunks wait for their scores, a
            :class:`PendingChunk` per chunk (``None`` for a chunk already
            scored), for :func:`settle_sample`.
    """

    source: ContextSource
    policy: PolicyClient
    world_model: WorldModelSteps
    reward: RewardClient | None
    embodiments: Mapping[str, EmbodimentRollout]
    bootstrap: bool = False
    observers: list[ChunkObserver] = field(default_factory=list)
    pending: dict[str, list[PendingChunk | None]] = field(default_factory=dict)
    use_sampling_seed: bool = False
    _builds: ThreadPoolExecutor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Sources read files and keep caches; one build at a time.
        self._builds = ThreadPoolExecutor(max_workers=1, thread_name_prefix="context")

    def for_context(self, context: WorldModelContext) -> EmbodimentRollout:
        """Return the settings and state transform of the branch's robot."""
        return self.embodiments[context.metadata[EMBODIMENT]]

    async def build(self, plan: GroupPlan) -> WorldModelContext:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._builds, self.source.build, plan.anchor)

    def policy_observation(
        self, observation: dict[str, Any], context: WorldModelContext
    ) -> dict[str, Any]:
        """Include the branch's robot and any subtask its reward window judges."""
        policy_states = self.for_context(context).policy_states
        if policy_states is not None and "states" in observation:
            observation = {**observation, "states": policy_states(observation)}
        subtask = context.metadata.get(SUBTASK)
        if subtask is not None:
            observation = {
                **observation,
                SUBTASK_DESCRIPTIONS: [f"{subtask['key']} (goal: {subtask['goal']})"],
            }
        return {
            **shared_fields(observation),
            EMBODIMENTS: [context.metadata[EMBODIMENT]],
        }

    def close(self) -> None:
        self._builds.shutdown(wait=True)


@dataclass(frozen=True)
class ChunkEnd:
    """A chunk's rewards ``[W]`` and how it ended the episode.

    Attributes:
        rewards: Per-action rewards ``[W]``, float32.
        terminations: Per-action terminations ``[W]``.
        truncations: Per-action truncations ``[W]``.
    """

    rewards: torch.Tensor
    terminations: torch.Tensor
    truncations: torch.Tensor

    @property
    def terminated(self) -> bool:
        return bool(self.terminations.any())

    @property
    def truncated(self) -> bool:
        return bool(self.truncations.any())


@dataclass(frozen=True)
class PendingChunk:
    """A chunk of a branch waiting for its score, and its end until then.

    Attributes:
        score: The future of the reward model's score.
        end: The rewards (zero) and flags without the reward model's verdict.
    """

    score: asyncio.Future[RewardScore]
    end: ChunkEnd


@dataclass(frozen=True)
class ChunkRecord:
    """Everything one chunk of one branch saw and produced, for observers.

    Attributes:
        plan: The branch's group.
        member: The branch's index in its group.
        chunk: The chunk's index in the branch.
        options: The branch's resolved robot settings.
        context: The context the chunk started from.
        observation: The observation the chunk started from.
        policy_observation: What the policy saw of it.
        act: The policy's chunk.
        imagined: The world model's chunk.
        score: The reward model's score, if it scored (``None`` while the
            score waits for the reward model's phase).
        end: The chunk's rewards and episode flags (before the reward
            model's verdict while its score waits).
    """

    plan: GroupPlan
    member: int
    chunk: int
    options: EmbodimentOptions
    context: WorldModelContext
    observation: dict[str, Any]
    policy_observation: dict[str, Any]
    act: PolicyAct
    imagined: WorldModelStep
    score: RewardScore | None
    end: ChunkEnd


class ChunkObserver(Protocol):
    """Sees every chunk as it finishes. Called on the event loop: keep it
    quick, and copy what it keeps (the observation tensors are shared)."""

    def on_chunk(self, record: ChunkRecord) -> None: ...


def _either(
    first: torch.Tensor | None, second: torch.Tensor | None
) -> torch.Tensor | None:
    """Terminations of either source; ``None`` when neither judged."""
    if first is None or second is None:
        return second if first is None else first
    return first.bool() | second.bool()


def chunk_end(
    step: WorldModelStep,
    score: RewardScore | None,
    *,
    context: WorldModelContext,
    width: int,
    max_episode_steps: int,
    deferred: bool = False,
) -> ChunkEnd:
    """The chunk's rewards and how it ends the episode.

    A world model that returns rewards scores its own chunk, and its
    terminations end the episode. Otherwise the reward model scores, and its
    terminations and the world model's both end the episode. The world
    model's truncations and the context's time limit truncate it.

    Args:
        step: The branch's world-model chunk.
        score: The reward model's score, if it scored.
        context: The context the chunk started from.
        width: Actions in the chunk.
        max_episode_steps: Time limit for contexts without a recorded horizon.
        deferred: The reward model scores later: zero rewards and only the
            world model's terminations for now (:func:`settle_end`).
    """
    if step.rewards is not None:
        rewards, terminations = step.rewards, step.terminations
    elif deferred:
        rewards, terminations = torch.zeros(width), step.terminations
    else:
        rewards = score.rewards
        terminations = _either(score.terminations, step.terminations)
    truncations = horizon_truncations(
        [context], chunk_width=width, max_episode_steps=max_episode_steps
    )[0]
    if step.truncations is not None:
        truncations = truncations | step.truncations.bool()
    return ChunkEnd(
        rewards=rewards.float(),
        terminations=(
            torch.zeros(width, dtype=torch.bool)
            if terminations is None
            else terminations.bool()
        ),
        truncations=truncations.bool(),
    )


def verdict_valid(score: RewardScore, end: ChunkEnd) -> bool:
    """Whether a chunk's reward verdict counts for training.

    It must be valid, and final if the branch ends with the chunk: a verdict
    still pending then (a reward window cut short, for example by a branch the
    world model truncates) is never given.
    """
    return score.valid and not (score.pending and (end.terminated or end.truncated))


def settle_end(provisional: ChunkEnd, score: RewardScore) -> ChunkEnd:
    """A deferred chunk's end once scored: what :func:`chunk_end` gives with
    the score (the reward model's terminations join the world model's)."""
    return ChunkEnd(
        rewards=score.rewards.float(),
        terminations=_either(provisional.terminations, score.terminations),
        truncations=provisional.truncations,
    )


def settle_sample(sample: Sample, chunks: Sequence[PendingChunk | None]) -> Sample:
    """Apply the scores of a branch's waiting chunks, now given, and cut it at
    its first chunk that ends the episode.

    Args:
        sample: The branch as generated while the reward model slept.
        chunks: Its :class:`PendingChunk` per step, ``None`` for a step
            already scored.
    """
    steps: list[ChunkStep] = []
    info: list[dict[str, Any]] = []
    for step, record, recorded_info in zip(
        sample.steps, chunks, sample.metadata["reward_info"], strict=True
    ):
        if record is None:
            steps.append(step)
            info.append(recorded_info)
        else:
            score = record.score.result()
            end = settle_end(record.end, score)
            steps.append(
                dataclasses.replace(
                    step,
                    reward=float(end.rewards.sum()),
                    terminated=end.terminated,
                    truncated=end.truncated,
                    reward_valid=verdict_valid(score, end),
                )
            )
            info.append(dict(score.aux))
        if steps[-1].ended:
            break
    # Only a terminal can end a branch early: truncations were known while
    # generating. Nothing bootstraps from a terminal.
    bootstrap = None if steps[-1].terminated else sample.bootstrap_value
    return dataclasses.replace(
        sample,
        steps=steps,
        bootstrap_value=bootstrap,
        metadata={**sample.metadata, "reward_info": info},
    )


def branch_uid(plan: GroupPlan, member: int) -> str:
    return f"{plan.group_id[0]}-{plan.group_id[1]}-{member}"


async def run_branch(
    env: RolloutEnv, plan: GroupPlan, member: int, context: WorldModelContext
) -> Sample:
    """Roll out member ``member`` of ``plan`` from ``context``."""
    uid = branch_uid(plan, member)
    observation = initial_observation(context)
    options = env.for_context(context).options
    steps: list[ChunkStep] = []
    reward_info: list[dict[str, Any]] = []
    records: list[PendingChunk | None] = []
    for chunk in range(int(options.max_chunks)):
        policy_observation = env.policy_observation(observation, context)
        if env.use_sampling_seed:
            seed = derive_seed("action", plan.seeds[member], chunk)
            act = await env.policy.act(policy_observation, sampling_seed=seed)
        else:
            act = await env.policy.act(policy_observation)
        imagined = await env.world_model.step(
            context, act.actions, branch_id=uid, seed=int(plan.seeds[member])
        )
        score = None
        waiting = None
        if imagined.rewards is None:
            if env.reward is None:
                raise RuntimeError(
                    "The world model returned no rewards and no reward model is set."
                )
            request = {
                "observation": observation,
                "policy_actions": act.actions,
                "step": imagined,
                "context": context,
            }
            future = await env.reward.request(**request)
            if env.reward.awake:
                score = await future
            else:
                waiting = future
        end = chunk_end(
            imagined,
            score,
            context=context,
            width=int(act.actions.shape[0]),
            max_episode_steps=int(options.max_episode_steps),
            deferred=waiting is not None,
        )
        records.append(None if waiting is None else PendingChunk(waiting, end))
        steps.append(
            ChunkStep(
                policy_inputs=act.policy_inputs,
                actions=act.actions,
                logprob=act.logprob,
                value=act.value,
                reward=float(end.rewards.sum()),
                terminated=end.terminated,
                truncated=end.truncated,
                policy_version=int(act.version),
                reward_valid=True if score is None else verdict_valid(score, end),
            )
        )
        reward_info.append({} if score is None else dict(score.aux))
        if env.observers:
            record = ChunkRecord(
                plan=plan,
                member=member,
                chunk=chunk,
                options=options,
                context=context,
                observation=observation,
                policy_observation=policy_observation,
                act=act,
                imagined=imagined,
                score=score,
                end=end,
            )
            for observer in env.observers:
                observer.on_chunk(record)
        stepped = int(context.metadata.get(ROLLOUT_CHUNK_INDEX, 0)) + 1
        context = imagined.next_context.with_metadata(
            {**imagined.next_context.metadata, ROLLOUT_CHUNK_INDEX: stepped}
        )
        observation = imagined.observations[-1]
        if end.terminated or end.truncated:
            break
    bootstrap = None
    if env.bootstrap and not steps[-1].terminated:
        bootstrap = await env.policy.value(env.policy_observation(observation, context))
    if any(record is not None for record in records):
        env.pending[uid] = records
    return Sample(
        uid=uid,
        group=tuple(plan.group_id),
        member=int(member),
        task_id=int(plan.anchor.task_id),
        steps=steps,
        bootstrap_value=bootstrap,
        metadata={
            "anchor": plan.anchor.key,
            "task": plan.anchor.task,
            "group_id": list(plan.group_id),
            "seed": int(plan.seeds[member]),
            "tags": dict(plan.tags),
            "reward_info": reward_info,
        },
        embodiment=plan.anchor.embodiment,
    )


async def run_group(env: RolloutEnv, plan: GroupPlan) -> list[Sample]:
    """Roll out every member of a group from one context."""
    context = await env.build(plan)
    return list(
        await asyncio.gather(
            *(
                run_branch(env, plan, member, context.with_metadata(context.metadata))
                for member in range(plan.size)
            )
        )
    )


async def imagined_rollout(
    env: RolloutEnv, plans: Sequence[GroupPlan]
) -> list[list[Sample]]:
    """Roll out every group concurrently; one sample list per plan, in order."""
    return list(await asyncio.gather(*(run_group(env, plan) for plan in plans)))
