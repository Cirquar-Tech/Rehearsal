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

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import torch

#: Context metadata: how many chunks this branch has been stepped since its
#: anchor. The env worker advances it after every rollout step; a world model
#: may read it (e.g. to seed each chunk) but does not write it.
ROLLOUT_CHUNK_INDEX = "rollout_chunk_index"
#: Context metadata of an anchor's context when ``offline_data.history_frames``
#: asks for it: ``{camera: uint8 [M, H, W, 3]}``, the recorded frames just
#: before the current (last condition) frame, oldest first, at most
#: ``history_frames`` of them. A world model with a long memory (GigaWorld)
#: encodes its memory from them; contexts after a generated chunk do not carry
#: them. Absent when the current frame is the episode's frame 0.
HISTORY_FRAMES = "history_frames"
#: Context metadata beside :data:`HISTORY_FRAMES`: ``{camera: uint8 [H, W, 3]}``,
#: the episode's frame 0.
FIRST_FRAME = "first_frame"
#: Robot name attached by the context source to every rollout branch. It
#: selects the policy transforms, world-model adapter and reward protocol.
EMBODIMENT = "embodiment"


def clone_nested(obj: Any) -> Any:
    """Deep-copy a nested payload onto the CPU, sharing no storage with ``obj``.

    Tensors take the cheapest route that still guarantees a private CPU copy.
    ``Tensor.cpu()`` already allocates a fresh tensor when the source lives on
    an accelerator, so a ``.cpu().clone()`` would copy the same bytes a second
    time on the host, on every imagined-rollout chunk. A tensor already on the CPU still needs an explicit ``clone()``,
    because there ``.cpu()`` is a no-op that returns the same storage.
    """

    if isinstance(obj, torch.Tensor):
        detached = obj.detach()
        if detached.device.type == "cpu":
            return detached.clone()
        return detached.cpu()
    if isinstance(obj, dict):
        return {key: clone_nested(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [clone_nested(value) for value in obj]
    if isinstance(obj, tuple):
        return tuple(clone_nested(value) for value in obj)
    return copy.deepcopy(obj)


def index_nested(obj: Any, index: int, keepdim: bool = True) -> Any:
    if isinstance(obj, torch.Tensor):
        sliced = obj[index : index + 1] if keepdim else obj[index]
        return sliced.detach().cpu().clone()
    if isinstance(obj, dict):
        return {
            key: index_nested(value, index, keepdim=keepdim)
            for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [copy.deepcopy(obj[index])] if keepdim else copy.deepcopy(obj[index])
    return copy.deepcopy(obj)


def stack_nested(items: list[Any]) -> Any:
    if not items:
        return {}
    first = items[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(items, dim=0)
    if isinstance(first, dict):
        return {key: stack_nested([item[key] for item in items]) for key in first}
    if isinstance(first, list):
        merged: list[Any] = []
        for item in items:
            merged.extend(item)
        return merged
    return items


def batch_signature(value: Any) -> Any:
    """What items must share for :func:`stack_nested` to join them: each
    tensor's device, dtype and shape after the batch axis, by its place in the
    nesting. Lists and other leaves join whatever they hold."""
    if isinstance(value, torch.Tensor):
        return (value.device, value.dtype, tuple(value.shape[1:]))
    if isinstance(value, dict):
        return tuple(
            sorted(
                ((str(key), batch_signature(item)) for key, item in value.items()),
                key=lambda pair: pair[0],
            )
        )
    return None


@dataclass(frozen=True)
class DecodedChunk:
    """What an embodiment adapter found decoding one predicted chunk.

    Attributes:
        truncations: ``[B]`` bool, the branches whose predicted states the
            embodiment cannot follow; the world model truncates them at the
            end of this chunk. ``None`` when every branch decoded.
        stats: Totals for the world model's step metrics
            (``perf/rollout/world_model/<key>``): summed over batches, except
            keys ending in ``_max``, which keep the largest value.
    """

    truncations: torch.Tensor | None = None
    stats: dict[str, float] = field(default_factory=dict)


@dataclass
class WorldModelContext:
    """Reset context sampled from real trajectories for imagined rollout.

    ``condition_actions`` are in the policy's action space, recorded or
    generated alike: each action led from one condition observation to the
    next.
    """

    condition_observations: list[dict[str, Any]] = field(default_factory=list)
    condition_actions: list[Any] = field(default_factory=list)
    task_description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def with_metadata(self, metadata: dict[str, Any]) -> WorldModelContext:
        """The same recorded frames with their own top-level metadata dict.

        Frames and actions are shared: nothing mutates them in place.
        """
        return WorldModelContext(
            condition_observations=self.condition_observations,
            condition_actions=self.condition_actions,
            task_description=self.task_description,
            metadata=dict(metadata),
        )


def context_action_rows(context: WorldModelContext, width: int) -> torch.Tensor:
    """A context's condition actions as one ``[n, width]`` float tensor.

    Each action may carry leading singleton axes; ``n`` is 0 for a context
    with a single observation.
    """
    rows = []
    for action in context.condition_actions:
        row = torch.as_tensor(action).detach().cpu().float()
        rows.append(row.reshape(-1, row.shape[-1])[-1])
    if not rows:
        return torch.empty((0, width))
    return torch.stack(rows).contiguous()


def advance_contexts(
    contexts: list[WorldModelContext],
    policy_actions: torch.Tensor,
    observations: list[dict[str, Any]],
    context_length: int,
) -> list[WorldModelContext]:
    """Each branch's next context after one generated chunk.

    It conditions on the last ``context_length`` generated observations
    ``[B, ...]`` and the policy actions ``[B, P, A]`` between them; step
    counters advance by ``P``.
    """
    policy_actions = torch.as_tensor(policy_actions).detach().cpu()
    start = len(observations) - context_length
    next_contexts = []
    for index, context in enumerate(contexts):
        chunk = policy_actions[index]
        steps = int(chunk.shape[0])
        metadata = dict(context.metadata)
        step_count = int(metadata.get("step_count", 0)) + steps
        metadata["step_count"] = step_count
        if "episode_elapsed_steps" in metadata:
            metadata["episode_elapsed_steps"] = (
                int(metadata["episode_elapsed_steps"]) + steps
            )
        metadata["context_start_step"] = step_count - context_length
        metadata["context_end_step"] = step_count
        next_contexts.append(
            WorldModelContext(
                condition_observations=[
                    index_nested(observation, index, keepdim=False)
                    for observation in observations[start:]
                ],
                condition_actions=[
                    chunk[step].contiguous()
                    for step in range(start + 1, len(observations))
                ],
                task_description=context.task_description,
                metadata=metadata,
            )
        )
    return next_contexts


@dataclass(kw_only=True)
class WorldModelPrediction:
    """One predicted chunk, before the model updates branch contexts.

    ``observations`` stores the predicted observation sequence for the chunk.
    The last item is the boundary observation sent to rollout workers on the
    next policy step.
    """

    observations: list[dict[str, Any]]
    rewards: torch.Tensor | None = None
    terminations: torch.Tensor | None = None
    truncations: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def final_obs(self) -> dict[str, Any]:
        return self.observations[-1]


@dataclass(kw_only=True)
class WorldModelEnvOutput(WorldModelPrediction):
    """A completed rollout chunk, with one next context per input branch."""

    next_contexts: list[WorldModelContext]


__all__ = [
    "EMBODIMENT",
    "FIRST_FRAME",
    "HISTORY_FRAMES",
    "ROLLOUT_CHUNK_INDEX",
    "DecodedChunk",
    "WorldModelContext",
    "WorldModelEnvOutput",
    "WorldModelPrediction",
    "clone_nested",
    "index_nested",
    "stack_nested",
]
