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

"""How one imagined chunk ends an episode: step tensors and horizons.

Pure functions on ``[B, W]`` step tensors (``W`` actions per chunk) and branch
contexts, used by the rollout function and the services.
"""

from __future__ import annotations

from typing import Any

import torch

from rehearsal.core.world_model_io import WorldModelContext


def step_tensor(
    value: torch.Tensor, *, width: int, dtype: torch.dtype, name: str
) -> torch.Tensor:
    """A model's per-step output as ``[B, width]`` on the CPU.

    Accepts ``[]``, ``[B]``, ``[B, 1]`` (broadcast to the chunk), ``[B, width]``,
    ``[B, width, 1]`` and other batch-major shapes that flatten to ``width``.
    """
    tensor = value.detach().cpu().to(dtype=dtype)
    if tensor.ndim == 0:
        tensor = tensor.reshape(1, 1)
    elif tensor.ndim == 1:
        tensor = tensor.unsqueeze(-1)
    elif tensor.ndim == 3 and tensor.shape[-1] == 1:
        tensor = tensor.squeeze(-1)
    elif tensor.ndim > 2:
        tensor = tensor.reshape(tensor.shape[0], -1)
    if tensor.ndim != 2:
        raise RuntimeError(
            f"Model-based {name} tensor must have batch-major shape [B, W], "
            f"got {tuple(tensor.shape)}."
        )
    current = int(tensor.shape[-1])
    if current == int(width):
        return tensor.contiguous()
    if current == 1 and int(width) > 1:
        return tensor.expand(-1, int(width)).clone().contiguous()
    raise RuntimeError(
        f"Expected model-based {name} width {width}, got width {current}."
    )


def reward_tensor(value: torch.Tensor, *, width: int, name: str) -> torch.Tensor:
    """A reward model's per-step output as ``[B, width]`` on the CPU.

    Stricter than :func:`step_tensor`: a reward model must score every action
    of the chunk, so only ``[B, width]``, ``[B, width, 1]`` and (for a chunk
    of one action) ``[B]`` are accepted.
    """
    tensor = value.detach().cpu()
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(-1)
    if tensor.ndim == 3 and tensor.shape[-1] == 1:
        tensor = tensor.squeeze(-1)
    if tensor.ndim != 2 or int(tensor.shape[-1]) != int(width):
        raise RuntimeError(
            f"Reward model must return chunk-shaped {name} with shape [B, {width}], "
            f"got {tuple(tensor.shape)}."
        )
    return tensor.contiguous()


def initial_observation(context: WorldModelContext) -> dict[str, Any]:
    """The observation a branch starts from: the context's last condition
    observation, with the context's instruction if it carries none.

    A shallow copy: only the task description key may be added.
    """
    observation = dict(context.condition_observations[-1])
    if "task_descriptions" not in observation:
        observation["task_descriptions"] = [context.task_description]
    return observation


def context_step_count(context: WorldModelContext) -> int:
    """Policy actions taken since the branch's anchor."""
    return int(context.metadata.get("step_count", 0))


def horizon_truncations(
    contexts: list[WorldModelContext], *, chunk_width: int, max_episode_steps: int
) -> torch.Tensor:
    """``[B, chunk_width]`` time-limit truncations of the chunk each context starts.

    A context source that records an episode horizon gives the episode's time
    limit (``episode_horizon["max_episode_steps"]``, ``None`` for none, as for
    a realworld success): the chunk that reaches it is truncated at its end.
    Without a horizon, ``max_episode_steps > 0`` truncates every action at or
    past the limit.
    """
    truncations = torch.zeros(len(contexts), int(chunk_width), dtype=torch.bool)
    for index, context in enumerate(contexts):
        horizon = context.metadata.get("episode_horizon")
        if horizon is not None:
            limit = horizon["max_episode_steps"]
            if limit is not None:
                elapsed = context.metadata["episode_elapsed_steps"]
                truncations[index, -1] = elapsed + int(chunk_width) >= limit
            continue
        if int(max_episode_steps) > 0:
            offsets = torch.arange(1, int(chunk_width) + 1, dtype=torch.long)
            truncations[index] = context_step_count(context) + offsets >= int(
                max_episode_steps
            )
    return truncations
