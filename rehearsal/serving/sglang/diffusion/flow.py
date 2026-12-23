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

"""Flow-matching streams stepped by SGLang schedulers.

A world model may denoise several modalities together (video latents and
native states, for example), each with its own clean entries that must keep
their values (condition frames, masked fields). Every :class:`FlowStream` owns a
private copy of the pipeline's SGLang scheduler, because an SGLang scheduler
advances its step index on every ``step`` call; :func:`sample` evaluates the
model once per step for all streams and steps each stream with its own copy.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

import torch


@dataclass
class FlowStream:
    """One denoised modality.

    Attributes:
        latents: The current latents.
        scheduler: A private scheduler instance with its timesteps set.
        restore: Returns stepped latents with their clean entries restored;
            ``None`` keeps them as stepped.
    """

    latents: torch.Tensor
    scheduler: Any
    restore: Optional[Callable[[torch.Tensor], torch.Tensor]] = None


def uniform_sigmas(num_inference_steps: int) -> list[float]:
    """The pre-shift grid ``linspace(1, 0, N + 1)[:-1]`` of Wan flow matching.

    SGLang's ``FlowMatchEulerDiscreteScheduler`` applies its ``shift`` to these
    sigmas and appends the terminal zero, the schedule Wan models (and Saros)
    train and sample with. The grid comes from ``torch.linspace``; NumPy's
    float32 ``linspace`` differs from it in the last bit for some step counts.

    Raises:
        ValueError: ``num_inference_steps`` is not a positive integer.
    """
    if isinstance(num_inference_steps, bool) or int(num_inference_steps) < 1:
        raise ValueError("num_inference_steps must be a positive integer")
    return torch.linspace(1.0, 0.0, int(num_inference_steps) + 1)[:-1].tolist()


def stream_schedulers(
    template: Any,
    count: int,
    *,
    shift: float,
    sigmas: Optional[Sequence[float]] = None,
    num_inference_steps: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> list[Any]:
    """Independent copies of ``template`` set to one shifted schedule.

    Give either explicit pre-shift ``sigmas`` (Wan flow matching:
    :func:`uniform_sigmas`) or ``num_inference_steps``, which keeps the
    scheduler's own grid (SGLang's ``FlowUniPCMultistepScheduler`` spaces it
    between its training ``sigma_max`` and ``sigma_min``).

    Args:
        template: The pipeline's loaded scheduler; it is not modified.
        count: Number of copies (one per stream).
        shift: Timestep shift.
        sigmas: Pre-shift sigmas in the type the scheduler takes (a list for
            ``FlowMatchEulerDiscreteScheduler``, a NumPy array for
            ``FlowUniPCMultistepScheduler``).
        num_inference_steps: Steps of the scheduler's own grid.
        device: Device of the timesteps and sigmas.

    Raises:
        ValueError: Not exactly one of ``sigmas`` and ``num_inference_steps``
            is given.
    """
    if (sigmas is None) == (num_inference_steps is None):
        raise ValueError("give exactly one of sigmas and num_inference_steps")
    schedulers = []
    for _ in range(count):
        scheduler = copy.deepcopy(template)
        scheduler.set_shift(float(shift))
        if sigmas is None:
            scheduler.set_timesteps(int(num_inference_steps), device=device)
        else:
            scheduler.set_timesteps(sigmas=sigmas, device=device)
        schedulers.append(scheduler)
    return schedulers


def sample(
    streams: Mapping[str, FlowStream],
    timesteps: Sequence[torch.Tensor],
    velocity: Callable[
        [int, torch.Tensor, Mapping[str, torch.Tensor]], Mapping[str, torch.Tensor]
    ],
) -> dict[str, torch.Tensor]:
    """Denoise every stream over ``timesteps`` with one model call per step.

    Args:
        streams: The streams by name.
        timesteps: The schedule's timesteps (one of the streams' schedulers').
        velocity: ``velocity(step_index, timestep, latents)`` returns one
            prediction per stream name for the current latents.

    Returns:
        The final latents by stream name.
    """
    for index, timestep in enumerate(timesteps):
        current = {name: stream.latents for name, stream in streams.items()}
        predictions = velocity(index, timestep, current)
        missing = set(streams) - set(predictions)
        if missing:
            raise RuntimeError(f"the model predicted no velocity for {sorted(missing)}")
        for name, stream in streams.items():
            stepped = stream.scheduler.step(
                predictions[name], timestep, stream.latents, return_dict=False
            )[0]
            stream.latents = (
                stepped if stream.restore is None else stream.restore(stepped)
            )
    return {name: stream.latents for name, stream in streams.items()}
