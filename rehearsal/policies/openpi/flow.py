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

"""Flow-matching sampling of the pi0.5 action expert, without the model.

An action chunk is denoised from ``x_1 ~ N(0, I)`` at time 1 to ``x_0`` at
time 0 in ``steps`` uniform Euler steps (``schedule``). The expert predicts a
velocity ``v`` at the current time ``t``; with ``delta = t - t_next`` the
step's clean and noise estimates are ``x0 = x - v t`` and ``x1 = x + v (1 -
t)``, and the next sample is drawn from a Gaussian around their weighted sum:

- ODE step: weights ``1 - t_next`` and ``t_next``, standard deviation 0;
- SDE step (flow-SDE): the noise weight loses ``sigma^2 delta / (2 t)`` and
  the standard deviation is ``sigma sqrt(delta)``, with ``sigma = noise_level
  sqrt(t / (1 - t))`` (the first step uses the second time in ``1 - t``).

During rollout one step of each chunk is an SDE step (:func:`sde_step`) and
its Gaussian log-density is the chunk's log-probability; every other step is
an ODE step. Evaluation uses ODE steps only. The operation order is kept
fixed: reordering the floating-point operations changes the sampled actions
in their last bits.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from functools import partial

import torch

from rehearsal.utils.seeding import derive_seed


class RolloutRNG:
    """An engine's persistent streams or private streams for one seeded batch."""

    def __init__(self, seed: int):
        self._step = torch.Generator().manual_seed(derive_seed("sde", seed))
        self._noise_seed = derive_seed("action_noise", seed)
        self._noise: dict[torch.device, torch.Generator] = {}

    def for_batch(
        self,
        shape: tuple[int, int, int],
        device: torch.device,
        sampling_seeds: list[int] | None,
        *,
        draws: int,
    ) -> tuple[torch.Generator, Iterator[torch.Tensor]]:
        """Return the shared SDE step generator and successive noise batches.

        The engine's batch generator lives on the sampling device, which is
        chosen after model construction. Requests with seeds use neither
        engine stream. Reordering those requests preserves the shared step
        and each row's own sequence of draws.
        """
        normal = partial(torch.normal, 0.0, 1.0, dtype=torch.float32, device=device)
        if sampling_seeds is None:
            if device not in self._noise:
                self._noise[device] = torch.Generator(device).manual_seed(
                    self._noise_seed
                )
            return self._step, (
                normal(size=shape, generator=self._noise[device]) for _ in range(draws)
            )

        if len(sampling_seeds) != shape[0]:
            raise ValueError("Expected one sampling seed per action row.")
        batch_seed = derive_seed("batch_sde", *sorted(sampling_seeds))
        # Generate each row's whole chain in one launch, then iterate over
        # denoise steps with the same [rows, horizon, dim] layout as usual.
        rows = [
            normal(
                size=(draws, *shape[1:]),
                generator=torch.Generator(device).manual_seed(seed),
            )
            for seed in sampling_seeds
        ]
        return torch.Generator().manual_seed(batch_seed), iter(torch.stack(rows, dim=1))


def schedule(steps: int, device: torch.device | str) -> torch.Tensor:
    """The ``steps + 1`` times ``1, ..., 1 / steps, 0``."""
    times = torch.linspace(1, 1 / steps, steps, device=device)
    return torch.cat([times, torch.tensor([0.0], device=device)])


def sde_sigmas(times: torch.Tensor, noise_level: torch.Tensor) -> torch.Tensor:
    """Each step's flow-SDE ``sigma`` (``steps`` values)."""
    denominator = torch.where(times == 1, times[1], times)
    return noise_level * torch.sqrt(times / (1 - denominator))[:-1]


def sde_step(
    steps: int, *, ignore_last: bool, generator: torch.Generator | None = None
) -> int:
    """The step a rollout chunk samples stochastically, from torch's CPU
    generator (so seeds reproduce it; GPU noise draws are unaffected).
    ``ignore_last`` keeps the final step deterministic."""
    return int(
        torch.randint(0, steps - 1 if ignore_last else steps, (), generator=generator)
    )


def transition(
    x_t: torch.Tensor,
    velocity: torch.Tensor,
    times: torch.Tensor,
    index: torch.Tensor,
    sigmas: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The mean and standard deviation of the next sample of each row.

    Args:
        x_t: Current samples ``[B, H, A]``.
        velocity: The expert's velocity at ``times[index]``, like ``x_t``.
        times: :func:`schedule`.
        index: Each row's step ``[B]``.
        sigmas: :func:`sde_sigmas` for an SDE step, ``None`` for an ODE step.
    """
    t = times[index][:, None, None].expand_as(x_t)
    delta = (times[index] - times[index + 1])[:, None, None].expand_as(x_t)
    clean = x_t - velocity * t
    noise = x_t + velocity * (1 - t)
    clean_weight = 1 - (t - delta)
    if sigmas is None:
        noise_weight = t - delta
        std = torch.zeros_like(t)
    else:
        sigma = sigmas[index][:, None, None].expand_as(x_t)
        noise_weight = t - delta - sigma**2 * delta / (2 * t)
        std = torch.sqrt(delta) * sigma
    return clean * clean_weight + noise * noise_weight, std


def gaussian_logprob(
    sample: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    """Per-element ``log N(sample; mean, std)``; 0 where ``std`` is not a
    positive scale (an ODE step's 0, or a negative or NaN value)."""
    degenerate = ~(std > 0)
    scale = torch.where(degenerate, torch.ones_like(std), std)
    constant = -torch.log(scale) - 0.5 * torch.log(
        2 * math.pi * torch.ones_like(sample)
    )
    logprob = constant + -0.5 * torch.pow((sample - mean) / scale, 2)
    return torch.where(degenerate, torch.zeros_like(logprob), logprob)
