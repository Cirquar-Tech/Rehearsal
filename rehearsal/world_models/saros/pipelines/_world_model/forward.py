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

"""Training forward pass and diffusion-noise helpers."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ...models.wan_video_dit import WanModel


def _per_sample_condition_latent_length(value, latent_lengths):
    """Broadcast or validate one clean-prefix length per sample."""

    num_samples = len(latent_lengths)
    if value is None:
        raise ValueError(
            "condition_latent_length must preserve a non-empty clean prefix and "
            "leave at least one future latent"
        )
    if isinstance(value, torch.Tensor):
        lengths = (
            [int(value)]
            if value.ndim == 0
            else [int(entry) for entry in value.reshape(-1).tolist()]
        )
    elif isinstance(value, (list, tuple)):
        lengths = [int(entry) for entry in value]
    else:
        lengths = [int(value)]
    if len(lengths) == 1:
        lengths = lengths * num_samples
    if len(lengths) != num_samples:
        raise ValueError(
            "condition_latent_length must be scalar or provide one entry per "
            f"sample, got {len(lengths)} for {num_samples} samples"
        )
    if any(
        not 1 <= length < latent_length
        for length, latent_length in zip(lengths, latent_lengths)
    ):
        raise ValueError(
            "condition_latent_length must preserve a non-empty clean prefix and "
            "leave at least one future latent"
        )
    return lengths


def saros_forward(
    dit: WanModel,
    *,
    latents: Any,
    timestep: torch.Tensor,
    actions: torch.Tensor,
    action_valid_mask: torch.Tensor,
    embodiment_id: Optional[torch.Tensor] = None,
    action_timestamps: Optional[torch.Tensor] = None,
    condition_latent_length: Optional[int] = None,
    fps: Optional[Union[float, torch.Tensor]] = None,
    action_kv_cache: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
    context: Optional[Any] = None,
    view_embeddings: Optional[Any] = None,
    states: Any = None,
    state_valid_mask: Any = None,
    state_timestamps: Any = None,
    state_context: Any = None,
    condition_state_length: Any = None,
    state_timestep: Any = None,
    **kwargs,
) -> torch.Tensor:
    """Run one denoiser step with the clean-prefix and action contracts.

    ``latents`` is either dense ``[B,V,C,L,H,W]`` or a sequence of
    ``[V,C,L,H,W]`` samples. Views share sample-global visual self-attention;
    ``context`` retains a separate text sequence per view.
    """

    packed = isinstance(latents, (list, tuple))
    if packed:
        if not latents:
            raise ValueError("a packed world-model batch must not be empty")
        ranks = {int(sample.ndim) for sample in latents}
        if ranks != {5}:
            first_shape = tuple(latents[0].shape) if latents else ()
            raise ValueError(
                f"packed world-model latents must be [V,C,L,H,W]; first shape is {first_shape}."
            )
        for index, sample in enumerate(latents):
            if sample.shape[0] < 1:
                raise ValueError("every sample must retain at least one view")
        latent_lengths = [int(sample.shape[2]) for sample in latents]
    else:
        if latents.ndim != 6:
            raise ValueError(
                f"world-model latents must have shape [B,V,C,L,H,W], got {tuple(latents.shape)}."
            )
        if latents.shape[1] < 1:
            raise ValueError("every sample must retain at least one view")
        latent_lengths = [int(latents.shape[3])] * int(latents.shape[0])

    condition_latent_length = _per_sample_condition_latent_length(
        condition_latent_length, latent_lengths
    )
    if not packed and len(set(condition_latent_length)) > 1:
        raise ValueError(
            "a dense world-model batch shares one clean prefix; pass packed "
            "latents to mix condition_latent_length within a batch"
        )
    if embodiment_id is None:
        raise ValueError("embodiment_id is required")
    return dit(
        x=list(latents) if packed else latents,
        timestep=timestep,
        context=context,
        view_embeddings=view_embeddings,
        actions=actions,
        action_valid_mask=action_valid_mask,
        embodiment_id=embodiment_id,
        action_timestamps=action_timestamps,
        condition_latent_length=(
            condition_latent_length if packed else condition_latent_length[0]
        ),
        fps=fps,
        action_kv_cache=action_kv_cache,
        **(
            {
                "states": states,
                "state_valid_mask": state_valid_mask,
                "state_timestamps": state_timestamps,
                "state_context": state_context,
                "condition_state_length": condition_state_length,
                "state_timestep": state_timestep,
            }
            if states is not None
            else {}
        ),
    )


def _per_sample_seeds(seed: Any) -> Optional[list[int]]:
    """Return validated per-sample seeds, or None for one batch seed."""
    if seed is None or isinstance(seed, (str, bytes)) or not isinstance(seed, Sequence):
        return None
    if not seed or any(
        isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0
        for value in seed
    ):
        raise ValueError("per-sample diffusion seeds must be nonnegative integers")
    return [int(value) for value in seed]


def _diffusion_noise(
    shapes: Sequence[Tuple[int, ...]],
    seed: Union[int, Sequence[int], None],
    rand_device: Union[str, torch.device],
) -> list[torch.Tensor]:
    """Draw float32 initial noise for each batch-leading shape, in order.

    One integer (or None) drives a single generator over the whole batch. A
    sequence holds one seed per sample: each sample draws its slice of every
    shape from its own generator, exactly as a B=1 call with that seed would.
    """
    seeds = _per_sample_seeds(seed)
    if seeds is None:
        generator = (
            None
            if seed is None
            else torch.Generator(device=rand_device).manual_seed(int(seed))
        )
        return [
            torch.randn(
                shape, generator=generator, device=rand_device, dtype=torch.float32
            )
            for shape in shapes
        ]
    if any(shape[0] != len(seeds) for shape in shapes):
        raise ValueError(
            "per-sample seeds must provide exactly one seed per batch sample"
        )
    samples = []
    for value in seeds:
        generator = torch.Generator(device=rand_device).manual_seed(value)
        samples.append(
            [
                torch.randn(
                    (1, *shape[1:]),
                    generator=generator,
                    device=rand_device,
                    dtype=torch.float32,
                )
                for shape in shapes
            ]
        )
    return [torch.cat(parts, dim=0) for parts in zip(*samples)]
