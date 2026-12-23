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

"""Batched GigaWorld conditioning, denoising and memory updates.

One call predicts a chunk for every branch of a batch: from the current frame
of each view, the most recent native states, the next action rows (for
fixed-base arms also the observed EEF poses they are relative to), the task
text and the latent memory, the model returns the following frames, their native
states and the updated memory. Branches are denoised together; every branch
uses its own noise seed, so a branch's result does not depend on the others.

Per chunk:

1. The views are tiled left to right into one image. The current frame is VAE
   encoded as the window's first latent, which stays clean (timestep 0).
2. The action rows are rendered into a control video (current frame plus one
   frame per row, :mod:`rehearsal.world_models.gigaworld.control`) and VAE encoded as the control
   latents.
3. Condition states (left-padded to ``condition_states`` with masked rows) are
   clean state tokens; one noised state token follows per predicted frame.
4. UniPC (GigaWorld's released settings, no guidance) denoises the window's
   future latents and the future state tokens jointly.
5. The window is decoded as one clip and its first frame dropped; the future
   latents are appended to the memory.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from .components.state import StateInputs
from .components.transformer import LatentMemory
from .control import ControlSpec
from .memory import append_history, assemble_memory, empty_memory

#: GigaWorld-1's released ``scheduler_config.json`` (diffusers UniPCMultistepScheduler).
UNIPC_SETTINGS = {
    "num_train_timesteps": 1000,
    "beta_start": 0.0001,
    "beta_end": 0.02,
    "beta_schedule": "linear",
    "solver_order": 2,
    "prediction_type": "flow_prediction",
    "thresholding": False,
    "dynamic_thresholding_ratio": 0.995,
    "sample_max_value": 1.0,
    "predict_x0": True,
    "solver_type": "bh2",
    "lower_order_final": True,
    "disable_corrector": [],
    "solver_p": None,
    "use_karras_sigmas": False,
    "use_exponential_sigmas": False,
    "use_beta_sigmas": False,
    "use_flow_sigmas": True,
    "flow_shift": 5.0,
    "timestep_spacing": "linspace",
    "steps_offset": 0,
    "final_sigmas_type": "zero",
    "rescale_betas_zero_snr": False,
}


def _render_controls(
    spec: ControlSpec,
    states: np.ndarray,
    actions: np.ndarray,
    references: np.ndarray | None,
) -> np.ndarray:
    """Every branch's control video ``[B, V, P + 1, H, W, 3]``, rendered in parallel.

    Branches render independently in threads (NumPy releases the GIL in the
    per-pixel work), so the result equals rendering them one by one.
    """
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - not Linux
        cpus = os.cpu_count() or 1
    rows = [None] * len(states) if references is None else list(references)
    workers = max(1, min(len(states), cpus))
    if workers == 1:
        return np.stack(
            [spec.render(s, a, r) for s, a, r in zip(states, actions, rows)]
        )
    with ThreadPoolExecutor(workers, thread_name_prefix="gigaworld-render") as pool:
        return np.stack(list(pool.map(spec.render, states, actions, rows)))


def tile_views(frames: torch.Tensor) -> torch.Tensor:
    """``[B, V, T, H, W, 3]`` views to ``[B, T, H, V * W, 3]``, left to right."""
    batch, views, time, height, width, channels = frames.shape
    return frames.permute(0, 2, 3, 1, 4, 5).reshape(
        batch, time, height, views * width, channels
    )


def untile_views(frames: torch.Tensor, views: int) -> torch.Tensor:
    """Inverse of :func:`tile_views`."""
    batch, time, height, tiled, channels = frames.shape
    return frames.reshape(batch, time, height, views, tiled // views, channels).permute(
        0, 3, 1, 2, 4, 5
    )


@dataclass(frozen=True)
class ChunkRequest:
    """A validated chunk request of one batch (:meth:`GigaWorldPipeline.prepare_chunk`).

    Attributes:
        embodiment_id: Registry row of the batch's embodiment.
        frames: Uint8 ``[B, V, H, W, 3]`` current frames.
        condition: ``[B, condition_states, max_state_dim]`` prepared condition states.
        condition_mask: Their field mask.
        current_state: ``[B, D]`` raw native state at the current frame.
        actions: Float64 ``[B, P, A]`` action rows (unnormalized).
        references: Float64 ``[B, R]`` observed EEF poses the rows are
            relative to (fixed-base arms), else None.
        tasks: Task text per branch.
        seeds: Noise seed per branch.
        memory: ``[B, C, 1 + H, h, w]`` memory.
        num_inference_steps: UniPC steps.
    """

    embodiment_id: int
    frames: torch.Tensor
    condition: torch.Tensor
    condition_mask: torch.Tensor
    current_state: torch.Tensor
    actions: np.ndarray
    references: np.ndarray | None
    tasks: tuple[str, ...]
    seeds: tuple[int, ...]
    memory: torch.Tensor
    num_inference_steps: int

    @property
    def batch(self) -> int:
        """Branches ``B``."""
        return int(self.frames.shape[0])

    @property
    def views(self) -> int:
        """Views ``V``."""
        return int(self.frames.shape[1])


@dataclass(frozen=True)
class DenoisingInputs:
    """What every transformer call of a chunk reads (:meth:`GigaWorldPipeline.velocity`).

    Attributes:
        current: FP32 ``[B, C, 1, h, w]`` clean current-frame latent.
        controls: ``[B, C, L, h, w]`` control latents in the compute dtype.
        padding: Zero mask and image channels ``[B, 4 + C, L, h, w]``.
        text: ``[B, max_tokens, dim]`` text hidden states.
        terms: The memory's three terms with their RoPE positions.
        condition: ``[B, condition_states, max_state_dim]`` clean condition states.
        window_positions: ``[L]`` RoPE time positions of the window.
        state_positions: ``[condition_states + P]`` RoPE time positions of the state tokens.
        timestamps: ``[B, condition_states + P]`` state timestamps in seconds.
        field_mask: ``[B, condition_states + P, max_state_dim]`` valid state channels.
        embodiment_ids: ``[B]`` registry rows.
        sample: FP32 initial noise of the future latents ``[B, C, L - 1, h, w]``.
        state_sample: FP32 initial noise of the future states ``[B, P, max_state_dim]``.
    """

    current: torch.Tensor
    controls: torch.Tensor
    padding: torch.Tensor
    text: torch.Tensor
    terms: LatentMemory
    condition: torch.Tensor
    window_positions: torch.Tensor
    state_positions: torch.Tensor
    timestamps: torch.Tensor
    field_mask: torch.Tensor
    embodiment_ids: torch.Tensor
    sample: torch.Tensor
    state_sample: torch.Tensor


@dataclass(frozen=True)
class ChunkPrediction:
    """One predicted chunk per branch.

    Attributes:
        frames: Uint8 ``[B, V, P, H, W, 3]`` frames after the current frame.
        states: ``[B, P, D]`` native states of those frames.
        memory: ``[B, C, 1 + H, h, w]`` memory to hand back with the next chunk.
        latents: ``[B, C, L, h, w]`` window latents, the current frame first.
    """

    frames: torch.Tensor
    states: torch.Tensor
    memory: torch.Tensor
    latents: torch.Tensor


class GigaWorldPipeline:
    """Window processing on the SGLang transformer and video codec."""

    @property
    def device(self) -> torch.device:
        """Device of the transformer."""
        return self.transformer.proj_out.weight.device

    def latent_size(self, embodiment: int | str) -> tuple[int, int]:
        """Latent ``(h, w)`` of an embodiment's tiled views."""
        return self.config.latent_size(embodiment)

    def empty_memory(self, batch: int, embodiment: int | str) -> torch.Tensor:
        """All-zero memory (no first frame, no history) for ``batch`` branches."""
        return empty_memory(
            batch,
            self.vae.channels,
            self.latent_size(embodiment),
            self.layout,
            dtype=self.dtype,
            device=self.device,
        )

    def encode_memory(
        self,
        embodiment: int | str,
        frames: torch.Tensor,
        history_frames: torch.Tensor | None = None,
        first_frames: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build the memory of branches that start mid-episode.

        History is encoded the way chunks are: clips of ``prediction_frames + 1``
        frames ending at the current frame, sharing their boundary frames; each
        clip contributes its latents after the first. A partial oldest clip is
        dropped.

        Args:
            embodiment: Embodiment name or ID.
            frames: Uint8 ``[B, V, H, W, 3]`` current frames.
            history_frames: Uint8 ``[B, V, M, H, W, 3]`` frames just before the
                current frame, oldest first; ``None`` for no history.
            first_frames: Uint8 ``[B, V, H, W, 3]`` episode first frames; ``None``
                when the current frame is the first one (``x0`` stays zero).

        Returns:
            ``[B, C, 1 + H, h, w]`` memory.
        """
        batch = frames.shape[0]
        memory = self.empty_memory(batch, embodiment)
        if first_frames is not None:
            first = self.vae.encode(tile_views(first_frames[:, :, None]))
            memory[:, :, :1] = first.to(memory.device, memory.dtype)
        if history_frames is None:
            return memory
        span = self.config.temporal.prediction_frames
        sequence = torch.cat([history_frames, frames[:, :, None]], dim=2)
        clips = (sequence.shape[2] - 1) // span
        for index in range(clips, 0, -1):  # oldest clip first
            stop = sequence.shape[2] - (index - 1) * span
            clip = sequence[:, :, stop - span - 1 : stop]
            latents = self.vae.encode(tile_views(clip))[:, :, 1:]
            memory = append_history(memory, latents.to(memory.device), self.layout)
        return memory

    def _condition_states(
        self, states: Sequence[torch.Tensor], embodiment_id: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        temporal = self.config.temporal
        count = temporal.condition_states
        embodiment = self.config.embodiments.get(embodiment_id)
        spec = embodiment.state
        rows, valid = [], []
        for index, value in enumerate(states):
            value = torch.as_tensor(value, dtype=torch.float32).cpu()
            if (
                value.ndim != 2
                or not 1 <= value.shape[0] <= count
                or value.shape[1] != spec.dim
            ):
                raise ValueError(
                    f"branch {index}: states must be [1..{count}, {spec.dim}], got {tuple(value.shape)}"
                )
            pad = count - value.shape[0]
            rows.append(torch.cat([value[:1].expand(pad, -1), value]) if pad else value)
            valid.append([False] * pad + [True] * value.shape[0])
        offsets = torch.arange(1 - count, 1, dtype=torch.float32) / embodiment.fps
        prepared = self.config.embodiments.prepare_states(
            rows,
            [embodiment_id] * len(rows),
            valid_mask=torch.tensor(valid),
            timestamps=offsets.expand(len(rows), -1),
        )
        last = torch.stack([row[-1] for row in rows])
        return prepared.states, prepared.field_mask, last

    def _noise(
        self, seeds: Sequence[int], shapes: Sequence[tuple[int, ...]]
    ) -> list[torch.Tensor]:
        outputs: list[list[torch.Tensor]] = [[] for _ in shapes]
        for seed in seeds:
            generator = torch.Generator().manual_seed(int(seed))
            for slot, shape in enumerate(shapes):
                outputs[slot].append(torch.randn(shape, generator=generator))
        return [torch.stack(items).to(self.device) for items in outputs]

    def prepare_chunk(
        self,
        *,
        embodiment: int | str,
        frames: torch.Tensor,
        states: Sequence[torch.Tensor] | torch.Tensor,
        actions: torch.Tensor,
        tasks: Sequence[str],
        memory: torch.Tensor,
        seeds: Sequence[int],
        num_inference_steps: int = 20,
        references: torch.Tensor | None = None,
    ) -> ChunkRequest:
        """Validate one batched chunk request and prepare its condition states.

        Takes the arguments of :meth:`predict`; everything stays on the host.

        Raises:
            ValueError: An input has the wrong shape or type.
        """
        config = self.config
        temporal = config.temporal
        embodiment_id = config.resolve(embodiment)
        control = config.controls[embodiment_id]
        batch, views = frames.shape[:2]
        horizon = temporal.prediction_frames
        if views != len(control.camera_keys) or frames.dtype != torch.uint8:
            raise ValueError(
                f"frames must be uint8 [B, {len(control.camera_keys)}, H, W, 3]"
            )
        width = config.embodiments.get(embodiment_id).action.dim
        if tuple(actions.shape) != (batch, horizon, width):
            raise ValueError(
                f"actions must be [{batch}, {horizon}, {width}], got {tuple(actions.shape)}"
            )
        reference_dim = control.render.reference_dim
        if reference_dim:
            if references is None or tuple(references.shape) != (batch, reference_dim):
                raise ValueError(f"references must be [{batch}, {reference_dim}]")
            references = torch.as_tensor(references, dtype=torch.float64).cpu().numpy()
        elif references is not None:
            raise ValueError("this embodiment's control renderer reads no references")
        if len(tasks) != batch or len(seeds) != batch or len(states) != batch:
            raise ValueError("tasks, seeds and states need one entry per branch")
        expected = (
            batch,
            self.vae.channels,
            1 + self.layout.history,
            *self.latent_size(embodiment_id),
        )
        if tuple(memory.shape) != expected:
            raise ValueError(
                f"memory must be {list(expected)}, got {list(memory.shape)}"
            )
        condition, condition_mask, current_state = self._condition_states(
            states, embodiment_id
        )
        return ChunkRequest(
            embodiment_id=embodiment_id,
            frames=frames,
            condition=condition,
            condition_mask=condition_mask,
            current_state=current_state,
            actions=torch.as_tensor(actions, dtype=torch.float64).cpu().numpy(),
            references=references,
            tasks=tuple(tasks),
            seeds=tuple(int(seed) for seed in seeds),
            memory=memory,
            num_inference_steps=int(num_inference_steps),
        )

    def render_controls(self, request: ChunkRequest) -> np.ndarray:
        """Every branch's control video ``[B, V, P + 1, H, W, 3]`` (host, threaded)."""
        control = self.config.controls[request.embodiment_id]
        return _render_controls(
            control.render,
            request.current_state.numpy(),
            request.actions,
            request.references,
        )

    def encode_chunk(
        self, request: ChunkRequest, control_video: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """VAE latents of the control videos and of the current frames (tiled views)."""
        controls = self.vae.encode(tile_views(torch.from_numpy(control_video)))
        current = self.vae.encode(tile_views(request.frames[:, :, None]))
        return controls, current

    def denoising_inputs(
        self,
        request: ChunkRequest,
        *,
        controls: torch.Tensor,
        current: torch.Tensor,
        text: torch.Tensor,
    ) -> DenoisingInputs:
        """Everything the denoising loop reads, and its initial samples.

        Args:
            request: The chunk request.
            controls: Control latents (:meth:`encode_chunk`).
            current: Current-frame latents (:meth:`encode_chunk`).
            text: ``[B, max_tokens, dim]`` zero-padded text hidden states.
        """
        config = self.config
        temporal = config.temporal
        embodiment = config.embodiments.get(request.embodiment_id)
        spec = embodiment.state
        batch = request.batch
        horizon = temporal.prediction_frames
        device, dtype = self.device, self.dtype
        text = text.to(device, dtype)
        terms = assemble_memory(request.memory.to(device, dtype), self.layout)

        latents = temporal.chunk_latents
        window_positions = self.layout.window_positions(latents, device)
        count = temporal.condition_states
        offsets = torch.arange(
            1 - count, horizon + 1, dtype=torch.float32, device=device
        )
        state_positions = window_positions[0] + offsets / 4
        timestamps = (offsets / embodiment.fps).expand(batch, -1)
        encoded_mask = torch.zeros(config.embodiments.max_state_dim, dtype=torch.bool)
        encoded_mask[: spec.encoded_dim] = spec.encode_mask(
            torch.ones(spec.dim, dtype=torch.bool)
        )
        field_mask = torch.cat(
            [request.condition_mask, encoded_mask.expand(batch, horizon, -1)], dim=1
        ).to(device)
        embodiment_ids = torch.full(
            (batch,), request.embodiment_id, device=device, dtype=torch.long
        )

        video_noise, state_noise = self._noise(
            request.seeds,
            [
                (self.vae.channels, latents - 1, *current.shape[-2:]),
                (horizon, config.embodiments.max_state_dim),
            ],
        )
        return DenoisingInputs(
            current=current.to(device),
            controls=controls.to(device, dtype),
            padding=torch.zeros(
                batch,
                4 + self.vae.channels,
                latents,
                *current.shape[-2:],
                device=device,
                dtype=dtype,
            ),
            text=text,
            terms=terms,
            condition=request.condition.to(device),
            window_positions=window_positions,
            state_positions=state_positions,
            timestamps=timestamps,
            field_mask=field_mask,
            embodiment_ids=embodiment_ids,
            sample=video_noise.float(),
            state_sample=state_noise.float() * encoded_mask.to(device),
        )

    def velocity(
        self,
        inputs: DenoisingInputs,
        sample: torch.Tensor,
        state_sample: torch.Tensor,
        timestep: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """FP32 flow velocity of the future latents and the future state tokens.

        One transformer call: the clean current latent precedes the noisy
        future latents (timestep 0, then ``timestep``), and the clean condition
        states precede the noisy future states.
        """
        dtype = self.dtype
        device = sample.device
        batch, _, future = sample.shape[:3]
        count = inputs.condition.shape[1]
        horizon = state_sample.shape[1]
        window = torch.cat([inputs.current, sample], dim=2).to(dtype)
        model_input = torch.cat([window, inputs.controls, inputs.padding], dim=1)
        t = timestep.float().to(device)
        frame_timesteps = torch.cat(
            [torch.zeros(batch, 1, device=device), t.expand(batch, future)], dim=1
        )
        state_timesteps = torch.cat(
            [torch.zeros(batch, count, device=device), t.expand(batch, horizon)], dim=1
        )
        state_inputs = StateInputs(
            values=torch.cat([inputs.condition, state_sample], dim=1),
            field_mask=inputs.field_mask,
            timestamps=inputs.timestamps,
            positions=inputs.state_positions,
            timesteps=state_timesteps,
            embodiment_ids=inputs.embodiment_ids,
        )
        velocity, state_velocity = self.transformer(
            model_input,
            frame_timesteps,
            inputs.text,
            inputs.window_positions,
            inputs.terms,
            state_inputs,
        )
        return velocity[:, :, 1:].float(), state_velocity[:, count:].float()

    def finish_chunk(
        self,
        request: ChunkRequest,
        inputs: DenoisingInputs,
        sample: torch.Tensor,
        state_sample: torch.Tensor,
    ) -> ChunkPrediction:
        """Decode the denoised window, its states and the updated memory."""
        spec = self.config.embodiments.get(request.embodiment_id).state
        window = torch.cat([inputs.current, sample], dim=2)
        decoded = untile_views(self.vae.decode(window), request.views)[:, :, 1:]
        future = state_sample[..., : spec.encoded_dim].float().cpu()
        memory = request.memory
        return ChunkPrediction(
            frames=decoded.cpu(),
            states=spec.decode_tensor(future),
            memory=append_history(
                memory, sample.to(memory.device, memory.dtype), self.layout
            ),
            latents=window.float().cpu(),
        )
