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

"""Denoising, latent decoding and multi-chunk rollout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Any,
    Dict,
    Optional,
    Sequence,
)

import numpy as np
import torch

from ...world_model import SarosBatch, TemporalSpec
from .forward import _diffusion_noise
from .outputs import SarosOutput


@dataclass(frozen=True)
class DenoisingInputs:
    """The conditioning of one denoising call (:meth:`InferenceMixin.prepare_denoising`).

    Attributes:
        clean_prefix: Clean condition latents ``[B,V,C,Lc,H,W]``.
        latents: Initial latents, the clean prefix then noise, ``[B,V,C,L,H,W]``.
        actions: Prepared actions ``[B,T,D]`` on the inference device.
        action_valid_mask: Boolean ``[B,T]``.
        embodiment_id: Long ``[B]``.
        action_timestamps: Float32 ``[B,T]``.
        fps: Float32 ``[B]``.
        joint_kwargs: The state arguments of ``saros_forward`` (initial
            ``states``, masks, timestamps, prompts); empty without native state.
        clean_states: Clean state prefix ``[B,C,D]``, or ``None``.
        state_mask: State validity ``[B,F,D]``, or ``None``.
        state_ids: CPU long embodiment IDs ``[B]``, or ``None``.
        state_times: State timestamps ``[B,F]``, or ``None``.
    """

    clean_prefix: torch.Tensor
    latents: torch.Tensor
    actions: torch.Tensor
    action_valid_mask: torch.Tensor
    embodiment_id: torch.Tensor
    action_timestamps: torch.Tensor
    fps: torch.Tensor
    joint_kwargs: Dict[str, Any]
    clean_states: Optional[torch.Tensor] = None
    state_mask: Optional[torch.Tensor] = None
    state_ids: Optional[torch.Tensor] = None
    state_times: Optional[torch.Tensor] = None


class InferenceMixin:
    """Prepare a window's diffusion inputs and decode its future observations."""

    @torch.no_grad()
    def prepare_denoising(
        self,
        prepared: SarosBatch,
        condition_latents: torch.Tensor,
        *,
        num_inference_steps: int = 50,
        sigma_shift: float = 5.0,
        seed: int | Sequence[int] | None = None,
        rand_device: str = "cpu",
        state_context: Optional[Sequence[torch.Tensor]] = None,
    ) -> DenoisingInputs:
        """Build everything denoising needs except the DiT and the scheduler.

        Args:
            prepared: The result of :meth:`prepare_request`.
            condition_latents: Clean condition latents ``[B, V, channels, Lc, H, W]``.
            num_inference_steps: Flow-matching steps (validated only).
            sigma_shift: Flow-matching timestep shift (validated only).
            seed: Noise seed; ``None`` draws fresh noise.
            rand_device: Device that draws the noise.
            state_context: Per-sample state prompts, for native-state models.

        Returns:
            The initial latents and conditioning.

        Raises:
            ValueError: The latents, schedule or state inputs are invalid.
        """
        temporal = prepared.temporal
        if (
            condition_latents.ndim != 6
            or condition_latents.shape[3] != temporal.condition_latents
        ):
            raise ValueError(
                "condition_latents must retain [B,V,C,L,H,W] and the complete prefix"
            )
        if (
            int(num_inference_steps) <= 0
            or not np.isfinite(sigma_shift)
            or sigma_shift <= 0
        ):
            raise ValueError("inference steps and sigma_shift must be positive")
        clean_prefix = condition_latents.to(device=self.device, dtype=self.torch_dtype)
        future_shape = list(clean_prefix.shape)
        future_shape[3] = temporal.prediction_latents
        noise_shapes = [tuple(future_shape)]
        if self.joint_state_enabled:
            noise_shapes.append(
                (
                    len(clean_prefix),
                    temporal.prediction_frames,
                    self.world_model_config.embodiments.max_state_dim,
                )
            )
        noise = [
            value.to(device=self.device, dtype=self.torch_dtype)
            for value in _diffusion_noise(noise_shapes, seed, rand_device)
        ]
        latents = torch.cat((clean_prefix, noise[0]), dim=3)

        actions = torch.as_tensor(
            prepared.actions, device=self.device, dtype=self.torch_dtype
        )
        action_valid_mask = torch.as_tensor(
            prepared.action_valid_mask, device=self.device, dtype=torch.bool
        )
        embodiment_id = torch.as_tensor(
            prepared.embodiment_ids, device=self.device, dtype=torch.long
        )
        action_timestamps = torch.as_tensor(
            prepared.action_timestamps, device=self.device, dtype=torch.float32
        )
        fps = torch.as_tensor(
            prepared.action_fps, device=self.device, dtype=torch.float32
        )
        joint_kwargs = {}
        if self.joint_state_enabled:
            if getattr(prepared, "condition_states", None) is None:
                raise ValueError(
                    "joint inference requires historical/current native state"
                )
            clean_states = torch.as_tensor(
                prepared.condition_states, device=self.device, dtype=self.torch_dtype
            )
            registry = self.world_model_config.embodiments
            expected_shape = (
                int(latents.shape[0]),
                temporal.condition_frames,
                registry.max_state_dim,
            )
            if tuple(clean_states.shape) != expected_shape:
                raise ValueError(
                    f"prepared condition_states must have shape {expected_shape}"
                )
            state_ids = torch.as_tensor(
                prepared.embodiment_ids, dtype=torch.long
            ).reshape(-1)
            if len(state_ids) != len(clean_states):
                raise ValueError("embodiment_ids must match the inference batch")
            state_mask = torch.zeros(
                (len(clean_states), temporal.total_frames, registry.max_state_dim),
                device=self.device,
                dtype=torch.bool,
            )
            state_fps = []
            for batch_index, index in enumerate(state_ids.tolist()):
                embodiment = registry.get(index)
                if float(embodiment.fps) != float(prepared.action_fps[batch_index]):
                    raise ValueError("state and action fps must match")
                state_mask[batch_index, :, : embodiment.state.encoded_dim] = True
                state_fps.append(float(embodiment.fps))
            prefix_mask = getattr(prepared, "state_field_mask", None)
            if prefix_mask is not None:
                state_mask[:, : temporal.condition_frames] &= torch.as_tensor(
                    prefix_mask, device=self.device, dtype=torch.bool
                )
            prefix_valid = getattr(prepared, "state_valid_mask", None)
            if prefix_valid is not None:
                state_mask[:, : temporal.condition_frames] &= torch.as_tensor(
                    prefix_valid, device=self.device, dtype=torch.bool
                ).unsqueeze(-1)
            clean_states = torch.where(
                state_mask[:, : temporal.condition_frames], clean_states, 0
            )
            states = torch.cat((clean_states, noise[1]), dim=1).masked_fill(
                ~state_mask, 0
            )
            state_times = torch.arange(
                temporal.total_frames, device=self.device, dtype=torch.float32
            )[None]
            state_times = (
                state_times / torch.tensor(state_fps, device=self.device)[:, None]
            )
            prefix_times = getattr(prepared, "state_timestamps", None)
            if prefix_times is not None:
                prefix_times = torch.as_tensor(
                    prefix_times, device=self.device, dtype=torch.float32
                )
                if prefix_times.shape != clean_states.shape[:2] or not bool(
                    torch.isfinite(prefix_times).all()
                ):
                    raise ValueError("prepared state timestamps must be finite [B,C]")
                future_times = (
                    prefix_times[:, -1:]
                    + torch.arange(
                        1,
                        temporal.prediction_frames + 1,
                        device=self.device,
                        dtype=torch.float32,
                    )[None]
                    / torch.tensor(state_fps, device=self.device)[:, None]
                )
                state_times = torch.cat((prefix_times, future_times), dim=1)
            # Explicit-time datasets preserve every source action/observation,
            # even when camera intervals are nonuniform. Planned action target
            # times specify when future states/video frames are requested; do
            # not silently replace these with a nominal-FPS inference grid.
            for batch_index, index in enumerate(state_ids.tolist()):
                embodiment = registry.get(index)
                if embodiment.timing == "fixed_fps":
                    continue
                if prefix_times is None:
                    raise ValueError(
                        "Explicit-time inference requires condition state timestamps"
                    )
                prefix = prefix_times[batch_index]
                history_count = temporal.condition_frames - 1
                history_valid = action_valid_mask[batch_index, :history_count]
                history_targets = action_timestamps[batch_index, :history_count]
                if not torch.allclose(
                    prefix[1:][history_valid],
                    history_targets[history_valid],
                    atol=2e-5,
                    rtol=0,
                ):
                    raise ValueError(
                        "Historical action target times disagree with condition state times"
                    )
                future = action_timestamps[batch_index, history_count:]
                aligned = torch.cat((prefix, future))
                if (
                    aligned.shape != (temporal.total_frames,)
                    or not bool(torch.isfinite(aligned).all())
                    or not bool((aligned[1:] > aligned[:-1]).all())
                ):
                    raise ValueError(
                        "Explicit inference state timestamps must be finite and strictly increasing"
                    )
                if embodiment.timing == "frame_index":
                    validity = (
                        torch.ones(
                            temporal.condition_frames,
                            dtype=torch.bool,
                            device=self.device,
                        )
                        if prefix_valid is None
                        else torch.as_tensor(
                            prefix_valid, dtype=torch.bool, device=self.device
                        )[batch_index]
                    )
                    expected = self._index_state_times(
                        validity, temporal.total_frames, scale=embodiment.fps
                    )
                    if not torch.allclose(aligned, expected, atol=2e-6, rtol=0):
                        raise ValueError(
                            "Index-time state/action timestamps must follow the canonical frame-index grid"
                        )
                    history_expected = validity[:-1] & validity[1:]
                    if not torch.equal(history_valid, history_expected):
                        raise ValueError(
                            "Index-time historical action masks must match state padding"
                        )
                state_times[batch_index] = aligned
            joint_kwargs = dict(
                states=states,
                state_valid_mask=state_mask,
                state_timestamps=state_times,
                condition_state_length=temporal.condition_frames,
                state_context=state_context,
            )

        return DenoisingInputs(
            clean_prefix=clean_prefix,
            latents=latents,
            actions=actions,
            action_valid_mask=action_valid_mask,
            embodiment_id=embodiment_id,
            action_timestamps=action_timestamps,
            fps=fps,
            joint_kwargs=joint_kwargs,
            clean_states=clean_states if joint_kwargs else None,
            state_mask=state_mask if joint_kwargs else None,
            state_ids=state_ids if joint_kwargs else None,
            state_times=state_times if joint_kwargs else None,
        )

    @torch.no_grad()
    def decode_prediction_latents(
        self, latents: Any, temporal: TemporalSpec
    ) -> SarosOutput:
        """Decode clean prefix and prediction together, returning only future observations."""
        joint = latents if isinstance(latents, dict) else None
        decoded = self.decode_video(joint["video"] if joint is not None else latents)
        if int(decoded.shape[3]) != temporal.total_frames:
            raise RuntimeError(
                "VAE decoded frame count differs from C+P: "
                f"{decoded.shape[3]} != {temporal.total_frames}."
            )
        future = decoded[:, :, :, temporal.condition_frames :]
        videos = self._tensor_view_frames(future)
        if not bool(torch.isfinite(videos).all()):
            raise RuntimeError("Saros decoded non-finite frames")
        if joint is None:
            return SarosOutput(frames=videos)
        state_ids = tuple(
            int(x) for x in torch.as_tensor(joint["embodiment_ids"]).reshape(-1)
        )
        native = []
        output_device = self.device
        for index, embodiment_id in enumerate(state_ids):
            spec = self.world_model_config.embodiments.get(embodiment_id).state
            encoded = joint["state"][
                index, temporal.condition_frames :, : spec.encoded_dim
            ]
            if encoded.shape[0] != temporal.prediction_frames or not bool(
                torch.isfinite(encoded).all()
            ):
                raise RuntimeError(
                    "joint state output must contain exactly P finite state frames"
                )
            native.append(
                spec.decode_tensor(encoded.float()).detach().to(device=output_device)
            )
        return SarosOutput(
            frames=videos,
            states=tuple(native),
            state_timestamps=torch.as_tensor(joint["state_timestamps"])[
                :, temporal.condition_frames :
            ]
            .detach()
            .to(device=output_device),
        )
