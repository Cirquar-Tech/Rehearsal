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

"""Request preparation and validation against the loaded configuration."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Sequence, Union

import numpy as np
import torch

from ...world_model import SarosBatch, SarosRequest
from ...world_model.config import normalize_action_reference_poses


class RequestMixin:
    """Request preparation and validation for :class:`SarosPipeline`."""

    def prepare_request(
        self,
        request: Union[SarosRequest, SarosBatch],
    ) -> SarosBatch:
        """Validate a request against the loaded configuration.

        A :class:`SarosRequest` is normalized and padded with
        :meth:`SarosRequest.prepare` (filling default state times); an already
        prepared :class:`SarosBatch` is checked as is.

        Raises:
            RuntimeError: No configuration is loaded.
            TypeError: ``request`` is neither type.
            ValueError: The request disagrees with the configuration.
        """
        if self.world_model_config is None:
            raise RuntimeError("world_model_config is not loaded")
        if isinstance(request, SarosRequest):
            self._validate_raw_request_finite(request)
            prepared = request.prepare(
                self.world_model_config.embodiments,
                temporal_profile=self.world_model_config.temporal,
            )
            if self.joint_state_enabled:
                prepared = self._default_index_request_times(prepared, request)
        elif isinstance(request, SarosBatch):
            prepared = request
            self.world_model_config.temporal.validate(prepared.temporal)
        else:
            raise TypeError("request must be SarosRequest or SarosBatch")
        if not prepared.task_texts or any(
            not isinstance(value, str) for value in prepared.task_texts
        ):
            raise ValueError("Saros inference requires task_texts string metadata")
        if not prepared.views:
            raise ValueError("Saros inference requires structured view metadata")
        if (
            prepared.max_action_dim
            != self.world_model_config.embodiments.max_action_dim
        ):
            raise ValueError(
                "prepared action dimension disagrees with checkpoint config"
            )
        self._validate_prepared_schema_semantics(prepared)
        return prepared

    @staticmethod
    def _index_state_times(condition_valid, total_frames, *, scale=25.0):
        """Clip-local index grid: first real observation zero, masked history negative."""
        valid = torch.as_tensor(condition_valid, dtype=torch.bool)
        if valid.ndim != 1 or not len(valid) or not bool(valid[-1]):
            raise ValueError(
                "Index-time conditioning requires a valid last observation"
            )
        padding = int((~valid).sum())
        expected = torch.arange(len(valid), device=valid.device) >= padding
        if not torch.equal(valid, expected):
            raise ValueError(
                "Index-time invalid conditioning frames must be a left padding prefix"
            )
        return (
            torch.arange(total_frames, device=valid.device, dtype=torch.float32)
            - padding
        ) / scale

    def _default_index_request_times(self, prepared, request):
        """Infer only omitted index times; explicitly supplied values are validated later."""
        action_times = torch.as_tensor(prepared.action_timestamps).clone()
        state_times = torch.as_tensor(prepared.state_timestamps).clone()
        changed = False
        for index, embodiment_id in enumerate(prepared.embodiment_ids):
            embodiment = self.world_model_config.embodiments.get(int(embodiment_id))
            if embodiment.timing != "frame_index":
                continue
            times = self._index_state_times(
                prepared.state_valid_mask[index],
                prepared.temporal.total_frames,
                scale=embodiment.fps,
            )
            if request.action_timestamps is None:
                valid = torch.as_tensor(
                    prepared.action_valid_mask[index],
                    dtype=torch.bool,
                    device=times.device,
                )
                action_times[index] = times[1:].masked_fill(~valid, 0).to(action_times)
                changed = True
            if request.state_timestamps is None:
                state_times[index] = times[: prepared.temporal.condition_frames].to(
                    state_times
                )
                changed = True
        return (
            replace(
                prepared, action_timestamps=action_times, state_timestamps=state_times
            )
            if changed
            else prepared
        )

    @staticmethod
    def _validate_raw_request_finite(request: SarosRequest) -> None:
        """Inference rejects non-finite raw values even on masked transitions."""

        def visit(value: Any, name: str) -> None:
            if isinstance(value, torch.Tensor):
                if value.dtype == torch.bool or not (
                    value.is_floating_point() or value.dtype.is_complex
                ):
                    return
                if not bool(torch.isfinite(value).all().item()):
                    raise ValueError(f"{name} must contain only finite values")
                return
            if isinstance(value, np.ndarray):
                try:
                    finite = np.isfinite(value).all()
                except TypeError as error:
                    raise TypeError(f"{name} must be numeric") from error
                if not finite:
                    raise ValueError(f"{name} must contain only finite values")
                return
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                for item in value:
                    visit(item, name)
                return
            try:
                number = float(value)
            except (TypeError, ValueError) as error:
                raise TypeError(f"{name} must be numeric") from error
            if not math.isfinite(number):
                raise ValueError(f"{name} must contain only finite values")

        visit(request.actions, "actions")
        if request.action_timestamps is not None:
            visit(request.action_timestamps, "action_timestamps")
        if getattr(request, "condition_states", None) is not None:
            visit(request.condition_states, "condition_states")
        if getattr(request, "state_timestamps", None) is not None:
            visit(request.state_timestamps, "state_timestamps")

    def _validate_prepared_schema_semantics(self, prepared: SarosBatch) -> None:
        """Prevent a pre-built batch from bypassing the checkpoint sidecar."""

        def cpu_array(value: Any) -> np.ndarray:
            if isinstance(value, torch.Tensor):
                return value.detach().to(device="cpu").numpy()
            return np.asarray(value)

        def strict_mask(value: Any, name: str) -> np.ndarray:
            array = cpu_array(value)
            if array.dtype.kind == "b":
                return array
            if array.dtype.kind not in "iu" or np.any((array != 0) & (array != 1)):
                raise TypeError(
                    f"prepared {name} must contain only bool or integer 0/1"
                )
            return array.astype(bool, copy=False)

        actions = cpu_array(prepared.actions)
        try:
            actions_are_finite = np.isfinite(actions).all()
        except TypeError as error:
            raise TypeError("prepared actions must be numeric") from error
        if not actions_are_finite:
            raise ValueError("prepared actions must all be finite")
        valid_masks = strict_mask(prepared.action_valid_mask, "action_valid_mask")
        channel_masks = strict_mask(prepared.action_channel_mask, "action_channel_mask")
        embodiment_ids = cpu_array(prepared.embodiment_ids).reshape(-1)
        if embodiment_ids.dtype.kind not in "iu" or embodiment_ids.dtype.kind == "b":
            raise TypeError("prepared embodiment_ids must contain integers")
        embodiments = [
            self.world_model_config.embodiments.get(int(value))
            for value in embodiment_ids.tolist()
        ]
        normalize_action_reference_poses(
            getattr(prepared, "action_reference_pose_xyzw", None), embodiments
        )
        for embodiment in embodiments:
            if embodiment.chunk_anchor is not None:
                from ...core.data.chunk_anchor_dataset import (
                    validate_chunk_anchor_geometry,
                )

                validate_chunk_anchor_geometry(
                    embodiment.chunk_anchor.geometry, action_dim=embodiment.action.dim
                )
        timestamps = cpu_array(prepared.action_timestamps)
        try:
            timestamps_are_finite = np.isfinite(timestamps).all()
        except TypeError as error:
            raise TypeError("prepared action_timestamps must be numeric") from error
        if not timestamps_are_finite:
            raise ValueError("prepared action_timestamps must all be finite")
        for batch_index, embodiment in enumerate(embodiments):
            embodiment.visual.validate_views(
                prepared.views[batch_index], sample_index=batch_index
            )
            if float(prepared.action_fps[batch_index]) != float(embodiment.fps):
                raise ValueError(
                    f"prepared action_fps for {embodiment.name!r} disagrees with the checkpoint"
                )
            width = embodiment.action.encoded_dim
            expected_channel_mask = np.zeros(prepared.max_action_dim, dtype=bool)
            expected_channel_mask[:width] = True
            if not np.array_equal(channel_masks[batch_index], expected_channel_mask):
                raise ValueError(
                    f"prepared action_channel_mask for {embodiment.name!r} "
                    "disagrees with its action dim"
                )
            if np.any(actions[batch_index, :, width:] != 0):
                raise ValueError(
                    f"prepared actions contain non-zero channels beyond {embodiment.name!r}"
                )
            invalid = ~valid_masks[batch_index]
            if np.any(actions[batch_index, invalid] != 0) or np.any(
                timestamps[batch_index, invalid] != 0
            ):
                raise ValueError(
                    "invalid prepared transitions must have zero actions and timestamps"
                )
            valid_timestamps = timestamps[batch_index, ~invalid]
            if not np.isfinite(valid_timestamps).all() or (
                len(valid_timestamps) > 1 and np.any(np.diff(valid_timestamps) <= 0)
            ):
                raise ValueError(
                    "valid prepared action timestamps must be finite and strictly increasing"
                )

    @staticmethod
    def _tensor_view_frames(video: torch.Tensor) -> torch.Tensor:
        """Return float32 [B,V,T,3,H,W] RGB without moving to CPU."""
        if video.ndim != 6 or video.shape[2] != 3:
            raise ValueError(
                f"decoded explicit video must be [B,V,3,T,H,W], got {tuple(video.shape)}"
            )
        return (
            video.detach()
            .float()
            .permute(0, 1, 3, 2, 4, 5)
            .add(1.0)
            .mul(0.5)
            .clamp(0.0, 1.0)
            .contiguous()
        )
