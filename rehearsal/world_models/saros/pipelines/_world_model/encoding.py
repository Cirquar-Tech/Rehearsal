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

"""Per-view VAE encoding, decoding and camera geometry."""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence, Tuple

import torch


class EncodingMixin:
    """Video encoding/decoding and text/view conditioning for :class:`SarosPipeline`."""

    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """Encode [B,V,T,H,W,3] uint8 windows independently across views."""
        batch, views, _, height, width, _ = video.shape
        if height % self.height_division_factor or width % self.width_division_factor:
            raise ValueError("Saros requires H/W divisible by 16")
        value = (
            video.flatten(0, 1)
            .permute(0, 4, 1, 2, 3)
            .to(device=self.device, dtype=torch.float32)
        )
        pixels = value.div(127.5).sub(1).to(dtype=self.torch_dtype)
        latents = self.codec.encode(pixels)
        return latents.to(dtype=self.torch_dtype, device=self.device).unflatten(
            0, (batch, views)
        )

    def decode_video(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode all views to [B,V,3,T,H,W] float32 pixels."""
        video = self.codec.decode(latents.flatten(0, 1))
        return video.unflatten(0, latents.shape[:2])

    def encode_view_geometry(
        self,
        views: Sequence[Sequence[Any]],
        *,
        image_height: int,
        image_width: int,
    ) -> Optional[Tuple[torch.Tensor, ...]]:
        """Create deterministic view-aligned embeddings for optional calibration.

        Intrinsics are normalized by the image size; a 3x4/4x4
        ``reference_from_camera`` transform is embedded in row-major order.
        No camera ordinal or slot id is introduced.  The embedding is
        parameter-free, so the existing DiT learns how much geometry to use
        while official-base checkpoint topology stays unchanged.
        """

        if self.world_model_config is None:
            raise RuntimeError("world_model_config is not loaded")
        geometry_contract = self.world_model_config.visual.geometry_conditioning
        if geometry_contract == "none":
            return None
        if geometry_contract != "optional_intrinsics_extrinsics_v1":
            raise RuntimeError(
                f"unsupported geometry conditioning {geometry_contract!r}"
            )
        if self.dit is None:
            raise RuntimeError("DiT is not loaded")
        if image_height <= 0 or image_width <= 0:
            raise ValueError("image dimensions must be positive")
        samples = []
        any_geometry = False
        feature_rows = []
        for sample_views in views:
            rows = []
            for view in sample_views:
                intrinsics = (
                    getattr(view, "intrinsics", None)
                    if not isinstance(view, Mapping)
                    else view.get("intrinsics")
                )
                transform = (
                    getattr(view, "reference_from_camera", None)
                    if not isinstance(view, Mapping)
                    else view.get("reference_from_camera")
                )
                values = [float(intrinsics is not None), float(transform is not None)]
                if intrinsics is None:
                    values.extend([0.0] * 4)
                else:
                    intrinsics = tuple(float(value) for value in intrinsics)
                    if len(intrinsics) == 9:
                        fx, fy, cx, cy = (
                            intrinsics[0],
                            intrinsics[4],
                            intrinsics[2],
                            intrinsics[5],
                        )
                    elif len(intrinsics) == 4:
                        fx, fy, cx, cy = intrinsics
                    else:
                        raise ValueError("intrinsics must have length 4 or 9")
                    values.extend(
                        [
                            fx / image_width,
                            fy / image_height,
                            cx / image_width,
                            cy / image_height,
                        ]
                    )
                if transform is None:
                    values.extend([0.0] * 12)
                else:
                    transform = tuple(float(value) for value in transform)
                    if len(transform) == 16:
                        transform = transform[0:4] + transform[4:8] + transform[8:12]
                    if len(transform) != 12:
                        raise ValueError(
                            "reference_from_camera must have length 12 or 16"
                        )
                    values.extend(transform)
                if intrinsics is not None or transform is not None:
                    any_geometry = True
                rows.append(values)
            feature_rows.append(rows)
        if not any_geometry:
            return None

        hidden_dim = int(self.dit.dim)
        feature_dim = 18
        frequency_count = max(1, math.ceil(hidden_dim / (2 * feature_dim)))
        frequencies = torch.exp(
            torch.linspace(
                0.0,
                -math.log(10000.0),
                frequency_count,
                device=self.device,
                dtype=torch.float32,
            )
        )
        for rows in feature_rows:
            features = torch.as_tensor(rows, device=self.device, dtype=torch.float32)
            angles = features.unsqueeze(-1) * frequencies
            embedding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
            embedding = embedding[:, :hidden_dim]
            if embedding.shape[1] < hidden_dim:
                embedding = torch.nn.functional.pad(
                    embedding, (0, hidden_dim - embedding.shape[1])
                )
            present = (features[:, :2].sum(dim=1, keepdim=True) > 0).to(embedding.dtype)
            embedding = embedding * present / math.sqrt(feature_dim)
            samples.append(embedding.to(dtype=self.torch_dtype))
        return tuple(samples)
