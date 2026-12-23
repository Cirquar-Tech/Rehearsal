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
#
# This file includes third-party code used under OpenMDW-1.1
# (licenses/LICENSE-OpenMDW-1.1.txt, see THIRD_PARTY_NOTICES.md).
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Portions derived from NVIDIA cosmos-framework,
# source: cosmos_framework/utils/generator/image_resize.py
# This file has been modified from its original version by Cirquar Technologies.

from __future__ import annotations

_RESOLUTION_768_SHAPES: tuple[tuple[int, int], ...] = (
    (1024, 1024),
    (1184, 880),
    (880, 1184),
    (1360, 768),
    (768, 1360),
)


def get_vision_data_resolution(spatial_shape: tuple[int, int]) -> str:
    """Determine the resolution string from spatial dimensions."""
    if spatial_shape in _RESOLUTION_768_SHAPES:
        return "768"

    min_dim = min(spatial_shape[0], spatial_shape[1])
    if min_dim <= 256:
        return "256"
    if min_dim <= 640:
        return "480"
    if min_dim <= 960:
        return "720"
    if min_dim <= 2048:
        return "768"
    raise ValueError(f"Unsupported resolution: {spatial_shape}")
