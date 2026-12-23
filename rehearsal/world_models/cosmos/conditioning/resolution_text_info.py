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
# source: cosmos_framework/data/generator/augmentors/resolution_text_info.py
# This file has been modified from its original version by Cirquar Technologies.

# Default templates for resolution info

DEFAULT_VIDEO_TEMPLATE = "This video is of {height}x{width} resolution."


class ResolutionTextInfo:
    """Append the rendered video canvas size to a plain-text caption."""

    def __call__(self, data_dict: dict) -> dict:
        caption = data_dict["ai_caption"]
        if caption:
            height, width = map(int, data_dict["image_size"][:2])
            separator = " " if caption.rstrip().endswith(".") else ". "
            metadata = DEFAULT_VIDEO_TEMPLATE.format(height=height, width=width)
            data_dict["ai_caption"] = caption + separator + metadata
        return data_dict
