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
# source: cosmos_framework/data/generator/action/utils/action_processing.py
# This file has been modified from its original version by Cirquar Technologies.

from __future__ import annotations

import torch


def pad_action_to_max_dim(
    action: torch.Tensor, max_action_dim: int
) -> torch.Tensor:  # action: [T,D], returns [T,D_model]
    """Pad action tensor to max_action_dim along the last dimension.

    Args:
        action: Action tensor of shape (T, D) where D is the current action dimension.
        max_action_dim: Target action dimension to pad to.

    Returns:
        Padded action tensor of shape (T, max_action_dim).
    """
    if action.shape[-1] > max_action_dim:
        raise ValueError(
            f"Action dimension {action.shape[-1]} is greater than max_action_dim {max_action_dim}"
        )
    if action.shape[-1] == max_action_dim:
        return action  # [T,D_model]
    padding_size = max_action_dim - action.shape[-1]
    zero_padding = torch.zeros(
        *action.shape[:-1], padding_size, dtype=action.dtype, device=action.device
    )  # [T,D_pad]
    return torch.cat([action, zero_padding], dim=-1)  # [T,D_model]
