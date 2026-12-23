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

"""Native prediction tensors in scheduler order."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SarosOutput:
    """Decoded RGB [B,V,P,3,H,W] and optional native state [P,D] per branch."""

    frames: torch.Tensor
    states: tuple[torch.Tensor, ...] | None = None
    state_timestamps: torch.Tensor | None = None
