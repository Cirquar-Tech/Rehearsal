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

"""OpenPI's output normalization, with bounded min/max actions.

A checkpoint trained with bounded action normalization
(``contracts.BOUNDED_ACTION_NORMALIZATION``: each action value's valid-window
minimum and maximum, serialized as the ``q01`` and ``q99`` of its ``actions``
statistics, mapped to [-1, 1] and clipped) decodes actions by the exact
inverse of that map, without OpenPI's quantile epsilon and without clipping; a
constant value decodes to its lower end. Padded action values beyond the
statistics pass through. The state keeps the normalization of the data config.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
from openpi import transforms


def bounded_actions(actions: np.ndarray, stats: Any) -> np.ndarray:
    """Physical actions of normalized ``actions`` ``[..., >= A]`` (``A`` statistics)."""
    lower = np.asarray(stats.q01, dtype=np.float64)
    upper = np.asarray(stats.q99, dtype=np.float64)
    width = len(lower)
    physical = lower + (actions[..., :width].astype(np.float64) + 1) * (
        (upper - lower) / 2
    )
    return np.concatenate(
        (physical.astype(actions.dtype), actions[..., width:]), axis=-1
    )


@dataclasses.dataclass(frozen=True)
class Unnormalize(transforms.Unnormalize):
    """OpenPI's :class:`~openpi.transforms.Unnormalize`; with ``bounded_actions``
    the actions decode from their bounded min/max instead."""

    bounded_actions: bool = False

    def __call__(self, data: dict) -> dict:
        result = super().__call__(data)
        if self.bounded_actions:
            result["actions"] = bounded_actions(
                np.asarray(data["actions"]), self.norm_stats["actions"]
            )
        return result
