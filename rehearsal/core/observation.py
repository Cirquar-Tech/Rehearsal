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

"""The embodiment-neutral observation every component exchanges.

A batched observation is a dict with

- ``images``: camera name -> uint8 RGB ``[B, H, W, 3]`` (a world model's dense
  chunk: ``[B, T, H, W, 3]``). Each camera keeps the size its producer
  emitted: recordings their native size, a world model its output size.
  Camera names are a recording's ``observation.images.<name>`` suffixes, in
  the order the embodiment declares (:attr:`Embodiment.cameras`).
- ``states``: float ``[B, D]`` in the embodiment's native state space.
- ``task_descriptions``: one instruction per batch row.
- ``subtask_descriptions`` (optional): one description per batch row of the
  subtask a reward window judges, when the branch's context names one.
- ``embodiments``: one robot name per policy input row, selecting that
  robot's transforms. Raw dataset frames do not need this field.
- ``extras`` (optional): component-private, batch-major entries.

Nothing in an observation is preprocessed for a particular consumer. Each
world model, policy, reward model and critic selects its cameras by name and
resizes or crops them itself, so models with different input contracts can
share the same data.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch
from torch.utils._pytree import tree_map

#: Identity of this observation format, recorded in the frozen manifest.
OBSERVATION_FORMAT = "named_native_cameras_v1"
IMAGES = "images"
EXTRAS = "extras"
SUBTASK_DESCRIPTIONS = "subtask_descriptions"
EMBODIMENTS = "embodiments"
CAMERA_KEY_PREFIX = "observation.images."


def camera_name(camera_key: str) -> str:
    """Return the camera name of a recording key ``observation.images.<name>``."""
    if not isinstance(camera_key, str) or not camera_key.startswith(CAMERA_KEY_PREFIX):
        raise ValueError(
            f"Camera keys must look like {CAMERA_KEY_PREFIX}<name>, got {camera_key!r}."
        )
    name = camera_key.removeprefix(CAMERA_KEY_PREFIX)
    if not name or "/" in name:
        raise ValueError(f"Invalid camera name in {camera_key!r}.")
    return name


def camera_images(
    observation: Mapping[str, Any], cameras: Iterable[str]
) -> list[torch.Tensor | Any]:
    """Return ``observation["images"][name]`` for each camera, in that order."""
    images = observation[IMAGES]
    selected = []
    for camera in cameras:
        if camera not in images or images[camera] is None:
            raise ValueError(
                f"Observation has no camera {camera!r}; available: {sorted(images)}."
            )
        selected.append(images[camera])
    return selected


def shared_fields(observation: Mapping[str, Any]) -> dict[str, Any]:
    """The fields every consumer may read: images, states, task and subtask
    descriptions, embodiments and extras. Anything else a producer attached
    (recorded poses, model diagnostics) is left out. Images are shared, not
    copied.
    """
    prepared = {
        IMAGES: dict(observation.get(IMAGES) or {}),
        "states": observation.get("states"),
        "task_descriptions": (
            list(observation["task_descriptions"])
            if observation.get("task_descriptions") is not None
            else None
        ),
    }
    if observation.get(SUBTASK_DESCRIPTIONS) is not None:
        prepared[SUBTASK_DESCRIPTIONS] = list(observation[SUBTASK_DESCRIPTIONS])
    if observation.get(EMBODIMENTS) is not None:
        prepared[EMBODIMENTS] = list(observation[EMBODIMENTS])
    if observation.get(EXTRAS) is not None:
        prepared[EXTRAS] = observation[EXTRAS]
    return prepared


def select_rows(value: Any, rows: torch.Tensor) -> Any:
    """Rows ``rows`` of a batched observation (tensors, lists, mappings)."""
    if torch.is_tensor(value):
        return value[rows.to(value.device)]
    if isinstance(value, Mapping):
        return {key: select_rows(item, rows) for key, item in value.items()}
    if isinstance(value, list):
        return [value[index] for index in rows.tolist()]
    return value


def scatter(groups: Sequence[tuple[torch.Tensor, Any]], count: int) -> Any:
    """Batches of row groups as one batch of ``count`` rows, each group at its
    rows; every leaf takes the widest dtype of its groups (casting up is
    exact)."""
    rows = [index for index, _ in groups]

    def merge(*leaves: torch.Tensor) -> torch.Tensor:
        dtype = functools.reduce(torch.promote_types, [leaf.dtype for leaf in leaves])
        merged = torch.zeros(
            (count, *leaves[0].shape[1:]), dtype=dtype, device=leaves[0].device
        )
        for index, leaf in zip(rows, leaves, strict=True):
            merged[index.to(merged.device)] = leaf.to(merged.device, dtype)
        return merged

    return tree_map(merge, *[batch for _, batch in groups])
