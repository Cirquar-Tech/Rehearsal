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

"""Per-request Cosmos3 contracts for a single set of diffusion weights.

A plain cosmos_wm_serving.json is a single protocol. A version 2 envelope
maps env_type to full protocols. Registry IDs, not potentially ambiguous
robot family names, select the training record inside cosmos_config.json.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .config import SERVING_CONTRACT_FILENAME, CosmosConfig


def _freeze(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    return value


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate Cosmos serving key {key!r}.")
        result[key] = value
    return result


def _check_registry(name: str, item: Mapping[str, Any], config: CosmosConfig) -> None:
    index = item.get("embodiment_id")
    if type(index) is not int or index not in config.cosmos_embodiments:
        raise ValueError(
            f"Cosmos {name} has no training entry for embodiment_id={index!r}."
        )
    spec = config.embodiment(index)
    layout = config.cosmos_embodiment(index)
    if not config.state_stream or spec.state is None:
        raise ValueError(f"Cosmos {name} requires an exported state stream.")
    expected = {
        "views": list(layout.cameras),
        "domain_id": layout.domain_id,
        "height": layout.per_view_size[0],
        "width": layout.per_view_size[1],
        "fps": spec.fps,
        "chunk_length": config.temporal.action_length,
        "action_dim": spec.action.dim,
        "state_dim": spec.state.dim,
        "action_stream_dim": layout.action_dim,
        "state_stream_dim": spec.state.encoded_dim,
        "max_action_dim": config.model.max_action_dim,
    }
    for key, value in expected.items():
        if isinstance(item.get(key), bool) or item.get(key) != value:
            raise ValueError(
                f"Cosmos {name}.{key} differs from training entry {index}: "
                f"expected {value!r}, got {item.get(key)!r}."
            )


def load_contract(checkpoint: str | Path) -> dict[str, Any]:
    """Read the original serving file, preserving its JSON representation."""
    path = Path(checkpoint).expanduser() / SERVING_CONTRACT_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. Expected a converted Cosmos serving checkpoint."
        )
    raw = json.loads(path.read_text(), object_pairs_hook=_unique)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return raw


def load_protocols(checkpoint: str | Path) -> Mapping[str, Mapping[str, Any]]:
    """Read and freeze the checkpoint protocols. The empty key is single-mode only."""
    raw = load_contract(checkpoint)
    if "contracts" not in raw:
        if type(raw.get("version", 1)) is not int or raw.get("version", 1) != 1:
            raise ValueError("A single Cosmos serving contract must use version 1.")
        return _freeze({"": raw})
    if (
        set(raw) != {"version", "contracts"}
        or type(raw["version"]) is not int
        or raw["version"] != 2
    ):
        raise ValueError("A Cosmos serving registry must have version 2 and contracts.")
    entries = raw["contracts"]
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Cosmos contracts must be a nonempty map keyed by env_type.")
    config = None
    ids = set()
    for name, item in entries.items():
        if (
            not name.strip()
            or not isinstance(item, dict)
            or not isinstance(item.get("embodiment"), str)
            or not item["embodiment"]
        ):
            raise ValueError(f"Invalid Cosmos serving entry {name!r}.")
        if item.get("conditioning") != "registry":
            raise ValueError(
                f"Cosmos {name} in a joint package needs registry conditioning."
            )
        if config is None:
            config = CosmosConfig.load(Path(checkpoint).expanduser())
        _check_registry(name, item, config)
        index = item["embodiment_id"]
        if index in ids:
            raise ValueError(
                f"Cosmos contracts reuse training entry embodiment_id={index}."
            )
        ids.add(index)
        if item.get("temporal_compression_factor") != 4:
            raise ValueError(
                f"Cosmos {name}.temporal_compression_factor must match the 4x VAE."
            )
        if type(item.get("temporal_modality_margin")) is not int:
            raise ValueError(
                f"Cosmos {name}.temporal_modality_margin must be an integer."
            )
        for key in ("base_fps", "temporal_modality_margin"):
            value = item.get(key)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"Cosmos {name}.{key} must be positive.")
    return _freeze(entries)


def select_protocol(
    checkpoint: str | Path, env_type: str
) -> tuple[str, Mapping[str, Any]]:
    """Resolve a single adapter, including when it is served alone by a joint export."""
    entries = load_protocols(checkpoint)
    key = "" if "" in entries else env_type
    if key not in entries:
        raise ValueError(f"Cosmos checkpoint has no serving contract for {env_type!r}.")
    return key, entries[key]
