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

"""Validate the policy weights and assets selected for OpenPI."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

#: The ``action_normalization`` of a checkpoint with bounded actions:
#: valid-window min/max mapped to [-1, 1] and clipped.
BOUNDED_ACTION_NORMALIZATION = "valid_window_minmax_clip_v1"


@dataclass(frozen=True)
class CheckpointContract:
    #: The ``env_type`` the checkpoint was trained on.
    embodiment: str
    #: Normalization statistics, relative to the checkpoint.
    norm_stats: str
    #: Width of every ``state`` and ``actions`` statistic.
    stats_dim: int
    #: Statistics that must be present and finite.
    stats_keys: tuple[str, ...]
    #: Require ``std > 0`` (otherwise ``std >= 0``).
    positive_std: bool
    #: Expected fields of the checkpoint's ``config.json`` (none if absent).
    config_json: Mapping[str, Any] | None = None
    image_resolution: tuple[int, int] | None = None
    #: Actions decode from bounded min/max (the ``q01``/``q99`` of the action
    #: statistics) instead of the data config's normalization; the
    #: ``action_normalization.json`` next to the statistics declares it.
    bounded_actions: bool = False


def checkpoint_contract(config_name: str) -> CheckpointContract:
    """Resolve the same checkpoint requirements for preflight and inference."""
    from rehearsal.policies.openpi.dataconfig import resolve_config

    return resolve_config(config_name).checkpoint


def openpi_tokenizer_path() -> Path:
    """Require OpenPI's existing local tokenizer before any download helper runs."""
    from openpi.shared import download

    root = (
        Path(os.environ.get("OPENPI_DATA_HOME", download.DEFAULT_CACHE_DIR))
        .expanduser()
        .resolve()
    )
    path = root / "big_vision/paligemma_tokenizer.model"
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(
            "OpenPI requires an existing local tokenizer. Set OPENPI_DATA_HOME "
            f"to its cache root; missing {path}. Downloads are disabled."
        )
    if download._should_invalidate_cache(root, path):
        raise ValueError("OpenPI tokenizer cache is expired; downloads are disabled.")
    return path


def _require_fields(actual: Any, expected: Mapping[str, Any], name: str) -> None:
    for key, value in expected.items():
        item = actual.get(key) if isinstance(actual, Mapping) else None
        if isinstance(value, Mapping):
            _require_fields(item, value, f"{name}.{key}")
        elif item != value:
            raise ValueError(f"OpenPI checkpoint {name}.{key} must be {value!r}.")


def checkpoint_weights(root: Path) -> tuple[Path, bool]:
    """Return the weights and whether this is an OpenPI SFT export."""
    trained = root / "actor/model_state_dict/full_weights.pt"
    if trained.is_file():
        return trained, False
    # OpenPI saves EMA and live weights side by side. SFT serves the EMA.
    return root / "model.safetensors", True


def validate_checkpoint(config_name: str, root: str | Path) -> None:
    """Check the selected weights and the assets used by the transforms."""
    contract = checkpoint_contract(config_name)
    root = Path(root).expanduser().resolve()
    weights, sft = checkpoint_weights(root)
    if sft and contract.config_json is not None:
        payload = json.loads((root / "config.json").read_text())
        _require_fields(payload, contract.config_json, "config.json")
    if not weights.is_file():
        raise FileNotFoundError(f"OpenPI checkpoint file missing: {weights}")
    validate_norm_stats(contract, root)


def validate_norm_stats(contract: CheckpointContract, root: Path) -> None:
    """Check the statistics and optional action bounds the transforms consume."""
    path = root / contract.norm_stats
    if not path.is_file():
        raise FileNotFoundError(f"OpenPI checkpoint file missing: {path}")
    stats = json.loads(path.read_text())
    stats = stats.get("norm_stats", stats)
    for name in ("state", "actions"):
        for key in contract.stats_keys:
            value = np.asarray(stats[name][key])
            if (
                value.shape != (contract.stats_dim,)
                or not np.isfinite(value).all()
                or (
                    key == "std"
                    and (value <= 0 if contract.positive_std else value < 0).any()
                )
            ):
                raise ValueError(f"Invalid OpenPI norm stats: {name}.{key}")
    if contract.bounded_actions:
        path = path.with_name("action_normalization.json")
        bounds = json.loads(path.read_text())
        if (
            bounds["action_normalization"] != BOUNDED_ACTION_NORMALIZATION
            or bounds["action_min"] != stats["actions"]["q01"]
            or bounds["action_max"] != stats["actions"]["q99"]
        ):
            raise ValueError(
                f"{path} must declare {BOUNDED_ACTION_NORMALIZATION} with the "
                "actions' q01 and q99 as their bounds."
            )
