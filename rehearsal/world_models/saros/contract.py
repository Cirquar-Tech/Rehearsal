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

"""Read-only startup validation for the frozen Saros world-model runtime."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rehearsal.world_models.saros.world_model.schema import CHUNK_ANCHOR_FORMAT

# Saros's name for commanded EEF targets expressed at the last condition frame.
CHUNK_ANCHOR_CONTRACT = "condition_last_observed_inverse_command_target_local_rot6d_v1"


def _wan_latent_len(num_frames: int) -> int:
    return (int(num_frames) - 1) // 4 + 1


def validate_wan_sampling_config(
    *,
    num_inference_steps: Any = 50,
    sigma_shift: Any = 5.0,
    seed: Any = 0,
) -> None:
    """Validate Wan sampling values before coercion or loading model weights."""
    if type(num_inference_steps) is not int or num_inference_steps < 1:
        raise ValueError("Wan num_inference_steps must be a positive integer.")
    if (
        type(sigma_shift) not in (int, float)
        or not math.isfinite(sigma_shift)
        or sigma_shift <= 0
    ):
        raise ValueError("Wan sigma_shift must be finite and positive.")
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError("Wan seed must be an integer in [-2**63, 2**64-1].")


def validate_wan_temporal_config(
    *,
    num_frames: int,
    condition_frame_length: int,
    chunk: int,
) -> dict[str, int]:
    """Validate Wan latent-boundary temporal settings.

    The checkpoint's sidecar (its embodiments, action width and C/P buckets) is
    validated by :func:`rehearsal.world_models.saros.contract.validate_saros_config`.
    """
    num_frames = int(num_frames)
    condition_frame_length = int(condition_frame_length)
    chunk = int(chunk)
    if not (condition_frame_length >= 1 and chunk >= 1):
        raise ValueError(
            "Wan needs world_model.condition_length >= 1 and target_length >= 1."
        )
    # Wan's VAE packs four frames per latent after the first.
    if condition_frame_length % 4 != 1:
        raise ValueError(
            "Wan world_model.condition_length must be on a latent temporal boundary: "
            "condition_length % 4 == 1."
        )
    if chunk % 4 != 0:
        raise ValueError("Wan requires world_model.target_length % 4 == 0.")
    return {
        "num_frames": num_frames,
        "condition_frame_length": condition_frame_length,
        "chunk": chunk,
        "latent_length": _wan_latent_len(num_frames),
        "condition_latent_length": _wan_latent_len(condition_frame_length),
    }


def validate_wan_rollout_sampling_config(cfg: Any) -> None:
    """Check ``world_model_env.model``'s sampling values."""
    model = cfg.world_model_env.model
    validate_wan_sampling_config(
        num_inference_steps=model.num_inference_steps,
        sigma_shift=model.sigma_shift,
        seed=model.seed,
    )


#: ``world_model_env.model.serving``; ``configs/base.yaml`` sets every one.
SERVING_KEYS = frozenset(
    {"compile", "batching_delay_ms", "reply_timeout_s", "release_memory"}
)


def saros_serving_options(value: Any) -> dict[str, Any]:
    """Check ``world_model_env.model.serving`` without importing SGLang.

    Raises:
        ValueError: A key is missing or unknown, or a value is out of range.
    """
    if not isinstance(value, Mapping) or set(value) != SERVING_KEYS:
        raise ValueError(
            f"world_model_env.model.serving must set exactly {sorted(SERVING_KEYS)}, "
            f"got {sorted(value) if isinstance(value, Mapping) else value!r}."
        )
    options = dict(value)
    for key in ("compile", "release_memory"):
        if type(options[key]) is not bool:
            raise ValueError(f"world_model_env.model.serving.{key} must be boolean.")
    for key, positive in (("batching_delay_ms", False), ("reply_timeout_s", True)):
        number = options[key]
        if (
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not math.isfinite(number)
            or number < 0
            or (positive and number == 0)
        ):
            raise ValueError(
                f"world_model_env.model.serving.{key} must be finite and "
                f"{'positive' if positive else 'non-negative'}."
            )
        options[key] = float(number)
    return options


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Saros {name} must be a JSON object.")
    return value


def _require_equal(value: Any, expected: Any, name: str) -> None:
    if (
        value != expected
        or isinstance(value, bool) != isinstance(expected, bool)
        or (type(expected) is int and type(value) is not int)
    ):
        raise ValueError(f"Saros {name} must be {expected!r}, got {value!r}.")


def _path(config: Any, key: str) -> Path:
    value = config[key]
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"Saros requires an explicit local {key} path.")
    path = Path(value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Saros {key} file does not exist: {path}")
    return path


@dataclass(frozen=True)
class SidecarEmbodiment:
    """One embodiment entry of a ``saros_config.json`` sidecar."""

    #: The embodiment's registry ID (its row in the DiT).
    id: int
    #: The embodiment JSON object (``name``, ``dataset``, ``action``, ...).
    payload: Mapping[str, Any]

    @property
    def name(self) -> str:
        return self.payload["name"]

    @property
    def dataset(self) -> str:
        return self.payload["dataset"]

    @property
    def action(self) -> Mapping[str, Any]:
        return _mapping(self.payload.get("action"), f"{self.name}.action")

    @property
    def state(self) -> Mapping[str, Any]:
        return _mapping(self.payload.get("state"), f"{self.name}.state")

    @property
    def visual(self) -> Mapping[str, Any]:
        return _mapping(self.payload.get("visual"), f"{self.name}.visual")

    @property
    def chunk_anchor(self) -> Mapping[str, Any] | None:
        anchor = self.payload.get("chunk_anchor")
        if anchor is None:
            return None
        geometry = _mapping(anchor, f"{self.name}.chunk_anchor")
        _require_equal(
            geometry.get("format"),
            CHUNK_ANCHOR_FORMAT,
            f"{self.name}.chunk_anchor.format",
        )
        return geometry


def _datasets(entry: Mapping[str, Any]) -> tuple[Any, ...]:
    """Dataset names that select an embodiment: its ``dataset`` and its sources'."""
    sources = entry.get("sources", [])
    if not isinstance(sources, list) or any(
        not isinstance(source, dict) for source in sources
    ):
        raise ValueError(
            f"Saros embodiment {entry.get('name')!r} sources must be a list of objects."
        )
    return (entry.get("dataset"), *(source.get("dataset") for source in sources))


def resolve_embodiment(payload: Mapping[str, Any], name: Any) -> SidecarEmbodiment:
    """Find ``world_model_env.model.domain`` among the sidecar's embodiments.

    As in Saros, ``name`` is an embodiment's ``name``, or a dataset name: an
    embodiment's ``dataset`` or one of its ``sources``. A dataset name prefers
    active embodiments, so a dataset merged into a robot embodiment selects the
    robot rather than a retired entry it replaced.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("Saros requires world_model_env.model.domain.")
    registry = _mapping(payload.get("embodiments"), "embodiments")
    entries = registry.get("embodiments")
    if not isinstance(entries, list) or any(
        not isinstance(entry, dict) or type(entry.get("id")) is not int
        for entry in entries
    ):
        raise ValueError(
            "Saros embodiments.embodiments must be a list of objects with ids."
        )
    matches = [entry for entry in entries if entry.get("name") == name]
    if not matches:
        matches = [entry for entry in entries if name in _datasets(entry)]
        matches = [
            entry for entry in matches if entry.get("status", "active") == "active"
        ] or matches
    if len(matches) > 1:
        raise ValueError(
            f"Saros domain {name!r} names several embodiments "
            f"{sorted(entry['name'] for entry in matches)}; use one of these names."
        )
    if not matches:
        datasets = sorted(
            {str(dataset) for entry in entries for dataset in _datasets(entry)}
        )
        raise ValueError(f"Saros sidecar has no domain {name!r}; datasets: {datasets}.")
    entry = dict(matches[0])
    return SidecarEmbodiment(entry.pop("id"), entry)


def encoded_width(spec: Mapping[str, Any]) -> int:
    """Width of an action/state spec after Saros's 6D rotation encoding."""
    return sum(
        6 if field.get("rotation") is not None else int(field["size"])
        for field in spec.get("fields", [])
    )


def _validate_normalization(spec: Mapping[str, Any], name: str) -> None:
    normalization = _mapping(spec.get("normalization"), f"{name}.normalization")
    _require_equal(normalization.get("kind"), "meanstd", f"{name}.normalization.kind")
    width = encoded_width(spec)
    for key in ("mean", "std"):
        values = normalization.get(key)
        if (
            not isinstance(values, list)
            or len(values) != width
            or any(
                type(value) not in (int, float)
                or not math.isfinite(value)
                or (key == "std" and value <= 0)
                for value in values
            )
        ):
            raise ValueError(
                f"Saros {name}.normalization.{key} must have {width} finite entries; std must be positive."
            )


def validate_saros_config(
    model_cfg: Any,
    *,
    condition_length: int,
    target_length: int,
) -> dict[str, Any]:
    """Validate local runtime assets and the selected embodiment's sidecar contract.

    This imports the selected Saros entry without building a model, reading
    checkpoint weights or changing the config. The caller still uses Saros's
    strict loader to validate the complete sidecar and checkpoint tensor topology.

    Args:
        model_cfg: The world_model_env.model mapping or Hydra config.
        condition_length: Number of past observations supplied to Wan.
        target_length: Number of actual future actions in each imagined chunk.

    Returns:
        The sidecar JSON object, without modifications.

    Raises:
        ValueError: An embodiment, source revision or runtime option is incompatible.
        FileNotFoundError: An explicitly configured local asset is absent.
    """
    for name, value in (
        ("condition_length", condition_length),
        ("target_length", target_length),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"Saros {name} must be a positive integer.")
    from rehearsal.world_models.saros.embodiments import saros_embodiment

    embodiment = saros_embodiment(model_cfg)
    checkpoint = _path(model_cfg, "init_checkpoint")
    if checkpoint.suffix.lower() != ".safetensors":
        raise ValueError("Saros init_checkpoint must be a portable .safetensors file.")
    sidecar = _path(model_cfg, "saros_config_path")
    if sidecar.resolve() != (checkpoint.parent / "saros_config.json").resolve():
        raise ValueError(
            "Saros saros_config_path must be the init_checkpoint sibling saros_config.json."
        )
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read Saros sidecar JSON: {sidecar}.") from error
    _mapping(payload, "sidecar")
    _require_equal(payload.get("version"), 1, "version (Saros v1 sidecar required)")
    _require_equal(
        _mapping(payload.get("visual"), "visual").get("layout"),
        "explicit_views_v1",
        "visual.layout",
    )
    _require_equal(
        _mapping(payload.get("action_conditioner"), "action_conditioner").get(
            "visibility"
        ),
        "full_sample_v1",
        "action_conditioner.visibility",
    )
    text_config = _mapping(payload.get("text"), "text")
    for key, value in (("enabled", True), ("frozen", True)):
        _require_equal(text_config.get(key), value, f"text.{key}")
    temporal = _mapping(payload.get("temporal"), "temporal")
    predictions = temporal.get("prediction_frames")
    if "prediction_frames" in temporal and (
        not isinstance(predictions, list)
        or not predictions
        or any(
            type(value) is not int or value <= 0 or value % 4 for value in predictions
        )
        or predictions != sorted(set(predictions))
    ):
        raise ValueError(
            "Saros temporal.prediction_frames must be sorted unique positive multiples of four."
        )
    # The checkpoint must have been trained on this condition/prediction bucket.
    if (
        condition_length not in temporal.get("condition_frames", [])
        or condition_length + target_length not in temporal.get("total_frames", [])
        or (predictions is not None and target_length not in predictions)
    ):
        raise ValueError(
            f"Saros sidecar has no C{condition_length}/P{target_length} temporal bucket."
        )
    selected = resolve_embodiment(payload, model_cfg["domain"])
    # A robot embodiment names its robot; its sources name the datasets.
    datasets = _datasets(selected.payload)
    if not set(datasets) & set(embodiment.domains):
        raise ValueError(
            f"Saros embodiment {model_cfg['embodiment']!r} serves domains "
            f"{list(embodiment.domains)} but sidecar entry {selected.name!r} "
            f"has datasets {list(datasets)}."
        )
    visual = embodiment.validate_embodiment(model_cfg, selected)
    views = visual["cameras"]
    configured_views = model_cfg["view_metadata"]
    if configured_views != views:
        raise ValueError(
            "Saros view_metadata must exactly match the sidecar camera metadata and order."
        )
    image_size = model_cfg["image_size"]
    if not isinstance(image_size, Sequence) or list(image_size) not in visual.get(
        "training_resolution_buckets", []
    ):
        raise ValueError(
            "Saros image_size must be one of the sidecar's training_resolution_buckets."
        )
    resize_mode = payload["visual"].get("resize_mode", "stretch")
    if resize_mode not in ("stretch", "letterbox"):
        raise ValueError("Saros visual.resize_mode must be stretch or letterbox.")
    from rehearsal.world_models.saros.serving.contract import SarosServingAssets

    SarosServingAssets.from_model_config(model_cfg).resolved()
    return payload
