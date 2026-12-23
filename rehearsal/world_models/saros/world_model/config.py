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

"""Portable Saros configuration and the train/inference request contract.

This module contains no model or trainer code. It defines the configuration
stored with every checkpoint (temporal profile, conditioning settings and the
embodiment registry) and the raw request shared by training, inference and
rollout. It is dependency-light so configurations can be inspected without
importing PyTorch.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .schema import (
    CameraView,
    Embodiment,
    EmbodimentRegistry,
    exact_mapping,
)

SAROS_CONFIG_VERSION = 1
SAROS_CONFIG_FILENAME = "saros_config.json"
"""Checkpoint sidecar file name."""


def _require_mapping_fields(
    payload: Mapping[str, Any],
    *,
    name: str,
    required: Iterable[str],
    allowed: Optional[Iterable[str]] = None,
) -> None:
    exact_mapping(payload, name, required, () if allowed is None else allowed)


def _require_int(name: str, value: Any, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_finite(name: str, value: Any) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _float_tuple(name: str, values: Sequence[Any]) -> Tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of numbers")
    return tuple(
        _require_finite(f"{name}[{index}]", value) for index, value in enumerate(values)
    )


def _shape(value: Any, name: str) -> Tuple[int, ...]:
    """Return a strict rectangular shape for tensors, arrays or nested lists."""
    tensor_shape = getattr(value, "shape", None)
    if tensor_shape is not None:
        try:
            return tuple(int(item) for item in tensor_shape)
        except (TypeError, ValueError):
            raise TypeError(f"{name} has an invalid shape {tensor_shape!r}")

    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        return ()
    length = len(value)
    if length == 0:
        return (0,)
    child_shape = _shape(value[0], f"{name}[0]")
    for index in range(1, length):
        current = _shape(value[index], f"{name}[{index}]")
        if current != child_shape:
            raise ValueError(
                f"{name} must be rectangular; element 0 has shape {child_shape} but element {index} has shape {current}"
            )
    return (length,) + child_shape


def _as_python_list(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, tuple):
        return [_as_python_list(item) for item in value]
    if isinstance(value, list):
        return [_as_python_list(item) for item in value]
    return value


@dataclass(frozen=True)
class TemporalSpec:
    """A native Wan VAE temporal window.

    ``condition_frames`` is always ``4m+1`` and ``prediction_frames`` is always
    a positive multiple of four.  No padding or implicit rounding is permitted.
    """

    condition_frames: int
    prediction_frames: int

    def __post_init__(self) -> None:
        condition = _require_int("condition_frames", self.condition_frames, 1)
        prediction = _require_int("prediction_frames", self.prediction_frames, 1)
        if (condition - 1) % 4 != 0:
            raise ValueError(
                f"condition_frames must have the form 4m+1, got {condition}"
            )
        if prediction % 4 != 0:
            raise ValueError(
                f"prediction_frames must have the form 4n with n>=1, got {prediction}"
            )

    @property
    def total_frames(self) -> int:
        """Condition plus prediction frames (``F``)."""
        return self.condition_frames + self.prediction_frames

    @property
    def condition_latents(self) -> int:
        """VAE latent frames of the condition window (``Lc``)."""
        return 1 + (self.condition_frames - 1) // 4

    @property
    def prediction_latents(self) -> int:
        """VAE latent frames of the predicted window."""
        return self.prediction_frames // 4

    @property
    def total_latents(self) -> int:
        """VAE latent frames of the whole window (``L``)."""
        return self.condition_latents + self.prediction_latents

    @property
    def action_length(self) -> int:
        """Transition actions in the window, one per adjacent frame pair."""
        return self.total_frames - 1

    @property
    def condition_action_length(self) -> int:
        """Transition actions inside the condition window."""
        return self.condition_frames - 1

    # Short mathematical aliases used in papers and shape assertions.
    @property
    def C(self) -> int:
        """Alias of :attr:`condition_frames`."""
        return self.condition_frames

    @property
    def P(self) -> int:
        """Alias of :attr:`prediction_frames`."""
        return self.prediction_frames

    @property
    def F(self) -> int:
        """Alias of :attr:`total_frames`."""
        return self.total_frames

    @property
    def Lc(self) -> int:
        """Alias of :attr:`condition_latents`."""
        return self.condition_latents

    @property
    def L(self) -> int:
        """Alias of :attr:`total_latents`."""
        return self.total_latents

    def to_dict(self) -> Dict[str, int]:
        """Return the JSON form stored in ``saros_config.json``."""
        return {
            "condition_frames": self.condition_frames,
            "prediction_frames": self.prediction_frames,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TemporalSpec":
        """Parse the form written by :meth:`to_dict`; missing keys raise ``ValueError``."""
        _require_mapping_fields(
            payload,
            name="temporal spec",
            required=("condition_frames", "prediction_frames"),
        )
        return cls(
            condition_frames=payload["condition_frames"],
            prediction_frames=payload["prediction_frames"],
        )


@dataclass(frozen=True)
class TemporalTrainingProfile:
    """Config-driven collection of legal temporal buckets."""

    total_frames: Tuple[int, ...] = (9, 13, 17, 21)
    condition_frames: Tuple[int, ...] = (5,)
    prediction_frames: Optional[Tuple[int, ...]] = None

    def __post_init__(self) -> None:
        totals = tuple(
            _require_int("total_frames", item, 1) for item in self.total_frames
        )
        conditions = tuple(
            _require_int("condition_frames", item, 1) for item in self.condition_frames
        )
        object.__setattr__(self, "total_frames", totals)
        object.__setattr__(self, "condition_frames", conditions)
        if self.prediction_frames is not None:
            predictions = tuple(
                _require_int("prediction_frames", item, 1)
                for item in self.prediction_frames
            )
            if (
                not predictions
                or predictions != tuple(sorted(set(predictions)))
                or any(value % 4 for value in predictions)
            ):
                raise ValueError(
                    "prediction_frames must be sorted unique positive multiples of four"
                )
            object.__setattr__(self, "prediction_frames", predictions)
        if not totals or not conditions:
            raise ValueError(
                "temporal profile must contain at least one total and condition length"
            )
        if len(set(totals)) != len(totals) or len(set(conditions)) != len(conditions):
            raise ValueError("temporal profile lengths must be unique")
        if tuple(sorted(totals)) != totals or tuple(sorted(conditions)) != conditions:
            raise ValueError("temporal profile lengths must be sorted")
        for total in totals:
            if (total - 1) % 4 != 0:
                raise ValueError(
                    f"total frame length must have the form 4k+1, got {total}"
                )
        for condition in conditions:
            if (condition - 1) % 4 != 0:
                raise ValueError(
                    f"condition frame length must have the form 4m+1, got {condition}"
                )
        if not self.specs:
            raise ValueError(
                "temporal profile does not contain any legal (condition, prediction) bucket"
            )
        if self.prediction_frames is not None and set(self.prediction_frames) != {
            spec.P for spec in self.specs
        }:
            raise ValueError(
                "prediction_frames contains a length absent from the configured temporal buckets"
            )

    @property
    def specs(self) -> Tuple[TemporalSpec, ...]:
        """Every legal (condition, prediction) window, in configuration order."""
        result = []
        for total in self.total_frames:
            for condition in self.condition_frames:
                prediction = total - condition
                if (
                    prediction > 0
                    and prediction % 4 == 0
                    and (
                        self.prediction_frames is None
                        or prediction in self.prediction_frames
                    )
                ):
                    result.append(TemporalSpec(condition, prediction))
        return tuple(result)

    def contains(self, spec: TemporalSpec) -> bool:
        """Return whether ``spec`` is one of the configured windows."""
        return (
            spec.total_frames in self.total_frames
            and spec.condition_frames in self.condition_frames
            and (
                self.prediction_frames is None
                or spec.prediction_frames in self.prediction_frames
            )
        )

    def validate(self, spec: TemporalSpec) -> TemporalSpec:
        """Return ``spec`` unchanged.

        Raises:
            ValueError: ``spec`` is not one of the configured windows.
        """
        if not self.contains(spec):
            allowed = [
                (item.condition_frames, item.prediction_frames) for item in self.specs
            ]
            raise ValueError(
                f"temporal bucket (C={spec.C}, P={spec.P}) is not in configured profile {allowed}"
            )
        return spec

    def to_dict(self) -> Dict[str, List[int]]:
        """Return the JSON form stored in ``saros_config.json``."""
        payload = {
            "total_frames": list(self.total_frames),
            "condition_frames": list(self.condition_frames),
        }
        if self.prediction_frames is not None:
            payload["prediction_frames"] = list(self.prediction_frames)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TemporalTrainingProfile":
        """Parse the form written by :meth:`to_dict`; unknown or missing keys raise ``ValueError``."""
        _require_mapping_fields(
            payload,
            name="temporal profile",
            allowed=("total_frames", "condition_frames", "prediction_frames"),
            required=("total_frames", "condition_frames"),
        )
        return cls(
            total_frames=tuple(payload["total_frames"]),
            condition_frames=tuple(payload["condition_frames"]),
            prediction_frames=(
                tuple(payload["prediction_frames"])
                if "prediction_frames" in payload
                else None
            ),
        )


@dataclass(frozen=True)
class ActionConditionerConfig:
    """Architecture of the action conditioner.

    Attributes:
        model_hidden_dim: DiT hidden width.
        action_hidden_dim: Action feature width (even, for Fourier features).
        injection: Action injection scheme.
        visibility: ``causal_prefix_v1`` (tokens see actions up to their time)
            or ``full_sample_v1`` (tokens see the sample's whole action chunk).
    """

    model_hidden_dim: int = 3072
    action_hidden_dim: int = 256
    injection: str = "dual_v2"
    visibility: str = "causal_prefix_v1"

    def __post_init__(self) -> None:
        _require_int("model_hidden_dim", self.model_hidden_dim, 1)
        _require_int("action_hidden_dim", self.action_hidden_dim, 1)
        if self.action_hidden_dim % 2:
            raise ValueError("action_hidden_dim must be even for Fourier features")
        if self.injection != "dual_v2":
            raise ValueError(f"unsupported action injection {self.injection!r}")
        if self.visibility not in ("causal_prefix_v1", "full_sample_v1"):
            raise ValueError(f"unsupported action visibility {self.visibility!r}")

    def to_dict(self) -> Dict[str, Any]:
        """Return the JSON form stored in ``saros_config.json``."""
        return {
            "model_hidden_dim": self.model_hidden_dim,
            "action_hidden_dim": self.action_hidden_dim,
            "injection": self.injection,
            "visibility": self.visibility,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ActionConditionerConfig":
        """Parse the form written by :meth:`to_dict`; unknown or missing keys raise ``ValueError``."""
        _require_mapping_fields(
            payload,
            name="action conditioner config",
            required=(
                "model_hidden_dim",
                "action_hidden_dim",
                "injection",
                "visibility",
            ),
        )
        return cls(**dict(payload))


def normalize_letterbox_content_sizes(
    sizes: Sequence[Sequence[int]], resize_mode: str
) -> Tuple[Tuple[int, int, int, int], ...]:
    """Canonical (canvas H, canvas W, inner H, inner W) overrides."""
    if not isinstance(sizes, (list, tuple)):
        raise ValueError("letterbox_content_sizes must be a sequence")
    result = []
    for entry in sizes:
        if (
            not isinstance(entry, (list, tuple))
            or len(entry) != 4
            or any(type(x) is not int or x <= 0 for x in entry)
        ):
            raise ValueError(
                "letterbox_content_sizes entries require four positive integers"
            )
        height, width, inner_height, inner_width = entry
        if inner_height > height or inner_width > width:
            raise ValueError("letterbox content must fit inside its canvas")
        result.append(tuple(entry))
    if len({row[:2] for row in result}) != len(result):
        raise ValueError("letterbox_content_sizes contains duplicate canvases")
    if result and resize_mode != "letterbox":
        raise ValueError("letterbox_content_sizes requires letterbox resize_mode")
    return tuple(sorted(result))


@dataclass(frozen=True)
class SarosVisualConfig:
    """Versioned visual-token semantics for a world-model checkpoint.

    Version 3 keeps camera views explicit through the VAE and patch embedder.
    Tokens from all surviving views of one sample share the normal Wan
    self-attention sequence, while RoPE coordinates restart independently for
    every view.  Consequently, view order is not a learned camera identity.
    """

    layout: str = "explicit_views_v1"
    fusion: str = "sample_global_self_attention"
    position_encoding: str = "per_view_3d_rope"
    variable_view_count: bool = True
    view_dropout_probability: float = 0.1
    permute_views: bool = True
    geometry_conditioning: str = "optional_intrinsics_extrinsics_v1"
    resize_mode: str = "stretch"
    letterbox_content_sizes: Tuple[Tuple[int, int, int, int], ...] = ()

    def __post_init__(self) -> None:
        if self.layout != "explicit_views_v1":
            raise ValueError("v3 requires the explicit view layout")
        if self.fusion != "sample_global_self_attention":
            raise ValueError("explicit views require sample-global self-attention")
        if self.position_encoding != "per_view_3d_rope":
            raise ValueError("explicit views require per-view 3D RoPE")
        probability = _require_finite(
            "view_dropout_probability", self.view_dropout_probability
        )
        if not 0.0 <= probability <= 1.0:
            raise ValueError("view_dropout_probability must be in [0, 1]")
        object.__setattr__(self, "view_dropout_probability", probability)
        if self.variable_view_count is not True:
            raise ValueError("v3 requires variable_view_count=true")
        if not isinstance(self.permute_views, bool):
            raise TypeError("permute_views must be bool")
        if self.geometry_conditioning not in (
            "none",
            "optional_intrinsics_extrinsics_v1",
        ):
            raise ValueError(
                f"unsupported geometry conditioning {self.geometry_conditioning!r}"
            )

        if self.resize_mode not in ("stretch", "letterbox"):
            raise ValueError("resize_mode must be 'stretch' or 'letterbox'")
        object.__setattr__(
            self,
            "letterbox_content_sizes",
            normalize_letterbox_content_sizes(
                self.letterbox_content_sizes,
                self.resize_mode,
            ),
        )

    def image_content_size(self, width: int, height: int) -> Optional[Tuple[int, int]]:
        """Return an optional inner (width, height) for this output canvas."""
        for h, w, ih, iw in self.letterbox_content_sizes:
            if (h, w) == (height, width):
                return iw, ih
        return None

    def to_dict(self) -> Dict[str, Any]:
        """Return the JSON form stored in ``saros_config.json``."""
        payload = {
            "layout": self.layout,
            "fusion": self.fusion,
            "position_encoding": self.position_encoding,
            "variable_view_count": self.variable_view_count,
            "view_dropout_probability": self.view_dropout_probability,
            "permute_views": self.permute_views,
            "geometry_conditioning": self.geometry_conditioning,
        }
        # Preserve serialized identities of checkpoints predating letterbox.
        if self.resize_mode != "stretch":
            payload["resize_mode"] = self.resize_mode
        if self.letterbox_content_sizes:
            payload["letterbox_content_sizes"] = [
                list(row) for row in self.letterbox_content_sizes
            ]
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SarosVisualConfig":
        """Parse the form written by :meth:`to_dict`; unknown or missing keys raise ``ValueError``."""
        _require_mapping_fields(
            payload,
            name="visual conditioning config",
            allowed=(
                "layout",
                "fusion",
                "position_encoding",
                "variable_view_count",
                "view_dropout_probability",
                "permute_views",
                "geometry_conditioning",
                "resize_mode",
                "letterbox_content_sizes",
            ),
            required=(
                "layout",
                "fusion",
                "position_encoding",
                "variable_view_count",
                "view_dropout_probability",
                "permute_views",
                "geometry_conditioning",
            ),
        )
        return cls(**dict(payload))


@dataclass(frozen=True)
class SarosTextConfig:
    """Frozen per-view UMT5 metadata encoder contract.

    Classifier-free guidance and negative prompts are deliberately absent from
    this world-model variant. Every visual view attends only to the embedding
    of its exact task/camera prompt. If an episode has no task annotation, the
    versioned formatter emits a camera-only prompt instead of inventing one.
    """

    enabled: bool = True
    encoder: str = "umt5_xxl_encoder"
    model_id: str = "google/umt5-xxl"
    hidden_dim: int = 4096
    max_length: int = 512
    template_version: str = "wan_view_metadata_v2"
    frozen: bool = True
    cfg_scale: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool) or not isinstance(self.frozen, bool):
            raise TypeError("text enabled/frozen flags must be bool")
        if self.enabled:
            if self.encoder != "umt5_xxl_encoder":
                raise ValueError("v3 text conditioning requires encoder-only UMT5")
            if not isinstance(self.model_id, str) or not self.model_id.strip():
                raise ValueError("text model_id must be a non-empty string")
            _require_int("text hidden_dim", self.hidden_dim, 1)
            _require_int("text max_length", self.max_length, 1)
            if self.template_version not in (
                "wan_view_metadata_v2",
                "wan_joint_metadata_v1",
            ):
                raise ValueError("unsupported view prompt template")
            if not self.frozen:
                raise ValueError("the UMT5 metadata encoder must remain frozen")
        cfg_scale = _require_finite("cfg_scale", self.cfg_scale)
        if cfg_scale != 1.0:
            raise ValueError("Saros metadata conditioning uses cfg_scale=1")
        object.__setattr__(self, "cfg_scale", cfg_scale)

    def to_dict(self) -> Dict[str, Any]:
        """Return the JSON form stored in ``saros_config.json``."""
        return {
            "enabled": self.enabled,
            "encoder": self.encoder,
            "model_id": self.model_id,
            "hidden_dim": self.hidden_dim,
            "max_length": self.max_length,
            "template_version": self.template_version,
            "frozen": self.frozen,
            "cfg_scale": self.cfg_scale,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SarosTextConfig":
        """Parse the form written by :meth:`to_dict`; unknown or missing keys raise ``ValueError``."""
        _require_mapping_fields(
            payload,
            name="text conditioning config",
            required=(
                "enabled",
                "encoder",
                "model_id",
                "hidden_dim",
                "max_length",
                "template_version",
                "frozen",
                "cfg_scale",
            ),
        )
        return cls(**dict(payload))


@dataclass
class SarosConfig:
    """Portable, versioned configuration stored with each checkpoint.

    Attributes:
        version: Configuration format version.
        backbone: Video backbone the DiT was initialized from.
        temporal: Allowed condition/prediction lengths.
        action_conditioner: Action conditioner architecture.
        visual: Visual-token conditioning.
        text: Per-view text conditioning.
        embodiments: Embodiments the checkpoint serves.
    """

    version: int = SAROS_CONFIG_VERSION
    backbone: str = "Wan2.2-TI2V-5B"
    temporal: TemporalTrainingProfile = field(default_factory=TemporalTrainingProfile)
    action_conditioner: ActionConditionerConfig = field(
        default_factory=ActionConditionerConfig
    )
    visual: SarosVisualConfig = field(default_factory=SarosVisualConfig)
    text: SarosTextConfig = field(default_factory=SarosTextConfig)
    embodiments: EmbodimentRegistry = field(default_factory=EmbodimentRegistry)

    def __post_init__(self) -> None:
        if self.version != SAROS_CONFIG_VERSION:
            raise ValueError(f"unsupported Saros config version {self.version!r}")
        if not isinstance(self.backbone, str) or not self.backbone.strip():
            raise ValueError("backbone must be a non-empty string")
        if not isinstance(self.embodiments, EmbodimentRegistry):
            raise TypeError("embodiments must be an EmbodimentRegistry")
        if self.visual.layout != "explicit_views_v1":
            raise ValueError("Saros requires the explicit view layout")
        if not self.text.enabled or not self.text.frozen:
            raise ValueError("Saros requires frozen per-view text conditioning")
        if self.text.hidden_dim != 4096:
            raise ValueError("Saros UMT5 text hidden_dim must be 4096")

    @property
    def joint_state(self) -> bool:
        """Whether the model conditions on and predicts native state."""
        return self.embodiments.joint_state

    def action_model_config(self) -> Dict[str, Any]:
        """Return the DiT action-conditioner architecture."""
        return {
            "max_action_dim": self.embodiments.max_action_dim,
            "max_embodiments": self.embodiments.capacity,
            **self.action_conditioner.to_dict(),
        }

    def state_model_config(self) -> Dict[str, Any]:
        """Return the DiT state-conditioner architecture (joint models)."""
        return {
            "max_state_dim": self.embodiments.max_state_dim,
            "max_embodiments": self.embodiments.capacity,
        }

    def embodiment(self, key: Union[int, str]) -> Embodiment:
        """Return an embodiment by ID, name or unique dataset name."""
        if isinstance(key, str):
            key = self.embodiments.resolve(key)
        return self.embodiments.get(key)

    def to_dict(self) -> Dict[str, Any]:
        """Return the complete JSON form stored in ``saros_config.json``."""
        return {
            "version": self.version,
            "backbone": self.backbone,
            "temporal": self.temporal.to_dict(),
            "action_conditioner": self.action_conditioner.to_dict(),
            "visual": self.visual.to_dict(),
            "text": self.text.to_dict(),
            "embodiments": self.embodiments.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SarosConfig":
        """Parse the form written by :meth:`to_dict`.

        Raises:
            ValueError: The version is unsupported, or a key is unknown, missing or invalid.
        """
        fields = (
            "version",
            "backbone",
            "temporal",
            "action_conditioner",
            "visual",
            "text",
            "embodiments",
        )
        # Report an unsupported version before diagnosing its fields.
        _require_mapping_fields(
            payload, name="Saros config", required=("version",), allowed=fields
        )
        if payload["version"] != SAROS_CONFIG_VERSION:
            raise ValueError(f"unsupported Saros config version {payload['version']!r}")
        _require_mapping_fields(payload, name="Saros config", required=fields)
        return cls(
            version=payload["version"],
            backbone=payload["backbone"],
            temporal=TemporalTrainingProfile.from_dict(payload["temporal"]),
            action_conditioner=ActionConditionerConfig.from_dict(
                payload["action_conditioner"]
            ),
            visual=SarosVisualConfig.from_dict(payload["visual"]),
            text=SarosTextConfig.from_dict(payload["text"]),
            embodiments=EmbodimentRegistry.from_dict(payload["embodiments"]),
        )

    def save(self, path: Union[str, Path]) -> None:
        """Write the configuration to a ``.json``, ``.yaml`` or ``.yml`` file.

        YAML requires PyYAML. Existing files are overwritten.
        """
        destination = Path(path)
        payload = self.to_dict()
        suffix = destination.suffix.lower()
        if suffix == ".json":
            text = (
                json.dumps(
                    payload,
                    indent=2,
                    sort_keys=True,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
        elif suffix in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as exc:
                raise RuntimeError(
                    "PyYAML is required to save YAML configs; use a .json path instead"
                ) from exc
            text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        else:
            raise ValueError("config path must end in .json, .yaml or .yml")
        destination.write_text(text, encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "SarosConfig":
        """Read a configuration written by :meth:`save` (``.json``, ``.yaml`` or ``.yml``)."""
        source = Path(path)
        suffix = source.suffix.lower()
        text = source.read_text(encoding="utf-8")
        if suffix == ".json":
            payload = json.loads(text)
        elif suffix in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as exc:
                raise RuntimeError(
                    "PyYAML is required to load YAML configs; use a .json path instead"
                ) from exc
            payload = yaml.safe_load(text)
        else:
            raise ValueError("config path must end in .json, .yaml or .yml")
        if not isinstance(payload, Mapping):
            raise ValueError("Saros config root must be a mapping")
        return cls.from_dict(payload)


def _normalize_and_pad_python(
    matrix: Any,
    embodiment: Embodiment,
    action_length: int,
    max_action_dim: int,
    valid_mask: Sequence[bool],
) -> List[List[float]]:
    action = embodiment.action
    values = _as_python_list(matrix)
    shape = _shape(values, "actions")
    if shape != (action_length, action.dim):
        raise ValueError(
            f"embodiment {embodiment.name!r} actions must have shape [{action_length}, {action.dim}], got {shape}"
        )
    result = []
    for is_valid, row in zip(valid_mask, values):
        if not is_valid:
            result.append([0.0] * max_action_dim)
            continue
        # Normalize, then zero-pad to the model width. Invalid transitions skip
        # normalization and stay exact zeros.
        normalized = action.normalize_row(row)
        result.append(normalized + [0.0] * (max_action_dim - action.encoded_dim))
    return result


def _stack_like(reference: Any, values: List[List[List[float]]]) -> Any:
    """Convert prepared Python values back to the input tensor/array backend."""
    module_name = type(reference).__module__.split(".")[0]
    if module_name == "torch":
        import torch

        # The action conditioner contract is always float32, independent of a
        # dataset's storage dtype (including float16/float64 and integers).
        return torch.as_tensor(values, dtype=torch.float32, device=reference.device)
    if module_name == "numpy":
        import numpy

        return numpy.asarray(values, dtype=numpy.float32)
    return values


def _bool_like(reference: Any, values: Any) -> Any:
    module_name = type(reference).__module__.split(".")[0]
    if module_name == "torch":
        import torch

        return torch.as_tensor(values, dtype=torch.bool, device=reference.device)
    if module_name == "numpy":
        import numpy

        return numpy.asarray(values, dtype=bool)
    return values


def _int_like(reference: Any, values: Sequence[int]) -> Any:
    module_name = type(reference).__module__.split(".")[0]
    if module_name == "torch":
        import torch

        return torch.as_tensor(values, dtype=torch.long, device=reference.device)
    if module_name == "numpy":
        import numpy

        return numpy.asarray(values, dtype=numpy.int64)
    return tuple(values)


def _float_like(reference: Any, values: Any) -> Any:
    module_name = type(reference).__module__.split(".")[0]
    if module_name == "torch":
        import torch

        return torch.as_tensor(values, dtype=torch.float32, device=reference.device)
    if module_name == "numpy":
        import numpy

        return numpy.asarray(values, dtype=numpy.float32)
    return values


def _backend_reference(value: Any) -> Any:
    """Find a tensor/array inside a possibly ragged outer Python batch."""
    module_name = type(value).__module__.split(".")[0]
    if module_name in ("torch", "numpy"):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and value:
        return _backend_reference(value[0])
    return value


def _normalize_valid_mask(
    values: Any, batch_size: int, action_length: int
) -> List[List[bool]]:
    if _shape(values, "action_valid_mask") != (batch_size, action_length):
        raise ValueError(
            f"action_valid_mask must have shape [{batch_size}, {action_length}], "
            f"got {_shape(values, 'action_valid_mask')}"
        )
    result = []
    for batch_index, row in enumerate(values):
        output_row = []
        for time_index, value in enumerate(row):
            if isinstance(value, bool):
                output_row.append(value)
            elif isinstance(value, int) and value in (0, 1):
                output_row.append(bool(value))
            else:
                raise TypeError(
                    f"action_valid_mask[{batch_index}][{time_index}] must be bool or 0/1, got {value!r}"
                )
        result.append(output_row)
    return result


def normalize_action_reference_poses(
    value: Any, embodiments: Sequence[Embodiment]
) -> Optional[Tuple[Optional[Tuple[float, ...]], ...]]:
    """Validate optional raw per-sample references without transforming actions.

    Ragged arm counts use a length-B sequence of flat xyz/xyzw poses (or None).
    References describe the last conditioning frame, in the embodiment's
    coordinates; they are metadata, never normalized state or inferred FK.
    """
    if value is None:
        return None
    values = _as_python_list(value)
    if (
        not isinstance(values, Sequence)
        or isinstance(values, (str, bytes))
        or len(values) != len(embodiments)
    ):
        raise ValueError("action_reference_pose_xyzw must be a length-B sequence")
    result = []
    for index, (pose, embodiment) in enumerate(zip(values, embodiments)):
        if pose is None:
            result.append(None)
            continue
        if embodiment.chunk_anchor is None:
            raise ValueError(
                "action_reference_pose_xyzw requires a chunk-anchor embodiment"
            )
        arms = embodiment.chunk_anchor.arm_names
        pose = _as_python_list(pose)
        if _shape(pose, f"action_reference_pose_xyzw[{index}]") == (len(arms), 7):
            pose = [number for arm_pose in pose for number in arm_pose]
        if _shape(pose, f"action_reference_pose_xyzw[{index}]") != (7 * len(arms),):
            raise ValueError(
                "action_reference_pose_xyzw must contain xyz/xyzw for each arm"
            )
        pose = tuple(
            _require_finite("action_reference_pose_xyzw", number) for number in pose
        )
        for arm in range(len(arms)):
            quaternion = pose[7 * arm + 3 : 7 * arm + 7]
            norm = math.hypot(*quaternion)
            if not math.isfinite(norm) or norm < 1e-12:
                raise ValueError(
                    "action_reference_pose_xyzw contains an invalid quaternion"
                )
        result.append(pose)
    return tuple(result)


def _embodiment_ids(
    values: Any, registry: EmbodimentRegistry, batch_size: int
) -> List[int]:
    ids = _as_python_list(values)
    if isinstance(ids, (int, str)):
        ids = [ids]
    if (
        not isinstance(ids, Sequence)
        or isinstance(ids, bytes)
        or len(ids) != batch_size
    ):
        raise ValueError("embodiment_ids must contain one ID or domain name per sample")
    result = []
    for index, item in enumerate(ids):
        if isinstance(item, str):
            result.append(registry.resolve(item))
        elif isinstance(item, bool) or not isinstance(item, int):
            raise TypeError(f"embodiment_ids[{index}] must be an integer or a name")
        else:
            result.append(registry.id_of(item))
    return result


@dataclass(frozen=True)
class SarosRequest:
    """One batched window of observations, task metadata and actions.

    ``embodiment_ids`` holds one embodiment ID or domain name per sample.
    Chunk-anchor embodiments require every historical and future EEF action to
    already use the last conditioning frame's reference. ``prepare`` only
    normalizes these actions; optional reference metadata never reanchors them
    and no future observed pose is required.
    """

    condition_images: Any
    actions: Any
    embodiment_ids: Any
    prediction_frame_length: int
    task_texts: Any
    views: Any
    action_valid_mask: Optional[Any] = None
    action_timestamps: Optional[Any] = None
    condition_states: Optional[Any] = None
    state_timestamps: Optional[Any] = None
    state_valid_mask: Optional[Any] = None
    state_field_mask: Optional[Any] = None
    action_reference_pose_xyzw: Optional[Any] = None

    def prepare(
        self,
        registry: EmbodimentRegistry,
        temporal_profile: Optional[TemporalTrainingProfile] = None,
    ) -> "SarosBatch":
        """Validate, normalize and pad the request for the model."""
        image_shape = _shape(self.condition_images, "condition_images")
        if len(image_shape) != 6:
            raise ValueError(
                f"condition_images must have shape [B,V,C,H,W,3], got {image_shape}"
            )
        batch_size, view_count, condition_frames, height, width, channels = image_shape
        if batch_size < 1 or height < 1 or width < 1 or channels != 3:
            raise ValueError(
                f"condition_images must be non-empty RGB views, got {image_shape}"
            )
        if view_count < 1:
            raise ValueError("condition_images must contain at least one view")
        temporal = TemporalSpec(condition_frames, self.prediction_frame_length)
        if temporal_profile is not None:
            temporal_profile.validate(temporal)

        embodiment_ids = _embodiment_ids(self.embodiment_ids, registry, batch_size)
        embodiments = [registry.get(index) for index in embodiment_ids]

        action_references = normalize_action_reference_poses(
            self.action_reference_pose_xyzw, embodiments
        )

        if self.action_valid_mask is None:
            masks = [[True] * temporal.action_length for _ in range(batch_size)]
        else:
            masks = _normalize_valid_mask(
                _as_python_list(self.action_valid_mask),
                batch_size,
                temporal.action_length,
            )

        # A heterogeneous Python batch is intentionally ragged in its final
        # dimension.  Treat that as the per-sample representation below rather
        # than rejecting it as a malformed dense tensor.
        try:
            action_shape = _shape(self.actions, "actions")
        except ValueError:
            action_shape = ()
        action_samples: List[Any]
        if len(action_shape) == 3:
            if (
                action_shape[0] != batch_size
                or action_shape[1] != temporal.action_length
            ):
                raise ValueError(
                    f"actions must have batch/time shape [{batch_size}, {temporal.action_length}], got {action_shape}"
                )
            dense_dim = action_shape[2]
            required_dim = max(item.action.dim for item in embodiments)
            if dense_dim != required_dim:
                raise ValueError(
                    f"dense actions must use the largest action dim in this batch ({required_dim}), got {dense_dim}; "
                    "use a per-sample sequence for heterogeneous raw dimensions"
                )
            action_samples = [self.actions[index] for index in range(batch_size)]
        else:
            if (
                not isinstance(self.actions, Sequence)
                or len(self.actions) != batch_size
            ):
                raise ValueError(
                    "actions must be a dense [B,T,D] value or a length-B sequence of [T,D_i] values"
                )
            action_samples = list(self.actions)

        prepared_values = []
        channel_masks = []
        for index, (sample, embodiment) in enumerate(zip(action_samples, embodiments)):
            action_dim = embodiment.action.dim
            sample_values = _as_python_list(sample)
            sample_shape = _shape(sample_values, f"actions[{index}]")
            # A dense heterogeneous batch is already padded to its largest input
            # dimension.  Only the embodiment's own action channels are real.
            if len(action_shape) == 3 and sample_shape[1] > action_dim:
                for row_index, row in enumerate(sample_values):
                    if not masks[index][row_index]:
                        continue
                    if any(
                        _require_finite("padded action", value) != 0.0
                        for value in row[action_dim:]
                    ):
                        raise ValueError(
                            f"dense actions[{index}][{row_index}] contains non-zero channels beyond action dim {action_dim}"
                        )
                sample_values = [row[:action_dim] for row in sample_values]
            prepared_values.append(
                _normalize_and_pad_python(
                    sample_values,
                    embodiment,
                    temporal.action_length,
                    registry.max_action_dim,
                    masks[index],
                )
            )
            channel_masks.append(
                [True] * embodiment.action.encoded_dim
                + [False] * (registry.max_action_dim - embodiment.action.encoded_dim)
            )

        if self.action_timestamps is None:
            timestamp_values = [
                [
                    (time_index + 1) / item.fps
                    for time_index in range(temporal.action_length)
                ]
                for item in embodiments
            ]
        else:
            timestamp_values = _as_python_list(self.action_timestamps)
            timestamp_shape = _shape(timestamp_values, "action_timestamps")
            if timestamp_shape != (batch_size, temporal.action_length):
                raise ValueError(
                    f"action_timestamps must have shape [{batch_size}, {temporal.action_length}], got {timestamp_shape}"
                )
            for batch_index, (row, mask) in enumerate(zip(timestamp_values, masks)):
                previous = None
                for time_index, (value, is_valid) in enumerate(zip(row, mask)):
                    if not is_valid:
                        row[time_index] = 0.0
                        continue
                    value = _require_finite(
                        f"action_timestamps[{batch_index}][{time_index}]", value
                    )
                    row[time_index] = value
                    if previous is not None and value <= previous:
                        raise ValueError(
                            "valid action_timestamps must be strictly increasing"
                        )
                    previous = value

        for row, mask in zip(timestamp_values, masks):
            for time_index, is_valid in enumerate(mask):
                if not is_valid:
                    row[time_index] = 0.0

        reference = _backend_reference(self.actions)
        prepared_actions = _stack_like(reference, prepared_values)
        prepared_mask = _bool_like(reference, masks)
        prepared_channel_mask = _bool_like(reference, channel_masks)
        prepared_embodiment_ids = _int_like(reference, embodiment_ids)
        prepared_timestamps = _float_like(reference, timestamp_values)

        if self.task_texts is None:
            raise ValueError("v3 requests require task_texts metadata")
        if isinstance(self.task_texts, (str, bytes)):
            raise TypeError("task_texts must be a batch sequence, not a scalar")
        task_texts = tuple(self.task_texts)
        if len(task_texts) != batch_size or any(
            not isinstance(value, str) for value in task_texts
        ):
            raise ValueError("task_texts must contain one string per sample")

        raw_views = self.views
        if raw_views is None:
            raise ValueError("v3 requests require structured view metadata")
        raw_views = tuple(raw_views)
        if raw_views and all(
            isinstance(item, (CameraView, Mapping)) for item in raw_views
        ):
            raise TypeError("views must be batch-nested as [B][V]")
        if len(raw_views) != batch_size:
            raise ValueError("views must contain one view list per sample")
        normalized_views = []
        for sample_index, (sample_views, embodiment) in enumerate(
            zip(raw_views, embodiments)
        ):
            if isinstance(sample_views, (str, bytes)):
                raise TypeError(f"views[{sample_index}] must be a sequence")
            sample_views = tuple(sample_views)
            if len(sample_views) != view_count:
                raise ValueError(
                    f"views[{sample_index}] has {len(sample_views)} entries but images contain {view_count} views"
                )
            normalized = tuple(
                item if isinstance(item, CameraView) else CameraView.from_dict(item)
                for item in sample_views
            )
            embodiment.visual.validate_views(normalized, sample_index=sample_index)
            normalized_views.append(normalized)
        views = tuple(normalized_views)

        prepared_state = None
        if registry.joint_state:
            if self.condition_states is None:
                raise ValueError("joint-state requests require condition_states")
            prepared_state = registry.prepare_states(
                self.condition_states,
                embodiment_ids,
                valid_mask=self.state_valid_mask,
                field_mask=self.state_field_mask,
                timestamps=self.state_timestamps,
            )
            if tuple(prepared_state.states.shape[:2]) != (batch_size, condition_frames):
                raise ValueError(
                    "condition_states must match image batch and condition frame length"
                )
        elif any(
            value is not None
            for value in (
                self.condition_states,
                self.state_timestamps,
                self.state_valid_mask,
                self.state_field_mask,
            )
        ):
            raise ValueError(
                "state request fields require embodiments with native state"
            )

        return SarosBatch(
            condition_images=self.condition_images,
            actions=prepared_actions,
            action_valid_mask=prepared_mask,
            action_channel_mask=prepared_channel_mask,
            embodiment_ids=prepared_embodiment_ids,
            action_timestamps=prepared_timestamps,
            action_fps=tuple(item.fps for item in embodiments),
            temporal=temporal,
            max_action_dim=registry.max_action_dim,
            task_texts=task_texts,
            views=views,
            condition_states=None if prepared_state is None else prepared_state.states,
            state_timestamps=None
            if prepared_state is None
            else prepared_state.timestamps,
            state_valid_mask=None
            if prepared_state is None
            else prepared_state.valid_mask,
            state_field_mask=None
            if prepared_state is None
            else prepared_state.field_mask,
            max_state_dim=0 if prepared_state is None else registry.max_state_dim,
            action_reference_pose_xyzw=action_references,
        )


@dataclass(frozen=True)
class SarosBatch:
    """A validated request in model form, produced by :meth:`SarosRequest.prepare`.

    Actions are padded to ``max_action_dim`` with ``action_channel_mask`` marking
    real channels; ``condition_states`` and its masks are set only for
    embodiments with native state.
    """

    condition_images: Any
    actions: Any
    action_valid_mask: Any
    action_channel_mask: Any
    embodiment_ids: Any
    action_timestamps: Any
    action_fps: Tuple[float, ...]
    temporal: TemporalSpec
    max_action_dim: int
    task_texts: Tuple[str, ...]
    views: Tuple[Tuple[CameraView, ...], ...]
    condition_states: Any = None
    state_timestamps: Any = None
    state_valid_mask: Any = None
    state_field_mask: Any = None
    max_state_dim: int = 0
    action_reference_pose_xyzw: Optional[Any] = None

    def __post_init__(self) -> None:
        image_shape = _shape(self.condition_images, "condition_images")
        if len(image_shape) == 6:
            batch_size, view_count = image_shape[:2]
        else:
            batch_size, view_count = -1, -1
        expected_actions = (
            batch_size,
            self.temporal.action_length,
            self.max_action_dim,
        )
        if (
            len(image_shape) != 6
            or image_shape[0] < 1
            or view_count < 1
            or image_shape[2] != self.temporal.condition_frames
            or image_shape[-3] < 1
            or image_shape[-2] < 1
            or image_shape[-1] != 3
        ):
            raise ValueError(
                "prepared condition image shape disagrees with temporal spec"
            )
        if _shape(self.actions, "actions") != expected_actions:
            raise ValueError(
                f"prepared actions must have shape {expected_actions}, "
                f"got {_shape(self.actions, 'actions')}"
            )
        if _shape(self.action_valid_mask, "action_valid_mask") != expected_actions[:2]:
            raise ValueError("prepared action_valid_mask has invalid shape")
        if _shape(self.action_channel_mask, "action_channel_mask") != (
            batch_size,
            self.max_action_dim,
        ):
            raise ValueError("prepared action_channel_mask has invalid shape")
        if _shape(self.embodiment_ids, "embodiment_ids") != (batch_size,):
            raise ValueError("prepared embodiment_ids has invalid shape")
        if _shape(self.action_timestamps, "action_timestamps") != expected_actions[:2]:
            raise ValueError("prepared action_timestamps has invalid shape")
        if self.condition_states is not None:
            expected_states = (
                batch_size,
                self.temporal.condition_frames,
                self.max_state_dim,
            )
            if _shape(self.condition_states, "condition_states") != expected_states:
                raise ValueError("prepared condition_states has invalid shape")
            if _shape(self.state_field_mask, "state_field_mask") != expected_states:
                raise ValueError("prepared state_field_mask has invalid shape")
            if _shape(self.state_valid_mask, "state_valid_mask") != expected_states[:2]:
                raise ValueError("prepared state_valid_mask has invalid shape")
            if _shape(self.state_timestamps, "state_timestamps") != expected_states[:2]:
                raise ValueError("prepared state_timestamps has invalid shape")
        if len(self.action_fps) != batch_size or any(
            value <= 0.0 for value in self.action_fps
        ):
            raise ValueError("prepared action_fps has invalid shape or values")
        if len(self.task_texts) != batch_size or any(
            not isinstance(value, str) for value in self.task_texts
        ):
            raise ValueError("prepared task_texts must contain one string per sample")
        if len(self.views) != batch_size:
            raise ValueError("prepared views must contain one list per sample")
        for sample_views in self.views:
            if len(sample_views) != view_count or any(
                not isinstance(view, CameraView) for view in sample_views
            ):
                raise ValueError("prepared view metadata disagrees with image views")


__all__ = [
    "SAROS_CONFIG_FILENAME",
    "SAROS_CONFIG_VERSION",
    "ActionConditionerConfig",
    "SarosBatch",
    "SarosConfig",
    "SarosRequest",
    "SarosTextConfig",
    "SarosVisualConfig",
    "TemporalSpec",
    "TemporalTrainingProfile",
    "normalize_action_reference_poses",
]
