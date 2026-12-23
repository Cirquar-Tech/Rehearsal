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

"""Embodiment schemas: what one robot's actions, state and cameras mean.

An :class:`Embodiment` is the complete, typed description of one data domain
served by a Saros checkpoint: its action and native-state layouts with their
normalization, its cameras, its clock and (optionally) its chunk-anchor action
geometry. An :class:`EmbodimentRegistry` assigns each embodiment the integer
row it owns in the model's per-embodiment parameters.

Everything the model or the data loaders act on is a typed field. ``source``
mappings on the action and state specs carry preparation provenance (dataset
adapters, statistics receipts, kinematics) that data loaders verify against
prepared data; the model never reads them.

This module is dependency-light: tensor methods import Torch lazily so that
configurations can be inspected without it.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from .rotations import matrix_quaternion, rot6d_matrix, rotation_matrix

ROTATIONS = {"rotvec": 3, "euler_xyz": 3, "quaternion_xyzw": 4, "quaternion_wxyz": 4}
"""Rotation encodings a field may use, with their native widths."""

TIMINGS = ("fixed_fps", "frame_index", "physical_time")
"""How sample times are derived: ``fixed_fps`` from row index and ``fps``,
``frame_index`` from the stored frame index at a fixed 25 Hz encoding scale,
``physical_time`` from explicit per-frame physical timestamps."""

CHUNK_ANCHOR_FORMAT = "absolute_eef_geometry"
"""Format of absolute end-effector poses used to anchor an action chunk."""


def exact_mapping(
    payload: Any,
    name: str,
    required: Iterable[str],
    optional: Iterable[str] = (),
) -> Mapping[str, Any]:
    """Require a mapping with exactly the given keys.

    Deserialization is a wire-format boundary: misspelled or unknown keys are
    errors rather than silently ignored.

    Args:
        payload: Value to check.
        name: Name used in error messages.
        required: Keys that must be present.
        optional: Keys that may be present.

    Returns:
        ``payload`` unchanged.

    Raises:
        TypeError: ``payload`` is not a mapping.
        ValueError: A required key is missing or an unknown key is present.
    """
    if not isinstance(payload, Mapping):
        raise TypeError(f"{name} must be a mapping")
    required = frozenset(required)
    missing = sorted(required.difference(payload))
    unknown = sorted(set(payload).difference(required, optional))
    if missing:
        raise ValueError(f"{name} is missing required fields: {', '.join(missing)}")
    if unknown:
        raise ValueError(f"{name} contains unsupported fields: {', '.join(unknown)}")
    return payload


def canonical_json(payload: Any) -> str:
    """Serialize ``payload`` deterministically (sorted keys, no NaN)."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _int(name: str, value: Any, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _finite(name: str, value: Any) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _floats(name: str, values: Sequence[Any]) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of numbers")
    return tuple(
        _finite(f"{name}[{index}]", value) for index, value in enumerate(values)
    )


def _json_mapping(name: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    try:
        canonical_json(dict(value))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be JSON serializable") from error
    return dict(value)


def _size(name: str, value: Any, multiple: int = 1) -> tuple[int, int]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 2
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in value
        )
    ):
        raise ValueError(f"{name} must be [height, width] with positive integers")
    if any(item % multiple for item in value):
        raise ValueError(f"{name} must be divisible by {multiple}")
    return int(value[0]), int(value[1])


@dataclass(frozen=True)
class Field:
    """A named, contiguous channel range of an action or state vector.

    Attributes:
        name: Unique name within its vector.
        start: First channel.
        size: Number of channels.
        unit: Physical unit or value convention.
        rotation: For state fields, the rotation encoding of this range; the
            model sees it as a 6D rotation (first two rotation-matrix columns).
        description: Free-form meaning of the field.
    """

    name: str
    start: int
    size: int = 1
    unit: str = ""
    rotation: Optional[str] = None
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("field name must be a non-empty string")
        _int(f"field {self.name!r} start", self.start)
        _int(f"field {self.name!r} size", self.size, 1)
        if self.rotation is not None and ROTATIONS.get(self.rotation) != self.size:
            raise ValueError(
                f"field {self.name!r} rotation must be one of {sorted(ROTATIONS)} "
                "with its native width"
            )
        if not isinstance(self.unit, str) or not isinstance(self.description, str):
            raise TypeError(f"field {self.name!r} unit and description must be strings")

    @property
    def stop(self) -> int:
        """One past the last channel."""
        return self.start + self.size

    @property
    def encoded_size(self) -> int:
        """Channels this field occupies after encoding."""
        return self.size if self.rotation is None else 6

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {
            "name": self.name,
            "start": self.start,
            "size": self.size,
            "unit": self.unit,
            "rotation": self.rotation,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Field":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(
            payload,
            "field",
            ("name", "start", "size", "unit", "rotation", "description"),
        )
        return cls(**dict(payload))


@dataclass(frozen=True)
class Normalization:
    """Per-channel normalization of an encoded vector.

    ``identity`` leaves values unchanged, ``meanstd`` computes
    ``(x - mean) / std`` and ``quantile`` maps ``[low, high]`` to ``[-1, 1]``
    (optionally clipping first).

    Attributes:
        kind: ``identity``, ``meanstd`` or ``quantile``.
        mean: ``meanstd`` channel means.
        std: ``meanstd`` positive channel standard deviations.
        low: ``quantile`` lower bounds.
        high: ``quantile`` upper bounds, each greater than its lower bound.
        clip: ``quantile`` only: clip to ``[low, high]`` before mapping.
    """

    kind: str = "identity"
    mean: tuple[float, ...] = ()
    std: tuple[float, ...] = ()
    low: tuple[float, ...] = ()
    high: tuple[float, ...] = ()
    clip: bool = False

    def __post_init__(self) -> None:
        if self.kind not in ("identity", "meanstd", "quantile"):
            raise ValueError(f"unsupported normalization kind {self.kind!r}")
        for name in ("mean", "std", "low", "high"):
            object.__setattr__(self, name, _floats(name, getattr(self, name)))
        if not isinstance(self.clip, bool):
            raise TypeError("normalization clip must be bool")
        statistics = {"meanstd": ("mean", "std"), "quantile": ("low", "high")}.get(
            self.kind, ()
        )
        extraneous = [
            name
            for name in ("mean", "std", "low", "high")
            if getattr(self, name) and name not in statistics
        ]
        if extraneous or (self.clip and self.kind != "quantile"):
            raise ValueError(
                f"{self.kind} normalization does not use {extraneous or ['clip']}"
            )
        if self.kind == "meanstd" and any(value <= 0.0 for value in self.std):
            raise ValueError("normalization std values must be positive")
        if self.kind == "quantile" and any(a >= b for a, b in zip(self.low, self.high)):
            raise ValueError(
                "normalization low values must be smaller than high values"
            )

    def validate_dim(self, width: int) -> None:
        """Require statistics for exactly ``width`` channels."""
        if self.kind == "meanstd" and not len(self.mean) == len(self.std) == width:
            raise ValueError(f"meanstd normalization requires {width} means and stds")
        if self.kind == "quantile" and not len(self.low) == len(self.high) == width:
            raise ValueError(
                f"quantile normalization requires {width} low and high values"
            )

    def normalize_row(self, row: Sequence[float]) -> list[float]:
        """Normalize one row of Python floats (float64 arithmetic)."""
        values = [_finite("value", item) for item in row]
        self.validate_dim(len(values))
        if self.kind == "identity":
            return values
        if self.kind == "meanstd":
            return [
                (value - mean) / std
                for value, mean, std in zip(values, self.mean, self.std)
            ]
        result = []
        for value, low, high in zip(values, self.low, self.high):
            if self.clip:
                value = min(max(value, low), high)
            result.append(2.0 * (value - low) / (high - low) - 1.0)
        return result

    def normalize_tensor(self, values: Any) -> Any:
        """Normalize a tensor whose last dimension holds the channels."""
        if self.kind == "meanstd":
            return (values - values.new_tensor(self.mean)) / values.new_tensor(self.std)
        if self.kind == "quantile":
            if self.clip:
                values = values.clamp(
                    values.new_tensor(self.low), values.new_tensor(self.high)
                )
            span = values.new_tensor(tuple(b - a for a, b in zip(self.low, self.high)))
            return 2 * (values - values.new_tensor(self.low)) / span - 1
        return values

    def denormalize_tensor(self, values: Any) -> Any:
        """Invert :meth:`normalize_tensor` (clipping is not undone)."""
        if self.kind == "meanstd":
            return values * values.new_tensor(self.std) + values.new_tensor(self.mean)
        if self.kind == "quantile":
            span = values.new_tensor(tuple(b - a for a, b in zip(self.low, self.high)))
            return (values + 1) / 2 * span + values.new_tensor(self.low)
        return values

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping holding only this kind's statistics."""
        if self.kind == "meanstd":
            return {"kind": self.kind, "mean": list(self.mean), "std": list(self.std)}
        if self.kind == "quantile":
            return {
                "kind": self.kind,
                "low": list(self.low),
                "high": list(self.high),
                "clip": self.clip,
            }
        return {"kind": self.kind}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Normalization":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        keys = {
            "identity": ("kind",),
            "meanstd": ("kind", "mean", "std"),
            "quantile": ("kind", "low", "high", "clip"),
        }
        kind = payload.get("kind") if isinstance(payload, Mapping) else None
        if kind not in keys:
            raise ValueError(f"unsupported normalization kind {kind!r}")
        exact_mapping(payload, f"{kind} normalization", keys[kind])
        return cls(
            **{
                key: tuple(value) if isinstance(value, list) else value
                for key, value in payload.items()
            }
        )


def _check_fields(
    owner: str, fields: Sequence[Field], dim: int, *, cover: bool
) -> None:
    names: set[str] = set()
    occupied: dict[int, str] = {}
    cursor = 0
    for item in fields:
        if not isinstance(item, Field):
            raise TypeError(f"{owner} fields must be Field instances")
        if item.name in names:
            raise ValueError(f"{owner} has duplicate field {item.name!r}")
        names.add(item.name)
        if item.stop > dim:
            raise ValueError(f"{owner} field {item.name!r} exceeds dim {dim}")
        if cover and item.start != cursor:
            raise ValueError(f"{owner} fields must cover every channel in order")
        cursor = item.stop
        for channel in range(item.start, item.stop):
            if channel in occupied:
                raise ValueError(
                    f"{owner} fields {occupied[channel]!r} and {item.name!r} overlap"
                )
            occupied[channel] = item.name
    if cover and cursor != dim:
        raise ValueError(f"{owner} fields must cover every channel in order")


@dataclass(frozen=True)
class ActionSpec:
    """Layout and normalization of an embodiment's action vector.

    Attributes:
        dim: Native action width.
        fields: Named channel ranges (may leave gaps; no rotations).
        normalization: Normalization of the ``dim`` channels.
        convention: What one action row means (frame, timing, units).
        source: Preparation provenance verified by data loaders: the dataset
            adapter, statistics receipt and action-label origin.
    """

    dim: int
    fields: tuple[Field, ...] = ()
    normalization: Normalization = field(default_factory=Normalization)
    convention: str = ""
    source: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _int("action dim", self.dim, 1)
        object.__setattr__(self, "fields", tuple(self.fields))
        _check_fields("action", self.fields, self.dim, cover=False)
        if any(item.rotation is not None for item in self.fields):
            raise ValueError("action fields cannot declare rotation encodings")
        self.normalization.validate_dim(self.dim)
        if not isinstance(self.convention, str):
            raise TypeError("action convention must be a string")
        object.__setattr__(self, "source", _json_mapping("action source", self.source))

    @property
    def encoded_dim(self) -> int:
        """Width the model consumes before zero padding (equals ``dim``)."""
        return self.dim

    def normalize_row(self, row: Sequence[Any]) -> list[float]:
        """Normalize one native action row to Python floats.

        Raises:
            ValueError: The row width differs from ``dim``.
        """
        if len(row) != self.dim:
            raise ValueError(f"action rows must have {self.dim} values, got {len(row)}")
        return self.normalization.normalize_row(row)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {
            "dim": self.dim,
            "fields": [item.to_dict() for item in self.fields],
            "normalization": self.normalization.to_dict(),
            "convention": self.convention,
            "source": dict(self.source),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ActionSpec":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(
            payload,
            "action",
            ("dim", "fields", "normalization", "convention", "source"),
        )
        return cls(
            dim=payload["dim"],
            fields=tuple(Field.from_dict(item) for item in payload["fields"]),
            normalization=Normalization.from_dict(payload["normalization"]),
            convention=payload["convention"],
            source=payload["source"],
        )


@dataclass(frozen=True)
class StateSpec:
    """Layout and normalization of an embodiment's native physical state.

    Rotation fields are encoded as 6D rotations, so ``encoded_dim`` may exceed
    ``dim``. Normalization applies to the encoded channels and never clips.

    Attributes:
        dim: Native state width.
        fields: Named channel ranges covering ``[0, dim)`` in order. Defaults
            to one identity field named ``state``.
        normalization: Normalization of the ``encoded_dim`` channels.
        convention: What one state row means (frame, timing, units).
        source: Preparation provenance verified by data loaders: source
            columns, statistics receipt and kinematics descriptors.
    """

    dim: int
    fields: tuple[Field, ...] = ()
    normalization: Normalization = field(default_factory=Normalization)
    convention: str = ""
    source: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _int("state dim", self.dim, 1)
        object.__setattr__(
            self, "fields", tuple(self.fields) or (Field("state", 0, self.dim),)
        )
        _check_fields("state", self.fields, self.dim, cover=True)
        self.normalization.validate_dim(self.encoded_dim)
        if self.normalization.clip:
            raise ValueError("state normalization must not clip targets")
        if not isinstance(self.convention, str):
            raise TypeError("state convention must be a string")
        object.__setattr__(self, "source", _json_mapping("state source", self.source))

    @property
    def encoded_dim(self) -> int:
        """Width after rotation encoding."""
        return sum(item.encoded_size for item in self.fields)

    def encode_mask(self, mask: Any) -> Any:
        """Map a native ``[..., dim]`` field mask to encoded channels.

        A rotation channel block is valid only when its whole native range is.
        """
        import torch

        mask = torch.as_tensor(mask, dtype=torch.bool)
        if mask.shape[-1] != self.dim:
            raise ValueError("state field mask width disagrees with the state spec")
        return torch.cat(
            [
                mask[..., item.start : item.stop]
                if item.rotation is None
                else mask[..., item.start : item.stop]
                .all(-1, keepdim=True)
                .expand(*mask.shape[:-1], 6)
                for item in self.fields
            ],
            -1,
        )

    def encode_tensor(self, values: Any, field_mask: Any = None) -> Any:
        """Encode native ``[..., dim]`` values without normalization.

        Masked channels become zeros; a masked rotation encodes as zeros.

        Raises:
            ValueError: Widths disagree or a valid channel is not finite.
        """
        import torch

        values = torch.as_tensor(values)
        if not values.is_floating_point():
            values = values.float()
        if values.shape[-1] != self.dim:
            raise ValueError("native state width disagrees with the state spec")
        mask = (
            torch.ones_like(values, dtype=torch.bool)
            if field_mask is None
            else torch.as_tensor(field_mask, dtype=torch.bool, device=values.device)
        )
        if mask.shape != values.shape:
            raise ValueError("state field mask must match native state shape")
        if not bool(torch.isfinite(values.masked_select(mask)).all()):
            raise ValueError("valid native state fields must be finite")
        values = torch.where(mask, values, torch.zeros_like(values))
        blocks = []
        for item in self.fields:
            block = values[..., item.start : item.stop]
            if item.rotation is not None:
                valid = mask[..., item.start : item.stop].all(-1, keepdim=True)
                identity = torch.zeros_like(block)
                if item.rotation == "quaternion_xyzw":
                    identity[..., 3] = 1
                elif item.rotation == "quaternion_wxyz":
                    identity[..., 0] = 1
                matrix = rotation_matrix(
                    torch.where(valid, block, identity), item.rotation
                )
                block = torch.cat((matrix[..., :, 0], matrix[..., :, 1]), -1)
                block = torch.where(valid, block, torch.zeros_like(block))
            blocks.append(block)
        return torch.cat(blocks, -1)

    def normalize_tensor(self, values: Any, field_mask: Any = None) -> Any:
        """Encode and normalize native values; masked channels become zeros."""
        import torch

        encoded = self.normalization.normalize_tensor(
            self.encode_tensor(values, field_mask)
        )
        if field_mask is not None:
            mask = self.encode_mask(torch.as_tensor(field_mask, device=encoded.device))
            encoded = torch.where(mask, encoded, torch.zeros_like(encoded))
        return encoded

    def decode_tensor(self, values: Any, denormalize: bool = True) -> Any:
        """Map encoded ``[..., encoded_dim]`` values back to native channels."""
        import torch

        values = torch.as_tensor(values)
        if values.shape[-1] != self.encoded_dim:
            raise ValueError("encoded state width disagrees with the state spec")
        if denormalize:
            values = self.normalization.denormalize_tensor(values)
        blocks, cursor = [], 0
        for item in self.fields:
            block = values[..., cursor : cursor + item.encoded_size]
            cursor += item.encoded_size
            if item.rotation is not None:
                matrix = rot6d_matrix(block)
                quaternion = matrix_quaternion(matrix)
                if item.rotation == "quaternion_xyzw":
                    block = quaternion
                elif item.rotation == "quaternion_wxyz":
                    block = quaternion[..., (3, 0, 1, 2)]
                elif item.rotation == "rotvec":
                    sine = torch.linalg.vector_norm(
                        quaternion[..., :3], dim=-1, keepdim=True
                    )
                    angle = 2 * torch.atan2(sine, quaternion[..., 3:4])
                    block = quaternion[..., :3] * torch.where(
                        sine > 1e-7,
                        angle / sine.clamp_min(1e-7),
                        torch.full_like(sine, 2),
                    )
                else:
                    pitch = torch.asin((-matrix[..., 2, 0]).clamp(-1, 1))
                    roll = torch.atan2(matrix[..., 2, 1], matrix[..., 2, 2])
                    yaw = torch.atan2(matrix[..., 1, 0], matrix[..., 0, 0])
                    singular = pitch.cos().abs() < 1e-6
                    roll = torch.where(
                        singular,
                        torch.atan2(-matrix[..., 1, 2], matrix[..., 1, 1]),
                        roll,
                    )
                    yaw = torch.where(singular, torch.zeros_like(yaw), yaw)
                    block = torch.stack((roll, pitch, yaw), -1)
            blocks.append(block)
        return torch.cat(blocks, -1)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {
            "dim": self.dim,
            "fields": [item.to_dict() for item in self.fields],
            "normalization": self.normalization.to_dict(),
            "convention": self.convention,
            "source": dict(self.source),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StateSpec":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(
            payload, "state", ("dim", "fields", "normalization", "convention", "source")
        )
        return cls(
            dim=payload["dim"],
            fields=tuple(Field.from_dict(item) for item in payload["fields"]),
            normalization=Normalization.from_dict(payload["normalization"]),
            convention=payload["convention"],
            source=payload["source"],
        )


@dataclass(frozen=True)
class CameraView:
    """Stable camera identity plus optional calibrated geometry for one view.

    Attributes:
        camera_key: Dataset key of the camera stream.
        description: Prompt text describing the camera.
        dropout_protected: Whether view dropout must keep this camera.
        intrinsics: ``fx, fy, cx, cy`` or a flattened 3x3 matrix.
        reference_from_camera: Flattened 3x4 or 4x4 camera-to-reference pose.
    """

    camera_key: str
    description: str
    dropout_protected: bool = False
    intrinsics: Optional[tuple[float, ...]] = None
    reference_from_camera: Optional[tuple[float, ...]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.camera_key, str) or not self.camera_key.strip():
            raise ValueError("camera_key must be a non-empty string")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("camera description must be a non-empty string")
        if not isinstance(self.dropout_protected, bool):
            raise TypeError("dropout_protected must be bool")
        if self.intrinsics is not None:
            values = _floats("intrinsics", self.intrinsics)
            if len(values) not in (4, 9):
                raise ValueError("intrinsics must contain fx,fy,cx,cy or a 3x3 matrix")
            object.__setattr__(self, "intrinsics", values)
        if self.reference_from_camera is not None:
            values = _floats("reference_from_camera", self.reference_from_camera)
            if len(values) not in (12, 16):
                raise ValueError(
                    "reference_from_camera must be a flattened 3x4 or 4x4 transform"
                )
            object.__setattr__(self, "reference_from_camera", values)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping; absent geometry is omitted."""
        payload: dict[str, Any] = {
            "camera_key": self.camera_key,
            "description": self.description,
            "dropout_protected": self.dropout_protected,
        }
        if self.intrinsics is not None:
            payload["intrinsics"] = list(self.intrinsics)
        if self.reference_from_camera is not None:
            payload["reference_from_camera"] = list(self.reference_from_camera)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CameraView":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(
            payload,
            "camera view",
            ("camera_key", "description", "dropout_protected"),
            ("intrinsics", "reference_from_camera"),
        )
        return cls(
            camera_key=payload["camera_key"],
            description=payload["description"],
            dropout_protected=payload["dropout_protected"],
            intrinsics=None
            if payload.get("intrinsics") is None
            else tuple(payload["intrinsics"]),
            reference_from_camera=(
                None
                if payload.get("reference_from_camera") is None
                else tuple(payload["reference_from_camera"])
            ),
        )


@dataclass(frozen=True)
class VisualSpec:
    """Cameras and image geometry of an embodiment.

    Attributes:
        cameras: Canonical cameras, in prompt order.
        per_view_resize: Default ``[height, width]`` each view is resized to.
        source_resolution: Native recording ``[height, width]``, if fixed.
        training_resolution_buckets: Allowed training ``[height, width]``
            sizes (multiples of 16) including ``per_view_resize``; empty means
            only ``per_view_resize``.
    """

    cameras: tuple[CameraView, ...]
    per_view_resize: tuple[int, int]
    source_resolution: Optional[tuple[int, int]] = None
    training_resolution_buckets: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        cameras = tuple(self.cameras)
        if not cameras or any(not isinstance(item, CameraView) for item in cameras):
            raise ValueError("visual spec requires at least one CameraView")
        keys = [item.camera_key for item in cameras]
        if len(set(keys)) != len(keys):
            raise ValueError("visual spec camera keys must be unique")
        object.__setattr__(self, "cameras", cameras)
        resize = _size("per_view_resize", self.per_view_resize)
        object.__setattr__(self, "per_view_resize", resize)
        if self.source_resolution is not None:
            object.__setattr__(
                self,
                "source_resolution",
                _size("source_resolution", self.source_resolution),
            )
        buckets = tuple(
            _size("training_resolution_buckets entry", item, 16)
            for item in self.training_resolution_buckets
        )
        if len(set(buckets)) != len(buckets):
            raise ValueError("training_resolution_buckets must be unique")
        if buckets and resize not in buckets:
            raise ValueError("training_resolution_buckets must contain per_view_resize")
        object.__setattr__(self, "training_resolution_buckets", buckets)

    @property
    def camera_keys(self) -> tuple[str, ...]:
        """Camera keys in canonical order."""
        return tuple(item.camera_key for item in self.cameras)

    def validate_views(
        self, views: Sequence[CameraView], *, sample_index: int = 0
    ) -> None:
        """Check one sample's runtime cameras against this spec.

        Auxiliary cameras may be dropped and survivors permuted. Protected
        cameras must remain and prompt-bearing identity must match exactly;
        runtime calibration may differ.

        Raises:
            ValueError: The views violate the spec.
        """
        expected = {item.camera_key: item for item in self.cameras}
        keys = [item.camera_key for item in views]
        if len(set(keys)) != len(keys):
            raise ValueError(f"views[{sample_index}] contains duplicate camera keys")
        unknown = sorted(set(keys).difference(expected))
        if unknown:
            raise ValueError(
                f"views[{sample_index}] contains unknown cameras: {', '.join(unknown)}"
            )
        for view in views:
            canonical = expected[view.camera_key]
            if " ".join(view.description.split()) != " ".join(
                canonical.description.split()
            ):
                raise ValueError(
                    f"views[{sample_index}] description for {view.camera_key!r} disagrees "
                    "with the checkpoint"
                )
            if view.dropout_protected != canonical.dropout_protected:
                raise ValueError(
                    f"views[{sample_index}] dropout protection for {view.camera_key!r} "
                    "disagrees with the checkpoint"
                )
        missing = [
            item.camera_key
            for item in self.cameras
            if item.dropout_protected and item.camera_key not in keys
        ]
        if missing:
            raise ValueError(
                f"views[{sample_index}] is missing protected cameras: {', '.join(missing)}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {
            "cameras": [item.to_dict() for item in self.cameras],
            "per_view_resize": list(self.per_view_resize),
            "source_resolution": (
                None if self.source_resolution is None else list(self.source_resolution)
            ),
            "training_resolution_buckets": [
                list(item) for item in self.training_resolution_buckets
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "VisualSpec":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(
            payload,
            "visual",
            (
                "cameras",
                "per_view_resize",
                "source_resolution",
                "training_resolution_buckets",
            ),
        )
        return cls(
            cameras=tuple(CameraView.from_dict(item) for item in payload["cameras"]),
            per_view_resize=tuple(payload["per_view_resize"]),
            source_resolution=(
                None
                if payload["source_resolution"] is None
                else tuple(payload["source_resolution"])
            ),
            training_resolution_buckets=tuple(
                tuple(item) for item in payload["training_resolution_buckets"]
            ),
        )


@dataclass(frozen=True)
class ChunkAnchor:
    """Absolute end-effector geometry of chunk-anchored actions.

    Every action of a sample (history and future) is expressed relative to the
    end-effector pose at the last conditioning frame. Each arm owns 10 leading
    action channels (position, 6D rotation, gripper).

    Attributes:
        geometry: The geometry descriptor recorded with the prepared data;
            data loaders require it to match exactly.
    """

    geometry: Mapping[str, Any]

    def __post_init__(self) -> None:
        geometry = _json_mapping("chunk anchor geometry", self.geometry)
        if geometry.get("format") != CHUNK_ANCHOR_FORMAT:
            raise ValueError(
                f"chunk anchor geometry format must be {CHUNK_ANCHOR_FORMAT!r}"
            )
        if geometry.get("anchor") != "last_condition_frame":
            raise ValueError("chunk anchors must use the last conditioning frame")
        arms = geometry.get("arm_names")
        if (
            not isinstance(arms, list)
            or not arms
            or any(not isinstance(arm, str) or not arm for arm in arms)
            or len(set(arms)) != len(arms)
        ):
            raise ValueError("chunk anchor arm_names must be unique non-empty strings")
        object.__setattr__(self, "geometry", geometry)

    @property
    def arm_names(self) -> tuple[str, ...]:
        """Arms in action-channel order."""
        return tuple(self.geometry["arm_names"])


EMBODIMENT_STATUSES = ("active", "retired")


@dataclass(frozen=True)
class DataSource:
    """One dataset feeding an embodiment's shared robot contract.

    An embodiment is one robot: it owns the model rows, the state/action
    layout and the pooled normalization. Each dataset converted into that
    layout is a source; sources may differ in how their action labels were
    recorded, their timing or the kinematics used to derive poses, and they
    record those facts here rather than becoming separate embodiments.

    Attributes:
        name: Source name, unique within the embodiment.
        dataset: Dataset name. A dataset name selects this embodiment (see
            :meth:`EmbodimentRegistry.resolve`).
        provenance: JSON metadata: action-label origin, command timing,
            kinematics or base transforms, row counts and normalization metadata.
    """

    name: str
    dataset: str
    provenance: Mapping[str, Any]

    def __post_init__(self) -> None:
        for label in ("name", "dataset"):
            value = getattr(self, label)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"data source {label} must be a non-empty string")
        object.__setattr__(
            self, "provenance", _json_mapping("provenance", self.provenance)
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {
            "name": self.name,
            "dataset": self.dataset,
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DataSource":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(payload, "data source", ("name", "dataset", "provenance"))
        return cls(payload["name"], payload["dataset"], payload["provenance"])


@dataclass(frozen=True)
class Embodiment:
    """Everything a Saros checkpoint knows about one robot.

    Attributes:
        name: Unique domain name; inference selects embodiments by it.
        dataset: Dataset (or robot) label of the embodiment. Several
            embodiments may share one; a dataset name also selects its
            embodiment when exactly one active embodiment uses it.
        fps: Sample rate of actions and states (the index encoding scale for
            ``frame_index`` timing).
        action: Action layout and normalization.
        visual: Cameras and image geometry.
        state: Native-state layout and normalization, for joint models.
        timing: One of :data:`TIMINGS`.
        chunk_anchor: Present when actions are chunk-anchored EEF poses.
        state_prompt: Text the text encoder sees for this embodiment's state
            tokens; required with ``state``. The model is trained on this exact
            text, so the runtime uses it verbatim.
        sources: Datasets converted into this robot's contract. Empty for a
            single-dataset embodiment described by ``dataset`` alone.
        status: ``"active"``, or ``"retired"`` for an entry kept only so that
            checkpoints load. IDs are never reused; retired rows keep their
            parameters but are not trained.
        superseded_by: ID of the embodiment that replaced a retired one.
    """

    name: str
    dataset: str
    fps: float
    action: ActionSpec
    visual: VisualSpec
    state: Optional[StateSpec] = None
    timing: str = "fixed_fps"
    chunk_anchor: Optional[ChunkAnchor] = None
    state_prompt: str = ""
    sources: tuple[DataSource, ...] = ()
    status: str = "active"
    superseded_by: Optional[int] = None

    def __post_init__(self) -> None:
        for label in ("name", "dataset"):
            value = getattr(self, label)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"embodiment {label} must be a non-empty string")
        fps = _finite("fps", self.fps)
        if fps <= 0.0:
            raise ValueError("embodiment fps must be positive")
        if not isinstance(self.action, ActionSpec) or not isinstance(
            self.visual, VisualSpec
        ):
            raise TypeError("embodiment requires ActionSpec and VisualSpec values")
        if self.state is not None and not isinstance(self.state, StateSpec):
            raise TypeError("embodiment state must be a StateSpec")
        if self.timing not in TIMINGS:
            raise ValueError(f"embodiment timing must be one of {TIMINGS}")
        if self.timing == "frame_index" and fps != 25.0:
            raise ValueError("frame_index timing encodes indices at 25 fps")
        if self.chunk_anchor is not None and self.action.dim < 10 * len(
            self.chunk_anchor.arm_names
        ):
            raise ValueError("chunk-anchor actions need 10 channels per arm")
        if not isinstance(self.state_prompt, str):
            raise TypeError("embodiment state_prompt must be a string")
        if (self.state is None) != (not self.state_prompt.strip()):
            raise ValueError(
                "embodiments with native state require a state_prompt, others none"
            )
        sources = tuple(self.sources)
        if any(not isinstance(source, DataSource) for source in sources):
            raise TypeError("embodiment sources must be DataSource values")
        if len({source.name for source in sources}) != len(sources):
            raise ValueError("embodiment source names must be unique")
        object.__setattr__(self, "sources", sources)
        if self.status not in EMBODIMENT_STATUSES:
            raise ValueError(f"embodiment status must be one of {EMBODIMENT_STATUSES}")
        if self.superseded_by is not None:
            _int("superseded_by", self.superseded_by)
            if self.status != "retired":
                raise ValueError("only a retired embodiment names its successor")

    @property
    def active(self) -> bool:
        """Whether the embodiment is trained (not retired)."""
        return self.status == "active"

    @property
    def datasets(self) -> tuple[str, ...]:
        """Dataset names that select this embodiment."""
        return tuple(
            dict.fromkeys((self.dataset, *(source.dataset for source in self.sources)))
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping.

        Lifecycle and source keys are written only when set, so entries that
        predate them keep their exact serialization.
        """
        payload = {
            "name": self.name,
            "dataset": self.dataset,
            "fps": self.fps,
            "timing": self.timing,
            "action": self.action.to_dict(),
            "state": None if self.state is None else self.state.to_dict(),
            "visual": self.visual.to_dict(),
            "chunk_anchor": None
            if self.chunk_anchor is None
            else dict(self.chunk_anchor.geometry),
            "state_prompt": self.state_prompt,
        }
        if self.sources:
            payload["sources"] = [source.to_dict() for source in self.sources]
        if self.status != "active":
            payload["status"] = self.status
        if self.superseded_by is not None:
            payload["superseded_by"] = self.superseded_by
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Embodiment":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(
            payload,
            "embodiment",
            (
                "name",
                "dataset",
                "fps",
                "timing",
                "action",
                "state",
                "visual",
                "chunk_anchor",
                "state_prompt",
            ),
            ("sources", "status", "superseded_by"),
        )
        return cls(
            name=payload["name"],
            dataset=payload["dataset"],
            fps=payload["fps"],
            timing=payload["timing"],
            action=ActionSpec.from_dict(payload["action"]),
            state=None
            if payload["state"] is None
            else StateSpec.from_dict(payload["state"]),
            visual=VisualSpec.from_dict(payload["visual"]),
            chunk_anchor=(
                None
                if payload["chunk_anchor"] is None
                else ChunkAnchor(payload["chunk_anchor"])
            ),
            state_prompt=payload["state_prompt"],
            sources=tuple(
                DataSource.from_dict(item) for item in payload.get("sources", ())
            ),
            status=payload.get("status", "active"),
            superseded_by=payload.get("superseded_by"),
        )


@dataclass(frozen=True)
class PreparedStateBatch:
    """Normalized, padded native states for a batch.

    Attributes:
        states: ``[B, F, max_state_dim]`` normalized encoded states.
        field_mask: ``[B, F, max_state_dim]`` valid encoded channels.
        valid_mask: ``[B, F]`` valid frames.
        timestamps: ``[B, F]`` seconds.
        embodiment_ids: ``[B]`` embodiment rows.
    """

    states: Any
    field_mask: Any
    valid_mask: Any
    timestamps: Any
    embodiment_ids: Any


class EmbodimentRegistry:
    """Embodiments of a checkpoint, each owning a fixed parameter row.

    IDs are explicit and stable: the model's per-embodiment action projection
    and state embedding use the ID as a row index. New embodiments are
    appended with higher IDs; existing entries never change.

    Args:
        capacity: Number of parameter rows (IDs are ``0..capacity-1``).
        max_action_dim: Model action width; action dims are zero-padded to it.
        max_state_dim: Model state width; encoded state dims are zero-padded.
    """

    def __init__(
        self, capacity: int = 32, max_action_dim: int = 64, max_state_dim: int = 64
    ):
        self.capacity = _int("capacity", capacity, 1)
        self.max_action_dim = _int("max_action_dim", max_action_dim, 1)
        self.max_state_dim = _int("max_state_dim", max_state_dim, 1)
        self._by_id: dict[int, Embodiment] = {}
        self._by_name: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._by_id)

    def __iter__(self) -> Iterator[tuple[int, Embodiment]]:
        return iter(sorted(self._by_id.items()))

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, EmbodimentRegistry) and self.to_dict() == other.to_dict()
        )

    def register(self, embodiment: Embodiment, embodiment_id: int) -> int:
        """Add ``embodiment`` at ``embodiment_id``.

        Re-registering an identical embodiment at the same ID is a no-op.

        Raises:
            ValueError: The ID is out of range or taken, the name is taken, the
                widths exceed the model's, or state presence is inconsistent.
        """
        if not isinstance(embodiment, Embodiment):
            raise TypeError("registry entries must be Embodiment instances")
        _int("embodiment_id", embodiment_id)
        if embodiment_id >= self.capacity:
            raise ValueError(
                f"embodiment_id {embodiment_id} must be < capacity {self.capacity}"
            )
        if self._by_id.get(embodiment_id) == embodiment:
            return embodiment_id
        if embodiment_id in self._by_id or embodiment.name in self._by_name:
            raise ValueError(
                f"embodiment {embodiment.name!r} collides with an existing id or name"
            )
        if embodiment.superseded_by == embodiment_id:
            raise ValueError(f"embodiment {embodiment.name!r} cannot supersede itself")
        if embodiment.action.encoded_dim > self.max_action_dim:
            raise ValueError(
                f"embodiment {embodiment.name!r} action exceeds max_action_dim"
            )
        if (
            embodiment.state is not None
            and max(embodiment.state.dim, embodiment.state.encoded_dim)
            > self.max_state_dim
        ):
            raise ValueError(
                f"embodiment {embodiment.name!r} state exceeds max_state_dim"
            )
        if self._by_id and (embodiment.state is None) != (not self.joint_state):
            raise ValueError("either every embodiment or none declares native state")
        self._by_id[embodiment_id] = embodiment
        self._by_name[embodiment.name] = embodiment_id
        return embodiment_id

    @property
    def joint_state(self) -> bool:
        """Whether embodiments declare native state (the model predicts it)."""
        return any(item.state is not None for item in self._by_id.values())

    def get(self, key: Union[int, str]) -> Embodiment:
        """Return the embodiment with this ID or name."""
        return self._by_id[self.id_of(key)]

    def id_of(self, key: Union[int, str]) -> int:
        """Return the ID of an embodiment given its ID or name.

        Raises:
            KeyError: No such embodiment.
        """
        if isinstance(key, str):
            if key not in self._by_name:
                raise KeyError(f"unknown embodiment {key!r}")
            return self._by_name[key]
        _int("embodiment_id", key)
        if key not in self._by_id:
            raise KeyError(f"unknown embodiment id {key}")
        return key

    def resolve(self, domain: str) -> int:
        """Return the ID a domain selects: an embodiment name, or a dataset
        name (an embodiment's ``dataset`` or one of its sources).

        A dataset name prefers active embodiments, so a dataset merged into a
        robot embodiment selects the robot, not the retired entry it replaced.

        Raises:
            KeyError: Nothing matches.
            ValueError: The dataset names several active embodiments, or
                several retired ones and no active one.
        """
        if not isinstance(domain, str) or not domain:
            raise TypeError("domain must be a non-empty string")
        if domain in self._by_name:
            return self._by_name[domain]
        matches = [index for index, item in self if domain in item.datasets]
        active = [index for index in matches if self._by_id[index].active]
        candidates = active or matches
        if len(candidates) > 1:
            names = sorted(self._by_id[index].name for index in candidates)
            raise ValueError(
                f"domain {domain!r} names several embodiments {names}; use a name"
            )
        if not candidates:
            raise KeyError(f"unknown domain {domain!r}")
        return candidates[0]

    def successor(self, key: Union[int, str]) -> int:
        """Return the active ID that replaces a retired embodiment (or the ID itself)."""
        index = self.id_of(key)
        while (
            not self._by_id[index].active
            and self._by_id[index].superseded_by is not None
        ):
            index = self._by_id[index].superseded_by
        return index

    def check_lifecycle(self) -> None:
        """Require every ``superseded_by`` to lead to an active embodiment.

        Raises:
            ValueError: A successor is missing, retired without a successor, or cyclic.
        """
        for index, embodiment in self:
            seen = {index}
            current = embodiment
            while current.superseded_by is not None:
                successor = current.superseded_by
                if successor not in self._by_id or successor in seen:
                    raise ValueError(
                        f"embodiment {embodiment.name!r} has an unknown or cyclic successor"
                    )
                seen.add(successor)
                current = self._by_id[successor]
            if current is not embodiment and not current.active:
                raise ValueError(
                    f"embodiment {embodiment.name!r} is superseded by a retired entry"
                )

    def prepare_states(
        self,
        states: Sequence[Any],
        embodiment_ids: Any,
        valid_mask: Any = None,
        field_mask: Any = None,
        timestamps: Any = None,
    ) -> PreparedStateBatch:
        """Normalize and pad native ``[F, dim_i]`` states for a batch.

        Raises:
            ValueError: Shapes, masks or timestamps are inconsistent.
        """
        import torch

        ids = (
            embodiment_ids.tolist()
            if hasattr(embodiment_ids, "tolist")
            else embodiment_ids
        )
        if not isinstance(ids, (list, tuple)) or len(ids) != len(states):
            raise ValueError("embodiment_ids must have shape [B]")
        output, fields, masks, times = [], [], [], []
        for index, (raw, embodiment_id) in enumerate(zip(states, ids)):
            spec = self.get(embodiment_id).state
            if spec is None:
                raise ValueError("embodiment has no native state")
            raw = torch.as_tensor(raw).float()
            if raw.ndim != 2 or raw.shape[-1] != spec.dim or raw.shape[0] < 1:
                raise ValueError("states must contain native [F,D_i] tensors")
            frames = raw.shape[0]
            valid = (
                torch.ones(frames, dtype=torch.bool, device=raw.device)
                if valid_mask is None
                else torch.as_tensor(
                    valid_mask[index], dtype=torch.bool, device=raw.device
                )
            )
            native_mask = (
                torch.ones_like(raw, dtype=torch.bool)
                if field_mask is None
                else torch.as_tensor(
                    field_mask[index], dtype=torch.bool, device=raw.device
                )
            )
            if valid.shape != (frames,) or native_mask.shape != raw.shape:
                raise ValueError("state frame/field mask shapes disagree")
            native_mask = native_mask & valid[:, None]
            encoded = spec.normalize_tensor(raw, native_mask)
            encoded_mask = spec.encode_mask(native_mask)
            padding = (0, self.max_state_dim - spec.encoded_dim)
            output.append(torch.nn.functional.pad(encoded, padding))
            fields.append(torch.nn.functional.pad(encoded_mask, padding))
            masks.append(valid)
            stamp = (
                torch.arange(frames, device=raw.device, dtype=torch.float32)
                / self.get(embodiment_id).fps
                if timestamps is None
                else torch.as_tensor(
                    timestamps[index], device=raw.device, dtype=torch.float32
                )
            )
            if stamp.shape != (frames,) or not bool(torch.isfinite(stamp).all()):
                raise ValueError("state timestamps must be finite [F]")
            selected = stamp[valid]
            if len(selected) > 1 and not bool((selected[1:] > selected[:-1]).all()):
                raise ValueError("valid state timestamps must be strictly increasing")
            times.append(stamp)
        if not output or len({item.shape[0] for item in output}) != 1:
            raise ValueError("state batch must be nonempty with equal frame counts")
        return PreparedStateBatch(
            torch.stack(output),
            torch.stack(fields),
            torch.stack(masks),
            torch.stack(times),
            torch.tensor(ids, dtype=torch.long, device=output[0].device),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {
            "capacity": self.capacity,
            "max_action_dim": self.max_action_dim,
            "max_state_dim": self.max_state_dim,
            "embodiments": [
                {"id": index, **embodiment.to_dict()} for index, embodiment in self
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EmbodimentRegistry":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(
            payload,
            "embodiments",
            ("capacity", "max_action_dim", "max_state_dim", "embodiments"),
        )
        registry = cls(
            payload["capacity"], payload["max_action_dim"], payload["max_state_dim"]
        )
        for item in payload["embodiments"]:
            item = dict(
                exact_mapping(item, "embodiment entry", ("id",), set(item) - {"id"})
            )
            embodiment_id = item.pop("id")
            registry.register(Embodiment.from_dict(item), embodiment_id)
        registry.check_lifecycle()
        return registry
