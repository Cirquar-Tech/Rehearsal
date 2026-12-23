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

"""Portable Cosmos world-model configuration (``cosmos_config.json``).

The sidecar is the Cosmos analogue of ``saros_config.json``: everything the
data path and the model need to turn native LeRobot data into model
inputs, stored next to every exported checkpoint. Embodiments reuse Saros'
typed schema (:mod:`rehearsal.world_models.saros.world_model.schema`) unchanged; this module adds
what is specific to Cosmos:

* the model architecture and the frozen asset identities (VAE, processor);
* one temporal window and the forward-dynamics conditioning;
* the multi-view layout (side-by-side positions, temporal alignment);
* the action/state stream layout: per embodiment, how native action channels
  are encoded into the model's action channels, the Cosmos action domain, the
  prompt text describing the views, and whether native state rides along as
  trailing state tokens;
* prompt formatting, which the model was trained with.

Normalization stays where Saros keeps it: in the embodiment's
:class:`~rehearsal.world_models.saros.world_model.schema.ActionSpec` and
:class:`~rehearsal.world_models.saros.world_model.schema.StateSpec`. Action normalization applies to
native channels before encoding; state normalization applies to the encoded
(rot6d) state channels.

This module is dependency-light and never imports Torch.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

from rehearsal.world_models.saros.world_model.schema import (
    Embodiment,
    EmbodimentRegistry,
    exact_mapping,
)

COSMOS_CONFIG_VERSION = 1
COSMOS_CONFIG_FILENAME = "cosmos_config.json"
"""Checkpoint sidecar file name."""

ARCHITECTURES = ("cosmos3-edge",)
"""Model architectures the training recipe can build."""

ACTION_ENCODINGS = {"identity": None, "rotvec_to_rot6d": 3}
"""Segment encodings, with the native width they require (``None``: any)."""

IDLE_KINDS = ("pos", "rot", "gripper", "joint")
"""Cosmos idle-frame component kinds (``rot`` requires a rot6d segment)."""

MODES = ("forward_dynamics",)
"""Supported Cosmos sequence modes."""


def _int(name: str, value: Any, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _float(name: str, value: Any, *, positive: bool = False) -> float:
    if isinstance(value, (bool, str, bytes)) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or (positive and number <= 0.0):
        raise ValueError(f"{name} must be finite{' and positive' if positive else ''}")
    return number


def _bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")
    return value


def _text(name: str, value: Any, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError(
            f"{name} must be a{'' if allow_empty else ' non-empty'} string"
        )
    return value


def _size(name: str, value: Any) -> tuple[int, int]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 2
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in value
        )
        or any(item % 16 for item in value)
    ):
        raise ValueError(f"{name} must be [height, width], positive multiples of 16")
    return int(value[0]), int(value[1])


@dataclass(frozen=True)
class AssetReference:
    """Identity of a frozen runtime asset that is not stored in the checkpoint.

    Attributes:
        name: Human-readable asset name, e.g. ``Wan2.2_VAE``.
    """

    name: str

    def __post_init__(self) -> None:
        _text("asset name", self.name)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {"name": self.name}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AssetReference":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(payload, "asset", ("name",))
        return cls(name=payload["name"])


@dataclass(frozen=True)
class CosmosModelConfig:
    """Model architecture and frozen assets.

    Attributes:
        architecture: One of :data:`ARCHITECTURES`.
        max_action_dim: Width of the model's action channels; every
            embodiment's encoded action plus state channels must fit.
        action_domains: Number of rows of the domain-aware action projector.
        vae: The video tokenizer (VAE) the model encodes with.
        processor: The text processor/tokenizer (no weights).
    """

    architecture: str = "cosmos3-edge"
    max_action_dim: int = 64
    action_domains: int = 32
    vae: AssetReference = field(default_factory=lambda: AssetReference("Wan2.2_VAE"))
    processor: AssetReference = field(
        default_factory=lambda: AssetReference("Cosmos3-Edge")
    )

    def __post_init__(self) -> None:
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"architecture must be one of {ARCHITECTURES}")
        _int("max_action_dim", self.max_action_dim, 1)
        _int("action_domains", self.action_domains, 1)
        if not isinstance(self.vae, AssetReference) or not isinstance(
            self.processor, AssetReference
        ):
            raise TypeError("vae and processor must be AssetReference values")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {
            "architecture": self.architecture,
            "max_action_dim": self.max_action_dim,
            "action_domains": self.action_domains,
            "vae": self.vae.to_dict(),
            "processor": self.processor.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CosmosModelConfig":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(
            payload,
            "model",
            ("architecture", "max_action_dim", "action_domains", "vae", "processor"),
        )
        return cls(
            architecture=payload["architecture"],
            max_action_dim=payload["max_action_dim"],
            action_domains=payload["action_domains"],
            vae=AssetReference.from_dict(payload["vae"]),
            processor=AssetReference.from_dict(payload["processor"]),
        )


@dataclass(frozen=True)
class CosmosTemporalConfig:
    """The single temporal window of a sample.

    A window holds ``num_frames`` video frames, ``num_frames - 1`` transition
    actions and, with a state stream, ``num_frames`` states. Forward dynamics
    conditions on the first ``condition_frames`` frames (the first latent).

    Attributes:
        num_frames: Video frames per sample (``4k + 1``).
        condition_frames: Clean conditioning frames; forward dynamics uses 1.
        mode: One of :data:`MODES`.
    """

    num_frames: int = 21
    condition_frames: int = 1
    mode: str = "forward_dynamics"

    def __post_init__(self) -> None:
        _int("num_frames", self.num_frames, 5)
        _int("condition_frames", self.condition_frames, 1)
        if (self.num_frames - 1) % 4:
            raise ValueError("num_frames must have the form 4k+1")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.condition_frames != 1:
            raise ValueError("forward dynamics conditions on exactly the first frame")

    @property
    def prediction_frames(self) -> int:
        """Predicted frames (``P``)."""
        return self.num_frames - self.condition_frames

    @property
    def action_length(self) -> int:
        """Transition actions per sample."""
        return self.num_frames - 1

    @property
    def latent_frames(self) -> int:
        """VAE latent frames per view."""
        return 1 + (self.num_frames - 1) // 4

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {
            "num_frames": self.num_frames,
            "condition_frames": self.condition_frames,
            "mode": self.mode,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CosmosTemporalConfig":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(payload, "temporal", ("num_frames", "condition_frames", "mode"))
        return cls(**dict(payload))


@dataclass(frozen=True)
class CosmosVisualConfig:
    """How views are laid out for the model (shared by all embodiments).

    Attributes:
        views_side_by_side: Offset view ``v``'s mRoPE width positions by
            ``v * width`` (``multiview_views_side_by_side``).
        align_temporal_positions_across_views: Latent frame ``k`` of every view
            shares temporal position ``k``.
        per_camera_vae_encoding: Encode each view separately with the VAE.
        resize_mode: How source frames are resized to the per-view size.
    """

    views_side_by_side: bool = True
    align_temporal_positions_across_views: bool = True
    per_camera_vae_encoding: bool = True
    resize_mode: str = "stretch"

    def __post_init__(self) -> None:
        _bool("views_side_by_side", self.views_side_by_side)
        _bool(
            "align_temporal_positions_across_views",
            self.align_temporal_positions_across_views,
        )
        _bool("per_camera_vae_encoding", self.per_camera_vae_encoding)
        if self.views_side_by_side and not self.align_temporal_positions_across_views:
            raise ValueError("views_side_by_side requires aligned temporal positions")
        if self.resize_mode != "stretch":
            raise ValueError("Cosmos views use stretch resizing")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {
            "views_side_by_side": self.views_side_by_side,
            "align_temporal_positions_across_views": self.align_temporal_positions_across_views,
            "per_camera_vae_encoding": self.per_camera_vae_encoding,
            "resize_mode": self.resize_mode,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CosmosVisualConfig":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(
            payload,
            "visual",
            (
                "views_side_by_side",
                "align_temporal_positions_across_views",
                "per_camera_vae_encoding",
                "resize_mode",
            ),
        )
        return cls(**dict(payload))


@dataclass(frozen=True)
class IdleFrameConfig:
    """Idle-frame detection rendered into the prompt (Cosmos ``idle_frame``).

    Thresholds are per second and scaled by the embodiment's fps, as in
    Cosmos' LeRobot datasets.
    """

    enabled: bool = True
    eps_t_per_sec: float = 5e-3
    eps_r_per_sec: float = math.radians(1.5)
    eps_g: float = 1e-2
    joint_threshold_per_sec: float = 5e-3
    min_streak: int = 3

    def __post_init__(self) -> None:
        _bool("idle enabled", self.enabled)
        for name in (
            "eps_t_per_sec",
            "eps_r_per_sec",
            "eps_g",
            "joint_threshold_per_sec",
        ):
            object.__setattr__(
                self, name, _float(name, getattr(self, name), positive=True)
            )
        _int("min_streak", self.min_streak, 1)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {
            "enabled": self.enabled,
            "eps_t_per_sec": self.eps_t_per_sec,
            "eps_r_per_sec": self.eps_r_per_sec,
            "eps_g": self.eps_g,
            "joint_threshold_per_sec": self.joint_threshold_per_sec,
            "min_streak": self.min_streak,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "IdleFrameConfig":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(
            payload,
            "idle_frames",
            (
                "enabled",
                "eps_t_per_sec",
                "eps_r_per_sec",
                "eps_g",
                "joint_threshold_per_sec",
                "min_streak",
            ),
        )
        return cls(**dict(payload))


@dataclass(frozen=True)
class CosmosPromptConfig:
    """Caption formatting of Cosmos' ``ActionTransformPipeline``.

    The task text of each sample is the caption; these switches select the
    metadata the pipeline renders around it.
    """

    format_prompt_as_json: bool = True
    append_viewpoint_info: bool = True
    append_duration_fps_timestamps: bool = True
    append_resolution_info: bool = True
    idle_frames: IdleFrameConfig = field(default_factory=IdleFrameConfig)

    def __post_init__(self) -> None:
        for name in (
            "format_prompt_as_json",
            "append_viewpoint_info",
            "append_duration_fps_timestamps",
            "append_resolution_info",
        ):
            _bool(name, getattr(self, name))
        if not isinstance(self.idle_frames, IdleFrameConfig):
            raise TypeError("idle_frames must be an IdleFrameConfig")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {
            "format_prompt_as_json": self.format_prompt_as_json,
            "append_viewpoint_info": self.append_viewpoint_info,
            "append_duration_fps_timestamps": self.append_duration_fps_timestamps,
            "append_resolution_info": self.append_resolution_info,
            "idle_frames": self.idle_frames.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CosmosPromptConfig":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(
            payload,
            "prompt",
            (
                "format_prompt_as_json",
                "append_viewpoint_info",
                "append_duration_fps_timestamps",
                "append_resolution_info",
                "idle_frames",
            ),
        )
        values = dict(payload)
        values["idle_frames"] = IdleFrameConfig.from_dict(payload["idle_frames"])
        return cls(**values)


@dataclass(frozen=True)
class ActionSegment:
    """One block of the model's action channels, read from native channels.

    Attributes:
        name: Unique segment name.
        source_start: First native action channel.
        size: Native channels read.
        encoding: One of :data:`ACTION_ENCODINGS`; ``rotvec_to_rot6d`` turns
            an axis-angle triple into a column-major rot6d (6 channels).
        idle_kind: Cosmos idle-frame kind of the encoded block, one of
            :data:`IDLE_KINDS`, or empty to disable idle detection for the
            embodiment.
    """

    name: str
    source_start: int
    size: int
    encoding: str = "identity"
    idle_kind: str = ""

    def __post_init__(self) -> None:
        _text("segment name", self.name)
        _int("source_start", self.source_start)
        _int("segment size", self.size, 1)
        if self.encoding not in ACTION_ENCODINGS:
            raise ValueError(
                f"segment encoding must be one of {tuple(ACTION_ENCODINGS)}"
            )
        required = ACTION_ENCODINGS[self.encoding]
        if required is not None and self.size != required:
            raise ValueError(
                f"{self.encoding} segments read exactly {required} channels"
            )
        if self.idle_kind and self.idle_kind not in IDLE_KINDS:
            raise ValueError(f"idle_kind must be empty or one of {IDLE_KINDS}")
        if (self.idle_kind == "rot") != (self.encoding == "rotvec_to_rot6d"):
            raise ValueError("idle_kind 'rot' is exactly the rot6d-encoded segments")
        if self.idle_kind == "gripper" and self.size != 1:
            raise ValueError("gripper segments have one channel")

    @property
    def stop(self) -> int:
        """One past the last native channel."""
        return self.source_start + self.size

    @property
    def encoded_size(self) -> int:
        """Model channels produced."""
        return 6 if self.encoding == "rotvec_to_rot6d" else self.size

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {
            "name": self.name,
            "source_start": self.source_start,
            "size": self.size,
            "encoding": self.encoding,
            "idle_kind": self.idle_kind,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ActionSegment":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(
            payload,
            "action segment",
            ("name", "source_start", "size", "encoding", "idle_kind"),
        )
        return cls(**dict(payload))


@dataclass(frozen=True)
class CosmosEmbodiment:
    """Cosmos-specific contract of one registry embodiment.

    The model's action channels of a sample are
    ``[encoded action (A) | encoded normalized state (S) | zeros]``: actions
    occupy rows ``a_1..a_T`` and channels ``[0, A)``, states rows
    ``s_0..s_T`` and channels ``[A, A + S)``.

    Attributes:
        domain_id: Row of the domain-aware action projector.
        action_segments: Encoded action blocks, in model channel order.
        cameras: Camera keys of the embodiment, in model view order.
        per_view_size: ``[height, width]`` of every view.
        viewpoint: Cosmos viewpoint template key for the prompt.
        view_description: Verbatim prompt text describing the views.
    """

    domain_id: int
    action_segments: tuple[ActionSegment, ...]
    cameras: tuple[str, ...]
    per_view_size: tuple[int, int]
    viewpoint: str = "concat_view"
    view_description: str = ""

    def __post_init__(self) -> None:
        _int("domain_id", self.domain_id)
        segments = tuple(self.action_segments)
        if not segments or any(
            not isinstance(item, ActionSegment) for item in segments
        ):
            raise ValueError("an embodiment needs at least one ActionSegment")
        names = [item.name for item in segments]
        if len(set(names)) != len(names):
            raise ValueError("action segment names must be unique")
        object.__setattr__(self, "action_segments", segments)
        cameras = tuple(self.cameras)
        if not cameras or any(
            not isinstance(item, str) or not item for item in cameras
        ):
            raise ValueError("cameras must be non-empty camera keys")
        if len(set(cameras)) != len(cameras):
            raise ValueError("cameras must be unique")
        object.__setattr__(self, "cameras", cameras)
        object.__setattr__(
            self, "per_view_size", _size("per_view_size", self.per_view_size)
        )
        _text("viewpoint", self.viewpoint)
        _text("view_description", self.view_description, allow_empty=True)

    @property
    def action_dim(self) -> int:
        """Encoded action channels (``A``)."""
        return sum(item.encoded_size for item in self.action_segments)

    @property
    def idle_detection(self) -> bool:
        """Whether every segment declares an idle kind."""
        return all(item.idle_kind for item in self.action_segments)

    def validate(
        self, embodiment: Embodiment, *, state_stream: bool, max_action_dim: int
    ) -> None:
        """Check this contract against its registry embodiment.

        Raises:
            ValueError: A segment, camera or width does not fit.
        """
        native = embodiment.action.dim
        used: set[int] = set()
        normalization = embodiment.action.normalization
        for segment in self.action_segments:
            if segment.stop > native:
                raise ValueError(
                    f"segment {segment.name!r} exceeds action dim {native}"
                )
            channels = set(range(segment.source_start, segment.stop))
            if used & channels:
                raise ValueError(f"segment {segment.name!r} overlaps another segment")
            used |= channels
            if segment.encoding != "identity" and normalization.kind != "identity":
                identity = {
                    "meanstd": lambda i: (
                        normalization.mean[i] == 0.0 and normalization.std[i] == 1.0
                    ),
                    "quantile": lambda i: (
                        normalization.low[i] == -1.0 and normalization.high[i] == 1.0
                    ),
                }[normalization.kind]
                if not all(identity(i) for i in channels):
                    raise ValueError(
                        f"segment {segment.name!r} converts rotations; its channels must "
                        "have identity normalization"
                    )
        unknown = sorted(set(self.cameras).difference(embodiment.visual.camera_keys))
        if unknown:
            raise ValueError(f"unknown cameras for {embodiment.name!r}: {unknown}")
        width = self.action_dim
        if state_stream:
            if embodiment.state is None:
                raise ValueError(
                    f"state stream requires native state for {embodiment.name!r}"
                )
            width += embodiment.state.encoded_dim
        if width > max_action_dim:
            raise ValueError(
                f"{embodiment.name!r} needs {width} action channels > max_action_dim {max_action_dim}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {
            "domain_id": self.domain_id,
            "action_segments": [item.to_dict() for item in self.action_segments],
            "cameras": list(self.cameras),
            "per_view_size": list(self.per_view_size),
            "viewpoint": self.viewpoint,
            "view_description": self.view_description,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CosmosEmbodiment":
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(
            payload,
            "cosmos embodiment",
            (
                "domain_id",
                "action_segments",
                "cameras",
                "per_view_size",
                "viewpoint",
                "view_description",
            ),
        )
        return cls(
            domain_id=payload["domain_id"],
            action_segments=tuple(
                ActionSegment.from_dict(item) for item in payload["action_segments"]
            ),
            cameras=tuple(payload["cameras"]),
            per_view_size=tuple(payload["per_view_size"]),
            viewpoint=payload["viewpoint"],
            view_description=payload["view_description"],
        )


@dataclass
class CosmosConfig:
    """Portable, versioned configuration stored with each Cosmos checkpoint.

    Attributes:
        version: Configuration format version.
        model: Architecture and frozen assets.
        temporal: The sample window.
        visual: Multi-view layout.
        state_stream: Whether native state is predicted as trailing state
            tokens of the action stream.
        prompt: Caption formatting.
        embodiments: Saros embodiment registry (layouts, normalization, views).
        cosmos_embodiments: Cosmos contract per registry embodiment ID.
    """

    version: int = COSMOS_CONFIG_VERSION
    model: CosmosModelConfig = field(default_factory=CosmosModelConfig)
    temporal: CosmosTemporalConfig = field(default_factory=CosmosTemporalConfig)
    visual: CosmosVisualConfig = field(default_factory=CosmosVisualConfig)
    state_stream: bool = True
    prompt: CosmosPromptConfig = field(default_factory=CosmosPromptConfig)
    embodiments: EmbodimentRegistry = field(default_factory=EmbodimentRegistry)
    cosmos_embodiments: dict[int, CosmosEmbodiment] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.version != COSMOS_CONFIG_VERSION:
            raise ValueError(f"unsupported Cosmos config version {self.version!r}")
        for name, kind in (
            ("model", CosmosModelConfig),
            ("temporal", CosmosTemporalConfig),
            ("visual", CosmosVisualConfig),
            ("prompt", CosmosPromptConfig),
            ("embodiments", EmbodimentRegistry),
        ):
            if not isinstance(getattr(self, name), kind):
                raise TypeError(f"{name} must be a {kind.__name__}")
        _bool("state_stream", self.state_stream)
        if self.state_stream and not self.embodiments.joint_state:
            raise ValueError("state_stream requires embodiments with native state")
        self.cosmos_embodiments = {
            _int("cosmos embodiment id", key): value
            for key, value in dict(self.cosmos_embodiments).items()
        }
        registered = {index for index, _ in self.embodiments}
        if set(self.cosmos_embodiments) != registered:
            raise ValueError(
                "cosmos_embodiments must describe exactly the registry embodiments "
                f"{sorted(registered)}, got {sorted(self.cosmos_embodiments)}"
            )
        for index, contract in self.cosmos_embodiments.items():
            if not isinstance(contract, CosmosEmbodiment):
                raise TypeError("cosmos_embodiments values must be CosmosEmbodiment")
            if contract.domain_id >= self.model.action_domains:
                raise ValueError(f"domain_id {contract.domain_id} >= action_domains")
            if len(contract.cameras) > 1 and not self.visual.per_camera_vae_encoding:
                raise ValueError("several views require per-camera VAE encoding")
            contract.validate(
                self.embodiments.get(index),
                state_stream=self.state_stream,
                max_action_dim=self.model.max_action_dim,
            )

    def resolve(self, key: Union[int, str]) -> int:
        """Return the registry ID of an embodiment ID, name or unique dataset name."""
        return (
            self.embodiments.resolve(key)
            if isinstance(key, str)
            else self.embodiments.id_of(key)
        )

    def embodiment(self, key: Union[int, str]) -> Embodiment:
        """Return the registry embodiment."""
        return self.embodiments.get(self.resolve(key))

    def cosmos_embodiment(self, key: Union[int, str]) -> CosmosEmbodiment:
        """Return the Cosmos contract of an embodiment."""
        return self.cosmos_embodiments[self.resolve(key)]

    def to_dict(self) -> dict[str, Any]:
        """Return the complete JSON form stored in ``cosmos_config.json``."""
        return {
            "version": self.version,
            "model": self.model.to_dict(),
            "temporal": self.temporal.to_dict(),
            "visual": self.visual.to_dict(),
            "state_stream": self.state_stream,
            "prompt": self.prompt.to_dict(),
            "embodiments": self.embodiments.to_dict(),
            "cosmos_embodiments": [
                {"id": index, **self.cosmos_embodiments[index].to_dict()}
                for index in sorted(self.cosmos_embodiments)
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CosmosConfig":
        """Parse the form written by :meth:`to_dict`.

        Raises:
            ValueError: The version is unsupported, or a key is unknown, missing or invalid.
        """
        fields = (
            "version",
            "model",
            "temporal",
            "visual",
            "state_stream",
            "prompt",
            "embodiments",
            "cosmos_embodiments",
        )
        exact_mapping(payload, "Cosmos config", ("version",), fields)
        if payload["version"] != COSMOS_CONFIG_VERSION:
            raise ValueError(
                f"unsupported Cosmos config version {payload['version']!r}"
            )
        exact_mapping(payload, "Cosmos config", fields)
        contracts: dict[int, CosmosEmbodiment] = {}
        for item in payload["cosmos_embodiments"]:
            item = dict(
                exact_mapping(
                    item, "cosmos embodiment entry", ("id",), set(item) - {"id"}
                )
            )
            index = _int("cosmos embodiment id", item.pop("id"))
            if index in contracts:
                raise ValueError(f"duplicate cosmos embodiment id {index}")
            contracts[index] = CosmosEmbodiment.from_dict(item)
        return cls(
            version=payload["version"],
            model=CosmosModelConfig.from_dict(payload["model"]),
            temporal=CosmosTemporalConfig.from_dict(payload["temporal"]),
            visual=CosmosVisualConfig.from_dict(payload["visual"]),
            state_stream=payload["state_stream"],
            prompt=CosmosPromptConfig.from_dict(payload["prompt"]),
            embodiments=EmbodimentRegistry.from_dict(payload["embodiments"]),
            cosmos_embodiments=contracts,
        )

    def save(self, path: Union[str, Path]) -> None:
        """Write the configuration as JSON (existing files are overwritten)."""
        destination = Path(path)
        if destination.suffix.lower() != ".json":
            raise ValueError("Cosmos config path must end in .json")
        destination.write_text(
            json.dumps(
                self.to_dict(),
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CosmosConfig":
        """Read a configuration written by :meth:`save` (a file or a checkpoint directory)."""
        source = Path(path)
        if source.is_dir():
            source = source / COSMOS_CONFIG_FILENAME
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("Cosmos config root must be a mapping")
        return cls.from_dict(payload)


__all__ = [
    "ACTION_ENCODINGS",
    "ARCHITECTURES",
    "COSMOS_CONFIG_FILENAME",
    "COSMOS_CONFIG_VERSION",
    "IDLE_KINDS",
    "ActionSegment",
    "AssetReference",
    "CosmosConfig",
    "CosmosEmbodiment",
    "CosmosModelConfig",
    "CosmosPromptConfig",
    "CosmosTemporalConfig",
    "CosmosVisualConfig",
    "IdleFrameConfig",
]

SERVING_CONTRACT_FILENAME = "cosmos_wm_serving.json"
