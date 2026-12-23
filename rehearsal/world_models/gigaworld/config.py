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

"""Portable GigaWorld world-model configuration (``gigaworld_config.json``).

The sidecar holds everything that turns native LeRobot data, or a
rollout request, into model inputs: the architecture, the identities of the
frozen VAE and text encoder, the chunk and memory lengths, and per embodiment
the control-video renderer (:mod:`rehearsal.world_models.gigaworld.control`: the RoboCasa mobile
manipulator's or fixed-base arms'). Embodiments reuse Saros' typed schema
(:mod:`rehearsal.world_models.saros.world_model.schema`) unchanged; state normalization stays in each
embodiment's :class:`~rehearsal.world_models.saros.world_model.schema.StateSpec`.

A chunk is the current frame followed by ``prediction_frames`` frames, encoded
by the 4x temporal VAE as ``1 + prediction_frames / 4`` latents; the first is
the clean current frame. The views of an embodiment are tiled left to right in
camera order into one image.

This module never imports Torch.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from rehearsal.world_models.saros.world_model.schema import (
    Embodiment,
    EmbodimentRegistry,
    exact_mapping,
)

from .architecture import StateStreamConfig, TransformerConfig
from .control import ControlSpec, control_spec_from_dict

__all__ = [
    "GIGAWORLD_CONFIG_FILENAME",
    "GIGAWORLD_CONFIG_VERSION",
    "MODEL_FILENAME",
    "AssetReference",
    "ControlConfig",
    "GigaWorldConfig",
    "ModelConfig",
    "TemporalConfig",
]

GIGAWORLD_CONFIG_VERSION = 1
GIGAWORLD_CONFIG_FILENAME = "gigaworld_config.json"
#: Weights file of a portable checkpoint, beside its ``gigaworld_config.json``.
MODEL_FILENAME = "model.safetensors"
_VAE_TEMPORAL = 4
_VAE_SPATIAL = 16
#: View sides must be whole transformer patches (VAE stride 16, patch 2).
_VIEW_MULTIPLE = 2 * _VAE_SPATIAL


def _positive(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


@dataclass(frozen=True)
class AssetReference:
    """Identity of a frozen runtime asset that is not stored in the checkpoint.

    Attributes:
        name: Human-readable asset name.
    """

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("asset name must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {"name": self.name}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AssetReference:
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(payload, "asset", ("name",))
        return cls(name=payload["name"])


@dataclass(frozen=True)
class ModelConfig:
    """Architecture and frozen assets.

    Attributes:
        transformer: Video transformer (GigaWorld-1 Pro by default).
        state_stream: Native-state token stream.
        vae: The Wan2.2 VAE (diffusers ``AutoencoderKLWan``).
        text_encoder: The UMT5-XXL encoder and its tokenizer.
    """

    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    state_stream: StateStreamConfig = field(default_factory=StateStreamConfig)
    vae: AssetReference = field(default_factory=lambda: AssetReference("Wan2.2_VAE"))
    text_encoder: AssetReference = field(
        default_factory=lambda: AssetReference("umt5-xxl")
    )

    def __post_init__(self) -> None:
        latent = self.transformer.out_channels
        if self.transformer.in_channels != 3 * latent + 4:
            raise ValueError(
                "transformer input must be noisy, control and image latents plus 4 mask channels"
            )
        if self.transformer.memory_channels != latent:
            raise ValueError("memory latents must have the prediction's channels")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {
            "transformer": self.transformer.to_dict(),
            "state_stream": self.state_stream.to_dict(),
            "vae": self.vae.to_dict(),
            "text_encoder": self.text_encoder.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ModelConfig:
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(
            payload, "model", ("transformer", "state_stream", "vae", "text_encoder")
        )
        return cls(
            transformer=TransformerConfig.from_dict(payload["transformer"]),
            state_stream=StateStreamConfig.from_dict(payload["state_stream"]),
            vae=AssetReference.from_dict(payload["vae"]),
            text_encoder=AssetReference.from_dict(payload["text_encoder"]),
        )


@dataclass(frozen=True)
class TemporalConfig:
    """Chunk, state and memory lengths.

    Attributes:
        fps: Common rate, or "per_embodiment" for joint exports trained at native rates.
        prediction_frames: Frames predicted per chunk after the current frame.
        condition_states: Most recent native states a request may supply.
        memory_long: Oldest memory latents (``4x8x8`` patches).
        memory_mid: Middle memory latents (``2x4x4`` patches).
        memory_short: Newest memory latents, after the first-frame latent.
        max_text_tokens: Text encoder sequence length, zero-padded.
    """

    fps: float | Literal["per_embodiment"] = 20.0
    prediction_frames: int = 20
    condition_states: int = 5
    memory_long: int = 16
    memory_mid: int = 2
    memory_short: int = 1
    max_text_tokens: int = 226

    def __post_init__(self) -> None:
        if self.fps != "per_embodiment":
            if (
                type(self.fps) not in (int, float)
                or not math.isfinite(self.fps)
                or self.fps <= 0
            ):
                raise ValueError("fps must be positive")
            object.__setattr__(self, "fps", float(self.fps))
        for name in (
            "prediction_frames",
            "condition_states",
            "memory_long",
            "memory_mid",
            "memory_short",
            "max_text_tokens",
        ):
            _positive(name, getattr(self, name))
        if self.prediction_frames % _VAE_TEMPORAL:
            raise ValueError(f"prediction_frames must be a multiple of {_VAE_TEMPORAL}")

    @property
    def chunk_frames(self) -> int:
        """Frames of one chunk, the current frame included."""
        return 1 + self.prediction_frames

    @property
    def chunk_latents(self) -> int:
        """Latents of one chunk, the clean current frame first."""
        return 1 + self.prediction_frames // _VAE_TEMPORAL

    @property
    def history_latents(self) -> int:
        """History latents kept in the memory, excluding the first frame."""
        return self.memory_long + self.memory_mid + self.memory_short

    @property
    def history_frames(self) -> int:
        """Most history frames that still reach the memory: whole clips filling it."""
        per_clip = self.chunk_latents - 1
        return -(-self.history_latents // per_clip) * self.prediction_frames

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {
            "fps": self.fps,
            "prediction_frames": self.prediction_frames,
            "condition_states": self.condition_states,
            "memory_long": self.memory_long,
            "memory_mid": self.memory_mid,
            "memory_short": self.memory_short,
            "max_text_tokens": self.max_text_tokens,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TemporalConfig:
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(payload, "temporal", tuple(cls().to_dict()))
        return cls(**dict(payload))


@dataclass(frozen=True)
class ControlConfig:
    """How one embodiment's actions become its control video.

    Attributes:
        camera_keys: The embodiment's camera keys, in the renderer's view order.
        render: Renderer specification (camera rig, response, drawing constants).
    """

    camera_keys: tuple[str, ...]
    render: ControlSpec

    def __post_init__(self) -> None:
        object.__setattr__(self, "camera_keys", tuple(self.camera_keys))
        if len(self.camera_keys) != len(self.render.cameras):
            raise ValueError("control camera_keys must name one key per rendered view")

    def validate(self, embodiment: Embodiment, temporal: TemporalConfig) -> None:
        """Check the renderer against an embodiment.

        Raises:
            ValueError: Views, sizes, rates or vector widths disagree.
        """
        keys = embodiment.visual.camera_keys
        if tuple(keys) != self.camera_keys:
            raise ValueError(
                f"embodiment {embodiment.name!r} cameras {list(keys)} differ from the "
                f"control views {list(self.camera_keys)}"
            )
        height, width = self.render.view_size
        if tuple(embodiment.visual.per_view_resize) != (height, width):
            raise ValueError(
                f"embodiment {embodiment.name!r} views must be {height}x{width}"
            )
        if height % _VIEW_MULTIPLE or width % _VIEW_MULTIPLE:
            raise ValueError(f"view sides must be multiples of {_VIEW_MULTIPLE}")
        if temporal.fps != "per_embodiment" and embodiment.fps != temporal.fps:
            raise ValueError(
                f"embodiment {embodiment.name!r} runs at {embodiment.fps} fps"
            )
        if embodiment.state is None:
            raise ValueError(f"embodiment {embodiment.name!r} has no native state")
        self.render.validate_embodiment(embodiment)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON mapping."""
        return {"camera_keys": list(self.camera_keys), "render": self.render.to_dict()}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ControlConfig:
        """Deserialize a mapping produced by :meth:`to_dict`."""
        exact_mapping(payload, "control", ("camera_keys", "render"))
        return cls(
            camera_keys=tuple(payload["camera_keys"]),
            render=control_spec_from_dict(payload["render"]),
        )


@dataclass
class GigaWorldConfig:
    """Portable, versioned configuration stored with each GigaWorld checkpoint.

    Attributes:
        version: Configuration format version.
        model: Architecture and frozen assets.
        temporal: Chunk, state and memory lengths.
        embodiments: Saros embodiment registry (layouts, normalization, views).
        controls: Control renderer per registry embodiment ID.
    """

    version: int = GIGAWORLD_CONFIG_VERSION
    model: ModelConfig = field(default_factory=ModelConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    embodiments: EmbodimentRegistry = field(default_factory=EmbodimentRegistry)
    controls: dict[int, ControlConfig] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.version != GIGAWORLD_CONFIG_VERSION:
            raise ValueError(f"unsupported GigaWorld config version {self.version!r}")
        registered = {index for index, _ in self.embodiments}
        if self.temporal.fps == "per_embodiment" and len(registered) < 2:
            raise ValueError("per_embodiment fps requires a joint GigaWorld registry")
        if set(self.controls) != registered:
            raise ValueError(
                f"controls must describe exactly the registry embodiments {sorted(registered)}, "
                f"got {sorted(self.controls)}"
            )
        stream = self.model.state_stream
        if stream.max_state_dim != self.embodiments.max_state_dim:
            raise ValueError(
                "state stream width must equal the registry's max_state_dim"
            )
        if stream.max_embodiments != self.embodiments.capacity:
            raise ValueError(
                "state stream embodiments must equal the registry capacity"
            )
        for index, control in self.controls.items():
            control.validate(self.embodiments.get(index), self.temporal)

    def resolve(self, key: int | str) -> int:
        """Registry ID of an embodiment ID, name or unique dataset name."""
        return (
            self.embodiments.resolve(key)
            if isinstance(key, str)
            else self.embodiments.id_of(key)
        )

    def latent_size(self, key: int | str) -> tuple[int, int]:
        """Latent ``(h, w)`` of an embodiment's views tiled left to right."""
        control = self.controls[self.resolve(key)]
        height, width = control.render.view_size
        return height // _VAE_SPATIAL, width * len(control.camera_keys) // _VAE_SPATIAL

    def memory_shape(self, key: int | str) -> tuple[int, int, int, int]:
        """One branch's memory ``(C, 1 + history_latents, h, w)``: ``x0``, then history."""
        return (
            self.model.transformer.out_channels,
            1 + self.temporal.history_latents,
            *self.latent_size(key),
        )

    def to_dict(self) -> dict[str, Any]:
        """The complete JSON form stored in ``gigaworld_config.json``."""
        return {
            "version": self.version,
            "model": self.model.to_dict(),
            "temporal": self.temporal.to_dict(),
            "embodiments": self.embodiments.to_dict(),
            "controls": [
                {"id": index, **self.controls[index].to_dict()}
                for index in sorted(self.controls)
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GigaWorldConfig:
        """Parse the form written by :meth:`to_dict`.

        Raises:
            ValueError: The version is unsupported, or a key is unknown, missing or invalid.
        """
        fields_ = ("version", "model", "temporal", "embodiments", "controls")
        exact_mapping(payload, "GigaWorld config", ("version",), fields_)
        if payload["version"] != GIGAWORLD_CONFIG_VERSION:
            raise ValueError(
                f"unsupported GigaWorld config version {payload['version']!r}"
            )
        exact_mapping(payload, "GigaWorld config", fields_)
        controls: dict[int, ControlConfig] = {}
        for item in payload["controls"]:
            item = dict(item)
            index = item.pop("id")
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or index in controls
            ):
                raise ValueError(f"invalid or duplicate control id {index!r}")
            controls[index] = ControlConfig.from_dict(item)
        return cls(
            version=payload["version"],
            model=ModelConfig.from_dict(payload["model"]),
            temporal=TemporalConfig.from_dict(payload["temporal"]),
            embodiments=EmbodimentRegistry.from_dict(payload["embodiments"]),
            controls=controls,
        )

    def save(self, path: str | Path) -> None:
        """Write the configuration as JSON (existing files are overwritten)."""
        destination = Path(path)
        if destination.suffix.lower() != ".json":
            raise ValueError("GigaWorld config path must end in .json")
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
    def load(cls, path: str | Path) -> GigaWorldConfig:
        """Read a configuration written by :meth:`save` (a file or a checkpoint directory)."""
        source = Path(path)
        if source.is_dir():
            source = source / GIGAWORLD_CONFIG_FILENAME
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("GigaWorld config root must be a mapping")
        return cls.from_dict(payload)
