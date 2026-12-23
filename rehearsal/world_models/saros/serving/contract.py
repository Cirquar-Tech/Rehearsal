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

"""Request/response contract of Saros' SGLang serving, without SGLang imports.

One SGLang request is one world-model *branch*: the condition frames of every
view, the branch's history plus future actions, optional native states and its
own diffusion seed. Fields every request of a scheduler group must share form
the batching signature (:func:`request_signature`); arrays travel separately in
``Req.extra["saros"]`` (:meth:`SarosBranch.wire_inputs`).

This module imports neither SGLang nor Torch at import time, so the engine's
validation and the tests run without a serving stack.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from rehearsal.serving.sglang.diffusion.engine import (
    SGLangServingError,
    SGLangServingTimeout,
)

if TYPE_CHECKING:
    import torch

    from ..world_model.schema import Embodiment

#: Name the Saros pipeline is registered under in SGLang's pipeline registry.
PIPELINE_NAME = "SarosWorldModelPipeline"
#: Module SGLang imports in every process through ``SGLANG_EXTERNAL_MODEL_PACKAGE``.
PLUGIN_MODULE = "rehearsal.world_models.saros.serving.plugin"
#: ``Req.extra`` key holding one branch's arrays.
INPUT_KEY = "saros"
#: Per-request arrays carried in ``Req.extra["saros"]``.
INPUT_KEYS = (
    "condition_images",
    "actions",
    "action_valid_mask",
    "condition_states",
    "state_valid_mask",
)
#: Sampling-parameter fields that every request of one group shares.
SIGNATURE_FIELDS = (
    "embodiment",
    "views_json",
    "height",
    "width",
    "condition_frames",
    "action_frames",
    "prediction_frames",
    "num_inference_steps",
    "sigma_shift",
    "has_states",
    "has_reference",
)


class SarosServingError(SGLangServingError):
    """The SGLang serving engine failed or returned an error."""


class SarosServingTimeout(SarosServingError, SGLangServingTimeout):
    """A reply did not arrive within the engine's reply timeout."""


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class SarosServingAssets:
    """The frozen Wan2.2-TI2V-5B components every serving replica loads.

    The diffusers-layout ``Wan-AI/Wan2.2-TI2V-5B-Diffusers`` components; their
    tensors equal those of ``Wan2.2_VAE.pth`` and
    ``models_t5_umt5-xxl-enc-bf16.pth`` byte for byte.

    Attributes:
        vae: ``vae/`` (SGLang's ``AutoencoderKLWan``).
        text_encoder: ``text_encoder/`` (SGLang's ``UMT5EncoderModel``).
        tokenizer: ``tokenizer/`` (the ``google/umt5-xxl`` tokenizer).
    """

    vae: str
    text_encoder: str
    tokenizer: str

    @classmethod
    def from_model_config(cls, cfg: Mapping[str, Any]) -> SarosServingAssets:
        """Map one recipe to the components shared by preflight and serving."""

        def local(name: str) -> str:
            value = cfg[name]
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError(f"Saros requires an explicit local {name} path.")
            return str(Path(value).expanduser().resolve())

        return cls(
            vae=local("vae_path"),
            text_encoder=local("text_encoder_path"),
            tokenizer=local("tokenizer_path"),
        )

    @classmethod
    def from_directory(cls, root: str | Path) -> SarosServingAssets:
        """Use a ``Wan2.2-TI2V-5B-Diffusers`` directory."""
        root = Path(root)
        return cls(
            vae=str(root / "vae"),
            text_encoder=str(root / "text_encoder"),
            tokenizer=str(root / "tokenizer"),
        )

    def resolved(self) -> SarosServingAssets:
        """Return absolute paths, requiring every component's configuration.

        Raises:
            FileNotFoundError: A component directory or its configuration is missing.
        """
        paths = {}
        for name, marker in (
            ("vae", "config.json"),
            ("text_encoder", "config.json"),
            ("tokenizer", "tokenizer_config.json"),
        ):
            path = Path(getattr(self, name)).expanduser().resolve()
            if not (path / marker).is_file():
                raise FileNotFoundError(
                    f"Saros {name}_path requires a Diffusers directory containing {marker}: {path}"
                )
            try:
                config = json.loads((path / marker).read_text(encoding="utf-8"))
                if not isinstance(config, dict):
                    raise ValueError("Expected a JSON object")
            except (OSError, ValueError) as error:
                raise ValueError(
                    f"Saros {name}_path has invalid {marker}: {path}"
                ) from error
            paths[name] = str(path)
        tokenizer = Path(paths["tokenizer"])
        if not any(
            (tokenizer / name).is_file() and (tokenizer / name).stat().st_size > 0
            for name in ("tokenizer.json", "spiece.model")
        ):
            raise FileNotFoundError(
                "Saros tokenizer_path requires a nonempty tokenizer.json or spiece.model: "
                f"{tokenizer}"
            )
        return SarosServingAssets(**paths)


@dataclass(frozen=True)
class SarosServingShape:
    """One request shape the server compiles for at startup.

    The engine runs every group size ``1..batching_max_size`` of each
    declared shape before it reports ready; compiled DiT blocks specialize on
    static shapes, so no compilation happens while serving these shapes.

    Attributes:
        embodiment: Embodiment name (or a dataset used by exactly one).
        condition_frames: Condition frames ``C`` per view.
        prediction_frames: Predicted frames per chunk ``P``.
        height: Canvas height in pixels.
        width: Canvas width in pixels.
        views: Camera dictionaries in request order; ``None`` uses the
            embodiment's canonical cameras.
    """

    embodiment: str
    condition_frames: int
    prediction_frames: int
    height: int
    width: int
    views: tuple[Mapping[str, Any], ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.embodiment, str) or not self.embodiment:
            raise ValueError("embodiment must be a non-empty string")
        for name in ("condition_frames", "prediction_frames", "height", "width"):
            object.__setattr__(self, name, _positive_int(name, getattr(self, name)))
        if self.views is not None:
            views = tuple(dict(view) for view in self.views)
            if not views:
                raise ValueError("views must contain at least one camera")
            object.__setattr__(self, "views", views)

    def to_dict(self) -> dict[str, Any]:
        """Serialize for the SGLang pipeline configuration."""
        return {
            "embodiment": self.embodiment,
            "condition_frames": self.condition_frames,
            "prediction_frames": self.prediction_frames,
            "height": self.height,
            "width": self.width,
            "views": None
            if self.views is None
            else [dict(view) for view in self.views],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SarosServingShape:
        """Deserialize :meth:`to_dict` output.

        Raises:
            ValueError: Keys are missing or unknown.
        """
        required = {
            "embodiment",
            "condition_frames",
            "prediction_frames",
            "height",
            "width",
        }
        keys = set(payload)
        if not required <= keys or keys - required - {"views"}:
            raise ValueError(
                f"warm-up shape needs {sorted(required)} and optional 'views', got {sorted(keys)}"
            )
        views = payload.get("views")
        return cls(**{key: payload[key] for key in required}, views=views)


def _array(name: str, value: Any, dtype: Any, ndim: int) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(value), dtype=dtype)
    if array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got shape {array.shape}")
    return array


def _mask(name: str, value: Any, length: int) -> np.ndarray:
    if value is None:
        return np.ones(length, dtype=bool)
    mask = np.asarray(value)
    if mask.dtype != bool:
        if mask.dtype.kind not in "iu" or not np.isin(mask, (0, 1)).all():
            raise TypeError(f"{name} must contain only bool or integer 0/1")
    mask = np.ascontiguousarray(mask, dtype=bool)
    if mask.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {mask.shape}")
    return mask


@dataclass(frozen=True, eq=False)
class SarosBranch:
    """One rollout branch: everything one SGLang request carries.

    Attributes:
        condition_images: RGB history, uint8 ``[V,C,H,W,3]``.
        actions: ``C-1`` history plus future transitions, float32 ``[T,A]``.
        task: Task text of this branch.
        seed: Diffusion seed; batching never changes which noise it draws.
        condition_states: Native state history ``[C,S]`` (joint models only).
        action_valid_mask: ``[T]`` validity; defaults to all valid.
        state_valid_mask: ``[C]`` validity; defaults to all valid.
        reference_pose_xyzw: Optional chunk-anchor reference of the last
            condition frame (flat or ``[arms,7]``).
    """

    condition_images: np.ndarray
    actions: np.ndarray
    task: str
    seed: int
    condition_states: np.ndarray | None = None
    action_valid_mask: np.ndarray | None = None
    state_valid_mask: np.ndarray | None = None
    reference_pose_xyzw: Any | None = None

    def __post_init__(self) -> None:
        images = np.asarray(self.condition_images)
        if images.dtype != np.uint8:
            raise TypeError("condition_images must be uint8 RGB [V,C,H,W,3]")
        images = _array("condition_images", images, np.uint8, 5)
        if images.shape[-1] != 3 or min(images.shape) < 1:
            raise ValueError(
                f"condition_images must be [V,C,H,W,3], got {images.shape}"
            )
        condition_frames = images.shape[1]
        actions = _array("actions", self.actions, np.float32, 2)
        if len(actions) < condition_frames or actions.shape[1] < 1:
            raise ValueError(
                f"actions must hold C-1={condition_frames - 1} history rows plus at least "
                f"one future row, got shape {actions.shape}"
            )
        if not np.isfinite(actions).all():
            raise ValueError("actions must be finite")
        if not isinstance(self.task, str):
            raise TypeError("task must be a string")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise TypeError("seed must be an integer")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        states = None
        if self.condition_states is not None:
            states = _array("condition_states", self.condition_states, np.float32, 2)
            if len(states) != condition_frames:
                raise ValueError(
                    "condition_states must have one row per condition frame"
                )
        elif self.state_valid_mask is not None:
            raise ValueError("state_valid_mask requires condition_states")
        reference = None
        if self.reference_pose_xyzw is not None:
            reference = np.asarray(self.reference_pose_xyzw, dtype=np.float64)
            if reference.ndim not in (1, 2) or not np.isfinite(reference).all():
                raise ValueError(
                    "reference_pose_xyzw must be a finite flat or [arms,7] pose"
                )
        object.__setattr__(self, "condition_images", images)
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "condition_states", states)
        object.__setattr__(
            self,
            "action_valid_mask",
            _mask("action_valid_mask", self.action_valid_mask, len(actions)),
        )
        object.__setattr__(
            self,
            "state_valid_mask",
            None
            if states is None
            else _mask("state_valid_mask", self.state_valid_mask, condition_frames),
        )
        object.__setattr__(self, "reference_pose_xyzw", reference)

    @property
    def view_count(self) -> int:
        """Number of camera views ``V``."""
        return self.condition_images.shape[0]

    @property
    def condition_frames(self) -> int:
        """Condition frames ``C`` per view."""
        return self.condition_images.shape[1]

    def wire_inputs(self) -> dict[str, Any]:
        """Return the arrays carried in ``Req.extra["saros"]``."""
        return {
            "condition_images": self.condition_images,
            "actions": self.actions,
            "action_valid_mask": self.action_valid_mask,
            "condition_states": self.condition_states,
            "state_valid_mask": self.state_valid_mask,
            "reference": None
            if self.reference_pose_xyzw is None
            else self.reference_pose_xyzw.tolist(),
        }


class SarosPrediction(NamedTuple):
    """One branch's prediction.

    Attributes:
        frames: Predicted RGB, uint8 ``[V,P,H,W,3]`` with Saros' PIL rounding.
        states: Predicted native states, float32 ``[P,S]``; ``None`` for
            video-only models.
        state_timestamps: Times of ``states``, float32 ``[P]``; ``None`` for
            video-only models.
        info: Server metadata: the request IDs of the group this branch ran
            in, its index there, the numerics switches, and the worker PID and
            compiled-graph count of the replica that ran it.
    """

    frames: np.ndarray
    states: np.ndarray | None
    state_timestamps: np.ndarray | None
    info: Mapping[str, Any]


def canonical_views_json(views: Sequence[Any]) -> str:
    """Serialize camera views to the order-preserving canonical JSON key."""
    payload = []
    for view in views:
        if hasattr(view, "to_dict"):
            view = view.to_dict()
        if not isinstance(view, Mapping):
            raise TypeError("views must be CameraView objects or camera dictionaries")
        payload.append(dict(view))
    if not payload:
        raise ValueError("views must contain at least one camera")
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def decode_views(views_json: str) -> list[dict[str, Any]]:
    """Decode the camera views of a request signature.

    Raises:
        ValueError: The JSON is not a non-empty list of camera dictionaries.
    """
    views = json.loads(views_json)
    if (
        not isinstance(views, list)
        or not views
        or not all(isinstance(v, dict) for v in views)
    ):
        raise ValueError(
            "views_json must encode a non-empty list of camera dictionaries"
        )
    return views


def request_signature(
    branch: SarosBranch,
    *,
    embodiment: str,
    views_json: str,
    prediction_frames: int,
    num_inference_steps: int,
    sigma_shift: float,
) -> dict[str, Any]:
    """Return the sampling fields that decide which requests may be grouped.

    Requests group only when every field matches, so a group stacks into one
    dense ``SarosRequest`` batch. The task text and seed stay per
    request.

    Raises:
        ValueError: A setting is invalid or the views disagree with the images.
    """
    if not isinstance(embodiment, str) or not embodiment:
        raise ValueError("embodiment must be a non-empty string")
    view_count = len(decode_views(views_json))
    if view_count != branch.view_count:
        raise ValueError(
            f"views describe {view_count} cameras but the branch has {branch.view_count}"
        )
    shift = float(sigma_shift)
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("sigma_shift must be positive and finite")
    _, condition_frames, height, width, _ = branch.condition_images.shape
    return {
        "embodiment": embodiment,
        "views_json": views_json,
        "height": int(height),
        "width": int(width),
        "condition_frames": int(condition_frames),
        "action_frames": len(branch.actions),
        "prediction_frames": _positive_int("prediction_frames", prediction_frames),
        "num_inference_steps": _positive_int(
            "num_inference_steps", num_inference_steps
        ),
        "sigma_shift": shift,
        "has_states": branch.condition_states is not None,
        "has_reference": branch.reference_pose_xyzw is not None,
    }


def validate_wire_inputs(inputs: Mapping[str, Any], params: Any) -> None:
    """Check one request's arrays against its sampling signature.

    Args:
        inputs: ``Req.extra["saros"]``.
        params: The request's sampling parameters (signature fields).

    Raises:
        ValueError: The arrays do not match the signature.
    """
    missing = [key for key in (*INPUT_KEYS, "reference") if key not in inputs]
    if missing:
        raise ValueError(f"Saros request is missing {missing}")
    images = inputs["condition_images"]
    expected = (
        len(decode_views(params.views_json)),
        params.condition_frames,
        params.height,
        params.width,
        3,
    )
    if images.dtype != np.uint8 or tuple(images.shape) != expected:
        raise ValueError(
            f"condition_images must be uint8 {expected}, got {images.shape}"
        )
    if inputs["actions"].ndim != 2 or len(inputs["actions"]) != params.action_frames:
        raise ValueError("actions disagree with the request's action_frames")
    if (inputs["condition_states"] is not None) != bool(params.has_states):
        raise ValueError("condition_states disagree with the request's has_states")
    if (inputs["reference"] is not None) != bool(params.has_reference):
        raise ValueError("reference disagrees with the request's has_reference")


def validate_branch(
    branch: SarosBranch, embodiment: Embodiment, *, joint_state: bool
) -> None:
    """Check a branch against its embodiment before it is sent.

    Raises:
        ValueError: Action/state widths or the state presence disagree.
    """
    if branch.actions.shape[1] != embodiment.action.dim:
        raise ValueError(
            f"actions width {branch.actions.shape[1]} disagrees with embodiment "
            f"{embodiment.name!r} action dim {embodiment.action.dim}"
        )
    if joint_state:
        if branch.condition_states is None:
            raise ValueError("this joint-state checkpoint requires condition_states")
        if (
            embodiment.state is None
            or branch.condition_states.shape[1] != embodiment.state.dim
        ):
            raise ValueError(
                f"condition_states width disagrees with embodiment {embodiment.name!r}"
            )
    elif branch.condition_states is not None:
        raise ValueError("this video-only checkpoint does not take condition_states")
    if branch.reference_pose_xyzw is not None and embodiment.chunk_anchor is None:
        raise ValueError("reference_pose_xyzw requires a chunk-anchor embodiment")


def identity_state_row(embodiment: Embodiment) -> np.ndarray:
    """Return a valid native state: zeros with identity rotations."""
    row = np.zeros(embodiment.state.dim, dtype=np.float32)
    for item in embodiment.state.fields:
        if item.rotation == "quaternion_xyzw":
            row[item.start + 3] = 1.0
        elif item.rotation == "quaternion_wxyz":
            row[item.start] = 1.0
    return row


def warmup_branch(
    embodiment: Embodiment, shape: SarosServingShape, *, joint_state: bool, seed: int
) -> SarosBranch:
    """Return a synthetic, schema-valid branch of one warm-up shape.

    Content is irrelevant: compilation depends only on shapes. The task is
    empty because an empty task gives the shortest prompts any request can
    have, so its text bucket is the smallest one serving can reach.
    """
    views = embodiment.visual.cameras if shape.views is None else shape.views
    condition = shape.condition_frames
    return SarosBranch(
        condition_images=np.zeros(
            (len(views), condition, shape.height, shape.width, 3), dtype=np.uint8
        ),
        actions=np.zeros(
            (condition - 1 + shape.prediction_frames, embodiment.action.dim),
            dtype=np.float32,
        ),
        task="",
        seed=seed,
        condition_states=(
            np.repeat(identity_state_row(embodiment)[None], condition, axis=0)
            if joint_state
            else None
        ),
    )


def quantize_frames(frames: torch.Tensor) -> torch.Tensor:
    """Quantize rollout RGB to uint8 exactly as Saros' PIL output does.

    Args:
        frames: Float RGB ``[B,V,P,3,H,W]`` in ``[0,1]`` on any device.

    Returns:
        CPU uint8 ``[B,V,P,H,W,3]``. The elementwise arithmetic is the PIL
        path's (``x*2-1``, then ``(x+1)*127.5``, round, clamp), so the bytes are
        identical, but it runs on the frames' device and copies only uint8.
    """
    import torch

    if frames.ndim != 6 or frames.shape[3] != 3:
        raise ValueError(f"frames must be [B,V,P,3,H,W], got {tuple(frames.shape)}")
    return (
        frames.mul(2)
        .sub(1)
        .add(1.0)
        .mul(127.5)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .permute(0, 1, 2, 4, 5, 3)
        .cpu()
    )
