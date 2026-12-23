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

"""Request/response contract of GigaWorld serving, without SGLang or Torch.

One SGLang request is one *branch*: the current frame of every view, the most
recent native states, the next action rows (fixed-base arms add the observed
EEF poses they are relative to), the task text, a noise seed and the branch's
latent memory. The server keeps no branch state. A prediction returns
the updated memory and the caller sends it back with the branch's next chunk. A branch that starts mid-episode sends its history
frames and the episode's first frame instead, and the worker encodes them the
way ``GigaWorldPipeline.encode_memory`` does; a branch with
neither starts from an empty memory (the episode's first frame).

The fields every request of a scheduler group shares form the batching
signature (:func:`request_signature`); the arrays travel in
``Req.extra["gigaworld_wm"]`` (:meth:`GigaWorldBranch.wire_inputs`). The served
checkpoint describes itself in its ``gigaworld_config.json``;
:func:`validate_branch` checks a branch against it before it is sent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, NamedTuple, Optional

import numpy as np

from rehearsal.serving.sglang.diffusion.engine import (
    SGLangServingError,
    SGLangServingTimeout,
)

from ..config import GigaWorldConfig

#: Name the pipeline is registered under in SGLang's pipeline registry.
PIPELINE_NAME = "GigaWorldWMPipeline"
#: Module SGLang imports in every process through ``SGLANG_EXTERNAL_MODEL_PACKAGE``.
PLUGIN_MODULE = "rehearsal.world_models.gigaworld.serving.plugin"
#: ``Req.extra`` key holding one branch's arrays.
INPUT_KEY = "gigaworld_wm"
#: Arrays every request carries.
REQUIRED_INPUTS = ("frames", "states", "actions")
#: Arrays a request may carry: its memory, or the history to encode it from,
#: and the reference EEF poses of a fixed-base arms embodiment.
OPTIONAL_INPUTS = ("memory", "history_frames", "first_frame", "reference")
#: Sampling-parameter fields that every request of one group shares.
SIGNATURE_FIELDS = (
    "embodiment",
    "views",
    "height",
    "width",
    "prediction_frames",
    "num_inference_steps",
)
#: UniPC steps of the in-process pipeline's default.
DEFAULT_NUM_INFERENCE_STEPS = 20


class GigaWorldServingError(SGLangServingError):
    """The SGLang serving engine failed or returned an error."""


class GigaWorldServingTimeout(GigaWorldServingError, SGLangServingTimeout):
    """A reply did not arrive within the engine's reply timeout."""


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _frames(name: str, value: Any, ndim: int) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.uint8:
        raise TypeError(f"{name} must be uint8 RGB")
    if array.ndim != ndim or array.shape[-1] != 3 or min(array.shape) < 1:
        raise ValueError(f"{name} must be a {ndim}-D RGB array, got {array.shape}")
    return np.ascontiguousarray(array)


def _finite(name: str, value: Any, ndim: int, dtype: Any) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(value), dtype=dtype)
    if array.ndim != ndim or min(array.shape, default=0) < 1:
        raise ValueError(
            f"{name} must be a non-empty {ndim}-D array, got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


@dataclass(frozen=True, eq=False)
class GigaWorldBranch:
    """One branch of one chunk: everything one SGLang request carries.

    Attributes:
        frames: Current RGB frame of every view, uint8 ``[V,H,W,3]`` in the
            embodiment's camera order (RoboCasa: left, right, wrist).
        states: The most recent native states ``[n,D]``, oldest first and the
            current state last, ``1 <= n <= condition_states`` (float64 is kept).
        actions: The next unnormalized action rows ``[P,A]``, one per predicted
            frame (RoboCasa: OSC12 inputs; fixed-base arms: chunk-anchored EEF rows).
        task: Task text of this branch.
        seed: Noise seed; batching never changes which noise it draws.
        memory: The memory a previous prediction of this branch returned,
            float32 ``[C, 1 + history, h, w]`` holding BF16 values.
        history_frames: Instead of ``memory``: frames just before the current
            one, uint8 ``[V,M,H,W,3]`` oldest first. Whole clips of
            ``prediction_frames`` frames ending at the current frame are encoded;
            a partial oldest clip is dropped.
        first_frame: Instead of ``memory``: the episode's first frame, uint8
            ``[V,H,W,3]``; leave it out when the current frame is the first one.
        reference: Fixed-base arms only: the observed EEF poses at the current
            frame that ``actions`` are relative to, ``[7 * arms]`` as
            ``[x, y, z, qx, qy, qz, qw]`` per arm.
    """

    frames: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    task: str
    seed: int
    memory: Optional[np.ndarray] = None
    history_frames: Optional[np.ndarray] = None
    first_frame: Optional[np.ndarray] = None
    reference: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "frames", _frames("frames", self.frames, 4))
        object.__setattr__(
            self, "states", _finite("states", self.states, 2, np.float64)
        )
        object.__setattr__(
            self, "actions", _finite("actions", self.actions, 2, np.float64)
        )
        if not isinstance(self.task, str):
            raise TypeError("task must be a string")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise TypeError("seed must be an integer")
        if not 0 <= int(self.seed) < 2**63:
            raise ValueError("seed must be in [0, 2**63)")
        object.__setattr__(self, "seed", int(self.seed))
        if self.memory is not None:
            if self.history_frames is not None or self.first_frame is not None:
                raise ValueError(
                    "give either memory or history_frames/first_frame, not both"
                )
            object.__setattr__(
                self, "memory", _finite("memory", self.memory, 4, np.float32)
            )
        if self.history_frames is not None:
            history = _frames("history_frames", self.history_frames, 5)
            object.__setattr__(self, "history_frames", history)
        if self.first_frame is not None:
            object.__setattr__(
                self, "first_frame", _frames("first_frame", self.first_frame, 4)
            )
        if self.reference is not None:
            object.__setattr__(
                self, "reference", _finite("reference", self.reference, 1, np.float64)
            )

    @property
    def view_count(self) -> int:
        """Number of camera views ``V``."""
        return self.frames.shape[0]

    def wire_inputs(self) -> dict[str, np.ndarray]:
        """Return the arrays carried in ``Req.extra["gigaworld_wm"]``."""
        inputs = {"frames": self.frames, "states": self.states, "actions": self.actions}
        for key in OPTIONAL_INPUTS:
            value = getattr(self, key)
            if value is not None:
                inputs[key] = value
        return inputs


class GigaWorldPrediction(NamedTuple):
    """One branch's predicted chunk.

    Attributes:
        frames: uint8 ``[V,P,H,W,3]``, the frames after the current one.
        states: float32 native states ``[P,D]`` of those frames.
        memory: float32 ``[C, 1 + history, h, w]`` memory (BF16 values) to send
            back with the branch's next chunk.
        info: Server metadata: the request IDs of the group, the branch's index
            in it, the numerics switches, the compiled-graph count and the worker PID.
    """

    frames: np.ndarray
    states: np.ndarray
    memory: np.ndarray
    info: Mapping[str, Any]


def request_signature(
    branch: GigaWorldBranch,
    *,
    embodiment: str,
    num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
) -> dict[str, Any]:
    """Return the sampling fields that decide which requests may be grouped.

    Task text, seed, states, memory and history stay per request; everything
    here must match for two branches to share one batched prediction.

    Raises:
        ValueError: A setting is invalid.
    """
    if not isinstance(embodiment, str) or not embodiment:
        raise ValueError("embodiment must be a registered embodiment name")
    views, height, width, _ = branch.frames.shape
    return {
        "embodiment": embodiment,
        "views": int(views),
        "height": int(height),
        "width": int(width),
        "prediction_frames": int(branch.actions.shape[0]),
        "num_inference_steps": _positive_int(
            "num_inference_steps", num_inference_steps
        ),
    }


def validate_branch(
    branch: GigaWorldBranch, config: GigaWorldConfig, embodiment: str
) -> str:
    """Check a branch against the served checkpoint's configuration.

    Returns:
        The embodiment's registered name.

    Raises:
        ValueError: The embodiment is unknown, or the views, resolution, state
            or action widths, chunk length, reference, memory or history
            disagree with it.
    """
    index = config.resolve(embodiment)
    spec = config.embodiments.get(index)
    control = config.controls[index]
    temporal = config.temporal
    expected = (len(control.camera_keys), *control.render.view_size, 3)
    if tuple(branch.frames.shape) != expected:
        raise ValueError(
            f"frames must be [V,H,W,3] = {expected}, got {branch.frames.shape}"
        )
    count = temporal.condition_states
    rows, width = branch.states.shape
    if not 1 <= rows <= count or width != spec.state.dim:
        raise ValueError(
            f"states must be [1..{count}, {spec.state.dim}], got {branch.states.shape}"
        )
    horizon = temporal.prediction_frames
    if tuple(branch.actions.shape) != (horizon, spec.action.dim):
        raise ValueError(
            f"actions must be [{horizon}, {spec.action.dim}], got {branch.actions.shape}"
        )
    width = control.render.reference_dim
    if width and (branch.reference is None or branch.reference.shape != (width,)):
        raise ValueError(f"{spec.name} branches need a [{width}] reference")
    if not width and branch.reference is not None:
        raise ValueError(f"{spec.name} branches carry no reference")
    if branch.memory is not None:
        shape = config.memory_shape(index)
        if tuple(branch.memory.shape) != shape:
            raise ValueError(
                f"memory must be {list(shape)}, got {list(branch.memory.shape)}"
            )
    if branch.history_frames is not None:
        history = branch.history_frames.shape
        if (history[0], *history[2:]) != expected:
            raise ValueError(
                f"history_frames must be [V,M,H,W,3] with [V,H,W,3] = {expected}"
            )
        if history[1] > temporal.history_frames:
            raise ValueError(
                f"history_frames holds {history[1]} frames; the memory keeps at most "
                f"{temporal.history_frames}"
            )
    if branch.first_frame is not None and tuple(branch.first_frame.shape) != expected:
        raise ValueError(
            f"first_frame must be {expected}, got {branch.first_frame.shape}"
        )
    return spec.name


def validate_wire_inputs(inputs: Mapping[str, Any], params: Any) -> None:
    """Check one request's arrays against its sampling signature.

    Args:
        inputs: ``Req.extra["gigaworld_wm"]``.
        params: The request's sampling parameters (signature fields).

    Raises:
        ValueError: An array is missing or disagrees with the signature.
    """
    missing = [key for key in REQUIRED_INPUTS if key not in inputs]
    unknown = sorted(set(inputs) - set(REQUIRED_INPUTS) - set(OPTIONAL_INPUTS))
    if missing or unknown:
        raise ValueError(
            f"GigaWorld request is missing {missing} or has unknown {unknown}"
        )
    frame = (params.views, params.height, params.width, 3)
    frames = inputs["frames"]
    if frames.dtype != np.uint8 or tuple(frames.shape) != frame:
        raise ValueError(
            f"frames must be uint8 {frame}, got {frames.dtype} {frames.shape}"
        )
    actions = inputs["actions"]
    if actions.ndim != 2 or actions.shape[0] != params.prediction_frames:
        raise ValueError("actions disagree with the request's prediction_frames")
    reference = inputs.get("reference")
    if reference is not None and reference.ndim != 1:
        raise ValueError("reference must be [R]")
    if inputs["states"].ndim != 2:
        raise ValueError("states must be [n, D]")
    if "memory" in inputs and ("history_frames" in inputs or "first_frame" in inputs):
        raise ValueError(
            "a request carries either memory or history_frames/first_frame"
        )
    history = inputs.get("history_frames")
    if history is not None and (
        history.dtype != np.uint8 or (history.shape[0], *history.shape[2:]) != frame
    ):
        raise ValueError(
            f"history_frames must be uint8 [V,M,H,W,3] with [V,H,W,3] = {frame}"
        )
    first = inputs.get("first_frame")
    if first is not None and (first.dtype != np.uint8 or tuple(first.shape) != frame):
        raise ValueError(f"first_frame must be uint8 {frame}")


def group_mismatches(params: Any, first: Any) -> list[str]:
    """Signature fields on which two requests' parameters disagree."""
    return [
        name
        for name in SIGNATURE_FIELDS
        if getattr(params, name) != getattr(first, name)
    ]


def warmup_branch(
    config: GigaWorldConfig, embodiment: str, *, seed: int, task: str = ""
) -> GigaWorldBranch:
    """A synthetic, schema-valid branch (content is irrelevant for warm-up)."""
    index = config.resolve(embodiment)
    spec = config.embodiments.get(index).state
    control = config.controls[index]
    state = np.zeros((1, spec.dim), dtype=np.float64)
    for item in spec.fields:  # identity rotations
        if item.rotation == "quaternion_xyzw":
            state[0, item.start + 3] = 1.0
        elif item.rotation == "quaternion_wxyz":
            state[0, item.start] = 1.0
    actions, reference = control.render.warmup_inputs(
        config.temporal.prediction_frames, config.embodiments.get(index).action.dim
    )
    return GigaWorldBranch(
        frames=np.zeros(
            (len(control.camera_keys), *control.render.view_size, 3), dtype=np.uint8
        ),
        states=state,
        actions=actions,
        task=task,
        seed=seed,
        reference=reference,
    )
