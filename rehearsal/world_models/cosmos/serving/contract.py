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

"""Request/response contract of Cosmos3 world-model serving, without SGLang or Torch.

One SGLang request is one forward-dynamics *branch*: the current frame of every
camera view, the planned actions, the current native state ``s_0``, the task
text and a diffusion seed. The fields every request of a scheduler group must
share form the batching signature (:func:`request_signature`); the arrays travel
in ``Req.extra["cosmos_wm"]`` (:meth:`CosmosBranch.wire_inputs`).

The served checkpoint describes itself in ``cosmos_wm_serving.json``
(:mod:`rehearsal.world_models.cosmos.config`); :func:`validate_branch` checks a branch
against it before it is sent.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from rehearsal.serving.sglang.diffusion.engine import (
    SGLangServingError,
    SGLangServingTimeout,
)

#: Name the pipeline is registered under in SGLang's pipeline registry.
PIPELINE_NAME = "CosmosWMPipeline"
#: Module SGLang imports in every process through ``SGLANG_EXTERNAL_MODEL_PACKAGE``.
PLUGIN_MODULE = "rehearsal.world_models.cosmos.serving.plugin"
#: ``Req.extra`` key holding one branch's arrays.
INPUT_KEY = "cosmos_wm"
#: Per-request arrays carried in ``Req.extra["cosmos_wm"]``.
INPUT_KEYS = ("frames", "actions", "state")
#: Sampling-parameter fields that every request of one group shares.
SIGNATURE_FIELDS = (
    "contract_id",
    "views",
    "height",
    "width",
    "action_steps",
    "num_inference_steps",
    "sigma_shift",
)
#: Defaults of the RoboCasa package (``rollout.py``: 30 UniPC steps, shift 5).
DEFAULT_NUM_INFERENCE_STEPS = 30
DEFAULT_SIGMA_SHIFT = 5.0


class CosmosServingError(SGLangServingError):
    """The SGLang serving engine failed or returned an error."""


class CosmosServingTimeout(CosmosServingError, SGLangServingTimeout):
    """A reply did not arrive within the engine's reply timeout."""


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


@dataclass(frozen=True, eq=False)
class CosmosBranch:
    """One forward-dynamics branch: everything one SGLang request carries.

    Attributes:
        frames: Current RGB frame of every view, uint8 ``[V,H,W,3]`` in the
            checkpoint's view order and size (RoboCasa: left, right, wrist).
        actions: Planned native action rows ``[T,A]`` of the served
            embodiment, unnormalized (RoboCasa: OSC12 policy order
            ``[eef_pos3, eef_rotvec3, gripper, base_motion4, control_mode]``).
        state: Current native state ``s_0`` of the embodiment (RoboCasa:
            native16 ``[grip_pos_in_base3, grip_quat_xyzw4, base_pos3,
            base_quat_xyzw4, finger_qpos2]``); float64 is kept.
        task: Task text of this branch.
        seed: Diffusion seed; batching never changes which noise it draws.
        contract_id: Joint export entry, empty for a standalone export.
    """

    frames: np.ndarray
    actions: np.ndarray
    state: np.ndarray
    task: str
    seed: int
    contract_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.contract_id, str):
            raise TypeError("contract_id must be a string")
        frames = np.asarray(self.frames)
        if frames.dtype != np.uint8:
            raise TypeError("frames must be uint8 RGB [V,H,W,3]")
        if frames.ndim != 4 or frames.shape[-1] != 3 or min(frames.shape) < 1:
            raise ValueError(f"frames must be [V,H,W,3], got {frames.shape}")
        actions = np.ascontiguousarray(np.asarray(self.actions), dtype=np.float32)
        if actions.ndim != 2 or actions.shape[0] < 1:
            raise ValueError(f"actions must be [T,A], got {actions.shape}")
        if not np.isfinite(actions).all():
            raise ValueError("actions must be finite")
        state = np.ascontiguousarray(np.asarray(self.state), dtype=np.float64)
        if state.ndim != 1:
            raise ValueError(f"state must be one native state row, got {state.shape}")
        if not np.isfinite(state).all():
            raise ValueError("state must be finite")
        if not isinstance(self.task, str):
            raise TypeError("task must be a string")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise TypeError("seed must be an integer")
        if not 0 <= int(self.seed) < 2**32:
            raise ValueError("seed must be in [0, 2**32) (NumPy RandomState)")
        object.__setattr__(self, "frames", np.ascontiguousarray(frames))
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "seed", int(self.seed))

    @property
    def view_count(self) -> int:
        """Number of camera views ``V``."""
        return self.frames.shape[0]

    def wire_inputs(self) -> dict[str, np.ndarray]:
        """Return the arrays carried in ``Req.extra["cosmos_wm"]``."""
        return {"frames": self.frames, "actions": self.actions, "state": self.state}


class CosmosPrediction(NamedTuple):
    """One branch's prediction.

    Attributes:
        frames: uint8 ``[V,T+1,H,W,3]``; frame 0 is the VAE reconstruction of
            the input frame, as the in-process model returns it.
        states: float64 native states ``[T+1,S]``; row 0 is ``s_0`` after the
            normalization round trip.
        info: Server metadata: the request IDs of the group, the branch's index
            in it, the numerics switches and the worker PID.
    """

    frames: np.ndarray
    states: np.ndarray
    info: Mapping[str, Any]


def request_signature(
    branch: CosmosBranch,
    *,
    num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
    sigma_shift: float = DEFAULT_SIGMA_SHIFT,
) -> dict[str, Any]:
    """Return the sampling fields that decide which requests may be grouped.

    Task text and seed stay per request; everything here must match for two
    branches to share one batched forward.

    Raises:
        ValueError: A setting is invalid.
    """
    shift = float(sigma_shift)
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("sigma_shift must be positive and finite")
    views, height, width, _ = branch.frames.shape
    return {
        "contract_id": branch.contract_id,
        "views": int(views),
        "height": int(height),
        "width": int(width),
        "action_steps": int(branch.actions.shape[0]),
        "num_inference_steps": _positive_int(
            "num_inference_steps", num_inference_steps
        ),
        "sigma_shift": shift,
    }


def validate_branch(branch: CosmosBranch, contract: Mapping[str, Any]) -> None:
    """Check a branch against the served checkpoint's contract.

    Raises:
        ValueError: The views, resolution, chunk length or widths disagree.
    """
    validate_shapes(branch.frames, branch.actions, branch.state, contract)


def validate_shapes(
    frames: np.ndarray,
    actions: np.ndarray,
    state: np.ndarray,
    contract: Mapping[str, Any],
) -> None:
    """Check dimensions at both the client and the native scheduler boundary."""
    expected = (
        len(contract["views"]),
        int(contract["height"]),
        int(contract["width"]),
        3,
    )
    if tuple(frames.shape) != expected:
        raise ValueError(
            f"frames must be [V,H,W,3] = {expected} for views {contract['views']}, "
            f"got {frames.shape}"
        )
    chunk, action_dim = int(contract["chunk_length"]), int(contract["action_dim"])
    if tuple(actions.shape) != (chunk, action_dim):
        raise ValueError(f"actions must be [{chunk},{action_dim}], got {actions.shape}")
    if state.shape != (int(contract["state_dim"]),):
        raise ValueError(f"state must be [{contract['state_dim']}], got {state.shape}")


def validate_wire_inputs(inputs: Mapping[str, Any], params: Any) -> None:
    """Check one request's arrays against its sampling signature.

    Args:
        inputs: ``Req.extra["cosmos_wm"]``.
        params: The request's sampling parameters (signature fields).

    Raises:
        ValueError: The arrays do not match the signature.
    """
    missing = [key for key in INPUT_KEYS if key not in inputs]
    if missing:
        raise ValueError(f"Cosmos request is missing {missing}")
    frames = inputs["frames"]
    expected = (params.views, params.height, params.width, 3)
    if frames.dtype != np.uint8 or tuple(frames.shape) != expected:
        raise ValueError(
            f"frames must be uint8 {expected}, got {frames.dtype} {frames.shape}"
        )
    actions = inputs["actions"]
    if actions.ndim != 2 or actions.shape[0] != params.action_steps:
        raise ValueError("actions disagree with the request's action_steps")
    if inputs["state"].ndim != 1:
        raise ValueError("state must be one row")


def group_mismatches(params: Any, first: Any) -> list[str]:
    """Signature fields on which two requests' parameters disagree."""
    return [
        name
        for name in SIGNATURE_FIELDS
        if getattr(params, name) != getattr(first, name)
    ]


def quantize_video(video: Any) -> Any:
    """Decoded video in ``[-1,1]`` -> uint8, exactly as ``rollout.WorldModel.predict``.

    Args:
        video: Float tensor ``[..., 3, T, H, W]`` (Torch).

    Returns:
        uint8 tensor ``[..., T, H, W, 3]`` on the same device.
    """
    import torch

    out = ((video.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return out.movedim(-4, -1)


def warmup_branch(
    contract: Mapping[str, Any],
    *,
    seed: int,
    state: np.ndarray,
    task: str = "",
    contract_id: str = "",
) -> CosmosBranch:
    """A synthetic, schema-valid branch (content is irrelevant for warm-up).

    Args:
        contract: The served checkpoint's contract.
        seed: Diffusion seed.
        state: A valid native state (the conditioner's ``warmup_state``).
        task: Task text.
        contract_id: Joint export entry, empty for a standalone export.
    """
    return CosmosBranch(
        frames=np.zeros(
            (
                len(contract["views"]),
                int(contract["height"]),
                int(contract["width"]),
                3,
            ),
            dtype=np.uint8,
        ),
        actions=np.zeros(
            (int(contract["chunk_length"]), int(contract["action_dim"])),
            dtype=np.float32,
        ),
        state=state,
        task=task,
        seed=seed,
        contract_id=contract_id,
    )
