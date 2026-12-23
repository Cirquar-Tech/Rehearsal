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

"""Control videos of fixed-base arms driven by chunk-anchored EEF targets.

For robots whose arms stand on a fixed base, with cameras fixed on the rig and
one camera on each arm's end effector (the dual-arm setup GigaWorld was built
for). A chunk's action rows are the arm blocks of Saros' chunk-anchor
contract (:mod:`rehearsal.world_models.saros.core.data.chunk_anchor_geometry`): per arm a target pose
relative to the arm's observed EEF pose at the current frame (the
*reference*, ``[x, y, z, qx, qy, qz, qw]`` per arm), followed by a gripper
command. The renderer recovers every absolute target as
``reference @ decode(row)``, exactly the targets the rows were computed from,
so the video depends only on the commanded targets.

* A rig camera never moves, so as in GigaWorld its background is black. At
  each arm's target grip site it draws a disc in the arm's color whose
  brightness follows the gripper command (``gripper_open`` bright,
  ``gripper_closed`` dark, linear in between), the grip frame's axes (x red,
  y green, z blue) and a white center dot, all with a fixed metric size
  under perspective.
* An arm camera shows GigaWorld's wrist ray map: ``(d + 1) / 2`` of each
  pixel's unit ray direction ``d`` in the rig frame turned to camera axes
  (``ray_axes``), plus the camera's translation since the current frame
  divided by ``ray_depth``; the bottom rows (the gripper) are black.

Poses of the arms' observed frames in the rig frame (``ArmMount.frame_*``)
let each arm report its EEF in its own base frame. Cameras follow the MuJoCo
convention: a camera looks along its local -z axis, +x right and +y up in the
image, with independent horizontal and vertical fields of view.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from functools import lru_cache
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw

from .kinematics import pose_from_position_quaternion, quaternion_xyzw_to_matrix

__all__ = [
    "ARMS_RENDERER",
    "ArmCamera",
    "ArmMount",
    "ArmsRenderSpec",
    "ArmsTargets",
    "arms_targets",
    "render_arms_control_video",
]

#: Identity of :class:`ArmsRenderSpec` in a sidecar's ``render`` mapping.
ARMS_RENDERER = "gigaworld_fixed_base_arms"
#: Rig parent of a camera that never moves.
RIG = "rig"
#: Rig frame with x forward, y left, z up turned to camera axes (x right, y down, z forward).
FORWARD_LEFT_UP_AXES = ((0.0, -1.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
_AXIS_COLORS = ((255, 0, 0), (0, 255, 0), (0, 0, 255))
_MIN_DEPTH = 0.05
_ARM_CHANNELS = 10


def _vector(name: str, value: Any, size: int) -> tuple[float, ...]:
    result = tuple(float(v) for v in value)
    if len(result) != size or not np.isfinite(result).all():
        raise ValueError(f"{name} must hold {size} finite numbers, got {value!r}")
    return result


def _rotation_wxyz(quaternion: tuple[float, ...]) -> np.ndarray:
    w, x, y, z = quaternion
    return quaternion_xyzw_to_matrix(np.array([x, y, z, w]))


@dataclass(frozen=True)
class ArmMount:
    """One arm: where its observed EEF frame sits in the rig and how it is drawn.

    Attributes:
        name: Arm name, as the chunk-anchor geometry's ``arm_names``.
        frame_position: Origin of the frame the arm's EEF poses are given in,
            in the rig frame, metres.
        frame_quaternion_wxyz: Orientation of that frame in the rig frame.
        disc_rgb: Disc color at full brightness.
        gripper_column: Action column of the arm's gripper command.
        gripper_closed: Gripper command drawn darkest.
        gripper_open: Gripper command drawn brightest.
    """

    name: str
    frame_position: tuple[float, float, float]
    frame_quaternion_wxyz: tuple[float, float, float, float]
    disc_rgb: tuple[int, int, int]
    gripper_column: int
    gripper_closed: float
    gripper_open: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or self.name == RIG:
            raise ValueError(f"arm name must be a non-empty string other than {RIG!r}")
        object.__setattr__(
            self, "frame_position", _vector("frame_position", self.frame_position, 3)
        )
        quaternion = _vector("frame_quaternion_wxyz", self.frame_quaternion_wxyz, 4)
        if not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1e-6):
            raise ValueError("frame_quaternion_wxyz must be a unit quaternion")
        object.__setattr__(self, "frame_quaternion_wxyz", quaternion)
        rgb = tuple(int(v) for v in self.disc_rgb)
        if len(rgb) != 3 or not all(0 <= v <= 255 for v in rgb):
            raise ValueError("disc_rgb must be three values in [0, 255]")
        object.__setattr__(self, "disc_rgb", rgb)
        if isinstance(self.gripper_column, bool) or not isinstance(
            self.gripper_column, int
        ):
            raise ValueError("gripper_column must be an integer")
        closed, opened = float(self.gripper_closed), float(self.gripper_open)
        if not np.isfinite([closed, opened]).all() or closed == opened:
            raise ValueError(
                "gripper_closed and gripper_open must be finite and differ"
            )
        object.__setattr__(self, "gripper_closed", closed)
        object.__setattr__(self, "gripper_open", opened)

    def frame_pose(self) -> np.ndarray:
        """``[4, 4]`` pose of the arm's EEF frame in the rig frame."""
        pose = np.eye(4)
        pose[:3, :3] = _rotation_wxyz(self.frame_quaternion_wxyz)
        pose[:3, 3] = self.frame_position
        return pose

    def openness(self, command: np.ndarray) -> np.ndarray:
        """Gripper commands mapped to ``[0, 1]`` (0 closed, 1 open)."""
        value = (np.asarray(command, dtype=np.float64) - self.gripper_closed) / (
            self.gripper_open - self.gripper_closed
        )
        return np.clip(value, 0.0, 1.0)

    def to_dict(self) -> dict[str, object]:
        """Serializable form for the render specification."""
        return {item.name: _plain(getattr(self, item.name)) for item in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ArmMount:
        """Inverse of :meth:`to_dict`."""
        _exact_keys(cls, data, "arm")
        return cls(**dict(data))


@dataclass(frozen=True)
class ArmCamera:
    """A camera fixed on the rig or on an arm's end effector.

    Attributes:
        name: View name.
        parent: ``"rig"``, or the name of the arm whose EEF frame carries it.
        position: Camera position in the parent frame, metres.
        quaternion_wxyz: Camera orientation in the parent frame.
        fovx_degrees: Horizontal field of view.
        fovy_degrees: Vertical field of view.
    """

    name: str
    parent: str
    position: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]
    fovx_degrees: float
    fovy_degrees: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("camera name must be a non-empty string")
        if not isinstance(self.parent, str) or not self.parent:
            raise ValueError("camera parent must be 'rig' or an arm name")
        object.__setattr__(self, "position", _vector("position", self.position, 3))
        quaternion = _vector("quaternion_wxyz", self.quaternion_wxyz, 4)
        if not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1e-6):
            raise ValueError("quaternion_wxyz must be a unit quaternion")
        object.__setattr__(self, "quaternion_wxyz", quaternion)
        for name in ("fovx_degrees", "fovy_degrees"):
            value = float(getattr(self, name))
            if not 0.0 < value < 180.0:
                raise ValueError(f"{name} must be in (0, 180), got {value}")
            object.__setattr__(self, name, value)

    def local_pose(self) -> np.ndarray:
        """``[4, 4]`` camera pose in its parent frame."""
        pose = np.eye(4)
        pose[:3, :3] = _rotation_wxyz(self.quaternion_wxyz)
        pose[:3, 3] = self.position
        return pose

    def focal_lengths(self, height: int, width: int) -> tuple[float, float]:
        """Focal lengths ``(fx, fy)`` in pixels of a ``height x width`` image."""
        return (
            (width / 2) / np.tan(np.radians(self.fovx_degrees) / 2),
            (height / 2) / np.tan(np.radians(self.fovy_degrees) / 2),
        )

    def to_dict(self) -> dict[str, object]:
        """Serializable form for the render specification."""
        return {item.name: _plain(getattr(self, item.name)) for item in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ArmCamera:
        """Inverse of :meth:`to_dict`."""
        _exact_keys(cls, data, "camera")
        return cls(**dict(data))


def _plain(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _exact_keys(cls: type, data: dict[str, object], label: str) -> None:
    names = {item.name for item in fields(cls)}
    if not isinstance(data, dict) or set(data) != names:
        keys = set(data) if isinstance(data, dict) else set()
        raise ValueError(
            f"{label} keys differ: missing {sorted(names - keys)}, unknown {sorted(keys - names)}"
        )


@dataclass(frozen=True)
class ArmsRenderSpec:
    """Everything that determines a fixed-base arms control video; stored in the sidecar.

    Attributes:
        renderer: :data:`ARMS_RENDERER`; names this renderer in a sidecar.
        height: Rows of every view in pixels.
        width: Columns of every view in pixels.
        cameras: Cameras in view order.
        arms: Arms in the chunk-anchor geometry's ``arm_names`` order.
        ray_axes: ``3x3`` rotation from the rig frame to the ray map's camera
            axes (x right, y down, z forward); rows are the axes.
        disc_radius: Marker disc radius, metres.
        dot_radius: White center dot radius, metres.
        axis_length: Drawn length of each grip axis, metres.
        axis_width: Axis line width in pixels.
        disc_open_level: Disc brightness of an open gripper command.
        disc_closed_level: Disc brightness of a closed one.
        ray_depth: Distance converting arm-camera translation into ray-map units.
        ray_mask_fraction: Fraction of arm-camera rows at the bottom painted black.
        supersample: Marker supersampling factor.
    """

    height: int
    width: int
    cameras: tuple[ArmCamera, ...]
    arms: tuple[ArmMount, ...]
    renderer: str = ARMS_RENDERER
    ray_axes: tuple[tuple[float, float, float], ...] = FORWARD_LEFT_UP_AXES
    disc_radius: float = 0.115
    dot_radius: float = 0.021
    axis_length: float = 0.15
    axis_width: int = 2
    disc_open_level: float = 0.557
    disc_closed_level: float = 0.145
    ray_depth: float = 0.5
    ray_mask_fraction: float = 0.2
    supersample: int = 2
    _arm_index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.renderer != ARMS_RENDERER:
            raise ValueError(
                f"renderer must be {ARMS_RENDERER!r}, got {self.renderer!r}"
            )
        for name in ("height", "width", "axis_width", "supersample"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        object.__setattr__(self, "cameras", tuple(self.cameras))
        object.__setattr__(self, "arms", tuple(self.arms))
        if not self.arms or not self.cameras:
            raise ValueError("an arms renderer needs at least one arm and one camera")
        arm_names = [arm.name for arm in self.arms]
        camera_names = [camera.name for camera in self.cameras]
        if len(set(arm_names)) != len(arm_names) or len(set(camera_names)) != len(
            camera_names
        ):
            raise ValueError("arm and camera names must be unique")
        index = {name: position for position, name in enumerate(arm_names)}
        for camera in self.cameras:
            if camera.parent != RIG and camera.parent not in index:
                raise ValueError(
                    f"camera {camera.name!r} hangs on unknown parent {camera.parent!r}"
                )
        object.__setattr__(self, "_arm_index", index)
        axes = np.asarray(self.ray_axes, dtype=np.float64)
        if axes.shape != (3, 3) or not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6):
            raise ValueError("ray_axes must be a 3x3 rotation")
        if not np.isclose(np.linalg.det(axes), 1.0, atol=1e-6):
            raise ValueError("ray_axes must be a proper rotation")
        object.__setattr__(
            self, "ray_axes", tuple(tuple(float(v) for v in row) for row in axes)
        )
        for name in (
            "disc_radius",
            "dot_radius",
            "axis_length",
            "disc_open_level",
            "disc_closed_level",
            "ray_depth",
            "ray_mask_fraction",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        if self.ray_mask_fraction >= 1 or self.ray_depth == 0:
            raise ValueError("ray_mask_fraction must be below 1 and ray_depth positive")

    @property
    def view_size(self) -> tuple[int, int]:
        """``(height, width)`` of every view."""
        return self.height, self.width

    @property
    def reference_dim(self) -> int:
        """Width of the reference: ``[x, y, z, qx, qy, qz, qw]`` per arm."""
        return 7 * len(self.arms)

    def validate_embodiment(self, embodiment: Any) -> None:
        """Check the renderer against a Saros embodiment.

        Raises:
            ValueError: The embodiment has no chunk-anchor geometry of these
                arms, or its action rows lack an arm block or gripper column.
        """
        anchor = embodiment.chunk_anchor
        if anchor is None:
            raise ValueError(
                f"embodiment {embodiment.name!r} must have chunk-anchored EEF actions "
                "for the arms control renderer"
            )
        names = list(anchor.arm_names)
        if names != [arm.name for arm in self.arms]:
            raise ValueError(
                f"embodiment {embodiment.name!r} anchors arms {names}, the renderer "
                f"draws {[arm.name for arm in self.arms]}"
            )
        width = embodiment.action.dim
        if width < _ARM_CHANNELS * len(self.arms):
            raise ValueError(
                f"embodiment {embodiment.name!r} actions lack an arm block"
            )
        poses = {
            _ARM_CHANNELS * position + channel
            for position in range(len(self.arms))
            for channel in range(9)
        }
        for arm in self.arms:
            if not 0 <= arm.gripper_column < width or arm.gripper_column in poses:
                raise ValueError(
                    f"arm {arm.name!r} gripper column {arm.gripper_column} is outside "
                    f"the {width} action columns or inside a pose block"
                )

    def render(
        self, state: np.ndarray, actions: np.ndarray, reference: Optional[np.ndarray]
    ) -> np.ndarray:
        """The chunk's control video (the native state is not drawn)."""
        del state
        if reference is None:
            raise ValueError("the arms control renderer needs the reference EEF poses")
        return render_arms_control_video(self, reference, actions)

    def warmup_inputs(
        self, prediction_frames: int, action_dim: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Schema-valid action rows (identity targets) and reference (identity poses)."""
        actions = np.zeros((prediction_frames, action_dim))
        for position in range(len(self.arms)):
            actions[:, _ARM_CHANNELS * position + 3] = 1.0
            actions[:, _ARM_CHANNELS * position + 7] = 1.0
        reference = np.zeros(self.reference_dim)
        reference[6::7] = 1.0
        return actions, reference

    def to_dict(self) -> dict[str, object]:
        """Serializable form for the sidecar."""
        data: dict[str, object] = {}
        for item in fields(self):
            if not item.init:
                continue
            value = getattr(self, item.name)
            if item.name in ("cameras", "arms"):
                value = [entry.to_dict() for entry in value]
            data[item.name] = _plain(value)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ArmsRenderSpec:
        """Inverse of :meth:`to_dict`; unknown or missing keys are errors."""
        names = {item.name for item in fields(cls) if item.init}
        if set(data) != names:
            raise ValueError(
                f"Arms render spec keys differ: missing {sorted(names - set(data))}, "
                f"unknown {sorted(set(data) - names)}"
            )
        values = dict(data)
        values["cameras"] = tuple(ArmCamera.from_dict(item) for item in data["cameras"])
        values["arms"] = tuple(ArmMount.from_dict(item) for item in data["arms"])
        values["ray_axes"] = tuple(tuple(row) for row in data["ray_axes"])
        return cls(**values)


@dataclass(frozen=True)
class ArmsTargets:
    """Target EEF poses of a chunk, the current frame first.

    Attributes:
        eef_rig: ``[A, N + 1, 4, 4]`` EEF poses in the rig frame.
        openness: ``[A, N + 1]`` gripper commands mapped to ``[0, 1]``.
    """

    eef_rig: np.ndarray
    openness: np.ndarray


def arms_targets(
    spec: ArmsRenderSpec, reference: np.ndarray, actions: np.ndarray
) -> ArmsTargets:
    """Target trajectory of a chunk: ``reference @ decode(row)`` for every arm and row.

    The current frame is the reference pose and shows the first row's gripper
    command, so the disc keeps its brightness while the command holds.

    Args:
        spec: Render specification.
        reference: ``[7 * A]`` observed EEF poses at the current frame,
            ``[x, y, z, qx, qy, qz, qw]`` per arm in each arm's frame.
        actions: ``[N, D]`` unnormalized chunk-anchored action rows, ``N >= 1``.
    """
    from rehearsal.world_models.saros.core.data.chunk_anchor_geometry import (
        decode_delta_eef_actions,
    )

    arms = len(spec.arms)
    reference = np.asarray(reference, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.float64)
    if reference.shape != (spec.reference_dim,) or not np.isfinite(reference).all():
        raise ValueError(f"reference must be {spec.reference_dim} finite values")
    if actions.ndim != 2 or len(actions) < 1:
        raise ValueError("actions must be [N >= 1, D]")
    anchors = pose_from_position_quaternion(reference.reshape(arms, 7))
    local = decode_delta_eef_actions(actions, arm_count=arms)  # [N, A, 4, 4]
    targets = np.concatenate([anchors[None], anchors[None] @ local])  # [N + 1, A, 4, 4]
    frames = np.stack([arm.frame_pose() for arm in spec.arms])
    eef_rig = np.swapaxes(frames[None] @ targets, 0, 1)
    commands = actions[:, [arm.gripper_column for arm in spec.arms]]  # [N, A]
    commands = np.concatenate([commands[:1], commands])
    openness = np.stack(
        [arm.openness(commands[:, i]) for i, arm in enumerate(spec.arms)]
    )
    return ArmsTargets(eef_rig=eef_rig, openness=openness)


@lru_cache(maxsize=16)
def _pixel_rays(height: int, width: int, fx: float, fy: float) -> np.ndarray:
    """Camera-frame ray directions with unit depth, ``[height, width, 3]`` (MuJoCo axes)."""
    x = (np.arange(width) + 0.5 - width / 2) / fx
    y = -(np.arange(height) + 0.5 - height / 2) / fy
    rays = np.stack(
        [
            np.broadcast_to(x[None, :], (height, width)),
            np.broadcast_to(y[:, None], (height, width)),
            -np.ones((height, width)),
        ],
        axis=-1,
    )
    rays.setflags(write=False)
    return rays


def _project(
    points: np.ndarray, fx: float, fy: float, height: int, width: int
) -> tuple[np.ndarray, np.ndarray]:
    depth = -points[..., 2]
    safe = np.where(depth > _MIN_DEPTH, depth, np.inf)
    u = width / 2 + fx * points[..., 0] / safe
    v = height / 2 - fy * points[..., 1] / safe
    return np.stack([u, v], axis=-1), depth


def _draw_markers(
    spec: ArmsRenderSpec,
    camera: ArmCamera,
    pose: np.ndarray,
    eef_rig: np.ndarray,
    openness: np.ndarray,
) -> np.ndarray:
    """A rig view: one disc, axes and dot per arm on black, nearer arms on top."""
    height, width, scale = spec.height, spec.width, spec.supersample
    fx, fy = camera.focal_lengths(height, width)
    to_camera = np.linalg.inv(pose)
    overlay = Image.new("RGBA", (width * scale, height * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    centers = [(to_camera @ eef_rig[arm])[:3, 3] for arm in range(len(spec.arms))]
    order = sorted(range(len(spec.arms)), key=lambda arm: centers[arm][2])  # far first
    for arm in order:
        uv, depth = _project(centers[arm][None], fx, fy, height, width)
        if not depth[0] > _MIN_DEPTH:
            continue
        mount = spec.arms[arm]
        level = spec.disc_closed_level + openness[arm] * (
            spec.disc_open_level - spec.disc_closed_level
        )
        color = tuple(int(round(c * level)) for c in mount.disc_rgb) + (255,)
        cx, cy = uv[0] * scale
        rx = fx * spec.disc_radius / depth[0] * scale
        ry = fy * spec.disc_radius / depth[0] * scale
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=color)
        for axis in range(3):
            tip = to_camera @ (
                eef_rig[arm] @ np.r_[np.eye(3)[axis] * spec.axis_length, 1.0]
            )
            tip_uv, tip_depth = _project(tip[None, :3], fx, fy, height, width)
            if tip_depth[0] > _MIN_DEPTH:
                tx, ty = tip_uv[0] * scale
                draw.line(
                    [(cx, cy), (tx, ty)],
                    fill=_AXIS_COLORS[axis] + (255,),
                    width=spec.axis_width * scale,
                )
        dx = fx * spec.dot_radius / depth[0] * scale
        dy = fy * spec.dot_radius / depth[0] * scale
        draw.ellipse([cx - dx, cy - dy, cx + dx, cy + dy], fill=(255, 255, 255, 255))
    if scale > 1:
        overlay = (
            overlay.convert("RGBa").resize((width, height), Image.BOX).convert("RGBA")
        )
    base = Image.new("RGBA", (width, height), (0, 0, 0, 255))
    return np.asarray(Image.alpha_composite(base, overlay).convert("RGB"))


def _ray_map(
    spec: ArmsRenderSpec, camera: ArmCamera, pose: np.ndarray, anchor: np.ndarray
) -> np.ndarray:
    """An arm view: unit ray directions in ``ray_axes`` plus translation since the anchor."""
    height, width = spec.height, spec.width
    rays = _pixel_rays(height, width, *camera.focal_lengths(height, width))
    directions = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    axes = np.asarray(spec.ray_axes)
    encoded = directions @ (axes @ pose[:3, :3]).T + axes @ (
        pose[:3, 3] - anchor[:3, 3]
    ) / (spec.ray_depth)
    image = np.round(np.clip((encoded + 1.0) / 2.0, 0.0, 1.0) * 255).astype(np.uint8)
    masked = int(round(height * spec.ray_mask_fraction))
    if masked:
        image[height - masked :] = 0
    return image


def render_arms_control_video(
    spec: ArmsRenderSpec, reference: np.ndarray, actions: np.ndarray
) -> np.ndarray:
    """Render a chunk's control video.

    Args:
        spec: Render specification.
        reference: ``[7 * A]`` observed EEF poses at the current frame.
        actions: ``[N, D]`` unnormalized chunk-anchored action rows after it.

    Returns:
        ``[V, N + 1, height, width, 3]`` uint8 frames in ``spec.cameras`` order.
    """
    targets = arms_targets(spec, reference, actions)
    frames = targets.eef_rig.shape[1]
    video = np.zeros(
        (len(spec.cameras), frames, spec.height, spec.width, 3), dtype=np.uint8
    )
    for view, camera in enumerate(spec.cameras):
        local = camera.local_pose()
        if camera.parent == RIG:
            for frame in range(frames):
                video[view, frame] = _draw_markers(
                    spec,
                    camera,
                    local,
                    targets.eef_rig[:, frame],
                    targets.openness[:, frame],
                )
            continue
        arm = spec._arm_index[camera.parent]
        poses = targets.eef_rig[arm] @ local
        for frame in range(frames):
            video[view, frame] = _ray_map(spec, camera, poses[frame], poses[0])
    return video
