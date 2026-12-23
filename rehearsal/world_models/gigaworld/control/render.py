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

"""Render a chunk's OSC inputs as a GigaWorld-style control video.

The control video has one frame per video frame of the chunk: the current
frame followed by one frame after each OSC row. Every view is drawn from the
camera pose the target trajectory implies for that frame
(``rehearsal.world_models.gigaworld.control.kinematics``):

* Agentviews follow GigaWorld's head view: at the target grip site, a disc
  whose brightness is the gripper command (bright open, dark closed), the
  grip frame's axes (x red, y green, z blue) and a white center dot, all with a
  fixed metric size under perspective. GigaWorld's head camera never moves; here
  the base can, so the background shows the camera's ego-motion relative to the
  current frame as optical-flow colors (hue direction, log-magnitude
  brightness). It is black while the base stands still, as in GigaWorld.
* The wrist view follows GigaWorld's wrist ray map, ``(d + 1) / 2`` of each
  pixel's unit ray direction ``d`` in a fixed reference frame, with the bottom
  rows (the gripper) black. The reference is the current base frame turned to
  camera axes (x right, y down, z forward). To also show translation, the map
  encodes the ray's point at ``ray_depth`` relative to the current wrist camera,
  ``d + offset / ray_depth``; without translation it is GigaWorld's map.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import lru_cache
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw

from .cameras import ROBOCASA_CAMERAS, CameraMount, camera_world_poses, focal_length
from .kinematics import (
    ControlGains,
    arm_target_poses,
    base_target_poses,
    pose_from_position_quaternion,
)

__all__ = [
    "ROBOCASA_OSC12_GAINS",
    "RenderSpec",
    "TargetTrajectory",
    "ego_motion_flow",
    "render_control_video",
    "target_trajectory",
]

#: PandaOmron response to OSC12 inputs, fitted on 20-step windows of
#: RoboCasa expert and rollout trajectories.
ROBOCASA_OSC12_GAINS = ControlGains(
    arm_position=0.251,
    arm_rotation=0.2205,
    base_xy=((0.0274, -0.0003), (-0.0004, 0.0287)),
    base_yaw=0.0573,
)

# Base frame (x forward, y left, z up) to camera axes (x right, y down, z forward).
_BASE_TO_CAMERA_AXES = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
_AXIS_COLORS = ((255, 0, 0), (0, 255, 0), (0, 0, 255))
_MIN_DEPTH = 0.05


@dataclass(frozen=True)
class RenderSpec:
    """Everything that determines a control video; stored in the sidecar.

    Attributes:
        version: Renderer identity; change it with any drawing change.
        size: Side of each square view in pixels.
        cameras: Mounts in view order; agentviews have the ``base`` parent.
        gains: Robot response turning OSC inputs into target trajectories.
        disc_radius: Marker disc radius, metres.
        dot_radius: White center dot radius, metres.
        axis_length: Drawn length of each grip axis, metres.
        axis_width: Axis line width in pixels.
        disc_rgb: Disc color at full brightness (GigaWorld's right-arm orange).
        disc_open_level: Disc brightness while the gripper command is open.
        disc_closed_level: Disc brightness while it is closed.
        flow_depth: Depth at which pixels are moved to draw ego-motion, metres.
        flow_saturation: Flow magnitude in pixels drawn at full brightness.
        flow_value_max: Brightness of saturated flow.
        ray_depth: Distance converting wrist translation into ray-map units.
        ray_mask_fraction: Fraction of wrist rows at the bottom painted black.
        supersample: Marker supersampling factor.
    """

    version: str = "gigaworld_robocasa_control_v1"
    size: int = 256
    cameras: tuple[CameraMount, ...] = ROBOCASA_CAMERAS
    gains: ControlGains = ROBOCASA_OSC12_GAINS
    disc_radius: float = 0.115
    dot_radius: float = 0.021
    axis_length: float = 0.15
    axis_width: int = 2
    disc_rgb: tuple[int, int, int] = (255, 125, 0)
    disc_open_level: float = 0.557
    disc_closed_level: float = 0.145
    flow_depth: float = 1.5
    flow_saturation: float = 64.0
    flow_value_max: float = 0.6
    ray_depth: float = 0.5
    ray_mask_fraction: float = 0.2
    supersample: int = 2

    @property
    def view_size(self) -> tuple[int, int]:
        """``(height, width)`` of every view."""
        return self.size, self.size

    @property
    def reference_dim(self) -> int:
        """The renderer reads no reference pose."""
        return 0

    def validate_embodiment(self, embodiment: Any) -> None:
        """Check that the embodiment has osc12 actions and native16 state.

        Raises:
            ValueError: It has other widths.
        """
        if (
            embodiment.state is None
            or embodiment.state.dim != 16
            or embodiment.action.dim != 12
        ):
            raise ValueError(
                f"embodiment {embodiment.name!r} must have osc12 actions and native16 state "
                "for the RoboCasa control renderer"
            )

    def render(
        self, state: np.ndarray, actions: np.ndarray, reference: Optional[np.ndarray]
    ) -> np.ndarray:
        """The chunk's control video (:func:`render_control_video`)."""
        if reference is not None:
            raise ValueError("the RoboCasa control renderer reads no reference pose")
        return render_control_video(self, state, actions)

    def warmup_inputs(
        self, prediction_frames: int, action_dim: int
    ) -> tuple[np.ndarray, None]:
        """Schema-valid OSC rows (no motion) and no reference."""
        return np.zeros((prediction_frames, action_dim)), None

    def to_dict(self) -> dict[str, object]:
        """Serializable form for the sidecar."""
        data: dict[str, object] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "cameras":
                value = [camera.to_dict() for camera in value]
            elif item.name == "gains":
                value = value.to_dict()
            elif isinstance(value, tuple):
                value = list(value)
            data[item.name] = value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> RenderSpec:
        """Inverse of :meth:`to_dict`; unknown or missing keys are errors."""
        names = {item.name for item in fields(cls)}
        if set(data) != names:
            raise ValueError(
                f"Render spec keys differ: missing {sorted(names - set(data))}, "
                f"unknown {sorted(set(data) - names)}"
            )
        values = dict(data)
        values["cameras"] = tuple(
            CameraMount.from_dict(item) for item in data["cameras"]
        )
        values["gains"] = ControlGains.from_dict(data["gains"])
        values["disc_rgb"] = tuple(int(v) for v in data["disc_rgb"])
        return cls(**values)


@dataclass(frozen=True)
class TargetTrajectory:
    """Target poses of a chunk, the current frame first.

    Attributes:
        base_world: ``[N + 1, 4, 4]`` base poses in the world.
        eef_base: ``[N + 1, 4, 4]`` grip-site poses in the base frame.
        gripper_closed: ``[N + 1]`` gripper command per frame.
    """

    base_world: np.ndarray
    eef_base: np.ndarray
    gripper_closed: np.ndarray


def target_trajectory(
    spec: RenderSpec, state: np.ndarray, osc: np.ndarray
) -> TargetTrajectory:
    """Target trajectory of a chunk.

    The current frame shows the first input's gripper command, so the disc
    keeps its brightness while the command holds.

    Args:
        spec: Render specification (its gains).
        state: Native16 state of the current frame.
        osc: ``[N, 12]`` OSC inputs after the current frame, ``N >= 1``.

    Returns:
        The current pose followed by one target pose per input row.
    """
    state = np.asarray(state, dtype=np.float64)
    osc = np.asarray(osc, dtype=np.float64)
    if state.shape != (16,) or osc.ndim != 2 or len(osc) < 1:
        raise ValueError("Expected a native16 state and [N >= 1, 12] OSC inputs")
    eef = pose_from_position_quaternion(state[0:7])
    base = pose_from_position_quaternion(state[7:14])
    arm = arm_target_poses(eef, osc, spec.gains)
    moved = base_target_poses(base, osc, spec.gains)
    closed = np.r_[osc[:1, 6] > 0, osc[:, 6] > 0]
    return TargetTrajectory(
        base_world=np.concatenate([base[None], moved]),
        eef_base=np.concatenate([eef[None], arm]),
        gripper_closed=closed,
    )


@lru_cache(maxsize=8)
def _pixel_rays(size: int, fovy_degrees: float) -> np.ndarray:
    """Camera-frame ray directions with unit depth, ``[size, size, 3]`` (MuJoCo axes)."""
    f = focal_length(fovy_degrees, size)
    centers = np.arange(size) + 0.5 - size / 2
    x = np.broadcast_to(centers[None, :] / f, (size, size))
    y = np.broadcast_to(-centers[:, None] / f, (size, size))
    rays = np.stack([x, y, -np.ones((size, size))], axis=-1)
    rays.setflags(write=False)
    return rays


def _project(
    points_camera: np.ndarray, f: float, size: int
) -> tuple[np.ndarray, np.ndarray]:
    depth = -points_camera[..., 2]
    safe = np.where(depth > _MIN_DEPTH, depth, np.inf)
    u = size / 2 + f * points_camera[..., 0] / safe
    v = size / 2 - f * points_camera[..., 1] / safe
    return np.stack([u, v], axis=-1), depth


def _hsv_to_rgb(hue: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Fully saturated HSV to RGB in ``[0, 1]``."""
    h6 = (hue % 1.0) * 6.0
    sector = np.floor(h6).astype(int) % 6
    frac = h6 - np.floor(h6)
    one, rise, fall, zero = (
        value,
        value * frac,
        value * (1 - frac),
        np.zeros_like(value),
    )
    table = [
        (one, rise, zero),
        (fall, one, zero),
        (zero, one, rise),
        (zero, fall, one),
        (rise, zero, one),
        (one, zero, fall),
    ]
    rgb = np.zeros(hue.shape + (3,))
    for index, (r, g, b) in enumerate(table):
        mask = sector == index
        rgb[mask] = np.stack([r[mask], g[mask], b[mask]], axis=-1)
    return rgb


def ego_motion_flow(
    camera: np.ndarray,
    anchor_camera: np.ndarray,
    fovy_degrees: float,
    size: int,
    depth: float,
) -> np.ndarray:
    """Image motion of a camera relative to the anchor camera, ``[size, size, 2]`` pixels.

    Each pixel of ``camera`` is taken at ``depth`` along its viewing axis and
    projected into ``anchor_camera``; the flow is the pixel minus that
    projection, i.e. how the point moved from the anchor image to this one.
    Points behind the anchor camera get infinite flow.

    Args:
        camera: ``[4, 4]`` camera pose in the world.
        anchor_camera: ``[4, 4]`` pose of the same camera at the current frame.
        fovy_degrees: Vertical field of view.
        size: Image side in pixels.
        depth: Depth of the moved points, metres.
    """
    f = focal_length(fovy_degrees, size)
    points = _pixel_rays(size, fovy_degrees) * depth
    relative = np.linalg.inv(anchor_camera) @ camera
    in_anchor = points @ relative[:3, :3].T + relative[:3, 3]
    uv_anchor, anchor_depth = _project(in_anchor, f, size)
    centers = np.arange(size) + 0.5
    uv = np.stack(np.meshgrid(centers, centers, indexing="xy"), axis=-1)
    flow = uv - uv_anchor
    return np.where((anchor_depth > _MIN_DEPTH)[..., None], flow, np.inf)


def _ego_motion_background(
    spec: RenderSpec, camera: np.ndarray, anchor_camera: np.ndarray, fovy: float
) -> np.ndarray:
    size = spec.size
    if np.allclose(camera, anchor_camera, rtol=0.0, atol=1e-12):
        return np.zeros((size, size, 3), dtype=np.uint8)
    flow = ego_motion_flow(camera, anchor_camera, fovy, size, spec.flow_depth)
    finite = np.isfinite(flow).all(axis=-1)
    magnitude = np.where(
        finite, np.linalg.norm(np.where(finite[..., None], flow, 0.0), axis=-1), np.inf
    )
    hue = np.where(
        finite, np.arctan2(flow[..., 1], flow[..., 0]) / (2 * np.pi) % 1.0, 0.0
    )
    value = np.clip(np.log1p(magnitude) / np.log1p(spec.flow_saturation), 0.0, 1.0)
    rgb = _hsv_to_rgb(hue, value * spec.flow_value_max)
    return np.round(rgb * 255).astype(np.uint8)


def _draw_marker(
    spec: RenderSpec,
    background: np.ndarray,
    camera: np.ndarray,
    eef_world: np.ndarray,
    fovy: float,
    closed: bool,
) -> np.ndarray:
    size, scale = spec.size, spec.supersample
    f = focal_length(fovy, size)
    to_camera = np.linalg.inv(camera)
    center = to_camera @ eef_world[:, 3]
    (uv,), (depth,) = (x[None] for x in _project(center[None, :3], f, size))
    uv, depth = uv[0], depth[0]
    if not depth > _MIN_DEPTH:
        return background
    overlay = Image.new("RGBA", (size * scale, size * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    level = spec.disc_closed_level if closed else spec.disc_open_level
    color = tuple(int(round(c * level)) for c in spec.disc_rgb) + (255,)
    cx, cy = uv * scale
    radius = f * spec.disc_radius / depth * scale
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=color)
    for axis in range(3):
        tip = to_camera @ (eef_world @ np.r_[np.eye(3)[axis] * spec.axis_length, 1.0])
        tip_uv, tip_depth = _project(tip[None, :3], f, size)
        if tip_depth[0] > _MIN_DEPTH:
            tx, ty = tip_uv[0] * scale
            draw.line(
                [(cx, cy), (tx, ty)],
                fill=_AXIS_COLORS[axis] + (255,),
                width=spec.axis_width * scale,
            )
    dot = f * spec.dot_radius / depth * scale
    draw.ellipse([cx - dot, cy - dot, cx + dot, cy + dot], fill=(255, 255, 255, 255))
    if scale > 1:
        overlay = (
            overlay.convert("RGBa").resize((size, size), Image.BOX).convert("RGBA")
        )
    base = Image.fromarray(background).convert("RGBA")
    return np.asarray(Image.alpha_composite(base, overlay).convert("RGB"))


def _ray_map(
    spec: RenderSpec,
    camera: np.ndarray,
    anchor_camera: np.ndarray,
    anchor_base: np.ndarray,
) -> np.ndarray:
    size = spec.size
    mount = next(c for c in spec.cameras if c.parent == "hand")
    rays = _pixel_rays(size, mount.fovy_degrees)
    directions = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    to_reference = _BASE_TO_CAMERA_AXES @ anchor_base[:3, :3].T
    world = directions @ camera[:3, :3].T
    offset = to_reference @ (camera[:3, 3] - anchor_camera[:3, 3]) / spec.ray_depth
    encoded = world @ to_reference.T + offset
    rgb = np.clip((encoded + 1.0) / 2.0, 0.0, 1.0)
    image = np.round(rgb * 255).astype(np.uint8)
    masked = int(round(size * spec.ray_mask_fraction))
    if masked:
        image[size - masked :] = 0
    return image


def render_control_video(
    spec: RenderSpec, state: np.ndarray, osc: np.ndarray
) -> np.ndarray:
    """Render a chunk's control video.

    Args:
        spec: Render specification.
        state: Native16 state of the current frame.
        osc: ``[N, 12]`` OSC inputs after the current frame.

    Returns:
        ``[V, N + 1, size, size, 3]`` uint8 frames in ``spec.cameras`` order.
    """
    trajectory = target_trajectory(spec, state, osc)
    frames = len(trajectory.base_world)
    eef_world = trajectory.base_world @ trajectory.eef_base
    video = np.zeros(
        (len(spec.cameras), frames, spec.size, spec.size, 3), dtype=np.uint8
    )
    for view, mount in enumerate(spec.cameras):
        cameras = camera_world_poses(mount, trajectory.base_world, trajectory.eef_base)
        for frame in range(frames):
            if mount.parent == "base":
                background = _ego_motion_background(
                    spec, cameras[frame], cameras[0], mount.fovy_degrees
                )
                video[view, frame] = _draw_marker(
                    spec,
                    background,
                    cameras[frame],
                    eef_world[frame],
                    mount.fovy_degrees,
                    bool(trajectory.gripper_closed[frame]),
                )
            else:
                video[view, frame] = _ray_map(
                    spec, cameras[frame], cameras[0], trajectory.base_world[0]
                )
    return video
