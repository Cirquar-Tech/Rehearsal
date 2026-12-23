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

"""Rotation conversions used by field encodings (lazy Torch).

Rotation fields are encoded as the first two columns of their rotation matrix
(6D rotation). Quaternions use xyzw order unless a field says otherwise.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def rotation_matrix(v: "torch.Tensor", encoding: str) -> "torch.Tensor":
    """Convert rotations ``[..., D]`` to rotation matrices ``[..., 3, 3]``.

    Args:
        v: Rotation vectors (``rotvec``, radians), extrinsic XYZ Euler angles
            (``euler_xyz``, radians), or quaternions (``quaternion_xyzw`` or
            ``quaternion_wxyz``; normalized here).
        encoding: One of the encodings above.

    Raises:
        ValueError: A quaternion is (near) zero.
    """
    import torch

    if encoding == "rotvec":
        angle = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        q = torch.cat(
            (v * (0.5 * torch.sinc(angle / (2 * math.pi))), torch.cos(angle / 2)), -1
        )
    elif encoding == "euler_xyz":
        x, y, z = (v / 2).unbind(-1)
        cx, cy, cz, sx, sy, sz = x.cos(), y.cos(), z.cos(), x.sin(), y.sin(), z.sin()
        q = torch.stack(
            (
                sx * cy * cz - cx * sy * sz,
                cx * sy * cz + sx * cy * sz,
                cx * cy * sz - sx * sy * cz,
                cx * cy * cz + sx * sy * sz,
            ),
            -1,
        )
    else:
        q = v if encoding == "quaternion_xyzw" else v[..., (1, 2, 3, 0)]
        norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
        if bool((norm < 1e-8).any()):
            raise ValueError("valid state quaternion must be nonzero")
        q = q / norm
    x, y, z, w = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(*v.shape[:-1], 3, 3)


def rot6d_matrix(v: "torch.Tensor") -> "torch.Tensor":
    """Convert 6D rotations ``[..., 6]`` (two matrix columns) to matrices ``[..., 3, 3]``.

    The columns are Gram-Schmidt orthonormalized; degenerate columns fall back
    to a fixed orthogonal axis instead of producing NaNs.
    """
    import torch
    import torch.nn.functional as F

    a, b = v[..., :3], v[..., 3:]
    fallback = torch.zeros_like(a)
    fallback[..., 0] = 1
    a = torch.where(
        torch.linalg.vector_norm(a, dim=-1, keepdim=True) > 1e-7,
        F.normalize(a, dim=-1),
        fallback,
    )
    b = b - (a * b).sum(-1, keepdim=True) * a
    axis = F.one_hot(a.abs().argmin(-1), 3).to(a.dtype)
    fallback = F.normalize(axis - (axis * a).sum(-1, keepdim=True) * a, dim=-1)
    b = torch.where(
        torch.linalg.vector_norm(b, dim=-1, keepdim=True) > 1e-7,
        F.normalize(b, dim=-1),
        fallback,
    )
    return torch.stack((a, b, torch.linalg.cross(a, b, dim=-1)), -1)


def matrix_quaternion(m: "torch.Tensor") -> "torch.Tensor":
    """Convert rotation matrices ``[..., 3, 3]`` to unit quaternions ``[..., 4]`` (xyzw, w >= 0)."""
    import torch

    m00, m01, m02 = m[..., 0, :].unbind(-1)
    m10, m11, m12 = m[..., 1, :].unbind(-1)
    m20, m21, m22 = m[..., 2, :].unbind(-1)
    square = torch.stack(
        (
            1 + m00 + m11 + m22,
            1 + m00 - m11 - m22,
            1 - m00 + m11 - m22,
            1 - m00 - m11 + m22,
        ),
        -1,
    ).clamp_min(0)
    scale = square.sqrt()
    candidates = torch.stack(
        (
            torch.stack((square[..., 0], m21 - m12, m02 - m20, m10 - m01), -1),
            torch.stack((m21 - m12, square[..., 1], m10 + m01, m02 + m20), -1),
            torch.stack((m02 - m20, m10 + m01, square[..., 2], m12 + m21), -1),
            torch.stack((m10 - m01, m20 + m02, m21 + m12, square[..., 3]), -1),
        ),
        -2,
    )
    candidates = candidates / (2 * scale.clamp_min(0.1)[..., :, None])
    index = scale.argmax(-1)[..., None, None].expand(*scale.shape[:-1], 1, 4)
    q = candidates.gather(-2, index).squeeze(-2)
    q = torch.where(q[..., :1] < 0, -q, q)
    return q[..., (1, 2, 3, 0)]
