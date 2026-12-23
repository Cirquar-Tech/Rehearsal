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

"""CPU ARX-X5 FK and branch-seeded, bounded IK in the robot environment frame."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from rehearsal.embodiments.aloha_realworld.kinematics import AlohaForwardKinematics


class RoboDojoKinematics:
    """Use the configured base transforms; never replace observed poses with commands."""

    def __init__(self, geometry: dict) -> None:
        self.fk = AlohaForwardKinematics(geometry["urdf_path"])
        self.bases = np.asarray(
            [geometry["base_transforms"][a] for a in ("left", "right")]
        )
        root = ET.fromstring(Path(geometry["urdf_path"]).read_bytes())
        limits = {j.attrib["name"]: j.find("limit") for j in root.findall("joint")}
        self.lower = np.array(
            [float(limits[n].attrib["lower"]) for n in self.fk.joints]
        )
        self.upper = np.array(
            [float(limits[n].attrib["upper"]) for n in self.fk.joints]
        )

    def _arm_pose(self, joints: np.ndarray, arm: int) -> np.ndarray:
        pose = self.bases[arm].copy()
        index = 0
        for _, kind, origin, axis in self.fk.chain:
            pose = pose @ origin
            if kind != "fixed":
                rot = np.eye(4)
                rot[:3, :3] = Rotation.from_rotvec(axis * joints[index]).as_matrix()
                pose = pose @ rot
                index += 1
        return pose

    def forward(self, qpos: np.ndarray) -> np.ndarray:
        qpos = np.asarray(qpos, dtype=np.float64)
        if qpos.shape[-1:] != (14,) or not np.isfinite(qpos).all():
            raise ValueError("RoboDojo FK requires finite joint14.")
        output = np.empty((*qpos.shape[:-1], 16), dtype=np.float32)
        for row, out in zip(qpos.reshape(-1, 14), output.reshape(-1, 16), strict=True):
            for arm, start in enumerate((0, 7)):
                pose = self._arm_pose(row[start : start + 6], arm)
                off = arm * 8
                out[off : off + 3] = pose[:3, 3]
                out[off + 3 : off + 7] = Rotation.from_matrix(pose[:3, :3]).as_quat()[
                    [3, 0, 1, 2]
                ]
                out[off + 7] = row[start + 6]
        return output

    def targets(self, actions: torch.Tensor) -> torch.Tensor:
        """Convert joint14 policy targets to CPU float32 world EEF16 rows."""
        joints = torch.as_tensor(actions).detach().cpu().float().numpy()
        return torch.from_numpy(self.forward(joints))

    def inverse(
        self,
        native: np.ndarray,
        seed: np.ndarray,
        *,
        position_tolerance: float,
        rotation_tolerance: float,
        max_joint_step: float,
        max_nfev: int,
        max_restarts: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Recover each arm near its previous observation; reject unrepresentable poses.

        Residuals are meters/radians per arm. Grippers are passed through in the
        checkpoint's 0..1 convention, without hidden clipping. Native EEF state
        remains separate, including when IK accepts a small residual.

        Raises:
            ValueError: An arm's best solution is outside the tolerances (with
                :meth:`solve`'s diagnostics), or the prediction is malformed.
        """
        joints, residuals, failure = self.solve(
            native,
            seed,
            position_tolerance=position_tolerance,
            rotation_tolerance=rotation_tolerance,
            max_joint_step=max_joint_step,
            max_nfev=max_nfev,
            max_restarts=max_restarts,
        )
        if failure is not None:
            raise ValueError(
                f"RoboDojo IK arm={failure['arm']} residual m/rad={failure['residual']}; "
                f"limits={position_tolerance}/{rotation_tolerance}; "
                f"diagnostics={json.dumps(failure, sort_keys=True)}"
            )
        return joints, residuals

    def solve(
        self,
        native: np.ndarray,
        seed: np.ndarray,
        *,
        position_tolerance: float,
        rotation_tolerance: float,
        max_joint_step: float,
        max_nfev: int,
        max_restarts: int,
    ) -> tuple[np.ndarray, np.ndarray, dict | None]:
        """:meth:`inverse` without rejecting a pose outside the tolerances.

        Returns:
            ``(joints, residuals, failure)``: each arm's best solution inside the
            URDF limits and the per-frame joint-step bound, its residuals
            (meters/radians per arm), and ``None`` if both arms are within the
            tolerances, else the diagnostics of the first arm that is not
            (``arm``, ``native``, ``seed``, ``candidate``, bounds, ``residual``
            and the solver's status).

        Raises:
            ValueError: The prediction or the seed is malformed (non-finite,
                a zero quaternion, a seed outside the URDF limits).
        """
        native, seed = np.asarray(native), np.asarray(seed)
        if (
            native.shape != (16,)
            or seed.shape != (14,)
            or not np.isfinite(native).all()
            or not np.isfinite(seed).all()
        ):
            raise ValueError("RoboDojo IK requires finite native16 and seed14.")
        result, residuals, failure = seed.astype(np.float64).copy(), [], None
        for arm, start in enumerate((0, 7)):
            target = native[arm * 8 : (arm + 1) * 8]
            if np.linalg.norm(target[3:7]) < 1e-8:
                raise ValueError("RoboDojo predicted a zero quaternion.")
            rotation = Rotation.from_quat(target[[4, 5, 6, 3]])
            previous = seed[start : start + 6]
            lo, hi = (
                np.maximum(self.lower, previous - max_joint_step),
                np.minimum(self.upper, previous + max_joint_step),
            )
            if np.any(previous < self.lower - 1e-5) or np.any(
                previous > self.upper + 1e-5
            ):
                raise ValueError("RoboDojo IK seed is outside URDF joint limits.")

            def error(joints):
                pose = self._arm_pose(joints, arm)
                return np.r_[
                    pose[:3, 3] - target[:3],
                    (rotation.inv() * Rotation.from_matrix(pose[:3, :3])).as_rotvec(),
                ]

            def objective(joints):
                err = error(joints)
                return np.r_[err[:3], 0.1 * err[3:], 1e-5 * (joints - previous)]

            solved = least_squares(
                objective,
                np.clip(previous, lo, hi),
                bounds=(lo, hi),
                max_nfev=max_nfev,
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-9,
            )

            def residual_of(joints):
                err = error(joints)
                return [float(np.linalg.norm(err[:3])), float(np.linalg.norm(err[3:]))]

            def violation(residual):
                return max(
                    residual[0] / position_tolerance,
                    residual[1] / rotation_tolerance,
                )

            residual = residual_of(solved.x)
            # A single seed may stop at a singularity or a local minimum. Retry
            # inside the same joint/continuity bounds, without relaxing either
            # pose tolerance or changing Saros' native state. A local generator
            # makes retries deterministic without touching rollout RNG state.
            starts = [0.5 * (lo + hi)] if max_restarts else []
            if max_restarts > 1:
                fractions = np.random.default_rng(0).uniform(
                    0.15, 0.85, size=(max_restarts - 1, len(previous))
                )
                starts.extend(lo + fractions * (hi - lo))
            for initial in starts:
                if violation(residual) <= 1:
                    break
                candidate = least_squares(
                    objective,
                    initial,
                    bounds=(lo, hi),
                    max_nfev=max_nfev,
                    ftol=None,
                    xtol=None,
                    gtol=1e-9,
                )
                candidate_residual = residual_of(candidate.x)
                if violation(candidate_residual) < violation(residual):
                    solved, residual = candidate, candidate_residual
            if failure is None and violation(residual) > 1:
                failure = {
                    "arm": arm,
                    "native": native.tolist(),
                    "seed": seed.tolist(),
                    "candidate": solved.x.tolist(),
                    "lower": lo.tolist(),
                    "upper": hi.tolist(),
                    "residual": residual,
                    "solver_status": int(solved.status),
                    "solver_message": solved.message,
                    "nfev": int(solved.nfev),
                    "max_restarts": max_restarts,
                }
            result[start : start + 6] = solved.x
            result[start + 6] = target[7]
            residuals.append(residual)
        return (
            result.astype(np.float32),
            np.asarray(residuals, dtype=np.float32),
            failure,
        )
