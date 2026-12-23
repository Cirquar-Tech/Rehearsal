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

"""CPU URDF forward kinematics: any serial chain, and Aloha's in its slave's base_link frame."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class UrdfChain:
    """The serial chain of a URDF between two links, evaluated exactly.

    Fixed joints along the chain are included; meshes are never loaded. The
    chain must be unique and hold only fixed, revolute or continuous joints
    without mimics. The caller checks the asset's identity.
    """

    def __init__(self, path: str | Path, *, base_link: str, tip_link: str) -> None:
        root = ET.fromstring(Path(path).read_bytes())
        parents = {}
        for joint in root.findall("joint"):
            child = joint.find("child").attrib["link"]
            if child in parents:
                raise ValueError("URDF has multiple parents for a link.")
            parents[child] = joint
        chain, seen, link = [], set(), tip_link
        while link != base_link:
            if link in seen or link not in parents:
                raise ValueError(
                    f"URDF does not contain a unique {base_link} -> {tip_link} chain."
                )
            seen.add(link)
            joint = parents[link]
            if joint.find("mimic") is not None or joint.attrib["type"] not in {
                "fixed",
                "revolute",
                "continuous",
            }:
                raise ValueError("Unsupported URDF joint type or mimic joint.")
            origin = joint.find("origin")
            values = {} if origin is None else origin.attrib
            xyz = self._vector(values.get("xyz", "0 0 0"))
            rpy = self._vector(values.get("rpy", "0 0 0"))
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            transform[:3, 3] = xyz
            # A fixed joint's axis (often "0 0 0") is never used.
            axis = None
            if joint.attrib["type"] != "fixed":
                axis_node = joint.find("axis")
                axis = self._vector(
                    "1 0 0" if axis_node is None else axis_node.attrib["xyz"]
                )
                if np.linalg.norm(axis) < 1e-12:
                    raise ValueError("URDF has a zero joint axis.")
                axis = axis / np.linalg.norm(axis)
            chain.append((joint.attrib["name"], joint.attrib["type"], transform, axis))
            link = joint.find("parent").attrib["link"]
        self.chain = tuple(reversed(chain))
        self.joints = [name for name, kind, _, _ in self.chain if kind != "fixed"]

    @staticmethod
    def _vector(text: str) -> np.ndarray:
        values = np.asarray([float(v) for v in text.split()])
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError("URDF vectors must contain three finite numbers.")
        return values

    def pose(self, joints: np.ndarray) -> np.ndarray:
        """The tip's 4x4 pose in the base link for one row of joint values."""
        transform, index = np.eye(4), 0
        for _, kind, origin, axis in self.chain:
            transform = transform @ origin
            if kind != "fixed":
                rotation = np.eye(4)
                rotation[:3, :3] = Rotation.from_rotvec(
                    axis * joints[index]
                ).as_matrix()
                transform = transform @ rotation
                index += 1
        return transform


class AlohaForwardKinematics(UrdfChain):
    """Evaluate the URDF exactly, without SAPIEN frame corrections or gripper clipping.

    Fixed joints along base_link -> link6 are included; meshes are never loaded.
    """

    def __init__(self, path: str | Path) -> None:
        super().__init__(path, base_link="base_link", tip_link="link6")
        if self.joints != [f"joint{i}" for i in range(1, 7)]:
            raise ValueError("Aloha URDF must use ordered joint1..joint6.")

    def endposes_from_qpos(self, qpos: np.ndarray) -> np.ndarray:
        values = np.asarray(qpos, dtype=np.float64)
        if values.shape[-1:] != (14,) or not np.isfinite(values).all():
            raise ValueError("Aloha FK requires finite [...,14] native joint states.")
        result = np.empty((*values.shape[:-1], 2, 8), dtype=np.float32)
        flat, output = values.reshape(-1, 14), result.reshape(-1, 2, 8)
        for row, target in zip(flat, output, strict=True):
            for arm, start in enumerate((0, 7)):
                transform = self.pose(row[start : start + 6])
                target[arm, :3] = transform[:3, 3]
                target[arm, 3:7] = Rotation.from_matrix(transform[:3, :3]).as_quat()[
                    [3, 0, 1, 2]
                ]
                target[arm, 7] = row[start + 6]
        return result
