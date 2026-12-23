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

"""Independent geometry checks for fixed-reference Aloha EEF commands."""

import numpy as np
import pytest


def test_chunk_reference_recovers_targets_without_changing_grippers():
    from scipy.spatial.transform import Rotation

    from rehearsal.embodiments.aloha_realworld.actions import (
        endpose_to_reference_actions,
    )

    rng = np.random.default_rng(95)
    native = rng.normal(size=(21, 2, 8))
    rotations = Rotation.random(42, random_state=rng)
    native[..., 3:7] = rotations.as_quat()[:, [3, 0, 1, 2]].reshape(21, 2, 4)
    original = native.copy()
    targets, reference = native[:20], native[20]
    sent = endpose_to_reference_actions(targets, reference)
    matrices = rotations.as_matrix().reshape(21, 2, 3, 3)
    for arm in range(2):
        rows = sent[:, arm * 10 : (arm + 1) * 10]
        reference_rotation = matrices[20, arm]
        recovered = rows[:, :3] @ reference_rotation.T + reference[arm, :3]
        np.testing.assert_allclose(recovered, targets[:, arm, :3], atol=1e-6)
        for column in range(2):
            recovered_rotation = (
                rows[:, 3 + 3 * column : 6 + 3 * column] @ reference_rotation.T
            )
            np.testing.assert_allclose(
                recovered_rotation, matrices[:20, arm, :, column], atol=2e-7
            )
        np.testing.assert_array_equal(rows[:, 9], targets[:, arm, 7].astype(np.float32))
    np.testing.assert_array_equal(native, original)


@pytest.mark.parametrize("bad", ["zero_quaternion", "nonfinite", "reference_shape"])
def test_chunk_reference_rejects_unrecoverable_geometry(bad):
    from rehearsal.embodiments.aloha_realworld.actions import (
        endpose_to_reference_actions,
    )

    reference = np.zeros((2, 8))
    reference[:, 3] = 1
    targets = reference[None].copy()
    if bad == "zero_quaternion":
        reference[:, 3] = 0
    elif bad == "nonfinite":
        targets[0, 0, 0] = np.nan
    else:
        reference = reference.reshape(16)
    with pytest.raises(ValueError):
        endpose_to_reference_actions(targets, reference)


def test_w_first_quaternion_convention():
    from rehearsal.embodiments.aloha_realworld.actions import quaternion_wxyz_to_matrix

    # A 90 degree turn about z. Reading these as x-first would give a rotation
    # about x instead, and every rot6d channel would be wrong.
    quat = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    matrix = quaternion_wxyz_to_matrix(quat)
    assert np.allclose(matrix @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)
    assert np.allclose(quaternion_wxyz_to_matrix(np.array([1.0, 0, 0, 0])), np.eye(3))
    with pytest.raises(ValueError, match="zero norm"):
        quaternion_wxyz_to_matrix(np.zeros(4))
