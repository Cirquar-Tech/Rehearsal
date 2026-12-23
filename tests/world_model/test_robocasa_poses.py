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

"""The grip-site / hand-body conversion between native and policy states."""

import numpy as np
import pytest
from _fakes.robocasa import native_state
from scipy.spatial.transform import Rotation

from rehearsal.embodiments.robocasa.poses import (
    native_to_policy_state,
    policy_to_native_state,
)


def test_native_to_policy_keeps_position_and_native_finger_units():
    native = native_state().numpy()
    native[3:7] = Rotation.from_euler("z", -90, degrees=True).as_quat()
    original = native.copy()
    policy = native_to_policy_state(native)
    np.testing.assert_allclose(policy[3:7], [0, 0, 0, 1], atol=1e-6)
    np.testing.assert_array_equal(policy[[0, 1, 2, 14, 15]], native[[0, 1, 2, 14, 15]])
    np.testing.assert_array_equal(native, original)
    native[3:7] = 0
    with pytest.raises(ValueError, match="quaternion"):
        native_to_policy_state(native)


def test_policy_to_native_inverts_the_orientation_change():
    native = native_state().numpy()
    native[3:7] = Rotation.from_euler("xyz", [10, -20, 30], degrees=True).as_quat()
    restored = policy_to_native_state(native_to_policy_state(native))
    # Quaternions are equal up to sign.
    sign = np.sign(restored[6] * native[6])
    np.testing.assert_allclose(restored[3:7] * sign, native[3:7], atol=1e-6)
    np.testing.assert_allclose(restored[:3], native[:3])
