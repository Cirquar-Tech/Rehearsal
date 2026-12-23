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

from __future__ import annotations

import json

from rehearsal.world_models.saros.world_model.schema import CHUNK_ANCHOR_FORMAT

from .chunk_anchor_geometry import (
    COMMAND_EEF_COLUMN,
    LEGACY_ACTION_COLUMN,
    OBSERVED_EEF_COLUMN,
)


def _same(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False
    )


def chunk_anchor_geometry_contract(arm_names):
    return {
        "format": CHUNK_ANCHOR_FORMAT,
        "anchor": "last_condition_frame",
        "anchor_index": "C-1",
        "arm_names": list(arm_names),
        "pose_layout": "arm_major_xyz_quaternion_xyzw",
        "pose_dtype": "float32",
        "observed_column": OBSERVED_EEF_COLUMN,
        "target_column": COMMAND_EEF_COLUMN,
        "legacy_action_column": LEGACY_ACTION_COLUMN,
        "target_recovery": "C_target(t) = O_t @ decode(A_step_t)",
        "clip_action": "A_clip_t = inverse(O_(C-1)) @ C_target(t)",
        "historical_actions": "reexpress_in_same_last_condition_reference",
        "non_eef_channels": "copy_legacy_values_without_change",
        "command_time_alignment": "preserve_existing_source_and_episode_policy",
        "galaxea_base_motion": "retain_torso_numeric_coordinates_no_motion_compensation",
        "proxy_policy": "preserve_existing_observed_next_proxies",
        "normalization_stage": "after_clip_reference_transform",
    }


def validate_chunk_anchor_geometry(contract, *, action_dim):
    if not isinstance(contract, dict):
        raise ValueError("chunk_anchor_geometry must be a JSON object")
    arms = contract.get("arm_names")
    if (
        not isinstance(arms, list)
        or not arms
        or any(not isinstance(a, str) or not a for a in arms)
        or len(set(arms)) != len(arms)
        or type(action_dim) is not int
        or action_dim < 10 * len(arms)
    ):
        raise ValueError("chunk anchor arm names/action dimensions disagree")
    if not _same(contract, chunk_anchor_geometry_contract(arms)):
        raise ValueError("Unsupported chunk anchor geometry contract")
    return len(arms)
