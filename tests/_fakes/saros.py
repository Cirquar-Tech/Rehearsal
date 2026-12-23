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

"""Lightweight local Saros assets, Saros source tree and sidecars for CPU tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from _fakes.recipe import saros_sampling, saros_serving

from rehearsal.world_models.saros.world_model.schema import CHUNK_ANCHOR_FORMAT


def embodiment_entry(payload: dict[str, Any]) -> dict[str, Any]:
    """The single embodiment of a fixture sidecar."""
    return payload["embodiments"]["embodiments"][0]


def write_saros_sidecar(cfg: dict[str, Any], payload: dict[str, Any]) -> None:
    """Rewrite the fixture sidecar after a specialisation changed ``payload``."""
    Path(cfg["saros_config_path"]).write_text(json.dumps(payload))


def make_saros_config(
    tmp_path: Path,
    *,
    command_frame_offset: int = 0,
    chunk_anchor: bool = True,
    image_size: tuple[int, int] = (256, 256),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build fake local assets and a base ``saros_config.json`` sidecar.

    The base embodiment is valid for no REHEARSAL embodiment on its own: build a
    runnable config with ``make_realworld_config`` (the default embodiment) or
    ``make_robocasa_config``, which specialise it.
    """
    if chunk_anchor:
        command_frame_offset = 1
    source_contract = {"kind": "observed_inverse_command_local_rot6d_v1"}
    if command_frame_offset == 1:
        source_contract = {
            "kind": "observed_t_inverse_command_t_plus_1_local_rot6d_v1",
            "command_timing": {
                "kind": "next_frame_command_v1",
                "terminal_policy": "repeat_last_command_excluded_from_action_statistics",
            },
            "observed_frame_offset": 0,
            "commanded_frame_offset": 1,
            "gripper_command_frame_offset": 1,
            "alignment": "next converted video frame within the same episode",
            "terminal_action_used": False,
        }
    elif command_frame_offset != 0:
        raise ValueError("Fixture supports only command row offsets 0 and 1")
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "joint.safetensors").write_bytes(
        b"validation must not deserialize weights"
    )
    for component in ("vae", "text_encoder"):
        (tmp_path / component).mkdir()
        (tmp_path / component / "config.json").write_text("{}")
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer" / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "T5Tokenizer"})
    )
    (tmp_path / "tokenizer" / "spiece.model").write_bytes(b"fake tokenizer vocabulary")
    views = [
        {
            "camera_key": "observation.images.cam_high",
            "description": "High-mounted global view of the robot workspace.",
            "dropout_protected": True,
        },
        {
            "camera_key": "observation.images.cam_left_wrist",
            "description": "Left wrist-mounted camera view.",
            "dropout_protected": False,
        },
        {
            "camera_key": "observation.images.cam_right_wrist",
            "description": "Right wrist-mounted camera view.",
            "dropout_protected": False,
        },
    ]
    action_fields = []
    state_fields = []
    for index, arm in enumerate(("left", "right")):
        for suffix, offset, size, unit in (
            ("command_delta_position_local", 0, 3, "meter"),
            ("command_delta_rotation_rot6d", 3, 6, "rotation_6d"),
            ("gripper_command", 9, 1, "ratio"),
        ):
            action_fields.append(
                {
                    "name": f"{arm}_{suffix}",
                    "start": 10 * index + offset,
                    "size": size,
                    "unit": unit,
                    "rotation": None,
                    "description": "",
                }
            )
        for suffix, offset, size, unit, rotation in (
            ("eef_position", 0, 3, "meter", None),
            ("eef_orientation", 3, 4, "quaternion", "quaternion_wxyz"),
            ("gripper", 7, 1, "ratio", None),
        ):
            state_fields.append(
                {
                    "name": f"{arm}_{suffix}",
                    "start": 8 * index + offset,
                    "size": size,
                    "unit": unit,
                    "rotation": rotation,
                    "description": f"Observed {arm} {suffix}",
                }
            )
    normalization = {"kind": "meanstd", "mean": [0.0] * 20, "std": [1.0] * 20}
    embodiment = {
        "id": 0,
        "name": "base_commanded_eef_0",
        "dataset": "base",
        "fps": 25.0,
        "timing": "fixed_fps",
        "action": {
            "dim": 20,
            "fields": action_fields,
            "normalization": copy.deepcopy(normalization),
            "convention": "Observed inverse commanded EEF local transform, Rot6D columns, absolute gripper command.",
            "source": {
                "action_semantics": "commanded_delta_eef",
                "action_label_origin": "independently_recorded_commands",
                "adapter": {
                    "kind": "direct_feature_v1",
                    "feature_key": "action.commanded_delta_eef",
                },
                "source_action_contract": source_contract,
            },
        },
        "state": {
            "dim": 16,
            "fields": state_fields,
            "normalization": copy.deepcopy(normalization),
            "convention": "Left world EEF xyz, quaternion qwqxqyqz, gripper, followed by right arm.",
            "source": {},
        },
        "visual": {
            "cameras": views,
            "per_view_resize": [256, 256],
            "source_resolution": None,
            "training_resolution_buckets": [[240, 320], [256, 256]],
        },
        "chunk_anchor": None,
        "state_prompt": "State schema base_commanded_eef_0. Fixture prompt.",
    }
    payload = {
        "version": 1,
        "backbone": "Wan2.2-TI2V-5B",
        "temporal": {"condition_frames": [1, 5], "total_frames": [9, 13, 17, 21, 25]},
        "action_conditioner": {
            "model_hidden_dim": 3072,
            "action_hidden_dim": 256,
            "injection": "dual_v2",
            "visibility": "full_sample_v1",
        },
        "visual": {
            "layout": "explicit_views_v1",
            "fusion": "sample_global_self_attention",
            "position_encoding": "per_view_3d_rope",
            "variable_view_count": True,
            "view_dropout_probability": 0.1,
            "permute_views": True,
            "geometry_conditioning": "optional_intrinsics_extrinsics_v1",
        },
        "text": {
            "enabled": True,
            "encoder": "umt5_xxl_encoder",
            "model_id": "google/umt5-xxl",
            "hidden_dim": 4096,
            "max_length": 512,
            "frozen": True,
            "cfg_scale": 1.0,
            "template_version": "wan_joint_metadata_v1",
        },
        "embodiments": {
            "capacity": 32,
            "max_action_dim": 64,
            "max_state_dim": 64,
            "embodiments": [embodiment],
        },
    }
    if chunk_anchor:
        source = embodiment["action"]["source"]
        source["adapter"] = {
            "feature_key": "action.step_delta_eef_legacy",
            "kind": "direct_feature_v1",
        }
        source["source_action_contract"] = {
            "history_and_future_share_reference": True,
            "kind": "condition_last_observed_inverse_command_target_local_rot6d_v1",
            "non_eef_channels": "preserve_legacy_row_values",
            "prepared_target_row_offset": 0,
            "reference": "last_condition_frame",
            "target_endpoint_contract": {
                "alignment": "next converted video frame within the same episode",
                "command_timing": {
                    "kind": "next_frame_command_v1",
                    "terminal_policy": "repeat_last_command_excluded_from_action_statistics",
                },
                "commanded_frame_offset": 1,
                "gripper_command_frame_offset": 1,
                "kind": "observed_t_inverse_command_t_plus_1_local_rot6d_v1",
                "observed_frame_offset": 0,
                "terminal_action_used": False,
            },
        }
        embodiment["chunk_anchor"] = {
            "anchor": "last_condition_frame",
            "anchor_index": "C-1",
            "arm_names": ["left", "right"],
            "clip_action": "A_clip_t = inverse(O_(C-1)) @ C_target(t)",
            "command_time_alignment": "preserve_existing_source_and_episode_policy",
            "format": CHUNK_ANCHOR_FORMAT,
            "galaxea_base_motion": "retain_torso_numeric_coordinates_no_motion_compensation",
            "historical_actions": "reexpress_in_same_last_condition_reference",
            "legacy_action_column": "action.step_delta_eef_legacy",
            "non_eef_channels": "copy_legacy_values_without_change",
            "normalization_stage": "after_clip_reference_transform",
            "observed_column": "observation.eef_pose_xyzw",
            "pose_dtype": "float32",
            "pose_layout": "arm_major_xyz_quaternion_xyzw",
            "proxy_policy": "preserve_existing_observed_next_proxies",
            "target_column": "action.eef_target_pose_xyzw",
            "target_recovery": "C_target(t) = O_t @ decode(A_step_t)",
        }
    sidecar = tmp_path / "saros_config.json"
    cfg = {
        "model_type": "saros",
        "precision": "bf16",
        "domain": "base_commanded_eef_0",
        "init_checkpoint": str(tmp_path / "joint.safetensors"),
        "saros_config_path": str(sidecar),
        "vae_path": str(tmp_path / "vae"),
        "text_encoder_path": str(tmp_path / "text_encoder"),
        "tokenizer_path": str(tmp_path / "tokenizer"),
        "view_metadata": copy.deepcopy(views),
        "image_size": list(image_size),
        # base.yaml's sampling and serving.
        **saros_sampling(),
        "inference_micro_batch_size": 1,
        "serving": saros_serving(),
    }
    write_saros_sidecar(cfg, payload)
    return cfg, payload
