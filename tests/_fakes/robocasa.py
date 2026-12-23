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

"""Small RoboCasa assets without local datasets, models or simulator imports."""

import copy
import json
from pathlib import Path

import torch
from _fakes.saros import embodiment_entry, make_saros_config, write_saros_sidecar

from rehearsal.embodiments.robocasa.saros_contract import ACTION_FIELDS, STATE_FIELDS


def policy_assets(root):
    """Minimal EMA configuration and padded norm stats, without model allocation."""
    root = Path(root)
    root.mkdir(parents=True)
    relative = "assets/test_robocasa/norm_stats.json"
    (root / relative).parent.mkdir(parents=True)
    (root / relative).write_text(
        json.dumps(
            {
                "norm_stats": {
                    key: {"mean": [0.0] * 32, "std": [1.0] * 32}
                    for key in ("state", "actions")
                }
            }
        )
    )
    (root / "model.safetensors").write_bytes(b"EMA fixture")
    (root / "config.json").write_text(
        json.dumps(
            {
                "name": "test_robocasa",
                "framework": "pytorch",
                "model": {
                    "pi05": True,
                    "action_dim": 32,
                    "action_horizon": 20,
                    "max_token_len": 200,
                    "discrete_state_input": True,
                },
                "weights": {"file": "model.safetensors", "variant": "ema"},
                "normalization": {"file": relative, "use_quantile_norm": False},
            }
        )
    )
    return str(root)


def make_robocasa_config(tmp_path):
    """Embodiment 9: delta EEF accumulated from executed OSC12, without a chunk anchor."""
    cfg, payload = make_saros_config(tmp_path)
    embodiment = embodiment_entry(payload)
    embodiment.update(
        id=9,
        name="robocasa_panda_omron",
        dataset="robocasa_panda_omron",
        fps=20.0,
        chunk_anchor=None,
    )
    keys = ("name", "start", "size", "unit", "rotation")
    for spec, width, encoded, fields in (
        (embodiment["action"], 15, 15, ACTION_FIELDS),
        (embodiment["state"], 16, 20, STATE_FIELDS),
    ):
        spec["dim"] = width
        spec["fields"] = [
            dict(zip(keys, values, strict=True), description="") for values in fields
        ]
        spec["normalization"].update(mean=[0.0] * encoded, std=[1.0] * encoded)
    views = [
        {
            "camera_key": f"observation.images.{camera}",
            "description": camera,
            "dropout_protected": i == 0,
        }
        for i, camera in enumerate(("left", "right", "wrist"))
    ]
    embodiment["visual"].update(
        cameras=views, source_resolution=[256, 256], per_view_resize=[256, 256]
    )
    embodiment["action"]["source"] = {
        "action_label_origin": "independently_recorded_commands",
        "action_semantics": "osc_cumulative_delta_eef",
        "adapter": {
            "feature_key": "action.osc",
            "kind": "osc_cumulative_anchor_v1",
            "state_key": "observation.state",
        },
    }
    payload["visual"]["resize_mode"] = "letterbox"
    payload["visual"]["letterbox_content_sizes"] = [[192, 320, 180, 320]]
    cfg.update(
        embodiment="robocasa_native_v1",
        domain="robocasa_panda_omron",
        image_size=[256, 256],
        view_metadata=copy.deepcopy(views),
        seed=0,
        num_inference_steps=50,
        sigma_shift=5.0,
    )
    write_saros_sidecar(cfg, payload)
    return cfg, payload


def executed_rows(count=20, *, gripper=-1.0, mode=-1.0):
    """Executed OSC12 rows: binary gripper/mode, unchanged arm and base."""
    actions = torch.zeros((count, 12))
    actions[:, 0] = torch.arange(count) / 100
    actions[:, 6], actions[:, 11] = gripper, mode
    return actions


def native_state(frame=0):
    state = torch.zeros(16)
    state[6] = state[13] = 1
    state[0] = frame / 100
    state[14] = 0.03
    state[15] = -0.03
    return state


def observation(frame=0):
    return {
        "states": native_state(frame),
        "images": {
            "left": torch.full((256, 256, 3), frame, dtype=torch.uint8),
            "right": torch.full((256, 256, 3), frame + 1, dtype=torch.uint8),
            "wrist": torch.full((256, 256, 3), frame + 2, dtype=torch.uint8),
        },
    }


#: The rubric the fakes' windows name.
RUBRIC_ID = "ArrangeBreadBasket/OpenCabinet/execute"


def rubric(rubric_id=RUBRIC_ID):
    """One step rubric of rubric_data's rubrics.json; its goals are each
    window's."""
    step, _, variant = rubric_id.partition("#")
    task, name, stage = step.split("/")
    return {
        "rubric_id": rubric_id,
        "task": task,
        "step": {"official_name": name, "stage": stage, "variant": variant or None},
        "subtask": {
            "id": f"{name}/{stage}",
            "name": name,
            "stage": stage,
            "goal": None,
        },
        "applies_when": None,
        "items": [
            {
                "id": "H01",
                "kind": "HARD",
                "name": "Progress",
                "goal": None,
                "definition": "progress",
                "score_anchors": {"0": "no", "1": "yes"},
            },
            {
                "id": "S01",
                "kind": "SOFT",
                "name": "Contact",
                "definition": "contact",
                "score_anchors": {"0": "no", "1": "yes"},
            },
        ],
        "object_roles": None,
        "hard_criteria": [{"criterion_id": "H01"}],
        "soft_criteria": [{"criterion_id": "S01"}],
        "criterion_order": ["H01", "S01"],
    }


def window(frame=0, *, rubric_id=RUBRIC_ID, goal="open the cabinet"):
    """One window of rubric_data's windows.json."""
    name, stage = rubric_id.partition("#")[0].split("/")[1:]
    return {
        "frame": frame,
        "window_end": frame + 39,
        "segment_index": 0,
        "plan_position": "H01",
        "official_name": name,
        "stage": stage,
        "goal": goal,
        "rubric_id": rubric_id,
        "origin": "candidate",
    }


def write_rubrics(path, rubrics, *, protocol="fixture_robocasa_rubric"):
    """Write the rubrics for a named protocol."""
    path.write_text(
        json.dumps(
            {
                "format": "robocasa_rubric_set",
                "protocol": {"name": protocol},
                "rubrics": {value["rubric_id"]: value for value in rubrics},
            }
        )
    )
    return str(path)


def write_windows(path, episodes):
    """Map each episode index to its task and windows."""
    path.write_text(
        json.dumps(
            {
                "format": "robocasa_windows",
                "window_length": 40,
                "sources": {
                    "rollout": {
                        "episodes": {
                            str(index): {
                                "episode_index": index,
                                "task": task,
                                "windows": windows,
                            }
                            for index, (task, windows) in episodes.items()
                        }
                    }
                },
            }
        )
    )
    return str(path)
