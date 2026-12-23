# Data

English | [简体中文](data.zh-CN.md)

Rehearsal trains from recorded robot episodes: every imagined rollout starts from a
recorded observation and its task instruction. This page describes the example
data, what the files contain, and how to use your own.

## Example data

The [RoboDojo toy](../examples/robodojo/toy.yaml) uses the separately
distributed `rehearsal_example.zip`. It contains recordings and image-only
Rubric annotations. Supply [model assets](assets.md) separately.

| Contents | Selection |
| --- | --- |
| Tasks | `fold_clothes` and `stack_blocks` |
| Episodes | Two successful policy rollouts per task from the training split |
| Observations | 1,110 frames across four episodes |
| Videos | 12 clips at 320 × 240 and 25 Hz, one per camera per episode |
| Scoring | 18 complete 40-frame windows and 9 rubric templates |

### Extract the archive

The archive unpacks to `data_example/robodojo/`. From the repository root,
move that folder to `data/robodojo/`, the default location for the toy.
If your data is already there, skip this step.

```bash
unzip rehearsal_example.zip
mkdir -p data
mv -T data_example/robodojo data/robodojo
```

```text
data/robodojo/
├── training/rollout/
│   ├── meta/                  info.json, tasks.parquet, episodes/
│   ├── data/                  frame records in Parquet
│   └── videos/                cam_high, cam_left_wrist, cam_right_wrist
└── rubric/
    ├── windows.json           rollout starts and subtask references
    └── rubrics.json           one rubric per referenced subtask template
```

Continue with [the training guide](running.md#a-first-run).

## RoboDojo offline data

Each `training/<source>/` directory is a LeRobot v3 dataset recorded at 25 Hz.
The toy sets `offline_data.sources: [rollout]`. A custom configuration can
select `expert`, `rollout` or both. Each source numbers episodes independently.
The loader reads episodes with `split: train`, a selected `base_task` and no
`excluded_reason`.

| Input | Convention |
| --- | --- |
| `meta/tasks.parquet` | Map `task_index` to `__index_level_0__` for rollout data or `task` for expert data |
| `meta/episodes/` | Source-local episode indices, lengths, data and video file references, per-camera start timestamps |
| `observation.images.*` | RGB video for `cam_high`, `cam_left_wrist` and `cam_right_wrist` |
| `observation.state`, `observation.state.native` | 14 joint and gripper values for the policy, 16 end-effector state values for the world model |
| `action.commanded` or `action` | Rollout or expert joint targets, respectively. Historical commands need `action_valid` |
| `action.eef_target_pose_xyzw`, `action.step_delta_eef_legacy` | Recorded end-effector targets and gripper values used to build the world model history |

The `robodojo_windows` file keys episodes by `<source>/<episode_index>`. Each
window supplies its starting `frame` and a `subtask` with `key`, `goal`,
`hands` and `object`. The loader skips starts with fewer than 40 frames after
the anchor for the toy's two 20-step chunks. The `robodojo_toy` scorer
uses the recorded anchor and 39 generated observations, combining three views
per observation. It receives the instruction, goal and rubric items alongside
the images. No recorded actions or measured gripper values enter the prompt.

The `subtask.key` selects a template in `robodojo_rubric_set`. Each template
has one hard criterion with binary score anchors. The
[toy protocol](../configs/reward_model/protocols/robodojo_toy.yaml) asks
for an overall rating of 0, 1 or 2. Keep the binary anchors unchanged.
If `rubrics.json` declares `protocol.name`, it must match the protocol filename
without the extension (`robodojo_toy` for the example). Use a matching
rubric export and checkpoint when changing protocols.

## RoboCasa offline data

### Episodes (LeRobot v3)

`rollout/` is a [LeRobot v3](https://github.com/huggingface/lerobot) dataset recorded at
20 fps. Each episode has one row per frame in `data/` and one MP4 file per camera in
`videos/`. The features Rehearsal reads:

| Feature | Type | Meaning |
| --- | --- | --- |
| `observation.images.left`, `.right`, `.wrist` | video, 256 × 256 × 3 | The three camera views |
| `observation.state` | float64 [16] | Native robot state the world model conditions on |
| `observation.state.policy` | float32 [16] | Robot state as the policy sees it |
| `action` | float64 [12] | Commanded action (OSC, 12 dimensions) |
| `action.osc` | float64 [12] | Executed action; the world model's history rows |
| `prompt` | string | Task instruction |
| `episode_index`, `frame_index`, `index`, `timestamp`, `task_index` | int / float | Standard LeRobot indices |

`meta/info.json` carries a `rehearsal` block that names the policy state column:

```json
"rehearsal": {
  "format": "robocasa_mixed_osc12_v1",
  "policy_state_feature": "observation.state.policy"
}
```

Each row of `meta/episodes/` describes one episode: its `length`, where its frames and
videos are (`data/*`, `videos/<camera>/*`), and its source task (`source_task`,
`source_episode_index`).

### Reward windows (`windows.json`)

A reward window is a 40-step span of a recorded episode that the rubric reward model
judges. Its first frame is also where an imagined rollout starts. Windows are grouped by
episode, keyed by the episode index of `rollout/`:

```json
{
  "format": "robocasa_windows",
  "window_length": 40,
  "sources": {
    "rollout": {
      "dataset_root": "robocasa/rollout",
      "episodes": {
        "0": {
          "episode_index": 0,
          "task": "ArrangeBreadBasket",
          "windows": [
            {
              "frame": 100,
              "window_end": 139,
              "official_name": "OpenCabinet",
              "stage": "execute",
              "goal": "open the cabinet door above",
              "rubric_id": "ArrangeBreadBasket/OpenCabinet/execute"
            }
          ]
        }
      }
    }
  }
}
```

| Field | Meaning |
| --- | --- |
| `frame`, `window_end` | First and last recorded frame of the window |
| `official_name`, `stage` | The subtask the window covers and its stage |
| `goal` | What the subtask should achieve in this window |
| `rubric_id` | The rubric in `rubrics.json` that scores the window |

`windows_train.json` has the same format. It keeps the windows that make good training
starts (reviewed keyframes).

### Rubrics (`rubrics.json`)

One rubric per subtask stage, keyed by `rubric_id`. A rubric lists hard criteria (the
subtask makes progress) and soft criteria (how well it is done), each with score anchors
that tell the reward model what each score looks like:

```json
{
  "format": "robocasa_rubric_set",
  "protocol": {"name": "my_rubric"},
  "rubrics": {
    "ArrangeBreadBasket/OpenCabinet/execute": {
      "task": "ArrangeBreadBasket",
      "subtask": {"name": "OpenCabinet", "stage": "execute"},
      "object_roles": {"operation_object": "The door with the blue handle.", "...": "..."},
      "items": [
        {
          "id": "H01",
          "kind": "HARD",
          "name": "Door open",
          "definition": "Is the blue-handled door open in the last frame?",
          "score_anchors": {"0": "Door closed.", "1": "Door open."}
        },
        {"id": "S01", "kind": "SOFT", "name": "Handle grip", "...": "..."}
      ]
    }
  }
}
```

Keep the windows, rubric templates and reward checkpoint from the same export.
The example names an external `my_rubric.yaml`. The protocol determines how
scores are aggregated. With `weighted_sum` and weights 1 and `soft_weight`, the
reward is the hard score plus `reward_model.soft_weight` times the soft scores.
Sparse rewards also support uniform starts every
`offline_data.anchor_stride` recorded frames (`offline_data.sampling=uniform_anchors`).

## BAJIE recordings

No BAJIE dataset ships with Rehearsal; this is the layout
`rehearsal/embodiments/bajie/contexts.py` reads. `offline_data.root`
(`paths.bajie.data`) holds one [LeRobot v3](https://github.com/huggingface/lerobot) dataset
per task, named by the task in `offline_data.tasks`; the windows and rubrics of the rubric
reward sit beside it:

```text
data/bajie/
├── recordings/
│   ├── pass_cola/                            LeRobot v3 dataset of one task
│   │   ├── meta/
│   │   │   ├── info.json                     codebase_version v3.0, fps 20, features
│   │   │   ├── tasks.parquet                 task_index, task (the instruction)
│   │   │   └── episodes/chunk-000/file-000.parquet   one row per episode
│   │   ├── data/chunk-000/file-000.parquet   one row per frame
│   │   └── videos/
│   │       ├── observation.images.head/chunk-000/file-000.mp4 ...
│   │       └── observation.images.right_wrist/chunk-000/file-000.mp4 ...
│   └── collect_doll/ ...
└── rubric/
    ├── windows.json                          reward windows (bajie_windows)
    └── rubrics.json                          one rubric per subtask template (bajie_rubric_set)
```

| Feature | Type | Meaning |
| --- | --- | --- |
| `observation.images.head`, `.right_wrist` | video | The two camera views at 20 fps; resized to `offline_data.image_size` when read |
| `observation.state.native` | float32 [28] | The native state, in the Saros sidecar's order (below) |
| `action` | float32 [11] | The recorded command in the policy's order (below); the world model's history rows |
| `episode_index`, `frame_index`, `task_index` | int | Standard LeRobot indices; a frame's `task_index` names its instruction in `meta/tasks.parquet` |

The native state is `right_eef_position` (3, meters) and `right_eef_orientation` (4, an
`[x, y, z, w]` quaternion) in `arm_base_link`, `right_gripper` (1),
`right_joint_position` (6), `right_joint_velocity` (6), `body_velocity` (3),
`body_angular_velocity` (1), `body_height` (1), `body_height_velocity` (1),
`head_camera_pitch` (1) and `head_camera_pitch_velocity` (1). The robot's H5 export names
the same signals `observation.state.*` with the end-effector pose `right_ee_pose` ordered
`[x, y, z, qw, qx, qy, qz]`: move `qw` last when converting.

The action is the six joint targets of `action.right_joint_position` (absolute, radians),
`action.right_gripper`, the forward base velocity (`action.body_velocity[0]`), the yaw rate
(`action.body_angular_velocity`), `action.body_height_velocity` and
`action.head_camera_pitch_velocity`, recorded at the same frame as the observation.

Each row of `meta/episodes/` describes one episode as LeRobot v3 does: `episode_index`,
`length`, where its frames are (`data/chunk_index`, `data/file_index`) and where its videos
are (`videos/observation.images.<camera>/chunk_index`, `file_index`, `from_timestamp`). An
episode is identified as `<task>/<episode_index>`, and its anchors as
`<task>/<episode_index>@<frame>`.

The windows file has RoboDojo's format under the name `bajie_windows`, with episodes keyed
`<task>/<episode_index>`:

```json
{
  "format": "bajie_windows",
  "window_length": 40,
  "episodes": {
    "pass_cola/12": {
      "task": "pass_cola",
      "windows": [{"frame": 80, "subtask": {"key": "T03-S01", "goal": "...", "hands": ["right"], "object": "..."}}]
    }
  }
}
```

The rubric file (`bajie_rubric_set`) holds one rubric per subtask template, keyed by its
id, each with one HARD criterion and binary score anchors, as RoboDojo's
(`TemplateRubrics` in `rehearsal/rewards/rubric_files.py`). Set `reward_model.protocol` to the BAJIE checkpoint's protocol file.

## Unitree G1-D recordings

List task names without `_clean` in `offline_data.tasks`. Each task has a
`data/unitree/<task>_clean/manifest.json` with paths relative to the task
directory. A minimal manifest for one episode looks like this.

```json
{"task":"collect_cup","episodes":[{"path":"episodes/episode-1.h5","frame_count":200,"success":true}]}
```

Each 20 Hz HDF5 file stores the instruction in the `task_text` attribute and
JPEG or PNG bytes per frame under `cameras/{head_left,head_right,wrist_left,wrist_right}`.
The following datasets share the same frame index.

| Row | Datasets in order, with widths |
| --- | --- |
| Native state, 20 | `joint_states` (14), `gripper_state` (2), `lift_height` (1), `waist_state` (2), `waist_pitch_velocity` (1) |
| Recorded command, 21 | `actions` (14), `gripper_action` (2), `agv_cmd` (3), `waist_pitch_action` (1), `waist_pitch_action_velocity` (1) |

Command history ends one row before the anchor. Historical policy actions use
`lift_height` measured on the same row as each command. The only command read
at the anchor is `waist_pitch_action`, held as the waist pitch target.

Under `data/unitree/rubric/`, `windows.json` and `rubrics.json` follow the BAJIE
template rules above. Use formats `unitree_windows` and
`unitree_rubric_set` respectively. Supply the Unitree checkpoint's protocol file.
Key `episodes` by `<task>/<HDF5 filename without .h5>`, here `collect_cup/episode-1`.
Both uniform and window starts must satisfy `0 ≤ frame` and `frame + 40 < frame_count`
for the 40-step Unitree G1-D rollout horizon.

## Aloha reward windows

The Aloha rubric reward (`realworld_rubric`) reads two files beside the recordings
(`paths.realworld.windows`, `paths.realworld.rubrics`), in RoboDojo's formats under Aloha's
names. The windows file (`realworld_windows`) keys its episodes `<directory>/<episode_index>`:
the source directory of `offline_data.task_sources` and the episode's index in it.

```text
data/aloha/
├── cover_pencap/ ...                         LeRobot v3 source directories
└── rubric/
    ├── windows.json                          reward windows (realworld_windows)
    └── rubrics.json                          one rubric per subtask template (realworld_rubric_set)
```

```json
{
  "format": "realworld_windows",
  "window_length": 40,
  "episodes": {
    "handover_bottle_rollout/7": {
      "task": "handover_bottle",
      "windows": [{"frame": 60, "subtask": {"key": "T03-S01", "goal": "...", "hands": ["left"], "object": "..."}}]
    }
  }
}
```

The rubric file (`realworld_rubric_set`) holds one rubric per subtask template.
Supply the Aloha checkpoint's protocol file. A window must start before its episode’s last frame.

## Your own data

Place each embodiment's folder under `data/`. To use another location, set
`REHEARSAL_DATA_ROOT` to the directory containing the embodiment folders.
For RoboDojo, you can also override individual entries such as `paths.robodojo.data`,
`paths.robodojo.windows` and `paths.robodojo.rubrics`. Under `embodiments.robodojo.offline_data`,
match `tasks` and `sources` to your recordings. Without windows and rubrics,
choose a sparse reward and set `sampling: uniform_anchors` and `windows_path: null`
in the same section.

A different robot needs an embodiment module that reads its recordings and describes its
observation, state and action conventions; RoboDojo and Aloha
(`rehearsal/embodiments/`) are worked examples of two dual-arm robots, and BAJIE of a
one-arm mobile robot.
