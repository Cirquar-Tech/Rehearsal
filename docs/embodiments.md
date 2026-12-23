# Embodiments

English | [简体中文](embodiments.zh-CN.md)

An embodiment captures one robot's conventions: how its recorded episodes are organized,
its cameras, its native state, the policy's state and action spaces, and how policy actions
become the actions each world model was trained on. Select one of the five built-ins below
or [add a robot from your Python package](#adding-an-embodiment).

| Embodiment | RoboCasa | RoboDojo | Aloha | BAJIE | Unitree G1-D |
| --- | --- | --- | --- | --- | --- |
| Robot or arm model | PandaOmron | ARX-X5 | ARX-X5 | BAJIE | Unitree G1-D |
| Setup | Simulated mobile manipulator | Fixed-base dual arm | Real-world dual arm | Real-world mobile robot with one arm | Mobile robot with two arms and Dex1 grippers |
| `env_type` | `robocasa` | `robodojo` | `realworld` | `bajie` | `unitree` |
| Saros `domain` | `robocasa_panda_omron` | `robodojo_arx_x5` | `aloha_arx_x5` | `bajie` | `unitree_g1d_dex1` |
| GigaWorld-1 `domain` | `robocasa_osc12` | `robodojo_arx_x5` | `aloha_arx_x5` | — | — |
| Default URDF | — | `ARX-X5.urdf` | `ARX-X5.urdf` | `BAJIE.urdf` | `Unitree-G1-D.urdf` |
| Package | `rehearsal/embodiments/robocasa/` | `rehearsal/embodiments/robodojo/` | `rehearsal/embodiments/aloha_realworld/` | `rehearsal/embodiments/bajie/` | `rehearsal/embodiments/unitree/` |
| Class | `RoboCasaEmbodiment` | `RoboDojoEmbodiment` | `AlohaRealWorldEmbodiment` | `BAJIEEmbodiment` | `UnitreeEmbodiment` |
| Config group | `configs/embodiment/robocasa.yaml` | `configs/embodiment/robodojo.yaml` | `configs/embodiment/aloha_realworld.yaml` | `configs/embodiment/bajie.yaml` | `configs/embodiment/unitree.yaml` |
| Data | LeRobot v3 rollout episodes | LeRobot v3 expert and rollout episodes, train split | LeRobot v3 recordings, one or more sources per task | LeRobot v3 recordings, one directory per task | HDF5 recordings |
| Cameras | `left`, `right`, `wrist` | `cam_high`, `cam_left_wrist`, `cam_right_wrist` | `head`, `left_wrist`, `right_wrist` | `head`, `right_wrist` | `head_left`, `head_right`, `wrist_left`, `wrist_right` |
| Policy action | Raw OSC12 (`osc12`) | Joint targets (`joint14`) | Joint targets (`joint14`) | Joint targets and body commands (`joint11`) | Arms, grippers, base and lift (`unitree19`) |
| Policy state | Hand-body state, 16 | Joints, 14 | Joints, 14 | Joints, gripper and body, 11 | Joints, grippers, waist and lift, 19 |
| Native state | Grip-site state, 16 | End-effector state, 16 | Joints, 14 | End-effector, joint and body state, 28 | Policy state fields and waist pitch velocity, 20 |
| Action spaces | `osc12`, `executed_osc12` | `joint14`, `eef_world16` | `joint14`, `eef_world16` | `joint11`, `eef_body12` | `unitree19` |
| Simulator | Yes (evaluation only) | No | No | No | No |
| Rubric reward | `RoboCasaRubricRewardModel` (images only) | `RoboDojoRubricRewardModel` (images only) | `AlohaRealWorldRubricRewardModel` (images only) | `BAJIERubricRewardModel` (images only) | `UnitreeRubricRewardModel` (images only) |

RoboDojo and Aloha both use ARX-X5 arms. Each loads its own `ARX-X5.urdf`
from its [model directory](../configs/paths/default.yaml). The two setups
use different state layouts and gripper units.

## Gripper units

| Embodiment | Unit in the world model | Meaning |
| --- | --- | --- |
| RoboCasa | `meter` (state), `minus1_open_plus1_close` (command) | Finger positions in meters. A command of −1 opens the gripper and +1 closes it. |
| RoboDojo | `normalized_gripper_opening_0_1` | Gripper opening on a scale from 0 to 1 |
| Aloha | `native_gripper_position` | Native SDK position, preserved without clipping during kinematic conversion |
| BAJIE | `native_gripper_ratio` | Native gripper ratio for the right arm |
| Unitree G1-D | `normalized_open_fraction` | Normalized opening of each Dex1 gripper |

Except for RoboCasa, each row gives the unit for both state and command.
For Aloha and BAJIE, check the `unit` of each gripper field in the checkpoint's
`state.fields` and `action.fields` before loading. Aloha also records this unit in
the saved policy and world-model state metadata. Renaming a unit does not
convert a position into a ratio.

## Shared conventions

**Observations.** Every component exchanges the observation format of
`rehearsal/core/observation.py`: `images` by camera name (uint8 RGB, each camera at the size
its producer emitted), `states` in the embodiment's native state space, the task
instructions, an optional subtask description and component-private `extras`. Nothing is
preprocessed for a particular consumer: the world model, the policy, the reward model and
the critic each pick their cameras by name and resize their own copies. Camera names are the
suffixes of LeRobot's `observation.images.<name>` or Unitree G1-D HDF5's `cameras/<name>` keys.

**Policy state.** `Embodiment.policy_states` maps native states into the policy's state
space, for recorded and generated observations alike.

**Actions.** Contexts store actions in the policy's space, recorded and generated alike.
Each backend declares one of the embodiment's `action_spaces` in
`WorldModelSpec.action_space`. The pure map from `Embodiment.action_converter(space, model_cfg)`
reads only the actions, carries nothing across chunks, and
gives every world model in the same space the same rows. Encodings that need the branch's
state (for example expressing targets relative to the current end-effector pose) belong to
the world model's adapter for the embodiment ([world-models.md](world-models.md#embodiment-contracts)).

**Starts.** `offline_data.sampling` selects the anchors for every embodiment
(`rehearsal/data/anchors.py`): `uniform_anchors` starts every `offline_data.anchor_stride`
recorded frames (20 by default), `windows` starts at the frames listed in
`offline_data.windows_path`. Either way a start must leave room for the whole rollout
(`env.train.max_steps_per_rollout_epoch`, 40 in the toy: two 20-step chunks). With
several tasks the default sampler draws a uniform task, then a uniform anchor of it. Each
anchor has a stable key (`<episode>@<frame>`) that survives renumbering of the data. The data
format and the windows file are described in [data.md](data.md).

**Horizons.** Each context carries the time limit its source computed from the recorded
episode, and the elapsed steps since the episode's frame 0; a branch is truncated at the
end of the chunk that reaches the limit. The embodiments set
`env.train.max_episode_steps: 0` so that only these per-episode limits apply. The episode
horizon is separate from a branch's chunk budget (`env.train.max_imagined_chunks_per_episode`).

**Long-memory history.** With `offline_data.history_frames` above 0 (GigaWorld-1),
a context past frame 0 also carries up to that many recorded frames before the anchor and
the episode's frame 0.

## RoboCasa

In RoboCasa, the PandaOmron mobile manipulator performs simulated kitchen tasks.
LeRobot v3 rollout episodes capture three 256 × 256 views at 20 fps. See the feature list in
[data.md](data.md#robocasa-offline-data). Each branch's horizon is its source episode's
recorded length. The Rubric scorer requires reward windows (`sampling: windows`).
With a sparse reward, `sampling: uniform_anchors` and `windows_path: null`
select evenly spaced frames.

**Actions.** The policy emits raw OSC12 controller inputs: end-effector translation and
rotation vector, gripper (channel 6), base and torso, and control mode (channel 11). The
simulator's gym wrapper sends gripper and mode as −1 below 0.5 and +1 otherwise;
`executed_osc12` (`rehearsal/embodiments/robocasa/actions.py`) applies that rule, so every
world model sees the rows the simulator would execute. Recorded history uses the executed
`action.osc` column.

**States.** The native state (`observation.state`, what world models predict) is
end-effector position and quaternion relative to the base (grip site), base position and
quaternion in the world, and the two finger positions. The policy reads the hand-body
orientation instead: `observation.state.policy` when the dataset declares it in
`meta/info.json`, otherwise the native state with a fixed rotation applied
(`native_to_policy_state` in `poses.py`). The base only turns about the vertical axis, so
predicted base quaternions are rebuilt from their heading (`yaw_only_base`); the Saros
adapter applies this, and the GigaWorld-1 group sets it as `state_transform`.

**Anchoring for the world model.**

| World model | Action space | What the model receives |
| --- | --- | --- |
| Saros | `executed_osc12` | Delta end-effector poses accumulated from the executed rows, relative to the chunk's last condition frame (position, 6D rotation, gripper, base and torso, mode; 15 values), encoded by `encode_osc_cumulative_actions` in `rehearsal/world_models/saros/core/data/osc_cumulative.py`, the encoder its training used. History rows are re-expressed in the same frame |
| Cosmos3 | `executed_osc12` | The executed rows themselves, with the current native state |
| GigaWorld-1 | `executed_osc12` | The executed rows themselves, with the condition native states; its renderer draws them from the current state |

**Rewards.** `robocasa_sparse` scores each generated frame for task success.
`robocasa_rubric` judges each 40-step window from the left, right and wrist camera views.
The model infers gripper motion from the images. RoboCasa is
the only built-in embodiment with simulator evaluation ([simulator-evaluation.md](simulator-evaluation.md)).

## RoboDojo

RoboDojo uses two ARX-X5 arms. It records expert demonstrations and policy rollouts
in LeRobot v3 format. Rehearsal reads only episodes from the selected tasks in the
`train` split and skips those with an `excluded_reason`. The `expert` and `rollout`
sources (`offline_data.sources`) each number their own episodes.
Expert and rollout videos come at different sizes, so every
frame is resized to `offline_data.image_size` (PIL bilinear) when read. The sidecar runs at
25 fps. Each branch's horizon is its source episode's recorded length. RoboDojo has no
simulator, so `runner.eval_at_start` and `runner.imagined_eval_interval` must stay off.

**Policy.** The π0.5 policy acts in joint space: 14 values, six joints and a gripper per
arm. Its OpenPI transforms handle the joint deltas; the actions it returns are absolute
joint targets. Recorded history reads `action.commanded` for rollout episodes and `action`
for expert episodes.

**States.** `states` holds joints (14), recorded or decoded. The native end-effector state
the world models predict (per arm: position, orientation quaternion, gripper opening) is
kept in `extras.robodojo_native_eef`.

**Anchoring for the world model.** Forward kinematics converts joint targets into
world-frame end-effector targets using the ARX-X5 geometry in `ARX-X5.urdf` and the
sidecar's base transforms.
The targets are then expressed relative to the
branch's last observed end-effector pose, per arm as position, 6D rotation and gripper (20
values). Saros, Cosmos3 and GigaWorld-1 take `joint14` and use the same adapter code
for both steps (`rehearsal/embodiments/robodojo/feedback.py`). The first
chunk's recorded history uses the prepared targets of `action.eef_target_pose_xyzw`.
GigaWorld-1 also receives the current pose as its reference.

**IK feedback.** The policy reads joints, but the world models predict end-effector poses.
Each predicted pose becomes a joint state by bounded inverse kinematics, branch by branch
and frame by frame, seeded with the branch's previous joints and limited by the URDF's joint
limits. Settings are in `world_model_env.model.ik`:

| Key | Default (`configs/wm/adapters/robodojo.yaml`) | Meaning |
| --- | --- | --- |
| `position_tolerance` | 0.03 | Largest position residual accepted, in meters |
| `rotation_tolerance` | 0.15 | Largest rotation residual accepted, in radians |
| `max_joint_step` | 1.0 | Largest joint change per frame, in radians |
| `max_nfev` | 100 | Function evaluations per solve |
| `max_restarts` | 8 | Further deterministic initial guesses after a failed solve |
| `on_failure` | `truncate` | `raise` stops the rollout with diagnostics; `truncate` keeps the closest bounded solution and truncates the branch at the end of the chunk |

A truncated chunk is still scored. Malformed predictions (non-finite values, zero quaternions) always raise.
Residuals are kept in `extras.robodojo_ik_residual`, and each update reports
`perf/rollout/world_model/ik_failed_branches`, `ik_position_residual_max` and
`ik_rotation_residual_max`.

**Rewards.** The [toy protocol](rewards.md#protocol-files) scores each
40-observation window from the [RoboDojo recordings](data.md#example-data)
using the head and both wrist cameras. The `robodojo_rubric` and
`robodojo_sparse` groups take an external protocol for window scores and
per-frame success scores respectively.

## Aloha

Aloha uses two ARX-X5 arms. Its LeRobot v3 recordings store RGB frames in
Parquet files. In `offline_data.task_sources`, list one or more
sources per task with `directory` and `expected_episodes`. The directory and
the episode index together identify an episode. The three views keep their native
480 × 640 size (`offline_data.native_view_size`). There is no simulator.

**Policy.** The π0.5 policy acts in joint space: 14 values, six joints and a gripper per
arm, left arm first. Recorded history reads the `action` column.

**States.** The native state is the 14 joint positions, and the world models predict it
directly; the policy reads the same joints.

**Anchoring for the world model.** `eef_world16` is the commanded joints' end-effector poses
by URDF forward kinematics, per arm `[x, y, z, qw, qx, qy, qz, gripper]` in the arm's base
frame. All three world models declare `eef_world16`; their adapters express the targets
relative to the forward kinematics of the branch's current joints, as 20 values
(`rehearsal/embodiments/aloha_realworld/anchoring.py`, shared by the three adapters). The
URDF (`world_model_env.model.realworld_urdf_path`) must describe the arm used
to train the model. GigaWorld-1 also receives the current pose as its reference.

**Horizons.** A successful recorded episode has no time limit; a failed one is limited to
its own recorded length, counted from the anchor's frame.

**Rewards.** `realworld_sparse` scores each generated frame for task success.
`realworld_rubric` judges 40-step windows from the three views alone. Its rubric and windows files
have RoboDojo's formats under Aloha's names (`realworld_rubric_set`, `realworld_windows`),
with episodes keyed `<directory>/<episode_index>` ([data.md](data.md#aloha-reward-windows)).
It needs `offline_data.sampling: windows` and `env.train.max_steps_per_rollout_epoch: 40`.
Supply the protocol used by the Aloha reward checkpoint.

## BAJIE

BAJIE is a real-world mobile robot with one right arm (six joints and a gripper), a base
that drives forward and turns, a lift that sets the body height, and a head camera that
pitches. It is recorded at 20 Hz with a head and a right-wrist camera. Recordings are
LeRobot v3 datasets, one directory per task under `offline_data.root`
([data.md](data.md#bajie-recordings)); the task directory and the episode index identify
an episode (`<task>/<episode_index>`). Every frame is resized to `offline_data.image_size`
(the world model's 240 × 320, PIL bilinear) when read. Each branch's horizon is its source
episode's recorded length. BAJIE has no simulator. Saros includes a BAJIE adapter.
Cosmos3 and GigaWorld-1 require an [external entry](#cosmos3-and-gigaworld-1)
and a compatible checkpoint for this robot.

**Policy.** A BAJIE policy reads 11 state values (six joints, gripper, base
forward velocity and yaw rate, body height, head pitch) and the head and right-wrist views;
its left-wrist input is a black image whose mask tells the model to ignore it. It returns action11: six
joint targets, the gripper, the base forward velocity and yaw rate, the lift velocity and
the head-pitch velocity. Its OpenPI transforms encode the joint targets relative to the
current joints and decode them back, so the actions it returns are absolute joint targets.
The state is quantile-normalized; the actions decode from their bounded minimum and maximum
(`action_normalization.json` next to the statistics). The gripper is the recorded
`right_gripper` value, the same quantity as the world model's gripper command.

**States.** The native state the world model predicts (`extras.bajie_native_state`) is 28
values in the Saros sidecar's order: end-effector position and `[x, y, z, w]` quaternion in
`arm_base_link`, gripper, six joint positions and six joint velocities, base velocity (3)
and yaw rate, body height and its velocity, head pitch and its velocity. `states` holds the
policy's state11, read from it directly: there is no inverse kinematics.

**Anchoring for the world model.** `eef_body12` is the joint targets' end-effector pose,
`[x, y, z, qw, qx, qy, qz]` in `arm_base_link`, followed by the gripper and the four body
commands. The pose comes from forward kinematics of the URDF chain `arm_base_link` →
`joint1` … `joint6` → `arm6_link` → `gripper_link` → `objects_link`
(`world_model_env.model.bajie_urdf_path`); `objects_link` is the recorded end-effector
frame, and forward kinematics of the recorded joint commands reproduces the recorded
commanded pose. The Saros adapter (`rehearsal/embodiments/bajie/saros_adapter.py`)
expresses the pose relative to the observed end-effector pose of the chunk's last
condition frame (position, 6D rotation and the target gripper), for history and future
rows alike, and fills the sidecar's action fields by name: `body_velocity` is
`[forward velocity, 0, 0]` and `body_yaw_velocity` the yaw rate. The sidecar records no
URDF, so only the chain is checked.

**Lift and head pitch.** Without lift or head-pitch commands in the sidecar, the
policy's lift and head-pitch velocities are dropped: the imagined robot never raises its
body or tilts its head, and training still updates those two outputs although they change
nothing in the rollout. A sidecar that adds `body_height_velocity` or
`head_camera_pitch_velocity` action fields gets them filled from the policy's outputs, with
no code change.

**Timing and images.** Rehearsal applies one policy action per world-model
frame. Check that the policy's training cadence matches the world model's frame
rate. Compare the aspect ratios of recorded and generated views before the
policy resizes them with padding.

**Rewards.** `bajie_sparse` scores each frame for task success from the two views.
`bajie_rubric` judges 40-step windows from the two views alone; its rubric and windows
files have RoboDojo's formats under BAJIE's names (`bajie_rubric_set`, `bajie_windows`).
Supply the protocol used by the BAJIE reward checkpoint.

## Unitree G1-D

The π0.5 policy reads native state indices `[0..6, 14, 7..13, 15, 17, 18, 16]`.
Each arm's seven joints precede its gripper, followed by waist yaw, waist pitch
and lift height. The last policy action channel is an absolute lift height.

The adapter uses measured lift height in metres as the hold target. In imagined
chunks the first two chassis channels carry the forward speed and yaw rate.
The lift command stays at zero even if the policy predicts a different height.
The waist keeps its recorded pitch target with zero commanded velocity.
The initial history retains the issued lift and waist commands. This mapping
does not implement an active height controller.

Saros and Cosmos3 use `unitree_urdf_path` for forward kinematics. Each chunk
expresses both arm targets relative to the last conditioning observation.
Each arm contributes position, 6D rotation and a gripper value. Three chassis
commands, a waist pitch target and a pitch velocity bring the total to 25.
The first chunk uses the recorded commands for its history.

The policy keeps all 19 action channels. Only the first 18 contribute
directly to chunk log-probabilities (`openpi.action_env_dim`).
The policy uses the left head camera and both wrist cameras. Both sparse and
image-only Rubric rewards use all four cameras, including the right head camera.
See [recordings](data.md#unitree-g1-d-recordings) and [assets](assets.md).

## Several embodiments in one run

A run over several embodiments (`embodiments`,
[configuration.md](configuration.md#several-embodiments-in-one-run)) trains one policy on
all of them at once. Each embodiment keeps its data, its contracts, its policy transforms, its reward
protocol and its own episode limits, while one checkpoint of each model serves them all:

- **World model.** Every replica shares its weights across the selected embodiments.
  Each needs its own Saros domain, GigaWorld-1 control entry or Cosmos3 protocol in
  the [joint checkpoint](world-models.md#joint-checkpoints). Aloha uses
  `aloha_arx_x5` with 14 native state channels. RoboDojo uses `robodojo_arx_x5`
  with 16. Give each a distinct training entry and serving ID.
- **One policy.** Supply an [OpenPI configuration](configuration.md#openpi) per
  embodiment. Each loads its own normalization statistics from the shared checkpoint.
- **One reward backend.** Use a shared scorer backend with a separate protocol
  per embodiment. A shared SRT server loads one reward checkpoint
  ([rewards.md](rewards.md#several-embodiments-in-one-run)).
- **Simulator evaluation.** Disable evaluation during mixed training with
  `runner.eval_at_start: false` and `runner.imagined_eval_interval: 0`. In
  [standalone evaluation](simulator-evaluation.md), `--embodiment <name>` selects
  a robot with a simulator while the policy retains the full set of embodiments.
- **Metrics.** Next to the run's metrics, `rollout/<embodiment>/...` (branches, chunks,
  groups, scores, episode ends) and `train/<embodiment>/...` (branches, rows and the
  diagnostics over the embodiment's rows) report each embodiment's share.
  [Custom policy loss](algorithms.md#custom-algorithm-functions) scalars are run-wide.
- **Stored rows.** The policy stores every row in one layout padded to the widest
  embodiment: every embodiment's cameras (black where a row's embodiment has none), the
  state at the model's 32 values with its own width, the actions at the widest
  embodiment's width and the row's embodiment. A BAJIE row next to Aloha rows carries one
  black 224 × 224 image (about 150 KB); with the Qwen critic it also carries an empty
  view's patches. Task ids number `(embodiment, task)` pairs, so tasks of the same name
  stay apart. OpenPI stores the full decoded action width even if some channels
  are excluded from the loss, as with Unitree G1-D's 19th channel.
- **Replay.** Keep the same robot names and implementations. OpenPI indexes
  robots by sorted short name, so reordering the YAML entries preserves those
  indices. Replay checks each retained row against its robot's index.

## Adding an embodiment

Keep your robot code in a Python package importable by the driver and workers.
The following fragments connect `arm_a` to OpenPI and a world model. Fill in your
dataset, cameras, checkpoint paths, reward protocol and run settings as in the
[toy recipe](../examples/robodojo/toy.yaml).

### Robot and policy

Set `env.train.env_type` to the short name used for routing and replay.
With the default `embodiment_path: null`, Rehearsal looks up a built-in by this
name. An explicit path selects a class in your package for this configuration.
The class must have the same `name` and accept no constructor arguments.

```yaml
# @package _global_
# configs/embodiment/arm_a.yaml
env:
  train:
    env_type: arm_a
    embodiment_path: my_lab.arm_a.robot:ArmA
actor:
  model:
    action_dim: 14
    embodiment: my_lab.arm_a.openpi:CONFIG
```

Inherit from [Embodiment](../rehearsal/core/embodiment.py). Declare `name`,
`cameras`, `policy_action_dim`, `policy_action_space` and `action_spaces` (space
name to row width). Implement two methods for offline data.

- `offline_input_roots(cfg)` lists the directories read by this robot.
- `build_context_dataset(data_cfg, context_length, rollout_steps)` returns a
  dataset with `anchor_refs()` (one stable `AnchorRef` per start), `identity`
  and `close()`. Indexing it returns a `WorldModelContext` with the last
  `context_length` observations, actions between them in policy space, the
  instruction and episode metadata. See [RoboDojo](../rehearsal/embodiments/robodojo/embodiment.py)
  for a worked example.

Use `validate_offline_cfg` for robot-specific checks, `policy_states` to
map native states to policy inputs, and `action_converter` for other action
spaces. [Rubric rewards](rewards.md#adding-a-reward-model) and
[simulator evaluation](simulator-evaluation.md) are optional.

`CONFIG` is an [OpenPIConfig instance](configuration.md#openpi) with
`checkpoint.embodiment == "arm_a"`. Map input keys to the robot's cameras in
`actor.model.openpi.cameras`. OpenPI uses that mapping for both rollout and
training, including keys such as `front`. Camera inputs share a stored row with
actions, state and prompt tokens. Avoid [reserved keys](../rehearsal/policies/openpi/backend.py)
such as `action`, `observation/state` and `embodiment`. When using a critic,
also avoid the `critic_` prefix.

### Saros

```yaml
# @package world_model_env.model
# configs/wm/arm_a_saros.yaml
defaults:
  - saros
  - _self_
embodiment: my_lab.arm_a.saros:SAROS
domain: arm_a_v1
```

`SAROS` is a [SarosEmbodiment instance](../rehearsal/world_models/saros/embodiments.py)
with `embodiment="arm_a"`. It declares the supported datasets, action space,
sidecar validator and a loader for the adapter class. `domain` selects the entry
in the [checkpoint sidecar](world-models.md#saros). Keep these settings in the
`wm` group so that switching groups also removes the previous backend's fields.

### Cosmos3 and GigaWorld-1

These groups use the same plugin key. Choose the group for your checkpoint,
then add its `checkpoint_dir`, `cameras` and other [backend settings](world-models.md#configuration).

```yaml
# @package _global_
# configs/wm/arm_a_cosmos.yaml
defaults: [cosmos, _self_]
world_model_env:
  model:
    embodiment: my_lab.arm_a.cosmos:COSMOS
```

```yaml
# @package _global_
# configs/wm/arm_a_gigaworld.yaml
defaults: [gigaworld, _self_]
world_model_env:
  model:
    embodiment: my_lab.arm_a.gigaworld:GIGAWORLD
    domain: arm_a_v1
```

Both entries must declare `embodiment="arm_a"`. For Cosmos3, export a
[CosmosEmbodiment](../rehearsal/world_models/cosmos/adapter.py) instance as
`COSMOS` and set its `contract_embodiment` to the serving protocol's
`embodiment`. A joint export must contain `contracts.arm_a`. For GigaWorld-1,
export a [GigaWorldEmbodiment](../rehearsal/world_models/gigaworld/adapter.py)
instance as `GIGAWORLD`. Set `domain` to the matching name or dataset in
`gigaworld_config.json`.

### Reusing a robot in a mixed run

In the `defaults` list of your local `examples/<robot>/<name>.yaml`, select
`/embodiment@embodiments.arm_a: arm_a` and `/wm: arm_a_saros`. Set the robot's
tasks in `embodiments.arm_a.offline_data.tasks`. To include another robot,
add its group under its own short name. You can combine built-in and
external robots if the [shared checkpoints](world-models.md#joint-checkpoints)
support both.

```yaml
# @package _global_
# examples/mixed/pair.yaml
defaults:
  - /base
  - /embodiment@embodiments.arm_a: arm_a
  - /embodiment@embodiments.arm_b: arm_b
  - /wm: pair_saros
  - _self_
```

```yaml
# @package _global_
# configs/wm/pair_saros.yaml
defaults:
  - arm_a_saros@embodiments.arm_a.world_model_env.model
  - arm_b_saros@embodiments.arm_b.world_model_env.model
  - _self_
```

Set each robot's policy and WM paths to the shared checkpoints. See
[the two-robot Saros group](../configs/wm/aloha_bajie_saros.yaml) for how
to override per-robot paths. The [mixed configuration guide](configuration.md#several-embodiments-in-one-run)
lists which settings may differ.

For Cosmos3 or GigaWorld-1, put the backend defaults at the root of the
mixed `wm` group. Set each robot's `world_model_env.model.embodiment` under
`embodiments.<name>`. The adapters share the same engine. See the
[mixed rollout tests](../tests/world_model/test_mixed_inference.py) for
interleaved requests from two robots.
