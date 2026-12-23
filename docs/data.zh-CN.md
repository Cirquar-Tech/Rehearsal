# 数据

[English](data.md) | 简体中文

Rehearsal 从录制好的机器人 episode 中训练：每条想象出的 rollout 都从一帧录制的观测和它的任务指令开始。本页介绍示例数据、各个文件里有什么，以及如何使用自己的数据。

## 示例数据

[RoboDojo toy](../examples/robodojo/toy.yaml) 使用独立分发的 `rehearsal_example.zip`，其中包含录制数据和纯图像 Rubric 标注。[模型资产](assets.zh-CN.md)需另行准备。

| 内容 | 数据范围 |
| --- | --- |
| 任务 | `fold_clothes` 和 `stack_blocks` |
| 轨迹 | 每个任务从训练集选两条成功的策略 rollout |
| 观测 | 四条轨迹共 1,110 帧 |
| 视频 | 每条轨迹按三路相机各保存一段，共 12 段，320 × 240，25 Hz |
| 评分 | 18 个完整的 40 帧窗口，9 份 rubric 模板 |

### 解压数据包

在仓库根目录解压数据包，将解压出的 `data_example/robodojo/` 移至示例默认读取的 `data/robodojo/`。数据已就位时可跳过此步。

```bash
unzip rehearsal_example.zip
mkdir -p data
mv -T data_example/robodojo data/robodojo
```

```text
data/robodojo/
├── training/rollout/
│   ├── meta/                  info.json、tasks.parquet、episodes/
│   ├── data/                  Parquet 格式的逐帧数据
│   └── videos/                cam_high、cam_left_wrist、cam_right_wrist
└── rubric/
    ├── windows.json           rollout 起点和子任务引用
    └── rubrics.json           每个引用的子任务模板一份 rubric
```

解压后按[训练指南](running.zh-CN.md#第一次运行)运行。

## RoboDojo 离线数据

每个 `training/<source>/` 目录对应一份 25 Hz 的 LeRobot v3 数据。toy 设置 `offline_data.sources: [rollout]`。自定义配置可选择 `expert`、`rollout` 或两者，各来源的 episode 独立编号。加载器只读取 `split: train`、`base_task` 在任务列表中且没有 `excluded_reason` 的 episode。

| 输入 | 约定 |
| --- | --- |
| `meta/tasks.parquet` | 通过 `task_index` 查找任务指令。rollout 数据使用 `__index_level_0__` 列，专家数据使用 `task` 列 |
| `meta/episodes/` | 来源内的 episode 编号、长度、数据及视频文件位置，各相机的起始时间戳 |
| `observation.images.*` | `cam_high`、`cam_left_wrist` 和 `cam_right_wrist` 的 RGB 视频 |
| `observation.state`、`observation.state.native` | 策略读取 14 维关节和夹爪状态，世界模型读取 16 维末端执行器状态 |
| `action.commanded` 或 `action` | 分别对应 rollout 和专家数据中的关节目标。历史动作需通过 `action_valid` 检查 |
| `action.eef_target_pose_xyzw`、`action.step_delta_eef_legacy` | 构建世界模型历史时使用的录制末端目标和夹爪值 |

`robodojo_windows` 文件用 `<source>/<episode_index>` 标识 episode。每个窗口包含起始帧 `frame` 和子任务 `subtask`，子任务包括 `key`、`goal`、`hands`、`object`。toy 使用两个 20 步的块，因此加载器跳过锚点之后不足 40 帧的起点。`robodojo_toy` 将录制锚点和之后生成的 39 帧作为评分输入，每帧拼接三路视角。奖励模型只接收图像、任务指令、目标和 rubric 条目，提示词中不包含录制动作或夹爪测量值。

`subtask.key` 在 `robodojo_rubric_set` 中选取对应的模板。每个模板包含一项硬性标准，评分锚点为二值。[toy 协议](../configs/reward_model/protocols/robodojo_toy.yaml) 要求对整个窗口给出 0、1 或 2 的总评分，模板中的二值锚点保持不变。若 `rubrics.json` 声明了 `protocol.name`，它必须与去掉扩展名的协议文件名一致，示例中为 `robodojo_toy`。切换协议时请使用匹配的评分模板和检查点。

## RoboCasa 离线数据

### Episode（LeRobot v3）

`rollout/` 是一个 [LeRobot v3](https://github.com/huggingface/lerobot) 数据集，以 20 fps 录制。每条 episode 在 `data/` 中每帧占一行，在 `videos/` 中每路相机一个 MP4 文件。Rehearsal 读取的特征如下：

| 特征 | 类型 | 含义 |
| --- | --- | --- |
| `observation.images.left`、`.right`、`.wrist` | 视频，256 × 256 × 3 | 三路相机画面 |
| `observation.state` | float64 [16] | 世界模型作为条件的机器人原生状态 |
| `observation.state.policy` | float32 [16] | 策略看到的机器人状态 |
| `action` | float64 [12] | 指令动作（OSC，12 维） |
| `action.osc` | float64 [12] | 实际执行的动作，即世界模型的历史动作 |
| `prompt` | 字符串 | 任务指令 |
| `episode_index`、`frame_index`、`index`、`timestamp`、`task_index` | 整数 / 浮点数 | LeRobot 的标准索引 |

`meta/info.json` 里有一个 `rehearsal` 块，指明哪一列是策略状态：

```json
"rehearsal": {
  "format": "robocasa_mixed_osc12_v1",
  "policy_state_feature": "observation.state.policy"
}
```

`meta/episodes/` 中每一行描述一条 episode：它的长度 `length`、帧和视频存放的位置（`data/*`、`videos/<camera>/*`），以及它来自哪个任务（`source_task`、`source_episode_index`）。

### 奖励窗口（`windows.json`）

奖励窗口是录制 episode 中的一段 40 步区间，由 rubric 奖励模型来评判。窗口的第一帧同时也是一条想象 rollout 的起点。窗口按 episode 分组，以 `rollout/` 中的 episode 编号为键：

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

| 字段 | 含义 |
| --- | --- |
| `frame`、`window_end` | 窗口的第一帧和最后一帧（录制帧的编号） |
| `official_name`、`stage` | 窗口覆盖的子任务及其所处阶段 |
| `goal` | 子任务在这个窗口里应当达成的目标 |
| `rubric_id` | `rubrics.json` 中为这个窗口打分的 rubric |

`windows_train.json` 格式相同，只保留了适合作为训练起点的窗口（经过人工审核的关键帧）。

### Rubric（`rubrics.json`）

每个子任务阶段一份 rubric，以 `rubric_id` 为键。rubric 列出硬性标准（子任务是否取得进展）和软性标准（完成得好不好），每条标准都附有评分锚点，告诉奖励模型每个分数对应什么样的表现：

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

请使用同一次导出的窗口、评分模板和奖励模型。以上例子对应外部协议 `my_rubric.yaml`。分数的汇总方式由协议规定。使用 `weighted_sum` 且权重分别为 1 和 `soft_weight` 时，窗口奖励等于硬性得分加上 `reward_model.soft_weight` 乘以软性得分。

稀疏奖励也支持每隔 `offline_data.anchor_stride` 帧录制数据取一个起点（`offline_data.sampling=uniform_anchors`）。

## BAJIE 录制数据

Rehearsal 不附带任何 BAJIE 数据集；这里描述的是 `rehearsal/embodiments/bajie/contexts.py` 读取的目录结构。`offline_data.root`（`paths.bajie.data`）下每个任务一个 [LeRobot v3](https://github.com/huggingface/lerobot) 数据集，目录名就是 `offline_data.tasks` 中的任务名；rubric 奖励用的窗口和 rubric 放在它旁边：

```text
data/bajie/
├── recordings/
│   ├── pass_cola/                            一个任务的 LeRobot v3 数据集
│   │   ├── meta/
│   │   │   ├── info.json                     codebase_version v3.0，fps 20，特征
│   │   │   ├── tasks.parquet                 task_index、task（任务指令）
│   │   │   └── episodes/chunk-000/file-000.parquet   每个 episode 一行
│   │   ├── data/chunk-000/file-000.parquet   每帧一行
│   │   └── videos/
│   │       ├── observation.images.head/chunk-000/file-000.mp4 ...
│   │       └── observation.images.right_wrist/chunk-000/file-000.mp4 ...
│   └── collect_doll/ ...
└── rubric/
    ├── windows.json                          奖励窗口（bajie_windows）
    └── rubrics.json                          每个子任务模板一条 rubric（bajie_rubric_set）
```

| 特征 | 类型 | 含义 |
| --- | --- | --- |
| `observation.images.head`、`.right_wrist` | 视频 | 两路相机画面，20 fps；读取时缩放到 `offline_data.image_size` |
| `observation.state.native` | float32 [28] | 原生状态，顺序与 Saros 附属配置文件一致（见下文） |
| `action` | float32 [11] | 录制的指令，顺序与策略一致（见下文）；也是世界模型的历史动作行 |
| `episode_index`、`frame_index`、`task_index` | int | LeRobot 标准索引；每帧的 `task_index` 指向 `meta/tasks.parquet` 中的任务指令 |

原生状态依次是 `arm_base_link` 中的 `right_eef_position`（3 维，米）和 `right_eef_orientation`（4 维，`[x, y, z, w]` 四元数）、`right_gripper`（1）、`right_joint_position`（6）、`right_joint_velocity`（6）、`body_velocity`（3）、`body_angular_velocity`（1）、`body_height`（1）、`body_height_velocity`（1）、`head_camera_pitch`（1）和 `head_camera_pitch_velocity`（1）。机器人导出的 H5 文件把这些信号命名为 `observation.state.*`，其中末端执行器位姿 `right_ee_pose` 的顺序是 `[x, y, z, qw, qx, qy, qz]`：转换时要把 `qw` 挪到最后。

动作依次是 `action.right_joint_position` 中的六个关节目标（绝对值，弧度）、`action.right_gripper`、底盘前进速度（`action.body_velocity[0]`）、偏航角速度（`action.body_angular_velocity`）、`action.body_height_velocity` 和 `action.head_camera_pitch_velocity`，与观测记录在同一帧。

`meta/episodes/` 中每一行按 LeRobot v3 的方式描述一个 episode：`episode_index`、`length`、帧所在的位置（`data/chunk_index`、`data/file_index`）以及视频所在的位置（`videos/observation.images.<camera>/chunk_index`、`file_index`、`from_timestamp`）。一个 episode 记作 `<task>/<episode_index>`，它的锚点记作 `<task>/<episode_index>@<frame>`。

窗口文件沿用 RoboDojo 的格式，名字换成 `bajie_windows`，episode 的键为 `<task>/<episode_index>`：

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

rubric 文件（`bajie_rubric_set`）以模板 ID 为键，每个子任务模板一条 rubric。每条 rubric 有一个 HARD 标准，评分锚点只有 0 和 1。请将 `reward_model.protocol` 指向 BAJIE 检查点配套的协议文件。

## Unitree G1-D 录制数据

`offline_data.tasks` 填任务名，省略 `_clean`。每个任务对应一份 `data/unitree/<task>_clean/manifest.json`，其中的路径相对于该任务目录。下面是一条 episode 的例子。

```json
{"task":"collect_cup","episodes":[{"path":"episodes/episode-1.h5","frame_count":200,"success":true}]}
```

HDF5 文件以 20 Hz 录制，属性 `task_text` 保存指令。`cameras/{head_left,head_right,wrist_left,wrist_right}` 逐帧保存 JPEG 或 PNG 字节。下列数据集的首维都是帧号。

| 内容 | 数据集及每帧维度，按拼接顺序排列 |
| --- | --- |
| 原生状态，20 维 | `joint_states` (14)、`gripper_state` (2)、`lift_height` (1)、`waist_state` (2)、`waist_pitch_velocity` (1) |
| 录制命令，21 维 | `actions` (14)、`gripper_action` (2)、`agv_cmd` (3)、`waist_pitch_action` (1)、`waist_pitch_action_velocity` (1) |

历史命令只取到锚点前一行。历史动作的升降高度取自命令同一行的 `lift_height`。锚点行只读取一项命令 `waist_pitch_action`，用来保持腰部俯仰目标。

`data/unitree/rubric/` 下的 `windows.json` 和 `rubrics.json` 沿用上面 BAJIE 的模板和校验规则。格式名分别为 `unitree_windows` 和 `unitree_rubric_set`。请提供 Unitree 检查点配套的协议文件。`episodes` 的键为 `<task>/<去掉 .h5 的文件名>`，上例为 `collect_cup/episode-1`。按 Unitree G1-D 的 40 步推演长度，窗口起始帧需满足 `0 ≤ frame` 且 `frame + 40 < frame_count`，均匀采样也遵守相同限制。

## Aloha 奖励窗口

Aloha 的 rubric 奖励（`realworld_rubric`）读取放在录制数据旁边的两个文件（`paths.realworld.windows`、`paths.realworld.rubrics`），格式沿用 RoboDojo 的，只是换成了 Aloha 的名字。窗口文件（`realworld_windows`）中 episode 的键为 `<directory>/<episode_index>`：即 `offline_data.task_sources` 中的来源目录，以及 episode 在该目录中的序号。

```text
data/aloha/
├── cover_pencap/ ...                         LeRobot v3 来源目录
└── rubric/
    ├── windows.json                          奖励窗口（realworld_windows）
    └── rubrics.json                          每个子任务模板一条 rubric（realworld_rubric_set）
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

rubric 文件（`realworld_rubric_set`）和 RoboDojo、BAJIE 的一样，每个子任务模板一条 rubric，使用 Aloha 检查点配套的协议文件。窗口的起始帧必须在所属 episode 的最后一帧之前。

## 使用自己的数据

默认将各本体的数据目录放在 `data/` 下。若数据另存于其他位置，可用 `REHEARSAL_DATA_ROOT` 指定其根目录。使用 RoboDojo 时，也可以通过 Hydra 单独覆盖 `paths.robodojo.data`、`paths.robodojo.windows` 和 `paths.robodojo.rubrics` 等条目。请在 `embodiments.robodojo.offline_data` 下按录制数据设置 `tasks` 和 `sources`。没有窗口和 rubric 时，可选择稀疏奖励，在同一节设置 `sampling: uniform_anchors` 和 `windows_path: null`。

换一个机器人，就需要一个本体模块来读取它的录制数据，并描述它的观测、状态和动作约定；RoboDojo 和 Aloha（`rehearsal/embodiments/`）就是两个双臂机器人的完整示例，BAJIE 则是一台单臂移动机器人的示例。
