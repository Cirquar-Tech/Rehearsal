# 本体

[English](embodiments.md) | 简体中文

本体（embodiment）描述一台机器人的各种约定：录制的 episode 如何组织、有哪些相机、原生状态是什么、策略的状态空间和动作空间，以及策略动作如何转换成各个世界模型训练时使用的动作。可以选择下表中的五个内置本体，也可以[从自己的 Python 包接入新机器人](#新增一个本体)。

| 本体 | RoboCasa | RoboDojo | Aloha | BAJIE | Unitree G1-D |
| --- | --- | --- | --- | --- | --- |
| 机器人或机械臂型号 | PandaOmron | ARX-X5 | ARX-X5 | BAJIE | Unitree G1-D |
| 硬件配置 | 仿真移动机械臂 | 固定基座双臂 | 真实双臂机器人 | 真实单臂移动机器人 | 双臂移动机器人，配备 Dex1 夹爪 |
| `env_type` | `robocasa` | `robodojo` | `realworld` | `bajie` | `unitree` |
| Saros `domain` | `robocasa_panda_omron` | `robodojo_arx_x5` | `aloha_arx_x5` | `bajie` | `unitree_g1d_dex1` |
| GigaWorld-1 `domain` | `robocasa_osc12` | `robodojo_arx_x5` | `aloha_arx_x5` | — | — |
| 默认 URDF 文件 | — | `ARX-X5.urdf` | `ARX-X5.urdf` | `BAJIE.urdf` | `Unitree-G1-D.urdf` |
| 包 | `rehearsal/embodiments/robocasa/` | `rehearsal/embodiments/robodojo/` | `rehearsal/embodiments/aloha_realworld/` | `rehearsal/embodiments/bajie/` | `rehearsal/embodiments/unitree/` |
| 类 | `RoboCasaEmbodiment` | `RoboDojoEmbodiment` | `AlohaRealWorldEmbodiment` | `BAJIEEmbodiment` | `UnitreeEmbodiment` |
| 配置组 | `configs/embodiment/robocasa.yaml` | `configs/embodiment/robodojo.yaml` | `configs/embodiment/aloha_realworld.yaml` | `configs/embodiment/bajie.yaml` | `configs/embodiment/unitree.yaml` |
| 数据 | LeRobot v3 rollout episode | LeRobot v3 专家与 rollout episode，train 划分 | LeRobot v3 录制数据，每个任务一个或多个来源 | LeRobot v3 录制数据，每个任务一个目录 | HDF5 录制数据 |
| 相机 | `left`、`right`、`wrist` | `cam_high`、`cam_left_wrist`、`cam_right_wrist` | `head`、`left_wrist`、`right_wrist` | `head`、`right_wrist` | `head_left`、`head_right`、`wrist_left`、`wrist_right` |
| 策略动作 | 原始 OSC12（`osc12`） | 关节目标（`joint14`） | 关节目标（`joint14`） | 关节目标和本体指令（`joint11`） | 双臂、夹爪、底盘与升降目标（`unitree19`） |
| 策略状态 | 手部 body 状态，16 维 | 关节，14 维 | 关节，14 维 | 关节、夹爪和本体状态，11 维 | 关节、夹爪、腰部和升降，19 维 |
| 原生状态 | grip site 状态，16 维 | 末端执行器状态，16 维 | 关节，14 维 | 末端执行器、关节和本体状态，28 维 | 策略状态各量及腰部俯仰角速度，20 维 |
| 动作空间 | `osc12`、`executed_osc12` | `joint14`、`eef_world16` | `joint14`、`eef_world16` | `joint11`、`eef_body12` | `unitree19` |
| 模拟器 | 有（仅用于评估） | 无 | 无 | 无 | 无 |
| rubric 奖励 | `RoboCasaRubricRewardModel`（只读图像） | `RoboDojoRubricRewardModel`（只读图像） | `AlohaRealWorldRubricRewardModel`（只读图像） | `BAJIERubricRewardModel`（只读图像） | `UnitreeRubricRewardModel`（只读图像） |

RoboDojo 和 Aloha 都使用 ARX-X5 机械臂，分别从[各自的模型目录](../configs/paths/default.yaml)加载 `ARX-X5.urdf`。两者的原生状态布局和夹爪单位不同。

## 夹爪单位

| 本体 | 世界模型中的单位标识 | 含义 |
| --- | --- | --- |
| RoboCasa | `meter`（状态）、`minus1_open_plus1_close`（指令） | 夹爪关节位置以米为单位，指令 −1 表示张开，+1 表示闭合 |
| RoboDojo | `normalized_gripper_opening_0_1` | 归一化到 0 至 1 的夹爪开度 |
| Aloha | `native_gripper_position` | 机器人 SDK 的原生位置值，运动学转换时原样保留，不裁剪 |
| BAJIE | `native_gripper_ratio` | 右臂夹爪的原生比例值 |
| Unitree G1-D | `normalized_open_fraction` | 两个 Dex1 夹爪各自的归一化开度 |

除 RoboCasa 外，每个本体的夹爪状态和指令使用同一单位。加载 Aloha 和 BAJIE 检查点前，请核对配套配置中 `state.fields` 和 `action.fields` 各夹爪字段的 `unit`。Aloha 保存的策略和世界模型状态也会记录该单位。只改标识不会把位置值转换为比例值。

## 共同约定

**观测。** 各组件之间交换的都是 `rehearsal/core/observation.py` 中定义的观测格式：按相机名组织的 `images`（uint8 RGB，每路相机保持产生它的一方输出的尺寸）、本体原生状态空间中的 `states`、任务指令、可选的子任务描述，以及各组件私有的 `extras`。观测不会为某个特定的使用方做预处理：世界模型、策略、奖励模型和 critic 各自按名字挑选相机，并缩放出自己的副本。相机名来自 LeRobot 的 `observation.images.<name>` 或 Unitree G1-D HDF5 的 `cameras/<name>`。

**策略状态。** `Embodiment.policy_states` 把原生状态映射到策略的状态空间，录制的观测和生成的观测都一样处理。

**动作。** 上下文中的动作都保存在策略的动作空间里，录制的和生成的都一样。每个后端在 `WorldModelSpec.action_space` 中声明本体 `action_spaces` 支持的一个输入空间。`Embodiment.action_converter(space, model_cfg)` 返回从策略动作到这个空间的纯映射。它只读取动作，不在块之间携带状态，所有采用同一动作空间的世界模型都会拿到相同的数据行。需要用到分支状态的编码（比如把目标表示为相对于当前末端执行器位姿的量）属于世界模型针对这个本体的适配器（见 [world-models.zh-CN.md](world-models.zh-CN.md#与本体的约定)）。

**起点。** 对所有本体，`offline_data.sampling` 决定锚点的选取方式（`rehearsal/data/anchors.py`）：`uniform_anchors` 每隔 `offline_data.anchor_stride` 帧录制画面设一个起点（默认 20），`windows` 则从 `offline_data.windows_path` 列出的帧开始。无论哪种方式，起点之后都必须留出足够容纳整条 rollout 的帧数（`env.train.max_steps_per_rollout_epoch`，示例中为 40，即两个 20 步的块）。有多个任务时，默认采样器先均匀抽一个任务，再均匀抽它的一个锚点。每个锚点都有一个稳定的键（`<episode>@<frame>`），数据重新编号后依然有效。数据格式和窗口文件见 [data.zh-CN.md](data.zh-CN.md)。

**时间上限。** 每个上下文都带有上下文来源根据录制 episode 算出的时间上限，以及从 episode 第 0 帧起已经过去的步数；分支在到达上限的那个块结束时被截断。各本体都设置了 `env.train.max_episode_steps: 0`，让只有这些按 episode 计算的上限生效。episode 的时间上限与分支的块预算（`env.train.max_imagined_chunks_per_episode`）是两回事。

**长时记忆历史。** `offline_data.history_frames` 大于 0 时（GigaWorld-1），不在第 0 帧的上下文还会携带锚点之前最多这么多帧录制画面，以及 episode 的第 0 帧。

## RoboCasa

在 RoboCasa 中，PandaOmron 移动机械臂在仿真厨房中执行任务。LeRobot v3 格式的 rollout episode 以 20 fps 录制三路 256 × 256 的画面。各个字段见 [data.zh-CN.md](data.zh-CN.md#robocasa-离线数据)。每个分支的时间上限就是它来源 episode 的录制长度。Rubric 奖励要求从奖励窗口出发（`sampling: windows`）。使用稀疏奖励时，可以设置 `sampling: uniform_anchors` 和 `windows_path: null` 等间隔采样。

**动作。** 策略输出原始的 OSC12 控制器输入：末端执行器的平移和旋转向量、夹爪（第 6 通道）、底座和躯干，以及控制模式（第 11 通道）。模拟器的 gym 封装在发送夹爪和模式时，小于 0.5 的值发 −1，否则发 +1；`executed_osc12`（`rehearsal/embodiments/robocasa/actions.py`）施加同样的规则，因此每个世界模型看到的都是模拟器实际会执行的数据行。录制的历史使用实际执行的 `action.osc` 列。

**状态。** 原生状态（`observation.state`，也就是世界模型预测的内容）包括：相对于底座的末端执行器位置和四元数（grip site）、底座在世界坐标系中的位置和四元数，以及两根手指的位置。策略读取的则是手部 body 的朝向：数据集在 `meta/info.json` 中声明了 `observation.state.policy` 时直接读取它，否则对原生状态施加一个固定旋转（`poses.py` 中的 `native_to_policy_state`）。底座只绕竖直轴转动，所以预测出的底座四元数会根据其航向角重建（`yaw_only_base`）；Saros 适配器会做这一步，GigaWorld-1 配置组把它设为 `state_transform`。

**世界模型的动作锚定。**

| 世界模型 | 动作空间 | 模型收到的内容 |
| --- | --- | --- |
| Saros | `executed_osc12` | 由实际执行的数据行累积出的末端执行器位姿增量，相对于这个块最后一帧条件画面（位置、6D 旋转、夹爪、底座和躯干、模式，共 15 个值），用 `rehearsal/world_models/saros/core/data/osc_cumulative.py` 中的 `encode_osc_cumulative_actions` 编码，也就是它训练时所用的编码器。历史数据行也换算到同一个参考系 |
| Cosmos3 | `executed_osc12` | 实际执行的数据行本身，加上当前的原生状态 |
| GigaWorld-1 | `executed_osc12` | 实际执行的数据行本身，加上作为条件的原生状态；它的渲染器从当前状态出发绘制这些动作 |

**奖励。** `robocasa_sparse` 为每一帧生成画面判断任务是否成功。`robocasa_rubric` 只根据左、右和腕部三个视角的图像评判每个 40 步窗口，夹爪运动也由模型从画面判断。RoboCasa 是唯一支持模拟器评估的内置本体（见 [simulator-evaluation.zh-CN.md](simulator-evaluation.zh-CN.md)）。

## RoboDojo

RoboDojo 使用两条 ARX-X5 机械臂，以 LeRobot v3 格式录制专家演示和策略 rollout。Rehearsal 只读取所选任务中划入 `train` 且没有 `excluded_reason` 的 episode。`expert` 和 `rollout` 两个来源（`offline_data.sources`）分别为各自的 episode 编号。专家视频和 rollout 视频的尺寸不同，所以每一帧在读取时都会缩放到 `offline_data.image_size`（PIL 双线性插值）。附属配置文件以 25 fps 运行。每个分支的时间上限就是它来源 episode 的录制长度。RoboDojo 没有模拟器，所以 `runner.eval_at_start` 和 `runner.imagined_eval_interval` 必须保持关闭。

**策略。** π0.5 策略在关节空间中输出动作：14 个值，每只手臂六个关节加一个夹爪。它的 OpenPI 变换负责处理关节增量；它返回的动作是绝对关节目标。录制的历史对 rollout episode 读取 `action.commanded`，对专家 episode 读取 `action`。

**状态。** `states` 中是关节（14 维），来自录制数据或解码结果。世界模型预测的原生末端执行器状态（每只手臂：位置、朝向四元数、夹爪开合）保存在 `extras.robodojo_native_eef` 中。

**世界模型的动作锚定。** 正运动学计算使用 `ARX-X5.urdf` 中的 ARX-X5 几何参数和附属配置文件中的基座变换，将关节目标转换为世界坐标系中的末端执行器目标。这些目标再表示为相对于分支最后观测到的末端执行器位姿的量，每只手臂包括位置、6D 旋转和夹爪（共 20 个值）。Saros、Cosmos3 和 GigaWorld-1 都接收 `joint14`，三个适配器共用 `rehearsal/embodiments/robodojo/feedback.py` 完成这两步。第一个块录制的历史使用 `action.eef_target_pose_xyzw` 中预先算好的目标。GigaWorld-1 还会收到当前位姿作为参考。

**IK 反馈。** 策略读取的是关节，世界模型预测的却是末端执行器位姿。每个预测出的位姿都通过带约束的逆运动学转换成关节状态，逐个分支、逐帧求解，以分支上一帧的关节作为初值，并受 URDF 关节限位的约束。设置在 `world_model_env.model.ik` 下：

| 键 | 默认值（`configs/wm/adapters/robodojo.yaml`） | 含义 |
| --- | --- | --- |
| `position_tolerance` | 0.03 | 可接受的最大位置残差，单位米 |
| `rotation_tolerance` | 0.15 | 可接受的最大旋转残差，单位弧度 |
| `max_joint_step` | 1.0 | 每帧关节的最大变化量，单位弧度 |
| `max_nfev` | 100 | 每次求解的函数求值次数 |
| `max_restarts` | 8 | 求解失败后再尝试的确定性初值个数 |
| `on_failure` | `truncate` | `raise` 停止 rollout 并输出诊断信息；`truncate` 保留最接近的有界解，并在这个块结束时截断分支 |

被截断的块仍然会被打分。格式错误的预测（非有限值、全零四元数）总是直接报错。残差保存在 `extras.robodojo_ik_residual` 中，每次更新都会报告 `perf/rollout/world_model/ik_failed_branches`、`ik_position_residual_max` 和 `ik_rotation_residual_max`。

**奖励。** [toy 协议](rewards.zh-CN.md#协议文件) 从 [RoboDojo 数据](data.zh-CN.md#示例数据)的奖励窗口开始推演，使用头部和左右腕部三个视角对每个 40 帧窗口给出总评分。`robodojo_rubric` 和 `robodojo_sparse` 分别对窗口和单帧打分，均需提供外部协议。

## Aloha

Aloha 使用两条 ARX-X5 机械臂。录制数据采用 LeRobot v3 格式，RGB 画面直接嵌在 Parquet 文件中。请在 `offline_data.task_sources` 中为每个任务列出一个或多个来源，每个来源包含 `directory` 和 `expected_episodes`。目录和 episode 序号共同确定一个 episode。三路视角保持原生的 480 × 640 尺寸（`offline_data.native_view_size`）。没有模拟器。

**策略。** π0.5 策略在关节空间中输出动作：14 个值，每只手臂六个关节加一个夹爪，左臂在前。录制的历史读取 `action` 列。

**状态。** 原生状态就是 14 个关节位置，世界模型直接预测它；策略读取的也是这些关节。

**世界模型的动作锚定。** `eef_world16` 是指令关节通过 URDF 正运动学得到的末端执行器位姿，每只手臂为 `[x, y, z, qw, qx, qy, qz, gripper]`，位于这只手臂的基座坐标系中。三个世界模型都声明 `eef_world16`；它们的适配器把目标表示为相对于分支当前关节正运动学结果的量，共 20 个值（`rehearsal/embodiments/aloha_realworld/anchoring.py`，三个适配器共用）。URDF（`world_model_env.model.realworld_urdf_path`）需要与训练时所用机械臂的几何结构一致。GigaWorld-1 还会收到当前位姿作为参考。

**时间上限。** 成功的录制 episode 没有时间上限；失败的 episode 以它自己的录制长度为上限，从锚点那一帧开始计算。

**奖励。** `realworld_sparse` 为每一帧生成画面判断任务是否成功。`realworld_rubric` 只凭三路画面评判 40 步的窗口。它的 rubric 文件和窗口文件沿用 RoboDojo 的格式，只是换成了 Aloha 的名字（`realworld_rubric_set`、`realworld_windows`），episode 的键为 `<directory>/<episode_index>`（见 [data.zh-CN.md](data.zh-CN.md#aloha-奖励窗口)）。它要求 `offline_data.sampling: windows` 和 `env.train.max_steps_per_rollout_epoch: 40`。请提供 Aloha 奖励检查点配套的协议。

## BAJIE

BAJIE（八界）是一台真实世界中的移动机器人：一只右臂（六个关节加一个夹爪），一个能前进和转向的底盘，一个调节身体高度的升降机构，以及一个能俯仰的头部相机。它以 20 Hz 录制，带一路头部相机和一路右腕相机。录制数据是 LeRobot v3 数据集，`offline_data.root` 下每个任务一个目录（见 [data.zh-CN.md](data.zh-CN.md#bajie-录制数据)）；任务目录和 episode 序号共同确定一个 episode（`<task>/<episode_index>`）。每一帧在读取时都缩放到 `offline_data.image_size`（即世界模型的 240 × 320，PIL 双线性）。每个分支的时间上限是它来源 episode 的录制长度。BAJIE 没有模拟器。Saros 内置了 BAJIE 适配器。若要使用 Cosmos3 或 GigaWorld-1，需要提供[外部条目](#cosmos3-和-gigaworld-1)和匹配的检查点。

**策略。** BAJIE 策略读取 state11（六个关节、夹爪、底盘前进速度和偏航角速度、身体高度、头部俯仰角）以及头部和右腕两路画面；它的左腕输入是一张全黑图像，图像掩码设为 False，模型不会使用它。策略输出 action11：六个关节目标、夹爪、底盘前进速度和偏航角速度、升降速度以及头部俯仰速度。它的 OpenPI 变换先把关节目标编码成相对当前关节的量，采样后再解码回来，因此策略返回的是绝对关节目标。状态用分位数归一化；动作按各自的有界最小值和最大值解码（统计量旁边的 `action_normalization.json`）。夹爪就是录制的 `right_gripper` 值，与世界模型的夹爪指令是同一个量。

**状态。** 世界模型预测的原生状态（`extras.bajie_native_state`）有 28 个值，顺序与 Saros 附属配置文件一致：`arm_base_link` 中的末端执行器位置和 `[x, y, z, w]` 四元数、夹爪、六个关节位置和六个关节速度、底盘速度（3 维）和偏航角速度、身体高度及其速度、头部俯仰角及其速度。`states` 中是策略的 state11，直接从原生状态里取出，不需要逆运动学。

**世界模型的动作锚定。** `eef_body12` 是关节目标对应的末端执行器位姿 `[x, y, z, qw, qx, qy, qz]`（位于 `arm_base_link` 中），后面接夹爪和四个本体指令。位姿由 URDF 链 `arm_base_link` → `joint1` … `joint6` → `arm6_link` → `gripper_link` → `objects_link` 的正运动学算出（`world_model_env.model.bajie_urdf_path`）；`objects_link` 就是录制数据中的末端执行器坐标系，对录制的关节指令做正运动学能复现录制的指令位姿。Saros 适配器（`rehearsal/embodiments/bajie/saros_adapter.py`）把位姿表示为相对于块中最后一个条件帧观测到的末端执行器位姿的量（位置、6D 旋转和目标夹爪），历史行和未来行用同一个参考，并按字段名填写附属配置文件中的动作字段：`body_velocity` 为 `[前进速度, 0, 0]`，`body_yaw_velocity` 为偏航角速度。附属配置文件中没有记录 URDF，所以只检查这条运动链。

**升降和头部俯仰。** 附属配置文件里没有升降和头部俯仰指令时，策略输出的升降速度和头部俯仰速度会被丢弃：想象中的机器人既不会升降身体，也不会俯仰头部相机；训练仍然会更新这两个输出，尽管它们对 rollout 没有任何影响。如果附属配置文件加入了 `body_height_velocity` 或 `head_camera_pitch_velocity` 动作字段，它们会自动由策略的输出填写，无需改代码。

**时序和图像。** Rehearsal 对世界模型的每一帧执行一个策略动作。请核对策略训练时的动作频率与世界模型帧率是否一致，并在策略对图像做补边缩放前，比较录制画面与生成画面的宽高比。

**奖励。** `bajie_sparse` 根据两路画面为每一帧判断任务是否成功。`bajie_rubric` 只凭两路画面评判 40 步的窗口；它的 rubric 文件和窗口文件沿用 RoboDojo 的格式，只是换成了 BAJIE 的名字（`bajie_rubric_set`、`bajie_windows`）。请提供 BAJIE 奖励检查点配套的协议。

## Unitree G1-D

π0.5 策略按 `[0..6, 14, 7..13, 15, 17, 18, 16]` 读取原生状态。每只手臂的七个关节后紧跟对应夹爪，最后三项是腰部偏航角、腰部俯仰角和升降高度。策略动作的最后一维是绝对升降高度。

适配器以实测升降高度（米）为保持目标。想象 rollout 传递前进速度和偏航角速度，升降指令保持为零，即使第 19 维预测值有变化也不驱动升降。腰部沿用锚点的俯仰目标，指令角速度为零。初始历史保留真实下发的升降和腰部指令。这个映射没有实现主动调高控制器。

Saros 和 Cosmos3 都用 `unitree_urdf_path` 指定的 URDF 做正运动学。每个块以最后一帧条件观测为参考，将每只手臂的目标编码为相对位置、6D 旋转和夹爪值。两臂共 20 维，加上 3 维底盘命令、腰部俯仰目标和角速度，共 25 维。首块历史使用录制时真实下发的命令。

策略保留全部 19 维动作。只有前 18 维直接参与块对数概率的计算（`openpi.action_env_dim`）。策略使用左侧头部相机和双腕相机，稀疏奖励和纯图像 Rubric 奖励使用包括右侧头部相机在内的全部四路图像。另见[录制数据](data.zh-CN.md#unitree-g1-d-录制数据)和[模型资产](assets.zh-CN.md)。

## 一次运行里的多个本体

多本体运行（`embodiments`，见 [configuration.zh-CN.md](configuration.zh-CN.md#一次运行里的多个本体)）同时在所有本体上训练一个策略。每个本体保留自己的数据、约定、策略变换、奖励协议和 episode 上限，而每类模型只有一个检查点，同时服务所有本体：

- **世界模型。** 每个副本中的权重供所选本体共享。[联合检查点](world-models.zh-CN.md#联合检查点)必须包含各本体对应的 Saros domain、GigaWorld-1 控制渲染注册项或 Cosmos3 服务协议。Aloha 使用 `aloha_arx_x5`，原生状态为 14 维。RoboDojo 使用 `robodojo_arx_x5`，原生状态为 16 维。两者需要各自的训练注册项和服务协议 ID。
- **一个策略。** 为每个本体提供单独的 [OpenPI 配置](configuration.zh-CN.md#openpi)，各自从共享检查点加载相应的归一化统计量。
- **奖励后端统一。** 所有本体使用同一个奖励后端，各自选择奖励协议。共用 SRT 时，服务只加载一个奖励检查点（见 [rewards.zh-CN.md](rewards.zh-CN.md#一次运行里的多个本体)）。
- **模拟器评估。** 多本体训练时设置 `runner.eval_at_start: false` 和 `runner.imagined_eval_interval: 0`，关闭训练中评估。[独立评估](simulator-evaluation.zh-CN.md)时用 `--embodiment <名字>` 选择配有模拟器的本体，策略仍保留完整的本体配置。
- **指标。** `rollout/<本体>/...`（分支数、块数、组数、得分、episode 结束方式）和 `train/<本体>/...`（分支数、行数、按本体逐行计算的诊断指标）分别记录各本体的结果。[自定义策略损失](algorithms.zh-CN.md#自定义算法函数)返回的标量按全局汇总。
- **保存的数据行。** 策略把每一行都按统一布局保存，按最宽的本体补齐：包含所有本体的相机（某行所属本体没有的相机存为全黑图像）、补到模型 32 维并记下自身宽度的状态、补到最宽本体宽度的动作，以及该行所属的本体。与 Aloha 的行放在一起时，BAJIE 的每一行都多带一张 224 × 224 的全黑图像（约 150 KB）；使用 Qwen critic 时还多带一路空视角的图像块。任务编号按 `(本体, 任务)` 对来编，所以同名任务不会混在一起。OpenPI 保存完整的解码动作，包括 Unitree G1-D 不计入损失的第 19 维。
- **回放。** 保持本体短名和实现一致。OpenPI 按短名排序分配索引，调整 YAML 中的顺序不影响索引。回放时会核对每条保留记录的本体名与索引是否对应。

## 新增一个本体

把机器人代码放进 driver 和各 worker 都能导入的 Python 包。以下配置片段将 `arm_a` 接入 OpenPI 和一个世界模型。请参照 [toy 示例](../examples/robodojo/toy.yaml)补齐数据集、相机、检查点路径、奖励协议和运行参数。

### 本体与策略

`env.train.env_type` 是路由和回放使用的短名。默认的 `embodiment_path: null` 会按短名查找内置本体。指定导入路径后，这份配置会使用外部包里的类。该类的 `name` 必须与短名相同，并且可以无参构造。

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

继承 [Embodiment](../rehearsal/core/embodiment.py)，声明类属性 `name`、`cameras`、`policy_action_dim`、`policy_action_space` 和 `action_spaces`（动作空间名称到行宽的映射），并实现两个读取离线数据的方法。

- `offline_input_roots(cfg)` 列出本体读取的数据目录。
- `build_context_dataset(data_cfg, context_length, rollout_steps)` 返回提供 `anchor_refs()`、`identity` 和 `close()` 的数据集。每个起点对应一个带稳定键的 `AnchorRef`。按下标读取时返回 `WorldModelContext`，包含最近 `context_length` 个观测、它们之间的策略动作、任务指令和 episode 元信息。实现可参考 [RoboDojo](../rehearsal/embodiments/robodojo/embodiment.py)。

如需额外校验，实现 `validate_offline_cfg`。用 `policy_states` 将原生状态转换为策略输入，用 `action_converter` 支持其他动作空间。可按需接入 [rubric 奖励](rewards.zh-CN.md#新增一个奖励模型)和[模拟器评估](simulator-evaluation.zh-CN.md)。

`CONFIG` 是 [OpenPIConfig 实例](configuration.zh-CN.md#openpi)，其 `checkpoint.embodiment` 为 `arm_a`。在 `actor.model.openpi.cameras` 中将图像输入键映射到本体相机。rollout 和训练重算使用相同的映射，也支持 `front` 这样的键名。相机输入和动作、状态及提示词共用存储空间。请避开 `action`、`observation/state`、`embodiment` 等[保留键](../rehearsal/policies/openpi/backend.py)。启用 critic 时还需避开 `critic_` 前缀。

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

`SAROS` 是 [SarosEmbodiment 实例](../rehearsal/world_models/saros/embodiments.py)，其 `embodiment` 为 `arm_a`。该实例声明支持的数据集、动作空间、附属配置校验函数和适配器类的加载函数。`domain` 选择[检查点附属配置](world-models.zh-CN.md#saros)中的条目。将这些设置放在 `wm` 配置组，切换组时就能一并移除旧后端的参数。

### Cosmos3 和 GigaWorld-1

这两个后端沿用相同的插件入口。根据检查点选择对应的配置组，再补齐 `checkpoint_dir`、`cameras` 等[后端设置](world-models.zh-CN.md#配置)。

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

两个条目都要声明 `embodiment="arm_a"`。Cosmos3 使用的 `COSMOS` 是 [CosmosEmbodiment](../rehearsal/world_models/cosmos/adapter.py) 实例，其 `contract_embodiment` 对应服务协议中的 `embodiment`。联合导出需要包含 `contracts.arm_a`。GigaWorld-1 使用的 `GIGAWORLD` 是 [GigaWorldEmbodiment](../rehearsal/world_models/gigaworld/adapter.py) 实例，`domain` 填写 `gigaworld_config.json` 中对应的本体名或数据集名。

### 在多本体运行中复用

在本地 `examples/<本体>/<名称>.yaml` 的 `defaults` 中选择 `/embodiment@embodiments.arm_a: arm_a` 和 `/wm: arm_a_saros`，在 `embodiments.arm_a.offline_data.tasks` 中设置任务列表。接入第二个本体时，将它的配置组放到对应的短名下。只要[共享检查点](world-models.zh-CN.md#联合检查点)能服务所有本体，就可以组合内置和外部本体。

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

每个本体的策略路径和世界模型路径都要指向各自的共享检查点。覆盖路径的方法可参考[双本体 Saros 配置组](../configs/wm/aloha_bajie_saros.yaml)。允许各本体单独设置的参数见[多本体配置说明](configuration.zh-CN.md#一次运行里的多个本体)。

使用 Cosmos3 或 GigaWorld-1 时，在混训 `wm` 配置组的顶层引入后端默认值，再在各自的 `embodiments.<名字>` 下设置 `world_model_env.model.embodiment`。各本体的适配器共用同一个引擎。两个本体交替请求的示例见[混合推理测试](../tests/world_model/test_mixed_inference.py)。
