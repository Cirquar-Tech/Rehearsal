# 配置

[English](configuration.md) | 简体中文

每次运行都对应一份组合好的 [Hydra](https://hydra.cc) 配置。本页说明一个示例是怎么组合出来的，以及主要配置节和配置键的含义。默认值以 YAML 文件为准：`configs/base.yaml` 及其配置组里写有全部默认值，代码直接按原样读取这些键。键背后的组件分别在 [algorithms.zh-CN.md](algorithms.zh-CN.md)、[world-models.zh-CN.md](world-models.zh-CN.md)、[rewards.zh-CN.md](rewards.zh-CN.md)、[embodiments.zh-CN.md](embodiments.zh-CN.md) 和 [architecture.zh-CN.md](architecture.zh-CN.md) 中介绍。

## 配置如何组合

[`robodojo/toy`](../examples/robodojo/toy.yaml) 直接选择以下配置组，最后通过 `_self_` 应用本文件中的取值。

```yaml
# @package _global_
defaults:
  - /base
  - /embodiment@embodiments.robodojo: robodojo
  - /wm: robodojo_saros
  - /reward_model: robodojo_toy
  - /algorithm: grpo
  - _self_

embodiments:
  robodojo:
    offline_data:
      tasks: [fold_clothes, stack_blocks]
      sources: [rollout]
      sampling: windows
      windows_path: ${paths.robodojo.windows}
```

每次运行都需要非空的 `embodiments` 映射。即使只有一个本体，也要通过 `@embodiments.robodojo` 这样的 Hydra 包名将配置组放到对应的路由名下，路由名必须与 `env.train.env_type` 一致。迁移旧的平铺配置时，为配置组加上包名，把本体专用的覆盖项移到该名字下。在示例 YAML 中，共享默认值放在顶层，本体内的设置优先。

`rehearsal/examples.py` 组合示例时会把 `configs/` 加进 Hydra 的搜索路径，这也是为什么配置组都写成以 `/` 开头。

`configs/base.yaml` 本身又引入了策略的默认值（`model/pi0_5`，放在 `actor.model`）、训练端选项（`training_backend/fsdp`，放在 `actor.fsdp_config`）、权重同步（`weight_syncer/cuda_ipc`）、episode 元信息（`env/common`，放在 `env.train`）和资产路径（`paths/default`）。

| 配置组 | 选项 | 设置的内容 |
| --- | --- | --- |
| `embodiment` | `robocasa`、`robodojo`、`aloha_realworld`、`bajie`、`unitree` | `offline_data`、`world_model_env.model` 中与本体相关的部分、`env.train`（RoboCasa 还有 `env.eval.simulator`）、`actor.model` 的检查点、动作维度和相机 |
| `wm` | `<机器人>_saros`、`<机器人>_cosmos`、`<机器人>_gigaworld`、`aloha_bajie_saros`、`custom` | 世界模型专用参数、条件长度和历史帧。Aloha 的前缀为 `realworld`，BAJIE 的内置选项是 `bajie_saros`，Unitree G1-D 支持 `unitree_saros` 和 `unitree_cosmos`。 |
| `reward_model` | `robodojo_toy`、`<机器人>_sparse`、`<机器人>_rubric`、`custom` | toy 使用示例协议，其余内置组需为每个本体指定外部协议。`aloha_bajie` 开头的配置组覆盖两个本体。 |
| `reward_model/protocols/` | [`robodojo_toy`](../configs/reward_model/protocols/robodojo_toy.yaml) | 示例协议定义提示词、图像处理方式、回答格式和打分方式。 |
| `algorithm` | `grpo`、`ppo`、`sequence_advantage` | 采样、优势计算、优化和 critic 选择的默认设置 |
| `critic` | `qwen_distributional`、`custom` | 配置 `actor.model.critic`。两套 PPO 配方默认选择 Qwen。 |
| `paths` | `default` | 所有数据和模型路径 |
| `weight_syncer` | `cuda_ipc`、`tensors` | 新权重如何送到 rollout 策略 |

### 运行参数和本体参数

使用 `${...}` 时，表达式写在哪个参数里，就在该参数的作用域内求值。

- **运行参数**在顶层配置中解析一次，可以引用顶层默认值。训练批大小、优化器、采样器、服务布局、`world_model.seed` 和 `world_model_env.total_num_envs` 都属于整次运行。即使每个本体都提供了某个字段，运行参数引用该字段时，顶层也需要有值。
- **本体参数**先合并公共默认值和当前本体的覆盖项，再逐本体解析。它们包括 `env`、`offline_data`、`actor.model`、`reward_model`、`world_model_env.model`、除 `seed` 外的 `world_model`、`rollout.model` 和 `rollout.context.source_args`。其余参数都属于运行参数。

例如，自定义数据源可以将 `rollout.context.source_args.camera_count` 设为 `${world_model.num_images_in_input}`。BAJIE 和 Aloha 混训时，框架调用同一个工厂，分别传入 2 和 3。如果采样器参数使用相同的表达式，它只读取顶层的值。

入口先把 `paths.data_root`、`paths.model_root` 和 `runner.logger.log_path` 固定为绝对路径。`--check-config` 在顶层打印运行参数，在 `embodiments.<名字>` 下打印各本体的生效参数。运行时，driver 对运行参数校验一次，再逐个校验本体参数。训练和独立 rollout 按上述结构将规范化后的配置写入 `config.yaml`。启用 W&B 时会同步相同的运行配置。每份 `config.<名字>.yaml` 将运行参数与该本体的参数合并，与插件获得的完整配置一致。

### 数据集设置

本体配置定义相机和动作协议。在 `embodiments.<名字>` 下填入标记为 `???` 的值，包括 `offline_data.tasks`。RoboCasa 还需设置 `offline_data.expected_episodes`，Aloha 则用 `offline_data.task_sources` 声明各任务的目录和预期轨迹数。toy 通过 `offline_data.sources` 选择 RoboDojo 录制来源，从奖励窗口开始推演。文件格式见[数据](data.zh-CN.md)，自定义配置的方法见[参数覆盖](running.zh-CN.md#参数覆盖)。

### OpenPI

RoboDojo toy 使用唯一内置的配置 `embodiments.robodojo.actor.model.embodiment=pi05_robodojo`。所需文件见[资产说明](assets.zh-CN.md)。

其他检查点需指定 `embodiments.<名字>.actor.model.embodiment=my_pkg.policies:config`，并在 driver 和所有 worker 上安装对应的包。模块属性 `config` 是一个 [OpenPIConfig](../rehearsal/policies/openpi/dataconfig/__init__.py) 实例，包含 OpenPI 的 `TrainConfig` 和 [CheckpointContract](../rehearsal/policies/openpi/contracts.py)。输入输出变换和 `asset_id` 要与训练时一致。`norm_stats` 相对于策略目录的路径应为 `assets/<asset_id>/norm_stats.json`。`CheckpointContract.embodiment` 必须与 `env.train.env_type` 一致。单独配置 `rollout.model.model_path` 时，该目录也要包含每个本体的归一化统计量。独立 rollout 和模拟器评估只校验实际加载的策略目录。OpenPI 优先加载 `actor/model_state_dict/full_weights.pt`，没有该文件时加载 `model.safetensors`。OpenPI 和世界模型的组合示例见[新增一个本体](embodiments.zh-CN.md#新增一个本体)。

### 外部模型

在 Ray 的 driver 和所有 worker 上安装插件包。将对应参数追加到 `bash train.sh` 命令末尾，可同时替换多个组件。

| 组件 | 启动参数示例 |
| --- | --- |
| [策略](architecture.zh-CN.md#策略) | `actor.model.model_type=my_pkg.policy:Backend` |
| [世界模型](world-models.zh-CN.md#新增一个后端) | `wm=custom world_model_env.model.model_type=my_pkg.wm:Backend` |
| [奖励模型](rewards.zh-CN.md#自定义奖励插件) | `reward_model=custom reward_model.type=my_pkg.reward:Backend` |

用 `wm=custom` 或 `reward_model=custom` 替换整个配置组。只改 `model_type` 或 `type` 会保留原配置组的专用参数。新增插件参数时加 `+`，例如 `+reward_model.scale=0.2`。

世界模型的输入输出要满足策略和奖励对动作、相机、状态的要求。本地打分无需 SRT 配置。世界模型 worker 仅在[后端](world-models.zh-CN.md#新增一个后端)声明需要引擎时才启动服务。设置 `rollout.services.world_model.max_concurrency=1` 可让世界模型串行执行合批后的请求。

### 一次运行里的多个本体

如果世界模型的内置插件名与本体短名一致，可以在公共配置里设置 `world_model_env.model.embodiment: ${env.train.env_type}`。例如，使用 Cosmos3 混训 Aloha 和 RoboDojo 时，`config.yaml` 会将 `realworld` 和 `robodojo` 分别保存到各自的 `embodiments.<名字>.world_model_env.model.embodiment`。

通过 Hydra 的包语法将各个 `embodiment` 配置组放入 `embodiments.<名字>`，例如 `/embodiment@embodiments.bajie: bajie`。逐个设置任务列表和策略变换，所有策略都要指向同一份检查点，并选择能服务全部本体的世界模型与奖励模型配置组。

`aloha_bajie_saros` 和 `aloha_bajie_sparse` 配置组使用 `paths.aloha_bajie` 中的共享检查点。请分别在 `embodiments.realworld.reward_model.protocol` 和 `embodiments.bajie.reward_model.protocol` 中设置协议路径。切换到 `custom` 时，该组的公共参数和各本体专用参数会一起移除。

多个本体共用同一模型时，内置后端会检查各本体解析后的参数是否满足共享要求。

| 各本体必须一致 | 允许按本体设置 |
| --- | --- |
| OpenPI 检查点和 `actor.model` 中除 critic 及右栏以外的参数 | `actor.model.action_dim`、`actor.model.embodiment`、`openpi.action_env_dim`、`openpi.cameras`、`openpi_data` |
| Qwen critic 的骨干、`image_size` 等右栏以外的参数 | `critic.views`、`critic.state_dim` |
| 世界模型的检查点、附属配置文件、Wan 资产、服务设置、`world_model.inference_micro_batch_size`、条件长度和预测长度 | `world_model_env.model.embodiment`、检查点中的域、视角、图像尺寸、运动学资产和 `world_model.num_images_in_input` |
| `reward_model.type`、`model`、`server`、`inference_micro_batch_size`、`max_length` | `reward_model.protocol`、`rubrics_path`，以及打分选择（成功阈值、奖励形式、软性权重、归一化） |

未启用 critic 时，OpenPI 跳过整个 `actor.model.critic` 的比较。启用后，由 [critic 后端](algorithms.zh-CN.md#自定义-critic)决定哪些字段必须一致。

实时生成 rollout 时，框架在启动 worker 前检查以下条件。[回放训练](running.zh-CN.md#从保存的-rollout-训练)会跳过生成相关的校验。

- 每个成员以本体命名，且只能设置[本体参数](#运行参数和本体参数)。
- 多个本体混训时要设置 `runner.eval_at_start: false` 和 `runner.imagined_eval_interval: 0`。只有一个本体时可以在训练期间运行模拟器评估。
- 所有本体共用一个世界模型后端，`world_model_env.model.precision` 和 `world_model.inference_micro_batch_size` 也必须一致。内置后端还要求检查点和服务设置一致。Saros 还要求附属配置文件、Wan 资产和时间布局一致。GigaWorld-1 共用 `assets_dir` 和控制渲染注册表。Cosmos3 需要给每个 `env_type` 导出独立协议。见[联合检查点](world-models.zh-CN.md#联合检查点)。
- 所有本体共用一个策略和同一个 rollout 检查点。OpenPI 的模型、动作长度和 token 长度也要一致。
- 各本体分别通过离线配置校验。
- 所有本体使用同一个奖励后端。每个本体可以单独设置本地评分参数。共用 SRT 时检查点、服务配置、请求限制和图像处理方式需一致。图片数量上限取所有协议中的最大值。

锚点键以 `<名字>/` 开头，上下文和样本都保留本体名，OpenPI 按名字排序并从 0 开始分配索引。只有一个本体时也遵循这一规则。恢复训练和回放时请保持本体集合不变。旧版未标注本体的 rollout 和采样器状态需要重新生成。

### 命令行覆盖

可以覆盖共享设置（`runner.max_epochs=1`）、指定本体任务（`'embodiments.robodojo.offline_data.tasks=[stack_blocks]'`），也可以切换配置组（`paths=<name>`、`weight_syncer=tensors`）。见 [running.zh-CN.md](running.zh-CN.md#参数覆盖)。

### 校验

训练进程会在 Ray worker 启动之前检查组合好的配置，出错时报出对应的键：取值不对报 `ValueError`，缺少键则报 OmegaConf 自己的错误。检查的内容包括：

- `env.train.env_type` 与所选内置或外部本体的 `name` 一致。
- 世界模型的条件长度必须等于 `reset_sampler.context_length`，而且策略的一个动作块恰好对应世界模型生成的一个块。
- 生成时 `algorithm.group_size` 为正整数。开启 `algorithm.bootstrap=true` 请求末帧估值时，策略需要价值头。独立 rollout 跳过训练公式。回放用的样本应包含所选训练配方需要的价值记录。
- `rollout.context` 和 `rollout.services.*` 仅接受各自声明的键。插件自行校验本插件的配置。内置插件会校验服务和引擎参数。
- rubric 奖励要求 `offline_data.sampling: windows`，窗口长度等于一个分支的 rollout 长度，所选窗口要能找到对应的 rubric 模板。世界模型必须生成协议指定的相机画面。策略还可能需要世界模型预测状态。

## 一次更新的规模

| 量 | 取值 |
| --- | --- |
| 每次更新的分支数 | `world_model_env.total_num_envs × algorithm.rollout_epoch`（或 `rollout.groups_per_step × algorithm.group_size`） |
| 每次更新的组数 | 分支数 / `algorithm.group_size`（必须整除） |
| 每个分支的块数 | 最多 `env.train.max_imagined_chunks_per_episode`（toy 中为 2）；每个块是一行训练数据 |
| 每遍的优化器步数 | 设置了 `actor.branches_per_step` 时取 `max(1, round(N / actor.branches_per_step))`，否则取 `min(N, max(1, round(R / actor.global_batch_size)))` |
| 每次更新遍历数据的次数 | `algorithm.update_epoch` |
| 单个 rank 上每个微批的行数上限 | `actor.micro_batch_size` |

`N` 和 `R` 分别是过滤后保留的分支数和行数。每一步每个训练 rank 至少需要一个完整分支。每遍有 `S` 步、共 `D` 个 rank 时，需要满足 `N >= S × D`。driver 将分支均分到各步，前 `N % S` 步各多分一个分支。

toy 每次更新请求 16 组、每组 4 个分支，请求数量与 GPU 数量无关。若保留全部 64 个分支且每个分支都有两个块，则共有 128 行。按示例的 `actor.global_batch_size=64` 计算，每遍有两个优化器步。

## 配置节

下表按单个成员解析后的配置列出键名。在运行配置或命令行中修改本体专用设置时，请加上 `embodiments.<名字>.` 前缀。例如，toy 的每轮 rollout 步数设置在 `embodiments.robodojo.env.train.max_steps_per_rollout_epoch`。

### `runner`

| 键 | 默认值 | 含义 |
| --- | --- | --- |
| `max_epochs` | 500 | 总共运行多少次更新（一个 epoch 就是一次策略更新） |
| `float32_matmul_precision` | `high` | 在每个训练、rollout 和评估进程中调用 `torch.set_float32_matmul_precision`；`high` 允许 float32 矩阵乘法使用 TF32 |
| `max_steps` | -1 | 非负时，作为 `max_epochs` 的上限 |
| `save_interval` | 1 | 每隔这么多次更新以及最后一次更新后提交一个检查点；`0` 表示从不保存 |
| `resume_dir` | `null` | 要接着训练的一个已提交的 `global_step_<N>` 目录（见 [running.zh-CN.md](running.zh-CN.md#检查点与续训)） |
| `eval_at_start`、`imagined_eval_interval` | `false`、`0` | 为配有模拟器的本体在第一次更新前、以及每隔 N 次更新做一次评估 |
| `logger.experiment_name` | 由运行配置设置 | W&B 运行名，也是检查点目录名 |
| `logger.project_name` | `rehearsal` | W&B 项目 |
| `logger.logger_backends` | `[tensorboard]` | 默认写入本地 TensorBoard 日志。添加 `wandb` 才会启用 W&B。所有运行都会写入 `metrics.jsonl`。 |
| `logger.wandb_mode`、`wandb_init_timeout` | `null`、300 | 见 [running.zh-CN.md](running.zh-CN.md#指标与-wb) |

`seed`（顶层，默认 42）为训练端、采样器和世界模型提供随机种子。

### `offline_data` 和 `reset_sampler`

想象 rollout 从哪里开始：本体录制 episode 中的某些帧（锚点）。数据格式见 [data.zh-CN.md](data.zh-CN.md)，各个本体的数据见 [embodiments.zh-CN.md](embodiments.zh-CN.md)。

| 键 | 含义 |
| --- | --- |
| `root` | 录制的 episode（来自 `paths`） |
| `tasks` | 使用哪些任务 |
| `sampling` | `uniform_anchors`：在每条 episode 中每隔 `anchor_stride` 帧取一个锚点。`windows`：使用 `windows_path` 中列出的帧。 |
| `windows_path` | 奖励窗口文件。仅使用审核过的起点时，可指向对应的窗口子集。 |
| `anchor_stride` | 均匀锚点之间相隔的帧数（默认 20） |
| `history_frames` | 每个锚点之前、上下文还要额外携带的录制帧数，供记忆较长的世界模型使用：GigaWorld-1 需要它检查点的历史长度；Saros 和 Cosmos3 为 0 |
| `expected_episodes` | RoboCasa：每个任务的录制 episode 数，会与数据核对 |
| `cache_size` | 每个 rollout worker 在内存中保留多少个已构建的上下文（默认 32） |

RoboDojo 和 Aloha 本体还有各自的键（`sources`、`task_sources`），描述它们的录制数据如何组织。RoboDojo、BAJIE 和 Unitree G1-D 会把录制的画面缩放到 `image_size`。`reset_sampler.context_length` 是一个上下文包含的录制帧数：Saros 为 5，Cosmos3 为 1。

### `env`

`env.train` 描述想象 episode，`env.eval` 描述模拟器评估（内置本体中仅 RoboCasa 支持）。

| 键 | 含义 |
| --- | --- |
| `env_type` | 路由和回放使用的稳定短名。内置短名有 `robocasa`、`robodojo`、`realworld`、`bajie` 和 `unitree` |
| `embodiment_path` | 默认为 `null`，按 `env_type` 选择内置本体。接入[外部本体](embodiments.zh-CN.md#新增一个本体)时填 `package.module:Class` |
| `max_imagined_chunks_per_episode` | 一个分支最多生成多少块（默认 2） |
| `max_steps_per_rollout_epoch` | 一个分支从锚点出发 rollout 的步数（示例中为 40，即两个 20 步的块） |
| `max_episode_steps` | 没有录制时长的上下文的时间上限（0 表示不限） |
| `env.eval.simulator.*` | RoboCasa 模拟器协议：`env_script`、`split`、`seed`、`numpy_seed`、`policy_seed`、`episodes`、`replan_steps`（必须等于 `actor.model.num_action_chunks`）、`tasks`，以及固定场景评估用的 `scene_cache`、`scenes_per_task`、`slots_per_gpu`、`episode_attempts`、`render` |

### `rollout`

rollout worker 如何产生每次更新的样本（见 [architecture.zh-CN.md](architecture.zh-CN.md#rollout-生成)）。

| 键 | 默认值 | 含义 |
| --- | --- | --- |
| `function` | `imagined` | rollout 函数：已注册的名字或导入路径 |
| `use_sampling_seed` | `false` | 按组内成员和动作块[设置动作请求的种子](algorithms.zh-CN.md#动作采样种子)。默认使用各策略 rank 独立的 OpenPI 随机流。 |
| `model.model_path` | 继承该本体的 `actor.model.model_path` | 策略推理检查点。训练和 rollout 统一用 `actor.model.model_type` 选择策略后端。 |
| `context.source`、`context.source_args` | `embodiment`、`{}` | 共用同一个数据源工厂，逐本体解析传入参数 |
| `context.filters` | `[]` | 锚点过滤器，在开始时应用一次 |
| `context.sampler`、`context.sampler_args` | `task_uniform`、`{}` | 每一步的各组如何选取锚点 |
| `group_filters` | `[]` | 训练前决定保留还是丢弃每个已完成的组 |
| `phases` | `[[policy, world_model, reward]]` | 哪些模型同时占用 GPU、依次轮换（见下文） |
| `groups_per_step` | `null` | 每次更新的组数；`null` 时由 `total_num_envs × rollout_epoch` 推出 |
| `services.<policy\|world_model\|reward>` | 见 `base.yaml` | 三个服务均配置 `max_batch` 和 `max_delay_ms`。只有 `world_model` 和 `reward` 可设置 `max_concurrency`。每个策略 worker 一次执行一个批次。 |
| `workers` | `null` | 策略 worker 数。显式指定槽位时，此值若设置就必须等于 `placement.policy` 的长度 |
| `placement.policy` | `null` | 策略 worker 使用的 rollout GPU 槽位 |
| `placement.world_model` | `null` | 世界模型 worker 使用的 rollout GPU 槽位 |
| `placement.world_model_gpus_per_engine` | 1 | 单个逻辑 WM 引擎的同节点 DP 副本数 |
| `placement.reward_mode`、`placement.reward_slots` | `colocate`、`null` | `dedicated` 需在完整预留集合中指定独占槽位，Policy 和 WM 在剩余 rollout 卡上重新编号 |
| `services.world_model.routing`、`max_in_flight` | `least_in_flight`、`null` | [选路、分支预算、超时和字节上限](serving.zh-CN.md) |
| `placement.timeout_seconds` | 300 | 等待 Ray 预留 placement group 的超时秒数，必须为正 |
| `startup_timeout_s` | 3600 | driver 等待 rollout worker 及其引擎启动的时限，单位为秒 |
| `transition_timeout_s` | 1200 | driver 等待各 worker 完成阶段切换的时限，单位为秒 |
| `colocated` | `null` | 训练和 rollout 共用 GPU，一方工作时另一方让出显存；`null` 表示在 `weight_syncer.type: cuda_ipc` 时为 true |
| `save.dir`、`save.videos` | `null`、`0` | 把每一步的样本（以及每个 worker N 个分支的视频）保存到 `dir` 下 |
| `load_dir` | `null` | [回放此目录中已提交的 rollout 步](running.zh-CN.md#从保存的-rollout-训练)进行训练 |
| `steps` | 1 | `rehearsal.cli.rollout` 运行的步数 |

#### GPU 分配

策略和世界模型推理分别运行在独立的 Ray worker 中。默认 DP1 且两个槽位列表都为 `null` 时，每张 rollout GPU 各放一个策略 worker 和一个世界模型 worker，可用 `rollout.workers` 限制这样的组合数量。要分别指定两个池的规模，需**同时填写两个列表**。每个列表都必须非空，内部只能有互不重复的非负整数，两个列表的并集必须从 0 到最大编号连续覆盖。两个列表共有的槽位上会同时运行两种 worker。槽位按预留的 rollout GPU 所在的节点和设备排序，与物理 GPU 编号无关。

下面的例子把两个策略 worker 放在槽位 0 和 2，两个世界模型 worker 放在槽位 1 和 3。四个训练 rank 复用这四张 GPU。

```bash
bash train.sh --check-config actor.ranks=4 \
  rollout.colocated=true 'rollout.placement.policy=[0,2]' 'rollout.placement.world_model=[1,3]'
```

`rollout.colocated` 控制的是**训练与 rollout 之间**是否共用 GPU。

- 设为 `true` 时，两个列表去重后的总槽位数必须等于 `actor.ranks`。默认的 `cuda_ipc` 权重同步要求这种布局，每个策略 worker 从同一张 GPU 上的训练 rank 接收权重。
- 设为 `false` 时，先为训练预留 `actor.ranks` 张 GPU，再把剩余的 rollout 槽位从 0 开始编号。请显式设置 `actor.ranks` 并使用 `weight_syncer=tensors`。上面的四个训练 rank 和两份槽位列表共需八张卡，按预留顺序从 0 开始计，策略使用 4、6，世界模型使用 5、7。
- 仅运行 rollout 时没有训练 rank 占用前面的槽位。用 `rollout.load_dir` 从已有样本训练时不启动 rollout worker。

用以下参数检查八张 GPU 分开放置的配置。

```bash
bash train.sh --check-config actor.ranks=4 \
  weight_syncer=tensors rollout.colocated=false \
  'rollout.placement.policy=[0,2]' 'rollout.placement.world_model=[1,3]'
```

每个策略共享本节点的全部世界模型引擎。[请求路由](architecture.zh-CN.md#进程与-gpu)也覆盖只部署了一种角色的节点。`rollout.phases` 控制各模型运行的时机。

#### 阶段

`rollout.phases` 列出若干组同时占用 GPU 的模型，各组依次轮换。`policy`、`world_model` 和 `reward` 各出现一次，第一组负责生成，必须包含 `policy` 和 `world_model`。

- `[[policy, world_model, reward]]`（base 的默认值）：只有一个阶段。奖励模型与策略和世界模型同时驻留，每生成一个块就立即打分。
- `[[policy, world_model], [reward]]`（toy）：适用于放不下三个模型的 GPU。策略和世界模型生成时，奖励模型处于休眠，发给它的请求排队等待；随后奖励服务唤醒，把排队的请求成批打分，再次休眠。每一次唤醒、运行和休眠，都是所有 worker 之间的一次同步屏障。

两种方式得到的样本相同，差别只在于奖励服务对不同批次形状的数值舍入。两个阶段时，本该被奖励模型提前结束的分支（比如稀疏奖励已经判定成功）要等打分之后才截断，所以额外的开销只是那之后多生成的块。各阶段的耗时记录在 `perf/rollout/<phase>/<wake|run|sleep>_time`（`generation`、`reward`）中。

#### 上下文采样器与过滤器

| 采样器 | 行为 |
| --- | --- |
| `task_uniform` | 先均匀抽一个任务，再抽它的一个锚点，有放回。一个任务指一个 `(本体, 任务)` 对。 |
| `anchor_uniform` | 从全部锚点中均匀抽取一个，有放回。每个任务和每个本体被抽中的概率都与其锚点数成正比。 |
| `retire_full` | 在剩下的锚点上做 `task_uniform`（用 `sampler_args.draw` 也可以换成 `anchor_uniform`）：某个锚点的组连续 `patience` 次（`sampler_args.patience`，默认 1）拿到满分后，就不再抽到它。锚点全部移出后，训练提交一个检查点并结束。需要能报告满分且保证满分对应最高奖励的插件（`RewardSpec.full_marks="maximum"`）。 |

采样器的状态会保存在检查点里。上下文来源、采样器、锚点过滤器和组过滤器都可以换成你自己的代码，用导入路径 `package.module:attribute` 指定；过滤器条目可以写成 `{name: <path>, args: {...}}` 来绑定关键字参数。锚点过滤器把锚点列表映射为新的锚点列表；组过滤器接收一个 `GroupOutcome`，返回一个 `Verdict`（`rehearsal/rollout/contexts.py`）。框架没有内置的过滤器。

### `world_model` 和 `world_model_env`

`world_model` 存放与训练循环其他部分共用的长度设置；`world_model_env.model` 选择并配置世界模型后端（见 [world-models.zh-CN.md](world-models.zh-CN.md)）。

| 键 | 含义 |
| --- | --- |
| `world_model.condition_length` | 世界模型作为条件的录制帧数（Saros 为 5，Cosmos3 为 1） |
| `world_model.target_length` | 每个块生成的帧数（20，即策略的一个动作块） |
| `world_model.num_images_in_input` | 相机视角数（BAJIE 为 2，Unitree G1-D 为 4，其他内置本体为 3） |
| `world_model.inference_micro_batch_size` | 引擎一次去噪的最大分支数；开启 `serving.compile` 时，启动时会为不超过它的每个批大小编译 |
| `world_model.visualization.fps` | 保存 rollout 视频时的帧率 |
| `world_model_env.total_num_envs` | 每个 rollout epoch 的分支数，和 `algorithm.rollout_epoch` 一起决定一次更新的规模 |
| `world_model_env.model.model_type` | `saros`、`cosmos`、`gigaworld`，或 `my_pkg.wm:Backend` 等导入路径 |
| `world_model_env.model.embodiment` | 用内置短名或 `package.module:attribute` 选择当前后端的[本体条目](world-models.zh-CN.md#与本体的约定) |
| `world_model_env.model.image_size` | 每个视角的 `[高, 宽]`，由本体设置；rollout 视频会把录制帧缩放到这个尺寸（默认 `null`，保持原尺寸） |
| `world_model_env.model.num_inference_steps`、`sigma_shift`、`seed` | 采样设置 |
| `world_model_env.model.serving` | 引擎选项：`batching_delay_ms`、`reply_timeout_s`、`release_memory`（生成以外的时间让引擎休眠，把显存让给其他模型）、`compile`（Saros、GigaWorld-1）、`warmup`（Cosmos3、GigaWorld-1） |

各后端特有的键：

| 后端 | 键 |
| --- | --- |
| Saros | `init_checkpoint`、`saros_config_path`（附属配置文件）、`domain`（附属配置文件中对应的本体条目）、`image_size`、`view_metadata`、`vae_path`、`text_encoder_path`、`tokenizer_path`（Wan 2.2 的 Diffusers 组件目录 `models/wan2.2/{vae,text_encoder,tokenizer}`）。RoboDojo 另有 `ik.*`（逆运动学的容差，`on_failure: raise` 或 `truncate`） |
| Cosmos3 | `checkpoint_dir`（带 `cosmos_wm_serving.json` 的 Diffusers 检查点）、`cameras` |
| GigaWorld-1 | `checkpoint_dir`、`assets_dir`（VAE、UMT5 编码器、tokenizer）、`domain`（附属配置文件中的本体名或能唯一定位本体的数据集名）、`cameras`、`state_transform` |

Cosmos3 配置组把 `world_model.condition_length` 和 `reset_sampler.context_length` 一起设为 1。使用 GigaWorld-1 时，`offline_data.history_frames` 需要和检查点匹配。

### `reward_model`

内置奖励插件使用 SGLang SRT。外部插件自行声明所需的服务，也可以在本地打分。共置模式的受管服务使用策略和世界模型两个池的 rollout GPU，按节点去重后，每 `server.gpus_per_server` 张卡组成一组。设置 `server.urls` 可直接使用已在运行的服务。协议和打分方式见 [rewards.zh-CN.md](rewards.zh-CN.md)。

| 键 | 含义 |
| --- | --- |
| `type` | `sparse`（想象帧的成功概率）、`rubric`（按任务 rubric 评判一个奖励窗口）或外部类路径 |
| `model.path` | 检查点，可以是任意模型系列；用它自带的 processor 和对话模板渲染提示词 |
| `protocol` | toy 使用 `robodojo_toy`，其余内置组填写与检查点匹配的[协议 YAML 路径](rewards.zh-CN.md#协议文件) |
| `inference_micro_batch_size` | 一个服务同时处理的请求数 |
| `max_length` | 每个请求的上下文长度；服务的 KV 池容纳 `inference_micro_batch_size × max_length` 个 token |
| `server.urls` | 使用已在运行的服务，而不是自己启动 |
| `server.gpus_per_server` | 启动的一个服务跨几张 GPU，每张 GPU 一个流水线阶段；必须等于 `server.options.engine_args.pp_size`（默认 1） |
| `server.options.chunked_prefill_size` | SGLang 的分块 prefill 大小 |
| `server.options.cuda_graph` | 解码时使用 CUDA graph（rubric 生成时开启，只输出一个 token 的稀疏打分时关闭） |
| `server.options.release_weights` | 打分以外的时间，除了 KV 缓存和 CUDA graph，也把权重移出 GPU。权重无法与其他模型同时驻留时需要开启（toy 已开启）。 |
| `server.options.timeout_seconds` | 启动和请求的超时时间（默认 900） |
| `server.options.engine_args` | 其他 `sglang.launch_server` 参数，原样传递（默认 `dtype: bfloat16`、`random_seed: 42`）。开关类参数写成 `true`；由启动逻辑自行推导的参数（模型路径、端口、显存大小等）不能在这里设置。 |

仅稀疏奖励：

| 键 | 含义 |
| --- | --- |
| `success_threshold` | 一帧的成功概率达到这个值就算成功（默认 0.5） |
| `reward` | `binary`：这个块的 0/1 成功结果；`probability`：最好那一帧的成功概率 |

仅 rubric 奖励：

| 键 | 含义 |
| --- | --- |
| `rubrics_path` | 窗口用 `rubric_id` 引用的 rubric 文件；必须是生成窗口文件时所用的那一份 |
| `soft_weight` | 协议将某类标准的权重指定为 `soft_weight` 时使用该值。toy 使用总评分，不使用这项权重。 |
| `normalize_reward` | 仅在 `weighted_sum` 或 `normalized_mean` 下可启用，按满分奖励归一化。toy 已将评分映射到 [0, 1]，请保持 `false`。 |
| `max_new_tokens` | 回答的长度上限；回答达到上限或无法解析时，这个分支的奖励无效，训练会忽略它（`rollout/invalid_reward_fraction`） |

### `algorithm`

选择 `algorithm=ppo`、`algorithm=sequence_advantage` 或 `algorithm=grpo`。[配方](algorithms.zh-CN.md)中的默认值可以单独覆盖。例如，`algorithm=ppo algorithm.group_size=4` 从每个起点采样四条分支，仍然逐块计算 GAE。

| 键 | 含义 |
| --- | --- |
| `advantage_fn` | Python 函数导入路径。三套配方分别使用 `rehearsal.training.advantages:gae`、`rehearsal.training.advantages:sequence_advantage` 和 `rehearsal.training.advantages:grpo`。可直接改成[自定义函数](algorithms.zh-CN.md#自定义算法函数)。 |
| `objective` | 构建训练目标的类，默认是 `rehearsal.training.objective:PolicyGradient`。 |
| `policy_loss_fn` | `PolicyGradient` 使用的[自定义 actor 损失](algorithms.zh-CN.md#自定义算法函数)。设为 `null` 时使用裁剪代理目标。critic 损失单独计算。 |
| `group_size` | 每个锚点的分支数。GRPO 默认为 4，两套 PPO 配方默认为 1。 |
| `rollout_epoch` | 每次更新的 rollout epoch 数（见[一次更新的规模](#一次更新的规模)） |
| `update_epoch` | 每次更新的样本被遍历几遍 |
| `bootstrap` | 是否对未终止分支请求末帧估值。`ppo` 配方默认开启。 |
| `value_chunks` | 对每个分支的首块（`first`）或所有有效块（`every`）进行价值监督。 |
| `reduction` | 各有效块等权（`chunk_mean`）或各分支等权（`branch_mean`）。 |
| `gamma`、`gae_lambda` | GAE 的折扣和平滑系数。内置 GRPO 和序列级优势使用未折扣的奖励总和。 |
| `bootstrap_on_truncation` | GAE 是否在遇到时间上限时使用末帧估值（默认 `false`）。 |
| `normalize_advantages`、`advantage_normalize_scope` | 开启后，按整次更新（`global`）或按任务（`task`）对函数输出的优势做白化。 |
| `clip_ratio_low`、`clip_ratio_high` | 内置 actor 损失中的比率裁剪 |
| `value_clip`、`huber_delta` | 标量价值模型的裁剪 Huber 损失设置。内置 Qwen critic 使用交叉熵。 |
| `filter_rewards`、`rewards_lower_bound`、`rewards_upper_bound` | 开启后，先丢弃平均得分落在闭区间之外的组，再计算优势。 |
| `grpo.advantage_epsilon` | 内置 GRPO 函数加到组内标准差上的小量。 |

### `actor`

训练、rollout 和评估共用 [π0.5 默认配置](../configs/model/pi0_5.yaml)。用 `actor.model.num_action_chunks` 设置动作块长度，用 `actor.model.num_steps` 设置去噪步数。OpenPI 在三个阶段均使用 FP32 参数和 BF16 自动混合精度。

| 键 | 含义 |
| --- | --- |
| `micro_batch_size` | 单个 rank 上每个微批的行数上限 |
| `global_batch_size` | `branches_per_step` 为 `null` 时，每个优化器步的目标行数 |
| `branches_per_step` | 每个优化器步的目标完整分支数，用于[计算步数](#一次更新的规模) |
| `ranks` | 训练 rank 数；`null` 表示每张 GPU 一个 |
| `model.model_type`、`model.model_path` | `openpi` 和 π0.5 检查点（来自 `paths`） |
| `model.num_action_chunks`、`model.num_steps`、`model.action_dim` | 每个动作块的动作数（20）、flow matching 的步数（5）、动作维度 |
| `model.add_value_head` | 启用 OpenPI critic。两套 PPO 配方默认为 `true`，GRPO 默认为 `false`。启用时，优势函数需要提供价值目标。 |
| `model.embodiment` | `pi05_robodojo` 或[外部 OpenPI 配置](#openpi)的导入路径 |
| `model.openpi.action_env_dim` | 计入对数概率的动作通道数。默认为完整的解码动作维度 `model.action_dim` |
| `model.openpi.noise_method` | 训练使用 `flow_sde`，每次调用包含一个随机步。评估全程采用确定性的 ODE 去噪。 |
| `model.openpi.train_expert_only` | 控制只训练动作专家还是训练整个 actor。`model.critic.freeze_backbone` 单独控制 critic 主干网络。 |
| `model.openpi.cameras`、`model.openpi.image_resolution` | OpenPI 的图像输入对应哪些相机，以及图像尺寸 |
| `model.openpi_data` | 要替换的 OpenPI 数据配置字段；`null`（默认）表示保持原样 |
| `model.critic.type` | OpenPI PPO 默认使用 `qwen_distributional`，可配合 `critic=custom` 接入[外部后端](algorithms.zh-CN.md#自定义-critic)。模型路径、输入和注意力后端见 [critic 设置](algorithms.zh-CN.md#critic)。 |
| `model.critic.init_seed` | Qwen 和自定义 Critic 的共享初始化种子，默认取 `${actor.seed}`。加载完整 PPO 检查点时恢复已保存的权重。 |
| `model.critic.num_bins`、`value_min`、`value_max` | Binary Value 默认使用 0 和 1 两档。设置 `actor.model.critic.num_bins=201` 可切换到 201 档。 |
| `optim.lr`、`optim.value_lr`、`model.critic.backbone_lr` | 分别设置 actor（5e-6）、critic 价值头（1e-4）和 Qwen 主干网络（1e-5）的学习率。价值头和主干网络共用 critic 优化器。 |
| `optim.adam_beta1`、`adam_beta2`、`adam_eps`、`weight_decay` | AdamW 参数 |
| `optim.clip_grad` | 梯度范数上限（1.0）。actor 和启用的 critic 分别裁剪和更新。 |
| `fsdp_config.sharding_strategy` | `no_shard`（每个 rank 一份完整副本及其优化器状态）或 `full_shard`（FSDP2） |
| `fsdp_config.gradient_checkpointing`、`reshard_after_forward` | 训练端的显存优化 |

### `weight_syncer`

每次更新后，训练 rank 把新权重交给 rollout 策略。

- `cuda_ipc`（默认）：每个 rollout worker 与一个训练 rank 共用同一张 GPU，训练 rank 通过 CUDA IPC 句柄共享参数，每批 `cuda_ipc.bucket_size` 字节（1 GiB）。第一次同步发送全部参数，之后只发送可训练的参数。
- `tensors`：张量经由 Ray 传输，每批 `tensors.bucket_size` 字节，适用于训练端和 rollout worker 分卡运行的布局。卡数和槽位编号见 [GPU 分配](#gpu-分配)。

### `cluster`

`cluster.num_nodes` 是启动器等待的 Ray 节点数，toy 使用一个节点。用 `actor.ranks` 和 [GPU 分配](#gpu-分配)设置 GPU 数量。

### `paths`

所有数据和模型路径，来自 `configs/paths/default.yaml`。每个条目都基于 `paths.data_root`（`REHEARSAL_DATA_ROOT`，默认 `data`）或 `paths.model_root`（`REHEARSAL_MODEL_ROOT`，默认 `models`），在 `train.sh` 下相对于仓库根目录；示例中用 `${paths.*}` 引用它们。要单独移动某个条目，用 Hydra 覆盖它的键。见 [assets.zh-CN.md](assets.zh-CN.md)。如果要用不同的目录结构，可以新建一份键相同的 `configs/paths/<name>.yaml`，再用 `paths=<name>` 选用它。

## 80 GB 显卡上的显存

toy 按阶段轮换生成、打分和训练。显存峰值取决于检查点和以下设置。

| 键 | 作用 |
| --- | --- |
| `rollout.phases: [[policy, world_model], [reward]]` | 生成期间奖励模型不与世界模型同时占用 GPU |
| `reward_model.server.options.release_weights: true` | 打分以外的时间，奖励模型的权重离开 GPU |
| `world_model_env.model.serving.release_memory: true` | 生成以外的时间，世界模型引擎休眠 |
| `rollout.colocated` | 训练端和 rollout worker 互相让出 GPU |
| `reward_model.inference_micro_batch_size`、`reward_model.max_length` | 两者的乘积就是奖励服务的 KV 池大小 |
| `reward_model.server.gpus_per_server` 与 `engine_args.pp_size` | 把大的奖励模型切分到多张 GPU 上 |
| `actor.micro_batch_size`、`actor.fsdp_config.sharding_strategy: full_shard`、`gradient_checkpointing` | 训练端的显存 |
| `world_model.inference_micro_batch_size` | 世界模型每次去噪调用的批大小 |

某个阶段显存不足时该改什么，见 [troubleshooting.zh-CN.md](troubleshooting.zh-CN.md#显存不足)。
