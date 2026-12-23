# 架构

[English](architecture.md) | 简体中文

本页介绍 Rehearsal 是如何组织起来的：一次策略更新的三个阶段及其背后的代码、各进程如何共享 GPU、训练主循环、模型服务及其合批、数据存放在哪里，以及接入新组件的扩展点。安装和启动见 [install.zh-CN.md](install.zh-CN.md) 和 [running.zh-CN.md](running.zh-CN.md)，配置参考见 [configuration.zh-CN.md](configuration.zh-CN.md)。

## 三个阶段

每次策略更新都运行同样的三个阶段。

| 阶段 | 做什么 | 代码 |
| --- | --- | --- |
| rollout 生成 | 从录制的 episode 中抽取起点。对每个起点，策略预测一个动作块，世界模型据此预测接下来的画面和状态，如此循环，直到分支结束。 | `rehearsal/rollout/`（`RolloutManager`、`ContextPlanner`、`RolloutWorker`、`WorldModelWorker`、`imagined_rollout`）、`rehearsal/services/`、`rehearsal/world_models/` |
| 奖励分配 | 冻结的评分器在本地或通过 SGLang SRT 为每个块打分。内置插件计算每帧成功概率或评判 rubric 窗口。 | `rehearsal/rewards/`、`rehearsal/services/reward.py` 中的 `RewardService`、`rehearsal/services/reward_server.py` 中的 `SRTLaunchSpec` |
| 策略优化 | 在整次更新上计算优势，把数据行分给各个训练 rank，每个 rank 更新策略和已启用的 critic。 | `rehearsal/training/`（`advantages.py`、`batch.py`、含 `TrainActor` 的 `actor.py`、含 `Fsdp2Engine` 的 `fsdp.py`、`objective.py`、`losses.py`） |

数据以 `Sample` 对象（`rehearsal/rollout/sample.py`）在阶段之间传递。一个样本就是一个想象分支：最多 `env.train.max_imagined_chunks_per_episode` 个块，每个块是一个 `ChunkStep`，记录策略的动作、这个块的对数概率、critic 的价值（有 critic 时）、这个块的奖励和终止标志。提前结束的分支步数更少，不做任何填充。从同一个起点出发的分支组成一个组（`group`、`member`）。manager 直接读取 `algorithm.group_size` 决定每组分支数。

## 进程与 GPU

`train.sh` 运行 `rehearsal.cli.launch`：设置了 `RAY_ADDRESS` 时，它先检查这个 Ray 集群，然后运行 `rehearsal.cli.train`；训练进程接入那个集群，或者自己启动一个。训练进程就是 driver：它掌握训练主循环和 rollout manager，并通过 Ray actor 使用每一张 GPU。

```text
driver（rehearsal.cli.train，CPU）
 ├─ 训练主循环                rehearsal/training/loop.py
 ├─ RolloutManager           规划各组、收集样本、运行组过滤器和采样器
 └─ 同一个 Ray placement group（rehearsal/ray/deployment.py）
     ├─ TrainActor           FSDP2 rank，策略（+ 可选 critic）、各自的优化器、检查点
     ├─ RolloutWorker        rollout 策略、分支状态和评分器
     └─ WorldModelWorker     冻结世界模型、可选的 Diffusion 引擎
```

Ray 预留一个 `PACK` 类型的 placement group，Rehearsal 按节点和设备对 GPU bundle 排序。默认每张 GPU 上有一个训练 rank 和两个独立的推理 actor。[GPU 分配](configuration.zh-CN.md#gpu-分配)决定两个池各有多少个 worker，以及它们共用哪些 GPU。

toy 共用 8 张 GPU，生成时有 8 个策略 actor 和 8 个独立的世界模型 actor 同时运行。优化时，8 个训练 rank 使用同一批 GPU。只有 rollout 策略接收新权重。

### 推理服务的归属

manager 读取插件声明的服务需求。本地评分器和本地世界模型无需启动 SGLang。配置了外部 `reward_model.server.urls` 时，客户端只发送推理请求。托管服务按以下顺序启动。

1. 独占 RM 控制器常驻预留设备。共置模式下，`ServingPlan.for_srt` 在各节点上将物理 GPU 去重分组，从两个 actor 池中为每个奖励服务选出唯一的宿主。宿主启动 SRT，确认就绪后按配方释放显存。
2. 世界模型 actor 构建本地模型，或启动 Diffusion 引擎并把推理句柄交给模型。
3. 策略 actor 加载策略，根据分配的地址构造评分器。本地评分器收到空元组。

两个运行时共用 `rehearsal.serving.sglang.launcher.launch(spec)`。宿主申请资源、检查健康状态、执行初始显存策略，随后才发布推理入口。启动失败和关停时都按资源申请的逆序清理。只有宿主管理引擎显存。SRT 使用 HTTP，Diffusion 使用本地 scheduler 客户端，样本无需经启动器转发。

`Layout.routes` 让每个策略共享本节点的全部 WM 引擎。本节点没有 WM 的策略可以使用整个池。若纯 WM 节点仍有未被覆盖的引擎，依次将它们加入当前最短的路由列表。要让请求留在本节点，可在每个 rollout 节点上都部署两种角色。

`RolloutManager` 在 driver 的独立事件循环中运行一个 [WM 调度器](serving.zh-CN.md#调整-wm-吞吐)。跨节点访问同一个引擎的策略共用一份容量记录，多卡引擎也只有一个编号。Manager 在唤醒完成后开放调度，在卸载前排空预留。回放训练跳过该服务。

### 轮流使用 GPU

只有与在线 rollout worker 共用 GPU 时，训练器才将状态卸载到 CPU。训练和 rollout 分卡运行或回放已保存数据时，训练器常驻 GPU。

| 组件 | 休眠时 | 唤醒时 |
| --- | --- | --- |
| 训练 rank | 参数、梯度和 AdamW 状态放在 CPU 上（`no_shard` 时使用锁页内存） | 回到 GPU 上进行训练和权重同步 |
| rollout 策略 | 移到 CPU 上 | 在 GPU 上生成和评估 |
| 世界模型 | Diffusion 按 `serving.release_memory` 释放显存。本地模型可实现 `offload`。 | worker 唤醒引擎并调用模型的 `reload`。 |
| 共置 SRT 服务 | 释放 KV 缓存和 CUDA graph。设置 `reward_model.server.options.release_weights` 时还会释放权重。 | 宿主恢复显存。 |

在 rollout 内部，`rollout.phases` 决定哪些模型同时运行。设为 `[[policy, world_model, reward]]`（默认值）时，三个模型同时唤醒，每生成一个块就立即打分。设为 `[[policy, world_model], [reward]]`（toy）时，先运行生成：发给奖励模型的块请求排队等待，等策略和世界模型都休眠后，奖励模型在自己的阶段里统一打分。每个阶段都是所有 worker 之间的一次同步屏障。两种安排得到的样本相同：没有任何一帧依赖它所在块的奖励；而某个分支如果被延后到来的奖励判定为结束，会在分数返回时从那个块处截断（`rehearsal/rollout/imagined.py` 中的 `settle_sample`）。

Ray 控制调用在启动时使用 `rollout.startup_timeout_s`，在阶段切换时使用 `rollout.transition_timeout_s`。manager 等待各相关 worker 池确认，切换失败会中止当前步，避免下一阶段提前占用同一批 GPU。

### 权重同步

每次更新之后，新权重会送到 rollout 策略（`rehearsal/training/weight_sync.py`）。driver 按参数分桶，每个桶进行一轮：所有训练 rank 收集这个桶的完整参数（一次 FSDP 集合通信），按数据类型各打包成一块连续的缓冲区；所有 rollout worker 再把这个桶拷贝到自己的策略里。

- `weight_syncer.type: cuda_ipc`（默认）传递 CUDA IPC 句柄：每个 rollout worker 直接打开在自己 GPU 上打包好的桶，权重始终不离开设备。桶的大小是 `weight_syncer.cuda_ipc.bucket_size`（默认 1 GiB），同步期间训练端会额外占用这么多显存。
- `weight_syncer.type: tensors`（`weight_syncer=tensors`）：rank 0 在 CPU 上打包，缓冲区经由 Ray 对象存储送到每个 worker。这种方式也适用于训练和 rollout 使用不同 GPU 池的情况（`rollout.colocated=false`）。

一次运行的第一次同步发送全部参数，之后只发送可训练的参数，因为冻结的参数从不改变。buffer 从不同步。

## 训练主循环

`rehearsal/training/loop.py` 是一个同步的 on-policy 循环。一步就是一次策略更新，每个环节对应 `train()` 中的一行：

| 环节 | 做什么 |
| --- | --- |
| rollout | `RolloutManager.generate(step)` 规划这一步的各组，在所有 worker 上依次运行 `rollout.phases` 的每个阶段，应用组过滤器，并让采样器观察结果 |
| plan | 在整次更新上计算优势（`compute_advantages`），再确定每个训练 rank 的数据行及其 `[step][micro-batch]` 安排（`rank_plans`） |
| publish | 每个 rollout worker 把各训练 rank 所需数据行的策略输入句柄交给对应的 rank |
| train | 每个训练 rank 取回自己的数据行，堆叠成微批，执行更新 |
| sync | 新权重送到 rollout 策略 |
| evaluate | 按 `runner.imagined_eval_interval` 的设置，在模拟器中评估新策略（见 [simulator-evaluation.zh-CN.md](simulator-evaluation.zh-CN.md)） |
| save | 每隔 `runner.save_interval` 次更新以及最后一次更新后，提交一个检查点 |
| report | 把这一步的指标写进 `metrics.jsonl` 和日志后端 |

主循环本身不持有任何模型，它通过 worker 池（`rehearsal/ray/pool.py`）驱动训练 rank 和 rollout worker。rollout 的来源可以是 `RolloutManager`，也可以是 `SavedRollouts`，后者回放之前某次运行保存的 rollout（`rollout.load_dir`）。

检查点（`rehearsal/training/checkpoint.py`）先以 `global_step_<N>.incomplete` 的名字写入，写完再重命名。它包含训练端的分片状态（DCP）、完整的策略权重（`actor/model_state_dict/full_weights.pt`）、采样器的状态，开启模拟器评估时还有评估参数。用 `runner.resume_dir` 续训。采样器的起点用完时（`ContextsExhausted`），主循环会提交一个检查点并结束运行。

## rollout 生成

### 起点、组与计划

启动时，上下文来源列出所有锚点（`AnchorRef`：一个稳定的键、所属任务，以及数据中关于这个起点的信息），锚点过滤器缩小这个列表，再在它上面构建采样器。每一步：

1. 采样器抽取 `rollout.groups_per_step` 个起点（默认是 `algorithm.rollout_epoch × world_model_env.total_num_envs` 个分支除以组的大小），得到一组 `Draw` 对象；
2. `ContextPlanner` 把每个 draw 变成一个 `GroupPlan`，带有在整次运行中唯一的组 ID，以及每个成员各自的种子；
3. manager 把完整的组按连续的份额分给各个 rollout worker；
4. rollout 结束后，每个组的结果（`GroupOutcome`：得分、每个块的奖励、每个分支如何结束、奖励模型对每个块的输出）依次经过组过滤器，采样器在下一步之前观察所有结果。

一个组计划只有几百字节。每个策略 worker 自己构建上下文来源，在本地读取所负责各组的录制帧。

### rollout 函数

每个策略 worker 在一个 asyncio 事件循环上为它的各组运行 rollout 函数。默认是 `imagined_rollout`（`rehearsal/rollout/imagined.py`）：每个组只构建一次起始上下文，每个分支作为一个独立的协程运行：

1. 策略服务根据分支的最新观测采样一个动作块（状态经 `Embodiment.policy_states` 映射到策略的状态空间）；
2. 世界模型服务预测这个块的画面和状态，以及分支的下一个上下文；
3. 奖励服务接收这个块的请求；奖励模型醒着时，分支等它打完分，否则就根据世界模型自己的结束标志和时间上限继续；
4. episode 结束或块的预算用完时，分支停止。开启 `algorithm.bootstrap=true` 后，尚未终止的分支会请求 critic 对末帧观测估值。`ppo` 配方默认开启此项，独立 rollout 也使用该设置。

上下文记录了这个分支已经走过的块数（`ROLLOUT_CHUNK_INDEX`），它决定世界模型的噪声种子，因此一个分支的画面不会因为和哪些分支同批而改变。

## 服务与合批

rollout 函数调用三个服务（`rehearsal/services/`），每次只针对一个分支。每个服务用一个 `AsyncBatcher` 把同时在等待的请求合成批：批次在装满时、或者最早的请求等待够久时发出；所有处理槽都在忙时，请求继续累积，这样下一个空出来的槽会取走尽可能大的批次。阻塞式模型调用在服务的执行器线程上运行，rollout 事件循环可以继续调度其他分支。内置评分器从执行器线程向 SRT 客户端的事件循环提交微批，由客户端并发收发各个 HTTP 请求。

| 服务 | 类 | 合批后调用 |
| --- | --- | --- |
| 策略 | `LocalPolicyService` | 按操作、本体和观测形状分别合批，在同一设备上调用 `predict_action_batch` 或 `predict_value_batch` |
| 世界模型 | `LocalWorldModelService` | 调用 `BaseWorldModel.rollout`。内置 Diffusion 引擎可再次合批，每次去噪最多处理 `world_model.inference_micro_batch_size` 个分支。 |
| 奖励 | `RewardService` | 请求到达时调用 `request_metadata`，随后调用 `score`。内置评分器的每个微批最多包含 `reward_model.inference_micro_batch_size` 个请求。 |

合批按服务分别设置在 `rollout.services` 下（默认值见 `configs/base.yaml`）：

| 键 | 策略 | 世界模型 | 奖励 | 含义 |
| --- | --- | --- | --- | --- |
| `max_batch` | 32 | 8 | 16 | 最大批大小 |
| `max_delay_ms` | 5 | 10 | 10 | 一个请求最多等待多久让批次凑满 |
| `max_concurrency` | — | 2 | 1 | 最多同时运行几个批次 |

每个策略 worker 一次执行一个批次，动作预测和估值共用这个执行槽。世界模型和奖励服务可并发执行多个批次。

## 数据流

策略 worker 持有分支及等待打分的窗口。`WorldModelClient.step` 合并兼容分支，剔除待评分的窗口图像，将上下文与 CPU 动作直接发给 WM 宿主。`LocalWorldModelService` 合并多个策略的请求。策略按返回的分支标识重建每个 `WorldModelStep`。`rollout.services.world_model.max_in_flight` 独立限制每个策略的在途分支数。

| 数据 | 从 | 到 | 方式 |
| --- | --- | --- | --- |
| 组计划 | driver | rollout worker | Ray 调用（锚点的键、种子） |
| WM 预留、撤销、接管和完成 | 策略和世界模型 worker | driver 调度器 | HTTP，JSON 元数据 |
| 起点的录制帧 | 共享文件系统 | 运行这个组的 worker | 由 worker 的上下文来源读取 |
| 上下文和动作 | 策略 worker | 世界模型 worker | 二进制 HTTP 批量请求 |
| 生成的观测、下一步上下文和结束标志 | 世界模型 worker | 策略 worker | 二进制 HTTP 回包，按索引重建历史 |
| 打分用的图像 | 策略 worker | SGLang SRT 奖励服务 | HTTP，图像编码为 PNG data URL |
| 不含策略输入的样本 | rollout worker | driver | 动作、奖励、对数概率、价值、结束标志和元信息 |
| 每行数据的策略输入 | rollout worker | 训练 rank | Ray 对象存储（`rehearsal/ray/pool.py` 中的 `hold` / `fetch`），同一节点上走共享内存 |
| 更新后的权重 | 训练 rank | rollout 策略 | 同卡通过 CUDA IPC，或经 Ray 传输张量 |

driver 在 `rehearsal/training/dp_schedule.py` 中规划一次更新的全部 epoch。它按各分支的块数一次性分配分支，尽量均衡每步各 rank 的行数。每个 epoch 在同一 rank 内打乱等长分支，并打乱[全局分支数](configuration.zh-CN.md#一次更新的规模)相同的优化器步。

只要训练与 rollout 共用 GPU，driver 就优先选择与策略 worker 同卡的训练 rank（home rank），其次选择同节点的其他训练 rank。只有共卡布局才报告 `perf/train/rows_off_home`，即分配到 home rank 以外的行数。

每个 epoch 内，每条保留的分支只用一次，归属于同一个 rank 上的一个优化器步。分支内的块可以分到多个微批。同一步内各 rank 的非空微批数必须相同。若未找到可行的安排，训练会在传输输入前停止。同一次更新的所有 epoch 共用最终的 rank 分配，worker 只需发布一次预处理后的策略输入、采样的去噪链和可选的 critic 输入。

### 保存的 rollout

设置 `rollout.save.dir` 后，每个策略 worker 在共享暂存目录中按 rank 写入 `samples.json` 和 `samples.safetensors`。评分和组审查完成后，manager 检查文件，写入 `groups.json` 和清单 `_COMMITTED.json`，再通过一次目录重命名发布整步数据。清单记录每个 rank 的组数和样本数，包括没有样本的 rank。

[训练回放](running.zh-CN.md#从保存的-rollout-训练)按清单核对各 rank 的文件和样本数，再按每条样本的 `group_id` 查找 `groups.json` 中的原始过滤结果。保存的 worker 编号仅用于帮助复现初始分配。要查看原始样本，包括没有清单的旧数据，可使用 `rehearsal/rollout/storage.py` 中的 `load_step` 或 `load_step_by_worker`。

## 一次运行里的多个本体

每次运行训练一个策略。入口调用 `rehearsal.embodiment_config` 中的 `resolve_config(raw_cfg)`，解析[运行参数和本体参数](configuration.zh-CN.md#运行参数和本体参数)。`EmbodimentConfigs(cfg)` 将运行参数与每个本体的生效参数组合，供插件使用。只有一个本体时，每个角色使用一个后端实例。多个本体混训时，每个 rollout worker 和训练 rank 都能处理所有本体的分支。

- **起点。** `MultiEmbodimentContextSource` 按本体名排序合并各个来源，为锚点键加上 `<名字>/` 前缀，按 `(本体, 任务)` 分配任务编号。即使只有一个本体，锚点、上下文（元信息中的 `EMBODIMENT`）、样本、保存的 rollout 和 `groups.json` 都会记录本体名。`anchor_uniform` 在所有锚点中均匀抽样。
- **rollout。** 分支按所属本体的块预算、时间上限和策略状态映射进行推演。worker 按本体把请求发给对应的模型和评分器（`rehearsal/rollout/embodiment_models.py`）。每个批次只包含一个本体。同一 worker 内兼容的 Saros、Cosmos3 或 GigaWorld-1 适配器按模型共享引擎，使用 SRT 的评分器共享兼容服务。
- **策略。** `Pi05Policy` 从每个本体的配置和共享检查点读取对应的变换与归一化统计量。每行都保存本体索引，只有一个本体时索引恒为 0。保存的数据行包含所有相机，状态补到模型宽度并记下原始宽度，动作补到本次运行中最大的解码动作维度。训练前向将一个微批的行按本体分组，应用对应变换后恢复行序。计算每行的对数概率时只取对应本体的前 `openpi.action_env_dim` 个通道。Qwen critic 把状态补到最宽，只读每一行自己的视角，提示词里没有机器人名。
- **数据流。** 组计划写明它的锚点，锚点的键以所属本体开头；worker 用该本体的数据集构建上下文并打上本体标记。之后每个块都以单本体批次依次经过：策略用该本体的变换，世界模型用该本体的适配器，评分器用该本体的协议。样本带着本体回到 driver；优势和更新计划一次覆盖所有行，每个训练 rank 按统一的补齐布局取回各个本体的行，再由训练前向按本体重新分组。
- **训练。** 归一化仍是全局的。按任务的优势白化和 `task_uniform` 都按 `(本体, 任务)` 分组，因为任务编号已经区分了本体。每个本体还有单独的 `rollout/<本体>/...`（分支数、块数、组数、得分、结束方式）和 `train/<本体>/...`（分支数、行数、按本体逐行计算的诊断指标）。自定义策略损失返回的标量按全局汇总。

## 扩展点

配置通过注册名或导入路径 `package.module:attribute` 选择组件（见[解析函数](../rehearsal/registry.py)）。后端按需加载，各自的依赖互相独立。

| 组件 | 需要实现 | 在哪里注册 | 由哪个键选择 |
| --- | --- | --- | --- |
| 世界模型 | `rehearsal/core/world_model.py` 中的 `WorldModelBackend` 和 `BaseWorldModel` | 内置短名或导入路径 | `world_model_env.model.model_type` |
| 策略 | `PolicyBackend` 和 `BasePolicy`（`rehearsal/core/policy.py`） | `rehearsal/policies/__init__.py` 中的 `_LOADERS`，或导入路径 | `actor.model.model_type` |
| [本体](embodiments.zh-CN.md#新增一个本体) | `Embodiment` 子类 | 内置短名或外部类 | `env.train.env_type` 和可选的 `env.train.embodiment_path` |
| OpenPI 配置 | `OpenPIConfig` 实例 | 内置短名或导入路径 | `actor.model.embodiment` |
| [世界模型本体条目](world-models.zh-CN.md#与本体的约定) | `SarosEmbodiment`、`CosmosEmbodiment` 或 `GigaWorldEmbodiment` 实例 | 内置短名或导入路径 | `world_model_env.model.embodiment` |
| 奖励模型 | `rehearsal/core/reward.py` 中的 `RewardBackend` 和 `BaseRewardModel` | 内置短名或导入路径 | `reward_model.type` |
| 算法默认设置 | Hydra 配方 | `configs/algorithm/` | `algorithm` |
| 训练目标 | 实现 `settings(algorithm, *, critic)` 的类 | 导入路径 | `algorithm.objective` |
| 优势函数 | `(cfg, rollout_data)` | 导入路径 | `algorithm.advantage_fn` |
| 策略损失 | `(cfg, batch, outputs, reduce) -> (loss, metrics)` | 导入路径 | `algorithm.policy_loss_fn` |
| 上下文来源 | `ContextSource`（`rehearsal/rollout/contexts.py`） | `CONTEXT_SOURCES`，或一个导入路径 | `rollout.context.source`、`source_args` |
| 上下文采样器 | `ContextSampler`（`rehearsal/rollout/contexts.py`） | `CONTEXT_SAMPLERS`（`task_uniform`、`anchor_uniform`、`retire_full`），或一个导入路径 | `rollout.context.sampler`、`sampler_args` |
| 锚点过滤器 | `(anchors) -> anchors` | 导入路径 | `rollout.context.filters` |
| 组过滤器 | `(GroupOutcome) -> Verdict` | 导入路径 | `rollout.group_filters` |
| rollout 函数 | `async (env: RolloutEnv, plans) -> list[list[Sample]]` | `rehearsal/rollout/worker.py` 中的 `ROLLOUT_FUNCTIONS`，或一个导入路径 | `rollout.function` |

启动时，`rehearsal/offline_config.py` 根据 `WorldModelSpec` 和 `PolicySpec` 校验块长度、动作空间和相机，并将 `RewardSpec` 与世界模型的状态预测能力和采样器的满分条件核对。

### 世界模型

选择一种内置后端，或设置 `wm=custom` 和 `world_model_env.model.model_type=my_pkg.wm:Backend`。后端校验配方、声明 `WorldModelSpec` 并构建冻结模型。模型的 `rollout(request)` 接收各分支上下文及转换后的当前动作和历史动作，返回 `WorldModelEnvOutput`，其中包括预测观测、下一块的上下文，以及可选的奖励和结束标记。

默认由独立的世界模型 worker 直接推理。托管 Diffusion 模型在 `serving_spec(model_cfg)` 中返回 `DiffusionSpec`，worker 将仅提供推理的 `DiffusionClient` 作为 `engine` 传给 `build`，并负责回收引擎。多本体后端还需实现 `validate_embodiments` 和 `build_embodiments`，可通过 `embodiments_serving_spec` 声明共用引擎。见 [world-models.zh-CN.md](world-models.zh-CN.md)。

### 策略

策略后端构建策略、校验 `actor.model` 并报告自己的 `PolicySpec`。它选择要分片的单元（`shard_units`），并在保存的数据行上做训练前向（`forward_rows`，返回 `RowOutputs`）。策略实现 `predict_action_batch`（动作、对数概率、可选价值和保存的输入）以及 `forward`。开启 `algorithm.bootstrap=true` 后，策略还需要实现 `predict_value_batch`，为每条观测返回一个 FP32 标量，形状为 `[B]`。

`rehearsal.embodiment_config.policy_model_cfg` 将各本体的模型配置按名称传给 `PolicyBackend.model_config`。在 rollout 和独立评估中，框架会先为每个本体设置推理检查点路径。策略后端在 `build(model_cfg)` 中决定计算精度，也可以在 `actor.model` 下定义自己的精度选项。支持多本体的后端还要实现 `validate_embodiments`。

OpenPI 的 [Pi05Policy](../rehearsal/policies/openpi/policy.py) 只负责动作。开启 `actor.model.add_value_head=true` 后，[ActorCritic](../rehearsal/policies/openpi/actor_critic.py) 组合它和[独立的 Critic](algorithms.zh-CN.md#自定义-critic)，默认使用 Qwen。Critic 可复用 CPU 端的状态归一化。两个模型各有独立的参数、回放输入和梯度。末帧估值跳过 actor 的视觉编码和动作去噪，不产生额外的训练行。两个模型仍在同一 worker 上，共用一个 FSDP 根模块和一个权重版本。

默认 GRPO 配方和独立评估只构建 actor。后端可通过 `build_for_evaluation(model_cfg)` 定制评估时的构建流程。OpenPI 检查点保留 actor 原生参数名。Qwen 权重沿用 `qwen_critic.` 前缀，外部 Critic 权重使用 `critic.` 前缀。已移除的 MLP critic 检查点无法用于 PPO 续训。

`PolicyBackend.optimizer_group(name)` 返回每个可训练参数的组名。后端可重写 `optimizer_groups(model_cfg, optim, *, with_critic)`，为新增的组指定优化器角色和学习率 `(role, lr)`。默认实现为 actor 声明 `policy` 组，启用 critic 时再声明 `critic` 组。OpenPI 将 `critic.backbone.*` 参数放入 `critic_backbone` 组。引擎只纳入有可训练参数的组，每个角色创建一个优化器。Qwen 的价值头和主干网络使用不同的学习率，共用一个优化器，一起计算梯度范数。冻结主干网络后，该优化器只更新价值头。

`validate_critic(cfg)` 默认跳过校验。OpenPI 在训练和离线 rollout 启动时将校验委托给选定的 Critic 后端。独立运行仿真评估时跳过这些训练检查。

### 本体

本体声明自己的相机、策略动作的维度和空间、能把策略动作转换到哪些动作空间（`action_spaces`、`action_converter`）、原生状态如何映射为策略状态（`policy_states`），以及如何读取它的录制 episode（`build_context_dataset`）。它还提供与各个世界模型之间的约定，并可以选择性地提供一个 rubric 奖励模型和一个模拟器。见 [embodiments.zh-CN.md](embodiments.zh-CN.md)。

### 奖励模型

使用 `reward_model=custom` 和 `reward_model.type=my_pkg.reward:Backend`。插件通过 `normalize` 校验配置，`spec` 声明评分能力和可选的 SRT 需求，`build` 构造评分器。见[自定义奖励示例](rewards.zh-CN.md#自定义奖励插件)。

### 算法

[配方](../configs/algorithm/)提供采样、自举、价值监督位置和损失归约的默认值。训练端根据 `PolicySpec.has_value_head` 配置优化器分组和训练目标。driver 导入 `algorithm.objective` 指定的类，调用 `settings(algorithm, critic=...)`，再由各 rank 调用返回对象的 `build()` 构建训练目标。

driver 在过滤后、白化和分配训练行之前调用[优势函数](algorithms.zh-CN.md#自定义算法函数)。可选的 `extra` 张量沿用相同的行索引进入微批。默认目标 `PolicyGradient` 在前向后计算指定的 actor 损失，启用 critic 时还会加入价值损失。独立 rollout 只收集样本，无需加载训练公式。

### 起点与采样器

`ContextSource` 以确定的顺序列出锚点（manager 和每个 worker 必须得到同样的列表），通过 `identity()` 返回可序列化为 JSON 的数据来源和选项，并为一个锚点构建 `WorldModelContext`。框架逐本体调用 `factory(member_cfg, **source_args)`，传入该本体的 `rollout.context.source_args`。来源工厂、采样器和过滤器由整次运行共用。默认的 `embodiment` 工厂封装当前本体的数据集。自定义工厂只需提供本地锚点和上下文。框架会在合并来源时统一添加锚点键前缀，写入 `anchor.embodiment` 和 `context.metadata[EMBODIMENT]`。

`ContextSampler` 每次调用恰好抽取 `num_groups` 个起点，结果只取决于 `(seed, step, state)`，与 worker 数量无关；`observe` 在下一次抽取之前看到这一步的所有组，包括被丢弃的组；它学到的一切都存放在 `state_dict` 中，随检查点保存，续训时按顺序核对锚点键。带 `needs_full_marks = True` 的采样器（如 `retire_full`）会读取奖励模型的满分判定，因此奖励模型需能报告满分，并保证满分对应最高奖励。每个起点只采一条分支时也可使用这类采样器。

内置采样器（`rehearsal/rollout/samplers.py`）：

| 名字 | 怎么抽 | 状态 |
| --- | --- | --- |
| `task_uniform` | 先均匀抽一个任务，再均匀抽它的一个锚点，有放回 | 无 |
| `anchor_uniform` | 在全部锚点中均匀抽一个，有放回：每个任务（以及每个本体）被抽到的频率与它的锚点数成正比 | 无 |
| `retire_full` | 和 `task_uniform`（用 `sampler_args.draw` 也可以是 `anchor_uniform`）一样，但只在尚未移出的锚点上抽；某个锚点的组连续 `patience` 次（`sampler_args.patience`，默认 1）拿到满分后，在本次运行余下的时间里都不再抽到它 | 已移出的锚点和连续满分次数 |

过滤器可以用注册名、导入路径，或 `{name: ..., args: {...}}` 来绑定关键字参数。框架没有内置的过滤器。

### 自定义 rollout 函数

`rollout.function` 接收 worker 的 `RolloutEnv` 和组计划，按顺序为每个计划返回一个样本列表。

每个分支用 `robot = env.for_context(context)` 取得所属本体的 `EmbodimentRollout`。通过 `robot.options.max_chunks`、`robot.options.max_episode_steps` 和 `robot.options.video_view_size` 读取块预算、episode 步数上限和视频视角尺寸。调用 `env.policy_observation(observation, context)` 时，框架会应用该本体配置的 `robot.policy_states` 状态变换。

调用 `await env.build(plan)` 获取分支上下文。在 rollout 中替换上下文时，保留元信息中的 `EMBODIMENT`。
