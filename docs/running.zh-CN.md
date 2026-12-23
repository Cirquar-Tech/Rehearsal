# 运行

[English](running.md) | 简体中文

## 运行 Toy Example

运行 `bash train.sh` 时，默认使用 [`robodojo/toy` 训练示例](../examples/robodojo/toy.yaml)。π0.5 策略和 Saros 世界模型从 RoboDojo 的录制数据出发生成轨迹，Rubric 奖励模型根据图像打分。示例运行三轮 GRPO 更新，用于检查训练流程和权重同步是否正常。三轮更新不足以判断策略是否有提升。

### 检查配置

[安装](install.zh-CN.md)完成后，在仓库根目录查看组合后的配置。这一步不会启动 Ray、读取检查点或申请 GPU。

```bash
bash train.sh --check-config
```

如果还有必填项（`???`）未设置，这条命令会列出缺失值。配置完整时按 `config.yaml` 的结构打印[运行参数和本体参数](configuration.zh-CN.md#运行参数和本体参数)。在 toy 示例中，可查看顶层的 `rollout.phases` 和 `embodiments.robodojo.offline_data.tasks` 中的任务列表。如需用脚本读取 YAML，遍历 `cfg["embodiments"]` 即可取得所有本体名。训练进程还会校验模型、数据和协议。

### 第一次运行

1. 按[数据准备说明](data.zh-CN.md#解压数据包)将示例轨迹、奖励窗口和评分量表放入 `data/robodojo/`。
2. 在一台 8 卡机器上准备[模型资产和 ARX-X5 的 URDF 文件](assets.zh-CN.md)。策略、世界模型和奖励模型的检查点均需另行提供。

```bash
bash train.sh
```

当 `cluster.num_nodes=1` 且未设置 `RAY_ADDRESS` 时，训练进程会启动本地 Ray 集群，随进程一起结束。每张卡上默认有一个训练 rank 以及彼此独立的策略和世界模型 worker。策略和世界模型一起生成轨迹，奖励服务对排队的请求打分，然后训练端更新策略并同步权重。

查看[运行目录](#日志与输出)里的 `metrics.jsonl`。每次更新预期有 16 组、每组 4 个分支，共更新三次。检查 `rollout/invalid_reward_fraction` 和 `train/loss`，再确认最后一个检查点中已写入 `_COMMITTED.json`。

## 参数覆盖

通过 Hydra 覆盖参数，可以在不改 YAML 的情况下检查单项改动。

```bash
bash train.sh --check-config runner.max_epochs=1
```

`key=value` 修改一个键，`+key=value` 添加新键，`~key` 删除键，`group=option` 切换配置组。值里带方括号或空格时要加引号。各个键和配置组的含义见 [configuration.zh-CN.md](configuration.zh-CN.md)。

### 训练选项

在 RoboDojo 示例中，追加 `algorithm=ppo` 可切换到 GAE，追加 `algorithm=sequence_advantage` 可使用序列级优势。两者默认需要将 `paths.critic` 指向本地 Qwen3.5-0.8B 检查点。

- [调整采样和损失权重](algorithms.zh-CN.md)或[复现动作噪声](algorithms.zh-CN.md#动作采样种子)。
- [自定义优势和策略损失](algorithms.zh-CN.md#自定义算法函数)，或[接入自己的 Critic](algorithms.zh-CN.md#自定义-critic)。
- [替换策略、世界模型或奖励模型](configuration.zh-CN.md#外部模型)。
- [单独生成 rollout](#只跑-rollout)，再[回放已保存的数据进行训练](#从保存的-rollout-训练)。

### 自定义配置

把 `examples/robodojo/toy.yaml` 复制到 `examples/<body>/<name>.yaml`，修改配置组、任务列表、数据路径和 `runner.logger.experiment_name`。确保策略、世界模型和奖励模型的相机与动作协议匹配。运行 `bash train.sh --help` 查看自动发现的配置名。把尖括号中的占位符替换为自己的名称，用 `bash train.sh --config <body>/<name> --check-config` 检查新配置，去掉 `--check-config` 即可开始训练。

Git 会忽略 `examples/<body>/local*.yaml` 和 `configs/paths/local*.yaml`。例如，把 toy 示例和默认路径配置分别复制到 `examples/robodojo/local.yaml` 和 `configs/paths/local.yaml`，再用 `bash train.sh --config robodojo/local --check-config paths=local` 检查这两份配置。分享输出前请先检查其中的本机路径。

## 多节点运行

多节点运行使用你自己启动的 Ray 集群。每个节点都需要同一份代码、同一个 `.venv`，以及相同的数据、模型和日志路径（共享文件系统）。训练 rank 会把各自的检查点分片写进这次运行的日志目录，所以日志目录也必须共享。

Ray worker 会继承所在节点上 `ray start` 进程的环境。请在每个节点启动 Ray 前，先初始化运行环境，让脚本[自动查找 CUDA 13.0](install.zh-CN.md#如何查找-cuda-工具包)。如果某个节点需要手动指定工具包路径，请在该节点上先导出 `REHEARSAL_CUDA_HOME`。如果虚拟环境装在 `.venv` 以外的位置，还要设置 `REHEARSAL_VENV`。

将各节点的 `RAY_HEAD_IP` 设为 head 节点地址，再根据节点角色选择对应的启动命令。

```bash
cd /your/path/Rehearsal
source scripts/runtime_env.sh && rehearsal_bootstrap_runtime "$PWD"

.venv/bin/ray start --head                       # head 节点
.venv/bin/ray start --address="$RAY_HEAD_IP:6379"     # 其他每个节点
```

训练进程会在启动 worker 前把资产路径转成绝对路径。请确保所有节点都能通过这些路径读取数据和模型。

以两个节点为例，只需在 head 节点上启动一次训练。

```bash
export RAY_ADDRESS="$RAY_HEAD_IP:6379"
bash train.sh cluster.num_nodes=2
```

设置了 `RAY_ADDRESS` 时，启动器最多等待 30 秒，直到集群中活跃节点数达到 `cluster.num_nodes`，然后接入。它从不停止外部集群。没有设置 `RAY_ADDRESS` 时，多节点训练会直接报错，并提示如何启动集群。通过 `actor.ranks` 和 [rollout 槽位](configuration.zh-CN.md#gpu-分配)可以指定 GPU 数量，分别放置策略和世界模型 worker。

## 运行时环境

`scripts/runtime_env.sh` 负责设置 `scripts/install.sh` 构建好的环境：仓库下的 `.venv`，或者 `REHEARSAL_VENV` 指定的位置。

| 变量 | 值 |
| --- | --- |
| `REHEARSAL_PYTHON` | 环境里的解释器 |
| `CUDA_HOME`、`REHEARSAL_CUDA_HOME` | 找到 CUDA 13.0 后，两个变量都指向选定的工具包根目录。 |
| `PATH` | 找到 CUDA 13.0 后，优先使用虚拟环境中的 `ninja` 和选定工具包中的 `nvcc`。 |
| `LD_LIBRARY_PATH` | 把 `.venv` 自带的 CUDA 13 运行时（`nvidia/cu13/lib`）加到最前面，SGLang 的显存回收功能需要它 |
| `PYTHONNOUSERSITE=1`、`PYTHONUNBUFFERED=1` | 只使用环境里的包；输出不缓冲 |
| `TOKENIZERS_PARALLELISM=false` | 每个节点上进程很多，不让 tokenizer 再开线程池 |
| `TORCHINDUCTOR_COMPILE_THREADS=1` | 每个进程只用一个 `torch.compile` 编译线程 |
| `CUDA_DEVICE_ORDER=PCI_BUS_ID` | GPU 编号与 `nvidia-smi` 的顺序一致，在所有进程中都相同 |
| `RAY_USAGE_STATS_ENABLED=0` | 不上报 Ray 的使用统计 |
| `http_proxy`、`https_proxy`、`all_proxy`、`grpc_proxy`（大小写两种） | 清除：Ray 的 gRPC 通信会读取这些变量，而它必须直连 |

如果你已经设置了表中的 Python、分词器、TorchInductor、设备排序或 Ray 使用统计选项，脚本会保留这些设置。[多节点运行](#多节点运行)时，每个节点都要在启动 Ray 前初始化环境。

要用同样的环境运行其他入口（或任何 Python 脚本），先执行初始化：

```bash
source scripts/runtime_env.sh && rehearsal_bootstrap_runtime "$PWD"
```

`train.sh` 在仓库根目录下运行，所以配置里的相对路径（资产根目录 `data` 和 `models`、日志目录）都相对于仓库。每个入口都会在 worker 启动前把它们转成绝对路径，其他节点上的 worker 因此读到的是同样的文件。

## 资产

`configs/paths/default.yaml` 默认从仓库的 `data/` 读取数据，从 `models/` 读取模型。如需更换根目录，可设置 `REHEARSAL_DATA_ROOT` 或 `REHEARSAL_MODEL_ROOT`。单个路径可以用 Hydra 覆盖，例如 `paths.robodojo.policy=/your/path/policy`。目录结构、所需资产以及发布情况见 [assets.zh-CN.md](assets.zh-CN.md)。如果要用完全不同的目录结构，可以新建一份键相同的 `configs/paths/<name>.yaml`，再用 `paths=<name>` 选用它。

世界模型的附属配置文件（`saros_config.json`、`gigaworld_config.json`、Cosmos 的服务约定）属于对应的权重，两者要指向同一个检查点。

OpenPI 策略还需要 PaliGemma tokenizer，位置是 `$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model`（默认在 `~/.cache/openpi/` 下）。这就是 OpenPI 从 `gs://big_vision/` 下载的那个文件；Rehearsal 不会去下载它，请在第一次运行前自己拷贝过去。

## 日志与输出

每次运行都写到 `runner.logger.log_path`，默认是仓库下的 `logs/<实验名>-<运行标签>/`（例如 `logs/robodojo_toy-YYYYMMDD-HHMMSS/`）。运行标签取 `RUN_TAG`，没有设置时取启动时间。想放到别处，覆盖 `runner.logger.log_path` 即可。

| 路径 | 内容 |
| --- | --- |
| `run.log` | 训练进程打印的全部输出 |
| `command.sh` | 完整的训练命令，包括覆盖参数 |
| `environment.json` | 解释器、所有已安装的包及其版本，以及仓库的 revision |
| `config.yaml` | 解析后的运行配置，含 `embodiments` 映射 |
| `config.<名字>.yaml` | 运行参数与该本体生效参数合并后的完整配置 |
| `metrics.jsonl` | 每次更新一行指标，以 `global_step` 为键 |
| `tensorboard/`、`wandb/` | 默认写入本地 TensorBoard 日志。仅启用 W&B 时才创建 `wandb/`。 |
| `<experiment_name>/checkpoints/global_step_<N>/` | 已提交的检查点 |
| `deployment.json` | [推理服务](serving.zh-CN.md)的设备、角色、进程、端口和副本请求量 |
| `rollout_workers/` | 托管奖励服务日志 `<role><rank>-reward.log`，角色为 `rollout`、`world_model` 或 `reward`。同一 worker 的额外服务在 `.log` 前加 `-1`、`-2` 等编号。 |
| `eval/` | 开启评估时的模拟器评估结果 |

控制台先打印每个角色的位置，再按以下格式打印每次更新的摘要。

```text
update 3/3: rollout ...s, train ...s, step ...s, branches 64, rows ..., score ..., invalid ...%, loss ..., kl ..., actor_grad_norm ...
```

启用 critic 后还会输出 `critic_grad_norm`。两项梯度范数均在裁剪前计算。
在 `train/actor/` 和启用 critic 时的 `train/critic/` 下，`optimizer_steps` 统计训练器初始化以来
成功执行的优化步数，`skipped_step` 表示本次更新中跳过的优化步所占的比例。
若某个优化器的所有参数都没有梯度（`grad is None`），或梯度范数不是有限值，该优化器会跳过这一步。全零的梯度张量仍算有梯度。

`perf/rollout/policy/` 下的 `value_items`、`value_batches` 和 `value_time` 分别记录单独估值的观测数、批次数和耗时（秒），不含随动作一起计算的价值。策略服务的总计已包含这些单独估值请求。

`REHEARSAL_LOG_LEVEL=DEBUG` 会额外打印每个 rollout 阶段的耗时。多个 worker 输出相同的行时，Ray 会把它们折叠起来；在启动环境中设置 `RAY_DEDUP_LOGS=0` 可以看到每一行。

## 指标与 W&B

指标沿用 [slime](https://github.com/THUDM/slime) 的前缀约定：

| 前缀 | 衡量什么 | 例子 |
| --- | --- | --- |
| `rollout/` | 生成了什么、得分如何 | `rollout/score_mean`、`rollout/invalid_reward_fraction`、`rollout/branches`、`rollout/advantage/...`、`rollout/reward/...`、`rollout/sampler/...` |
| `train/` | 优化过程 | `train/loss`、`train/approx_kl`、`train/actor/grad_norm`、`train/critic/grad_norm`（启用 critic 时）、`train/branches`、`train/rows` |
| `perf/` | 耗时（单位为秒，名字以 `_time` 结尾）、吞吐、显存 | `perf/rollout_time`、`perf/train_time`、`perf/sync_time`、`perf/step_time`、`perf/rollout/<phase>/run_time` |
| `eval/` | 模拟器评估 | `eval/success_rate`、`eval/episodes` |

每次更新默认只把指标写入本地的 `metrics.jsonl` 和 `tensorboard/`。只有在 `runner.logger.logger_backends` 中加入 `wandb` 后，Rehearsal 才会初始化 W&B。即使已经登录或设置了 `WANDB_MODE=online`，默认也不会上传。

如需同时使用 TensorBoard 和 W&B，请在训练命令末尾加上 `'runner.logger.logger_backends=[tensorboard,wandb]'`。在线模式会将标量指标和解析后的运行配置发送给 W&B。启用上传前，请检查配置中是否包含内部路径等敏感信息。Rehearsal 不会上传视频、rollout 或检查点。

| 设置 | 作用 |
| --- | --- |
| `runner.logger.project_name` | W&B 项目（默认 `rehearsal`） |
| `runner.logger.experiment_name` | W&B 运行名，同时也是检查点目录的名字 |
| `runner.logger.wandb_mode` | `online`、`offline`、`disabled`，或保留默认值 `null`，由 SDK 根据 `WANDB_MODE` 等设置决定 |
| `runner.logger.wandb_init_timeout` | 允许 W&B 启动运行的时间，单位秒（默认 300） |
| `runner.logger.logger_backends=[]` | 仅将指标写入 `metrics.jsonl` |

启用 W&B 后，训练进程会在加载模型前初始化它。在线运行时，请先用 `wandb login` 登录或设置 `WANDB_API_KEY`。Rehearsal 本身不处理凭据。`scripts/runtime_env.sh` 会清除通用的代理变量，如果需要代理，请用 `WANDB_HTTPS_PROXY` 给 W&B 单独指定代理。离线运行结束后，可以对 `logs/<run>/wandb/` 下的运行目录执行 `wandb sync` 上传。

### Rollout 吞吐

训练和独立 rollout 使用相同的计时方式。`perf/rollout_time` 记录 `RolloutManager` 从规划开始到生成、评分、组审查和可选保存全部完成的墙钟时间。计数以评分结算后、组过滤前的全部分支为准。延迟评分可能截短分支，因此计入吞吐的块数可能少于服务实际处理的块数。

| 指标 | 计算方式 |
| --- | --- |
| `perf/rollout/branches_per_sec` | `rollout/branches` 除以 `perf/rollout_time` |
| `perf/rollout/chunks_per_sec` | `rollout/chunks` 除以同一段时间 |
| `perf/rollout/branches_per_gpu_sec` | 每秒分支数除以托管的策略、世界模型和奖励模型使用的物理 GPU 去重总数。CPU 运行或使用外部奖励服务时省略此项。 |

旧版日志将各 worker 的分支吞吐相加。比较不同运行时，请先确认统计口径一致。回放保存的 rollout 时用 `perf/replay_time` 记录读取耗时，省略实时生成吞吐。

## 停止运行

在启动器的终端按 Ctrl-C，或给它发 `SIGTERM`。启动器会停止训练进程，训练进程随之结束它的 Ray actor 和自己启动的 Ray 集群。如果启用了 W&B，训练进程还会把本次 W&B 运行标记为失败。被中断的运行不会写检查点，可以从最近一次已提交的检查点继续训练。

## 检查点与续训

每隔 `runner.save_interval` 次更新，以及最后一次更新之后，都会写一个检查点（`save_interval: 0` 表示从不保存），位置是 `<日志目录>/<experiment_name>/checkpoints/global_step_<N>/`：

| 路径 | 内容 |
| --- | --- |
| `actor/dcp_checkpoint/` | 训练端的模型和优化器状态 |
| `actor/model_state_dict/full_weights.pt` | 完整的策略权重，供评估使用 |
| `state.json` | 已完成的更新次数、上下文采样器的状态、评估状态 |
| `_COMMITTED.json` | 最后写入 |

如果某个优化器还没执行过更新，保存和恢复检查点时，它为各参数维护的状态都保持为空。

检查点先以 `global_step_<N>.incomplete` 的名字写入，写完后才重命名。只有带 `_COMMITTED.json` 的 `global_step_<N>` 目录才能用来续训。续训要求 `state.json` 格式版本为 2。采样器会比对来源设置、相对文件名、文件大小、修改时间和有序锚点键，无法识别所有大小和修改时间均未变化的内容改动。更换数据、模型或评分规则后请开始新训练。检查点包含文件名和任务标识，请勿公开发布。

要从第 2 步继续，请先将 `RUN_DIR` 设为原训练日志目录。

```bash
bash train.sh \
    runner.resume_dir="$RUN_DIR/robodojo_toy/checkpoints/global_step_2"
```

续训会恢复策略（和 critic）及其优化器状态、采样器的状态（比如 `retire_full` 已经移出的起点）以及更新次数，然后一直运行到 `runner.max_epochs`。Rehearsal 不会把配置、资产和代码与保存检查点时的版本作比较；改动了某项设置对这次运行意味着什么，需要你自己判断。开启了模拟器评估的运行，会拒绝使用在另一套评估协议下评估过的检查点。

## 缓存

| 缓存 | 位置 | 说明 |
| --- | --- | --- |
| Triton | `TRITON_CACHE_DIR`（默认 `~/.triton/cache`） | 编译好的 Triton 算子 |
| SGLang 算子 | `SGLANG_CACHE_DIR`（默认 `~/.cache/sglang`） | 服务第一次需要某个算子时，SGLang 会用 `nvcc` 和 `ninja` 编译它，所以第一次启动比较慢 |
| OpenPI | `OPENPI_DATA_HOME`（默认 `~/.cache/openpi`） | 必须包含 `big_vision/paligemma_tokenizer.model`；不会自动下载 |

## 其他入口

请在仓库根目录下、执行过环境初始化（`source scripts/runtime_env.sh && rehearsal_bootstrap_runtime "$PWD"`）之后运行下面这些入口。和训练一样，用到 Ray 的入口会接入 `RAY_ADDRESS` 指定的集群，或者自己启动一个。

### 只跑 rollout

为某个示例生成想象 rollout 并保存到磁盘，不做训练：

```bash
.venv/bin/python -m rehearsal.cli.rollout --config-dir examples --config-name robodojo/toy \
    rollout.steps=2 rollout.save.dir=var/rollouts/toy
```

仅运行 rollout 时使用相同的[策略和世界模型槽位配置](configuration.zh-CN.md#gpu-分配)，无需预留训练 rank。`rollout.save.videos=N` 让每个策略 worker 每步最多录制 N 个分支的视频。命令行工具将指标写入 `<dir>/rollout_metrics.jsonl`。

请选择 driver 和 worker 共享的目录。在每个已完成的 `step_<NNNNNN>/` 下，`rank_<NNN>/` 保存各 worker 的样本，`groups.json` 记录得分、分支结束方式及组过滤结果，`_COMMITTED.json` 保存整步清单。保存时若目标步骤目录已存在会报错。

第一步成功后，命令行工具才会写入 `config.yaml` 和各本体的 `config.<名字>.yaml`，整次运行只写一次。如果 `step_000000/` 已存在，原配置会保留。续训若会重复写入已保存的步骤，请换一个 `rollout.save.dir`。

### 从保存的 rollout 训练

将 `rollout.load_dir` 指向各步目录的父目录，并关闭模拟器评估。训练只读取带 `_COMMITTED.json` 的[已提交步骤](architecture.zh-CN.md#保存的-rollout)，生成时被过滤的组仍然排除在训练之外。

```bash
bash train.sh rollout.load_dir=var/rollouts/toy
```

回放时沿用原运行的配方、[本体配置](embodiments.zh-CN.md#一次运行里的多个本体)和插件版本。配方仍需能完整解析。回放会校验训练参数、策略和算法所需的 critic，跳过推理服务和权重同步配置校验，无需原始录制数据、世界模型或奖励模型资产。

框架核对保留样本的本体名，OpenPI 还会校验每一行的本体索引。即便只训练一个本体，也需要重新生成旧版未标注本体的 rollout 和采样器状态。混训中的某一步可以只包含一个本体。保存的步骤无法标识插件版本，也无法列出该步未出现的本体。

连续的完整步骤读完后，回放正常结束。首次请求的步骤缺失、步骤中间有缺口、保存中断、缺少 rank 目录或必需文件都会报错。同一步的正式目录和残留暂存目录同时存在时，以正式目录为准。

### 模拟器评估（RoboCasa）

Rehearsal 中的 RoboDojo 不提供模拟器评估。要评估 RoboCasa 策略，请自备 RoboCasa 配置并安装模拟器。设置方法、命令行选项和训练期间的固定场景评估见[模拟器评估](simulator-evaluation.zh-CN.md)。

### 手动启动奖励服务

训练会自己启动奖励服务。如果想手动启动一个，比如通过 `reward_model.server.urls` 共享给训练使用：

```bash
.venv/bin/python -m rehearsal.rewards.sglang.serve robodojo/toy --gpu 0 --port 8000
```

它会组合并校验示例配置（示例名后面可以跟覆盖参数），打印推导出的 `sglang.launch_server` 命令，并在前台运行。`--host` 指定监听地址（默认 `127.0.0.1`）。

## 环境变量

| 变量 | 由谁读取 | 作用 |
| --- | --- | --- |
| `RAY_ADDRESS` | 启动器、各入口 | 接入这个 Ray 集群 |
| `RUN_TAG` | 配置 | 日志目录名中的运行标签 |
| `REHEARSAL_DATA_ROOT`、`REHEARSAL_MODEL_ROOT` | 配置 | 资产根目录（见 [assets.zh-CN.md](assets.zh-CN.md)） |
| `REHEARSAL_CUDA_HOME` | `scripts/runtime_env.sh` | 可选。手动指定 CUDA 13.0 工具包根目录，跳过[自动查找](install.zh-CN.md#如何查找-cuda-工具包)。 |
| `REHEARSAL_VENV` | `scripts/runtime_env.sh` | 环境不是 `.venv` 时，环境所在的位置 |
| `REHEARSAL_LOG_LEVEL` | 所有进程 | `DEBUG` 会打印各个 rollout 阶段的耗时 |
| `WANDB_API_KEY` | W&B | 你的 API key，可以代替 `wandb login` |
| `WANDB_MODE` | W&B | 没有网络时设为 `offline` 或 `disabled` |
