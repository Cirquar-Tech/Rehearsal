# 排错

[English](troubleshooting.md) | 简体中文

常见故障按发生的环节分组，错误信息按代码实际打印的原文引用。运行启动后才失败的，先看 `logs/<run>/run.log`；涉及奖励服务的，再看 `logs/<run>/rollout_workers/` 下的奖励服务日志。

## 推理服务

- `No healthy inference endpoint` 时核对 `deployment.json` 中的 WM 路由和实际宿主，检查阶段唤醒、服务日志和节点间端口连通性。请求失败后先确认宿主状态，避免重复提交。
- 出现 `WM router` 错误时，检查策略和 WM worker 能否通过集群内网访问 driver 的动态端口。重启前核对当前阶段与最早报错的 worker。模型 POST 失败后不会自动重试。
- `WM branch exceeds max_bytes` 表示一个分支已超过请求限制。先检查历史长度、分辨率和 memory 大小，再评估宿主内存是否允许增大预算。
- 每个节点独立校验分组。出现 `not a multiple` 时，按节点检查 WM 和 RM 的可用 GPU 数以及 DP、PP 配置，见[设备布局](serving.zh-CN.md)。

## 安装

| 现象 | 原因与解决办法 |
| --- | --- |
| `CUDA 13.0 toolkit not found` | 请先安装包含 `bin/nvcc` 的 CUDA Toolkit 13.0。若已安装，请核对[查找顺序](install.zh-CN.md#如何查找-cuda-工具包)，或导出 `REHEARSAL_CUDA_HOME` 指定工具包根目录。 |
| `Invalid REHEARSAL_CUDA_HOME` | 手动指定路径后，脚本会跳过自动查找。请确认 `"$REHEARSAL_CUDA_HOME/bin/nvcc" --version` 输出中有 `release 13.0`，或执行 `unset REHEARSAL_CUDA_HOME` 恢复自动查找。 |
| `<dir> already exists; remove it to reinstall.` | 环境目录已经存在。删掉它（或用 `--venv` 装到别处）后重新运行。 |
| `'NoneType' object has no attribute 'eglQueryString'`，或 OpenCV 无法导入 | 缺少某个 OpenGL 库，或者它加载不了（常见的是 `libGLdispatch.so.0`）。安装 `libglvnd0 libglx0 libopengl0`；在没有 `libEGL.so.1` 的虚拟机或物理机上，还要装 `libegl1`。如果容器运行时已经注入了 `libEGL.so.1.1.0`，不要再装 `libegl1`（dpkg 会报 `Invalid cross-device link`；如果已经装了，事后执行 `dpkg --configure -a`）。 |
| `Python 3.11 was not found` | 把 `python3.11` 放到 `PATH` 上，或用 `REHEARSAL_PYTHON311` 指定一个；可以用 `uv python install 3.11` 安装。 |
| 拉取 OpenPI 失败 | 检查能否访问 GitHub，或者把 `REHEARSAL_OPENPI_REPOSITORY` 指向镜像或本地裸仓库。commit 仍然是固定的。 |
| 下载很慢或超时 | 使用更近的 PyPI 镜像（`REHEARSAL_PIP_EXTRA_INDEX_URL`、`PIP_INDEX_URL`）和 Git 镜像，见 [install.zh-CN.md](install.zh-CN.md#镜像与受限网络)。 |
| causal-conv1d 编译很久或失败 | 它要为 `REHEARSAL_TORCH_CUDA_ARCH_LIST`（默认 `8.0;9.0`）中的每个架构编译 CUDA 代码。把架构限定为你实际使用的 GPU；内存小的机器调低 `MAX_JOBS`；用 `REHEARSAL_CAUSAL_CONV1D_WHEEL_DIR` 保存编译好的 wheel。 |

安装失败时，安装器会删除它创建的环境。

## 启动

| 现象 | 原因与解决办法 |
| --- | --- |
| `REHEARSAL runtime Python is not executable` | 环境（`.venv`，或 `REHEARSAL_VENV` 指定的位置）不存在。运行 `bash scripts/install.sh`。 |
| `Unknown example: <name>` | 使用 `bash train.sh --help` 列出的名字，不要带 `examples/` 或 `.yaml`。 |
| `<example> requires 4 Ray nodes. Start a Ray cluster ...` | 多节点运行需要外部的 Ray 集群和 `RAY_ADDRESS`。先启动一个集群（见 [running.zh-CN.md](running.zh-CN.md#多节点运行)），或者用 `cluster.num_nodes=1` 在单节点上运行。 |
| `Unable to reach Ray at <address>.` | `RAY_ADDRESS` 写错了，或者 head 节点没有运行。用 `.venv/bin/ray status --address=<address>` 检查。 |
| `Ray has <n> active node(s), but the recipe requires <m>.` | 30 秒内没有等到所有节点加入。在缺少的节点上启动 Ray，或者调低 `cluster.num_nodes`。 |

## 运行时的 CUDA

| 现象 | 原因与解决办法 |
| --- | --- |
| 奖励服务编译算子失败（找不到 `nvcc` 或 `ninja`） | 在仓库根目录执行 `source scripts/runtime_env.sh && rehearsal_bootstrap_runtime "$PWD"`，再检查 `nvcc --version` 和 `command -v ninja` 的输出。使用外部 Ray 集群时，请在[每个节点启动 Ray 前初始化环境](running.zh-CN.md#多节点运行)。 |
| 实际使用的 CUDA 工具包与预期不符 | Rehearsal 自动查找时会跳过不兼容的版本。如需指定某一套工具包，请在启动前导出 `REHEARSAL_CUDA_HOME`。初始化环境后，在同一终端检查 `CUDA_HOME` 和 `command -v nvcc` 的输出。 |
| `libcudart.so.13: cannot open shared object file` | SGLang 的显存回收功能会链接 `.venv` 自带的 CUDA 13 运行时（`.venv/lib/python3.11/site-packages/nvidia/cu13/lib`），`scripts/runtime_env.sh` 会把它加进 `LD_LIBRARY_PATH`。请通过 `train.sh` 启动，或者先执行初始化（`source scripts/runtime_env.sh && rehearsal_bootstrap_runtime "$PWD"`）。如果这个目录不存在，请重装 `.venv`。 |
| 在 A100 上报 FlashAttention 3 的错误 | FlashAttention 3 需要 Hopper GPU。Cosmos3 必须用它；PPO 的 critic 可以设置 `actor.model.critic.vision_attn_implementation=sdpa`。 |

## 奖励服务

托管奖励服务的宿主会等待 `/health_generate` 可用。日志在 `logs/<run>/rollout_workers/`。共用 GPU 时查找 `rollout<rank>-reward.log` 或 `world_model<rank>-reward.log`，独占 GPU 时查找 `reward<rank>-reward.log`。同一 worker 的额外服务会带编号，例如 `world_model0-reward-1.log`。

| 现象 | 原因与解决办法 |
| --- | --- |
| `<name> exited with <code> while starting; see <log>.` | 查看服务日志。常见原因：剩余显存放不下权重加 KV 池、缺少编译工具，或者 `engine_args` 中有模型不接受的参数值。 |
| `<name> did not serve within <t> s; see <log>.` | 服务还在加载或编译。第一次启动会编译算子（缓存在 `SGLANG_CACHE_DIR`，默认 `~/.cache/sglang`）；如果从慢速磁盘加载大模型需要更久，调大 `reward_model.server.options.timeout_seconds`。 |
| 服务启动时显存不足 | KV 池在权重之外还要容纳 `reward_model.inference_micro_batch_size × reward_model.max_length` 个 token。调小其中一个；在打分以外的时间释放权重（`reward_model.server.options.release_weights=true`）并让打分单独占一个阶段（`rollout.phases=[[policy,world_model],[reward]]`）；或者把模型切分到多张 GPU 上（`reward_model.server.gpus_per_server=2` 配合 `reward_model.server.options.engine_args.pp_size=2`）。 |
| `reward_model.server.options.engine_args cannot set [...]` | 这些参数由启动逻辑根据 `reward_model` 配置节推导，请改设配置节中对应的键。 |
| `reward_model.server.gpus_per_server (<k>) must equal ... pp_size` | 把两者设成相同的值。 |
| rubric 请求因为长度在服务端失败 | 提示词加上 `reward_model.max_new_tokens` 必须放得进 `reward_model.max_length`；提示词从不截断。调大 `max_length`（KV 池随之增大）。 |
| `rollout/invalid_reward_fraction` 偏高 | 无法解析、或因达到 `reward_model.max_new_tokens` 而截断的 rubric 回答不产生奖励，训练会忽略这些分支，原始回答保留在运行日志中。检查 `max_new_tokens` 和协议。 |

## 资产缺失或不匹配

大多数缺失的模型文件，会在训练进程校验配置时（Ray worker 启动之前）连同缺失的路径一起报出来。典型的信息有：

- `Saros <key> file does not exist: <path>`
- `OpenPI checkpoint file missing: <path>`（策略的 `model.safetensors` 或它的归一化统计量）
- `reward_model.model.path must contain a local checkpoint config.json.`
- `<path> is missing; not a GigaWorld checkpoint.`

请按 [assets.zh-CN.md](assets.zh-CN.md) 的目录结构把资产放到 `data/` 和 `models/` 下，或者把 `REHEARSAL_DATA_ROOT`、`REHEARSAL_MODEL_ROOT` 指向已有的副本，也可以覆盖单个条目（例如 `paths.robodojo.policy=/your/path/policy`）。多节点运行时，这些路径必须在每个节点上都有效。

| 现象 | 原因与解决办法 |
| --- | --- |
| `OpenPI requires an existing local tokenizer. Set OPENPI_DATA_HOME ...` | 把 `paligemma_tokenizer.model` 拷贝到 `$OPENPI_DATA_HOME/big_vision/`（默认是 `~/.cache/openpi/big_vision/`）。不会自动下载。 |
| `Saros <key>_path requires a Diffusers directory` | 检查 [Wan 组件路径](assets.zh-CN.md)。VAE 和文本编码器目录要包含 `config.json`，分词器目录要包含 `tokenizer_config.json` 和词表。 |
| `DiffusionSpec failed its startup health check` | 在 WM worker 的日志中找到最早的 scheduler 报错。确认每个节点都能导入插件、读取模型和写入缓存。启动器要求子进程存活且 scheduler 能响应探测，失败时会关闭引擎并释放端口锁。 |
| 世界模型拒绝它的配置或附属配置文件 | 附属配置文件（`saros_config.json`、`gigaworld_config.json`、Cosmos 的服务约定）必须是和这些权重一起保存的那一份，其中的本体也必须与示例一致。不要混用检查点和附属配置文件。 |
| `... was made with another rubric file than ...` | `windows.json` 和 `rubrics.json` 来自不同的版本，请使用配套的那一对。 |
| `RoboCasa <task> episode count differs from data.` | 数据集中每个任务的 episode 数与 `offline_data.expected_episodes` 不一致。按你的数据修改它。 |

## W&B

| 现象 | 原因与解决办法 |
| --- | --- |
| 训练一开始就报 W&B 登录或网络错误 | 从 `runner.logger.logger_backends` 中移除 `wandb` 即可恢复本地记录。要离线使用 W&B，可设置 `runner.logger.wandb_mode=offline`。要在线使用 W&B，请检查登录状态或 `WANDB_API_KEY`，以及代理设置 `WANDB_HTTPS_PROXY`。 |

## 显存不足

toy 将生成、打分和训练分成三个阶段。请先从运行日志定位显存不足的阶段，再调整对应的设置。

| 阶段 | 改什么 |
| --- | --- |
| 奖励打分 | 让打分单独占一个阶段（`rollout.phases=[[policy,world_model],[reward]]`）、设置 `reward_model.server.options.release_weights=true`、调小 `reward_model.inference_micro_batch_size` 或 `reward_model.max_length`，或者每个服务用更多 GPU（`gpus_per_server` 配合 `engine_args.pp_size`） |
| 生成 | 调小 `world_model.inference_micro_batch_size`；保持 `world_model_env.model.serving.release_memory=true`，让世界模型在生成以外的时间休眠 |
| 训练 | 调小 `actor.micro_batch_size`，设置 `actor.fsdp_config.sharding_strategy=full_shard`、`actor.fsdp_config.gradient_checkpointing=true` |

这些改动都不会改变每次更新的样本量。显存不足过的运行，应当（从最近一次已提交的检查点）重新启动，而不是在原来的进程里继续。

主机内存：开启 `release_weights: true` 时，每个奖励服务在释放权重期间都会在 CPU 上保留一份权重副本，所以一个节点运行几个服务，就需要相应份数的主机内存。

## 意外结束或续训的运行

| 现象 | 原因与解决办法 |
| --- | --- |
| `No rollouts left at update <n> (...); ending the run.` | 正常结束。`retire_full` 已移出所有锚点，或回放已读完连续提交的各步数据。 |
| `No aligned layout found for step` | 部分 rank 的行数不足以分出所需数量的非空微批。显存允许时可增大 `actor.micro_batch_size`，也可减少训练 rank 数。参见[一次更新的规模](configuration.zh-CN.md#一次更新的规模)。 |
| `Invalid rollout step` 或 `Rollout step <dir> is incomplete.` | 检查报错路径下是否缺少某个 rank 的文件，或保存过程是否中断。[训练回放](running.zh-CN.md#从保存的-rollout-训练)需要完整的步骤数据和原始清单。 |
| `Update <n> kept no group to train on.` | `rollout.group_filters` 中的组过滤器丢弃了这次更新的所有组。 |
| `Every branch of the update had an invalid reward.` | 这次更新中没有一个奖励回答可用。检查奖励服务的日志、`reward_model.max_new_tokens` 和协议。 |
| `<dir> is not a committed checkpoint.` | `runner.resume_dir` 必须是带 `_COMMITTED.json` 的 `global_step_<N>` 目录；`.incomplete` 目录从未提交过。 |
| `Checkpoint <dir> exists and is not overwritten.` | 续训的运行要写入的日志目录里已经有更新的检查点。请续训到一个新的日志目录（使用新的 `RUN_TAG`，默认就是如此）。 |
| `<dir> was evaluated with another protocol` | 这个检查点所在的运行用不同的设置做过模拟器评估；请保持 `env.eval.simulator` 不变，或者关闭评估。 |
| 续训后修改学习率不起作用 | 续训会恢复检查点中保存的优化器状态。 |
