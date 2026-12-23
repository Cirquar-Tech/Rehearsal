# 奖励

[English](rewards.md) | 简体中文

用 `reward_model.type` 选择奖励插件。内置的 `sparse` 和 `rubric` 都通过 SGLang SRT 推理。[自定义插件](#自定义奖励插件)可以在本地打分，也可以复用 SRT。每次运行选一种奖励，与世界模型独立配置。

| | 稀疏奖励 | rubric 奖励 |
| --- | --- | --- |
| `reward_model.type` | `sparse` | `rubric` |
| 类 | `SparseRewardModel`（`rehearsal/rewards/sparse.py`） | `WindowRubricRewardModel` 的子类（`rehearsal/rewards/window_rubric.py`）：`RoboCasaRubricRewardModel`、`RoboDojoRubricRewardModel`、`AlohaRealWorldRubricRewardModel`、`BAJIERubricRewardModel`、`UnitreeRubricRewardModel` |
| 打分对象 | 每一帧生成的画面（或最后一帧），各自独立：从两个回答 token 中读出成功概率 | 一段连续观测组成的窗口，模型生成一段回答，按这个窗口的 rubric 评判一次 |
| 奖励 | 块最后一步上的 0/1 或成功概率；成功可以结束 episode | 补全窗口的那个块，其最后一步上的 rubric 得分 |
| 起点 | 任意，包括 `offline_data.sampling: uniform_anchors` | 只能是奖励窗口（`offline_data.sampling: windows`） |
| 配置组 | `configs/reward_model/sparse.yaml` | `configs/reward_model/rubric.yaml` |

## 协议文件

[RoboDojo toy 示例](../examples/robodojo/toy.yaml) 选择 `robodojo_toy` 配置组。它继承 `robodojo_rubric`，使用仓库中[唯一的示例协议](../configs/reward_model/protocols/robodojo_toy.yaml)。这个教学示例对 40 帧观测整体打分，每帧包含三个视角。模型只需返回一个 JSON 对象，例如 `{"rating": 1}` 表示部分完成。评分 0、1、2 分别对应奖励 0、0.5、1，无需输出推理过程。训练时按标准逐项打分的检查点可能会返回无法解析的回答。

其余内置配置组都需要显式设置 `reward_model.protocol`。将匹配检查点的协议 YAML 保存在仓库外，可以用以下命令检查配置组合。

```bash
bash train.sh --check-config reward_model=robodojo_rubric reward_model.protocol=/your/path/my_rubric.yaml
```

`--check-config` 检查组合后的配置。训练前还需确认检查点与提示词、图像处理方式、回答格式相匹配。协议的 `type` 必须与 `reward_model.type` 一致。若 rubric 文件声明了 `protocol.name`，它必须等于协议文件去掉扩展名后的名字，以上例为 `my_rubric`，toy 为 `robodojo_toy`。Aloha 与 BAJIE 联合运行时，分别设置 `embodiments.realworld.reward_model.protocol` 和 `embodiments.bajie.reward_model.protocol`。检查点路径、成功阈值、奖励形式和软性权重仍放在运行配置里。

### 共用的部分

两类协议共用 `prompt` 和 `images` 两部分（`rehearsal/rewards/protocol.py`）。

| 键 | 默认值 | 含义 |
| --- | --- | --- |
| `prompt.system`、`prompt.user` | 没有 system 轮 | `str.format` 模板；字面上的花括号要写成 `{{ }}` |
| `prompt.images` | `after_text` | 图像放在用户文本之后，或之前（`before_text`） |
| `prompt.observation_prefix`、`prompt.observation_suffix` | 空 | 每个观测的图像前后附加的文本；只能使用 `{index}` |
| `prompt.chat_template_kwargs` | `{}` | 传给检查点对话模板的参数，比如 `enable_thinking` |
| `prompt.generation_prompt` | 不检查 | 设置后，渲染出的对话必须以它结尾，这样对话模板被改动时能及时发现 |
| `images.cameras` | 必填 | 相机名称及顺序。本体需要提供这些视角，世界模型也需要生成这些视角。 |
| `images.layout` | `side_by_side` | 一个观测的各个视角并排拼成一张图，或者每个视角一张图（`separate`） |
| `images.size`、`images.resize` | 不缩放、`bilinear` | 先把每个视角缩放到 `[高, 宽]`（`bilinear` 或 `bicubic`） |
| `images.cell` | 无 | 把缩放后的视角居中放进一个 `[高, 宽]` 的黑色画布 |
| `images.swap_red_blue` | `false` | 用于以 BGR 图像训练的模型；只改动奖励模型拿到的那份副本 |
| `images.processor_kwargs` | `{}` | 检查点 processor 的参数，比如像素范围 `min_pixels` 和 `max_pixels` |
| `images.fit` | `processor` | 由谁把图像调整到模型的 patch 网格：服务端的 `processor`，或者 `qwen_vl_utils`，后者像 Qwen-VL SFT 的数据加载器那样预先调整好，服务端就不会再缩放一次 |

## 稀疏奖励

设置 `type: sparse`，只写一个用户轮 `prompt.user`，模板字段只有 `{instruction}`，省略系统轮。将 `answer.format` 设为 `token_choice`，`answer.score` 设为 `softmax`。`answer.tokens.negative` 和 `answer.tokens.positive` 应为两个不同的字符串，在检查点的分词器下各占一个 token。`frames` 可选 `all` 或 `last`。设置 `aggregation.chunk: max`，并为 `aggregation.terminate_on_success` 填写布尔值。

每个要打分的帧都是一个请求：只包含这一帧中协议指定的相机画面和任务指令，不带历史、动作或状态。服务端返回两个回答 token 的对数概率，二分类 softmax 得到 P(成功)。只要有一个被打分的帧达到 `reward_model.success_threshold`（默认 0.5），这个块就算成功。`reward_model.reward` 决定块的最后一步拿到什么：`binary` 写入 0 或 1，`probability` 写入最好那一帧的概率。开启 `terminate_on_success` 时，成功的块会结束这个分支。

## rubric 奖励

所有内置 rubric 评分器都只用协议指定的相机图像作为观测。任务指令、子任务目标和评分标准说明要评判什么。窗口和提示词中都不包含机器人状态、策略动作或夹爪测量值。

### 窗口与 rubric

rubric 奖励评判的是奖励窗口：录制 episode 中的一段区间，它的第一帧同时也是一条想象 rollout 的起点。窗口文件（`offline_data.windows_path`）列出这些窗口，每个窗口都写明自己的 rubric 和目标；rubric 文件（`reward_model.rubrics_path`）为每个子任务阶段保存一份 rubric，包含硬性标准、软性标准和评分锚点。两种文件的格式见 [data.zh-CN.md](data.zh-CN.md)。因此 rubric 奖励要求 `offline_data.sampling: windows`。

启动 worker 前，框架会检查文件格式、窗口长度及文件声明的协议名称。请使用配套的窗口、rubric 和提示词。这些检查无法识别模板或提示词正文的变化。

### 一个窗口如何打分

窗口从分支的录制锚点观测开始，接着是世界模型为这个分支生成的观测。启动 worker 前会检查协议中的 `window.observations` 是否同时等于 `env.train.max_steps_per_rollout_epoch` 和 `env.train.max_imagined_chunks_per_episode × world_model.target_length`。

窗口为 40 个观测、每块 20 步时，每个分支需要恰好两个块。第一个块只记录下来，第二个块补全窗口。补全后的窗口用协议的提示词渲染，通过贪心生成得到评判，严格解析后转换为那个块最后一步上的奖励。窗口随分支保存在它的上下文里，所以分支之间从不共用历史。这个奖励不会结束 episode。

回答无法解析、达到 `max_new_tokens` 被截断，或分支在窗口补全前结束时，这条分支没有有效奖励，训练会忽略它。无效回答的原文保留在运行日志里。即使一组只剩一条有效分支，[自定义优势函数](algorithms.zh-CN.md#自定义算法函数)仍能使用它。内置 GRPO 估计器会丢弃有效分支不足两条的组。

### rubric 协议的键

[RoboDojo toy 协议](../configs/reward_model/protocols/robodojo_toy.yaml) 展示了完整的 `rating` 配置。

| 键 | 含义 |
| --- | --- |
| `prompt.rubric_fields` | 在 `{rubric}` 中展示的 rubric 字段 |
| `window.observations` | 每个窗口的观测数 |
| `answer.kinds` | 标准的种类及各自的分值范围，比如 `{hard: [0, 1], soft: [0, 1, 2]}` |
| `answer.format` | `vectors`（标准顺序、激活掩码和分数向量）、`items`（每条标准一项，另加 `answer.item_fields`）或 `rating`（一个总评分，另加 `answer.rating: {min, max}`） |
| `answer.prefix` | 回答中已经写在提示词里的那一部分 |
| `answer.reasoning` | `style`：`none`、`free`（一个思考块）或 `criterion_blocks`（按 rubric 顺序每条标准一个块，带 `fields` 和可选的 `decision` 行） |
| `answer.require_active_linked_hard` | 激活的软性标准必须有一个与之关联、且同样激活的硬性标准 |
| `aggregation.method` | 各标准的得分如何汇总为奖励（见下文） |
| `aggregation.weights` | 每类标准一个权重；`soft_weight` 取 `reward_model.soft_weight` |

模板支持 `{instruction}`、`{rubric}`、`{window_length}`、`{last_index}`、`{answer_schema}`、`{subtask}` 和 `{goal}`。渲染器根据 `answer` 和 rubric 生成 `{answer_schema}`，让提示词与解析器使用同一套回答格式。未知字段会在启动校验时报错。

`rating` 回答只包含一个 `rating` 字段，值必须是规定范围内的整数。使用 `vectors` 或 `items` 时，回答必须按顺序列出 rubric 的每一条标准，未激活标准的分数必须为 null，激活标准的分数必须落在它所属种类的分值范围内，推理块的内容也必须与最终的 JSON 一致。

### 汇总、软性权重与归一化

| `aggregation.method` | 奖励 |
| --- | --- |
| `weighted_sum` | 对所有激活的标准求和：种类权重 × 分数，不归一化 |
| `normalized_mean` | 每类标准激活项的平均分除以该类的最高分，再按种类权重取平均；落在 [0, 1] |
| `weighted_mean` | 对每个激活的标准求 自身 `weight` × 分数 / 最高分，再除以正权重之和；负权重表示一个陷阱项 |
| `rating` | (评分 − min) / (max − min) |

`reward_model.soft_weight`（`rubric.yaml` 中默认 0.5）用于缩放软性标准。`reward_model.normalize_reward: true` 用 rubric 的满分奖励去除每个窗口的奖励，使每个窗口的得分都落在 [0, 1]；它只允许与 `weighted_sum` 和 `normalized_mean` 一起使用，因为这两种方式的满分就是最高奖励。这可以让分数与 critic 的价值范围一致。

`rating` 取评分上限时即为满分。逐项打分时，所有标准均须激活且达到各自的最高分。rubric 奖励模型会为每个分支报告这一点（`rehearsal/core/reward.py` 中的 `FULL_MARKS`），`retire_full` 采样器据此把整组已经拿满分的起点移出（见 [architecture.zh-CN.md](architecture.zh-CN.md#起点与采样器)）。

## SGLang 服务

```text
策略 worker                                       奖励服务
  SparseRewardModel / WindowRubricRewardModel        launch(SRTLaunchSpec)
    ScoringModel                                    sglang.launch_server (SRT)
      SglangRewardExecutor
        InferenceClient      ── HTTP + JSON ─────► /generate
```

- 每个[服务组](#服务组)的宿主 worker 与托管的 Diffusion 引擎共用 `rehearsal.serving.sglang.launcher.launch` 入口。SRT 宿主通过 `python -I rehearsal/rewards/sglang/server.py <arguments>` 启动服务，交给 `sglang.launch_server` 运行。启动器等到 `/health_generate` 可用后，若与其他模型共用 GPU，先释放显存再加载其他模型。独占 GPU 的服务会常驻显存。服务运行在自己的进程组里，日志位于 `<log_path>/rollout_workers/`。
- 稀疏奖励和 rubric 奖励共用 `ScoringModel`（`rehearsal/rewards/scoring.py`）和 `SglangRewardExecutor`（`rehearsal/rewards/sglang/executor.py`）。策略 worker 用检查点自带的 processor 和对话模板渲染协议消息，把文本和 PNG data URL 发给 `/generate`。在第一批请求之前，每个执行器会用一段对话，逐一比对本地和**分配给它的每个 URL** 生成的提示词 token。任何一处不一致都会停止打分。
- 每个请求都用贪心解码。稀疏打分读取两个回答 token 的对数概率，它的服务以 FP32 运行 LM head（`--enable-fp32-lm-head`），使二分类 softmax 不受量化影响。
- 请求失败、超时或响应格式错误时直接报错。客户端不会自动重发 POST，也不会补填缺失的奖励。

### HTTP 请求

奖励模型和世界模型共用异步 [`InferenceClient`](../rehearsal/serving/client.py)。奖励模型向 SRT 原生的 `/generate` 发送 JSON。世界模型使用 Rehearsal 的二进制接口 `/v1/world_model/step`，由世界模型 worker 调用模型。

评分器为插件保留同步接口。每个 SRT 客户端使用一个事件循环和一个 `aiohttp` 连接池，多个评分线程可并发提交。一个微批内的请求并发发往同一个地址，结果按输入顺序返回。相邻微批轮流使用分配到的地址。健康检查和显存管理请求总是发给指定的服务。

`inference_micro_batch_size` 也限制**每个评分客户端**跨微批的并发请求总数。每个 SRT 客户端同时在途的已编码请求体合计最多 256 MiB，单个响应最多 512 MiB。`server.options.timeout_seconds` 覆盖单次请求在客户端等待配额和 HTTP 收发的总时间。某个请求失败后，客户端取消同一微批中未完成的请求并归还本地配额。SRT 已接收的计算仍可能继续。

`perf/rollout/reward/http/` 下的指标包括排队时间 `queue_wait_time`、HTTP 收发耗时 `http_time`、发送字节数 `sent_bytes` 和接收字节数 `received_bytes`。耗时以秒为单位按请求求和，并发时可能超过实际经过的时间。上层 `perf/rollout/reward/` 的 `encode_time`、`server_time` 和 `decode_time` 分别记录准备请求、等待整个微批和解析 JSON 的耗时。

### 奖励模型的键

内置插件的 `reward_model` 配置节，以及 `configs/reward_model/sparse.yaml` 和 `rubric.yaml` 中的默认值（另见 [configuration.zh-CN.md](configuration.zh-CN.md)）：

| 键 | 稀疏奖励默认值 | rubric 默认值 | 含义 |
| --- | --- | --- | --- |
| `model.path` | | | 本地检查点目录；服务也从这里加载 processor（tokenizer、对话模板） |
| `protocol` | | | 协议名或路径 |
| `inference_micro_batch_size` | 20 | 4 | 同时发给一个服务的请求数，也就是它的 `--max-running-requests` |
| `max_length` | 2048 | 32768 | 上下文长度；KV 池容纳 `inference_micro_batch_size × max_length` 个 token |
| `success_threshold` | 0.5 | | 仅稀疏奖励 |
| `reward` | `binary` | | 仅稀疏奖励：`binary` 或 `probability` |
| `rubrics_path` | | | 仅 rubric |
| `soft_weight` | | 0.5 | 仅 rubric |
| `normalize_reward` | | `false` | 仅 rubric |
| `max_new_tokens` | | 2048 | 仅 rubric；必须小于 `max_length` |
| `server.urls` | `null` | `null` | 使用已在运行的服务，不自己启动 |
| `server.gpus_per_server` | 1 | 1 | 启动的一个服务跨几张 GPU；必须等于 `server.options.engine_args.pp_size` |
| `server.options.chunked_prefill_size` | 8192 | 8192 | prefill 分块长度 |
| `server.options.cuda_graph` | `false` | `true` | 解码时捕获 CUDA graph（prefill 始终以 eager 模式运行） |
| `server.options.release_weights` | `false` | `false` | 在奖励阶段以外也释放权重 |
| `server.options.timeout_seconds` | 900 | 900 | 启动、显存释放与恢复，以及每个请求的超时时间 |
| `server.options.engine_args` | `dtype: bfloat16`、`random_seed: 42` | 同左 | 其他 `sglang.launch_server` 参数，比如针对模型架构的参数 |

写了另一类奖励的键或未知的键都会报错。`server.options` 必须恰好写全上面这五个键；配置组已经全部写好，示例只需覆盖要改的那几个。

其余服务参数由启动逻辑根据配置节推导（`rehearsal/rewards/sglang/serve.py` 中的 `server_arguments`）：张量并行数为 1、上下文长度、上面提到的运行请求数和 KV 池大小、关闭 radix cache、开启显存回收、协议规定的 processor 参数和每个提示词的图像数，以及 OpenAI 风格的采样默认值（这样 `generation_config.json` 就不会改动未设置的采样参数）。`engine_args` 不能设置其中任何一项（见 `rehearsal/rewards/sglang/config.py` 中的 `DERIVED_ARGUMENTS`）；开关类参数写成 `true`。dtype 和随机种子则是普通的 `engine_args`。参数名使用下划线写法。托管服务的 `pp_size` 应与 `server.gpus_per_server` 相同，启动器负责将其转换成 CLI 参数。

### 显存

在两个奖励阶段之间，与其他模型共用 GPU 的服务会释放 KV 缓存和 CUDA graph，冻结的权重仍留在 GPU 上。设置 `release_weights: true` 时权重也会被释放，服务在 CPU 上保留一份副本用来恢复（`--enable-weights-cpu-backup`）。这样释放和恢复会慢很多，但训练端能拿到整张 GPU。toy 开启了这个选项。

### 服务组

**共用 GPU。** 默认设置为 `rollout.placement.reward_mode=colocate`、`rollout.placement.reward_slots=null`。manager 在每个节点内收集策略和世界模型两个池的 GPU，去重后按设备编号排序。设置 `server.gpus_per_server=k` 时，每个节点的卡数必须是 `k` 的整数倍。每组第一张卡上的一个 worker 启动一个有 `k` 个流水线阶段的服务。两个池共用的 GPU 只计一次。

只有宿主 worker 持有引擎句柄并管理显存。策略和世界模型的 worker 均可作为宿主。manager 优先给策略分配同一 GPU 组的服务，其次是同一节点，最后才跨节点。评分器拿到只读地址，微批在分配的地址间轮转。切换阶段时，worker 等待在途请求完成，宿主再释放服务。释放失败会中止本次切换。

**独占 GPU。** 将 `rollout.placement.reward_mode` 设为 `dedicated`，并在 `rollout.placement.reward_slots` 中填写非空、无重复的槽位列表。槽位按本次 Ray 预留的所有 GPU 排序，先看节点再看设备，从 0 开始编号。系统先为奖励服务预留这些 GPU，再把剩余设备分配给训练、策略和世界模型。策略和世界模型的索引对应扣除独占卡后的 rollout 槽位。每个节点的奖励 GPU 数须能被 `server.gpus_per_server` 整除。

例如，预留八张 GPU 时，`rollout.placement.reward_slots=[6,7]` 会把最后两张卡分给两个单卡 SRT 服务，其他角色共用剩下的六张卡。如果显式设置了训练 rank 数、rollout worker 数或批量大小，需检查这些值能否适配缩小后的资源池。

每个独占组由一个 `RewardController` 启动 SRT，在奖励阶段唤醒时检查健康状态，运行结束时关闭服务。独占服务在训练期间也常驻显存，`release_weights` 只影响共用 GPU 时的阶段切换。评分器优先在本节点的奖励服务之间轮转，节点上没有服务时才使用整个池。独占槽位仅适用于托管 SRT。本地插件和外部 URL 使用默认的奖励部署设置。

### 外部服务

`server.urls` 让这次运行使用已经在运行的服务（比如在其他机器上），而不是自己启动。相邻的微批会轮流发给列出的各个服务，运行本身不管理它们的显存。[手动启动服务](running.zh-CN.md#手动启动奖励服务)时，使用与训练一致的奖励配置。下面的命令可以检查指向本地服务的覆盖参数。

```bash
bash train.sh --check-config 'reward_model.server.urls=[http://127.0.0.1:8000]'
```

使用 `server.urls` 时，`server.gpus_per_server` 必须保持为 1。

### 运行环境要求

服务第一次用到 SGLang 的算子时会编译它们，需要 `PATH` 上有 CUDA 13 的 `nvcc` 和 `ninja`，`scripts/runtime_env.sh` 会把它们加进去。服务使用分配给它的 GPU，继承 worker 的工具链和缓存设置。启动器会去掉 Ray 和分布式相关变量及 Diffusion 插件设置（`SGLANG_EXTERNAL_MODEL_PACKAGE`），并禁用 Hugging Face 下载。见 [install.zh-CN.md](install.zh-CN.md) 和 [troubleshooting.zh-CN.md](troubleshooting.zh-CN.md)。

## 一次运行里的多个本体

[多本体运行](configuration.zh-CN.md#一次运行里的多个本体)使用同一个 `reward_model.type`。每个策略 worker 根据各本体校验后的配置分别构造评分器，每批只包含同一本体的块。本地插件可以为不同本体设置不同参数。

如果插件使用 SRT，各本体共享检查点、服务设置、请求上限、图像处理参数和输出头精度。服务允许的单次请求图像数取各协议的最大值。每个评分器可以使用自己的协议、rubric 文件、阈值和窗口。检查点需要支持用到的全部协议。

## 合批与阶段

rollout 的奖励服务先把块请求合批（`rollout.services.reward`），奖励模型再把它们切分成 `inference_micro_batch_size` 大小的微批。toy 中的 `max_concurrency: 2`，让服务在给当前批打分的同时，下一批的图像已经在编码。设置 `rollout.phases: [[policy, world_model], [reward]]` 时，请求在生成期间排队等待，到奖励阶段再统一打分；见 [architecture.zh-CN.md](architecture.zh-CN.md#轮流使用-gpu)。奖励模型自己的批指标（`WorldRewardOutput.metrics`）记为 `rollout/reward/<键>`：以 `_count` 结尾的键在一步内求和，其余按打分的块取平均。

## 新增一个奖励模型

**已支持类型的另一个检查点。** 写一个协议文件，写明模型训练时所用的提示词、图像预处理和回答格式，再把 `reward_model.protocol` 和 `reward_model.model.path` 指向它们。任何 SGLang 支持、且 processor 带有对话模板的多模态检查点，都不需要写代码就能使用。针对模型架构的服务参数可以通过 `server.options.engine_args` 传入。

**为新本体做 rubric 奖励。** 继承 `WindowRubricRewardModel`，用 `cameras` 声明可用的相机名称，实现 `_load_rubrics(path)` 读取 rubric 文件。基类负责收集协议指定的视角并构造提示词。在本体的 `rubric_reward_class()` 中返回这个类，并在 `validate_rubric_reward(cfg)` 中调用 `rehearsal/rewards/rubric_files.py` 的共用函数检查窗口和 rubric。

## 自定义奖励插件

把以下代码保存为 `my_reward.py`，确保 driver 和各个 worker 都能导入它。插件通过三个方法实现 `RewardBackend` 接口，三个方法接收的都是单个本体的完整配置。这个例子对每一步的动作均方值施加惩罚，返回形状为 `[批大小, 步数]` 的奖励。

```python
from rehearsal.core.reward import BaseRewardModel, RewardSpec, WorldRewardOutput


class ActionCost(BaseRewardModel):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def score(self, request):
        cost = request.actions.float().square().mean(dim=-1)
        return WorldRewardOutput(rewards=-self.scale * cost)


class ActionCostBackend:
    def normalize(self, cfg):
        if cfg.reward_model.scale < 0:
            raise ValueError("scale must be nonnegative")

    def spec(self, cfg):
        return RewardSpec()

    def build(self, cfg, *, urls):
        return ActionCost(cfg.reward_model.scale)
```

使用 `reward_model=custom` 配置组可以清除内置奖励的专属字段。以下 CPU 检查通过实际的模型工厂加载插件，无需模型权重、SRT 服务或训练任务。

```python
import torch
from rehearsal.core.reward import RewardModelRequest
from rehearsal.embodiment_config import EmbodimentConfigs, resolve_config
from rehearsal.examples import compose_example
from rehearsal.rewards import build_reward_model
from rehearsal.rewards.config import normalize_reward_model_cfg

raw = compose_example("robodojo/toy", [
    "reward_model=custom",
    "reward_model.type=my_reward:ActionCostBackend",
    "+reward_model.scale=0.25",
])
cfg = EmbodimentConfigs(resolve_config(raw))["robodojo"]
normalize_reward_model_cfg(cfg)
model = build_reward_model(cfg, urls=())
try:
    request = RewardModelRequest(
        {}, [], torch.ones(2, 3, cfg.actor.model.action_dim), embodiment="robodojo"
    )
    torch.testing.assert_close(model.score(request).rewards, torch.full((2, 3), -0.25))
finally:
    model.close()
```

训练时，先在所有节点安装插件，准备世界模型和策略资产，再应用上面三个覆盖参数。

- `normalize(cfg)` 校验插件的字段和资产。自定义参数放在 `reward_model` 节中。混合本体配方先合并共享默认值与各本体参数，再分别规范化。校验完成后，`embodiments.<name>.reward_model` 保存该本体的完整配置。worker 直接读取这份配置，插件删除或改名的旧字段不会重新出现。
- `spec(cfg)` 声明评分所需的输入。例如，`RewardSpec(cameras=("head", "right_wrist"), needs_native_states=True)` 要求世界模型生成头部和右腕视角，并提供原生状态。框架会在启动 worker 前检查这些要求。默认的 `full_marks="absent"` 表示不提供 `WorldRewardOutput.aux[FULL_MARKS]`。能报告每个分支的满分标记时用 `"reported"`，满分保证对应最高奖励时用 `"maximum"`。`retire_full` 采样器要求 `"maximum"`。
- `build(cfg, *, urls)` 接收只读地址元组，本地插件收到 `()`。评分器可用 `request_metadata` 传递跨块状态，用 `offload` 和 `reload` 管理自身显存，最后用 `close` 回收自身资源。合批、即时评分和延迟评分均复用现有的 rollout 服务。

本地评分器构造后即可使用。延迟评分时，worker 在加载 Policy 前先释放本地评分器占用的显存。在客户端首次执行 `reload()` 之前，宿主会唤醒共用 GPU 的服务，或检查独占服务的健康状态。首次生成之前进行评估时，无需释放尚未唤醒的客户端。

混合本体验证后，每个本体使用 `embodiments.<name>.reward_model` 中的完整配置。`request.embodiment` 独立携带路由信息，插件可以自由使用自己的元数据。如果 WM 已在某个动作块中返回 `rewards`，rollout 直接使用该分数，并跳过该块的外部评分。

即使延迟打分，`request_metadata` 也会在动作块到达时立即执行。跨块状态写入 `output.next_contexts`。返回的每个元数据字段用列表、元组或张量表示，按 `scoring_indices` 顺序为每个待评分分支提供一项。评分器收到的序列统一为列表。不同请求的字段集合相同，且对应张量的设备、数据类型和批次维以外的形状一致时，服务可以重新合批。省略可选字段的请求会与提供该字段的请求分开评分。

### 自定义 SRT 评分器

在插件的 `normalize` 中调用 `rehearsal.rewards.config` 提供的 `normalize_srt_cfg(cfg, keys={"my_option"})`。按上表配置共用的 `model`、`server`、`inference_micro_batch_size` 和 `max_length`，用 `keys` 声明额外参数。在 `spec` 中返回 `RewardSpec(srt=SRTSpec(images_per_prompt=1, processor_kwargs={}, fp32_lm_head=False))`，纯文本请求使用 `images_per_prompt=0`。在 `build` 中调用同一配置模块的 `with_server_urls(cfg, urls)` 获取本评分器的配置副本。继承 `ScoringModel` 可以复用 `SglangRewardExecutor` 的提示词校验、文本生成、token 打分和计时。[自定义 SRT 测试](../tests/reward/test_reward_backends.py)提供了完整的文本评分示例。单独启动 SRT 的命令也读取同一份插件声明。本地插件无需启动服务。
