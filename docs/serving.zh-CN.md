# 推理服务与设备布局

[English](serving.md) | 简体中文

训练和独立 rollout 共用一套设备规划。公开训练示例仍只有 [RoboDojo toy](../examples/robodojo/toy.yaml)。下文的覆盖项都作用于这个示例。可以用 `bash train.sh --check-config` 查看合并结果。该命令只展开配置，物理设备分组由运行时根据 Ray 实际预留的 GPU 校验。

## 请求经过哪里

Ray 管理进程、资源、权重同步和阶段切换。Policy 直接访问目标服务。两个后端都使用 [InferenceClient](../rehearsal/serving/client.py)，各自复用所属事件循环里的连接池。

| 服务 | 请求 | 执行 |
| --- | --- | --- |
| 世界模型（WM） | `POST /v1/world_model/step`，按本体合并同一轮事件循环的请求 | WM worker 跨 Policy 合批，内置模型通过 SGLang Diffusion 的 `AsyncSchedulerClient` 分派独立分支 |
| 奖励模型（RM） | SGLang SRT 原生 `POST /generate`，图片使用无损 PNG | 服务端合批，客户端保留提示词检查、下一 token 概率和文本评分 |
| 本地自定义奖励 | 进程内调用 | 无需 SRT |

SGLang 0.5.22 的通用 Diffusion HTTP 采样协议无法直接传递这些模型需要的自定义控制、几何参考和分支记忆。WM 使用带版本的 [二进制消息](../rehearsal/serving/wire.py)，由 JSON 描述形状、类型和结构，数组单独传输。插件可传字符串键字典、元组、列表、JSON 标量、数值 NumPy 数组和稠密张量。不要在上下文中保存任意 Python 对象。仅在可信集群网络开放这些 HTTP 端口。WM 每次启动生成临时令牌，明文 HTTP 无法提供传输加密。

请求标识关联分支、块序号和采样种子。内置模型沿用各自的模型种子与块序号。客户端按标识还原顺序并拒绝重复回复。未完成的评分窗口留在 Policy。下一块历史与预测帧尾部逐项相同时，回包只携带历史长度，接收端重建私有副本。自定义历史按原值传输。下一块完整的 metadata 替换旧值，因此 GigaWorld 消耗的首帧和历史帧会消失，新的 memory 跟随分支。

## 调整 WM 吞吐

以下键都位于 `rollout.services.world_model`。

| 键 | 默认值 | 含义 |
| --- | --- | --- |
| `routing` | `least_in_flight` | 选择接下本批后预计负载最低的引擎。`power_of_two` 从两个候选中择优，`round_robin` 在可用引擎间轮转 |
| `max_in_flight` | `null` | 单个 Policy 的在途分支上限。自动值为各候选引擎容量除以其 Policy 数量后求和，再向上取整 |
| `request_timeout_s` | 1800 | 从分支提交起计的超时秒数，覆盖排队和编解码。失败时不自动重放 POST |
| `max_bytes` | 268435456 | 每个客户端和每个 WM 宿主各自的在途请求体字节预算。超限批次拆分，单分支超限报错 |
| `max_response_bytes` | 536870912 | 单个回包的大小上限 |
| `max_batch`、`max_delay_ms`、`max_concurrency` | 8、10、2 | WM 服务端合批上限、等待毫秒数、同时执行的批次数 |

### 共享 WM 引擎池

每个 Policy 可使用本节点所有 WM 引擎，包括其他 GPU 上的引擎。[设备布局](architecture.zh-CN.md#进程与-gpu)也会覆盖只有一种角色的节点。忙碌时仍在已有路由范围内选引擎。一个多卡 DP 引擎只占一个编号，每轮可处理 `W = replicas × world_model.inference_micro_batch_size` 条分支，在途上限为 `2 × W`。

1. Policy 按本体合批。同一轮有 `N` 条就绪分支时，均分为 `min(N, max(ceil(N / M), F))` 批。`M` 取单个 Policy 在途上限、可达引擎的微批大小和容量中的最小值。`F` 是各可达引擎的 Policy 数量的倒数之和，向上取整。请求体超限时先继续拆包。
2. driver 上的[调度器](../rehearsal/serving/wm_scheduler.py)为每个最终 POST 预留分支数和请求体字节。只考虑与协议兼容、能装下整批的候选。本地候选仍有第一轮余量时优先本地。默认按 `(已预留分支 + 执行中分支 + 本批分支) / W` 选最小值，同分时优先本地并轮转。暂时放不下时只排队保存元数据，继续为其他批次分配。
3. Policy 直接向选定的引擎发送二进制请求。WM 解码后、推理前接管预留，在本地工作结束后归还容量。未接管的预留可撤销或到期回收。已接管的请求即使 Policy 超时也会计入占用，直到 WM 完成。阶段切换时先排空，再卸载模型。

[调度服务](../rehearsal/serving/wm_router.py)在 driver 的内网动态端口提供 `/v1/wm-router/` 下的 `reserve`、`claim`、`finish` 和 `cancel` 接口。正常请求会增加三次带鉴权的 JSON 控制调用。等待分配的请求使用单独的连接池，让撤销请求能及时发出。这个端口只传元数据。视频、动作和结果始终在 Policy 与 WM 之间直传。奖励请求直接发往评分服务。

## 分组规则

1. `rollout.placement.reward_mode=colocate` 复用推理 GPU。改为 `dedicated` 时，指定 `reward_slots`，它们是**整个预留集合**按节点和设备排序后的序号。独占控制器常驻，训练和 rollout 均跳过这些卡。外部 URL、本地评分器与独占模式互斥。回放训练不启动推理池。
2. 共卡训练在剩余设备上按槽位映射训练 rank。分卡训练先扣除训练设备。此时的 rollout 设备从 0 **重新编号**，用于 `policy` 和 `world_model`。若使用 CUDA IPC，每个 Policy 都要有同卡训练 rank。
3. `world_model_gpus_per_engine` 默认为 1。每节点的 WM 卡数必须是该值的整数倍，每张卡独立放置一份完整权重。自定义后端需声明 `supports_data_parallelism = True` 并提供支持 `gpu` 和 `dp_size` 的 `DiffusionSpec`。RM 每组按 `reward_model.server.gpus_per_server` 分卡，SRT 的 `pp_size` 须与之相符。

下列配置在单节点 8 卡上预留两张独占 RM 卡，每个 RM 使用一张卡。训练可用 6 张卡，生成时 2 张给 Policy、4 张给两个 DP2 引擎。训练批量仍需满足算法和训练 rank 的约束。

```bash
bash train.sh --check-config actor.ranks=6 rollout.colocated=true \
  rollout.placement.reward_mode=dedicated 'rollout.placement.reward_slots=[6,7]' \
  'rollout.placement.policy=[0,1]' 'rollout.placement.world_model=[2,3,4,5]' \
  rollout.placement.world_model_gpus_per_engine=2
```

四节点、每节点八卡时可按下表检查分组。表中 GPU 编号按每个节点内的位置列出。

| 每节点 Policy | 每节点 WM | 每节点独占 RM | 全局 WM | 全局训练卡 |
| --- | --- | --- | --- | ---: |
| 0–1 | 2–7 | 共置 | 12 × DP2 或 4 × DP6 | 32 |
| 0–1 | 2–6 | 7 | 20 × DP1 | 28 |
| 0–1 | 2–5 | 6–7 | 8 × DP2 | 24 |

## 如何验收

- 在运行目录查看 `deployment.json`。启动成功记录 `ready`，正常完成后更新为 `finished`。按节点、设备、PID、端口核对角色，逐副本查看 `completed_branches`。NVML 不可用时显存值为空。显存是采样值，不能用作峰值。
- 查看 `perf/rollout/wm_router/` 下的 `requests`、`branches`、`queued_count` 和 `cancelled`。对照 driver 的 `queue_wait_time`、`queue_wait_max`，Policy 的 `reserve_time`（包含排队），以及 WM 宿主的 `admission_time`、`claim_time`、`finish_time`。这些耗时有重叠。
- 查看 `perf/rollout/wm_http/` 下的请求数、分支数、字节数、跨节点字节、编解码时间与 `branch_p95_time`。各 Policy 分别计算分位数，汇总取最慢 Policy 的值。实际执行及合批量见 `perf/rollout/world_model/`。
- 运行 `python -m tools.benchmark_wm_http --scenario all --policy all`，在均匀、偏斜、分支提前结束、单个慢引擎四种场景下，对照固定分配、客户端独立选路和集中调度。加 `--clients 2 --engines 6 --branches 16 --micro-batch 4` 可模拟分卡布局。该工具只用 CPU、本机 HTTP 和人为延迟。评估训练加速需另行固定权重、输入、分支种子、去噪步数、批量及卡数，在同一硬件上对照完整更新耗时。
- 每台模拟引擎可同时处理 `W` 条分支。`per_host_waited_branches` 统计通过准入后还要等待执行空位的分支数。将它与各台的 `per_host_branches`、`per_host_last_finish_s` 和总耗时一起看。引擎收到的分支总数相同，也可能在不同时间出现排队。
- 多本体须使用相应的[联合权重及本体协议](world-models.zh-CN.md)。先对照单本体与交错运行的输出，再验证联合训练。
