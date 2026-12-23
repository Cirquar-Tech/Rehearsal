# 算法

[English](algorithms.md) | 简体中文

选择一套[配方](../configs/algorithm/)获得默认设置。每一项都能独立覆盖。修改优势公式时，只需将 `algorithm.advantage_fn` 指向[一个 Python 函数](#自定义算法函数)。

| 配方 | 优势函数 | 每个起点的分支数 | 价值监督位置 | 自举 | 步内平均方式 |
| --- | --- | --- | --- | --- | --- |
| `algorithm=ppo` | `rehearsal.training.advantages:gae` | 1 | 每个块 | 是 | `chunk_mean` |
| `algorithm=sequence_advantage` | `rehearsal.training.advantages:sequence_advantage` | 1 | 首块 | 否 | `chunk_mean` |
| `algorithm=grpo` | `rehearsal.training.advantages:grpo` | 4 | 无 critic | 否 | `branch_mean` |

例如，`algorithm=ppo algorithm.group_size=4 algorithm.reduction=branch_mean` 保留 critic 和 GAE，从每个起点采样四条分支，各分支权重相同。配方可用字段见[配置说明](configuration.zh-CN.md#algorithm)，已有配方见[迁移说明](#迁移已有配方)。

## 各算法的共同部分

### 每次更新的样本

一次更新生成 `algorithm.rollout_epoch × world_model_env.total_num_envs` 个分支，从同一起点出发的 `algorithm.group_size` 个分支为一组（设置了 `rollout.groups_per_step` 时则是这么多组）。这个数量与 GPU 数量无关。每个分支最多 `env.train.max_imagined_chunks_per_episode` 个块（示例中为 2），每个有效块就是一行训练数据。

### 优势

driver 在将训练行分给各个 rank 之前计算一次整批优势，统计结果与分支分配方式无关。

1. 去掉奖励模型判定无效的分支。
2. 开启 `algorithm.filter_rewards=true` 后，只保留剩余分支平均得分在 `[rewards_lower_bound, rewards_upper_bound]` 内的组。
3. 调用 `algorithm.advantage_fn`，计算每个块的优势和启用 critic 时的回报。即使一组只剩一条分支，自定义函数也能使用它。内置 GRPO 需要计算组内样本标准差，会丢弃这样的组。
4. 设置了 `algorithm.normalize_advantages` 时，在所有有效块上对优势做白化。设 `algorithm.advantage_normalize_scope: task` 时按任务分别白化。若白化范围内只有一个有效块，减去均值后它的优势为零。白化保留 critic 的原始回报和损失权重。

一个分支的得分是它各块奖励不打折扣的总和。

### 优化

策略后端通过 `PolicySpec.has_value_head` 报告是否启用 critic，OpenPI 从 `actor.model.add_value_head` 读取该设置。启用后，actor 和 critic 各用一个 AdamW 优化器。每个微批只做一次反向传播。梯度累积和同步完成后，actor 与 critic 分别按 `actor.optim.clip_grad` 裁剪梯度范数，再各自更新。critic 的价值头和主干网络使用不同的学习率，共用一个优化器，合在一起计算梯度范数。

旧的对数概率就是 rollout 时记录下的值；每次更新的第一个优化器步会把它的比率统计再以 `train/rollout_*` 报告一次，不需要额外开销就能衡量 rollout 与训练前向之间的偏差。一个步的损失在整个步上归一化，与它被切分成多少微批、分到多少 rank 无关：`chunk_mean` 让每个有效块权重相同，`branch_mean` 先在分支内对各块取平均，再对分支取平均。一个分支的所有块总是在同一个步、同一个 rank 上训练。

策略损失和价值损失各自只统计参与监督的块。设置 `value_chunks=first` 时，每条分支只提供一个价值目标，长短分支的价值损失权重相同。

| 键 | 默认值 | 含义 |
| --- | --- | --- |
| `algorithm.update_epoch` | 4 | 遍历一次更新的数据行几遍 |
| `actor.global_batch_size` | 4096 | 未设置 `branches_per_step` 时，用每步的目标行数[计算步数](configuration.zh-CN.md#一次更新的规模) |
| `actor.branches_per_step` | `null` | 设置后按保留的分支数计算步数，分支长短不影响步数 |
| `actor.micro_batch_size` | 64 | 单个 rank 上每个微批的行数上限。每一步所有 rank 运行相同数量的非空微批 |
| `actor.seed` | `${seed}` | 训练端的随机种子，用于打乱各 rank 内的等长分支和分支总数相同的优化器步。critic 配置组也默认用它初始化价值模型。 |
| `actor.fsdp_config.sharding_strategy` | `no_shard` | `no_shard`：每个 rank 一份完整模型和 AdamW 状态，每步只平均一次梯度；`full_shard`：FSDP2，显存更省，但每个单元、每个微批都要做集合通信 |
| `actor.fsdp_config.gradient_checkpointing` | `true` | 反向传播时重新计算激活 |
| `actor.optim.lr` | 5e-6 | 策略的学习率 |
| `actor.optim.value_lr` | 1e-4 | critic 头的学习率 |
| `actor.model.critic.backbone_lr` | 1e-5 | Qwen critic 主干网络的学习率 |
| `actor.optim.adam_beta1`、`adam_beta2`、`adam_eps`、`weight_decay` | 0.9、0.95、1e-8、0.01 | AdamW 参数 |
| `actor.optim.clip_grad` | 1.0 | actor 和 critic 各自的梯度范数上限 |

OpenPI 在 bf16 autocast 下训练 FP32 参数。`actor.model.openpi.train_expert_only` 默认设为 `true`，只训练 actor 的动作专家。设为 `false` 可训练整个 actor。`actor.model.critic.freeze_backbone` 单独控制是否冻结 Qwen 主干网络。

## PPO + GAE

`algorithm=ppo` 默认从每个起点生成一个分支，按块计算 GAE 优势。已终止的分支不做自举。对于未终止的分支，critic 独立评估最后一帧观测，跳过 actor 的动作去噪。分支用完动作块预算时，GAE 用这个价值做自举。遇到截断时，`bootstrap_on_truncation` 决定 GAE 是否使用这个价值。折扣按块施加，每块一次。

| 键 | 默认值 | 含义 |
| --- | --- | --- |
| `algorithm.gamma` | 0.99 | 块与块之间的折扣 |
| `algorithm.gae_lambda` | 0.95 | GAE 的平滑系数 |
| `algorithm.bootstrap_on_truncation` | `false` | 遇到截断时也做自举 |
| `algorithm.normalize_advantages` | `true` | 对优势做白化 |
| `algorithm.advantage_normalize_scope` | `global` | `global` 或 `task` |
| `algorithm.clip_ratio_low`、`clip_ratio_high` | 0.2、0.2 | PPO 对块比率的裁剪 |
| `algorithm.value_clip`、`huber_delta` | 0.2、10.0 | 带裁剪的 Huber 损失，仅适用于只返回标量价值的自定义后端。内置 Qwen critic 不使用这两项。 |
| `algorithm.filter_rewards`、`rewards_lower_bound`、`rewards_upper_bound` | `false`、0.0、1.0 | 按平均得分过滤组 |

GAE 需要采样时记录的 critic 估值。如果分支需要用末帧估值做自举，生成样本时要开启 `algorithm.bootstrap=true`。回放时使用已记录的估值。

`rollout/advantage/` 下的 `return_mean`、`value_mean` 和 `advantage_mean` 分别统计本次更新所有块的回报、价值和白化前优势，各有对应的 `_std`。`bootstrap_value_mean` 仅统计用到自举的分支。训练指标包括 `train/value_loss`、`value_mean`、`value_target_mean` 和 `value_explained_variance`。

## 使用序列级优势的 PPO

选择 `algorithm=sequence_advantage`。默认只监督每条分支的首块，采样时跳过末帧估值。

序列得分是分支内所有有效动作块的奖励之和，不做折扣。使用 rubric 奖励时，每个分支对应一个奖励窗口，整段序列只打一次分。critic 根据初始观测预测序列的期望奖励 `V(O0)`。将序列得分减去 `V(O0)`，就得到该分支所有有效动作块共享的优势。设置 `algorithm.value_chunks=every` 后，每个有效块都使用序列得分作为价值学习目标。

启用 `normalize_advantages` 后，框架默认在整次更新上对优势做白化。设置 `algorithm.advantage_normalize_scope=task` 可改为按任务白化。

Qwen critic 默认的价值范围是 [0, 1]。要匹配该范围，可在 [rubric](rewards.zh-CN.md) 支持时设置 `reward_model.normalize_reward: true`。设置 `actor.model.critic.subtask: true` 可以让 critic 同时读取子任务和目标。

指标包括 `rollout/advantage/sequence_reward_mean`、`rollout/advantage/initial_value_mean` 和 `rollout/advantage/initial_value_abs_error`。

## GRPO

`algorithm=grpo` 默认从每个起点采样四条分支，关闭 critic。内置函数将分支得分减去组内平均分，再除以组内样本标准差与 `algorithm.grpo.advantage_epsilon`（默认 `1e-6`）之和。每个分支内的有效块共享同一个优势。默认目标沿用 PPO 的裁剪代理目标，先在分支内平均，再对分支平均。

内置 GRPO 估计器会丢弃有效成员不足两条的组，并通过 `rollout/filter/invalid_reward_groups` 报告组数。如果没有任何组满足条件，本次更新会报错。做单分支实验时可以选择能处理单成员组的[自定义函数](#自定义算法函数)。

内置 GRPO 累加未折扣奖励，单独修改 `gamma` 不会改变结果。`normalize_advantages=true` 可以额外对整批优势做白化，也能按任务分别白化，默认关闭。组内成员在同一块序号上共享[世界模型噪声](world-models.zh-CN.md#一个块)，各自采样动作。

相关指标包括 `rollout/advantage/group_reward_mean`、`group_reward_std`、`group_reward_range`、`zero_variance_group_fraction`。

## 策略采样

两种 PPO 和 GRPO 都使用采样动作块的对数概率训练。OpenPI π0.5（`Pi05Policy`）用 `actor.model.num_steps` 个步骤去噪一个动作块。训练时采用 `flow_sde`，每次调用随机抽取一个步骤，按 `actor.model.openpi.noise_level` 加入噪声，用该步的高斯对数密度计算动作块的对数概率。`ignore_last: true` 会排除最后一步。评估时所有步骤都采用确定性的 ODE 去噪。

### 动作采样种子

`actor.seed` 和 `world_model.seed` 默认都继承根配置的 `seed`，可以分别覆盖。

- **训练**的各数据并行 rank 都用 `actor.seed`。critic 配置组统一为内置和自定义 Critic 设置 `actor.model.critic.init_seed`，默认取 `${actor.seed}`。
- **OpenPI 推理**按 `seed + policy_rank` 为每个 worker 初始化独立随机流。只有训练采样动作时才推进该流。构建 Critic、单独估值和模拟器评估均不消耗它。引擎重建时随机流会重新开始。
- **Rollout** 通过 `world_model.seed` 选择起点并生成组内成员种子。开启 `rollout.use_sampling_seed=true` 后，成员种子和动作块序号共同决定每行的动作噪声。仅在开启时，自定义策略的 `predict_action_batch` 会收到按行排列的关键字参数 `sampling_seeds`。种子不写入观测和回放输入。

OpenPI 每批只抽一次 SDE 步。开启请求种子后，抽步使用排序后的整批种子派生，因而同一批成员重排行序或更换 rank 时随机输入一致。批次成员变化时，抽到的步可能变化。加载检查点可以恢复权重，无法接续原引擎的随机流。世界模型仍用 `world_model_env.model.seed + chunk_index` 生成组内共享噪声，模拟器评估仍按 episode 设种。

## Critic

两种 PPO 默认使用 OpenPI actor 和独立的 Qwen3.5-0.8B critic（`actor.model.critic.type=qwen_distributional`）。两个模型各有自己的主干网络和参数，共用状态归一化，在同一个策略 worker 上运行。Rehearsal 统一同步两个模型的权重并保存检查点。开启分片或卸载时，相应设置对两个模型都生效。续训时需要保持模型结构和价值档数一致。默认 GRPO 配方只构建 actor。

Qwen critic 默认使用 **Binary Value**。价值头设 0 和 1 两档，期望值就是正类概率 `V = softmax([z0, z1])[1] = sigmoid(z1 - z0)`。训练时将回报裁剪到 [0, 1]，用作二元交叉熵的目标。PPO 直接使用连续的 V。

当目标为不打折扣的二值终局结果时，V 估计的是成功概率。toy 的量表允许部分得分（0.5），GAE 自举后也可能产生大于 1 的目标。此时 V 估计的是裁剪后目标的条件均值。如需在相同值域内使用更细的分布，可设置 `actor.model.critic.num_bins=201`。

critic 读取 `critic.views` 指定的相机画面和任务指令，也可读取窗口的子任务。启用 `use_proprioception` 时，critic 将归一化状态的前 `state_dim` 维拼接到最后一个有效 token 的特征上。FP32 线性层输出 `num_bins` 个 logits。价值为 `V = Σ softmax(logits) · z`，其中 `z = linspace(value_min, value_max, num_bins)`。训练时把回报分配到相邻两档，形成 two-hot 目标，计算交叉熵。范围外的回报投影到最近的端点，`train/value_target_clip_fraction` 报告这类回报的占比。

以下各键位于 `actor.model.critic` 下。

| 键 | 默认值（[PPO](../configs/algorithm/ppo.yaml) 和 [Qwen](../configs/critic/qwen_distributional.yaml) 配置组） | 含义 |
| --- | --- | --- |
| `model_path` | `${paths.critic}` | 本地的多模态 Qwen3.5 检查点，带它的 processor；不会自动下载 |
| `init_seed` | `${actor.seed}` | 训练端和各 rollout worker 共享的 Critic 初始化种子 |
| `num_bins`、`value_min`、`value_max` | 2、0.0、1.0 | 价值头的档数、值域下界和上界 |
| `freeze_backbone` | `false` | `true` 表示只训练头 |
| `backbone_lr` | 1e-5 | 主干网络的学习率（头使用 `actor.optim.value_lr`） |
| `max_length` | 1024 | token 上限；提示词超长时直接报错，而不是截断 |
| `image_pixels` | 81920 | critic 的 processor 把每张图像调整到的像素数 |
| `use_proprioception` | `true` | 附加策略状态；需要 `state_dim` |
| `vision_attn_implementation` | `flash_attention_3` | `flash_attention_3`（Hopper，每批一次变长调用）或 `sdpa` |
| `views` | 由本体设置 | 相机名到提示词标签的映射，按提示词中的顺序 |
| `image_size` | 各本体共用 | 每个视角缩放到的 `[高, 宽]`（PIL 双线性插值） |
| `state_dim` | 由本体设置 | 附加的策略状态维数 |
| `subtask` | `false` | 同时读取窗口的子任务和目标；需要奖励窗口（`offline_data.windows_path`） |

各本体的配置组会根据自己的相机设置 `views`、`image_size` 和 `state_dim`。critic 按相机名读取共享的观测，再缩放出自己的一份副本，因此不依赖策略的 224 × 224 输入。

### 自定义 Critic

通过 `algorithm=ppo critic=custom actor.model.critic.type=my_pkg.critic:Backend`
选择外部后端。driver 和各 worker 都要能导入这个包。[自定义配置组](../configs/critic/custom.yaml)保留本体的 `views`、`image_size` 和 `state_dim`，不会引入 Qwen 专属参数。可用 `+actor.model.critic.scale=0.25` 添加[CPU 示例](../tests/_fakes/critic.py)中的缩放参数。

1. 继承 [CriticBackend](../rehearsal/core/critic.py)。在 `validate_config(cfg)` 中校验单个本体的配方，在 `build(model_cfg, dtype)` 中创建模型。后端会被缓存，运行状态放在模型上。多本体配置通过 `model_cfg.embodiments` 传入。
   共享 critic 时，`shared_config(config)` 接收单个本体解析后的 `actor.model.critic` 字典，返回各本体必须一致的字段。默认比较配置中已有的 `type`、`init_seed` 和 `backbone_lr`，其余字段可按本体设置。如果还要共享 `scale`，可返回 `{**super().shared_config(config), "scale": config["scale"]}`。
2. 实现 `BaseCritic.prepare_inputs(observations, normalized_state)`。需要归一化状态时声明 `needs_normalized_state = True`。按原始行序返回以样本为首维的 CPU 张量，各本体的对应字段要能堆叠。使用 `state` 等模型内部字段名。OpenPI 保存时添加 `critic_` 前缀，训练时去除该前缀。
3. 采样与训练共用 `forward(inputs)`。按需将输入移到模型所在设备，回放输入可能已经在设备上。PPO 从返回的字典读取形状为 `[B]` 的 FP32 `values`。标量模型用裁剪 Huber 损失。只有选择 two-hot 交叉熵时才需要提供 `value_logits[B,K]` 和 `value_support[K]`，其中至少两个固定支持点需严格递增，并与 logits 各列一一对应。末帧自举沿用相同的估值逻辑，不保存新训练行。
4. 默认由根模块处理分片。模型可实现 `shard_units()` 和梯度检查点开关。各 rank 需按相同顺序执行分片模块。插件的 `backbone.` 参数可用 `backbone_lr` 单独设学习率，缺省时沿用 `actor.optim.value_lr`。同步只传参数，buffer 需在各副本间保持一致。

插件可自由返回附加字段。OpenPI 组合模型的训练前向保留顶层的 Actor `logprobs` 和 Critic `values`。Critic 的其它字段都放入 `result["critic"]`，其中也可以有同名的 `logprobs`。直接调用组合模型的代码需改从 `result["critic"]["value_logits"]` 和 `result["critic"]["value_support"]` 读取分布信息。直接调用 Critic 仍返回插件原有的字典。

OpenPI 使用 `init_seed` 构建 Critic，结束后恢复 Python、NumPy、PyTorch CPU 和已初始化的当前 CUDA 设备的全局随机状态。插件若另建私有生成器，需自行给它设种。

续训和回放时需保持模型和输入布局一致。[集成测试](../tests/engines/test_custom_critic.py)用两段动作验证两种 PPO 优势估计、保存与回放、优化器恢复，无需 Qwen 权重。

## 自定义算法函数

通过 `algorithm.advantage_fn` 选择优势函数，通过 `algorithm.policy_loss_fn` 替换 actor 损失。配方提供默认的优势函数路径。`policy_loss_fn=null` 时，`PolicyGradient` 使用内置裁剪代理目标。两个函数可以单独替换，也可以组合使用。将下方示例放进 `my_exp/algorithms.py`。训练 driver 会导入配置的函数，各训练 rank 还会导入策略损失函数。请确保相应的 Python 环境能导入这个包。`--check-config` 只解析配置，会跳过函数导入。

两个函数收到的 `cfg` 都是解析插值后的 `algorithm` 配置字典，包含用户追加的参数。请将配置和输入视为只读，并保持样本顺序不变。

### 用留一法计算优势

在训练命令末尾加上 `algorithm=grpo algorithm.advantage_fn=my_exp.algorithms:compute_advantage`。示例用同组其他分支的平均分作为基线（RLOO）。过滤后各组大小可能不同，`groups_of` 给出实际保留的分支索引。示例将组内仅剩的一条分支的优势设为零，保留该行权重。启用 critic 时，示例还会用分支得分作为价值目标。

```python
import torch

from rehearsal.training.advantages import groups_of


def compute_advantage(cfg, rollout_data):
    scores = rollout_data["rewards"].sum(dim=1)
    adv = torch.zeros_like(scores)
    for ids in groups_of(rollout_data["samples"]):
        if len(ids) == 1:
            continue
        group = scores[ids]
        adv[ids] = group - (group.sum() - group) / (len(ids) - 1)
    rollout_data["advantages"] = adv[:, None] * rollout_data["valid"]
    if rollout_data["values"] is not None:
        rollout_data["returns"] = scores[:, None] * rollout_data["value_valid"]
```

driver 在每次更新时调用一次优势函数，时机是过滤后、白化前。直接将结果写入 `rollout_data`。

| 键 | 含义 |
| --- | --- |
| `samples`、`lengths`、`task_ids` | 保留的 N 条分支、各分支长度和任务编号。在线样本可能不包含策略输入。 |
| `rewards`、`valid`、`terminated`、`truncated` | 形状为 `[N, K]` 的 CPU 张量，按照最长的分支补齐。填充位置的奖励为零。 |
| `values`、`bootstrap` | 采样时记录的逐块价值 `[N, K]` 和末帧价值 `[N]`。对应功能关闭时为 `None`。 |
| `empty_groups` | 过滤无效奖励后没有剩余分支的组数。 |
| `value_valid` | 形状为 `[N, K]` 的价值监督掩码。按 `value_chunks` 选择首块或所有有效块。未启用 critic 时为 `None`。 |
| `advantages`、`returns` | 将优势写入与 `valid` 同形的 CPU 张量。启用 critic 时还需要写入同形的 `returns`。 |
| `metrics` | 可选的整次更新标量统计。使用 `rollout/advantage/score_mean` 这样的完整指标名。 |

如果希望同时训练 critic，可在 toy 命令末尾加上下面的配置，并将 `paths.critic` 指向本地 Qwen 检查点。

```shell
algorithm=grpo critic=qwen_distributional actor.model.add_value_head=true \
algorithm.advantage_fn=my_exp.algorithms:compute_advantage \
algorithm.value_chunks=first
```

内置 GRPO 只写入优势。启用 critic 时要选择能提供回报的函数。若想保留 GAE 的回报，只调整优势，可在函数中先调用[内置模块](../rehearsal/training/advantages.py)中的 `gae(cfg, rollout_data)`，再修改 `rollout_data["advantages"]`。

### 自定义策略损失

在 PPO 或 GRPO 的训练命令末尾加上 `algorithm.policy_loss_fn=my_exp.algorithms:compute_loss +algorithm.beta=0.02`。示例用对数比值的平方惩罚替换裁剪。

```python
def compute_loss(cfg, batch, outputs, reduce):
    log_ratio = outputs["logprobs"] - batch["old_logprobs"]
    policy = -log_ratio.exp() * batch["advantages"]
    penalty = reduce(log_ratio.square())
    loss = reduce(policy) + cfg["beta"] * penalty
    return loss, {"log_ratio_sq": penalty.detach()}
```

各训练 rank 在每个微批前向后调用一次策略损失函数。`batch` 是已移到训练设备上的 [MicroBatch](../rehearsal/training/objective.py) 字段字典。`outputs["logprobs"]` 包含每个有效块的可微对数概率。策略后端可以通过 `outputs["extra"]` 提供其他 actor 输出。函数返回可求导的 actor 标量损失和指标字典，后者可以为空。启用 critic 后，`PolicyGradient` 会用独立的 `value_weights` 计算价值损失并计入总损失，函数中无需重复添加。

- **归约。** 当前微批有 R 行时，`reduce(x)` 接收形状为 `[R]` 的张量，在本地计算 `(x * batch["weights"]).sum()`。权重已经按整个优化器步的所有 rank 和微批归一化，可以直接使用这个结果。自行归约时需考虑各微批行数可能不同。训练器负责分布式梯度缩放和反向传播。
- **指标。** 返回当前微批对指标的可累加贡献，使用 Python 实数（`int` 或 `float`）或训练设备上的标量张量。示例记录为 `train/custom/log_ratio_sq`。首个优化器步中，每个指标名都要至少由一个 rank 报告。缺失的贡献按零计，后续新增指标名会报错。`train/loss` 由训练器记录。自定义标量按全局汇总。比率、近似 KL 和 critic 诊断还会按本体分别汇总。仅默认策略损失报告内置裁剪比例。
- **在两个函数间传递数据。** 将形状为 `[N, K, ...]` 的小型 CPU 张量写入 `rollout_data["extra"]`。例如，写入 `rollout_data["extra"]["confidence"]` 的逐块置信度会以形状 `[R]` 出现在训练设备的 `batch["extra"]["confidence"]` 中。框架提取有效行，在不同 epoch 中保持行对应关系，回放保存的 rollout 时重新计算这些字段。优势、价值目标和这些附加张量都与 driver 的计算图分离。其他临时键留在 driver。

### 自定义训练目标

要接管整个训练损失，设置 `algorithm.objective=my_exp.loss:Objective`。默认值为 `rehearsal.training.objective:PolicyGradient`。driver 调用该类的 `settings(algorithm, *, critic: bool)` 得到可序列化的设置对象，各 rank 调用其 `build()` 构建[训练目标](../rehearsal/training/objective.py)。目标的 `loss(module, backend, batch)` 负责计算当前微批的损失和可累加指标，包括需要的价值损失。

## 迁移已有配方

- 删除 `algorithm.adv_type`。使用 `algorithm=ppo` 选择 GAE，`algorithm=sequence_advantage` 选择序列级 PPO，`algorithm=grpo` 选择 GRPO。删除原有的 `advantage_fn: null` 覆盖项即可使用配方提供的路径。
- 原先注册的算法可以直接将 `advantage_fn` 和 `objective` 设为导入路径，在配方中写明 `group_size`、`bootstrap`、`value_chunks` 和 `reduction`，在策略侧设置 critic。训练目标的 `settings` 需接受 `critic` 关键字参数。
- 奖励过滤后，只有一条有效分支的组也会传给自定义优势函数。计算组内基线前请明确这种情况的处理方式。
