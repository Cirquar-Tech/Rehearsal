# 资产

[English](assets.md) | 简体中文

Rehearsal 从不自行下载权重或数据。运行时只读取本地文件，这些文件的位置由 `configs/paths/default.yaml` 决定，全部基于两个根目录拼出来：

| 变量 | 默认值 | 存放内容 |
| --- | --- | --- |
| `REHEARSAL_DATA_ROOT` | 仓库下的 `data/` | 离线数据集、奖励窗口和 rubric |
| `REHEARSAL_MODEL_ROOT` | 仓库下的 `models/` | 策略、世界模型、奖励模型和共用的编码器 |

单个条目可以用 Hydra 覆盖 `configs/paths/default.yaml` 中对应的键，单独指到别处，比如某个检查点放在另一块磁盘上时：`paths.robodojo.policy=/your/path/policy`。

## 获取方式

### Toy Example 需要的资产

请准备[录制数据、奖励窗口和 rubric](data.zh-CN.md#示例数据) 以及下面的资产。toy 使用 GRPO，无需 critic 和模拟器。

- 将 RoboDojo π0.5 策略放在 `models/robodojo/policy/` 下，包含 `model.safetensors`、写有 `"source_config": "pi05_robodojo"` 的 `config.json`，以及保存 14 维状态和动作统计量的 `assets/pi05_robodojo/norm_stats.json`。[内置配置](../rehearsal/policies/openpi/dataconfig/__init__.py)要求图像分辨率为 224 × 224。训练步数可以省略。
- `models/robodojo/saros/` 下的 Saros 权重及匹配的 `saros_config.json`，以及用于 ARX-X5 双臂运动学的配套文件 `models/robodojo/ARX-X5.urdf`。
- `models/robodojo/reward_rubric/` 下的纯图像 Rubric 检查点，能按 [`robodojo_toy`](rewards.zh-CN.md#协议文件) 的要求返回一个 JSON 总评分。若 `rubrics.json` 声明了 `protocol.name`，示例要求其值为 `robodojo_toy`。
- [Wan 的三个 Diffusers 组件目录](#saros-的-wan-组件)和 PaliGemma tokenizer。

模型检查点需另行准备，源码和数据包都不包含权重。

### 各组件资产

其余条目按所选组件准备。

| 资产 | 在根目录下的路径 | 获取方式 |
| --- | --- | --- |
| Wan 2.2 的 VAE、UMT5 编码器和 tokenizer | `models/wan2.2/` | 上游已公开（Wan 2.2） |
| Qwen3.5-0.8B（PPO critic 的主干网络） | `models/qwen3.5-0.8b/` | 上游已公开（Qwen） |
| PaliGemma tokenizer（OpenPI） | `$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model`（默认在 `~/.cache/openpi/`） | 上游已公开（OpenPI） |
| RoboCasa π0.5 策略 | `models/robocasa/policy/` | 不随仓库提供 |
| RoboCasa Saros 世界模型 | `models/robocasa/saros/` | 不随仓库提供 |
| RoboCasa Cosmos3 世界模型 | `models/robocasa/cosmos3/` | 不随仓库提供 |
| RoboCasa GigaWorld-1 世界模型 | `models/robocasa/gigaworld/` | 不随仓库提供 |
| RoboCasa rubric 奖励模型 | `models/robocasa/reward_rubric/` | 不随仓库提供 |
| RoboCasa 成功奖励模型 | `models/robocasa/reward_success/` | 不随仓库提供 |
| RoboCasa 离线 rollout、窗口和 rubric | `data/robocasa/` | 不随仓库提供 |
| RoboDojo 录制数据、窗口和 rubric | `data/robodojo/` | 使用独立示例包 `rehearsal_example.zip` 或自备数据 |
| RoboDojo 模型和 URDF | `models/robodojo/` | 不随仓库提供 |
| Aloha 的数据、模型和 URDF | `data/aloha/`、`models/aloha/` | 不随仓库提供 |
| BAJIE 的数据、模型和 URDF | `data/bajie/`、`models/bajie/` | 不随仓库提供 |
| [Unitree G1-D](embodiments.zh-CN.md#unitree-g1-d) 的数据、模型和 URDF | `data/unitree/`、`models/unitree/` | 不随仓库提供 |
| Aloha + BAJIE 的世界模型和奖励模型 | `models/aloha_bajie/` | 不随仓库提供 |
| RoboCasa 模拟器 | `models/robocasa/simulator/env.sh` | 不随仓库提供：请自行安装 RoboCasa，见 [simulator-evaluation.zh-CN.md](simulator-evaluation.zh-CN.md)。只有评估需要它。 |

## 目录结构

```text
data/
  robocasa/
    rollout/                 所选任务的 LeRobot v3 rollout episode
    rubric/
      windows.json           rollout 上的奖励窗口
      windows_train.json     其中经过审核、用作训练起点的关键帧
      rubrics.json           每类窗口一份 rubric
    scene_cache/             固定场景模拟器评估用的录制场景
  robodojo/
    training/rollout/        LeRobot v3 策略录制轨迹（训练集）
    training/expert/         自定义配置可选的专家轨迹
    rubric/                  windows.json、rubrics.json
  aloha/                     LeRobot v3 录制数据，每个任务一个或多个来源
    rubric/                  windows.json、rubrics.json
  bajie/
    recordings/              LeRobot v3 录制数据，每个任务一个目录
    rubric/                  windows.json、rubrics.json
  unitree/
    <task>_clean/            manifest.json, episodes/*.h5
    rubric/                  windows.json, rubrics.json
models/
  wan2.2/
    vae/                     config.json、VAE 权重
    text_encoder/            config.json、UMT5 权重
    tokenizer/               tokenizer_config.json 和 tokenizer.json 或 spiece.model
  qwen3.5-0.8b/
  gigaworld-1-pro/           GigaWorld-1 Pro 根目录（VAE、UMT5、tokenizer）
  robocasa/
    policy/                  π0.5 检查点（model.safetensors、归一化统计量）
    saros/                   model.safetensors、saros_config.json
    cosmos3/                 带 cosmos_wm_serving.json 的 Diffusers 检查点
    gigaworld/               带 gigaworld_config.json 的可移植检查点
    reward_rubric/
    reward_success/
    simulator/env.sh         RoboCasa 模拟器安装的环境脚本
  robodojo/
    policy/  saros/  cosmos3/  gigaworld/  reward_success/  reward_rubric/
    ARX-X5.urdf
  aloha/
    policy/  saros/  cosmos3/  gigaworld/  reward_success/  reward_rubric/
    ARX-X5.urdf
  bajie/
    policy/                  自备的 π0.5 检查点（model.safetensors、assets/<asset_id>/）
    saros/                   model.safetensors、含 bajie 本体的 saros_config.json
    reward_success/  reward_rubric/
    BAJIE.urdf               arm_base_link -> objects_link 的正运动学
  unitree/
    policy/  saros/  cosmos3/  reward_success/  reward_rubric/
    Unitree-G1-D.urdf
  aloha_bajie/               两台机器人共用的模型
    saros/                   model.safetensors、含两个本体的 saros_config.json
    reward_success/  reward_rubric/
```

请按本体分别存放各自的 URDF 文件。若本地文件名不同，可在运行配置中覆盖 `paths.robodojo.urdf`、`paths.realworld.urdf`、`paths.bajie.urdf` 或 `paths.unitree.urdf`。

RoboDojo 使用 `robodojo_arx_x5`，Aloha 使用 `aloha_arx_x5`。Saros 和 GigaWorld-1 将这两个标识填入 `world_model_env.model.domain`，Cosmos3 将它们写入服务协议的 `embodiment` 字段。若检查点使用其他标识，请使用匹配的导出版本，保留与权重对应的数值型训练 ID、状态布局和[夹爪单位](embodiments.zh-CN.md#夹爪单位)。

世界模型的附属配置文件（`saros_config.json`、`gigaworld_config.json`，或 Cosmos 的服务约定）必须和权重放在一起：后端会用它来核对本体约定。

## Saros 的 Wan 组件

将 `Wan2.2-TI2V-5B-Diffusers` 的三个完整组件目录放到上面的路径，或用
`paths.wan.vae`、`paths.wan.text_encoder` 和 `paths.wan.tokenizer` 指向已有目录。
旧的单文件 `.pth` 权重需要另行准备对应的 Diffusers 版本。Rehearsal 不会自动转换权重。

配置预检和 SGLang Diffusion 启动都使用 `SarosServingAssets` 检查各目录的 JSON
配置与非空词表。预检不读取权重张量。启动时，每个引擎在
`$XDG_CACHE_HOME/rehearsal/sglang_diffusion`（默认
`~/.cache/rehearsal/sglang_diffusion`）生成临时模型目录，通过符号链接引用只读组件。引擎退出时清除临时目录和链接。
所有节点都要能读取同一套模型，并拥有可写的本机缓存目录。

Cosmos3、GigaWorld-1 和[自定义 WM](world-models.zh-CN.md) 各自声明需要的资产。
只有 Saros 需要上面这套 Wan 组件。
