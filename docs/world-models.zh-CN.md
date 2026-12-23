# 世界模型

[English](world-models.md) | 简体中文

每次运行选择一个冻结的世界模型。内置的 Saros、Cosmos3 和 GigaWorld-1 共用 SGLang Diffusion 运行时。[外部后端](#新增一个后端)可以复用这个运行时，也能在自己的 worker 内直接推理。世界模型 worker 和策略 worker 是独立进程，可以[共用 GPU 或分卡运行](configuration.zh-CN.md#gpu-分配)。

用 `configs/wm/` 下的 Hydra 配置组切换模型。例如，`wm=realworld_cosmos` 同时选用 Aloha 的 Cosmos3 资产、适配参数和单帧条件输入。`wm=custom` 会移除之前配置组的专用参数，再用 `world_model_env.model.model_type` 指定类路径。见[外部模型](configuration.zh-CN.md#外部模型)。

## 概览

| | Saros | Cosmos3 | GigaWorld-1 |
| --- | --- | --- | --- |
| `model_type` | `saros` | `cosmos` | `gigaworld` |
| 后端 | `SarosBackend`（`rehearsal/world_models/saros/`） | `CosmosBackend`（`rehearsal/world_models/cosmos/`） | `GigaWorldBackend`（`rehearsal/world_models/gigaworld/`） |
| 引擎（`serving/engine.py`） | `SarosSGLangEngine` | `CosmosSGLangEngine` | `GigaWorldSGLangEngine` |
| 条件输入 | 分支最近 `world_model.condition_length` 个观测（画面、原生状态）及其间的动作、这个块的动作、任务指令 | 每路相机的当前画面和当前原生状态、这个块的动作、任务指令 | 每路相机的当前画面、最多 `condition_length` 个原生状态、这个块的动作、一个参考位姿（固定基座的机械臂）、分支历史的潜变量记忆、任务指令 |
| 预测 | `target_length` 帧画面及原生状态 | `target_length` 帧画面及原生状态 | `target_length` 帧画面及原生状态 |
| 检查点 | `model.safetensors` 加 `saros_config.json`，另外共用 Wan 2.2 的 VAE、UMT5 编码器和 tokenizer | Diffusers 检查点，带 `cosmos_wm_serving.json` | 可移植检查点（`model.safetensors` 加 `gigaworld_config.json`），以及提供冻结编码器的 GigaWorld-1 Pro 根目录 |
| GPU | Ampere 或 Hopper | 仅 Hopper（FlashAttention 3） | Ampere 或 Hopper |

示例中一个块是 20 帧（`world_model.target_length: 20`，即策略的 `actor.model.num_action_chunks`），每个分支两个块。

## 一个块

各内置后端按以下步骤为一批分支生成一个块。

1. 策略 worker 把上下文和动作发给世界模型 worker，由后者把动作转换到世界模型声明的动作空间（`Embodiment.action_converter`）。`WorldModelRolloutRequest.from_policy_actions` 用同一个映射转换上下文中的历史动作，因此录制的历史和生成的历史编码方式完全一致。上下文中的动作始终保存在策略的动作空间里。
2. 本体为这个后端提供的适配器对动作（比如相对于分支当前的末端执行器位姿）和分支的状态进行编码。
3. 模型为每个分支向引擎提交一个请求。引擎的调度器把采样设置和数据布局兼容的请求合到一起，每次去噪最多 `world_model.inference_micro_batch_size` 个分支。
4. 每个请求都带有自己的种子：`world_model_env.model.seed` 加上分支的块序号（上下文中的 `ROLLOUT_CHUNK_INDEX`）。因此噪声与分支如何合批无关。同一组的分支在每个块上共用世界模型的种子，它们之间的差异来自策略的采样。
5. 适配器把预测的原生状态解码成观测中的 `states`（也可能截断它跟不上的分支，见 [embodiments.zh-CN.md](embodiments.zh-CN.md) 中的 RoboDojo）。`advance_contexts` 根据最后生成的观测构建每个分支的下一个上下文。

观测中的每路相机都保持产生它的一方输出的尺寸。模型会把每一帧缩放出自己的一份副本，调整到它服务时使用的尺寸（PIL 双线性插值），因此尺寸不同的录制帧和生成帧可以输入同一个模型。

## 与本体的约定

用 `world_model_env.model.embodiment` 指定内置短名或[外部条目](embodiments.zh-CN.md#新增一个本体)的导入路径，例如 `my_lab.arm_a.cosmos:COSMOS`。导入路径要指向当前后端的条目实例，其 `embodiment` 必须与 `env.train.env_type` 一致。检查点校验、动作空间选择和推理时的适配器构建都使用同一条目。

| 后端 | 条目类型 | `rehearsal/embodiments/<name>/` 下的内置示例 | 后端特有的设置 |
| --- | --- | --- | --- |
| Saros | [SarosEmbodiment](../rehearsal/world_models/saros/embodiments.py) | `saros_contract.py`（`SAROS`） | 支持的域和附属配置校验函数 |
| Cosmos3 | [CosmosEmbodiment](../rehearsal/world_models/cosmos/adapter.py) | `cosmos_contract.py`（`COSMOS`） | 服务协议里的本体标识、动作和状态维度、视角名称 |
| GigaWorld-1 | [GigaWorldEmbodiment](../rehearsal/world_models/gigaworld/adapter.py) | `gigaworld_contract.py`（`GIGAWORLD`） | 动作、原生状态和参考位姿维度 |

下表列出了内置条目声明的动作空间。

| 本体（`env_type`） | Saros | Cosmos3 | GigaWorld-1 |
| --- | --- | --- | --- |
| RoboCasa（`robocasa`） | `executed_osc12` | `executed_osc12` | `executed_osc12` |
| RoboDojo（`robodojo`） | `joint14` | `joint14` | `joint14` |
| Aloha（`realworld`） | `eef_world16` | `eef_world16` | `eef_world16` |
| BAJIE（`bajie`） | `eef_body12` | 不支持 | 不支持 |
| Unitree G1-D（`unitree`） | `unitree19` | `unitree19` | 不支持 |

启动时，后端会把检查点自带的描述（Saros 的附属配置文件、Cosmos 的服务约定、GigaWorld 的附属配置文件）与这个条目逐项核对：维度、相机及其顺序、块长度，以及本体特有的几何信息，比如连杆名称和基座变换。附属配置文件必须和权重放在一起（见 [assets.zh-CN.md](assets.zh-CN.md)）。

## 配置

逐节的配置参考见 [configuration.zh-CN.md](configuration.zh-CN.md)；本页补充各个后端的要求。

### 内置模型的配置键

| 键 | 含义 |
| --- | --- |
| `world_model.condition_length` | 分支作为条件的观测数，必须等于 `reset_sampler.context_length` |
| `world_model.target_length` | 每个块的帧数，必须等于策略的块长度 |
| `world_model.inference_micro_batch_size` | 引擎一次去噪的最大分支数（引擎的 `batching_max_size`）；启动时会为从 1 到它的每个批大小编译或预热 |
| `world_model.num_images_in_input` | 必须等于模型读取的相机数 |
| `world_model_env.model.model_type` | 内置模型用 `saros`、`cosmos` 或 `gigaworld`，外部后端用 `package.module:Backend` |
| `world_model_env.model.seed` | 基础种子；每个块再加上分支的块序号 |
| `world_model_env.model.num_inference_steps` | 去噪步数 |
| `world_model_env.model.serving` | 引擎选项（见下文）；每个后端必须恰好写全自己的那组键 |
| `rollout.services.world_model` | 请求到达引擎之前，rollout 如何合批（见 [architecture.zh-CN.md](architecture.zh-CN.md#服务与合批)） |

### 服务与显存

| `serving` 键 | Saros | Cosmos3 | GigaWorld-1 | 含义 |
| --- | :---: | :---: | :---: | --- |
| `batching_delay_ms` | ✓ | ✓ | ✓ | 引擎调度器为凑满一组等待多久 |
| `reply_timeout_s` | ✓ | ✓ | ✓ | 一次 rollout 调用的时间上限；超时或引擎退出时报错 |
| `release_memory` | ✓ | ✓ | ✓ | `true`：在自己的 rollout 阶段以外，引擎休眠并释放显存；`false`：常驻 |
| `compile` | ✓ | | ✓ | 启动时为每个组大小 `torch.compile` DiT |
| `warmup` | | ✓ | ✓ | 启动时把每个组大小各运行一次 |

世界模型 worker 与受管的 SRT 奖励服务共用一个[启动器](../rehearsal/serving/sglang/launcher.py)。启动器检查 Diffusion 引擎是否就绪，并按初始显存策略处理后返回句柄。世界模型 worker 持有引擎及其调度器进程。启用 `release_memory` 时，worker 在生成阶段唤醒引擎，待所有请求结束后让引擎休眠。关闭该选项时，引擎常驻。策略通过[二进制 HTTP](serving.zh-CN.md)调用世界模型 worker。

### Saros

| `world_model_env.model` 下的键 | 含义 |
| --- | --- |
| `init_checkpoint` | `.safetensors` 权重 |
| `saros_config_path` | 附属配置文件；必须是权重同目录下的 `saros_config.json` |
| `domain` | 要服务的附属配置文件中的本体：它的 `name`，或者只有一个活跃本体使用的数据集名 |
| `embodiment` | [SarosEmbodiment](../rehearsal/world_models/saros/embodiments.py) 实例的导入路径或内置短名（`robocasa_native_v1`、`robodojo_eef_v1`、`aloha_realworld_v1`、`bajie_eef`、`unitree_g1d_dex1`） |
| `vae_path`、`text_encoder_path`、`tokenizer_path` | Wan 2.2 的 VAE、UMT5 编码器和 tokenizer（`paths.wan`，或由各本体指定） |
| `image_size` | 每个视角的 `[高, 宽]` |
| `view_metadata` | 每路相机一个条目：`camera_key`（`observation.images.<name>`）、`description`、`dropout_protected` |
| `num_inference_steps`、`sigma_shift` | 采样设置（`configs/wm/saros.yaml` 中为 50 和 5.0，`saros_20.yaml` 将步数改为 20） |

Saros 启动前会对照 `saros_config.json` 逐项校验相机顺序和描述。[BAJIE 默认配置](../configs/wm/bajie_saros.yaml)的两条相机描述都使用大写 `BAJIE`。如果检查点中的大小写不同，请将其中的相机条目按原文和原顺序填入运行配置的 `world_model_env.model.view_metadata`，保留检查点文件原样。

Saros 要求 `condition_length % 4 == 1` 且 `target_length % 4 == 0`（Wan 的 VAE 在第一帧之后每四帧打包成一个潜变量）。附属配置文件决定了它训练时所用的分辨率，以及条件长度和预测长度。RoboDojo 另有 `robodojo_urdf_path` 和 `ik`，Aloha 另有 `realworld_urdf_path`，BAJIE 另有 `bajie_urdf_path`，Unitree G1-D 另有 `unitree_urdf_path`（见 [embodiments.zh-CN.md](embodiments.zh-CN.md)）。

### Cosmos3

| `world_model_env.model` 下的键 | 含义 |
| --- | --- |
| `checkpoint_dir` | 转换后的检查点 |
| `embodiment` | `realworld`、`robocasa`、`robodojo`、`unitree` 或 `CosmosEmbodiment` 实例的导入路径 |
| `cameras` | 约定中各视角对应的本体相机，按顺序排列 |
| `num_inference_steps`、`sigma_shift`、`seed` | 采样设置，见 `configs/wm/cosmos.yaml` |

自定义 Cosmos3 配置组需要显式指定 `embodiment`。以 Aloha 为例，配置组填写 `embodiment: realworld`。条目的 `contract_embodiment` 必须与 `cosmos_wm_serving.json` 协议中的 `embodiment` 一致，Aloha 的这两个值都是 `aloha_arx_x5`。

Cosmos3 以一帧为条件，请设置 `world_model.condition_length=1` 和 `reset_sampler.context_length=1`。`target_length` 必须等于约定中的 `chunk_length`。引擎会先返回对输入画面和状态的重建，这一帧被丢弃，之后的帧组成这个块。

### GigaWorld-1

| `world_model_env.model` 下的键 | 含义 |
| --- | --- |
| `checkpoint_dir` | 可移植检查点 |
| `assets_dir` | 包含 `vae/`、`text_encoder/` 和 `tokenizer/` 的 GigaWorld-1 Pro 根目录 |
| `embodiment` | `realworld`、`robocasa`、`robodojo` 或 `GigaWorldEmbodiment` 实例的导入路径 |
| `domain` | `gigaworld_config.json` 中的本体名或能唯一定位本体的数据集名 |
| `cameras` | 附属配置文件中的 `camera_keys`，按顺序排列 |
| `num_inference_steps`、`seed` | 采样设置，见 `configs/wm/gigaworld.yaml` |
| `state_transform` | `null`，或一个 `package.module:function`，作用于每个预测出的原生状态 |

迁移旧版 GigaWorld-1 配置组时，把检查点标识从 `embodiment` 移到 `domain`，再用 `embodiment` 选择适配器。例如，RoboDojo 原先的 `embodiment: robodojo_arx_x5` 在 `world_model_env.model` 下改为两项。

```yaml
embodiment: robodojo
domain: robodojo_arx_x5
```

附属配置文件规定了时间布局。`world_model.condition_length` 必须等于其中的 `condition_states`，`target_length` 等于 `prediction_frames`，`offline_data.history_frames` 等于 `history_frames`。设置了历史帧时，锚点的上下文还会携带锚点之前最多这么多帧录制画面，以及 episode 的第 0 帧。分支的第一个块会把它们发送出去，由服务端据此编码出记忆；服务端返回的记忆放在下一个上下文的元信息里（`gigaworld_memory`），随分支的下一个块一起发回。服务端不保存任何分支状态。RoboCasa 配置组设置了 `state_transform: rehearsal.embodiments.robocasa.poses:yaw_only_base`，只保留预测出的基座朝向中的航向角，与 Saros 的 RoboCasa 适配器做法相同。

## 检查点格式

Saros、Cosmos3 和 GigaWorld-1 共用本体注册表格式。对于以最后一帧条件观测为参考的末端执行器动作，`chunk_anchor.format` 必须是 `absolute_eef_geometry`。缺少该字段或值不匹配时，配置校验会报错。不使用这种表示的本体将 `chunk_anchor` 设为 `null`。

**Saros。** `model.safetensors` 和它的附属配置文件 `saros_config.json` 放在同一个目录。权重按键名和形状严格加载；附属配置文件描述各个本体、它们的动作和状态字段、相机以及训练分辨率。将 `paths.wan` 下的三项指向 Wan2.2-TI2V-5B-Diffusers 的组件目录 `models/wan2.2/{vae,text_encoder,tokenizer}`。组件配置和权重放在一起，启动前的资产校验和推理引擎都使用这三个目录。

**Cosmos3。** 把 `world_model_env.model.checkpoint_dir`（或 `paths.<本体>.cosmos`）指向带有 `cosmos_wm_serving.json` 的 Diffusers 检查点目录。该文件指定本体、视角名称、画面尺寸、块长度，以及动作和状态的维度。请保留目录中的 `cosmos_config.json` 注册表，供 RoboDojo、Aloha 和 Unitree G1-D 校验几何信息。Unitree G1-D 的服务目录需要导出 `conditioning: registry` 和匹配的 `embodiment_id`。每路 240×320 图像上下各补 8 行黑边，得到 256×320 的画布。

**GigaWorld-1。** 可移植检查点由 `model.safetensors` 和 `gigaworld_config.json` 组成。请使用与权重一起导出的配置。Cosmos3 和 GigaWorld-1 配置中的冻结资产引用只包含 `name` 字段，加载前请按此格式导出。冻结的 VAE 和 UMT5 不在检查点里，而是来自 `assets_dir`。

资产的位置和相关环境变量见 [assets.zh-CN.md](assets.zh-CN.md)。

### 联合检查点

worker 在每个部署中启动一个引擎，各本体适配器借用这个引擎，每个副本只加载一份权重。混训时，用 `embodiments.<名字>.world_model_env.model.embodiment` 为每个本体分别选择条目，其中 `<名字>` 与 `env.train.env_type` 一致。策略还需提供每个本体的变换和统计量，奖励后端也要兼容所有本体。CPU 测试使用模拟导出，真实训练前还要核验联合资产。

- **Saros** 从共用的附属配置文件中选择各自的 `domain`。
- **GigaWorld-1** 根据 `world_model_env.model.domain` 从 `gigaworld_config.json` 选择相机、控制渲染器和原生状态定义。每个分支的上下文独立保存历史记忆。数值型 `temporal.fps` 必须与所有注册项一致。采用各本体原始帧率训练的联合模型可以显式导出 `temporal.fps: "per_embodiment"`，此时条件帧和预测帧的时间戳都按对应注册项计算，比如 Aloha 用 30 Hz，RoboDojo 用 25 Hz。
- **Cosmos3** 的单协议导出沿用平铺的 `cosmos_wm_serving.json`。联合导出将 `version` 设为 `2`，并将 `contracts` 设为从各 `env_type` 到完整服务协议的映射。每项都使用 `conditioning: registry`，并通过不同的数值型 `embodiment_id` 指向同一份 `cosmos_config.json` 中的训练条目。相机顺序、画布、帧率、块长度、通道宽度与 domain 必须和训练条目一致。`realworld` 协议使用 `embodiment: aloha_arx_x5`，`robodojo` 协议使用 `embodiment: robodojo_arx_x5`。启用预热时，每个协议都会分别预热各个批大小。单本体运行也可从联合导出中选择自己的协议。

Cosmos3 和 GigaWorld-1 只合并协议、视角、分辨率、预测长度和采样设置一致的请求，种子按分支保留。仅修改单本体导出文件无法补齐缺失的训练条目或权重。

## 新增一个后端

### 在世界模型 worker 内直接推理

在自己的 Python 包里实现一个能用无参构造函数创建的 `WorldModelBackend` 子类。把这个包安装到各节点后，Rehearsal 就能按需加载，代码可以放在仓库外。[CPU 测试](../tests/world_model/test_custom_wm.py)展示了使用 Aloha 合成观测、无需检查点的实现。在匹配的配置中用 `wm=custom` 替换整个世界模型组，再设置 `world_model_env.model.model_type=my_pkg.wm:Backend` 选择自己的插件。

1. `validate_offline_cfg(cfg, embodiment)` 检查本插件的资产和参数。`spec(cfg)` 返回 `WorldModelSpec`，声明条件长度、块长度、动作空间、相机以及是否预测原生状态。
2. worker 把模型配置的副本交给可选的 `runtime_cfg(cfg, model_cfg)`。可在这里补充条件长度等字段。保留 `precision`，供工厂推导 `torch_dtype`。
3. `build(model_cfg, torch_dtype)` 构造一个 `BaseWorldModel`。`serving_spec` 默认返回 `None`，这条路径无需分配 SGLang 端口，也不启动调度器。持有资源的模型可以实现 `offload`、`reload` 和 `close`。每次只能处理一个批次的实现可设置 `max_concurrency=1`。
4. 在 `WorldModelSpec.action_space` 中声明一次动作空间。worker 在启动引擎前按本体确定转换器。`rollout(request)` 接收各分支的上下文、转换后的当前和历史动作，以及原始策略动作。返回的 `WorldModelEnvOutput` 必须包含每帧带批维度的观测和 `next_contexts` 列表，每条分支对应一个新上下文。把 `request.policy_actions` 传给 `advance_contexts`，让历史始终记录策略动作。

RoboDojo 插件声明 `joint14` 即可直接接收关节指令。如果插件需要世界坐标系中的末端目标（`eef_world16`），在 `world_model_env.model` 下添加 `robodojo_urdf_path: ${paths.robodojo.urdf}` 和 `robodojo_base_transforms`。后者的 `left` 和 `right` 分别填写标定得到的 4×4 齐次矩阵，表示从该手臂基座到世界坐标系的变换。转换器只读取这些几何参数。三个内置适配器都接收 `joint14`，使用各自检查点的几何参数完成转换。

### 托管 Diffusion 引擎

插件可以返回 `DiffusionSpec`，让 worker 负责启动和管理一个 Diffusion 引擎。下面的 `Backend` 由插件包提供，负责校验和传递 `checkpoint_dir` 和 `serving.release_memory`。`DynamicsModel` 将模型请求转换为 `VideoEngine` 接受的格式。

```python
from functools import partial

from rehearsal.serving.sglang.diffusion.launch import DiffusionSpec
from my_pkg.wm import Backend, DynamicsModel, VideoEngine


class ServedBackend(Backend):
    def serving_spec(self, model_cfg):
        factory = partial(VideoEngine, model_cfg.checkpoint_dir)
        return DiffusionSpec(factory, release_memory=model_cfg.serving.release_memory)

    def build(self, model_cfg, torch_dtype=None, *, engine):
        return DynamicsModel(model_cfg, scheduler=engine)
```

启动器用关键字参数 `server_args` 将预留端口传给工厂。新 pipeline 可参考 [Saros](../rehearsal/world_models/saros/serving/engine.py)，继承 `SGLangEngine`，设置 `_plugin_module` 和 `_pipeline_name`，实现 `_build_requests` 和 `_parse_outputs`。共用引擎已提供 `health`、`sleep`、`wake` 和 `shutdown`。模型拿到的 `DiffusionClient` 只提供 `engine.rollout(...)`。worker 独占显存切换和关闭权限。引擎调用 SGLang 原生 worker 启动接口，逐个登记调度进程。等待全部进程就绪受 `reply_timeout_s` 限制，整个部署还受 rollout 的启动超时限制。[启动器测试](../tests/services/test_sglang_launcher.py)使用 CPU 模拟调度器验证这一约定。

### 多本体

只有一个具名本体时调用 `build`。多个本体混训时使用相同的类路径，实现 `validate_embodiments(cfgs)` 检查共享设置，并用 `build_embodiments(model_cfgs, torch_dtype)` 为每个本体返回一个模型。如果多个本体共用同一个托管引擎，再实现 `embodiments_serving_spec(model_cfgs)` 并让 `build_embodiments` 接收 `engine` 关键字参数。worker 只需创建和关闭一次共用引擎。
