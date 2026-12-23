<p align="right"><a href="README.md">English</a> | <b>简体中文</b></p>

<h1 align="center">Rehearsal: Scalable World Model-Based Reinforcement Learning for Embodied Intelligence</h1>

<p align="center">
<a href="https://arxiv.org/abs/2612.34257">arXiv 论文</a> · <a href="https://cirquar.ai/saros/">项目主页</a> · <a href="#安装">安装</a> · <a href="#快速开始">快速开始</a> · <a href="examples/robodojo/toy.yaml">训练示例</a> · <a href="docs/configuration.zh-CN.md#外部模型">模型接入</a> · <a href="docs/README.zh-CN.md">文档</a>
</p>

**Rehearsal** 是一个基于世界模型的强化学习框架，用于训练视觉-语言-动作（VLA）策略。我们设计 Rehearsal 的初衷，是让研究者既能灵活定制训练流程，也能用同一套代码高效地开展大规模训练。其中世界模型和奖励模型均可以独立替换，轨迹如何生成、奖励如何计算、策略如何更新，生成数据起点怎么选择都由研究者决定，更改配置即可从单机实验扩展到多机训练。Rehearsal 原生支持SGLang 推理加速、多卡并行、动态合批，始终追求轨迹生成与评分的高吞吐量。

<p align="center">
  <img src="docs/images/framework.png" alt="Rehearsal 训练流程" width="860"/>
</p>

从 4 张 GPU 扩展到 256 张时，Rehearsal 的轨迹生成扩展效率达到 **94.2%**。在端到端训练测试中，Rehearsal 的训练速度约为 RLinf 的 **2.30 倍**。

<p align="center">
  <img src="docs/images/throughput_and_comparison.png" alt="左图为轨迹生成吞吐量随 GPU 数量的变化，右图为各训练阶段的耗时对比。Rehearsal 总耗时 637 秒，RLinf 总耗时 1,464 秒。" width="860"/>
</p>

## 支持范围

| 组件 | 可选项 |
| --- | --- |
| 世界模型 | [Saros](https://arxiv.org/abs/2612.34257)、[Cosmos3](https://arxiv.org/abs/2606.02800)、[GigaWorld-1](https://arxiv.org/abs/2607.02642)、[自定义](docs/world-models.zh-CN.md) |
| 奖励设置 | 稀疏奖励（Sparse）、量表评分（Rubric）、[自定义](docs/rewards.zh-CN.md) |
| 策略 | [π0.5](https://github.com/Physical-Intelligence/openpi)、[自定义](docs/architecture.zh-CN.md#策略) |
| 优化算法 | [VLA-MBPO](https://arxiv.org/abs/2603.20607)、[RIMPO](https://arxiv.org/abs/2612.34257) |
| 本体 | [RoboCasa](docs/embodiments.zh-CN.md#robocasa)、[RoboDojo](docs/embodiments.zh-CN.md#robodojo)、[Aloha](docs/embodiments.zh-CN.md#aloha)、[BAJIE](docs/embodiments.zh-CN.md#bajie)、[Unitree G1-D](docs/embodiments.zh-CN.md#unitree-g1-d)、[自定义](docs/embodiments.zh-CN.md#新增一个本体) |

[RoboDojo 示例](examples/robodojo/toy.yaml)从叠衣服和搭积木的录制轨迹中采样起点。π0.5 从每个起点出发，在 Saros 中生成四条轨迹。奖励模型按任务量表逐条打分，GRPO 根据组内相对得分更新策略。

- **用 [Python 插件](docs/configuration.zh-CN.md#外部模型)替换模型**，独立接入自己的策略、世界模型或奖励模型。
- **用一个 Python 函数试验新算法**，自定义[轨迹生成](docs/architecture.zh-CN.md#自定义-rollout-函数)、[优势估计](docs/algorithms.zh-CN.md#自定义算法函数)或[策略损失](docs/algorithms.zh-CN.md#自定义策略损失)。
- **用[多个本体](docs/embodiments.zh-CN.md#一次运行里的多个本体)的数据训练同一个策略**，为每个本体分别配置数据集、动作空间和奖励协议。

## 安装

Rehearsal 运行在 Linux（x86-64）上，需要 Python 3.11、CUDA Toolkit 13.0 和计算能力为 8.0 或 9.0 的 NVIDIA GPU（如 A100、H100、H200）。

```bash
git clone https://github.com/Cirquar-Tech/Rehearsal.git
cd Rehearsal
bash scripts/install.sh
```

脚本会将指定版本的 PyTorch、SGLang 和 OpenPI 等依赖装到 `.venv` 中，安装时不会下载模型权重。仓库自带 Saros、Cosmos3 和 GigaWorld-1 推理后端，各后端所需的文件见[检查点格式](docs/world-models.zh-CN.md#检查点格式)。运行 `train.sh` 时无需手动激活虚拟环境。安装和训练时都会自动查找 CUDA 13.0。如需手动指定路径，可设置 [`REHEARSAL_CUDA_HOME`](docs/install.zh-CN.md#如何查找-cuda-工具包)。镜像设置和其他选项见[安装指南](docs/install.zh-CN.md)。

## 快速开始

[RoboDojo 示例](examples/robodojo/toy.yaml)默认用单机 8 卡（每卡 80 GB）执行 3 次 GRPO 更新。

**1. 准备示例数据**

[示例数据](docs/data.zh-CN.md#示例数据)含叠衣服、搭积木各 2 条轨迹及评分量表。在仓库根目录解压示例包，将数据放入默认目录 `data/robodojo/`。

[示例协议](configs/reward_model/protocols/robodojo_toy.yaml)要求每个窗口返回一个 JSON 评分（0、1 或 2）。请使用配套的检查点和量表模板。`rubrics.json` 中的 `protocol.name` 如有设置，须为 `robodojo_toy`。其他内置奖励组通过 `reward_model.protocol` 指定[外部协议](docs/rewards.zh-CN.md#协议文件)。

```bash
unzip rehearsal_example.zip
mkdir -p data
mv -T data_example/robodojo data/robodojo
```

**2. 准备模型**

数据包不含模型权重。按[清单](docs/assets.zh-CN.md#toy-example-需要的资产)准备 π0.5、Saros 和 Rubric 的权重及配套文件。将 `/your/path` 替换为本地目录。

RoboDojo π0.5 支持任意训练步的兼容检查点。示例使用 Saros 域 `robodojo_arx_x5` 和 `models/robodojo/ARX-X5.urdf`。

**3. 启动训练**

```bash
bash train.sh
```

训练指标和检查点保存在[运行目录](docs/running.zh-CN.md#日志与输出)中。

## 文档

| 主题 | 文档 |
| --- | --- |
| 安装与训练 | [安装](docs/install.zh-CN.md) · [数据准备](docs/data.zh-CN.md) · [模型与配套文件](docs/assets.zh-CN.md) · [运行指南](docs/running.zh-CN.md) · [配置](docs/configuration.zh-CN.md) · [常见问题](docs/troubleshooting.zh-CN.md) |
| 设计与实现 | [系统架构](docs/architecture.zh-CN.md) · [学习算法](docs/algorithms.zh-CN.md) · [推理服务与设备布局](docs/serving.zh-CN.md) |
| 模型与评估 | [世界模型](docs/world-models.zh-CN.md) · [奖励模型](docs/rewards.zh-CN.md) · [机器人本体](docs/embodiments.zh-CN.md) · [模拟器评估](docs/simulator-evaluation.zh-CN.md) |
| 开发 | [开发指南](docs/development.zh-CN.md) · [代码来源](docs/PROVENANCE.zh-CN.md) |

## 参与开发

欢迎提交问题、改进建议和 Pull Request。开发流程和提交前的检查项见[贡献指南](CONTRIBUTING.md)。

## 致谢

感谢 [OpenPI](https://github.com/Physical-Intelligence/openpi)、[SGLang](https://github.com/sgl-project/sglang)、[slime](https://github.com/THUDM/slime)、[Ray](https://github.com/ray-project/ray)、[PyTorch](https://github.com/pytorch/pytorch)、[Transformers](https://github.com/huggingface/transformers)、[LeRobot](https://github.com/huggingface/lerobot) 和 [RoboCasa](https://github.com/robocasa/robocasa) 的开发者和贡献者。

## 许可证

Rehearsal 采用 [Apache License 2.0](LICENSE)。第三方代码的版权和许可声明见 [NOTICE](NOTICE) 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 引用

如果在研究中使用了 Rehearsal，请引用[我们的论文](https://arxiv.org/abs/2612.34257)。

```bibtex
@misc{ren2026rehearsalscalableworldmodelbased,
  title         = {Rehearsal: Scalable World Model-Based Reinforcement Learning for Embodied Intelligence},
  author        = {Haoxiang Ren and Yifei Sheng and Haonan Wang and Runjie Xu and
                   Nan Tang and Botao Zhang and Junyin Ye and Xiang Yang and
                   Suyao Shou and Ning Lv and Yirui Chen and Bowen Lu and
                   Kaiqiang Tang and Fan-Ming Luo and Haoxin Lin and Yang Yu},
  year          = {2026},
  eprint        = {2612.34257},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.34257},
}
```
