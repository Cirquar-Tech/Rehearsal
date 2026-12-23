# 文档

[English](README.md) | 简体中文

| 页面 | 内容 |
| --- | --- |
| [安装](install.zh-CN.md) | 环境要求、`scripts/install.sh` 的用法、选项和镜像 |
| [数据](data.zh-CN.md) | RoboDojo 示例数据、录制格式、奖励窗口、rubric 和自定义数据集 |
| [资产](assets.zh-CN.md) | 模型和数据集放在哪里，哪些已经公开 |
| [运行](running.zh-CN.md) | Toy Example、单节点和多节点运行，参数覆盖、日志、断点续训、只跑 rollout 和评估 |
| [配置](configuration.zh-CN.md) | 配置如何组合，以及主要配置项的含义 |
| [架构](architecture.zh-CN.md) | 三个阶段、每张 GPU 上的进程布局、训练主循环和扩展点 |
| [推理服务](serving.zh-CN.md) | 异步请求、负载均衡、多卡 DP、独立奖励池和运行时核验 |
| [算法](algorithms.zh-CN.md) | GRPO、使用 GAE 或序列级优势的 PPO、自定义优势和损失函数，以及 critic |
| [世界模型](world-models.zh-CN.md) | Saros、Cosmos3 和 GigaWorld-1，它们与本体的约定和服务选项 |
| [奖励](rewards.zh-CN.md) | 稀疏奖励模型和 rubric 奖励模型、协议文件和 SGLang 服务 |
| [本体](embodiments.zh-CN.md) | RoboCasa、RoboDojo、Aloha、BAJIE 和 Unitree G1-D，以及如何接入新机器人 |
| [模拟器评估](simulator-evaluation.zh-CN.md) | 在 RoboCasa 模拟器里评估策略 |
| [排错](troubleshooting.zh-CN.md) | 常见故障和排查方法 |
| [开发](development.zh-CN.md) | 测试、代码检查和仓库里的工具 |
| [代码来源](PROVENANCE.zh-CN.md) | 源代码来自哪里，以及如何核查 |

从 [toy 配置](../examples/robodojo/toy.yaml)和[训练指南](running.zh-CN.md)开始。
