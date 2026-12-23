# Documentation

English | [简体中文](README.zh-CN.md)

| Page | What it covers |
| --- | --- |
| [Installation](install.md) | Requirements, `scripts/install.sh`, its options and mirrors |
| [Data](data.md) | RoboDojo toy data, recording formats, reward windows, rubrics and custom datasets |
| [Assets](assets.md) | Where models and datasets go, and which are public |
| [Running](running.md) | The toy example, single- and multi-node runs, overrides, logs, resume, rollout-only and evaluation |
| [Configuration](configuration.md) | How configs compose and what the main sections mean |
| [Architecture](architecture.md) | The three stages, the per-GPU layout, the training loop and the extension points |
| [Inference services](serving.md) | Request routing, WM data parallelism, dedicated rewards and deployment checks |
| [Algorithms](algorithms.md) | GRPO, PPO with GAE or sequence-level advantages, custom advantage and loss functions, and critics |
| [World models](world-models.md) | Saros, Cosmos3 and GigaWorld-1, their embodiment contracts and serving options |
| [Rewards](rewards.md) | Sparse and rubric reward models, protocol files and the SGLang servers |
| [Embodiments](embodiments.md) | RoboCasa, RoboDojo, Aloha, BAJIE, Unitree G1-D and how to add a robot |
| [Simulator evaluation](simulator-evaluation.md) | Evaluating policies in the RoboCasa simulator |
| [Troubleshooting](troubleshooting.md) | Common failures and what to check |
| [Development](development.md) | Tests, lint and repository tools |
| [Provenance](PROVENANCE.md) | Where the source comes from and how that is checked |

Start with [the toy configuration](../examples/robodojo/toy.yaml) and [the training guide](running.md).
