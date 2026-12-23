<p align="right"><b>English</b> | <a href="README.zh-CN.md">简体中文</a></p>

<h1 align="center">Rehearsal: Scalable World Model-Based Reinforcement Learning for Embodied Intelligence</h1>

<p align="center">
| <a href="https://arxiv.org/abs/2612.34257"><b>arXiv Paper</b></a> | <a href="https://cirquar.ai/saros/"><b>Project Page</b></a> | <a href="docs/README.md"><b>Documentation</b></a> | <a href="docs/install.md"><b>Installation</b></a> | <a href="#-quick-start"><b>Quick Start</b></a> | <a href="examples/robodojo/toy.yaml"><b>Toy example</b></a> |
</p>

**Rehearsal** turns recorded robot trajectories into starting points for reinforcement
learning. A vision-language-action (VLA) policy can revisit a decision in a successful
demonstration or a failed attempt and try different actions in a learned world model.
A reward model scores the predicted outcomes to guide policy updates. Rehearsal runs
these imagined rollouts in parallel across GPUs, letting the policy explore more
alternatives with the same data.

<p align="center">
  <img src="docs/images/framework.png" alt="Rehearsal framework" width="860"/>
</p>

Rehearsal achieves **94.2%** scaling efficiency for rollout generation from 4 to 256 GPUs.
In an end-to-end training benchmark, Rehearsal delivered **2.30×** the throughput of RLinf.

<p align="center">
  <img src="docs/images/throughput_and_comparison.png" alt="Rollout throughput by GPU count (left) and training time by stage (right). Total time was 637 seconds for Rehearsal and 1,464 seconds for RLinf." width="860"/>
</p>

## ✨ Highlights

**Flexible by design**

- **Modular components** — policy, world model, reward model, algorithm and embodiment are
  separate modules, assembled through configuration
- **Customizable training loop** — choose how to generate rollouts, when to score
  them and how to update the policy
- **Adaptive starts** — start selection is pluggable and can adapt during training, for
  example by retiring starts the policy already solves
- **One procedure, any scale** — the same run goes from one node to a cluster by changing
  configuration alone

**Built for performance**

- **SGLang-native serving** — Rehearsal includes frozen world model inference on
  [SGLang](https://github.com/sgl-project/sglang) Diffusion and reward scoring on SGLang SRT.
  [Inference services](docs/serving.md) share an asynchronous HTTP client. A
  scheduler reserves capacity across the shared WM pool. Policies send video
  and actions directly to the selected engine. A WM engine can run multiple
  DP replicas on one node, and reward servers can use dedicated GPUs.
- **Concurrent trajectories, dynamic batching** — many trajectories advance at once, and
  their requests are batched per model
- **Flexible GPU placement** — policy and world model workers can
  [share GPUs or run on separate GPUs](docs/configuration.md#gpu-placement).
  By default, policy weights reach the rollout worker over CUDA IPC on the same GPU

## 🧩 What's Supported

| Category | Supported |
| --- | --- |
| **World models** | [Saros](https://arxiv.org/abs/2612.34257) · [Cosmos3](https://arxiv.org/abs/2606.02800) · [GigaWorld-1](https://arxiv.org/abs/2607.02642) · [Custom](docs/world-models.md) |
| **Rewards** | Sparse · Rubric · [Custom](docs/rewards.md) |
| **Policies** | [π0.5](https://github.com/Physical-Intelligence/openpi) · [Custom](docs/architecture.md#policy) |
| **Algorithms** | [VLA-MBPO](https://arxiv.org/abs/2603.20607) · [RIMPO](https://arxiv.org/abs/2612.34257) |
| **Embodiments** | [RoboCasa](docs/embodiments.md#robocasa) · [RoboDojo](docs/embodiments.md#robodojo) · [Aloha](docs/embodiments.md#aloha) · [BAJIE](docs/embodiments.md#bajie) · [Unitree G1-D](docs/embodiments.md#unitree-g1-d) · [Custom](docs/embodiments.md#adding-an-embodiment) |

The [RoboDojo example](examples/robodojo/toy.yaml) starts from recordings of
robots folding clothes and stacking blocks. From each sampled starting point,
π0.5 generates four rollouts in Saros. A reward model scores each rollout
against a task-specific rubric, and GRPO uses the relative scores to update π0.5.

- **Swap models** with [Python plugins](docs/configuration.md#external-models) for the policy, world model or reward model.
- **Try a new algorithm** by replacing [rollout generation](docs/architecture.md#rollout-function),
  [advantage estimation](docs/algorithms.md#custom-algorithm-functions) or
  [the policy loss](docs/algorithms.md#custom-policy-loss) with a Python function.
- **Train one policy across [multiple robots](docs/embodiments.md#several-embodiments-in-one-run)**
  that share model weights but have their own datasets, action spaces and reward protocols.

## 📦 Installation

Rehearsal needs Linux, NVIDIA GPUs of compute capability 8.0 or 9.0 (A100, H100, H200),
CUDA Toolkit 13.0 and Python 3.11.

```bash
git clone https://github.com/Cirquar-Tech/Rehearsal.git
cd Rehearsal
bash scripts/install.sh
```

The installer sets up `.venv` with pinned versions of PyTorch, SGLang and OpenPI
without downloading model weights.
Rehearsal includes the Saros, Cosmos3 and GigaWorld-1 inference backends.
See [checkpoint formats](docs/world-models.md#checkpoint-formats) for the files
each backend reads. The installer and training scripts automatically locate
CUDA Toolkit 13.0. To select a specific installation, set
[`REHEARSAL_CUDA_HOME`](docs/install.md#cuda-toolkit-discovery).
See the [installation guide](docs/install.md) for options and mirrors.

## 🚀 Quick Start

The [RoboDojo example](examples/robodojo/toy.yaml) runs three GRPO updates on one node with eight 80 GB GPUs.

**1. Prepare the example data**

From the repository root, unpack the [example data](docs/data.md#example-data)
and place it in `data/robodojo/`. The archive includes two recordings each of
folding clothes and stacking blocks, plus their rubrics.

Match the checkpoint and templates to the [toy reward protocol](configs/reward_model/protocols/robodojo_toy.yaml),
which expects one JSON score (0, 1 or 2) per window. In `rubrics.json`,
`protocol.name` must be `robodojo_toy` if present. Other built-in reward groups
require an [external protocol](docs/rewards.md#protocol-files) via `reward_model.protocol`.

```bash
unzip rehearsal_example.zip
mkdir -p data
mv -T data_example/robodojo data/robodojo
```

**2. Prepare the models**

The archive excludes weights. Prepare the [π0.5, Saros and Rubric files](docs/assets.md#required-for-the-toy) separately.
Replace `/your/path` with your local directory. Any compatible RoboDojo π0.5
checkpoint works. Use Saros domain `robodojo_arx_x5` and `models/robodojo/ARX-X5.urdf`.

**3. Start training**

```bash
bash train.sh
```

Find metrics and checkpoints in the [run directory](docs/running.md#logs-and-outputs).

## 📚 Documentation

| Topic | Pages |
| --- | --- |
| Getting started | [Installation](docs/install.md) · [Data](docs/data.md) · [Assets](docs/assets.md) · [Running](docs/running.md) · [Configuration](docs/configuration.md) · [Troubleshooting](docs/troubleshooting.md) |
| Design | [Architecture](docs/architecture.md) · [Algorithms](docs/algorithms.md) |
| Components | [World models](docs/world-models.md) · [Rewards](docs/rewards.md) · [Embodiments](docs/embodiments.md) · [Simulator evaluation](docs/simulator-evaluation.md) |
| Contributing | [Development](docs/development.md) · [Provenance](docs/PROVENANCE.md) |

## 🤝 Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and the
checks to run before opening a pull request.

## 🙏 Acknowledgements

We thank the contributors to [OpenPI](https://github.com/Physical-Intelligence/openpi),
[SGLang](https://github.com/sgl-project/sglang), [slime](https://github.com/THUDM/slime),
[Ray](https://github.com/ray-project/ray),
[PyTorch](https://github.com/pytorch/pytorch),
[Transformers](https://github.com/huggingface/transformers),
[LeRobot](https://github.com/huggingface/lerobot) and
[RoboCasa](https://github.com/robocasa/robocasa).

## 📄 License

Rehearsal is released under the [Apache License 2.0](LICENSE). Third-party code keeps its
original notices; see [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## 📝 Citation

If you use Rehearsal in your research, please cite [our paper](https://arxiv.org/abs/2612.34257).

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
