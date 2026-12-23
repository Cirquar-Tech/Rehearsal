# 安装

[English](install.md) | 简体中文

Rehearsal 的所有组件都运行在同一个虚拟环境里，即仓库下的 `.venv`。它装有完整的模型栈：策略（OpenPI π0.5）、内置世界模型后端、PPO 的 critic、Ray，以及负责内置世界模型和奖励模型推理的 SGLang。所有 Ray worker 和奖励模型服务都用这同一个解释器运行。这个环境由 `scripts/install.sh` 构建。

自定义世界模型和奖励插件需安装在 driver 及各 worker 使用的解释器中。直接在 worker 上计算的插件可以跳过 SGLang 服务启动。

策略、世界模型和奖励模型的检查点及数据集需另外准备，见 [assets.zh-CN.md](assets.zh-CN.md)。

## 环境要求

| 要求 | 说明 |
| --- | --- |
| Linux，x86-64 | |
| 计算能力 8.0 或 9.0 的 NVIDIA GPU | A100、H100、H200。Cosmos3 和 Qwen critic 默认的视觉注意力用到 FlashAttention 3，需要 Hopper（9.0）。toy 面向单机 8 卡，每卡 80 GB 显存。 |
| CUDA Toolkit 13.0 | 请先安装包含 `bin/nvcc` 的完整工具包和支持 CUDA 13.0 的 NVIDIA 驱动。安装脚本用 `nvcc` 编译 causal-conv1d，训练时 SGLang 也会用它编译算子。 |
| Python 3.11 | `PATH` 上的 `python3.11`，或者用 `REHEARSAL_PYTHON311` 指定。可以用 `uv python install 3.11` 安装一个。 |
| OpenGL 库 | 固定版本的 OpenCV 会加载 GLVND：`apt-get install -y libglvnd0 libglx0 libopengl0`。 |
| Git 和网络 | 能访问 GitHub（OpenPI 和 LeRobot 都从固定的 commit 安装）和一个 PyPI 源。 |
| 磁盘 | `.venv`、pip 缓存和编译产物合计需要几十 GB。 |

## 安装

```bash
git clone https://github.com/Cirquar-Tech/Rehearsal.git
cd Rehearsal
bash scripts/install.sh
```

安装完成后，脚本会打印 Python 解释器的路径。

```text
REHEARSAL runtime is ready:
  python:   <repo>/.venv/bin/python
```

`train.sh` 和其他入口会自动使用 `.venv`，无需手动激活。

### 如何查找 CUDA 工具包

安装和训练时，Rehearsal 会依次检查 `CUDA_HOME` 指向的目录、`PATH` 中的 `nvcc`、`/usr/local/cuda-13.0` 和 `/usr/local/cuda`。脚本用 `nvcc --version` 核对版本，找到第一套 CUDA 13.0 就停止查找。如果找不到，安装会中止。已有的虚拟环境仍可在纯 CPU 机器上运行 `bash train.sh --help` 和 `bash train.sh --check-config`。

如果 CUDA 安装在其他位置，或想指定某一套 CUDA 13.0，请在安装和训练前设置 `REHEARSAL_CUDA_HOME`。例如，编译器位于 `/your/path/cuda-13.0/bin/nvcc` 时，执行以下命令。

```bash
export REHEARSAL_CUDA_HOME=/your/path/cuda-13.0
```

手动指定路径后，Rehearsal 只检查该目录。如果找不到编译器或版本不符，脚本会直接报错。

## 安装器做了什么

1. 检查能否找到 CUDA 13.0 编译器，并确认目标环境目录尚不存在。
2. 使用 `REHEARSAL_PYTHON311` 指定的 Python 3.11，没有指定时用 `PATH` 上的 `python3.11`。
3. 创建虚拟环境，并固定 `pip`、`setuptools`、`wheel`、`build` 和 `hatchling` 的版本。
4. 拉取固定 commit 的 OpenPI（`scripts/install.sh` 中的 `OPENPI_COMMIT`），打上 `patches/openpi/` 里的补丁（为适配 Transformers 5.19 和 PyTorch 2.14 修改包元数据），然后构建 `openpi` 和 `openpi-client` 两个 wheel。
5. 按 `requirements/runtime.constraints` 的约束，安装 `requirements/runtime.in`、`requirements/dev.in` 和 OpenPI 的 wheel。这一步会装上 PyTorch、Transformers、SGLang、Ray、LeRobot（固定 commit）、FlashAttention 3、Cosmos3 运行时的依赖、W&B，以及开发工具（pytest、ruff、pre-commit）。
6. 以可编辑模式安装 `rehearsal`，包含世界模型推理代码。
7. 用选定的 CUDA 工具包编译固定版本的 causal-conv1d（Qwen 的快速路径）。如果 `REHEARSAL_CAUSAL_CONV1D_WHEEL_DIR` 里已有匹配的 wheel，就直接复用。
8. 运行 `pip check`，并在一个与仓库无关的工作目录中导入整个模型栈，核对固定的版本（PyTorch 2.14.1 + CUDA 13.0、Transformers 5.19.0、SGLang 0.5.22、Ray 2.55.0 等），并加载 Saros、Cosmos3 和 GigaWorld-1 的引擎类。

任何一步失败或安装被中断，安装器都会删除它创建的环境。需要重新安装时，请先删掉环境目录。

Git 仓库都以浅克隆方式只拉取单个 commit。pip 带重试和断点续传，超时为 120 秒。安装器默认设置 `GIT_LFS_SKIP_SMUDGE=1`，不会下载 LeRobot 存放在 Git LFS 里的测试文件。

## 固定的版本

| 组件 | 版本 | 固定在哪里 |
| --- | --- | --- |
| Python | 3.11 | `pyproject.toml` |
| PyTorch / TorchVision | 2.14.1 / 0.29.1，CUDA 13.0 | `requirements/runtime.in` |
| Transformers | 5.19.0 | `requirements/runtime.in` |
| SGLang | 0.5.22（`sglang[diffusion]`） | `requirements/runtime.in` |
| Ray | 2.55.0 | `requirements/runtime.in` |
| Hydra / OmegaConf | 1.3.2 / 2.3.0 | `requirements/runtime.constraints` |
| FlashAttention 3 | 3.0.1（cu130 wheel） | `requirements/runtime.in` |
| causal-conv1d | 1.7.0，从源码编译 | `scripts/install.sh` |
| OpenPI | 固定 commit 加上 `patches/openpi/` | `scripts/install.sh` 中的 `OPENPI_COMMIT` |
| LeRobot | 固定 commit | `requirements/runtime.in` |

当 SGLang 自己固定的版本与其他包冲突时，以 SGLang 为准；最终解析出的完整版本集合在 `requirements/runtime.constraints` 中。

## 选项和环境变量

```bash
bash scripts/install.sh [--venv DIR] [-h]
```

| 选项或变量 | 作用 |
| --- | --- |
| `--venv DIR`、`REHEARSAL_VENV` | 把环境装到 `.venv` 以外的位置。运行时也要保持导出 `REHEARSAL_VENV=DIR`，`train.sh` 和 `scripts/runtime_env.sh` 才会使用它（相对路径相对于仓库根目录）。 |
| `REHEARSAL_CUDA_HOME` | 可选。手动指定 CUDA 13.0 工具包的根目录，安装和训练时将跳过[自动查找](#如何查找-cuda-工具包)。 |
| `REHEARSAL_PYTHON311` | 用来创建环境的 Python 3.11 解释器。 |
| `REHEARSAL_OPENPI_REPOSITORY` | 拉取 OpenPI 用的 Git 地址或本地裸仓库，commit 仍然是固定的。 |
| `REHEARSAL_PIP_EXTRA_INDEX_URL` | 给每次 pip 安装额外加一个源，比如就近的 PyPI 镜像。默认不加。 |
| `REHEARSAL_TORCH_CUDA_ARCH_LIST` | causal-conv1d 要编译的 GPU 架构，默认 `8.0;9.0`。 |
| `REHEARSAL_CAUSAL_CONV1D_WHEEL_DIR` | 把编译好的 causal-conv1d wheel 保存在这个目录；之后的安装只要源码包 URL、Python、PyTorch、CUDA 和架构都一致，就直接复用。不设置时每次都重新编译。 |
| `MAX_JOBS` | 编译 causal-conv1d 的并行任务数，默认 16。 |
| `PIP_CACHE_DIR`、`PIP_INDEX_URL` 等 | pip 自己的设置照常生效。 |

有训练正在使用 `.venv` 时，不要重装或更新它。

## 镜像与受限网络

固定的依赖（`requirements/runtime.constraints`）无论从哪个源安装，解析出的版本都完全相同；镜像只改变文件从哪里下载。

- **PyPI。** 主源就是 pip 自己的设置（`PIP_INDEX_URL` 或 `pip.conf`）。`REHEARSAL_PIP_EXTRA_INDEX_URL` 会给每次安装再加一个源，比如就近的镜像。
- **直链。** 安装脚本从 `files.pythonhosted.org` 下载 causal-conv1d 源码包，从 `download.pytorch.org` 下载 FlashAttention 3 的 wheel。脚本固定了下载地址，无法依据本地记录验证下载内容。请使用可信来源和缓存。设置 `REHEARSAL_CAUSAL_CONV1D_WHEEL_DIR` 可以复用编译好的 wheel。
- **Git。** OpenPI 由安装器拉取，可以指向镜像或本地裸仓库。LeRobot 是 pip 自己克隆的 Git 依赖，可以用 Git 的 `url.<mirror>.insteadOf` 规则把它重定向到镜像。

```bash
REHEARSAL_OPENPI_REPOSITORY=/your/path/openpi.git \
REHEARSAL_PIP_EXTRA_INDEX_URL=https://pypi.example.com/simple \
bash scripts/install.sh
```

## 验证安装

```bash
bash train.sh --check-config
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q -m "not ray" tests
```

CPU 测试用小型假模型。上述检查覆盖配置组合和 CPU 执行，无法验证 GPU 显存占用或真实训练。要完整运行一次，请先准备[数据](data.zh-CN.md)和[模型资产](assets.zh-CN.md)，再按[训练指南](running.zh-CN.md)操作。

下一步：[运行](running.zh-CN.md)。安装失败时，请看[排错](troubleshooting.zh-CN.md#安装)。
