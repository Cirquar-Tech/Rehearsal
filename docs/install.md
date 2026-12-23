# Installation

English | [简体中文](install.zh-CN.md)

Rehearsal runs from one virtual environment, `.venv` in the repository. It holds the whole
stack: the policy (OpenPI π0.5), the built-in world model backends, the PPO critic, Ray, and
SGLang, which serves the built-in world and reward models. Every Ray worker and every
reward server runs under this one interpreter. `scripts/install.sh` builds it.

Install any external world model and reward plugins in the interpreter used by the
driver and all workers. Plugins that run directly in a worker can skip SGLang startup.

Supply the policy, world model and reward checkpoints and the datasets separately as
described in [assets.md](assets.md).

## Requirements

| Requirement | Notes |
| --- | --- |
| Linux, x86-64 | |
| NVIDIA GPUs of compute capability 8.0 or 9.0 | A100, H100, H200. Cosmos3 and the Qwen critic's default vision attention use FlashAttention 3, which needs Hopper (9.0). The toy targets one node with eight 80 GB GPUs. |
| CUDA Toolkit 13.0 | Install the full toolkit with `bin/nvcc` and a compatible NVIDIA driver first. The installer uses `nvcc` to build causal-conv1d, and SGLang uses it to compile kernels at run time. |
| Python 3.11 | `python3.11` on `PATH`, or `REHEARSAL_PYTHON311`. `uv python install 3.11` provides one. |
| OpenGL libraries | The pinned OpenCV build loads GLVND: `apt-get install -y libglvnd0 libglx0 libopengl0`. |
| Git and network access | GitHub (OpenPI and LeRobot are installed from pinned commits) and a PyPI index. |
| Disk | Plan for tens of GB for `.venv`, the pip cache and the build. |

## Install

```bash
git clone https://github.com/Cirquar-Tech/Rehearsal.git
cd Rehearsal
bash scripts/install.sh
```

The installer prints the interpreter path when it finishes.

```text
REHEARSAL runtime is ready:
  python:   <repo>/.venv/bin/python
```

`train.sh` and the other entry points use `.venv` automatically.

### CUDA toolkit discovery

The installer and training launcher check `CUDA_HOME`, `nvcc` on `PATH`,
`/usr/local/cuda-13.0` and `/usr/local/cuda`, in that order. They use the first
toolkit whose `nvcc --version` reports CUDA 13.0. If none is found, installation
stops. An existing environment can still run `bash train.sh --help` and
`bash train.sh --check-config` on a CPU-only machine.

If the toolkit is elsewhere or you want a specific installation, set its root
directory before installing and training. For example, if the compiler is
`/your/path/cuda-13.0/bin/nvcc`, run

```bash
export REHEARSAL_CUDA_HOME=/your/path/cuda-13.0
```

An explicit path takes precedence. If it is invalid, Rehearsal reports an error
and stops searching.

## What the installer does

1. Checks that a CUDA 13.0 compiler is available and the target directory does not yet exist.
2. Takes Python 3.11 from `REHEARSAL_PYTHON311`, else `python3.11` on `PATH`.
3. Creates the virtual environment and pins `pip`, `setuptools`, `wheel`, `build` and
   `hatchling`.
4. Fetches OpenPI at its pinned commit (`OPENPI_COMMIT` in `scripts/install.sh`), applies the
   patches in `patches/openpi/` (package metadata for Transformers 5.19 and PyTorch 2.14) and
   builds the `openpi` and `openpi-client` wheels.
5. Installs `requirements/runtime.in` and `requirements/dev.in` under
   `requirements/runtime.constraints` together with the OpenPI wheels. This brings in PyTorch,
   Transformers, SGLang, Ray, LeRobot (pinned commit), FlashAttention 3, the dependencies of
   the Cosmos3 runtime, W&B, and the development tools (pytest, ruff, pre-commit).
6. Installs `rehearsal` in editable mode, including the world model inference code.
7. Builds causal-conv1d (the Qwen fast path) from its pinned sdist with the selected CUDA
   toolkit, or reuses a wheel kept in `REHEARSAL_CAUSAL_CONV1D_WHEEL_DIR`.
8. Runs `pip check` and imports the whole stack from a neutral working directory, asserting
   the pinned versions (PyTorch 2.14.1 with CUDA 13.0, Transformers 5.19.0, SGLang 0.5.22,
   Ray 2.55.0, ...) and loading the Saros, Cosmos3 and GigaWorld-1 engine classes.

If any step fails, or the installer is interrupted, it deletes the environment it created.
To reinstall, remove the runtime directory first.

Git checkouts are shallow, single-commit fetches. pip runs with retries, resumable downloads
and a 120 s timeout. `GIT_LFS_SKIP_SMUDGE=1` is set by default, so LeRobot's test files
stored in Git LFS are not downloaded.

## Pinned versions

| Component | Version | Where it is pinned |
| --- | --- | --- |
| Python | 3.11 | `pyproject.toml` |
| PyTorch / TorchVision | 2.14.1 / 0.29.1, CUDA 13.0 | `requirements/runtime.in` |
| Transformers | 5.19.0 | `requirements/runtime.in` |
| SGLang | 0.5.22 (`sglang[diffusion]`) | `requirements/runtime.in` |
| Ray | 2.55.0 | `requirements/runtime.in` |
| Hydra / OmegaConf | 1.3.2 / 2.3.0 | `requirements/runtime.constraints` |
| FlashAttention 3 | 3.0.1 (cu130 wheel) | `requirements/runtime.in` |
| causal-conv1d | 1.7.0, built from source | `scripts/install.sh` |
| OpenPI | pinned commit plus `patches/openpi/` | `OPENPI_COMMIT` in `scripts/install.sh` |
| LeRobot | pinned commit | `requirements/runtime.in` |

Where SGLang's own pins conflict with other packages, SGLang's win; the resolved set is in
`requirements/runtime.constraints`.

## Options and environment variables

```bash
bash scripts/install.sh [--venv DIR] [-h]
```

| Option or variable | Effect |
| --- | --- |
| `--venv DIR`, `REHEARSAL_VENV` | Install somewhere other than `.venv`. Keep `REHEARSAL_VENV=DIR` exported when you run, so that `train.sh` and `scripts/runtime_env.sh` use it too (a relative path is relative to the repository). |
| `REHEARSAL_CUDA_HOME` | Optional CUDA Toolkit 13.0 root. Overrides [automatic discovery](#cuda-toolkit-discovery) for installation and training. |
| `REHEARSAL_PYTHON311` | The Python 3.11 interpreter to build from. |
| `REHEARSAL_OPENPI_REPOSITORY` | Git URL or local bare repository to fetch OpenPI from. The commit stays pinned. |
| `REHEARSAL_PIP_EXTRA_INDEX_URL` | An extra pip index added to every install, such as a nearby PyPI mirror. Default: none. |
| `REHEARSAL_TORCH_CUDA_ARCH_LIST` | GPU architectures causal-conv1d is built for. Default `8.0;9.0`. |
| `REHEARSAL_CAUSAL_CONV1D_WHEEL_DIR` | Keep the built causal-conv1d wheel in this directory and reuse it on later installs whose source URL, Python, PyTorch, CUDA and architectures match. Unset: build every time. |
| `MAX_JOBS` | Parallel compile jobs for causal-conv1d. Default 16. |
| `PIP_CACHE_DIR`, `PIP_INDEX_URL`, ... | pip's own settings are honored. |

Do not reinstall or update `.venv` while a run is using it.

## Mirrors and restricted networks

The pinned requirements (`requirements/runtime.constraints`) resolve to the same versions
from any index; a mirror only changes where the files are downloaded from.

- **PyPI.** The primary index is pip's own (`PIP_INDEX_URL` or `pip.conf`).
  `REHEARSAL_PIP_EXTRA_INDEX_URL` adds one more index to every install, for example a nearby
  mirror.
- **Direct URLs.** The installer downloads the causal-conv1d source archive from
  `files.pythonhosted.org` and the FlashAttention 3 wheel from `download.pytorch.org`.
  It pins the URLs without verifying the file contents against a local reference.
  Only use trusted sources and caches. Set `REHEARSAL_CAUSAL_CONV1D_WHEEL_DIR`
  to reuse the compiled wheel.
- **Git.** Point the OpenPI fetch at a mirror or a local bare repository. LeRobot is a Git
  requirement that pip clones. Redirect it with a Git
  `url.<mirror>.insteadOf` rule.

```bash
REHEARSAL_OPENPI_REPOSITORY=/your/path/openpi.git \
REHEARSAL_PIP_EXTRA_INDEX_URL=https://pypi.example.com/simple \
bash scripts/install.sh
```

## Verify the installation

```bash
bash train.sh --check-config
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q -m "not ray" tests
```

The CPU tests use small fake models. The checks above cover configuration
composition and CPU execution without measuring GPU memory or training.
For an end-to-end test, prepare [data](data.md) and [model assets](assets.md)
and follow the [training guide](running.md). For installation failures, see
[Troubleshooting](troubleshooting.md#installation).
