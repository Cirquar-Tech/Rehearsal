# 开发

[English](development.md) | 简体中文

本页介绍仓库的组织方式，以及如何检查一项改动：lint、CPU 测试、带 Ray 标记的测试、测试选择和许可证头。贡献流程见 [CONTRIBUTING.md](../CONTRIBUTING.md)，工作规则和模块地图见 [AGENTS.md](../AGENTS.md)。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| `train.sh` | 启动入口：先做 shell 层面的环境准备，再运行 `rehearsal/cli/launch.py` |
| `examples/` | toy 和本地添加的配置（`examples/<embodiment>/<name>.yaml`） |
| `configs/` | `base.yaml` 和可复用的配置组（见 [configuration.zh-CN.md](configuration.zh-CN.md)） |
| `rehearsal/cli/` | 入口：`launch.py`、`train.py`、`rollout.py`、`evaluate.py` |
| `rehearsal/training/` | 训练主循环、FSDP2 训练器、优势、损失、检查点、权重同步、指标 |
| `rehearsal/rollout/` | 策略和世界模型 worker 及其 manager、上下文来源和采样器、想象 rollout、保存、视频、模拟器评估 |
| `rehearsal/services/` | 策略、世界模型和奖励模型的请求合批；奖励服务进程 |
| `rehearsal/ray/` | GPU 分配、路由、actor 组、worker 池 |
| `rehearsal/serving/sglang/` | SRT 和 Diffusion 统一启动器、调度引擎与合批工具 |
| `rehearsal/core/` | 接口和共用类型：策略、世界模型、奖励模型、本体、观测 |
| `rehearsal/world_models/` | Saros、Cosmos3、GigaWorld-1 和外部后端（`world_model_env.model.model_type`） |
| `rehearsal/embodiments/` | 内置本体（`env.train.env_type`）和[外部本体加载](embodiments.zh-CN.md#新增一个本体)（`env.train.embodiment_path`） |
| `rehearsal/rewards/` | 奖励插件、稀疏奖励和 rubric 协议、SGLang 服务的启动命令和客户端 |
| `rehearsal/policies/` | OpenPI π0.5 后端和 PPO 组合模型 |
| `rehearsal/critics/` | [Critic 插件](algorithms.zh-CN.md#自定义-critic)和 Qwen 实现 |
| `rehearsal/data/`、`rehearsal/envs/`、`rehearsal/utils/` | 离线锚点和视频解码、模拟器子进程、日志和运行时辅助函数 |
| `rehearsal/registry.py` | 解析注册名或导入路径 `package.module:attribute` |
| `scripts/` | `install.sh`、`runtime_env.sh`（shell 层面的环境准备）、`run_ray_tests.sh`、`run_affected_tests.sh` |
| `tools/` | 测试选择、许可证头写入工具、`__init__.py` 检查 |
| `requirements/`、`patches/openpi/` | 固定版本的依赖，以及 OpenPI 的元数据补丁（见 [install.zh-CN.md](install.zh-CN.md)） |
| `tests/` | 测试套件；`tests/_fakes/` 中是测试用的假模型、假服务和配置 |

## Lint

```bash
.venv/bin/python -m ruff check --select F,I rehearsal tests tools scripts
.venv/bin/python -m ruff format --check rehearsal tests tools
bash -n train.sh scripts/*.sh
.venv/bin/python tools/check_missing_init.py
```

CI 运行同样的命令，ruff 的版本固定为 `.github/workflows/ci.yml` 中的 `RUFF_VERSION`。`rehearsal/` 下的某个目录里有模块却没有 `__init__.py` 时，`tools/check_missing_init.py` 会报错：这样的目录在源码目录中能正常导入，打包成 wheel 时却会被漏掉。

pre-commit 钩子（`.pre-commit-config.yaml`）会对暂存的文件运行带 `--fix` 的 ruff、`ruff format`、YAML 和 JSON 检查，以及 `__init__.py` 检查。用 `.venv/bin/pre-commit install` 安装。不要加 `--all-files` 运行：会自动修复的钩子会改写无关的文件。

## CPU 测试

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q -m "not ray" tests
```

测试套件在 CPU 上用假模型、假 SGLang 服务和小配置运行，不需要 GPU、数据或权重。`tests/conftest.py` 把 `tests/` 加到 `sys.path`（为了 `_fakes` 和 `_paths`），并把 `OMP_NUM_THREADS` 和 `MKL_NUM_THREADS` 限制为 4，因为测试搬运的都是小张量，每个核一个线程反而会拖慢速度。

[toy](../examples/robodojo/toy.yaml) 用来测试公开入口。测试不同的本体、世界模型、奖励和算法组合时，使用[测试辅助模块](../tests/_fakes/recipe.py)中的 `compose_case`。用户在 `examples/` 下添加自己的配置不会改变这些测试的覆盖范围。

标记（`tests/pytest.ini`，开启了 `--strict-markers`）：

| 标记 | 测试内容 | 如何选择 |
| --- | --- | --- |
| `ray` | 启动或接入一个真实的 Ray 集群 | 每个模块在独立的解释器中运行（见下文） |
| `distributed` | 用 `mp.spawn` 建立真实的 `torch.distributed` 进程组；最慢的一类测试 | 快速迭代时用 `-m "not ray and not distributed"` |
| `gpu` | 需要 CUDA 设备 | 没有时跳过 |
| `real_data` | 用真实录制数据复现一次参考运行 | 除非 pytest 带 `--real-data` 运行，否则跳过 |

CPU 测试、假服务和小模型检查的是接口约定。它们不能说明模型放得进 GPU、数值与参考一致，或者训练确实能改进策略；改动涉及 GPU 上的行为时，请说明你做了哪项 GPU 检查。

## 带 Ray 标记的测试

同一进程中的 Ray 状态会在测试模块之间泄漏，所以每个标记为 `ray` 的模块都在自己的解释器里、针对一个全新的 CPU Ray 集群运行。没有 `RAY_ADDRESS` 时这些模块会跳过；测试从不自行发现或接入集群。`scripts/run_ray_tests.sh` 把这些事情全部做好，方式与 CI 相同：

```bash
bash scripts/run_ray_tests.sh                               # 所有带 ray 标记的模块
bash scripts/run_ray_tests.sh tests/ray/test_actor_group.py # 指定的模块
```

对每个模块，它在一个独立的进程组中启动一个私有的 head 节点（8 个 CPU、没有 GPU、有自己的临时目录、worker 可以导入 `tests/` 下的假组件），针对它运行这个模块，再向这个进程组发信号把它停掉。不要用 `ray stop` 停止这样的集群：它会停掉这台机器上你这个用户的所有 Ray 进程，包括其他正在运行的任务。请在没有训练任务的机器上运行这些测试。

## 受影响的测试

`tools/affected_tests.py` 选出一项改动可能影响到的测试模块。它解析 `rehearsal/` 下的导入图并把它反转，因此改动一个模块，会选中所有直接或间接用到它的测试。没有对应规则的改动（比如 `tests/conftest.py`）会选中全部测试。

```bash
.venv/bin/python tools/affected_tests.py rehearsal/rollout/samplers.py   # 路径，每行一个
.venv/bin/python tools/affected_tests.py --changed-from main --explain   # 从 git 获取，并给出原因
.venv/bin/python tools/affected_tests.py --verify                        # 每个测试模块都能被选中
scripts/run_affected_tests.sh rehearsal/rollout/samplers.py              # 运行选出的测试
```

| 选项 | 作用 |
| --- | --- |
| `paths ...` | 改动的路径，相对于仓库根目录 |
| `--changed-from REF` | 从 `git diff REF` 加上工作区得到改动的路径 |
| `--format paths\|pytest\|names` | 每行一个路径、一整串 pytest 参数，或者模块的基本名 |
| `--explain` | 打印每个模块被选中的原因（输出到 stderr） |
| `--verify` | 检查每个测试模块都能从某个源码路径到达，然后退出 |

`scripts/run_affected_tests.sh` 以 `-m "not ray"` 运行选出的测试；不带参数时使用 `--changed-from origin/main`。选中的 Ray 模块只列出名字，不会运行。测试选择只是为了让本地检查更快，CI 始终运行整个测试套件。

## 许可证头

Rehearsal 以 Apache License 2.0 授权，每个纳入版本管理的 Python 文件都以 Apache 许可证头开头（见 [AGENTS.md](../AGENTS.md#copyright-headers)）。包含第三方代码的文件保留上游的声明，这些文件列在 `tests/fixtures/license_manifest.json` 中；`tests/repo/test_license_headers.py` 据此检查许可证头。

`tools/apply_license_headers.py` 根据这份清单写入所有许可证头。它默认只做演练；加 `--apply` 才真正写入，`--only <path>` 把范围限制在某些文件上（可以重复）。

新增或删除 Python 文件时，请给它加上许可证头（运行 `tools/apply_license_headers.py --only <path> --apply`），并同步更新清单。来自外部的材料记录在 [PROVENANCE.zh-CN.md](PROVENANCE.zh-CN.md) 中。
