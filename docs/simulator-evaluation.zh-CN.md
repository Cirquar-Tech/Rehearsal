# 模拟器评估

[English](simulator-evaluation.md) | 简体中文

RoboCasa 是唯一带模拟器的内置本体。独立评估和训练中评估都需要自备 RoboCasa 配置。RoboDojo、Aloha、BAJIE 和 Unitree G1-D 只使用想象 rollout。

| | 训练中评估 | 独立评估 |
| --- | --- | --- |
| 入口 | `runner.eval_at_start`、`runner.imagined_eval_interval` | `python -m rehearsal.cli.evaluate` |
| 策略 | 当前的 rollout 策略 | 配置的初始策略，或保存的检查点 |
| Episode | 固定的录制场景（每个任务的第 `0..scenes_per_task-1` 个场景） | 每个任务一个环境，连续 reset |
| GPU | 训练用的 GPU，训练会暂停等待 | 任意一对空闲 GPU（一张推理，一张渲染） |
| 代码 | `rehearsal/rollout/evaluation.py`（`SceneEvaluator`） | `rehearsal/cli/evaluate.py` |

## 模拟器后端

模拟器固定了与训练运行环境不同的依赖版本（MuJoCo、robosuite、它们自己的 PyTorch）。因此每个模拟器都作为子进程，运行在模拟器自己的解释器里，通过一个私有的 Unix socket 驱动（`rehearsal/envs/sim_service.py`）。一个子进程持有一个环境。

| 接口 | 位置 |
| --- | --- |
| `Simulator`（`reset`、`step`、`horizon`、`finish_episode`） | `rehearsal/core/embodiment.py`；由 `Embodiment.make_simulator` 启动（独立评估） |
| `SceneSimulator`（`reset_scene`、`step`）、`ScenePlan`、`SceneEpisode` | `rehearsal/core/embodiment.py`；由 `Embodiment.scene_plan` 规划，由 `Embodiment.make_scene_simulator` 启动（训练中评估） |
| RoboCasa 服务端，运行在模拟器的解释器中，不导入 Rehearsal 的任何内容 | `rehearsal/embodiments/robocasa/sim_server.py` |
| RoboCasa 客户端 | `rehearsal/embodiments/robocasa/simulator.py`（`RoboCasaSimulator`、`RoboCasaSceneSimulator`） |
| RoboCasa 场景恢复与评估计划 | `rehearsal/embodiments/robocasa/scene_restore.py`、`scene_eval.py` |

模拟器返回共用的观测格式：按相机名组织的 `images`、原生状态空间中的 `states`（与录制数据相同的 grip site 状态），以及放在 `extras.policy_states` 中的、模拟器自己算出的策略状态。策略的输入经过 `Embodiment.policy_states`，和想象出的观测走的是同一条路径。

## RoboCasa 准备工作

Rehearsal 不附带 RoboCasa 模拟器；请自行安装，并把 `paths.robocasa.simulator`（默认 `models/robocasa/simulator/env.sh`）指向一个准备环境的 shell 脚本。每个模拟器启动前都会 source 这个脚本，它必须导出 `ROBOCASA_PYTHON`，即模拟器的解释器，这个解释器需要装有 `robocasa`、`robosuite`、`gymnasium` 和 `numpy`。录制（下文的 `--record`）还需要 `ROBOCASA_RECORDER`，即安装中 episode 录制器的路径。训练中评估还需要场景缓存（`paths.robocasa.scene_cache`，默认 `data/robocasa/scene_cache/`），见 [assets.zh-CN.md](assets.zh-CN.md)。

渲染使用 EGL。在某些 GPU 上，同一进程里同时做 CUDA 计算和 EGL 回读，过一段时间就会崩溃；同一张 GPU 上跑两个渲染器也一样。所以独立评估的渲染和推理放在不同的 GPU 上，每张 GPU 只跑一个渲染器。

评估协议在 `embodiments.robocasa.env.eval.simulator` 中（`configs/embodiment/robocasa.yaml`）：

| 键 | 默认值 | 含义 |
| --- | --- | --- |
| `env_script` | `${paths.robocasa.simulator}` | 上文的环境脚本 |
| `split` | `target` | 物体和场景的划分 |
| `seed`、`numpy_seed` | 7、7 | 先 `np.random.seed(numpy_seed)`，再用 `seed` 创建环境 |
| `replan_steps` | 20 | 每次调用策略后执行的动作数；必须等于 `actor.model.num_action_chunks` |
| `tasks` | `null` | 要评估的任务；`null` 表示使用配置的 `offline_data.tasks` |
| `episodes` | 50 | 独立评估：每个任务连续 reset 的次数 |
| `policy_seed` | 0 | 独立评估：每个任务开始时的 `torch.manual_seed` |
| `scene_cache` | `${paths.robocasa.scene_cache}` | 训练中评估：录制的场景 |
| `scenes_per_task` | 50 | 训练中评估：使用每个任务的第 `0..N-1` 个场景 |
| `slots_per_gpu` | 8 | 训练中评估：每张 rollout GPU 上的模拟器数 |
| `episode_attempts` | 3 | 训练中评估：模拟器出错时，一个 episode 最多运行几次 |
| `render` | `last` | 训练中评估：`last` 只在块的最后一步渲染相机画面（也就是策略要读取的那一帧）；`every` 每一步都渲染 |

episode 在成功时、或到达任务自己的时间上限时结束。动作是策略输出的 12 维 OSC 输入，经 RoboCasa 的 `convert_action` 转换后执行，每个动作一次 `env.step`。图像是 gym 封装输出的上下翻转后的画面，这也是策略和离线录制数据使用的约定。策略以评估模式采样（确定性的 flow 步，共 `actor.model.num_steps` 步）。

## 独立评估

请将 `ROBOCASA_CONFIG` 设为 `examples/` 下自备的 RoboCasa 配置名，省略扩展名。以下命令评估初始策略。要评估训练后的策略，可用 `--checkpoint` 指定相匹配的 `global_step_N` 目录。

```bash
.venv/bin/python -m rehearsal.cli.evaluate --config "$ROBOCASA_CONFIG" \
  --infer-gpu 0 --render-gpu 1 --out results/robocasa
```

| 选项 | 含义 |
| --- | --- |
| `--config` | 使用哪个配置的策略和评估协议 |
| `--checkpoint` | 一个训练检查点（`global_step_N`）；把其中的 `actor/model_state_dict/full_weights.pt` 加载到配置的策略中，归一化参数和变换仍然来自初始策略。不指定时评估初始策略 |
| `--out` | 新的结果目录。建议放在仓库根目录的 `results/` 下，Git 会忽略该目录。评估清单会记录模型路径和命令行覆盖参数。 |
| `--tasks` | 配置任务中的一个子集，以逗号分隔 |
| `--episodes` | 每个任务的 episode 数（默认为 `env.eval.simulator.episodes`） |
| `--shard I/N` | 从第 I 个任务开始，每隔 N 个评估一个；每对 GPU 跑一个分片 |
| `--infer-gpu`、`--render-gpu` | 进程可见 GPU 的序号（设置了 `CUDA_VISIBLE_DEVICES` 时，就是其中的序号）；两者必须不同 |
| `--video` | 每个 episode 保存一个 MP4 |
| `--max-steps` | 把每个 episode 限制在时间上限以内的某个步数（仅用于冒烟测试） |
| `--record` | 录制每个 episode，并导出为离线数据（见下文） |
| `--embodiment` | 选择要评估的本体。仅有一个成员时会自动选中，有多个成员时必须指定 `embodiments` 中的名字。策略按全部本体构建，可加载混训检查点。 |

其余参数都是对配置的 Hydra 覆盖。结果包括 `manifest.json`、`tasks/<task>/episode_NNN.json`（是否成功、步数、场景布局和风格、推理耗时）、`tasks/<task>/stats.json` 和 `summary.json`。

连续 reset 会让后面的场景依赖前面的 episode，所以同一个策略跑两次，第一个场景相同，后面的场景却不一定相同。每个任务的 episode 数较少时，二项分布带来的不确定性很大；比较策略时请使用足够多的 episode。

## 录制为离线数据

加上 `--record` 后，每个 episode 还会由模拟器安装中的 episode 录制器录下来：也就是 `ROBOCASA_RECORDER` 所指 Python 文件中的 `RolloutRecorder` 类。它以 `RolloutRecorder(path, metadata=..., env=env)` 的方式构建，在每一步模拟之前调用 `begin_step(obs, action, gym_action, policy_query_step=..., chunk_index=...)`，之后调用 `end_step(reward, terminated, truncated, success)`，最后调用 `finish(success=...)`（返回写出的路径）或 `close()`。episode 保存在 `recordings/<task>/episode_NNN.hdf5`：包含每一步执行动作之前的观测、策略动作、实际执行的动作和模拟器动作，以及 OSC 控制器的末端执行器目标。评估结束后，这些录制会导出为 `<out>/dataset` 中的一个 LeRobot v3 数据集（`rehearsal/embodiments/robocasa/recording.py`），字段、数据类型和列顺序都与 RoboCasa 离线数据相同（见 [data.zh-CN.md](data.zh-CN.md)），原始字段保留为 `source.hdf.*`，每路相机、每个 episode 一个无损 RGB 视频。这个数据集可以用作 `offline_data`。要在它上面用 rubric 奖励，还需要为新 episode 准备窗口和 rubric。

## 训练中评估

- `runner.eval_at_start: true`：如果这次运行还没评估过，就在第一次更新之前评估一次。
- `runner.imagined_eval_interval: N`：每 N 次更新评估一次，时机在权重同步之后、保存检查点之前，这样检查点会记下这次评估。

两者默认关闭。轮到评估时，训练 rank 和 rollout 模型进入休眠，每个策略 worker 唤醒自己的策略，并启动 `slots_per_gpu` 个在自己 GPU 上渲染的模拟器，所有 worker 共同消费一个 episode 队列，录制长度最长的 episode 排在最前。策略一次处理一个调用，轮流服务它的各个槽位。队列清空后训练继续。

**Episode。** 场景缓存保存了 RoboCasa 离线数据所来自的那些录制 rollout 场景：

| 文件 | 内容 |
| --- | --- |
| `scene_bank.json.gz` | 每个场景 reset 之前的随机状态，以及 reset 之后的随机状态和 MuJoCo 状态 |
| `scene_meta/<task>/<scene>.pkl.gz` | 一次 reset 就能重建场景的捕获数据（没有这个文件时，会重放场景库中的随机状态，失败则重试） |
| `inputs/plan.json`、`inputs/<index>.npz` | 每个场景的录制长度和策略状态 |

恢复场景时，随机状态、MuJoCo 状态和初始策略状态均须与录制值一致，无法复现时直接报错。每个 episode 的策略种子由 NumPy 的 `SeedSequence([scene, *task.encode("utf-8")])` 生成。各 episode 的随机数流相互独立，共用策略不会影响各自的动作。

**故障。** 出错的模拟器会被重建，episode 重新运行，总共最多 `episode_attempts` 次；始终没能完成的 episode 计为失败。某个槽位的模拟器连续 `episode_attempts` 次启动失败，这个槽位就会停止；如果所有槽位都在队列清空之前停止，评估会报错、训练也随之停止，因为这说明是环境配置出了问题，而不是成功率真的为 0%。

**输出。** `<log_path>/eval/global_step_N/` 中有 `episodes.jsonl`（任务、场景、是否成功、步数、时间上限、种子、重试次数、耗时）、`per_task.csv` 和 `summary.json`。指标记录在它所评估的那个更新次数上：`eval/success_rate`、`eval/<task>/success_rate`、`eval/episodes`、`eval/failed_episodes`、`eval/simulator_retries`、`eval/steps_mean` 和 `perf/eval_time`。

**续训。** 检查点记录任务、每个任务的场景数、场景库的文件大小和修改时间、数据划分、随机种子、重新规划步数、flow 步数、种子规则及最后一次评估的更新次数。协议变化时续训会报错。并行度、重试次数和渲染模式可以调整。

**可复现性。** 在同一个环境中，评估可以逐个 episode 复现。策略在 CPU 上的预处理受进程 OpenMP 线程设置（`OMP_NUM_THREADS`）的影响，所以线程设置不同的两次评估，可以比较成功率，但不能逐个 episode 对比。评估主要消耗 CPU，大约每个模拟器一个核；请根据每个节点的 CPU 数量设置 `slots_per_gpu`。
