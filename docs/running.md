# Running

English | [简体中文](running.zh-CN.md)

## Run the toy example

By default, `bash train.sh` runs the [`robodojo/toy` training example](../examples/robodojo/toy.yaml).
It uses RoboDojo recordings, a π0.5 policy, Saros and an image-only Rubric scorer.
Three GRPO updates exercise the training loop, including
weight synchronization. Treat them as a smoke test. They are too few to measure
learning progress.

### Check the configuration

From the repository root after [installation](install.md), inspect the composed
configuration without starting Ray, reading checkpoints or reserving GPUs.

```bash
bash train.sh --check-config
```

The command reports unset mandatory values (`???`). On success it prints the
[resolved run](configuration.md#run-and-embodiment-settings) in the same layout as
`config.yaml`. For the toy, check `rollout.phases` at the top level and
`embodiments.robodojo.offline_data.tasks` for the task list. If you parse the
YAML in a script, iterate over `cfg["embodiments"]` for the robot names.
Training also checks the model, data and protocol assets.

### A first run

1. [Unpack the example data](data.md#extract-the-archive) and place the recordings,
   windows and rubrics under `data/robodojo/`.
2. Supply [the model assets and ARX-X5 URDF](assets.md) on an eight-GPU node.
   The policy, world model and reward checkpoints are separate from the code.

```bash
bash train.sh
```

With `cluster.num_nodes=1` and no `RAY_ADDRESS`,
training starts a local Ray cluster that exits with the job. Each GPU hosts a
trainer rank and separate policy and world model workers. The policy and world
model generate together, the reward servers score the queued requests, then the
trainer updates the policy and synchronizes the rollout weights.

Check `metrics.jsonl` in the [run directory](#logs-and-outputs). Expect 16 groups
of four branches per update and three updates. Inspect `rollout/invalid_reward_fraction`
and `train/loss`, then verify the last checkpoint has `_COMMITTED.json`.

## Overrides

Use Hydra overrides to check one change without editing the YAML.

```bash
bash train.sh --check-config runner.max_epochs=1
```

`key=value` sets a key, `+key=value` adds one, `~key` removes one and
`group=option` selects a config group. Quote values that contain brackets or
spaces. See [configuration.md](configuration.md) for the keys and groups.

### Training options

For the RoboDojo example, append `algorithm=ppo` for GAE or
`algorithm=sequence_advantage` for sequence-level advantages. Both use the
Qwen3.5-0.8B critic by default. Set `paths.critic` to its local checkpoint.

- [Adjust sampling and loss weights](algorithms.md) or [reproduce action noise](algorithms.md#action-sampling-seeds).
- [Customize advantages and policy losses](algorithms.md#custom-algorithm-functions) or [supply a critic](algorithms.md#custom-critic).
- [Replace the policy, world model or reward model](configuration.md#external-models).
- [Generate rollouts separately](#rollouts-only) and [train from saved steps](#training-from-saved-rollouts).

### Your own configuration

Copy `examples/robodojo/toy.yaml` to `examples/<body>/<name>.yaml`. Set its
groups, task list, data paths and `runner.logger.experiment_name`. Keep the
policy, world model and reward camera and action contracts compatible. Use
`bash train.sh --help` to see the discovered names. Check your config with
`bash train.sh --config <body>/<name> --check-config`, then remove
`--check-config` to train. Replace the angle-bracket placeholders with your names.

For private runs, Git ignores `examples/<body>/local*.yaml` and
`configs/paths/local*.yaml`. For example, copy the toy and the default paths to
`examples/robodojo/local.yaml` and `configs/paths/local.yaml`, then check both
with `bash train.sh --config robodojo/local --check-config paths=local`.
Review the output for private paths before sharing it.

## Multi-node runs

A multi-node run uses a Ray cluster you start yourself. Every node needs the same checkout,
the same `.venv`, and the same data, model and log paths (a shared filesystem). The training
ranks write their checkpoint shards into the run's log directory, so it must be shared too.

Ray workers inherit the environment of `ray start` on their node. Bootstrap each node
before starting Ray so it can [locate CUDA 13.0](install.md#cuda-toolkit-discovery).
If a node needs a custom toolkit path, export `REHEARSAL_CUDA_HOME` there before
running the bootstrap. Set `REHEARSAL_VENV` if the runtime is outside `.venv`.
Set `RAY_HEAD_IP` to the head node's address on each machine and use the appropriate
start command for each node.

```bash
cd /your/path/Rehearsal
source scripts/runtime_env.sh && rehearsal_bootstrap_runtime "$PWD"

.venv/bin/ray start --head                       # on the head node
.venv/bin/ray start --address="$RAY_HEAD_IP:6379"     # on every other node
```

The training process makes the asset paths absolute before starting any worker.
Every node must be able to read the data and models at those paths.

For a two-node cluster, launch once on the head node.

```bash
export RAY_ADDRESS="$RAY_HEAD_IP:6379"
bash train.sh cluster.num_nodes=2
```

With `RAY_ADDRESS` set, the launcher waits up to 30 s for the cluster to show at least
`cluster.num_nodes` active nodes, then attaches. It never stops an external cluster. Without
`RAY_ADDRESS`, a run with more than one node fails with instructions to start a cluster.
Use `actor.ranks` and [rollout placement](configuration.md#gpu-placement) to select the
GPU count and assign independent policy and world model workers.

## Runtime environment

`scripts/runtime_env.sh` sets up the runtime that `scripts/install.sh` built: `.venv` in the
repository, or `REHEARSAL_VENV`.

| Variable | Value |
| --- | --- |
| `REHEARSAL_PYTHON` | The runtime's interpreter |
| `CUDA_HOME`, `REHEARSAL_CUDA_HOME` | Both point to the selected CUDA 13.0 toolkit when found. |
| `PATH` | When a toolkit is found, the runtime's `bin` directory (for `ninja`) and the toolkit's `bin` directory (for `nvcc`) take precedence. |
| `LD_LIBRARY_PATH` | The CUDA 13 runtime shipped in `.venv` (`nvidia/cu13/lib`) in front; SGLang's memory saver needs it |
| `PYTHONNOUSERSITE=1`, `PYTHONUNBUFFERED=1` | Only the runtime's packages; unbuffered output |
| `TOKENIZERS_PARALLELISM=false` | No tokenizer thread pools in the many processes per node |
| `TORCHINDUCTOR_COMPILE_THREADS=1` | One `torch.compile` thread per process |
| `CUDA_DEVICE_ORDER=PCI_BUS_ID` | GPU indices in `nvidia-smi`'s order, the same in every process |
| `RAY_USAGE_STATS_ENABLED=0` | No Ray usage reporting |
| `http_proxy`, `https_proxy`, `all_proxy`, `grpc_proxy` (both cases) | Unset: Ray's gRPC transport honours them and must stay direct |

The bootstrap preserves explicit values for the Python, tokenizer, TorchInductor,
device ordering and Ray usage settings above. For [multi-node runs](#multi-node-runs),
run it on each node before `ray start`.

To run another entry point (or any Python script) with the same environment, bootstrap it
first:

```bash
source scripts/runtime_env.sh && rehearsal_bootstrap_runtime "$PWD"
```

`train.sh` runs from the repository root, so relative paths in the config (the asset roots
`data` and `models`, the log directory) are relative to the repository. Each entry point
makes them absolute before any worker starts, so workers on other nodes read the same files.

## Assets

By default, `configs/paths/default.yaml` reads data from `data/` and models from
`models/` in the repository. To use other roots, set `REHEARSAL_DATA_ROOT` or
`REHEARSAL_MODEL_ROOT`. Override a single path with Hydra, for example
`paths.robodojo.policy=/your/path/policy`.
The layout, required files and release status are in
[assets.md](assets.md). For a different layout altogether, add `configs/paths/<name>.yaml`
with the same keys and select it with `paths=<name>`.

A world model's sidecar (`saros_config.json`, `gigaworld_config.json`, the Cosmos serving
contract) belongs to its weights: point both at the same checkpoint.

The OpenPI policy also needs the PaliGemma tokenizer at
`$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model` (by default under
`~/.cache/openpi/`). It is the file OpenPI fetches from `gs://big_vision/`; Rehearsal never
downloads it, so copy it there before the first run.

## Logs and outputs

Each launch writes to `runner.logger.log_path`, by default
`logs/<experiment name>-<run tag>/` in the repository (for example
`logs/robodojo_toy-YYYYMMDD-HHMMSS/`). The run tag is `RUN_TAG` if set, otherwise the launch
time. Override `runner.logger.log_path` to put the run elsewhere.

| Path | Contents |
| --- | --- |
| `run.log` | Everything the training process printed |
| `command.sh` | The exact training command, overrides included |
| `environment.json` | The interpreter, every installed distribution and their versions, and the repository revision |
| `config.yaml` | The resolved run and its `embodiments` mapping |
| `config.<name>.yaml` | The run settings combined with that robot's resolved settings |
| `metrics.jsonl` | One line of metrics per update, keyed by `global_step` |
| `tensorboard/`, `wandb/` | Local TensorBoard events by default. W&B creates its directory only when enabled. |
| `<experiment_name>/checkpoints/global_step_<N>/` | Committed checkpoints |
| `deployment.json` | [Inference service](serving.md) devices, roles, processes, ports and replica counts |
| `rollout_workers/` | Managed SRT logs named `<role><rank>-reward.log` for `rollout`, `world_model` or `reward`. Extra servers on a worker append `-1`, `-2`, … before `.log`. |
| `eval/` | Simulator evaluation results, when enabled |

The console shows worker placement, then an update summary in this format.

```text
update 3/3: rollout ...s, train ...s, step ...s, branches 64, rows ..., score ..., invalid ...%, loss ..., kl ..., actor_grad_norm ...
```

With a critic, the log also shows `critic_grad_norm`. Both norms are measured
before clipping. Under `train/actor/` and, when enabled, `train/critic/`,
`optimizer_steps` counts successful steps since trainer initialization. `skipped_step` reports the
fraction of steps skipped in the current update. An optimizer skips a step
if all its gradients are absent (`grad is None`) or the gradient norm is
nonfinite. A gradient tensor of all zeros still counts as a gradient.

Under `perf/rollout/policy/`, `value_items`, `value_batches` and `value_time`
count observations, batches and elapsed seconds for value-only requests.
They exclude values computed with actions. The overall policy totals already
include these requests.

`REHEARSAL_LOG_LEVEL=DEBUG` adds the timing of every rollout phase. Ray collapses identical
lines from several workers; set `RAY_DEDUP_LOGS=0` in the launch environment to see every line.

## Metrics and W&B

Metrics follow [slime](https://github.com/THUDM/slime)'s prefixes:

| Prefix | Measures | Examples |
| --- | --- | --- |
| `rollout/` | What was generated and how it scored | `rollout/score_mean`, `rollout/invalid_reward_fraction`, `rollout/branches`, `rollout/advantage/...`, `rollout/reward/...`, `rollout/sampler/...` |
| `train/` | The optimization | `train/loss`, `train/approx_kl`, `train/actor/grad_norm`, `train/critic/grad_norm` (with a critic), `train/branches`, `train/rows` |
| `perf/` | Time (seconds, names ending in `_time`), throughput, memory | `perf/rollout_time`, `perf/train_time`, `perf/sync_time`, `perf/step_time`, `perf/rollout/<phase>/run_time` |
| `eval/` | Simulator evaluation | `eval/success_rate`, `eval/episodes` |

By default each update writes metrics locally to `metrics.jsonl` and `tensorboard/`.
Rehearsal only initializes W&B when `runner.logger.logger_backends` includes `wandb`.
A W&B login or `WANDB_MODE=online` alone has no effect.

To enable W&B alongside TensorBoard, append
`'runner.logger.logger_backends=[tensorboard,wandb]'` to the training command.
Online runs send scalar metrics and the resolved configuration to W&B. Review the
configuration for private paths and other sensitive values before enabling uploads.
Rehearsal does not upload videos, rollouts or checkpoints.

| Setting | Effect |
| --- | --- |
| `runner.logger.project_name` | W&B project (default `rehearsal`) |
| `runner.logger.experiment_name` | Checkpoint directory name and W&B run name |
| `runner.logger.wandb_mode` | `online`, `offline`, `disabled`, or `null` (default) to use the SDK settings, including `WANDB_MODE` |
| `runner.logger.wandb_init_timeout` | Seconds W&B may take to start the run (default 300) |
| `runner.logger.logger_backends=[]` | Write metrics to `metrics.jsonl` only |

When enabled, W&B starts before any model loads. For online runs, log in once
with `wandb login` or set `WANDB_API_KEY`.
Rehearsal does not handle credentials itself. `scripts/runtime_env.sh` clears the generic
proxy variables, so behind a proxy give W&B its own with `WANDB_HTTPS_PROXY`. Upload an
offline run later with `wandb sync` on its run directory under `logs/<run>/wandb/`.

### Rollout throughput

Training and standalone rollouts use the same timer. `perf/rollout_time`
measures wall time in `RolloutManager` from planning through generation,
scoring, group review and optional saving. Counts include all branches after
scoring, before group filters. Deferred scoring can trim a branch, so the
chunk count can be smaller than the number of chunks the services processed.

| Metric | Calculation |
| --- | --- |
| `perf/rollout/branches_per_sec` | `rollout/branches` divided by `perf/rollout_time` |
| `perf/rollout/chunks_per_sec` | `rollout/chunks` divided by the same time |
| `perf/rollout/branches_per_gpu_sec` | Branches per second divided by the number of distinct GPUs used by the managed policy, world model and reward workers. CPU runs and external reward servers omit this metric. |

Older logs summed the workers' branch rates. Compare runs using the same
definition. Saved rollout replay reports read time as `perf/replay_time`
and omits live generation rates.

## Stopping a run

Press Ctrl-C in the launcher's terminal, or send it `SIGTERM`. The launcher stops the
training process, which ends its Ray actors and any Ray cluster it started. If a W&B
run is active, the process marks it as failed. An interrupted run does not write a
checkpoint and can resume from its last committed one.

## Checkpoints and resuming

A checkpoint is written every `runner.save_interval` updates and after the last update
(`save_interval: 0` never saves) to `<log dir>/<experiment_name>/checkpoints/global_step_<N>/`:

| Path | Contents |
| --- | --- |
| `actor/dcp_checkpoint/` | The trainer's model and optimizer state |
| `actor/model_state_dict/full_weights.pt` | Full policy weights, for evaluation |
| `state.json` | Update count, the context sampler's state, the evaluation state |
| `_COMMITTED.json` | Written last |

If an optimizer has never taken a step, its per-parameter state stays empty
when the checkpoint is saved and restored.

A checkpoint is staged as `global_step_<N>.incomplete` and renamed when complete. Only a
`global_step_<N>` directory with `_COMMITTED.json` can be resumed from.
Resume requires version 2 of `state.json`. The sampler compares source settings,
relative file names, sizes, modification times and ordered anchor keys. Changes
that preserve file sizes and modification times can go undetected. Start a
fresh run after changing data, models or rubrics. Checkpoints include file
names and task identifiers, so keep them out of public releases.

Set `RUN_DIR` to the original log directory before resuming from update 2.

```bash
bash train.sh \
    runner.resume_dir="$RUN_DIR/robodojo_toy/checkpoints/global_step_2"
```

The run restores the policy (and critic) with their optimizer state, the sampler's state
(for example the starts `retire_full` has retired) and the update count, then continues to
`runner.max_epochs`. The config, assets and code are not compared with the ones the
checkpoint was saved with; what a changed setting means for the run is up to you. A run with
simulator evaluation refuses a checkpoint evaluated under a different protocol.

## Caches

| Cache | Location | Notes |
| --- | --- | --- |
| Triton | `TRITON_CACHE_DIR` (default `~/.triton/cache`) | Compiled Triton kernels. |
| SGLang kernels | `SGLANG_CACHE_DIR` (default `~/.cache/sglang`) | SGLang compiles kernels with `nvcc` and `ninja` the first time a server needs them, so the first start is slower. |
| OpenPI | `OPENPI_DATA_HOME` (default `~/.cache/openpi`) | Must hold `big_vision/paligemma_tokenizer.model`; nothing is downloaded. |

## Other entry points

Run these from the repository root after bootstrapping the environment
(`source scripts/runtime_env.sh && rehearsal_bootstrap_runtime "$PWD"`). Like training, the
Ray-based ones join the cluster in `RAY_ADDRESS` or start one of their own.

### Rollouts only

Imagined rollouts of an example, saved to disk, with no training:

```bash
.venv/bin/python -m rehearsal.cli.rollout --config-dir examples --config-name robodojo/toy \
    rollout.steps=2 rollout.save.dir=var/rollouts/toy
```

Rollout-only runs use the same [policy and world model placement](configuration.md#gpu-placement)
without training ranks. `rollout.save.videos=N` records up to N branches per
policy worker and step. The CLI logs metrics to `<dir>/rollout_metrics.jsonl`.

Use a directory shared by the driver and workers. Each completed
`step_<NNNNNN>/` contains samples under `rank_<NNN>/`, scores, branch endings
and filter decisions in `groups.json`, and a manifest in `_COMMITTED.json`.
Saving fails if the target step directory already exists.

The CLI writes `config.yaml` and each `config.<name>.yaml` once, after the
first successful step. If `step_000000/` already exists, the original configs
remain intact. Choose a new `rollout.save.dir`
if a resumed run would repeat a saved step.

### Training from saved rollouts

Point `rollout.load_dir` at the parent of the step directories and disable
simulator evaluation. Training reads only [committed steps](architecture.md#saved-rollouts)
with `_COMMITTED.json`. Groups dropped during generation stay excluded.

```bash
bash train.sh rollout.load_dir=var/rollouts/toy
```

Reuse the original recipe and keep its [embodiments](embodiments.md#several-embodiments-in-one-run)
and plugin versions. The recipe must still resolve. Replay validates training
settings, the policy and any required critic. It skips inference service and weight
synchronization settings and needs no original recordings, world model or
reward model assets.

Replay checks the retained samples
against the configured robot names. OpenPI also verifies each row's index.
Regenerate rollouts and sampler state saved before anchors and samples carried
robot names, even when training on a single robot.
A step can contain just one robot from a mixed run. The saved step does not
identify the plugin version or list robots absent from that step.

Replay ends normally after a contiguous sequence of complete steps. A missing
first requested step, a gap, an interrupted save, a missing rank or a missing
required file raises an error. A published step takes precedence over any
leftover staging directory for the same step.

### Simulator evaluation (RoboCasa)

Simulator evaluation requires your own RoboCasa configuration and installation.
RoboDojo has no simulator in Rehearsal. See [simulator evaluation](simulator-evaluation.md)
for setup, CLI options and fixed-scene evaluation during a RoboCasa run.

### A reward server by hand

Training starts its reward servers itself. To start one yourself, for example to share it
through `reward_model.server.urls`:

```bash
.venv/bin/python -m rehearsal.rewards.sglang.serve robodojo/toy --gpu 0 --port 8000
```

It composes and validates the example (overrides may follow its name), prints the
`sglang.launch_server` command it derived and runs it in the foreground. `--host` sets the
address it binds to (default `127.0.0.1`).

## Environment variables

| Variable | Read by | Effect |
| --- | --- | --- |
| `RAY_ADDRESS` | launcher, entry points | Attach to this Ray cluster |
| `RUN_TAG` | configs | Run tag in the log directory name |
| `REHEARSAL_DATA_ROOT`, `REHEARSAL_MODEL_ROOT` | configs | Asset roots ([assets.md](assets.md)) |
| `REHEARSAL_CUDA_HOME` | `scripts/runtime_env.sh` | Optional override for [CUDA toolkit discovery](install.md#cuda-toolkit-discovery) |
| `REHEARSAL_VENV` | `scripts/runtime_env.sh` | The runtime, if not `.venv` |
| `REHEARSAL_LOG_LEVEL` | every process | `DEBUG` adds rollout phase timings |
| `WANDB_API_KEY` | W&B | Your API key, instead of `wandb login` |
| `WANDB_MODE` | W&B | `offline` or `disabled` without network access |
