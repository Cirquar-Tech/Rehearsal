# Troubleshooting

English | [简体中文](troubleshooting.zh-CN.md)

Common failures, grouped by where they happen. Messages are quoted as the code prints them.
For a run that fails after launch, look at `logs/<run>/run.log` first, and at the reward
server logs in `logs/<run>/rollout_workers/` when a reward server is involved.

## Inference services

- For `No healthy inference endpoint`, check routes in `deployment.json`, phase wakeup, server logs and network reachability between nodes. Check the host before submitting again.
- For `WM router` errors, check that both policy and WM workers can connect to the driver's dynamic port on the private network. Check the phase and the first worker error before restarting. A failed model POST is never retried automatically.
- For `WM branch exceeds max_bytes`, inspect the history length, resolution and memory payload before raising the budget.
- For a `not a multiple` error, compare each node's device counts with the WM DP width and RM PP width. See [placement](serving.md).

## Installation

| Symptom | Cause and fix |
| --- | --- |
| `CUDA 13.0 toolkit not found` | Install CUDA Toolkit 13.0 with `bin/nvcc`. If it is already installed, check the [search order](install.md#cuda-toolkit-discovery) or export `REHEARSAL_CUDA_HOME` with the toolkit root. |
| `Invalid REHEARSAL_CUDA_HOME` | An explicit path disables automatic discovery. Check that `"$REHEARSAL_CUDA_HOME/bin/nvcc" --version` reports `release 13.0`, or run `unset REHEARSAL_CUDA_HOME` to search again. |
| `<dir> already exists; remove it to reinstall.` | The runtime directory exists. Remove it (or install elsewhere with `--venv`) and rerun. |
| `'NoneType' object has no attribute 'eglQueryString'`, or OpenCV fails to import | An OpenGL library is missing or cannot load (often `libGLdispatch.so.0`). Install `libglvnd0 libglx0 libopengl0`; on a VM or bare host without `libEGL.so.1`, also `libegl1`. In a container whose runtime injects `libEGL.so.1.1.0`, do not install `libegl1` (dpkg fails with `Invalid cross-device link`; run `dpkg --configure -a` afterwards if it did). |
| `Python 3.11 was not found` | Put `python3.11` on `PATH` or point `REHEARSAL_PYTHON311` at one; `uv python install 3.11` provides one. |
| OpenPI fetch fails | Check access to GitHub, or point `REHEARSAL_OPENPI_REPOSITORY` at a mirror or a local bare repository. The commit stays pinned. |
| Very slow downloads or timeouts | Use a closer PyPI mirror (`REHEARSAL_PIP_EXTRA_INDEX_URL`, `PIP_INDEX_URL`) and Git mirrors; see [install.md](install.md#mirrors-and-restricted-networks). |
| causal-conv1d build takes long or fails | It compiles CUDA code for every architecture in `REHEARSAL_TORCH_CUDA_ARCH_LIST` (default `8.0;9.0`). Limit it to your GPUs, lower `MAX_JOBS` on machines with little memory, and keep the wheel with `REHEARSAL_CAUSAL_CONV1D_WHEEL_DIR`. |

When an install fails, the installer removes the environment it created.

## Launch

| Symptom | Cause and fix |
| --- | --- |
| `REHEARSAL runtime Python is not executable` | The runtime (`.venv`, or `REHEARSAL_VENV`) is missing. Run `bash scripts/install.sh`. |
| `Unknown example: <name>` | Use a name from `bash train.sh --help`, without `examples/` or `.yaml`. |
| `<example> requires 4 Ray nodes. Start a Ray cluster ...` | Multi-node runs need an external Ray cluster and `RAY_ADDRESS`. Start one ([running.md](running.md#multi-node-runs)) or run on one node with `cluster.num_nodes=1`. |
| `Unable to reach Ray at <address>.` | `RAY_ADDRESS` is wrong or the head is not running. Check with `.venv/bin/ray status --address=<address>`. |
| `Ray has <n> active node(s), but the recipe requires <m>.` | Not all nodes joined within 30 s. Start Ray on the missing nodes, or lower `cluster.num_nodes`. |

## CUDA at run time

| Symptom | Cause and fix |
| --- | --- |
| A reward server fails to compile kernels (`nvcc` or `ninja` not found) | Run `source scripts/runtime_env.sh && rehearsal_bootstrap_runtime "$PWD"` from the repository root. Check `nvcc --version` and `command -v ninja`. For an external Ray cluster, [bootstrap each node before starting Ray](running.md#multi-node-runs). |
| A different CUDA toolkit is used | Rehearsal skips incompatible versions during discovery. To select a specific toolkit, export `REHEARSAL_CUDA_HOME` before launching. Check `CUDA_HOME` and `command -v nvcc` in the bootstrapped shell. |
| `libcudart.so.13: cannot open shared object file` | SGLang's memory saver links the CUDA 13 runtime shipped in `.venv` (`.venv/lib/python3.11/site-packages/nvidia/cu13/lib`), which `scripts/runtime_env.sh` adds to `LD_LIBRARY_PATH`. Launch through `train.sh`, or bootstrap first (`source scripts/runtime_env.sh && rehearsal_bootstrap_runtime "$PWD"`). If the directory does not exist, reinstall `.venv`. |
| FlashAttention 3 errors on A100 | FlashAttention 3 needs Hopper GPUs. Cosmos3 requires it; for the PPO critic set `actor.model.critic.vision_attn_implementation=sdpa`. |

## Reward servers

The host of each managed reward server waits for `/health_generate`. Look in
`logs/<run>/rollout_workers/` for `rollout<rank>-reward.log` or
`world_model<rank>-reward.log` on shared GPUs and `reward<rank>-reward.log`
on dedicated GPUs. Additional servers on one worker have a numeric suffix
such as `world_model0-reward-1.log`.

| Symptom | Cause and fix |
| --- | --- |
| `<name> exited with <code> while starting; see <log>.` | Read the server log. Common causes: the GPU memory left is too small for the weights plus the KV pool, a missing build tool, or an `engine_args` value the model does not accept. |
| `<name> did not serve within <t> s; see <log>.` | The server is still loading or compiling. The first start compiles kernels (cached in `SGLANG_CACHE_DIR`, default `~/.cache/sglang`); raise `reward_model.server.options.timeout_seconds` if loading a large model from a slow disk takes longer. |
| The server runs out of GPU memory at startup | The KV pool holds `reward_model.inference_micro_batch_size × reward_model.max_length` tokens next to the weights. Lower either one, release the weights outside scoring (`reward_model.server.options.release_weights=true`) and score in its own phase (`rollout.phases=[[policy,world_model],[reward]]`), or split the model over GPUs (`reward_model.server.gpus_per_server=2` with `reward_model.server.options.engine_args.pp_size=2`). |
| `reward_model.server.options.engine_args cannot set [...]` | The launch derives those arguments from the `reward_model` section; set the section's keys instead. |
| `reward_model.server.gpus_per_server (<k>) must equal ... pp_size` | Set both to the same value. |
| Rubric requests fail in the server for their length | A prompt plus `reward_model.max_new_tokens` must fit in `reward_model.max_length`; prompts are never truncated. Raise `max_length` (the KV pool grows with it). |
| High `rollout/invalid_reward_fraction` | Rubric answers that do not parse or stop at `reward_model.max_new_tokens` give no reward; training ignores those branches and the run log keeps the raw answers. Check `max_new_tokens` and the protocol. |

## Missing or mismatched assets

Most missing model files are reported while the training process validates the config,
before Ray workers start, with the missing path. Typical messages:

- `Saros <key> file does not exist: <path>`
- `OpenPI checkpoint file missing: <path>` (the policy's `model.safetensors` or its norm
  statistics)
- `reward_model.model.path must contain a local checkpoint config.json.`
- `<path> is missing; not a GigaWorld checkpoint.`

Put the assets in the layout of [assets.md](assets.md) under `data/` and `models/`, point
`REHEARSAL_DATA_ROOT` and `REHEARSAL_MODEL_ROOT` at existing copies, or override the single
entry (for example `paths.robodojo.policy=/your/path/policy`). On multi-node runs, the paths
must be valid on every node.

| Symptom | Cause and fix |
| --- | --- |
| `OpenPI requires an existing local tokenizer. Set OPENPI_DATA_HOME ...` | Copy `paligemma_tokenizer.model` to `$OPENPI_DATA_HOME/big_vision/` (default `~/.cache/openpi/big_vision/`). Nothing is downloaded. |
| `Saros <key>_path requires a Diffusers directory` | Check the [Wan component paths](assets.md). The VAE and text encoder directories need `config.json`. The tokenizer needs `tokenizer_config.json` and its vocabulary. |
| `DiffusionSpec failed its startup health check` | Find the first scheduler error in the WM worker log. Check that every node can import the plugin, read the checkpoint and write the cache. Startup requires live processes and a responsive scheduler. A failed probe closes the engine and releases the port leases. |
| A world model rejects its config or sidecar | The sidecar (`saros_config.json`, `gigaworld_config.json`, the Cosmos serving contract) must be the one saved with those weights, and its embodiment must match the example's. Do not mix checkpoints and sidecars. |
| `... was made with another rubric file than ...` | `windows.json` and `rubrics.json` come from different releases; use the pair that belongs together. |
| `RoboCasa <task> episode count differs from data.` | The dataset holds a different number of episodes per task than `offline_data.expected_episodes`. Set it to match your data. |

## W&B

| Symptom | Cause and fix |
| --- | --- |
| The run fails at start with a W&B login or network error | Remove `wandb` from `runner.logger.logger_backends` to restore local logging. For offline W&B, set `runner.logger.wandb_mode=offline`. For online W&B, check `wandb login` or `WANDB_API_KEY` and your proxy (`WANDB_HTTPS_PROXY`). |

## Out of memory

The toy runs generation, reward scoring and training in separate phases.
Find the phase that failed in the run log and adjust its settings first.

| Phase | What to change |
| --- | --- |
| Reward scoring | Score in a phase of its own (`rollout.phases=[[policy,world_model],[reward]]`), `reward_model.server.options.release_weights=true`, a smaller `reward_model.inference_micro_batch_size` or `reward_model.max_length`, or more GPUs per server (`gpus_per_server` with `engine_args.pp_size`) |
| Generation | A smaller `world_model.inference_micro_batch_size`; keep `world_model_env.model.serving.release_memory=true` so the world model sleeps outside generation |
| Training | A smaller `actor.micro_batch_size`, `actor.fsdp_config.sharding_strategy=full_shard`, `actor.fsdp_config.gradient_checkpointing=true` |

None of these change the samples per update. A run that ran out of GPU memory should be
restarted (from its last committed checkpoint) rather than continued in the same processes.

Host memory: with `release_weights: true`, every reward server keeps a CPU copy of its
weights while released, so a node needs host memory for one copy per server it runs.

## Runs that end or resume unexpectedly

| Symptom | Cause and fix |
| --- | --- |
| `No rollouts left at update <n> (...); ending the run.` | Normal completion. `retire_full` retired every anchor or replay reached the end of a continuous sequence of committed steps. |
| `No aligned layout found for step` | Some ranks have too few rows for the required number of nonempty micro-batches. Increase `actor.micro_batch_size` if memory allows, or use fewer trainer ranks. Check [update sizing](configuration.md#sizing-an-update). |
| `Invalid rollout step` or `Rollout step <dir> is incomplete.` | Check the reported directory for missing rank files or an interrupted save. [Training replay](running.md#training-from-saved-rollouts) needs a complete step including its original manifest. |
| `Update <n> kept no group to train on.` | The group filters in `rollout.group_filters` dropped every group of the update. |
| `Every branch of the update had an invalid reward.` | No reward answer of the update was usable. Check the reward server logs, `reward_model.max_new_tokens` and the protocol. |
| `<dir> is not a committed checkpoint.` | `runner.resume_dir` must be a `global_step_<N>` directory with `_COMMITTED.json`; a `.incomplete` directory was never committed. |
| `Checkpoint <dir> exists and is not overwritten.` | The resumed run writes into a log directory that already holds a later checkpoint. Resume into a new log directory (a new `RUN_TAG`, the default). |
| `<dir> was evaluated with another protocol` | The checkpoint's run evaluated in the simulator with different settings; keep `env.eval.simulator` as it was, or turn evaluation off. |
| Changing the learning rate has no effect after resuming | Resuming restores the optimizer state saved in the checkpoint. |
