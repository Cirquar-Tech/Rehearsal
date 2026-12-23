# Configuration

English | [简体中文](configuration.zh-CN.md)

Every run is one composed [Hydra](https://hydra.cc) config. This page explains how an
example is put together and what the main sections and keys mean. The YAML files are the
reference for defaults: `configs/base.yaml` and its groups hold every default, and the code
reads keys as they are. The components behind the keys are described in
[algorithms.md](algorithms.md), [world-models.md](world-models.md), [rewards.md](rewards.md),
[embodiments.md](embodiments.md) and [architecture.md](architecture.md).

## How a config is composed

[`robodojo/toy`](../examples/robodojo/toy.yaml) selects the following groups.
The final `_self_` applies the settings in the same file.

```yaml
# @package _global_
defaults:
  - /base
  - /embodiment@embodiments.robodojo: robodojo
  - /wm: robodojo_saros
  - /reward_model: robodojo_toy
  - /algorithm: grpo
  - _self_

embodiments:
  robodojo:
    offline_data:
      tasks: [fold_clothes, stack_blocks]
      sources: [rollout]
      sampling: windows
      windows_path: ${paths.robodojo.windows}
```

Every run requires a nonempty `embodiments` mapping, including the toy example.
Hydra's `@embodiments.robodojo` puts the group under its routing name, which
must match `env.train.env_type`. To migrate a flat recipe, add the package to
the group selection and move robot-specific overrides under that name.
Keep the defaults shared by robots at the top level of the recipe. Member settings take precedence.

`rehearsal/examples.py` puts `configs/` on Hydra's search path. Select each group
with a leading `/`.

`configs/base.yaml` itself pulls in the policy defaults (`model/pi0_5` at `actor.model`), the
trainer options (`training_backend/fsdp` at `actor.fsdp_config`), the weight sync
(`weight_syncer/cuda_ipc`), the episode metadata (`env/common` at `env.train`) and the asset
paths (`paths/default`).

| Group | Options | Sets |
| --- | --- | --- |
| `embodiment` | `robocasa`, `robodojo`, `aloha_realworld`, `bajie`, `unitree` | `offline_data`, the embodiment's part of `world_model_env.model`, `env.train` (and `env.eval.simulator` for RoboCasa), `actor.model` checkpoint, action width and cameras |
| `wm` | `<robot>_saros`, `<robot>_cosmos`, `<robot>_gigaworld`, `aloha_bajie_saros`, `custom` | The world model's options, including its condition lengths and recorded history. Aloha uses `realworld` as the prefix. BAJIE has one built-in option, `bajie_saros`. Unitree G1-D supports `unitree_saros` and `unitree_cosmos`. |
| `reward_model` | `robodojo_toy`, `<robot>_sparse`, `<robot>_rubric`, `custom` | The toy selects the example protocol. Other built-in groups require an external protocol per robot. The `aloha_bajie` variants cover two robots. |
| `reward_model/protocols/` | [`robodojo_toy`](../configs/reward_model/protocols/robodojo_toy.yaml) | The example protocol defines the prompt, image processing, answer format and scoring. |
| `algorithm` | `grpo`, `ppo`, `sequence_advantage` | Defaults for sampling, advantages, optimization and critic selection |
| `critic` | `qwen_distributional`, `custom` | Populates `actor.model.critic`. Both PPO recipes select Qwen by default. |
| `paths` | `default` | Every data and model path |
| `weight_syncer` | `cuda_ipc`, `tensors` | How new weights reach the rollout policies |

### Run and embodiment settings

When you use `${...}`, the setting that contains the expression determines where it resolves.

- **Run settings** resolve once against the top-level recipe, including its defaults.
  These include the training batch size, optimizer, sampler, service placement,
  `world_model.seed` and `world_model_env.total_num_envs`. A reference from a run
  setting needs a value at the top level even if every robot supplies its own.
- **Member settings** resolve after merging each robot's overrides into the defaults.
  These are `env`, `offline_data`, `actor.model`, `reward_model`, `world_model_env.model`,
  `world_model` except its seed, `rollout.model` and `rollout.context.source_args`.
  All other settings belong to the run.

For example, set `rollout.context.source_args.camera_count` to
`${world_model.num_images_in_input}` for a custom data source. In a BAJIE and Aloha
run, the same factory receives 2 for BAJIE and 3 for Aloha. If a sampler argument
uses that expression, it gets the single value from the top-level recipe.

The entry point makes `paths.data_root`, `paths.model_root` and
`runner.logger.log_path` absolute before resolving dependent settings.
`--check-config` prints run settings at the root and each robot's resolved
fields under `embodiments.<name>`. At runtime, the driver checks run settings
once and each robot's settings separately. Training and standalone rollout save
the normalized configuration in this structure as `config.yaml`. W&B
receives the same run when enabled. Each `config.<name>.yaml` combines the
run settings with that robot's fields, just as plugins see them.

### Dataset settings

Each embodiment defines its camera and action contracts. Supply the `???` values
under `embodiments.<name>`. These include `offline_data.tasks` and, for RoboCasa,
`offline_data.expected_episodes`. Aloha also needs `offline_data.task_sources`,
with the directories and expected episode counts for each task. The toy selects
RoboDojo recordings via `offline_data.sources` and starts at reward windows. See [data.md](data.md) for the
file formats and [running.md](running.md#overrides) for configuration discovery.

### OpenPI

The RoboDojo toy selects `embodiments.robodojo.actor.model.embodiment=pi05_robodojo`, the
only built-in configuration. See [required files](assets.md#required-for-the-toy).

For another checkpoint, set `embodiments.<name>.actor.model.embodiment=my_pkg.policies:config`.
Install the package on the driver and every worker. The module attribute
`config` must be an [OpenPIConfig](../rehearsal/policies/openpi/dataconfig/__init__.py)
instance containing an OpenPI `TrainConfig` and a
[CheckpointContract](../rehearsal/policies/openpi/contracts.py). Use the transforms
and asset ID from training. The checkpoint's `norm_stats` path must be
`assets/<asset_id>/norm_stats.json` relative to the policy directory.
`CheckpointContract.embodiment` must match `env.train.env_type`. A separate
`rollout.model.model_path` also needs the matching statistics for every robot.
Standalone rollout and simulator evaluation check only the policy directory
they load. OpenPI uses `actor/model_state_dict/full_weights.pt` when present
and `model.safetensors` otherwise. See
[adding an embodiment](embodiments.md#adding-an-embodiment) for OpenPI and world
model examples.

### External models

Install your plugin package on the Ray driver and workers. Append one or more
of these overrides to `bash train.sh` to replace the corresponding components.

| Component | Example override |
| --- | --- |
| [Policy](architecture.md#policy) | `actor.model.model_type=my_pkg.policy:Backend` |
| [World model](world-models.md#adding-a-backend) | `wm=custom world_model_env.model.model_type=my_pkg.wm:Backend` |
| [Reward model](rewards.md#custom-reward-plugins) | `reward_model=custom reward_model.type=my_pkg.reward:Backend` |

Use `wm=custom` or `reward_model=custom` to replace the entire group.
Changing only `model_type` or `type` keeps the original group's private fields.
Prefix new plugin settings with `+`, for example `+reward_model.scale=0.2`.

The model's input and output contract must match the policy and the reward's state
requirements. A local scorer needs no SRT settings. The WM worker only requests
an engine when its [backend](world-models.md#adding-a-backend) declares one.
`max_concurrency=1` permits request batching while serializing calls to the WM.

### Several embodiments in one run

Use Hydra's package syntax to put each `embodiment` group under
`embodiments.<name>`, for example `/embodiment@embodiments.bajie: bajie`.
Set the task list and policy transform in each entry, and point every policy
at the same checkpoint. Select WM and reward groups that serve all entries.

The `aloha_bajie_saros` and `aloha_bajie_sparse` groups use shared checkpoints in
`paths.aloha_bajie`. Set the two protocol paths in
`embodiments.realworld.reward_model.protocol` and `embodiments.bajie.reward_model.protocol`.
Replacing either group with `custom` removes its per-robot settings together
with the shared defaults.

When the built-in WM plugin names match the robot names, you can set
`world_model_env.model.embodiment: ${env.train.env_type}` in the shared configuration.
For example, a Cosmos3 run with Aloha and RoboDojo stores `realworld` and `robodojo`
under their respective `embodiments.<name>.world_model_env.model.embodiment` keys.

The built-in backends check which resolved member settings must agree for
robots to share a model.

| Must agree across robots | May vary by robot |
| --- | --- |
| OpenPI's checkpoint and all non-critic `actor.model` fields except those on the right | `actor.model.action_dim`, `actor.model.embodiment`, `openpi.action_env_dim`, `openpi.cameras`, `openpi_data` |
| Qwen critic settings including the backbone and `image_size`, except those on the right | `critic.views`, `critic.state_dim` |
| The world model's checkpoint, sidecar, Wan assets, serving, `world_model.inference_micro_batch_size`, condition and prediction lengths | `world_model_env.model.embodiment`, checkpoint domain, views, image size, kinematic assets and `world_model.num_images_in_input` |
| `reward_model.type`, `model`, `server`, `inference_micro_batch_size`, `max_length` | `reward_model.protocol`, `rubrics_path`, the scoring choices (threshold, reward form, soft weight, normalization) |

With the critic disabled, OpenPI skips the entire `actor.model.critic` comparison.
When enabled, the [critic backend](algorithms.md#custom-critic) determines which
settings must match.

Before starting workers for live rollout, Rehearsal checks the following conditions.
[Replay](running.md#training-from-saved-rollouts) skips generation checks.

- Each entry uses its robot's name and contains only [member settings](#run-and-embodiment-settings).
- With several robots, set `runner.eval_at_start: false` and `runner.imagined_eval_interval: 0`.
  In-training simulator evaluation is available for one robot.
- All embodiments share the WM backend, `world_model_env.model.precision` and
  `world_model.inference_micro_batch_size`. Built-in backends also require one
  checkpoint and the same serving settings.
  Saros also shares its sidecar, Wan assets and temporal layout. GigaWorld-1 shares
  `assets_dir` and a registry of controls. Cosmos3 needs a separate exported protocol
  for each `env_type`. See [joint checkpoints](world-models.md#joint-checkpoints).
- All members share one policy and one rollout checkpoint.
  OpenPI configurations also agree on model, action horizon and token length.
- Each member passes its own offline checks.
- All members use the same reward backend. Local scorers can vary their parameters
  by robot. When sharing SRT, the model,
  server configuration, limits and image preparation must agree. Each request
  accommodates as many images as the largest protocol sends.

Each anchor key starts with `<name>/`. Contexts and samples carry that name,
and OpenPI assigns indices in sorted name order, starting at zero. The same
rules apply to one robot. Keep the set of names fixed for resume and replay.
Regenerate older rollouts and sampler state that lack robot names.

### Command-line overrides

Override a shared key (`runner.max_epochs=1`), set a member's tasks
(`'embodiments.robodojo.offline_data.tasks=[stack_blocks]'`) or switch groups
(`paths=<name>`, `weight_syncer=tensors`). See [running.md](running.md#overrides).

### Validation

The training process checks the composed config before Ray workers start, and fails with an
error that names the key: a `ValueError` for a wrong value, OmegaConf's own error for a
missing key. Among the checks:

- `env.train.env_type` matches the selected built-in or external embodiment's `name`.
- The world model's condition length and `reset_sampler.context_length` are equal, and one
  policy chunk is one generated world-model chunk.
- Generation uses a positive integer `algorithm.group_size`. A request for
  final values (`algorithm.bootstrap=true`) needs a policy with a value head.
  Standalone rollout skips training formulas. Replay needs the recorded values
  used by the selected training recipe.
- `rollout.context` and `rollout.services.*` require their declared keys. Each plugin
  validates its own section. The built-ins validate server and engine options.
- A rubric reward needs `offline_data.sampling: windows`, windows as long as a branch's
  rollout, and the rubric templates referenced by the selected windows. The world
  model must generate the protocol's camera views. The policy may also require states.

## Sizing an update

| Quantity | Value |
| --- | --- |
| Branches per update | `world_model_env.total_num_envs × algorithm.rollout_epoch` (or `rollout.groups_per_step × algorithm.group_size`) |
| Groups per update | branches / `algorithm.group_size` (must divide evenly) |
| Chunks per branch | up to `env.train.max_imagined_chunks_per_episode` (2 in the toy); each chunk is one training row |
| Optimizer steps per pass | With `actor.branches_per_step` set, `max(1, round(N / actor.branches_per_step))`. Otherwise, `min(N, max(1, round(R / actor.global_batch_size)))` |
| Passes over the update | `algorithm.update_epoch` |
| Maximum rows per micro-batch on a rank | `actor.micro_batch_size` |

`N` and `R` count branches and rows left after filtering. Each step needs
at least one whole branch per trainer rank. For `S` steps and `D` ranks,
this requires `N >= S × D`. The driver spreads branches evenly across steps,
giving the first `N % S` steps one extra branch each.

The toy requests 16 groups of four branches regardless of GPU count.
With all 64 branches lasting two chunks, its 128 rows give two steps per
pass at `actor.global_batch_size=64`.

## Sections

The tables use paths relative to a resolved member. In a recipe or on the
command line, prefix robot-specific settings with `embodiments.<name>.`.
For example, the toy's rollout length is set by
`embodiments.robodojo.env.train.max_steps_per_rollout_epoch`.

### `runner`

| Key | Default | Meaning |
| --- | --- | --- |
| `max_epochs` | 500 | Updates to run in total (one epoch is one policy update) |
| `float32_matmul_precision` | `high` | `torch.set_float32_matmul_precision` in every training, rollout and evaluation process; `high` lets float32 matmuls use TF32 |
| `max_steps` | -1 | When non-negative, a cap on `max_epochs` |
| `save_interval` | 1 | Commit a checkpoint every this many updates and after the last; `0` never saves |
| `resume_dir` | `null` | A committed `global_step_<N>` directory to continue from ([running.md](running.md#checkpoints-and-resuming)) |
| `eval_at_start`, `imagined_eval_interval` | `false`, `0` | Simulator evaluation before the first update and every N updates for a robot with a simulator |
| `logger.experiment_name` | set by the run | W&B run name and checkpoint directory name |
| `logger.project_name` | `rehearsal` | W&B project |
| `logger.logger_backends` | `[tensorboard]` | Local TensorBoard events by default. Add `wandb` to enable W&B. Every run writes `metrics.jsonl`. |
| `logger.wandb_mode`, `wandb_init_timeout` | `null`, 300 | See [running.md](running.md#metrics-and-wb) |

`seed` (top level, default 42) seeds the trainer, the samplers and the world model.

### `offline_data` and `reset_sampler`

Where imagined rollouts start: recorded frames (anchors) of the embodiment's episodes. The
data format is described in [data.md](data.md), each embodiment's data in
[embodiments.md](embodiments.md).

| Key | Meaning |
| --- | --- |
| `root` | The recorded episodes (from `paths`) |
| `tasks` | The tasks to use |
| `sampling` | `uniform_anchors`: an anchor every `anchor_stride` recorded frames of each episode. `windows`: the frames listed in `windows_path`. |
| `windows_path` | Reward windows file. Set this to your reviewed subset if only some windows are eligible starts. |
| `anchor_stride` | Frames between uniform anchors (default 20) |
| `history_frames` | Recorded frames before each anchor that a context also carries, for a world model with a long memory: GigaWorld-1 needs its checkpoint's history length; 0 for Saros and Cosmos3 |
| `expected_episodes` | RoboCasa: recorded episodes per task, checked against the data |
| `cache_size` | Built contexts each rollout worker keeps in memory (default 32) |

The RoboDojo and Aloha embodiments add their own keys (`sources`, `task_sources`) for how
their recordings are organized. RoboDojo, BAJIE and Unitree G1-D resize recorded frames to
`image_size`. `reset_sampler.context_length` is the number of recorded
frames a context holds: 5 for Saros, 1 for Cosmos3.

### `env`

`env.train` describes imagined episodes. `env.eval` configures simulator evaluation.
RoboCasa is the only built-in robot with a simulator.

| Key | Meaning |
| --- | --- |
| `env_type` | A stable short name for routing and replay. Built-ins include `robocasa`, `robodojo`, `realworld`, `bajie` and `unitree` |
| `embodiment_path` | `null` selects a built-in by `env_type`. Supply `package.module:Class` for an [external robot](embodiments.md#adding-an-embodiment) |
| `max_imagined_chunks_per_episode` | Chunk budget of one branch (default 2) |
| `max_steps_per_rollout_epoch` | Steps one branch rolls out from its anchor (40 = two 20-step chunks in the toy) |
| `max_episode_steps` | Time limit for contexts without a recorded horizon (0: none) |
| `env.eval.simulator.*` | RoboCasa simulator protocol: `env_script`, `split`, `seed`, `numpy_seed`, `policy_seed`, `episodes`, `replan_steps` (must equal `actor.model.num_action_chunks`), `tasks`, and for fixed-scene evaluation `scene_cache`, `scenes_per_task`, `slots_per_gpu`, `episode_attempts`, `render` |

### `rollout`

How the rollout workers produce each update's samples ([architecture.md](architecture.md#rollout-generation)).

| Key | Default | Meaning |
| --- | --- | --- |
| `function` | `imagined` | The rollout function: a registered name or an import path |
| `use_sampling_seed` | `false` | [Seed action requests](algorithms.md#action-sampling-seeds) by branch member and chunk. By default OpenPI samples from a private stream seeded per policy rank. |
| `model.model_path` | The member's `actor.model.model_path` | Policy checkpoint for inference. `actor.model.model_type` selects the policy backend for both training and rollout. |
| `context.source`, `context.source_args` | `embodiment`, `{}` | One source factory with arguments resolved separately for each robot |
| `context.filters` | `[]` | Anchor filters, applied once at start |
| `context.sampler`, `context.sampler_args` | `task_uniform`, `{}` | How each step's groups pick their anchors |
| `group_filters` | `[]` | Keep or drop each finished group before training |
| `phases` | `[[policy, world_model, reward]]` | Which models hold the GPUs together, in turn (below) |
| `groups_per_step` | `null` | Groups per update; `null` derives it from `total_num_envs × rollout_epoch` |
| `services.<policy\|world_model\|reward>` | see `base.yaml` | All three services use `max_batch` and `max_delay_ms`. Only `world_model` and `reward` take `max_concurrency`. Each policy worker runs one batch at a time. |
| `workers` | `null` | Number of policy workers. With explicit placement it must match the length of `placement.policy` if set. |
| `placement.policy` | `null` | Rollout GPU slots for policy workers |
| `placement.world_model` | `null` | Rollout GPU slots for world model workers |
| `placement.world_model_gpus_per_engine` | 1 | Node-local replicas per WM engine |
| `placement.reward_mode`, `placement.reward_slots` | `colocate`, `null` | `dedicated` selects positions in the full reservation. Renumber the remaining rollout slots for policy and WM |
| `services.world_model.routing`, `max_in_flight` | `least_in_flight`, `null` | [Routing, branch budgets, deadlines and byte limits](serving.md) |
| `placement.timeout_seconds` | 300 | Positive timeout for reserving the Ray placement group |
| `startup_timeout_s` | 3600 | Driver deadline in seconds for starting rollout workers and their engines |
| `transition_timeout_s` | 1200 | Driver deadline in seconds for a phase transition across workers |
| `colocated` | `null` | Training and rollout share GPUs, each releasing them while the other works; `null` means true with `weight_syncer.type: cuda_ipc` |
| `save.dir`, `save.videos` | `null`, `0` | Save every step's samples (and a video of N branches per worker) under `dir` |
| `load_dir` | `null` | [Replay committed rollout steps](running.md#training-from-saved-rollouts) under this directory |
| `steps` | 1 | Steps of `rehearsal.cli.rollout` |

#### GPU placement

Policy and world model inference run in separate Ray workers. With DP1 and both placement lists
`null`, each rollout GPU hosts one of each. Set `rollout.workers` to limit the number of
these pairs. To size the two pools independently, set **both** lists. Each must be nonempty
with distinct nonnegative indices, and their union must cover every slot from 0 to the highest
index. A slot in both lists hosts both roles. The indices refer to the reserved rollout
GPUs in node and device order, independently of physical GPU IDs.

For example, run two policies on slots 0 and 2 and two world models on slots 1 and 3.
Four training ranks reuse those four GPUs.

```bash
bash train.sh --check-config actor.ranks=4 \
  rollout.colocated=true 'rollout.placement.policy=[0,2]' 'rollout.placement.world_model=[1,3]'
```

`rollout.colocated` controls sharing **between training and rollout**.

- With `true`, the number of distinct rollout slots must equal `actor.ranks`. The default
  `cuda_ipc` weight sync requires this layout. Each policy receives weights from the
  trainer on its GPU.
- With `false`, reserve `actor.ranks` GPUs first and count rollout slots from zero on the
  remaining GPUs. Set `actor.ranks` explicitly and use `weight_syncer=tensors`. With four
  trainers and the two lists above, this takes eight GPUs, with policies on reserved
  GPUs 4 and 6 and world models on 5 and 7.
- A rollout-only run has no trainer offset. Training from `rollout.load_dir` starts
  no rollout workers.

To inspect the separate eight-GPU layout, use the following overrides.

```bash
bash train.sh --check-config actor.ranks=4 \
  weight_syncer=tensors rollout.colocated=false \
  'rollout.placement.policy=[0,2]' 'rollout.placement.world_model=[1,3]'
```

Policies share all WM engines on their node. The [routing rules](architecture.md#processes-and-gpus)
also cover nodes with only one role. `rollout.phases` controls when the models run.

#### Phases

`rollout.phases` lists groups of models that occupy the GPUs at the same time, in turn. Each
of `policy`, `world_model` and `reward` appears once, and the first group, which generates,
contains `policy` and `world_model`.

- `[[policy, world_model, reward]]` (the base default): one phase. The reward model is
  resident next to the policy and the world model and scores each chunk as soon as it is
  generated.
- `[[policy, world_model], [reward]]` (toy): for GPUs that cannot hold all three.
  The policy and the world model generate while the reward model sleeps and its requests
  wait; then the reward servers wake, score every waiting request in batches, and sleep
  again. Every wake, run and sleep is a barrier across all workers.

Both give the same samples, up to how the reward servers round other batch shapes. With two
phases a branch that the reward model would have ended early (a sparse success) is cut after
scoring, so the only extra cost is the chunks generated after that point. The phase timings
are reported as `perf/rollout/<phase>/<wake|run|sleep>_time` (`generation`, `reward`).

#### Context samplers and filters

| Sampler | Behavior |
| --- | --- |
| `task_uniform` | A uniformly drawn task, then one of its anchors, with replacement. A task is an `(embodiment, task)` pair. |
| `anchor_uniform` | Draw uniformly from all anchors with replacement. Each task and robot is sampled in proportion to its anchor count. |
| `retire_full` | `task_uniform` (or `anchor_uniform`, with `sampler_args.draw`) over the anchors left: an anchor whose groups score full marks `patience` times in a row (`sampler_args.patience`, default 1) is never drawn again. When no anchor is left, the run commits a checkpoint and ends. Needs a reward plugin that reports full marks and guarantees they yield the maximum score (`RewardSpec.full_marks="maximum"`). |

A sampler's state is saved in checkpoints. Sources, samplers, anchor filters and group filters can also be your
own code, named by import path `package.module:attribute`; a filter entry may be
`{name: <path>, args: {...}}` to bind keyword arguments. An anchor filter maps the list of
anchors to a list of anchors; a group filter receives a `GroupOutcome` and returns a
`Verdict` (`rehearsal/rollout/contexts.py`). There are no built-in filters.

### `world_model` and `world_model_env`

`world_model` holds the lengths shared with the rest of the loop; `world_model_env.model`
selects and configures the backend ([world-models.md](world-models.md)).

| Key | Meaning |
| --- | --- |
| `world_model.condition_length` | Recorded frames the world model conditions on (5 for Saros, 1 for Cosmos3) |
| `world_model.target_length` | Frames generated per chunk (20, one policy chunk) |
| `world_model.num_images_in_input` | Camera views (2 for BAJIE, 4 for Unitree G1-D, 3 for the other built-in embodiments) |
| `world_model.inference_micro_batch_size` | Largest group of branches the engine denoises together; with `serving.compile`, every size up to it is compiled at startup |
| `world_model.visualization.fps` | Frame rate of saved rollout videos |
| `world_model_env.total_num_envs` | Branches per rollout epoch; with `algorithm.rollout_epoch`, the update size |
| `world_model_env.model.model_type` | `saros`, `cosmos`, `gigaworld` or an import path such as `my_pkg.wm:Backend` |
| `world_model_env.model.embodiment` | Built-in name or `package.module:attribute` for the selected backend's [robot entry](world-models.md#embodiment-contracts) |
| `world_model_env.model.image_size` | Each view's `[height, width]`, set by the embodiment; rollout videos resize recorded frames to it (`null`, the default: their own size) |
| `world_model_env.model.num_inference_steps`, `sigma_shift`, `seed` | Sampling settings |
| `world_model_env.model.serving` | Engine options: `batching_delay_ms`, `reply_timeout_s`, `release_memory` (sleep the engine outside generation so other models get its memory), `compile` (Saros, GigaWorld-1), `warmup` (Cosmos3, GigaWorld-1) |

Backend-specific keys:

| Backend | Keys |
| --- | --- |
| Saros | `init_checkpoint`, `saros_config_path` (the sidecar), `domain` (the embodiment entry in the sidecar), `image_size`, `view_metadata`, `vae_path`, `text_encoder_path`, `tokenizer_path` (the Wan 2.2 Diffusers directories under `models/wan2.2/{vae,text_encoder,tokenizer}`). RoboDojo adds `ik.*` (inverse kinematics tolerances, `on_failure: raise` or `truncate`) |
| Cosmos3 | `checkpoint_dir` (a Diffusers checkpoint with `cosmos_wm_serving.json`), `cameras` |
| GigaWorld-1 | `checkpoint_dir`, `assets_dir` (VAE, UMT5 encoder, tokenizer), `domain` (the sidecar's embodiment name or unique dataset name), `cameras`, `state_transform` |

The Cosmos3 group sets `world_model.condition_length` and
`reset_sampler.context_length` to 1 together. For GigaWorld-1, match
`offline_data.history_frames` to the checkpoint.

### `reward_model`

The built-in scoring plugins use SGLang SRT. External plugins declare their own
requirements and may score locally. Colocated managed servers use the distinct rollout
GPUs across both worker pools, grouped by `server.gpus_per_server` within each node.
Set `server.urls` to use existing servers. Protocols and scoring are described in
[rewards.md](rewards.md).

| Key | Meaning |
| --- | --- |
| `type` | `sparse` (success probability of imagined frames), `rubric` (a judgment of a reward window against its task rubric), or an external class path |
| `model.path` | The checkpoint, of any model family; its own processor and chat template render the prompts. |
| `protocol` | `robodojo_toy` for the toy, otherwise a path to the checkpoint’s [protocol YAML](rewards.md#protocol-files) |
| `inference_micro_batch_size` | Requests one server runs at once |
| `max_length` | Context length per request; the server's KV pool holds `inference_micro_batch_size × max_length` tokens |
| `server.urls` | Running servers to use instead of starting them |
| `server.gpus_per_server` | GPUs one started server spans, one pipeline stage each; must equal `server.options.engine_args.pp_size` (default 1) |
| `server.options.chunked_prefill_size` | SGLang chunked prefill size |
| `server.options.cuda_graph` | Decode with CUDA graphs (on for rubric generation, off for one-token sparse scoring) |
| `server.options.release_weights` | Also move the weights off the GPU outside scoring, not only the KV cache and CUDA graphs. Needed when the weights cannot stay next to the other models (the toy enables this). |
| `server.options.timeout_seconds` | Startup and request timeout (default 900) |
| `server.options.engine_args` | Further `sglang.launch_server` arguments, passed unchanged (default `dtype: bfloat16`, `random_seed: 42`). Give switches as `true`; arguments the launch derives itself (model path, ports, memory sizes, ...) are rejected. |

Sparse only:

| Key | Meaning |
| --- | --- |
| `success_threshold` | A frame succeeds when its success probability reaches this (default 0.5) |
| `reward` | `binary`: the chunk's 0/1 success; `probability`: the best frame's probability |

Rubric only:

| Key | Meaning |
| --- | --- |
| `rubrics_path` | The rubric file the windows name their `rubric_id`s in; it must be the file the windows file was made with |
| `soft_weight` | Weight used by protocols that assign `soft_weight` to a criterion kind. The toy uses a single rating and ignores this weight. |
| `normalize_reward` | Divide by the full-marks reward for `weighted_sum` or `normalized_mean`. Leave it `false` for the toy, which already maps the rating to [0, 1]. |
| `max_new_tokens` | Answer budget; an answer that hits it, or does not parse, makes the branch's reward invalid and training ignores the branch (`rollout/invalid_reward_fraction`) |

### `algorithm`

Choose `algorithm=ppo`, `algorithm=sequence_advantage` or `algorithm=grpo`.
Every [recipe](algorithms.md) sets independent defaults. For example,
`algorithm=ppo algorithm.group_size=4` samples four branches per start
and keeps per-chunk GAE.

| Key | Meaning |
| --- | --- |
| `advantage_fn` | Python function path. The recipes select `rehearsal.training.advantages:gae`, `rehearsal.training.advantages:sequence_advantage` or `rehearsal.training.advantages:grpo`. Use the same field for a [custom function](algorithms.md#custom-algorithm-functions). |
| `objective` | Class that builds the training objective. Defaults to `rehearsal.training.objective:PolicyGradient`. |
| `policy_loss_fn` | [Custom actor loss](algorithms.md#custom-algorithm-functions) for `PolicyGradient`. With `null` it uses a clipped surrogate. The critic loss is separate. |
| `group_size` | Branches per anchor. Defaults to 4 for GRPO and 1 for each PPO recipe. |
| `rollout_epoch` | Rollout epochs per update (see [Sizing an update](#sizing-an-update)) |
| `update_epoch` | Passes over each update's samples |
| `bootstrap` | Request a final value for each nonterminal branch. Enabled by default for `ppo`. |
| `value_chunks` | Supervise the critic on the `first` chunk of each branch or `every` valid chunk. |
| `reduction` | Give equal weight to each valid chunk (`chunk_mean`) or each branch (`branch_mean`). |
| `gamma`, `gae_lambda` | GAE discount and smoothing. The built-in GRPO and sequence estimators sum undiscounted rewards. |
| `bootstrap_on_truncation` | Let GAE use a final value at a time limit (default `false`). |
| `normalize_advantages`, `advantage_normalize_scope` | Optionally whiten the selected function's output across the update (`global`) or per task (`task`). |
| `clip_ratio_low`, `clip_ratio_high` | Ratio clipping in the built-in actor loss |
| `value_clip`, `huber_delta` | Clipped Huber loss settings for scalar critics. The built-in Qwen critic uses cross-entropy. |
| `filter_rewards`, `rewards_lower_bound`, `rewards_upper_bound` | Optionally drop groups whose mean score falls outside the inclusive bounds before computing advantages. |
| `grpo.advantage_epsilon` | The built-in GRPO function adds this to the group standard deviation. |

### `actor`

Training, rollout and evaluation share the [π0.5 defaults](../configs/model/pi0_5.yaml).
Set the chunk length and denoising steps once with `actor.model.num_action_chunks`
and `actor.model.num_steps`. OpenPI uses FP32 parameters with BF16 autocast in
all three modes.

| Key | Meaning |
| --- | --- |
| `micro_batch_size` | Maximum rows per micro-batch on one rank |
| `global_batch_size` | Target rows per optimizer step when `branches_per_step` is `null` |
| `branches_per_step` | Target whole branches per optimizer step, used to [size the update](#sizing-an-update) |
| `ranks` | Trainer ranks; `null` is one per GPU |
| `model.model_type`, `model.model_path` | `openpi` and the π0.5 checkpoint (from `paths`) |
| `model.num_action_chunks`, `model.num_steps`, `model.action_dim` | Actions per chunk (20), flow-matching steps (5), action width |
| `model.add_value_head` | Enable the OpenPI critic. Both PPO recipes default to `true` and GRPO defaults to `false`. A critic needs value targets from the advantage function. |
| `model.embodiment` | `pi05_robodojo` or the import path of an [external OpenPI configuration](#openpi) |
| `model.openpi.action_env_dim` | Action channels used to compute log-probabilities. Defaults to `model.action_dim`, the full decoded width |
| `model.openpi.noise_method` | Training uses `flow_sde` with one stochastic step per call. Evaluation uses deterministic ODE steps. |
| `model.openpi.train_expert_only` | Train only the action expert or the whole actor. `model.critic.freeze_backbone` controls the critic separately. |
| `model.openpi.cameras`, `model.openpi.image_resolution` | OpenPI image inputs mapped to camera names, and their size |
| `model.openpi_data` | Fields of the OpenPI config's data config to replace; `null` (default) keeps them |
| `model.critic.type` | OpenPI PPO defaults to `qwen_distributional`. Use `critic=custom` with an [external backend](algorithms.md#custom-critic). See [critic settings](algorithms.md#critics) for the model path, inputs and attention backend. |
| `model.critic.init_seed` | Shared initialization seed for Qwen and custom critics (default `${actor.seed}`). A full PPO checkpoint restores the saved weights. |
| `model.critic.num_bins`, `value_min`, `value_max` | Binary Value uses two bins at 0 and 1 by default. Set `actor.model.critic.num_bins=201` for 201 bins. |
| `optim.lr`, `optim.value_lr`, `model.critic.backbone_lr` | Actor (5e-6), critic head (1e-4) and Qwen critic backbone (1e-5). The head and backbone share the critic optimizer. |
| `optim.adam_beta1`, `adam_beta2`, `adam_eps`, `weight_decay` | AdamW settings |
| `optim.clip_grad` | Gradient norm limit (1.0). The actor and any enabled critic are clipped and updated separately. |
| `fsdp_config.sharding_strategy` | `no_shard` (a full replica and its optimizer state per rank) or `full_shard` (FSDP2) |
| `fsdp_config.gradient_checkpointing`, `reshard_after_forward` | Memory savings for the trainer |

### `weight_syncer`

After every update the trainer ranks hand the new weights to the rollout policies.

- `cuda_ipc` (default): each rollout worker shares its GPU with a trainer rank, which shares
  its parameters through CUDA IPC handles in buckets of `cuda_ipc.bucket_size` bytes (1 GiB).
  The first sync sends every parameter, later ones only the trainable ones.
- `tensors`: the tensors travel through Ray in buckets of `tensors.bucket_size` bytes, for
  placements where trainers and rollout workers use separate GPUs. See
  [GPU placement](#gpu-placement) for the GPU count and slot numbering.

### `cluster`

`cluster.num_nodes` is the number of Ray nodes the launcher waits for. The toy
uses one node. Use `actor.ranks` and [GPU placement](#gpu-placement) to set
the number of GPUs.

### `paths`

Every data and model path, from `configs/paths/default.yaml`. Each entry builds on
`paths.data_root` (`REHEARSAL_DATA_ROOT`, default `data`) or `paths.model_root`
(`REHEARSAL_MODEL_ROOT`, default `models`), relative to the repository root under
`train.sh`; examples refer to them as `${paths.*}`. Move a single entry with a Hydra
override of its key. See
[assets.md](assets.md). For a different layout, add `configs/paths/<name>.yaml` with the same
keys and select it with `paths=<name>`.

## Memory on 80 GB GPUs

The toy runs generation, reward scoring and training in separate phases.
Memory use depends on the checkpoints and the following settings.

| Key | Effect |
| --- | --- |
| `rollout.phases: [[policy, world_model], [reward]]` | The reward model never shares the GPU with the world model during generation |
| `reward_model.server.options.release_weights: true` | The reward model's weights leave the GPU outside scoring |
| `world_model_env.model.serving.release_memory: true` | The world model engine sleeps outside generation |
| `rollout.colocated` | Trainer and rollout worker release the GPU to each other |
| `reward_model.inference_micro_batch_size`, `reward_model.max_length` | The reward server's KV pool is their product |
| `reward_model.server.gpus_per_server` with `engine_args.pp_size` | Split a large reward model over several GPUs |
| `actor.micro_batch_size`, `actor.fsdp_config.sharding_strategy: full_shard`, `gradient_checkpointing` | Trainer memory |
| `world_model.inference_micro_batch_size` | World model batch per denoising call |

See [troubleshooting.md](troubleshooting.md#out-of-memory) for what to change when a phase
runs out of memory.
