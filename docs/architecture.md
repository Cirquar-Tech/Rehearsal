# Architecture

English | [简体中文](architecture.zh-CN.md)

This page describes how Rehearsal is put together: the three stages of a policy update and
the code behind them, how processes share the GPUs, the training loop, the model services
and their batching, where data lives, and the extension points for new components.
Installation and launching are covered in [install.md](install.md) and
[running.md](running.md); the configuration reference is [configuration.md](configuration.md).

## Three stages

Every policy update runs the same three stages.

| Stage | What happens | Code |
| --- | --- | --- |
| Rollout generation | Starts are drawn from recorded episodes. For each start, the policy predicts an action chunk, the world model predicts the next frames and states from it, and the loop repeats until the branch ends. | `rehearsal/rollout/` (`RolloutManager`, `ContextPlanner`, `RolloutWorker`, `WorldModelWorker`, `imagined_rollout`), `rehearsal/services/`, `rehearsal/world_models/` |
| Reward assignment | A frozen scorer evaluates each chunk locally or uses SGLang SRT. The built-in plugins score frame success or rubric windows. | `rehearsal/rewards/`, `RewardService` in `rehearsal/services/reward.py`, `SRTLaunchSpec` in `rehearsal/services/reward_server.py` |
| Policy optimization | Advantages are computed over the whole update, rows are split across trainer ranks, and each rank updates the policy and any enabled critic. | `rehearsal/training/` (`advantages.py`, `batch.py`, `actor.py` with `TrainActor`, `fsdp.py` with `Fsdp2Engine`, `objective.py`, `losses.py`) |

Data moves between the stages as `Sample` objects (`rehearsal/rollout/sample.py`). A sample
is one imagined branch: up to `env.train.max_imagined_chunks_per_episode` chunks, each a
`ChunkStep` holding the policy's actions, the chunk log-probability, the critic value (with
a critic), the chunk reward and the termination flags. Branches that end early have fewer
steps and need no padding at this stage. Branches from one start form a group
(`group`, `member`). The manager reads `algorithm.group_size` directly.

## Processes and GPUs

`train.sh` runs `rehearsal.cli.launch`, which checks the Ray cluster in `RAY_ADDRESS`, if
set, and runs `rehearsal.cli.train`; the training process joins that cluster or starts one of
its own. The training process is the driver: it holds the loop and the
rollout manager, and it reaches every GPU through Ray actors.

```text
driver (rehearsal.cli.train, CPU)
 ├─ training loop            rehearsal/training/loop.py
 ├─ RolloutManager           plans groups, gathers samples, runs group filters and the sampler
 └─ one Ray placement group (rehearsal/ray/deployment.py)
     ├─ TrainActor           FSDP2 rank, policy (+ optional critic), separate optimizers, checkpoints
     ├─ RolloutWorker        rollout policy, branch state and reward scorer
     └─ WorldModelWorker     frozen world model, optional Diffusion engine
```

Ray reserves a `PACK` placement group. Rehearsal sorts the GPU bundles by node and device.
By default, one trainer rank and two independent inference actors share each GPU.
[GPU placement](configuration.md#gpu-placement) controls how many workers run in each pool
and which GPUs they share.

On the toy's eight shared GPUs, generation uses eight policy actors and
eight independent world-model actors. All eight trainer ranks reuse those
devices during optimization.
Only the rollout policy receives updated weights.

### Inference service ownership

The manager reads each plugin's service requirements. A local reward or
world model needs no SGLang process. External `reward_model.server.urls`
receive inference traffic only. For managed services, startup runs in order.

1. Dedicated RM controllers stay resident on reserved devices. For colocated RM,
   `ServingPlan.for_srt` groups distinct physical GPUs per node and chooses
   one host per reward server from either actor pool. Each host starts SRT,
   waits for readiness, then releases memory according to the recipe.
2. Each world-model actor builds its local model or starts a Diffusion
   engine and gives the model its inference handle.
3. Policy actors load the policy and bind their scorers to the assigned URLs.
   Local scorers receive an empty tuple.

Both runtimes use `rehearsal.serving.sglang.launcher.launch(spec)`. The host
opens resources, verifies health and applies the initial memory policy before
publishing an endpoint. Cleanup runs in reverse acquisition order on failure
and shutdown. The host alone controls the engine's memory. SRT exposes HTTP
and Diffusion uses a local scheduler client. Neither path relays samples
through the launcher.

`Layout.routes` gives each policy access to all WM engines on its node. A
policy without local engines can use the whole pool. Each remaining engine
on a WM-only node joins the shortest route. To keep traffic local, place
both roles on each rollout node.

`RolloutManager` runs one [WM scheduler](serving.md#wm-controls) on a separate
event loop in the driver. Policies sharing a logical engine share its budget
even across nodes. A multi-GPU engine has one ID. The manager opens admission
after wakeup and drains reservations before offloading. Replay skips this service.

### Taking turns on a GPU

Trainers offload their state only when sharing GPUs with live rollout workers.
They stay on the GPU with separate pools and during saved rollout replay.

| Component | Asleep | Awake |
| --- | --- | --- |
| Trainer rank | Parameters, gradients and AdamW state on the CPU (pinned buffers with `no_shard`) | Back on the GPU for training and weight sync |
| Rollout policy | Moved to the CPU | On the GPU for generation and evaluation |
| World model | Diffusion releases memory when `serving.release_memory` is set. Local models can implement `offload`. | The worker wakes the engine and calls `reload`. |
| Colocated SRT server | Releases KV cache and CUDA graphs, plus weights if `reward_model.server.options.release_weights` is true | The host restores memory. |

Within the rollout, `rollout.phases` decides which models run at the same time. With
`[[policy, world_model, reward]]` (the default) all three are awake together and every
chunk is scored as it is generated. With `[[policy, world_model], [reward]]` (the toy) generation runs first; chunk requests to the reward model wait, and
the reward model scores them all in its own phase once the policy and the world model have
gone to sleep. Each phase is a barrier across all workers. Both plans give the same samples:
no frame depends on its own chunk's reward, and a branch that a deferred reward ends is cut
at that chunk when the scores arrive (`settle_sample` in `rehearsal/rollout/imagined.py`).

Ray control calls use `rollout.startup_timeout_s` during setup and
`rollout.transition_timeout_s` during phase changes. The manager waits for
confirmation from the affected pools. A failed transition stops the step
before the next phase can reuse those GPUs.

### Weight sync

After every update the new weights reach the rollout policies
(`rehearsal/training/weight_sync.py`). The driver runs one round per bucket of parameters:
every trainer rank gathers the bucket's full parameters (an FSDP collective) and packs them
into one contiguous buffer per dtype, and every rollout worker copies the bucket into its
policy.

- `weight_syncer.type: cuda_ipc` (the default) passes CUDA IPC handles: each rollout worker
  opens the bucket packed on its own GPU, so the weights never leave the device. The bucket
  size is `weight_syncer.cuda_ipc.bucket_size` (1 GiB by default), which the trainer holds
  as extra GPU memory while syncing.
- `weight_syncer.type: tensors` (`weight_syncer=tensors`): rank 0 packs on the CPU and the
  buffers reach every worker through the Ray object store. This also covers separate GPU
  pools for training and rollout (`rollout.colocated=false`).

The first sync of a run sends every parameter. Later syncs send only trainable parameters,
since frozen ones never change. Buffers are never synced.

## The training loop

`rehearsal/training/loop.py` is a synchronous on-policy loop. One step is one policy update,
and each phase is one line of `train()`:

| Phase | What it does |
| --- | --- |
| rollout | `RolloutManager.generate(step)` plans the step's groups, runs every phase of `rollout.phases` on all workers, applies the group filters and lets the sampler observe the outcomes |
| plan | Advantages over the whole update (`compute_advantages`), then each trainer rank's rows and its `[step][micro-batch]` schedule (`rank_plans`) |
| publish | Each rollout worker hands every trainer rank a handle to the policy inputs of that rank's rows |
| train | Every trainer rank fetches its rows, stacks its micro-batches and runs the update |
| sync | The new weights reach the rollout policies |
| evaluate | A simulator evaluation of the new policy, when `runner.imagined_eval_interval` says so ([simulator-evaluation.md](simulator-evaluation.md)) |
| save | A committed checkpoint every `runner.save_interval` updates and after the last |
| report | The step's metrics go to `metrics.jsonl` and the logger backends |

The loop holds no models; it drives trainer ranks and rollout workers through worker pools
(`rehearsal/ray/pool.py`). The rollout source can be the `RolloutManager` or
`SavedRollouts`, which replays rollouts saved by an earlier run (`rollout.load_dir`).

A checkpoint (`rehearsal/training/checkpoint.py`) is written as
`global_step_<N>.incomplete` and renamed when complete. It holds the trainer's sharded
state (DCP), the full policy weights (`actor/model_state_dict/full_weights.pt`), the
sampler's state and, with simulator evaluation, the evaluation settings. A
run resumes from `runner.resume_dir`. When the sampler runs out of starts
(`ContextsExhausted`), the loop commits a checkpoint and ends the run.

## Rollout generation

### Starts, groups and plans

At startup the context source lists every anchor (an `AnchorRef`: a stable key, the task
and what the data knows about the start), anchor filters narrow the list, and the sampler
is built over it. Each step:

1. the sampler draws `rollout.groups_per_step` starts (by default
   `algorithm.rollout_epoch × world_model_env.total_num_envs` branches divided by the group
   size), as `Draw` objects;
2. the `ContextPlanner` turns each draw into a `GroupPlan` with a run-unique group id and
   one seed per member;
3. the manager hands each rollout worker a contiguous share of whole groups;
4. after the rollout, each group's outcome (`GroupOutcome`: scores, per-chunk rewards, how
   each branch ended, the reward model's per-chunk outputs) goes through the group filters,
   and the sampler observes all outcomes before the next step.

A group plan is a few hundred bytes. Each policy worker builds its own context source and reads
the recorded frames of its groups locally.

### The rollout function

Each policy worker runs the rollout function for its groups on one asyncio event loop. The default
is `imagined_rollout` (`rehearsal/rollout/imagined.py`): every group builds its starting
context once, and every branch runs as its own coroutine:

1. the policy service samples a chunk from the branch's last observation (states mapped
   into the policy's space by `Embodiment.policy_states`);
2. the world-model service predicts the chunk's frames and states and the branch's next
   context;
3. the reward service takes the chunk's request; while the reward model is awake the branch
   waits for its score, otherwise it continues on the world model's own end flags and the
   time limit;
4. the branch stops when the episode ends or its chunk budget runs out.
   With `algorithm.bootstrap=true`, a branch that has not terminated requests
   the critic's value for its final observation. This is the default in the
   `ppo` recipe. Standalone rollout uses the same setting.

The context carries the number of chunks the branch has stepped (`ROLLOUT_CHUNK_INDEX`),
which seeds the world model's noise, so a branch's frames do not depend on which other
branches share its batch.

## Services and batching

The rollout function calls three services (`rehearsal/services/`), one branch at a time.
Each service batches the requests that wait at the same moment with an `AsyncBatcher`: a
batch leaves when it is full or when its oldest request has waited long enough, and while
all slots are busy, requests keep accumulating so the next free slot takes the largest
batch. Each service runs blocking model calls on executor threads, leaving
the rollout event loop free to schedule other branches. The built-in reward
scorer submits a micro-batch from its executor thread to the SRT client's
event loop, which runs the individual HTTP requests concurrently.

| Service | Class | Batches into |
| --- | --- | --- |
| Policy | `LocalPolicyService` | Separate `predict_action_batch` and `predict_value_batch` calls on the same device, grouped by operation, embodiment and observation shape |
| World model | `LocalWorldModelService` | `BaseWorldModel.rollout` calls. Built-in Diffusion engines can group requests up to `world_model.inference_micro_batch_size` branches per denoising call. |
| Reward | `RewardService` | `request_metadata` on arrival, followed by `score`. Built-in clients send micro-batches of up to `reward_model.inference_micro_batch_size` requests. |

Batching is set per service under `rollout.services` (defaults from `configs/base.yaml`):

| Key | Policy | World model | Reward | Meaning |
| --- | --- | --- | --- | --- |
| `max_batch` | 32 | 8 | 16 | Largest batch |
| `max_delay_ms` | 5 | 10 | 10 | Longest a request waits for its batch to fill |
| `max_concurrency` | — | 2 | 1 | Batches that may run at once |

Each policy worker runs one batch at a time for both action and value requests.
The world model and reward services can process batches concurrently.

## Data flow

Policies own branch state and pending reward windows. `WorldModelClient.step`
coalesces compatible branches, omits pending rubric frames and sends CPU
actions and context directly to a WM host. `LocalWorldModelService` combines
calls from multiple policies. A policy reconstructs each `WorldModelStep`
using the returned branch ID. `rollout.services.world_model.max_in_flight`
bounds outstanding branches independently of service batching.

| Data | From | To | How |
| --- | --- | --- | --- |
| Group plans | Driver | Rollout workers | Ray call (anchor keys, seeds) |
| WM reservations, cancellations, claims and completions | Policy and WM workers | Driver scheduler | HTTP with JSON metadata |
| Recorded frames of a start | Shared file system | The worker that runs the group | Read by the worker's context source |
| Context and actions | Policy worker | World model worker | Binary HTTP batch |
| Generated observations, next context and end flags | World model worker | Policy worker | Binary HTTP reply with indexed history |
| Images for scoring | Policy worker | SGLang SRT reward server | HTTP, images as PNG data URLs |
| Samples without policy inputs | Rollout workers | Driver | Actions, rewards, log-probabilities, values, end flags and metadata |
| Policy inputs of each row | Rollout worker | Trainer rank | Ray object store (`hold` / `fetch` in `rehearsal/ray/pool.py`), shared memory on the same node |
| Updated weights | Trainer rank | Rollout policy | CUDA IPC on a shared GPU or tensors through Ray |

The driver plans all epochs of an update in `rehearsal/training/dp_schedule.py`.
It assigns each branch once by chunk count to balance rows across ranks at
each step. Between epochs it shuffles equal-length branches within each rank
and reorders steps with the same [global branch count](configuration.md#sizing-an-update).

Whenever training and rollout share GPUs, the driver prefers the trainer
on the policy worker's GPU (the home rank), then other trainers on the same
node. Only these layouts report `perf/train/rows_off_home`, the number of
rows assigned away from their home rank.

Each epoch uses each retained branch once, on one rank in one optimizer step.
Its chunks can span several micro-batches. Every rank runs the same number of
nonempty micro-batches in a step. If the driver finds no valid schedule,
it stops before transferring inputs. All epochs share the final rank assignment,
so each worker publishes the preprocessed inputs, sampled denoising chains and
optional critic inputs only once per update.

### Saved rollouts

With `rollout.save.dir` set, policy workers write `samples.json` and
`samples.safetensors` to their rank directories in a shared staging directory.
After scoring and group review, the manager checks the files, writes
`groups.json` and a manifest (`_COMMITTED.json`), then renames the directory
to publish the whole step. The manifest lists each rank, including empty
ranks, and its group and sample counts.

[Training replay](running.md#training-from-saved-rollouts) checks each rank's
files and sample count against the manifest. It looks up each sample's
`group_id` in `groups.json` and applies the recorded filter decision.
Saved worker IDs help reproduce the initial assignment. To inspect raw
samples, including older saves without a manifest, use `load_step` or
`load_step_by_worker` in `rehearsal/rollout/storage.py`.

## Several embodiments in one run

Every run trains one policy. The entry point calls `resolve_config(raw_cfg)`
from `rehearsal.embodiment_config` to resolve [run and member settings](configuration.md#run-and-embodiment-settings).
`EmbodimentConfigs(cfg)` combines the resolved run settings with those of each named robot.
A single robot uses one backend instance per role. With several robots,
every rollout worker and trainer rank can handle branches from all of them.

- **Starts.** `MultiEmbodimentContextSource` combines the individual sources in
  name order. Anchor keys start with `<name>/`, and task IDs distinguish
  `(embodiment, task)` pairs. Anchors, contexts (`EMBODIMENT` in their metadata),
  samples, saved rollouts and `groups.json` carry the name even with one robot.
  `anchor_uniform` samples uniformly over all the anchors.
- **Rollout.** Each branch uses `env.for_context(context)` to select its robot's
  chunk budget, episode limit and state transform. The policy sees each observation's embodiment
  (`embodiments`). The worker routes each batch to that embodiment's model
  and scorer (`rehearsal/rollout/embodiment_models.py`). Compatible Saros, Cosmos3 or GigaWorld-1 adapters share
  a single engine within their worker. SRT scorers share compatible servers.
  The batch keys keep different embodiments in separate batches.
- **Policy.** `Pi05Policy` reads each robot's transforms and normalization
  statistics from its configuration and shared checkpoint. Each stored row has
  a robot index, always zero for a single robot. Stored rows include
  all cameras, states padded to the model width with their original widths,
  and actions padded to the largest decoded width across the run. The training
  forward groups rows by robot, applies its transforms and restores row order.
  Each row's log-probability uses its robot's first `openpi.action_env_dim`
  channels. The Qwen critic pads states to the widest and reads each row's
  own views. Its prompt names no robot.
- **Data flow.** A group plan names its anchor, whose key starts with its embodiment; the
  worker builds the context from that embodiment's dataset and tags it. Every chunk then
  passes one-embodiment batches: the policy with the embodiment's transforms, the world
  model with its adapter, the scorer with its own protocol. Samples reach the driver with their embodiment; advantages and the update
  plan cover all rows at once, and each trainer rank fetches rows of every embodiment in
  the one padded layout, which the training forward regroups.
- **Training.** Normalization stays run-wide; grouping by task (per-task advantage whitening,
  `task_uniform`) is by `(embodiment, task)`, since task ids tell embodiments apart. Rollout
  and training metrics also get each embodiment's copy: `rollout/<embodiment>/...` (branches,
  chunks, groups, scores, ends) and `train/<embodiment>/...` (branches, rows, and the
  diagnostics computed over the embodiment's rows). Custom policy loss
  scalars are reported for the whole run.

## Extension points

The config selects components by registered name or import path
`package.module:attribute` ([resolver](../rehearsal/registry.py)).
Lazy loading keeps each backend's dependencies separate.

| Component | Implement | Register | Selected by |
| --- | --- | --- | --- |
| World model | `WorldModelBackend` and `BaseWorldModel` in `rehearsal/core/world_model.py` | Built-in short name or import path | `world_model_env.model.model_type` |
| Policy | `PolicyBackend` and `BasePolicy` (`rehearsal/core/policy.py`) | `_LOADERS` in `rehearsal/policies/__init__.py`, or an import path | `actor.model.model_type` |
| [Embodiment](embodiments.md#adding-an-embodiment) | `Embodiment` subclass | Built-in short name or external class | `env.train.env_type` with optional `env.train.embodiment_path` |
| OpenPI configuration | `OpenPIConfig` instance | Built-in short name or import path | `actor.model.embodiment` |
| [World model entry](world-models.md#embodiment-contracts) | `SarosEmbodiment`, `CosmosEmbodiment` or `GigaWorldEmbodiment` instance | Built-in short name or import path | `world_model_env.model.embodiment` |
| Reward model | `RewardBackend` and `BaseRewardModel` in `rehearsal/core/reward.py` | Built-in short name or import path | `reward_model.type` |
| Algorithm defaults | Hydra config | `configs/algorithm/` | `algorithm` |
| Training objective | Class with `settings(algorithm, *, critic)` | Import path | `algorithm.objective` |
| Advantage function | `(cfg, rollout_data)` | Import path | `algorithm.advantage_fn` |
| Policy loss | `(cfg, batch, outputs, reduce) -> (loss, metrics)` | Import path | `algorithm.policy_loss_fn` |
| Context source | `ContextSource` (`rehearsal/rollout/contexts.py`) | `CONTEXT_SOURCES`, or an import path | `rollout.context.source`, `source_args` |
| Context sampler | `ContextSampler` (`rehearsal/rollout/contexts.py`) | `CONTEXT_SAMPLERS` (`task_uniform`, `anchor_uniform`, `retire_full`), or an import path | `rollout.context.sampler`, `sampler_args` |
| Anchor filter | `(anchors) -> anchors` | Import path | `rollout.context.filters` |
| Group filter | `(GroupOutcome) -> Verdict` | Import path | `rollout.group_filters` |
| Rollout function | `async (env: RolloutEnv, plans) -> list[list[Sample]]` | `ROLLOUT_FUNCTIONS` in `rehearsal/rollout/worker.py`, or an import path | `rollout.function` |

During startup, `rehearsal/offline_config.py` checks chunk length, action
space and cameras against `WorldModelSpec` and `PolicySpec`. It compares
`RewardSpec` with state predictions and the sampler's full-marks requirements.

### World model

Select one built-in backend or set `wm=custom` and
`world_model_env.model.model_type=my_pkg.wm:Backend`. The backend validates
the recipe, declares its `WorldModelSpec` and builds a frozen model. Its
`rollout(request)` receives branch contexts, converted actions and history.
It returns `WorldModelEnvOutput` with generated observations, next contexts,
and optional rewards and end flags.

By default the model runs in its independent worker. For managed Diffusion,
return a `DiffusionSpec` from `serving_spec(model_cfg)`. The worker passes
an inference-only `DiffusionClient` as `engine` to `build` and owns cleanup. A multi-embodiment backend also
implements `validate_embodiments` and `build_embodiments`, with an optional
shared engine declared by `embodiments_serving_spec`. See
[world-models.md](world-models.md).

### Policy

A policy backend builds the policy, validates `actor.model` and reports its `PolicySpec`.
It selects the units to shard (`shard_units`) and runs the training forward on stored
rows (`forward_rows`, returning `RowOutputs`). The policy itself implements
`predict_action_batch` (actions, log-probabilities, optional values and stored inputs)
and `forward`. Setting `algorithm.bootstrap=true` requires `predict_value_batch` to
return one FP32 value per observation, shape `[B]`.

`rehearsal.embodiment_config.policy_model_cfg` passes each robot's model settings
to `PolicyBackend.model_config`. For rollout and standalone evaluation, it first
applies the inference checkpoint path to each robot. The backend controls precision
in `build(model_cfg)` and can expose its own precision settings under `actor.model`.
A backend serving several robots also implements `validate_embodiments`.

OpenPI's [Pi05Policy](../rehearsal/policies/openpi/policy.py) handles actions.
With `actor.model.add_value_head=true`, [ActorCritic](../rehearsal/policies/openpi/actor_critic.py) pairs it
with an [independent critic](algorithms.md#custom-critic), by default Qwen.
The critic can request the normalized state from the CPU observation transforms. Each network has its own parameters, recorded inputs and
gradients. A final value request skips the actor's vision encoder and action
denoising. It adds no training row. Both models share a worker, one FSDP root
and a weight version.

The default GRPO recipe and standalone evaluation build only the actor. A backend can override
`build_for_evaluation(model_cfg)` for that purpose. OpenPI checkpoints keep the actor's
native parameter names. Qwen weights keep the `qwen_critic.` prefix and
external critics use `critic.`.
Checkpoints trained with the removed MLP critic cannot resume PPO training.

`PolicyBackend.optimizer_group(name)` assigns each trainable parameter to a
group. Override `optimizer_groups(model_cfg, optim, *, with_critic)` to map
additional group names to an optimizer role and learning rate `(role, lr)`.
The default declares `policy` for the actor and, when enabled, `critic` for
the critic. OpenPI assigns `critic.backbone.*` to `critic_backbone`. The engine builds one
optimizer per role using only groups with trainable parameters. The Qwen
head and backbone share an optimizer and gradient norm, with separate
learning rates. Freezing the backbone leaves only the head in that optimizer.

`validate_critic(cfg)` does nothing by default. OpenPI delegates critic checks to the selected
backend during training and offline rollout setup. Standalone simulator
evaluation skips these training checks.

### Embodiment

An embodiment declares its cameras, its policy action width and space, the action spaces it
converts policy actions into (`action_spaces`, `action_converter`), how native states map
to policy states (`policy_states`), and how to read its recorded episodes
(`build_context_dataset`). It also provides the per-world-model contracts and, optionally, a
rubric reward model and a simulator. See [embodiments.md](embodiments.md).

### Reward model

Use `reward_model=custom` with `reward_model.type=my_pkg.reward:Backend`.
The backend validates the recipe in `normalize`, declares capabilities and
optional SRT requirements in `spec`, and builds a scorer in `build`.
See the [custom reward example](rewards.md#custom-reward-plugins).

### Algorithm

A [recipe](../configs/algorithm/) sets defaults for sampling, bootstrap,
value supervision and loss reduction. Training uses `PolicySpec.has_value_head`
to configure optimizer groups and the objective. The driver loads the
`algorithm.objective` class and calls `settings(algorithm, critic=...)`.
Each rank calls `build()` on the resulting settings.

The driver calls [`algorithm.advantage_fn`](algorithms.md#custom-algorithm-functions)
after filtering and before whitening and partitioning rows. Optional `extra`
tensors follow the same row indices into each micro-batch. The default
`PolicyGradient` objective runs the selected actor loss after the forward
pass and adds the critic loss when enabled. Standalone rollout collects
samples without loading training formulas.

### Starts and samplers

A `ContextSource` lists anchors deterministically (the manager and every worker must get
the same list), exposes JSON-serializable settings via `identity()`, and builds an anchor's
`WorldModelContext`. For each robot, Rehearsal calls
`factory(member_cfg, **source_args)` with that robot's `rollout.context.source_args`.
The whole run shares the source factory, sampler and filters. The default `embodiment` factory wraps
the robot's dataset. Custom factories return local anchors and contexts.
Rehearsal prefixes the anchor keys and sets `anchor.embodiment` and
`context.metadata[EMBODIMENT]` when it combines the sources.

A `ContextSampler` draws exactly `num_groups` starts per call from `(seed, step, state)`
alone, independent of the number of workers; `observe` sees every group of the step,
dropped ones included, before the next draw; everything it learns lives in `state_dict`,
which is saved with the checkpoint and checked against the ordered anchor keys on resume.
A sampler with `needs_full_marks = True` (such as `retire_full`) needs a
reward model that reports full marks and guarantees they yield the maximum
score. It can also sample a single branch per start.

Built-in samplers (`rehearsal/rollout/samplers.py`):

| Name | Draws | State |
| --- | --- | --- |
| `task_uniform` | A uniform task, then a uniform anchor of that task, with replacement | None |
| `anchor_uniform` | A uniform anchor of all, with replacement: each task (and embodiment) as often as it has anchors | None |
| `retire_full` | As `task_uniform` (or `anchor_uniform`, `sampler_args.draw`), over the anchors not yet retired; an anchor whose groups score full marks `patience` times in a row (`sampler_args.patience`, default 1) is retired for the rest of the run | Retired anchors and streaks |

Filters take a registered name, an import path, or `{name: ..., args: {...}}` to bind
keyword arguments. There are no built-in filters.

### Rollout function

`rollout.function` receives the worker's `RolloutEnv` and group plans. Return one
list of samples per plan, in order.

Use `robot = env.for_context(context)` in each branch. The returned
`EmbodimentRollout` provides `robot.options.max_chunks`, `robot.options.max_episode_steps`
and `robot.options.video_view_size`. Call `env.policy_observation(observation, context)`
to apply the robot's optional `robot.policy_states` transform.

Use `await env.build(plan)` to get the branch context. Preserve its
`EMBODIMENT` metadata when replacing a context inside a rollout.
