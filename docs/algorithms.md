# Algorithms

English | [简体中文](algorithms.zh-CN.md)

Choose a [recipe](../configs/algorithm/) to set defaults. Override any field
independently or point `algorithm.advantage_fn` at [one Python function](#custom-algorithm-functions).

| Recipe | Advantage function | Branches per start | Critic targets | Bootstrap | Step average |
| --- | --- | --- | --- | --- | --- |
| `algorithm=ppo` | `rehearsal.training.advantages:gae` | 1 | Every chunk | Yes | `chunk_mean` |
| `algorithm=sequence_advantage` | `rehearsal.training.advantages:sequence_advantage` | 1 | First chunk | No | `chunk_mean` |
| `algorithm=grpo` | `rehearsal.training.advantages:grpo` | 4 | No critic | No | `branch_mean` |

For instance, `algorithm=ppo algorithm.group_size=4 algorithm.reduction=branch_mean`
keeps the critic and GAE, samples four branches per start and gives each
branch equal weight. See [configuration](configuration.md#algorithm) for
all keys and [migration](#migrating-existing-recipes) for older recipes.

## What every algorithm shares

### Samples per update

An update rolls out `algorithm.rollout_epoch × world_model_env.total_num_envs` branches, in
groups of `algorithm.group_size` branches from one start (or `rollout.groups_per_step`
groups when set). The count does not depend on the number of GPUs. Each branch has up to `env.train.max_imagined_chunks_per_episode`
chunks (2 in the toy), and each valid chunk is one training row.

### Advantages

The driver computes advantages once per update, before splitting rows across
ranks. Changing the rank assignment leaves these statistics unchanged.

1. Drop branches with an invalid reward-model verdict.
2. If `algorithm.filter_rewards=true`, keep groups whose remaining branches
   have a mean score in `[rewards_lower_bound, rewards_upper_bound]`.
3. Call `algorithm.advantage_fn` to compute per-chunk advantages and, with
   a critic, returns. A custom function can use even the last surviving
   member of a group. The built-in GRPO function drops singleton groups
   because it computes a sample standard deviation.
4. With `algorithm.normalize_advantages`, advantages are whitened over all valid chunks, or
   per task with `algorithm.advantage_normalize_scope: task`. If the update or task has
   only one valid chunk, centering gives it zero advantage. Whitening leaves the
   critic's returns and loss weights unchanged.

A branch's score is the undiscounted sum of its chunk rewards.

### Optimization

Each update uses the log-probabilities recorded during rollout. The first
optimizer step also reports its ratio statistics as `train/rollout_*` to
measure the mismatch between rollout and training forwards.

`algorithm.reduction` sets the weights for the whole optimizer step, across
all ranks and micro-batches. `chunk_mean` gives every valid chunk equal
weight. `branch_mean` averages within each branch, then over branches.
The policy and value losses each count only the chunks they supervise.
With `value_chunks=first`, each branch contributes one value target with
equal weight, regardless of length. All chunks of a branch train in the
same step on the same rank.

A policy with `PolicySpec.has_value_head=true` uses a second AdamW optimizer
for the critic. OpenPI sets this flag from `actor.model.add_value_head`.
Each micro-batch has one backward pass. After gradients accumulate and
synchronize, each optimizer clips its own gradient norm to `actor.optim.clip_grad`
and updates its parameters. The critic head and backbone share one norm and
one optimizer with separate learning rates.

| Key | Default | Meaning |
| --- | --- | --- |
| `algorithm.update_epoch` | 4 | Passes over an update's rows |
| `actor.global_batch_size` | 4096 | Target rows per step for [sizing an update](configuration.md#sizing-an-update) when `branches_per_step` is unset |
| `actor.branches_per_step` | `null` | Set this to calculate the step count from the number of retained branches, independent of their lengths |
| `actor.micro_batch_size` | 64 | Maximum rows per micro-batch on one rank. Every rank runs the same number of nonempty micro-batches per step |
| `actor.seed` | `${seed}` | Trainer seed, used to shuffle equal-length branches on each rank and steps with equal branch counts. Critic presets also use this seed for initialization by default. |
| `actor.fsdp_config.sharding_strategy` | `no_shard` | `no_shard`: a full model and AdamW state per rank, gradients averaged once per step; `full_shard`: FSDP2, less memory, collectives per unit and micro-batch |
| `actor.fsdp_config.gradient_checkpointing` | `true` | Recompute activations in the backward |
| `actor.optim.lr` | 5e-6 | Policy learning rate |
| `actor.optim.value_lr` | 1e-4 | Critic head learning rate |
| `actor.model.critic.backbone_lr` | 1e-5 | Qwen critic backbone learning rate |
| `actor.optim.adam_beta1`, `adam_beta2`, `adam_eps`, `weight_decay` | 0.9, 0.95, 1e-8, 0.01 | AdamW settings |
| `actor.optim.clip_grad` | 1.0 | Gradient norm limit applied separately to actor and critic |

OpenPI trains FP32 parameters under bf16 autocast. With
`actor.model.openpi.train_expert_only: true` (the default), only the actor's
action expert trains. Set it to `false` to train the full actor. Use
`actor.model.critic.freeze_backbone` to control Qwen separately.

## PPO + GAE

`algorithm=ppo` defaults to one branch per start and computes GAE per chunk. A terminal branch has no bootstrap value. For a
nonterminal branch, the critic scores the last observation without running
the actor's denoising steps. GAE uses that value when the chunk budget runs
out. For a truncation, `bootstrap_on_truncation` determines whether GAE uses
the value. The discount applies once per chunk.

| Key | Default | Meaning |
| --- | --- | --- |
| `algorithm.gamma` | 0.99 | Discount between chunks |
| `algorithm.gae_lambda` | 0.95 | GAE smoothing |
| `algorithm.bootstrap_on_truncation` | `false` | Bootstrap through truncations |
| `algorithm.normalize_advantages` | `true` | Whiten advantages |
| `algorithm.advantage_normalize_scope` | `global` | `global` or `task` |
| `algorithm.clip_ratio_low`, `clip_ratio_high` | 0.2, 0.2 | PPO clipping of the chunk ratio |
| `algorithm.value_clip`, `huber_delta` | 0.2, 10.0 | Clipped Huber loss for custom backends returning scalar values only. The built-in Qwen critic ignores both settings. |
| `algorithm.filter_rewards`, `rewards_lower_bound`, `rewards_upper_bound` | `false`, 0.0, 1.0 | Group filter by mean score |

GAE needs the recorded critic values. For a branch that needs a final
value, enable `algorithm.bootstrap=true` when generating samples. Replay
uses those recorded values.

The update reports `rollout/advantage/return_mean`, `value_mean` and
`advantage_mean` with their corresponding `_std` over valid chunks, before
whitening. `bootstrap_value_mean` covers branches that bootstrap. Training
reports `train/value_loss`, `value_mean`, `value_target_mean` and
`value_explained_variance`.

## PPO with sequence-level advantages

Select `algorithm=sequence_advantage` to train a critic on each branch's
initial observation without requesting a final value.

The sequence score is the undiscounted sum of rewards across valid chunks in a branch.
With rubric rewards, the branch spans one window and receives a single score.
The critic predicts the expected sequence reward `V(O0)` from the initial observation.
Every valid chunk shares the same advantage, the sequence score minus `V(O0)`.
With `normalize_advantages` enabled, Rehearsal whitens advantages across the update
by default or per task with `algorithm.advantage_normalize_scope=task`.
By default, only the first chunk has a value target. With
`algorithm.value_chunks=every` the sequence score supervises each valid chunk.

The Qwen critic's default value range is [0, 1]. To match this range, use
`reward_model.normalize_reward: true` when the [rubric](rewards.md) supports it.
Set `actor.model.critic.subtask: true` to include the subtask and goal in the critic input.

Metrics include `rollout/advantage/sequence_reward_mean`,
`rollout/advantage/initial_value_mean` and `rollout/advantage/initial_value_abs_error`.

## GRPO

`algorithm=grpo` defaults to four branches per start and no critic. The
built-in function subtracts the group's mean score from each score, then
divides by the sample standard deviation plus `algorithm.grpo.advantage_epsilon`
(default `1e-6`). Every valid chunk of a branch shares that advantage. The
default objective uses the same clipped surrogate as PPO and averages per branch.

The estimator needs at least two valid members in a group. It drops smaller
groups and reports `rollout/filter/invalid_reward_groups`. If no group
qualifies, the update fails. For single-branch experiments, select a
[function](#custom-algorithm-functions) that defines the single-member case.

The built-in score is undiscounted, so changing `gamma` alone has no effect.
`normalize_advantages=true` adds another whitening pass over the update or
per task. This is off by default. Group members share [world model noise](world-models.md#one-chunk)
for a chunk index and sample their own actions.

Metrics include `rollout/advantage/group_reward_mean`, `group_reward_std`,
`group_reward_range` and `zero_variance_group_fraction`.

## Policy sampling

Both PPO variants and GRPO train on the log-probability of the sampled action chunk.
OpenPI π0.5 (`Pi05Policy`) denoises a chunk in `actor.model.num_steps` flow steps.
Training uses `actor.model.openpi.noise_method: flow_sde`. Each call draws one
stochastic step with noise level `actor.model.openpi.noise_level`. Its Gaussian
log-density gives the chunk's log-probability. With `ignore_last: true`, the last
step is excluded from the draw. Evaluation uses deterministic ODE steps throughout.

### Action sampling seeds

- **Training** uses `actor.seed` on every data-parallel rank. The critic groups
  set `actor.model.critic.init_seed` to `${actor.seed}` for both built-in
  and custom critics.
- **OpenPI inference** starts a private stream on each worker from
  `seed + policy_rank`. Only training action requests advance it. Building
  a critic, computing bootstrap values and running simulator evaluation
  leave it untouched. The stream restarts when the engine is rebuilt.
- **Rollout** uses `world_model.seed` to plan starting contexts and group
  members. Both `actor.seed` and `world_model.seed` default to the root
  `seed`. With `rollout.use_sampling_seed=true`, each member's seed and
  chunk index determine its action noise. A custom policy receives
  `sampling_seeds` as a keyword on `predict_action_batch` only when enabled,
  in row order. Seeds stay out of observations and replay inputs.

OpenPI draws one SDE step per batch. With request seeds enabled, it derives
that step from the sorted seeds, so reordering the same batch or moving it
to another rank preserves the random inputs. Changing batch membership can
change the step. A checkpoint restores model weights but cannot reproduce
the previous engine stream. The world model still uses
`world_model_env.model.seed + chunk_index` for shared group noise. Simulator
evaluation keeps its per-episode random stream.

## Critics

Both PPO variants default to an OpenPI actor and an independent Qwen3.5-0.8B critic
(`actor.model.critic.type=qwen_distributional`). Each has its own backbone
and parameters. They run on the same policy worker and share state
normalization. Rehearsal synchronizes and checkpoints both models together.
Sharding and offloading, when enabled, apply to both. Resume with the same
model layout and bin count. The default GRPO recipe builds only the actor.

The Qwen critic defaults to **Binary Value**. With bins at 0 and 1, the
expected value is the probability of the positive class,
`V = softmax([z0, z1])[1] = sigmoid(z1 - z0)`. The loss is binary cross-entropy
with the return clipped to [0, 1]. PPO uses the continuous value directly.

With an undiscounted binary outcome as the target, the value estimates the
probability of success. The toy rubric also gives partial credit (0.5), and
GAE can produce targets above 1 when it bootstraps. In these cases the critic
estimates the mean of the clipped targets. Use `actor.model.critic.num_bins=201`
for a finer distribution over the same range.

The critic reads the camera views in `critic.views` and the task instruction.
It can also read the window's subtask. When `use_proprioception` is enabled,
the critic appends the first `state_dim` normalized state values to its last
valid token's features. An FP32 linear head emits `num_bins` logits.
The value is `V = Σ softmax(logits) · z`, where
`z = linspace(value_min, value_max, num_bins)`. Training uses cross-entropy
against a two-hot target on the two bins adjacent to each return.
Out-of-range returns map to the nearest endpoint.
`train/value_target_clip_fraction` reports their fraction.

The following keys live under `actor.model.critic`.

| Key | Default ([PPO](../configs/algorithm/ppo.yaml) and [Qwen](../configs/critic/qwen_distributional.yaml)) | Meaning |
| --- | --- | --- |
| `model_path` | `${paths.critic}` | Local multimodal Qwen3.5 checkpoint with its processor; nothing is downloaded |
| `init_seed` | `${actor.seed}` | Shared initialization seed for critics on trainers and rollout workers |
| `num_bins`, `value_min`, `value_max` | 2, 0.0, 1.0 | Number of bins and endpoints of the value range |
| `freeze_backbone` | `false` | `true` trains only the head |
| `backbone_lr` | 1e-5 | Learning rate of the backbone (the head uses `actor.optim.value_lr`) |
| `max_length` | 1024 | Token limit; a longer prompt raises instead of being truncated |
| `image_pixels` | 81920 | Pixel count the critic's processor fits every image to |
| `use_proprioception` | `true` | Append the policy state; needs `state_dim` |
| `vision_attn_implementation` | `flash_attention_3` | `flash_attention_3` (Hopper, one varlen call per batch) or `sdpa` |
| `views` | per embodiment | Camera name to prompt label, in prompt order |
| `image_size` | shared across robots | `[height, width]` each view is resized to (PIL bilinear) |
| `state_dim` | per embodiment | Policy-state dimensions appended |
| `subtask` | `false` | Also read the window's subtask and goal; needs reward windows (`offline_data.windows_path`) |

The embodiment config groups set `views`, `image_size` and `state_dim` for their cameras.
The critic reads the shared observation by camera name and resizes its own copy, so it
does not depend on the policy's 224 × 224 inputs.

### Custom critic

Set `algorithm=ppo critic=custom actor.model.critic.type=my_pkg.critic:Backend`
to use an importable backend. Install the package on the driver and workers.
The [custom group](../configs/critic/custom.yaml) keeps the embodiment's
`views`, `image_size` and `state_dim` without adding Qwen settings. Use
`+actor.model.critic.scale=0.25` to add a plugin-specific option such as
the scale in the [CPU example](../tests/_fakes/critic.py).

1. Subclass [CriticBackend](../rehearsal/core/critic.py). Validate one
   embodiment's recipe in `validate_config(cfg)` and return a fresh model
   from `build(model_cfg, dtype)`. The backend is cached. Keep run state on
   the model. A mixed run supplies per-embodiment settings in
   `model_cfg.embodiments`.
   For a shared critic, `shared_config(config)` receives one robot's resolved
   `actor.model.critic` dictionary and returns the fields that must match across
   robots. The default compares `type`, `init_seed` and `backbone_lr` when present.
   Other fields can vary. To share `scale` too, return
   `{**super().shared_config(config), "scale": config["scale"]}`.
2. Implement `BaseCritic.prepare_inputs(observations, normalized_state)`.
   Set `needs_normalized_state = True` for the policy's normalized state.
   Return batch-major CPU tensors with stackable shapes across embodiments,
   in the original row order. Use local keys such as `state`. OpenPI adds
   `critic_` for storage and removes it before the training forward.
3. Implement `forward(inputs)` for rollout and training. Move tensors to the
   model device as needed. Replay inputs may already be there. PPO reads
   FP32 `values` of shape `[B]` from the returned dictionary. The scalar loss
   is clipped Huber. Only the two-hot cross-entropy loss needs
   `value_logits[B,K]` and `value_support[K]`. Supply at least two fixed,
   strictly increasing support points in logit column order. Bootstrap uses
   the same value calculation without saving a row.
4. By default the root handles sharding. A model may supply `shard_units()`
   and gradient checkpointing hooks. Parameters under `backbone.` use
   `backbone_lr` when set. The default for plugins is `actor.optim.value_lr`.
   Run sharded units in the same order on all ranks. Weight sync transfers
   parameters only, so buffers must stay constant across replicas.

The plugin can return additional entries freely. The combined OpenPI
training forward exposes the actor's `logprobs` and the critic's `values` at
the top level. It puts all other critic entries under `result["critic"]`,
including any field also named `logprobs`. Code calling the combined model
directly should now read `result["critic"]["value_logits"]` and
`result["critic"]["value_support"]`. Calling the critic directly still
returns its original dictionary.

OpenPI builds each critic with `init_seed` and restores the Python, NumPy
and PyTorch CPU and current CUDA random states afterwards. Seed any private
generators in the plugin explicitly.

Keep the model and input layout fixed for resume and replay. The
[integration test](../tests/engines/test_custom_critic.py) exercises a
two-chunk rollout, both PPO estimators, saved inputs and optimizer resume
without Qwen assets.

## Custom algorithm functions

Use `algorithm.advantage_fn` to select an estimator and
`algorithm.policy_loss_fn` to replace the actor loss. The recipes supply
the estimator path. The default `policy_loss_fn=null` selects the clipped
surrogate in `PolicyGradient`. Either function can change independently.
Put the examples below in `my_exp/algorithms.py`. The training driver imports
both configured functions and each trainer rank imports the loss function.
Make the package available in those Python environments. `--check-config`
only resolves the configuration and skips function imports.

Both functions receive the resolved `algorithm` section as a plain dictionary
`cfg`, including any keys you add. Treat the configuration and inputs as
read-only and keep the sample order unchanged.

### Leave-one-out advantages

Append `algorithm=grpo algorithm.advantage_fn=my_exp.algorithms:compute_advantage`
to the training command. This example uses the mean score of the other branches
in the group as the baseline (RLOO). `groups_of` returns the surviving row
indices. This example gives a lone survivor zero advantage and keeps its
row weight. If a critic is enabled, it also supplies the branch score as
the value target.

```python
import torch

from rehearsal.training.advantages import groups_of


def compute_advantage(cfg, rollout_data):
    scores = rollout_data["rewards"].sum(dim=1)
    adv = torch.zeros_like(scores)
    for ids in groups_of(rollout_data["samples"]):
        if len(ids) == 1:
            continue
        group = scores[ids]
        adv[ids] = group - (group.sum() - group) / (len(ids) - 1)
    rollout_data["advantages"] = adv[:, None] * rollout_data["valid"]
    if rollout_data["values"] is not None:
        rollout_data["returns"] = scores[:, None] * rollout_data["value_valid"]
```

The driver calls this function once per update after filtering and before
whitening. Write results directly into `rollout_data`.

| Key | Contents |
| --- | --- |
| `samples`, `lengths`, `task_ids` | The N retained branches, their lengths and task IDs. Online samples may omit policy inputs. |
| `rewards`, `valid`, `terminated`, `truncated` | CPU tensors of shape `[N, K]`, padded to the longest branch. Padded rewards are zero. |
| `values`, `bootstrap` | Recorded chunk values `[N, K]` and final values `[N]`. Each is `None` when disabled. |
| `empty_groups` | Number of groups with no branches left after filtering invalid rewards. |
| `value_valid` | Boolean mask `[N, K]` for supervised chunks (`first` or `every`), or `None` with no critic. |
| `advantages`, `returns` | Write `advantages` as a CPU tensor matching `valid`. With a critic, write `returns` of the same shape as well. |
| `metrics` | Optional scalar statistics for the update. Use full keys such as `rollout/advantage/score_mean`. |

To train a critic alongside this estimator, append these overrides to the
toy command and point `paths.critic` at the local Qwen checkpoint.

```shell
algorithm=grpo critic=qwen_distributional actor.model.add_value_head=true \
algorithm.advantage_fn=my_exp.algorithms:compute_advantage \
algorithm.value_chunks=first
```

The built-in GRPO function writes advantages only. Choose a function
that writes returns when you enable the critic. To reuse GAE returns,
call `gae(cfg, rollout_data)` from [the built-ins](../rehearsal/training/advantages.py),
then update `rollout_data["advantages"]`.

### Custom policy loss

For PPO or GRPO, append
`algorithm.policy_loss_fn=my_exp.algorithms:compute_loss +algorithm.beta=0.02`.
This example replaces clipping with a squared log-ratio penalty.

```python
def compute_loss(cfg, batch, outputs, reduce):
    log_ratio = outputs["logprobs"] - batch["old_logprobs"]
    policy = -log_ratio.exp() * batch["advantages"]
    penalty = reduce(log_ratio.square())
    loss = reduce(policy) + cfg["beta"] * penalty
    return loss, {"log_ratio_sq": penalty.detach()}
```

Each rank calls the function once after the forward pass of each micro-batch.
`batch` contains the [MicroBatch](../rehearsal/training/objective.py) fields on
the training device. `outputs["logprobs"]` contains a differentiable log-probability
per valid chunk. A policy backend can supply additional actor outputs in
`outputs["extra"]`. Return the actor loss as a differentiable scalar tensor and
a dictionary of metrics (possibly empty). With a critic, `PolicyGradient` adds
the value loss once using its own `value_weights`.

- **Reduction.** For R rows, `reduce(x)` takes a tensor of shape `[R]` and
  computes `(x * batch["weights"]).sum()` locally. The weights already account
  for all ranks and micro-batches in the optimizer step. Use this contribution
  directly. If you implement your own reduction, account for uneven splits.
  The trainer handles distributed gradient scaling and backpropagation.
- **Metrics.** Return each micro-batch's additive contribution as a Python
  number (`int` or `float`) or a scalar tensor on the training device. The example
  logs `train/custom/log_ratio_sq`. Report each key on at least one rank in
  the first step. Missing contributions count as zero. Later steps reject
  new keys. The trainer owns `train/loss`. Custom scalars are run-wide.
  Ratio, approximate KL and critic diagnostics also have per-embodiment
  summaries. The built-in clip fraction applies only to the default loss.
- **Passing data between functions.** Place small CPU tensors of shape
  `[N, K, ...]` in `rollout_data["extra"]`. For example, a confidence score
  per chunk in `rollout_data["extra"]["confidence"]` arrives as
  `batch["extra"]["confidence"]` of shape `[R]` on the correct device.
  Rehearsal selects valid rows, keeps them aligned across epochs and recomputes
  these fields when replaying saved rollouts. Advantages, returns and these
  extra tensors are detached from the driver's computation graph. Other
  temporary keys stay on the driver.

### Custom training objective

To control the full training loss, set `algorithm.objective=my_exp.loss:Objective`.
The default is `rehearsal.training.objective:PolicyGradient`. The driver calls
`settings(algorithm, *, critic: bool)` on the class. Return serializable settings
whose `build()` constructs the [objective](../rehearsal/training/objective.py) on
each rank. Its `loss(module, backend, batch)` computes the micro-batch's loss
and additive metrics, including any critic term.

## Migrating existing recipes

- Remove `algorithm.adv_type`. Select `algorithm=ppo` for GAE,
  `algorithm=sequence_advantage` for sequence-level PPO or `algorithm=grpo`
  for GRPO. Remove any `advantage_fn: null` override to use the recipe's path.
- For a previously registered algorithm, set `advantage_fn` and `objective` to
  import paths in your recipe. Carry over `group_size`, `bootstrap`,
  `value_chunks` and `reduction` explicitly. Set the critic on the policy.
  Update objective settings to accept the `critic` keyword.
- A custom advantage function now receives single-member groups after reward
  filtering. Define how to handle them before computing a group baseline.
