# Contributing

Thanks for helping improve Rehearsal. Read [AGENTS.md](AGENTS.md) first: it has the code
map, the working rules and the header policy. This page covers the contribution flow.

## Workflow

1. Fork the repository and work on a branch.
2. Make the change together with its tests and documentation (see the
   [change checklist](AGENTS.md#change-checklist)).
3. Run the checks:

   ```bash
   .venv/bin/python -m ruff check --select F,I rehearsal tests tools scripts
   .venv/bin/python -m ruff format --check rehearsal tests tools
   bash -n train.sh scripts/*.sh
   .venv/bin/python tools/affected_tests.py --verify
   CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q -m "not ray" tests
   ```

4. Open a pull request with a focused description: what changed, why, and which checks
   you ran. Commit messages follow `type(scope): summary`, for example
   `feat(rollout): ...` or `fix(reward): ...`.

The installer and training scripts [locate CUDA Toolkit 13.0 automatically](docs/install.md#cuda-toolkit-discovery).
The discovery tests use temporary compilers and need no GPU.
Keep installation checks independent of model weights and local model caches.

## Expectations for code

- Type hints, Google-style docstrings, Ruff-clean imports and formatting.
- Static values in YAML; validation and derived values in Python validators. Give a new
  key a validator check where it is consumed.
- Check inputs once, where they enter (config, data, checkpoints, external services); no
  re-checks of validated values and no fallbacks for impossible cases.
- Declare protocol facts once, at their owner, and validate them where they are consumed.
- Use the [robot and arm names](docs/embodiments.md) in documentation and error messages.
  For example, write `BAJIE` in prose and `bajie` for its `env_type`.
  Match the URDF path and checkpoint protocol to the embodiment. Check
  [gripper units](docs/embodiments.md#gripper-units) for both states and commands.
  Use `native_gripper_position` for Aloha and `native_gripper_ratio` for BAJIE.
- Keep [the toy run](examples/robodojo/toy.yaml) self-contained. Put reusable
  settings in the component that owns them. Cover additional combinations in
  [component tests](tests/config/) with small synthetic fixtures that run without
  the separately distributed `rehearsal_example.zip` archive. Keep private run
  configurations, data and model weights out of pull requests. For checkpoint
  tests, vary the field under test, as in the [RoboDojo resolution check](tests/config/test_robodojo_config.py).
- Test resume with matching data settings and ordered anchors. A different order
  must reject the saved sampler state. Keep generated checkpoints private.
- Test [rollout replay](docs/running.md#training-from-saved-rollouts) with
  a dropped group, an interrupted save, a missing rank and a clean end.
  Run replay without the original recordings, WM or reward checkpoints.
  Verify that rerunning standalone rollout against an existing first step
  leaves the original run and member configs intact.
  Check that replay keeps trainers on the GPU and omits `perf/train/rows_off_home`.
  Check live throughput against global counts and elapsed time including scoring.
- Keep machine paths in `configs/paths/`. Use `/your/path/...` for local paths in
  examples and test fixtures. Git ignores `configs/paths/local*.yaml` and
  `examples/<embodiment>/local*.yaml` for private runs. Never commit credentials.
- Write standalone evaluations to `results/<run>/` at the repository root. Git
  ignores the manifests, recordings and exported datasets there.
- Keep example metrics local by default. Use the [fake W&B SDK](tests/training/test_metrics.py)
  to test opt-in logging without uploading a run.

## Model extensions

An [embodiment plugin](docs/embodiments.md#adding-an-embodiment) can supply the
robot class, OpenPI configuration and [world model entry](docs/world-models.md#embodiment-contracts)
for Saros, Cosmos3 or GigaWorld-1 from an external package. Test that the
configured entry serves the robot's `env_type` and selects the intended checkpoint
domain or serving protocol. Test the robot as the sole entry under `embodiments`
and alongside a second robot sharing the same checkpoints.
Check that `env.for_context(context)` selects the correct chunk budget, episode
limit, state transform and video size in each case.
Check that switching the WM group clears model-specific fields and that
reordering the robots preserves replay indices.
For both configurations, compare [run and member settings](docs/configuration.md#run-and-embodiment-settings)
across `--check-config`, the consuming workers and a `config.yaml` round trip.
Test an interpolation at each scope and check that a rollout checkpoint override
reaches every policy member without changing the trainer's checkpoint.

`pi05_robodojo` is the only built-in OpenPI configuration. Supply other policies'
training transforms and checkpoint requirements in an [external OpenPI configuration](docs/configuration.md#openpi).
Use synthetic assets to test adapters. When changing the policy backend, test
that `actor.model.num_action_chunks` and `actor.model.num_steps` reach both
the training and rollout models. Each backend controls its own precision.

A [world model](docs/world-models.md) or [reward](docs/rewards.md) can live in a
separate importable package. Cover its configuration, declared capabilities,
and a rollout with two chunks. An SRT or Diffusion plugin should exercise
startup failure and cleanup through the [shared launcher](rehearsal/serving/sglang/launcher.py).
Only the host owns the engine. Scorers receive URLs and WM adapters receive
a client with a single `rollout` method. Test both immediate and deferred
scoring with different metadata fields and both request orders.

For [serving changes](docs/serving.md), compare two chunks over loopback HTTP,
including branch order, private history, cancellation and phase transitions.
Use concurrent policies to check the shared WM budget. Count one reservation
per final POST and keep claimed work charged until inference finishes, even
when the policy times out.
Exercise both launch paths for GPU layout changes. Record the physical device
and per-replica hit counts when reporting multi-GPU measurements.

For policies with hold labels, test the decoded action width separately from the
channels included in chunk log-probabilities. Check both the stochastic
training step and deterministic evaluation. For a window reward, test that
the configured number of chunks covers exactly one window.
For the `algorithm=sequence_advantage` recipe, check that valid chunks share
one advantage per branch and only the first chunk has a value target.
With one valid chunk, verify that whitening gives zero advantage and preserves
the return. For scheduling changes, vary branch lengths and check row counts
per rank at each step, including on shared GPUs across nodes. Each epoch
must cover every kept row exactly once.

For an [external critic](docs/algorithms.md#custom-critic), run
`tests/engines/test_custom_critic.py`. Check rollout and replay with a scalar
model that needs no Qwen assets. Exercise both estimators, actor-only loading
and the first optimizer step after resume. Keep existing Qwen replay keys
and checkpoint names stable. Return a field named `logprobs` from the critic
and check that the policy loss still reaches the actor alone. Test which
settings `shared_config` shares across robots and which can vary.

For [action sampling](docs/algorithms.md#action-sampling-seeds), test both
settings of `rollout.use_sampling_seed`. Insert a bootstrap between two
action calls and compare the next action and log-probability. Reorder a
seeded batch across engine ranks and compare each member's noise and the
batch's shared SDE step.

For changes to the [Qwen critic](docs/algorithms.md#critics), compare the two-bin
value and loss with the positive-class probability and binary cross-entropy.
Build two value heads with the same `init_seed` from different CPU RNG states.
Verify that their weights match and each build preserves its caller's RNG state.
Check that a value-only call matches the value on an action row for the same
observation, without running the actor or consuming action noise. Test the
actor and critic losses separately to catch gradients crossing between models.
For optimizer changes, vary one side's gradient scale while holding the other's
gradients fixed. Check that the fixed side's update stays the same and that a
resumed step matches uninterrupted training.

When a [policy backend](docs/architecture.md#policy) adds a parameter group,
return its name from `optimizer_group` and declare its role and learning rate
in `optimizer_groups`. Test that the optimizer updates the group's parameters
and clears their gradients. Check that an optimizer with no gradients keeps
its step count and that its state stays empty across resume if it never ran.

For [algorithm functions](docs/algorithms.md#custom-algorithm-functions), exercise
the same import path mechanism for built-ins and external functions. Compare
default advantages, returns, weights and gradients with fixed samples. Try
multi-branch GAE and a custom estimator with a single surviving branch.
Check that filtering, whitening and reduction follow the configured values.
Test each function alone and both together. Compare uneven micro-batches
against a whole optimizer step, including `extra` alignment across ranks
and epochs. With a critic, verify that `PolicyGradient` adds its loss once.
Exercise an external `algorithm.objective` through `settings` and `build`.
Test Python numbers and scalar tensors as additive metrics, including a
metric reported by only one rank and a step with no contribution.

For an opt-in check with tiny local weights on a reserved GPU, set both
`REHEARSAL_TEST_SGLANG_GPU` and `CUDA_VISIBLE_DEVICES` to that one physical
GPU index. In the configured CUDA runtime, run
`python -m pytest -q tests/services/test_sglang_gpu.py`. The tests launch real
SRT and Diffusion processes, exercise two sleep/resume cycles and shut them down.

## Expectations for evidence

CPU tests, fake SGLang servers and small models validate contracts, not GPU memory fit,
numerical equivalence or training improvement. When a change affects GPU behavior
(reward model inference, world-model batching, policy numerics), say which GPU check you
ran and what you compared.

## Reward protocols

The only bundled reward protocol is [`robodojo_toy`](configs/reward_model/protocols/robodojo_toy.yaml).
Keep checkpoint-specific reward prompts out of configs, documentation, test
fixtures and logs. For local use, point `reward_model.protocol` at a YAML file
outside the repository. Use [synthetic protocols](tests/_fakes/reward_protocols.py)
for tests.

## Licensing

Contributions are accepted under the Apache License 2.0. New Python files take the
Apache header (see [AGENTS.md](AGENTS.md#copyright-headers)). Files derived from
upstream code keep their upstream notice and add a modification notice.
Update `tests/fixtures/license_manifest.json` and run
`python tools/apply_license_headers.py --apply` to regenerate headers.
Record externally sourced material (prompts, rubric files, reference code) in
[docs/PROVENANCE.md](docs/PROVENANCE.md).
