# AGENTS.md

Guidance for people and coding agents working on **Rehearsal**, a world model-based
reinforcement learning framework for vision-language-action (VLA) policies. A frozen
world model imagines rollouts from recorded offline data, a frozen reward model scores
them, and the policy is trained on the imagined rollouts. No simulator or robot is in the
training loop; a simulator only evaluates policies.

Start with [README.md](README.md), [the toy config](examples/robodojo/toy.yaml) and [docs/](docs/). The
contribution flow is in [CONTRIBUTING.md](CONTRIBUTING.md).

## Code map

| Path | Contents |
| --- | --- |
| `examples/<embodiment>/<name>.yaml` | Only `robodojo/toy` ships. The launcher discovers user configs in the same layout. `rehearsal/examples.py` composes them with the groups in `configs/` |
| `configs/` | `base.yaml` and the groups an example composes: `embodiment/`, `wm/`, `reward_model/` (and `protocols/`), `algorithm/`, `critic/`, `paths/`, `env/`, `model/`, `training_backend/`, `weight_syncer/` |
| `rehearsal/cli/` | `launch.py` (Ray, then the training process; behind `train.sh`), `train.py` (Hydra entry), `rollout.py` (rollout only), `evaluate.py` (standalone simulator evaluation) |
| `rehearsal/config.py`, `offline_config.py`, `embodiment_config.py` | Config validation and normalization; embodiment validators live in `rehearsal/embodiments/*/config.py`; `embodiment_config.py` derives each named member's config and checks shared model settings |
| `rehearsal/training/` | The loop (`loop.py`: rollout, plan, train, sync, evaluate, save), FSDP2 / unsharded trainer (`actor.py`, `fsdp.py`, `objective.py`), advantages, batching and losses, checkpoints with commit markers, CUDA-IPC weight sync, metrics |
| `rehearsal/rollout/` | Independent policy and world-model workers and their manager: variable-length `Sample` branches, pluggable rollout starts (context source, anchor filters, samplers `task_uniform`, `anchor_uniform` and `retire_full`, group filters), the imagined rollout function, rollout saving, videos, fixed-scene simulator evaluation |
| `rehearsal/services/`, `rehearsal/ray/`, `rehearsal/registry.py` | Batched policy / world-model / reward services, Ray placement and actor groups, the import-path resolver for plug-ins |
| `rehearsal/core/` | Interfaces and shared types: `BaseWorldModel` / `WorldModelBackend`, `BasePolicy` / `PolicyBackend` and their specs, `BaseRewardModel` / `RewardBackend`, `Embodiment`, observation and world-model I/O structs |
| `rehearsal/world_models/` | Backend registry (`model_type`), frozen Saros, Cosmos3 and GigaWorld-1 inference and their SGLang Diffusion plugins |
| `rehearsal/serving/` | Shared async HTTP transport in `client.py`, WM reservations in `wm_scheduler.py` and `wm_router.py`, binary WM protocol in `wm_http.py` and `wire.py`, SRT and DP groups in `plan.py`, shared SRT / Diffusion lifecycle in `sglang/launcher.py` and native schedulers under `sglang/diffusion/` |
| `rehearsal/embodiments/` | [Embodiment plugins](docs/embodiments.md#adding-an-embodiment) and built-in RoboCasa, RoboDojo, Aloha, BAJIE and Unitree G1-D implementations, including offline contexts, action conversion, world model contracts, rubric rewards and the RoboCasa simulator |
| `rehearsal/rewards/` | Reward model registry, validation, protocols and sparse/rubric scoring. `sglang/` holds the shared SRT executor and HTTP client. `rehearsal/services/reward_server.py` runs one managed server per GPU group |
| `rehearsal/critics/` | Stateless factories, built-in Qwen backend and [external critics](docs/algorithms.md#custom-critic) implementing `rehearsal/core/critic.py` |
| `rehearsal/policies/` | OpenPI π0.5 actor, [checkpoint validation](rehearsal/policies/openpi/contracts.py), and [PPO composition](rehearsal/policies/openpi/actor_critic.py) |
| `rehearsal/data/` | Offline anchors and video decoding |
| `train.sh`, `scripts/`, `tools/` | Launcher, runtime bootstrap, installer and Ray test runner; affected-test selector, license headers, package `__init__` check |

## Working rules

- **One way to do each thing.** No aliases, compatibility shims or fallback branches
  for removed features. When you remove behavior, follow imports, configuration keys and
  entry points to completion: leave no executable branch or orphaned test.
- **Check at the boundary, once.** Validate configuration, data files, checkpoints and
  external services' answers where they enter. Do not check again what a validator
  already checked or what this code base's own code guarantees, and add no fallback for
  a case that cannot occur. A check stays when its failure would otherwise be silent or
  hang. A failed check raises (`ValueError` for configuration); never `assert`.
- **Values in YAML, validation in Python.** Examples and groups hold static values;
  validators reject unsupported combinations before any worker starts.
- **Algorithms.** Keep defaults in `configs/algorithm/`. Select the advantage
  function and objective by import path. Let `group_size`, `bootstrap`,
  `value_chunks` and `reduction` vary independently of the recipe name.
  Test multiple branches per start with GAE and custom advantages on
  single-member groups. The built-in GRPO function handles its own group size
  requirement after reward filtering.
  Use `PolicySpec.has_value_head` for `optimizer_groups` and the objective.
  The `ppo` and `sequence_advantage` recipes default to a two-bin Qwen critic.
  Keep actor and critic optimizers separate, with the critic head and backbone
  clipped together. Test both recipes' value targets and bootstrap behavior.
  The selected `CriticBackend` owns validation and `shared_config` when the
  critic is enabled. Keep model details out of ActorCritic. Preserve the replay
  keys and Qwen checkpoint namespace. Verify scalar plugins without Qwen assets.
  Keep extra critic outputs under `result["critic"]`. Test an extra field
  named `logprobs` and check which model receives each loss's gradients.
  Initialize critics identically across trainers and rollout workers.
  Keep OpenPI sampling streams private to each engine. With request seeds
  enabled, test row reordering and one shared SDE step per batch.
  Keep value inference independent of the action model. Bootstrap through
  `predict_value_batch` without sampling an action or storing a training row.
  The default GRPO recipe and standalone OpenPI evaluation build the actor alone.
  The driver calls `settings(algorithm, critic=...)` on the configured objective
  class. The trainer calls `build()` on the resulting settings.
- **[Algorithm functions](docs/algorithms.md#custom-algorithm-functions).** Run
  `advantage_fn` after filtering and before whitening on the driver. Call
  `policy_loss_fn` once per micro-batch with step-normalized row weights.
  Keep the critic loss separate. Test both overrides independently and together,
  including `extra` alignment and unchanged defaults.
- **Training batches.** Plan all epochs on the driver before publishing inputs.
  Keep each branch on one rank for the update and in one step per epoch.
  Balance row counts by branch length within each step. Preserve the global
  branch count per step and prefer moves within a node on shared GPUs.
  Every step needs the same number of nonempty micro-batches on all ranks.
- **Defaults live in the configs.** `configs/base.yaml` and its groups hold every default
  (`null` for an optional key); code reads keys as they are. Tests write their configs
  over the same defaults (`tests/_fakes/recipe.py`). Dataset task lists, source
  inventories and training scale belong to individual runs. Use small fixtures
  under `tests/` to check combinations outside the toy example.
- **No hard-coded protocol values.** Image counts, image sizes and similar facts are
  declared once by the component that owns them and validated where they are consumed.
- **Reward protocols.** Only `configs/reward_model/protocols/robodojo_toy.yaml`
  ships. Keep checkpoint-specific reward prompts outside the repository. Set
  `reward_model.protocol` to an external YAML file per embodiment. Use synthetic
  protocols from `tests/_fakes/reward_protocols.py` in tests.
- **Embodiment plugins.** Every run needs a nonempty `embodiments` mapping.
  Call `resolve_config(raw_cfg)` at the entry point. Use `EmbodimentConfigs(cfg)`
  on the resolved run, `embodiment_for_cfg(sub)` on each member and
  `env.for_context(context)` in rollouts. Keep names on anchors,
  contexts and replay samples, including runs with one robot.
  Keep `env.train.env_type` as the routing name and `env.train.embodiment_path` as
  the optional class path. OpenPI resolves `actor.model.embodiment`. Saros, Cosmos3
  and GigaWorld-1 resolve `world_model_env.model.embodiment` in the `wm` group.
  Keep the plugin name separate from the checkpoint lookup (`domain` for Saros
  and GigaWorld-1, the `env_type` key for joint Cosmos3 exports). Test mixed
  batches, reordered configs and replay with external robots.
  Resolve run settings against the root and validate them once on the driver.
  Resolve each robot's templates after merging its overrides. Test both scopes
  across `--check-config`, workers and a `config.yaml` round trip. Apply the
  rollout checkpoint path to each member before the backend combines the
  policy configs. The backend owns policy precision.
- **OpenPI configs.** Only `pi05_robodojo` ships. Keep other checkpoint names and
  asset IDs in external [OpenPI configs](docs/configuration.md#openpi). Use synthetic
  configs under `tests/_fakes/` to exercise the other embodiment adapters.
  Keep defaults in `configs/model/pi0_5.yaml`. Derive OpenPI's chunk length and
  denoising steps from `actor.model.num_action_chunks` and `actor.model.num_steps`.
- **Robot names.** Use the [embodiment table](docs/embodiments.md) for display names.
  RoboDojo and Aloha load separate `ARX-X5.urdf` files. Keep `robodojo_arx_x5`
  and `aloha_arx_x5` distinct across backends. Preserve trained policy prompts and
  [gripper units](docs/embodiments.md#gripper-units). Use the same unit for
  each native gripper field in checkpoint validation and saved transitions.
- **Policy channels.** Unitree G1-D keeps 19 decoded actions and 19 state values.
  Only the first 18 action channels contribute directly to policy losses.
- **Machine paths live in `configs/paths/`.** Examples and groups refer to `${paths.*}`;
  a different layout goes in a new `paths/<name>.yaml`, a single moved asset in a Hydra
  override of its `paths.*` entry. Use `/your/path/...` for illustrative absolute
  paths in documentation and test fixtures. Git ignores `local*.yaml` under
  `configs/paths/` and `examples/<embodiment>/` for machine-specific settings.
  Use `--out results/<run>` for standalone evaluation so Git ignores model paths
  and overrides in the evaluation manifest.
- **Plugins own their protocol.** Select each backend by short name or `package.module:Backend`. Core paths use declared capabilities. The host owns its engine. A scoring client receives URLs, a WM adapter receives a rollout-only client. Declare actions in `WorldModelSpec` and required reward views in `RewardSpec`. Check both immediate and deferred scoring.
- **Serving.** Keep inference on the [shared transport](docs/serving.md) and the SGLang schedulers. Reserve each final WM batch once on the driver. Keep tensors between policy and WM. Only the executing host releases a claimed reservation. Exercise actual HTTP with two chunks, per-branch identity and failure cleanup. Test DP and dedicated RM layout in both training and standalone rollout. Keep temporary endpoint tokens out of deployment reports.
- **Metrics follow slime.** A metric's prefix says what it measures: `rollout/`,
  `train/`, `perf/` (durations named `*_time` in seconds, throughput, memory), `eval/`.
  Expose all objective metric names across ranks on the first training step.
  The trainer owns `train/loss`.
  Use the rollout manager's elapsed time for live throughput. Record saved
  rollout reads separately under `perf/replay_time`. Only report
  `perf/train/rows_off_home` when trainers and rollout workers share GPUs.
  Keep metrics local by default. Only initialize W&B when the run explicitly
  includes `wandb` in `runner.logger.logger_backends`.
  Library code logs through `logging.getLogger(__name__)`, never `print`.
- **Assets are read-only.** Never rewrite checkpoints, sidecars, datasets, rubric files
  or URDFs. Resume requires a committed `global_step_N` with `_COMMITTED.json`
  and version 2 of `state.json`. A model, dataset or rubric change requires a fresh run.
  Publish saved rollouts one complete step at a time. Standalone rollout writes
  the run and member configs only after the first successful step. Training replay
  requires the step's own `_COMMITTED.json` and honors the original group filters.
  Skip generation assets and inference service checks during replay.
- **No implicit downloads or launches.** Configuration or code changes never download
  weights, install packages, start training or acquire GPUs.
- **Report evidence honestly.** CPU, fake-engine and small-model checks do not establish
  GPU memory fit, numerical equivalence or training success. Say which one you ran.

## Runtime

One `.venv` (`scripts/install.sh`) holds the whole model stack: PyTorch 2.14.1 with CUDA
13.0, Transformers 5.19, SGLang 0.5.22, OpenPI and LeRobot.
The installer validates the runtime without downloading model weights.
The built-in world models and reward models use SGLang in this environment.
Custom backends opt in through their serving requirements. Local scorers and
native world models need no SGLang service. Installation and training use the same
CUDA Toolkit 13.0 lookup in `scripts/runtime_env.sh`. Set `REHEARSAL_CUDA_HOME`
only to override discovery. See [docs/install.md](docs/install.md) and
[docs/running.md](docs/running.md).

## Development

```bash
.venv/bin/python -m ruff check --select F,I rehearsal tests tools scripts
.venv/bin/python -m ruff format --check rehearsal tests tools
bash -n train.sh scripts/*.sh
.venv/bin/python tools/affected_tests.py --verify
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q -m "not ray" tests
```

`scripts/run_affected_tests.sh` runs the tests the import graph selects, for local speed;
CI runs everything. Run each `pytest.mark.ray` module in its own interpreter against a
CPU Ray cluster you started for it.

### Change checklist

Every change ships as one complete unit:

1. **Tests**: new behavior gets a test, changed behavior updates its test, removed
   behavior removes its test.
2. **Docs**: update the affected page under `docs/`, both READMEs,
   `CONTRIBUTING.md` and this file.
3. **Repository**: follow the change through `configs/`, `examples/`, `scripts/`,
   `tools/`, `requirements/`, `pyproject.toml`, `.github/workflows/` and
   `tests/fixtures/license_manifest.json`.
4. **Headers**: every tracked Python file starts with the Apache-2.0 notice (below).

## Copyright headers

Rehearsal is licensed under the Apache License 2.0. Every tracked Python file starts
with:

```python
# Copyright 2026 Cirquar Technologies
#
# Licensed under the Apache License, Version 2.0 (the "License");
# ...
# limitations under the License.
```

Files with third-party code keep the upstream notices and applicable licence
recorded in `tests/fixtures/license_manifest.json`, plus a modification notice.
Never delete a retained notice while the file still contains that code
(Apache-2.0 section 4(c)). `tools/apply_license_headers.py` writes every header from the manifest.
