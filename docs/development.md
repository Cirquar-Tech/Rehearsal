# Development

English | [简体中文](development.zh-CN.md)

How the repository is organized and how to check a change: lint, the CPU tests, the
Ray-marked tests, test selection and the license headers. The contribution flow is in
[CONTRIBUTING.md](../CONTRIBUTING.md), and the working rules and the module map in
[AGENTS.md](../AGENTS.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `train.sh` | Launch entry: shell bootstrap, then `rehearsal/cli/launch.py` |
| `examples/` | The toy and any local configurations (`examples/<embodiment>/<name>.yaml`) |
| `configs/` | `base.yaml` and reusable config groups ([configuration.md](configuration.md)) |
| `rehearsal/cli/` | Entry points: `launch.py`, `train.py`, `rollout.py`, `evaluate.py` |
| `rehearsal/training/` | The training loop, FSDP2 trainer, advantages, losses, checkpoints, weight sync, metrics |
| `rehearsal/rollout/` | Policy and world model workers and their manager, context sources and samplers, the imagined rollout, saving, videos, simulator evaluation |
| `rehearsal/services/` | Request batching for the policy, world model and reward model; the reward server process |
| `rehearsal/ray/` | GPU placement, routing, actor groups and worker pools |
| `rehearsal/serving/sglang/` | Shared SRT and Diffusion launcher, scheduler engine and batching utilities |
| `rehearsal/core/` | Interfaces and shared types: policy, world model, reward model, embodiment, observations |
| `rehearsal/world_models/` | Saros, Cosmos3, GigaWorld-1 and external backends (`world_model_env.model.model_type`) |
| `rehearsal/embodiments/` | Built-in robots (`env.train.env_type`) and [external embodiment loading](embodiments.md#adding-an-embodiment) (`env.train.embodiment_path`) |
| `rehearsal/rewards/` | Reward plugins, sparse and rubric protocols, the SGLang server command and client |
| `rehearsal/policies/` | OpenPI π0.5 backend and PPO composition |
| `rehearsal/critics/` | [Critic plugins](algorithms.md#custom-critic) and the Qwen implementation |
| `rehearsal/data/`, `rehearsal/envs/`, `rehearsal/utils/` | Offline anchors and video decoding, the simulator subprocess, logging and runtime helpers |
| `rehearsal/registry.py` | Resolves a registered name or an import path `package.module:attribute` |
| `scripts/` | `install.sh`, `runtime_env.sh` (the shell bootstrap), `run_ray_tests.sh`, `run_affected_tests.sh` |
| `tools/` | Test selection, the license header writer, the `__init__.py` check |
| `requirements/`, `patches/openpi/` | Pinned dependencies and the OpenPI metadata patches ([install.md](install.md)) |
| `tests/` | The test suite; `tests/_fakes/` holds the fake models, servers and configs the tests use |

## Lint

```bash
.venv/bin/python -m ruff check --select F,I rehearsal tests tools scripts
.venv/bin/python -m ruff format --check rehearsal tests tools
bash -n train.sh scripts/*.sh
.venv/bin/python tools/check_missing_init.py
```

CI runs the same commands with the ruff version pinned as `RUFF_VERSION` in
`.github/workflows/ci.yml`. `tools/check_missing_init.py` fails when a directory under
`rehearsal/` holds modules but no `__init__.py`: such a directory imports from a checkout
but is left out of a wheel.

The pre-commit hooks (`.pre-commit-config.yaml`) run ruff with `--fix`, `ruff format`, YAML
and JSON checks and the `__init__.py` check on staged files. Install them with
`.venv/bin/pre-commit install`. Do not run them with `--all-files`: the fixing hooks would
rewrite unrelated files.

## CPU tests

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q -m "not ray" tests
```

The suite runs on CPU with fake models, fake SGLang servers and small configs; it needs no
GPU, data or weights. `tests/conftest.py` puts `tests/` on `sys.path` (for `_fakes` and
`_paths`) and limits `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to 4, because the tests move
small tensors and one thread per core slows them down.

The [toy](../examples/robodojo/toy.yaml) exercises the public entry point.
Use `compose_case` in [the test helpers](../tests/_fakes/recipe.py) to combine
individual embodiment, world model, reward and algorithm groups for a test.
This keeps coverage independent of which local files users add under `examples/`.

Markers (`tests/pytest.ini`, with `--strict-markers`):

| Marker | Tests | Selection |
| --- | --- | --- |
| `ray` | Start or join a real Ray cluster | Run each module in its own interpreter (below) |
| `distributed` | Build a real `torch.distributed` process group with `mp.spawn`; the slowest tests | `-m "not ray and not distributed"` for fast iteration |
| `gpu` | Need a CUDA device | Skipped without one |
| `real_data` | Reproduce a reference run from real recorded data | Skipped unless pytest runs with `--real-data` |

CPU tests, fake servers and small models check contracts. They do not show that a model fits
a GPU, that numerics match a reference, or that training improves a policy; when a change
affects GPU behavior, say which GPU check you ran.

## Ray-marked tests

Ray state leaks between test modules in one process, so every module marked `ray` runs in an
interpreter of its own, against a fresh CPU Ray cluster. Without `RAY_ADDRESS` these modules
skip; the tests never discover or join a cluster on their own. `scripts/run_ray_tests.sh`
does all of this, the same way CI does:

```bash
bash scripts/run_ray_tests.sh                               # every ray-marked module
bash scripts/run_ray_tests.sh tests/ray/test_actor_group.py # selected modules
```

For each module it starts a private head (8 CPUs, no GPUs, its own temporary directory, the
fakes under `tests/` importable by the workers) in a process group of its own, runs the
module against it, and stops it by signalling that group. Do not stop such a cluster with
`ray stop`: it stops every Ray process of your user on the machine, including other runs.
Run these tests on a machine that no training is using.

## Affected tests

`tools/affected_tests.py` selects the test modules a change can affect. It parses the import
graph under `rehearsal/` and inverts it, so a change to a module selects every test that
reaches it, directly or not. Changes it has no rule for (for example `tests/conftest.py`)
select everything.

```bash
.venv/bin/python tools/affected_tests.py rehearsal/rollout/samplers.py   # paths, one per line
.venv/bin/python tools/affected_tests.py --changed-from main --explain   # from git, with reasons
.venv/bin/python tools/affected_tests.py --verify                        # every test module is reachable
scripts/run_affected_tests.sh rehearsal/rollout/samplers.py              # run the selection
```

| Option | Effect |
| --- | --- |
| `paths ...` | Changed paths, relative to the repository |
| `--changed-from REF` | Changed paths from `git diff REF`, plus the working tree |
| `--format paths\|pytest\|names` | One path per line, one pytest argument string, or base names |
| `--explain` | Print why each module was selected (to stderr) |
| `--verify` | Check that every test module is reachable from some source path, then exit |

`scripts/run_affected_tests.sh` runs the selection with `-m "not ray"`; without arguments it
uses `--changed-from origin/main`. It names the selected Ray modules instead of running
them. Selection is for local speed; CI runs the whole suite.

## License headers

Rehearsal is licensed under the Apache License 2.0, and every tracked Python file starts with
the Apache header ([AGENTS.md](../AGENTS.md#copyright-headers)). Files that include
third-party code keep their upstream notices, listed in `tests/fixtures/license_manifest.json`;
`tests/repo/test_license_headers.py` checks the headers against it.

`tools/apply_license_headers.py` writes every header from the manifest. It is a dry run by
default; `--apply` writes, and `--only <path>` limits it to some files (repeatable).

When you add or remove a Python file, give it the header (run
`tools/apply_license_headers.py --only <path> --apply`) and keep the manifest in step. Record
externally sourced material in [PROVENANCE.md](PROVENANCE.md).
