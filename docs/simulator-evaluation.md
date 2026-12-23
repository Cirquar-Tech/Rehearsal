# Simulator evaluation

English | [简体中文](simulator-evaluation.zh-CN.md)

RoboCasa is the only built-in embodiment with a simulator. Use your own
RoboCasa configuration for both standalone and in-training evaluation.
RoboDojo, Aloha, BAJIE and Unitree G1-D use imagined rollouts only.

| | In-training evaluation | Standalone evaluation |
| --- | --- | --- |
| Entry | `runner.eval_at_start`, `runner.imagined_eval_interval` | `python -m rehearsal.cli.evaluate` |
| Policy | The current rollout policy | The configuration's initial policy, or a saved checkpoint |
| Episodes | Fixed recorded scenes (scenes `0..scenes_per_task-1` of every task) | Consecutive resets of one environment per task |
| GPUs | The training GPUs; training waits | Any free pair of GPUs (one for inference, one for rendering) |
| Code | `rehearsal/rollout/evaluation.py` (`SceneEvaluator`) | `rehearsal/cli/evaluate.py` |

## Simulator backend

Simulators pin dependencies (MuJoCo, robosuite, their own PyTorch) that differ from the
training runtime. Each simulator therefore runs as a child process in the simulator's own
interpreter and is driven over a private Unix socket (`rehearsal/envs/sim_service.py`).
One child holds one environment.

| Interface | Where |
| --- | --- |
| `Simulator` (`reset`, `step`, `horizon`, `finish_episode`) | `rehearsal/core/embodiment.py`; started by `Embodiment.make_simulator` (standalone) |
| `SceneSimulator` (`reset_scene`, `step`), `ScenePlan`, `SceneEpisode` | `rehearsal/core/embodiment.py`; planned by `Embodiment.scene_plan`, started by `Embodiment.make_scene_simulator` (in training) |
| RoboCasa server, run in the simulator's interpreter, importing nothing from Rehearsal | `rehearsal/embodiments/robocasa/sim_server.py` |
| RoboCasa clients | `rehearsal/embodiments/robocasa/simulator.py` (`RoboCasaSimulator`, `RoboCasaSceneSimulator`) |
| RoboCasa scene restore and evaluation plan | `rehearsal/embodiments/robocasa/scene_restore.py`, `scene_eval.py` |

Simulators return the shared observation format: `images` by camera name, `states` in the
native state space (the same grip-site state as the recordings), and the simulator's own
policy state in `extras.policy_states`. The policy input goes through
`Embodiment.policy_states`, the same path imagined observations take.

## RoboCasa setup

Rehearsal does not ship a RoboCasa simulator; bring your own install and point
`paths.robocasa.simulator` (default `models/robocasa/simulator/env.sh`) at a shell script
that prepares its environment. The script is sourced before each simulator starts and must
export `ROBOCASA_PYTHON`, the simulator's interpreter, which needs `robocasa`, `robosuite`,
`gymnasium` and `numpy`. Recording (`--record`, below) also needs `ROBOCASA_RECORDER`, the
path of the install's episode recorder. In-training evaluation also needs the scene cache
(`paths.robocasa.scene_cache`, default `data/robocasa/scene_cache/`), see
[assets.md](assets.md).

Rendering uses EGL. On some GPUs, CUDA work and EGL readback in one process abort after a
while, and so do two renderers on one GPU. Standalone evaluation therefore renders on a
different GPU than it infers on, with one renderer per GPU.

The protocol lives in `embodiments.robocasa.env.eval.simulator` (`configs/embodiment/robocasa.yaml`):

| Key | Default | Meaning |
| --- | --- | --- |
| `env_script` | `${paths.robocasa.simulator}` | The environment script above |
| `split` | `target` | Object and scene split |
| `seed`, `numpy_seed` | 7, 7 | `np.random.seed(numpy_seed)`, then the environment is made with `seed` |
| `replan_steps` | 20 | Actions executed per policy call; must equal `actor.model.num_action_chunks` |
| `tasks` | `null` | The evaluated tasks; `null` takes the configuration's `offline_data.tasks` |
| `episodes` | 50 | Standalone: consecutive resets per task |
| `policy_seed` | 0 | Standalone: `torch.manual_seed` at the start of each task |
| `scene_cache` | `${paths.robocasa.scene_cache}` | In training: the recorded scenes |
| `scenes_per_task` | 50 | In training: scenes `0..N-1` of every task |
| `slots_per_gpu` | 8 | In training: simulators per rollout GPU |
| `episode_attempts` | 3 | In training: runs of an episode whose simulator fails |
| `render` | `last` | In training: `last` renders the cameras only on a chunk's last step (the frame the policy reads); `every` renders every step |

An episode ends on success or at the task's own horizon. Actions are the policy's 12-value
OSC inputs, executed through RoboCasa's `convert_action`, one `env.step` each. Images are
the gym wrapper's vertically flipped frames, the convention of the policy and the offline
recordings. The policy samples in eval mode (deterministic flow steps,
`actor.model.num_steps` of them).

## Standalone evaluation

Set `ROBOCASA_CONFIG` to the name of your local RoboCasa configuration
under `examples/`, without the extension. The following command evaluates its
initial policy. To evaluate a trained policy, pass `--checkpoint` with a matching
`global_step_N` directory.

```bash
.venv/bin/python -m rehearsal.cli.evaluate --config "$ROBOCASA_CONFIG" \
  --infer-gpu 0 --render-gpu 1 --out results/robocasa
```

| Option | Meaning |
| --- | --- |
| `--config` | The configuration whose policy and protocol to use |
| `--checkpoint` | A training checkpoint (`global_step_N`); its `actor/model_state_dict/full_weights.pt` is loaded into the configuration's policy, whose normalization and transforms still come from the initial policy. Without it, the initial policy is evaluated |
| `--out` | A new results directory. We recommend `results/<run>` at the repository root. Git ignores this directory, and the manifest includes model paths and command-line overrides. |
| `--tasks` | A comma-separated subset of the configuration's tasks |
| `--episodes` | Episodes per task (default `env.eval.simulator.episodes`) |
| `--shard I/N` | Evaluate every N-th task starting at I; run one shard per GPU pair |
| `--infer-gpu`, `--render-gpu` | Indices of the GPUs the process sees (within `CUDA_VISIBLE_DEVICES` when set); must differ |
| `--video` | Save one MP4 per episode |
| `--max-steps` | Cap each episode below its horizon (smoke tests only) |
| `--record` | Record every episode and export them as offline data (below) |
| `--embodiment` | Choose the robot to evaluate. A single robot is selected automatically. For several robots, supply a name from `embodiments`. The policy loads all members of the checkpoint. |

Further arguments are Hydra overrides of the configuration. Results are `manifest.json`,
`tasks/<task>/episode_NNN.json` (success, steps, scene layout and style, inference time),
`tasks/<task>/stats.json` and `summary.json`.

Consecutive resets make later scenes depend on earlier episodes, so two runs of the same
policy see the same first scene but not necessarily the same later ones. A small number of
episodes per task leaves wide binomial uncertainty; compare policies on enough episodes.

## Recording as offline data

With `--record`, each episode is also recorded by the simulator install's episode recorder:
the class `RolloutRecorder` in the Python file `ROBOCASA_RECORDER` names. It is built as
`RolloutRecorder(path, metadata=..., env=env)` and called with `begin_step(obs, action,
gym_action, policy_query_step=..., chunk_index=...)` before and `end_step(reward, terminated,
truncated, success)` after every simulator step, then `finish(success=...)` (returning the
written path) or `close()`. Episodes land in `recordings/<task>/episode_NNN.hdf5`: every
pre-action observation, the policy, executed and simulator actions, and the OSC
controller's end-effector targets. After the evaluation the
recordings are exported as a LeRobot v3 dataset in `<out>/dataset`
(`rehearsal/embodiments/robocasa/recording.py`) with the same features, dtypes and column
order as the RoboCasa offline data ([data.md](data.md)), the raw fields kept as
`source.hdf.*`, and one lossless RGB video per camera and episode. The dataset can serve as
`offline_data`. For rubric rewards, also supply windows and rubrics for the new episodes.

## In-training evaluation

- `runner.eval_at_start: true` evaluates before the first update of a run that has not
  evaluated yet.
- `runner.imagined_eval_interval: N` evaluates after every N updates, after the weight sync
  and before the checkpoint, so the checkpoint records the evaluation.

Both settings are off by default. When an evaluation is due, the trainer ranks and the rollout
models sleep. Each policy worker wakes its policy and starts
`slots_per_gpu` simulators that render on its own GPU, and all workers drain one shared
episode queue, longest recorded episodes first. The policy serves its slots one call at a
time. Training resumes when the queue is empty.

**Episodes.** The scene cache holds the recorded rollout scenes the RoboCasa offline data
came from:

| File | Content |
| --- | --- |
| `scene_bank.json.gz` | Each scene's random state before reset, and its random and MuJoCo state after reset |
| `scene_meta/<task>/<scene>.pkl.gz` | Captures that rebuild a scene in one reset (without one, the scene bank's random state is replayed, with retries) |
| `inputs/plan.json`, `inputs/<index>.npz` | Each scene's recorded length and policy states |

Every restored scene must match the recorded random state, MuJoCo state and initial policy
state; a scene that cannot be reproduced raises instead of being replaced. Each episode's
policy seed comes from NumPy `SeedSequence([scene, *task.encode("utf-8")])`.
Each episode has its own random stream, independent of which episodes share the policy.

**Failures.** A simulator that fails is rebuilt and the episode rerun, `episode_attempts`
times in all; an episode that never completes counts as failed. A slot whose simulator
fails to start `episode_attempts` times in a row stops; if every slot stops before the
queue is empty, the evaluation raises and training stops, since that points to a setup problem rather than
a 0% success rate.

**Outputs.** `<log_path>/eval/global_step_N/` holds `episodes.jsonl` (task, scene, success,
steps, horizon, seed, retries, time), `per_task.csv` and `summary.json`. Metrics are logged
at the update count they evaluated: `eval/success_rate`, `eval/<task>/success_rate`,
`eval/episodes`, `eval/failed_episodes`, `eval/simulator_retries`, `eval/steps_mean` and
`perf/eval_time`.

**Resume.** The checkpoint records the tasks, scene counts, scene bank size and
modification time, split, seeds, replan steps, flow steps, seed rule and last
evaluated update. A different evaluation protocol prevents resume. Parallelism,
attempts and render mode may change between runs.

**Reproducibility.** An evaluation reproduces episode by episode in the same environment.
The policy's CPU preprocessing depends on the process's OpenMP thread settings
(`OMP_NUM_THREADS`), so evaluations run with different thread settings are comparable in
success rate, not episode by episode. Evaluation is CPU-bound, about one core per
simulator; size `slots_per_gpu` to the CPUs of each node.
