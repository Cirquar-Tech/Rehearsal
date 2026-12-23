# Copyright 2026 Cirquar Technologies
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Evaluate a policy in its embodiment's simulator, outside training.

    python -m rehearsal.cli.evaluate --config RECIPE [--checkpoint global_step_N]
        --out DIR [--tasks A,B] [--episodes N] [--shard I/N]
        [--infer-gpu 0] [--render-gpu 1] [--video] [--max-steps N] [--record]
        [--embodiment NAME] [Hydra overrides...]

The policy is the recipe's (``actor.model``), optionally with the weights of
a training checkpoint, built exactly as the rollout worker builds it and
sampled in eval mode. A recipe over several embodiments evaluates its policy
on one of them (``--embodiment``), in that embodiment's simulator. Each task runs ``episodes`` consecutive episodes in one
simulator, following ``env.eval.simulator``: one policy call per
``replan_steps`` actions, until success or the task's horizon. Results match
the reference RoboCasa evaluation's layout: ``tasks/<task>/episode_NNN.json``,
``tasks/<task>/stats.json`` and ``summary.json``.

Inference and rendering use different GPUs: on some GPUs, CUDA work and EGL
readback in one process abort, and so do two renderers on one GPU. Run one
shard per (inference, render) GPU pair; ``--shard I/N`` takes every N-th task.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="rehearsal.cli.evaluate", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument(
        "--config",
        required=True,
        help="name of your run with simulator evaluation configured",
    )
    parser.add_argument("--checkpoint", help="runner checkpoint (global_step_N)")
    parser.add_argument("--out", required=True, type=Path, help="new results directory")
    parser.add_argument("--tasks", help="comma-separated subset of the recipe's tasks")
    parser.add_argument(
        "--episodes", type=int, help="default env.eval.simulator.episodes"
    )
    parser.add_argument("--shard", default="0/1", help="I/N: every N-th task from I")
    gpus = "of the GPUs this process sees (CUDA_VISIBLE_DEVICES, when set)"
    parser.add_argument("--infer-gpu", type=int, default=0, help=f"index {gpus}")
    parser.add_argument("--render-gpu", type=int, default=1, help=f"index {gpus}")
    parser.add_argument("--video", action="store_true", help="save one mp4 per episode")
    parser.add_argument(
        "--max-steps", type=int, help="smoke test: cap each episode below its horizon"
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="record every episode and export them as offline data (DIR/dataset)",
    )
    parser.add_argument(
        "--embodiment",
        help="robot to evaluate (required for multiple robots)",
    )
    args, overrides = parser.parse_known_args(argv)
    index, _, count = args.shard.partition("/")
    if not index.isdigit() or not (count or "1").isdigit():
        parser.error("--shard must be I/N with 0 <= I < N.")
    args.shard = (int(index), int(count or 1))
    if not 0 <= args.shard[0] < args.shard[1]:
        parser.error("--shard must be I/N with 0 <= I < N.")
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive.")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive.")
    if args.infer_gpu == args.render_gpu:
        parser.error("--infer-gpu and --render-gpu must differ.")
    args.overrides = overrides
    return args


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def build_policy(robots: Any, checkpoint: str | None, device: str):
    """The rollout worker's policy, on ``device``, in eval mode."""
    import torch

    from rehearsal.embodiment_config import policy_model_cfg
    from rehearsal.policies import get_policy_backend

    model_cfg = policy_model_cfg(robots, rollout=True)
    backend = get_policy_backend(str(model_cfg.model_type))
    model = backend.build_for_evaluation(model_cfg)
    if checkpoint:
        backend.load_trained_weights(model, checkpoint)
    model = model.to(torch.device(device))
    model.eval()
    return model


def run_task(
    cfg: Any,
    embodiment: Any,
    policy: Any,
    task: str,
    *,
    episodes: int,
    render_gpu: int,
    out: Path,
    video: bool,
    max_steps: int | None = None,
    record: bool = False,
    recordings: list[dict[str, Any]] | None = None,
    task_index: int = 0,
    checkpoint: str | None = None,
) -> dict[str, Any]:
    """Run ``episodes`` consecutive episodes of one task in one simulator."""
    import numpy as np
    import torch
    from omegaconf import OmegaConf

    from rehearsal.core.observation import EMBODIMENTS

    simulator_cfg = cfg.env.eval.simulator
    replan = int(simulator_cfg.replan_steps)
    task_dir = out / "tasks" / task
    task_dir.mkdir(parents=True)
    simulator = embodiment.make_simulator(
        simulator_cfg,
        task,
        render_device=render_gpu,
        log_path=task_dir / "simulator.log",
    )
    torch.manual_seed(int(simulator_cfg.policy_seed))
    successes = 0
    try:
        for episode in range(episodes):
            started = time.monotonic()
            record_path = (
                out / "recordings" / task / f"episode_{episode:03d}.hdf5"
                if record
                else None
            )
            obs, meta = simulator.reset(
                record_path=record_path,
                metadata={
                    "task": task,
                    "episode": episode,
                    "simulator": OmegaConf.to_container(simulator_cfg, resolve=True),
                    "checkpoint": checkpoint,
                    "initial_policy": str(cfg.rollout.model.model_path),
                },
            )
            frames, steps, success = [], 0, False
            infer_seconds, infer_calls = 0.0, 0
            horizon = min(simulator.horizon, max_steps or simulator.horizon)
            while steps < horizon and not success:
                infer_started = time.monotonic()
                with torch.inference_mode():
                    actions, _ = policy.predict_action_batch(
                        env_obs={
                            **obs,
                            "states": embodiment.policy_states(cfg, obs),
                            EMBODIMENTS: [embodiment.name],
                        },
                        mode="eval",
                        compute_values=False,
                    )
                infer_seconds += time.monotonic() - infer_started
                infer_calls += 1
                chunk = torch.as_tensor(actions)[0].reshape(-1, actions.shape[-1])
                if not torch.isfinite(chunk).all():
                    raise ValueError(f"{task} episode {episode}: non-finite actions.")
                obs, result = simulator.step(
                    chunk[:replan],
                    max_steps=min(replan, horizon - steps),
                    frame_every=2 if video else 0,
                )
                steps += result["steps"]
                success = result["success"]
                frames.extend(result["frames"])
            recorded = simulator.finish_episode(success=success)
            if recorded is not None and recordings is not None:
                recordings.append(
                    {"path": str(recorded), "task": task, "task_index": task_index}
                )
            result_record = {
                "task": task,
                "episode": episode,
                "success": success,
                "steps": steps,
                "horizon": simulator.horizon,
                "smoke_steps": max_steps,
                **meta,
                "elapsed_seconds": time.monotonic() - started,
                "infer_calls": infer_calls,
                "inference_ms": 1000 * infer_seconds / infer_calls,
                "completed_at": now(),
            }
            if video and frames:
                import imageio

                path = (
                    task_dir
                    / f"rollout_{episode:03d}_{'success' if success else 'failure'}.mp4"
                )
                imageio.mimwrite(path, [np.asarray(frame) for frame in frames], fps=20)
                result_record["video"] = str(path)
            write_json(task_dir / f"episode_{episode:03d}.json", result_record)
            successes += success
            print(
                f"{task} episode {episode + 1}/{episodes}: "
                f"{'success' if success else 'failure'} in {steps} steps "
                f"({result_record['elapsed_seconds']:.0f}s)",
                flush=True,
            )
    finally:
        simulator.close()
    stats = {
        "task": task,
        "num_episodes": episodes,
        "successes": successes,
        "success_rate": successes / episodes,
        "completed_at": now(),
    }
    write_json(task_dir / "stats.json", stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.out.exists() and any(args.out.iterdir()):
        print(f"Results directory is not empty: {args.out}", file=sys.stderr)
        return 2
    # Both indices count within the caller's CUDA_VISIBLE_DEVICES. The policy
    # runs on the inference GPU here; the simulator child renders on the render
    # GPU, which it names by its physical number.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    physical = visible.split(",") if visible else None
    infer_gpu, render_gpu = (
        (int(physical[args.infer_gpu]), int(physical[args.render_gpu]))
        if physical
        else (args.infer_gpu, args.render_gpu)
    )
    from omegaconf import OmegaConf

    from rehearsal.embodiment_config import (
        EmbodimentConfigs,
        resolve_config,
        validate_policy_configs,
    )
    from rehearsal.embodiments import embodiment_for_cfg
    from rehearsal.examples import compose_example
    from rehearsal.policies import policy_backend

    # Only the policy and the simulator run here; the training assets (data,
    # world model, reward model) need not exist.
    robots = EmbodimentConfigs(
        resolve_config(compose_example(args.config, args.overrides))
    )
    name = args.embodiment
    if name is None and not robots.multiple:
        name = robots.names[0]
    if name not in robots.names:
        print(
            f"--embodiment must choose a member of {args.config}: {list(robots.names)}.",
            file=sys.stderr,
        )
        return 2
    validate_policy_configs(robots, training=False)
    cfg = robots[name]
    import torch

    torch.set_float32_matmul_precision(cfg.runner.float32_matmul_precision)
    embodiment = embodiment_for_cfg(cfg)
    policy_backend(cfg).validate_offline_cfg(cfg, embodiment)
    if cfg.env.eval.simulator.replan_steps != cfg.actor.model.num_action_chunks:
        print(
            "env.eval.simulator.replan_steps must equal actor.model.num_action_chunks.",
            file=sys.stderr,
        )
        return 2
    tasks = embodiment.simulator_tasks(cfg)
    if args.tasks:
        chosen = args.tasks.split(",")
        unknown = sorted(set(chosen) - set(tasks))
        if unknown:
            print(f"Tasks not in {args.config}: {unknown}", file=sys.stderr)
            return 2
        tasks = [task for task in tasks if task in chosen]
    tasks = tasks[args.shard[0] :: args.shard[1]]
    episodes = (
        args.episodes
        if args.episodes is not None
        else int(cfg.env.eval.simulator.episodes)
    )
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(
        args.out / "manifest.json",
        {
            "recipe": args.config,
            "overrides": args.overrides,
            "checkpoint": args.checkpoint,
            "initial_policy": str(cfg.rollout.model.model_path),
            "simulator": OmegaConf.to_container(cfg.env.eval.simulator, resolve=True),
            "policy_steps": int(cfg.actor.model.num_steps),
            "tasks": tasks,
            "episodes": episodes,
            "max_steps": args.max_steps,
            "shard": list(args.shard),
            "infer_gpu": infer_gpu,
            "render_gpu": render_gpu,
            "started_at": now(),
        },
    )
    policy = build_policy(robots, args.checkpoint, f"cuda:{args.infer_gpu}")
    recordings: list[dict[str, Any]] = []
    all_tasks = embodiment.simulator_tasks(cfg)
    results = [
        run_task(
            cfg,
            embodiment,
            policy,
            task,
            episodes=episodes,
            render_gpu=render_gpu,
            out=args.out,
            video=args.video,
            max_steps=args.max_steps,
            record=args.record,
            recordings=recordings,
            task_index=all_tasks.index(task),
            checkpoint=args.checkpoint,
        )
        for task in tasks
    ]
    if args.record:
        dataset = embodiment.export_recordings(
            recordings,
            args.out / "dataset",
            receipt={
                "recipe": args.config,
                "checkpoint": args.checkpoint,
                "initial_policy": str(cfg.rollout.model.model_path),
                "simulator": OmegaConf.to_container(
                    cfg.env.eval.simulator, resolve=True
                ),
                "max_steps": args.max_steps,
            },
        )
        print(f"Recorded episodes exported to {dataset}", flush=True)
    total = sum(item["num_episodes"] for item in results)
    successes = sum(item["successes"] for item in results)
    summary = {
        "tasks": results,
        "num_episodes": total,
        "successes": successes,
        "success_rate": successes / total if total else None,
        "completed_at": now(),
    }
    write_json(args.out / "summary.json", summary)
    print(
        json.dumps(
            {key: summary[key] for key in ("num_episodes", "successes", "success_rate")}
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
