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

"""Native rollout only: imagined rollouts of an example, saved, no training.

    python -m rehearsal.cli.rollout --config-dir examples --config-name <example> \\
        rollout.steps=2 rollout.save.dir=<dir> [rollout.workers=<n>] ...

Independent policy and world-model workers per GPU (``rollout.workers``, by default every GPU Ray
offers) holds the rollout policy, the world model and a reward server; the
manager plans each step's groups, runs them, and every worker saves its
samples under ``rollout.save.dir``. With ``RAY_ADDRESS`` set the run joins
that cluster; otherwise it starts one of its own that stops with it. Metrics go to ``<save dir or log path>/rollout_metrics.jsonl``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import hydra
from omegaconf import OmegaConf

from rehearsal.rollout.worker import DEFAULT_MODELS


def run_rollout(cfg: Any, *, models: str = DEFAULT_MODELS) -> list[dict[str, float]]:
    """Run ``rollout.steps`` steps; returns each step's metrics."""
    import ray

    from rehearsal.cli.ray_session import init_ray
    from rehearsal.embodiment_config import save_configs
    from rehearsal.ray.deployment import (
        close_deployment,
        layout,
        rollout_groups,
        write_deployment,
    )
    from rehearsal.rollout.contexts import ContextsExhausted

    out = Path(str(cfg.rollout.save.dir or cfg.runner.logger.log_path))
    init_ray("rehearsal_ro_")
    placement = manager = None
    groups = []
    history: list[dict[str, float]] = []
    try:
        gpus = int(ray.cluster_resources().get("GPU", 0))
        slots = layout(cfg, gpus, training=False)
        placement = slots.reserve(gpus, cfg.rollout.placement.timeout_seconds)
        slots.check_devices(placement.bundles)
        manager = rollout_groups(cfg, models, slots, placement, groups)
        started = time.perf_counter()
        for info in manager.init_workers():
            print(f"rollout worker {json.dumps(info)}", flush=True)
        print(f"workers ready in {time.perf_counter() - started:.0f}s", flush=True)
        write_deployment(cfg, slots, placement, manager, phase="ready")
        for step in range(int(cfg.rollout.steps)):
            try:
                result = manager.generate(step)
            except ContextsExhausted:
                print(f"No anchors left at step {step}; stopping.", flush=True)
                break
            # Let generate reject an existing step before writing its run configs.
            if step == 0:
                save_configs(cfg, out)
            metrics = {
                "step": step,
                "step_s": result.metrics["perf/rollout_time"],
                "kept_branches": len(result.samples),
                **result.metrics,
            }
            history.append(metrics)
            with open(out / "rollout_metrics.jsonl", "a") as log:
                log.write(json.dumps(metrics) + "\n")
            print(json.dumps(metrics, indent=1, sort_keys=True), flush=True)
        write_deployment(cfg, slots, placement, manager, phase="finished")
    finally:
        close_deployment(manager, groups, placement)
    return history


@hydra.main(version_base="1.1", config_path="../../configs", config_name=None)
def main(cfg) -> None:
    from rehearsal.config import validate_model_based_cfg

    OmegaConf.set_struct(cfg, True)
    cfg = validate_model_based_cfg(cfg, training=False)
    run_rollout(cfg)


if __name__ == "__main__":
    main()
