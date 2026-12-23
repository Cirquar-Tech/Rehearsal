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

"""Checks of the offline model-based recipe shared by every embodiment.

Defaults live in the configs (``configs/base.yaml`` and its groups), never
here: the code reads every key a recipe defines as it is.
"""

import torch
from omegaconf.dictconfig import DictConfig

from rehearsal.utils.logging import get_logger

#: ``precision`` spellings (Lightning's and the short ones) -> parameter dtype.
_PRECISION_DTYPES = {
    **dict.fromkeys(("bf16", "bf16-mixed"), torch.bfloat16),
    **dict.fromkeys(("16", "fp16", "16-mixed"), torch.float16),
    **dict.fromkeys(("32", "fp32", "32-true"), torch.float32),
    "null": None,
}


def torch_dtype_from_precision(precision: int | str | None) -> torch.dtype | None:
    """The dtype a model ``precision`` asks a backend to build in; ``None``
    (or ``"null"``) leaves the choice to the backend."""
    if precision is None:
        return None
    key = str(precision)
    if key not in _PRECISION_DTYPES:
        raise ValueError(
            f"Unknown precision {precision!r}; expected one of "
            f"{sorted(_PRECISION_DTYPES)} or null."
        )
    return _PRECISION_DTYPES[key]


def warn_if_run_produces_no_artifacts(runner_cfg: DictConfig) -> None:
    """Warn when a run would finish without a checkpoint or an evaluation.

    A non-positive ``save_interval`` never saves, not even at the last update;
    without ``eval_at_start`` or a positive ``imagined_eval_interval`` nothing
    is evaluated. A recipe that does neither trains for ``max_epochs`` and
    produces neither weights nor success metrics, which is almost always an
    unnoticed config drift rather than an intent.

    Args:
        runner_cfg: The ``cfg.runner`` node.
    """

    saves = runner_cfg.save_interval > 0
    evaluates = runner_cfg.eval_at_start or runner_cfg.imagined_eval_interval > 0
    if saves or evaluates:
        return
    get_logger().warning(
        "runner.save_interval=%s, runner.eval_at_start=false and "
        "runner.imagined_eval_interval=%s, so this run will train for "
        "runner.max_epochs=%s without writing a checkpoint or reporting a "
        "success rate. Set save_interval>0 to keep weights and "
        "imagined_eval_interval>0 to measure the policy.",
        runner_cfg.save_interval,
        runner_cfg.imagined_eval_interval,
        runner_cfg.max_epochs,
    )


def check_world_model(cfg: DictConfig) -> None:
    """The world model's lengths, and the separate reward model's section."""
    for key in ("condition_length", "target_length", "num_images_in_input"):
        if cfg.world_model[key] < 1:
            raise ValueError(f"world_model.{key} must be >= 1.")
    from rehearsal.rewards.config import normalize_reward_model_cfg

    normalize_reward_model_cfg(cfg)


def check_algorithm(cfg: DictConfig) -> None:
    """Check the shared operations requested for this update."""
    algorithm = cfg.algorithm
    if algorithm.normalize_advantages and algorithm.advantage_normalize_scope not in {
        "global",
        "task",
    }:
        raise ValueError(
            "algorithm.advantage_normalize_scope must be 'global' or 'task'."
        )
    if algorithm.reduction not in {"branch_mean", "chunk_mean"}:
        raise ValueError("algorithm.reduction must be 'branch_mean' or 'chunk_mean'.")


def validate_model_based_cfg(cfg: DictConfig, *, training: bool = True) -> DictConfig:
    """Validate a run of one or more named embodiments."""
    from rehearsal.embodiment_config import resolve_config, validate_run

    return validate_run(resolve_config(cfg), training=training)
