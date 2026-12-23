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

"""Committed checkpoints of the training loop.

A checkpoint is the directory ``<root>/global_step_<N>``:

- ``actor/dcp_checkpoint``: the trainer's sharded model and optimizer state;
- ``actor/model_state_dict/full_weights.pt``: the full policy weights, for
  evaluation and upload;
- ``state.json``: the step count, the rollout side's state (the context
  sampler's, tied to its anchors) and, with simulator evaluation, its
  protocol settings and last evaluated step;
- ``_COMMITTED.json``: written last.

It is written under ``global_step_<N>.incomplete`` and renamed once complete,
so a directory named ``global_step_<N>`` is always whole; only such a
directory with its marker can be resumed from.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rehearsal.ray.pool import WorkerPool

MARKER = "_COMMITTED.json"
STATE = "state.json"
STATE_VERSION = 2
FULL_WEIGHTS = "actor/model_state_dict/full_weights.pt"


def checkpoint_dir(root: str | Path, step: int) -> Path:
    return Path(root) / f"global_step_{int(step)}"


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())


def save_checkpoint(
    root: str | Path,
    step: int,
    trainers: WorkerPool,
    *,
    rollout_state: Mapping[str, Any],
    evaluation_state: Mapping[str, Any] | None = None,
) -> Path:
    """Write and commit the checkpoint after ``step`` updates.

    Raises:
        FileExistsError: The checkpoint exists; nothing is overwritten.
    """
    final = checkpoint_dir(root, step)
    if final.exists():
        raise FileExistsError(f"Checkpoint {final} exists and is not overwritten.")
    staging = final.with_name(final.name + ".incomplete")
    if staging.exists():
        # Left by a run that died while saving; it was never committed.
        shutil.rmtree(staging)
    (staging / "actor").mkdir(parents=True)
    count = len(trainers)
    trainers.each("save", [(str(staging / "actor"),)] * count)
    trainers.each("save_full_weights", [(str(staging / FULL_WEIGHTS),)] * count)
    state: dict[str, Any] = {
        "version": STATE_VERSION,
        "global_step": int(step),
        "rollout": dict(rollout_state),
    }
    if evaluation_state is not None:
        state["evaluation"] = dict(evaluation_state)
    _write_json(staging / STATE, state)
    _write_json(staging / MARKER, {"global_step": int(step), "components": ["actor"]})
    os.replace(staging, final)
    return final


def load_checkpoint(directory: str | Path, trainers: WorkerPool) -> dict[str, Any]:
    """Restore the trainers from a committed checkpoint; returns its state
    (``global_step``, ``rollout``, and ``evaluation`` if the run evaluated).

    Raises:
        ValueError: The directory is not a committed checkpoint.
    """
    directory = Path(directory)
    if not (directory / MARKER).is_file():
        raise ValueError(f"{directory} is not a committed checkpoint.")
    state = json.loads((directory / STATE).read_text(encoding="utf-8"))
    if state.get("version") != STATE_VERSION:
        raise ValueError(
            f"{directory} has an incompatible checkpoint format. Start a new run."
        )
    trainers.each("load", [(str(directory / "actor"),)] * len(trainers))
    return state
