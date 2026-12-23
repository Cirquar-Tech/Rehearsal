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

"""Saved rollouts: samples on disk, exactly as training reads them.

A batch of samples is two files: ``samples.safetensors`` holds every tensor
(policy inputs, actions, logprobs, values, and tensors in metadata) and
``samples.json`` holds the structure, with each tensor replaced by a
reference. Loading gives back equal samples, bit for bit, so a run can train
from a saved rollout (``train_only``) or inspect one offline.

``save_dir/step_<step>/rank_<rank>/`` holds what one rollout worker produced
in one step. Workers write to a staging directory until the manager commits
the step. Training uses :func:`load_replay_step`; the raw readers below
also inspect uncommitted samples.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

from rehearsal.rollout.sample import ChunkStep, Sample

if TYPE_CHECKING:
    from rehearsal.rollout.contexts import GroupOutcome, GroupPlan

FORMAT = "rehearsal_samples_v1"
TENSORS = "samples.safetensors"
INDEX = "samples.json"
STEP_VERSION = 1
MARKER = "_COMMITTED.json"
GROUPS = "groups.json"
_REF = "__tensor__"


class _Packer:
    """Replaces tensors by references and collects them under their names."""

    def __init__(self) -> None:
        self.tensors: dict[str, torch.Tensor] = {}

    def pack(self, value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            name = f"t{len(self.tensors)}"
            # A private, contiguous copy: safetensors refuses shared storage.
            self.tensors[name] = value.detach().cpu().contiguous().clone()
            return {_REF: name}
        if isinstance(value, Mapping):
            return {str(key): self.pack(item) for key, item in value.items()}
        if isinstance(value, list | tuple):
            return [self.pack(item) for item in value]
        if value is None or isinstance(value, bool | int | float | str):
            return value
        if isinstance(value, np.ndarray):
            return self.pack(torch.from_numpy(np.ascontiguousarray(value)))
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot save a {type(value).__name__} in a sample.")


def _unpack(value: Any, tensors: Mapping[str, torch.Tensor]) -> Any:
    if isinstance(value, dict):
        if set(value) == {_REF}:
            return tensors[value[_REF]]
        return {key: _unpack(item, tensors) for key, item in value.items()}
    if isinstance(value, list):
        return [_unpack(item, tensors) for item in value]
    return value


def _sample_tree(sample: Sample) -> dict[str, Any]:
    return {
        "uid": sample.uid,
        "embodiment": sample.embodiment,
        "group": list(sample.group),
        "member": sample.member,
        "task_id": sample.task_id,
        "bootstrap_value": sample.bootstrap_value,
        "metadata": sample.metadata,
        "steps": [
            {
                "policy_inputs": step.policy_inputs,
                "actions": step.actions,
                "logprob": step.logprob,
                "value": step.value,
                "reward": step.reward,
                "terminated": step.terminated,
                "truncated": step.truncated,
                "policy_version": step.policy_version,
                "reward_valid": step.reward_valid,
            }
            for step in sample.steps
        ],
    }


def _sample_from_tree(tree: Mapping[str, Any]) -> Sample:
    return Sample(
        uid=tree["uid"],
        group=tuple(tree["group"]),
        member=int(tree["member"]),
        task_id=int(tree["task_id"]),
        bootstrap_value=tree["bootstrap_value"],
        metadata=tree["metadata"],
        steps=[ChunkStep(**step) for step in tree["steps"]],
        embodiment=tree["embodiment"],
    )


def save_samples(
    directory: str | Path,
    samples: Sequence[Sample],
    *,
    info: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``samples`` (and JSON-safe ``info``) into ``directory``.

    The files appear complete or not at all: each is written under a
    temporary name and renamed.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    packer = _Packer()
    index = {
        "format": FORMAT,
        "info": dict(info or {}),
        "samples": [packer.pack(_sample_tree(sample)) for sample in samples],
    }
    tensors_tmp = directory / f".{TENSORS}.tmp"
    index_tmp = directory / f".{INDEX}.tmp"
    save_file(packer.tensors, str(tensors_tmp), metadata={"format": FORMAT})
    index_tmp.write_text(json.dumps(index))
    os.replace(tensors_tmp, directory / TENSORS)
    os.replace(index_tmp, directory / INDEX)
    return directory


def load_samples(directory: str | Path) -> tuple[list[Sample], dict[str, Any]]:
    """Load samples and their metadata."""
    directory = Path(directory)
    index = json.loads((directory / INDEX).read_text())
    if not isinstance(index, dict) or index.get("format") != FORMAT:
        raise ValueError(f"{directory} does not hold {FORMAT} samples.")
    tensors = load_file(str(directory / TENSORS))
    samples = [_sample_from_tree(_unpack(tree, tensors)) for tree in index["samples"]]
    return samples, index["info"]


def step_path(root: str | Path, step: int) -> Path:
    """The published directory of a step."""
    return Path(root) / f"step_{int(step):06d}"


def rank_directory(directory: Path, rank: int) -> Path:
    return directory / f"rank_{int(rank):03d}"


def step_directory(root: str | Path, step: int, rank: int) -> Path:
    """Where to inspect rollout worker ``rank``'s samples of step ``step``."""
    return rank_directory(step_path(root, step), rank)


def stage_step(target: Path) -> Path:
    """A fresh sibling of the final step, shared by the manager and workers."""
    target.parent.mkdir(parents=True, exist_ok=True)
    return Path(
        tempfile.mkdtemp(
            dir=target.parent.absolute(),
            prefix=f".{target.name}.",
            suffix=".incomplete",
        )
    )


def _check_ranks(directory: Path, count: int) -> None:
    expected = {rank_directory(directory, rank) for rank in range(count)}
    actual = set(directory.glob("rank_*"))
    if not expected or actual != expected:
        missing = sorted(path.name for path in expected - actual)
        extra = sorted(path.name for path in actual - expected)
        raise ValueError(
            f"Wrong rollout ranks in {directory}: missing {missing}, extra {extra}."
        )
    for path in expected:
        for name in (INDEX, TENSORS):
            if not (path / name).is_file():
                raise ValueError(f"Missing rollout file {path / name}.")


def commit_step(
    staging: Path,
    target: Path,
    step: int,
    shares: Sequence[Sequence[GroupPlan]],
    outcomes: Sequence[GroupOutcome],
) -> None:
    """Publish the reviewed step by one rename, without reading any tensors."""
    _check_ranks(staging, len(shares))
    groups = []
    for outcome in outcomes:
        plan = outcome.plan
        row = {
            "group_id": list(plan.group_id),
            "anchor": plan.anchor.key,
            "embodiment": plan.anchor.embodiment,
            "task": plan.anchor.task,
            "seeds": list(plan.seeds),
            "tags": dict(plan.tags),
            "scores": list(outcome.scores),
            "ends": [end.value for end in outcome.ends],
            "dropped": outcome.dropped,
        }
        groups.append(row)
    ranks = [
        {"rank": rank, "groups": len(plans), "samples": sum(p.size for p in plans)}
        for rank, plans in enumerate(shares)
    ]
    manifest = {"version": STEP_VERSION, "step": step, "ranks": ranks}
    (staging / GROUPS).write_text(json.dumps(groups, indent=1))
    (staging / MARKER).write_text(json.dumps(manifest, indent=1))
    staging.rename(target)


def _read_replay(directory: Path, step: int) -> tuple[list[Sample], dict[str, int]]:
    if not (directory / MARKER).is_file():
        raise ValueError(f"Not a committed rollout step (missing {MARKER}).")
    manifest = json.loads((directory / MARKER).read_text())
    if manifest["version"] != STEP_VERSION or manifest["step"] != step:
        raise ValueError("Wrong rollout step or format version.")
    ranks = manifest["ranks"]
    _check_ranks(directory, len(ranks))
    groups = json.loads((directory / GROUPS).read_text())
    dropped = {tuple(row["group_id"]): row["dropped"] for row in groups}
    kept = []
    holders = {}
    for record in ranks:
        rank = record["rank"]
        samples, _ = load_samples(rank_directory(directory, rank))
        if len(samples) != record["samples"]:
            raise ValueError(f"Wrong sample count for rank {rank}.")
        for sample in samples:
            holders[sample.uid] = rank
            if dropped[sample.group] is None:
                kept.append(sample)
    return kept, holders


def load_replay_step(
    root: str | Path, step: int
) -> tuple[list[Sample], dict[str, int]] | None:
    """The committed step's kept samples and original workers, or no further step."""
    root = Path(root)
    directory = step_path(root, step)
    if directory.exists():
        try:
            return _read_replay(directory, step)
        except (OSError, ValueError, TypeError, KeyError, SafetensorError) as exc:
            raise ValueError(f"Invalid rollout step {directory}: {exc}") from exc
    # Only scan for gaps and interrupted writes when a step is missing.
    if any(root.glob(f".{directory.name}.*.incomplete")):
        raise ValueError(f"Rollout step {directory} is incomplete.")
    for path in root.iterdir():
        match = re.fullmatch(r"\.?step_(\d+)(?:\..+\.incomplete)?", path.name)
        if match and int(match[1]) > step:
            raise ValueError(f"Missing rollout step {directory} before {path.name}.")
    return None


def load_step_by_worker(root: str | Path, step: int) -> dict[int, list[Sample]]:
    """Every worker's samples of one saved step, by worker rank, in rank order."""
    step_root = step_path(root, step)
    directories = sorted(step_root.glob("rank_*"))
    if not directories:
        raise FileNotFoundError(f"No saved rollout under {step_root}.")
    return {
        int(directory.name.removeprefix("rank_")): load_samples(directory)[0]
        for directory in directories
    }


def load_step(root: str | Path, step: int) -> list[Sample]:
    """Every worker's samples of one saved step, in rank order."""
    return [
        sample
        for samples in load_step_by_worker(root, step).values()
        for sample in samples
    ]
