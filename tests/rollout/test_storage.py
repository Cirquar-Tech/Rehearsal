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

import json

import numpy as np
import pytest
import torch

from rehearsal.rollout.contexts import ContextsExhausted
from rehearsal.rollout.sample import ChunkStep, Sample
from rehearsal.rollout.storage import (
    load_samples,
    load_step,
    load_step_by_worker,
    save_samples,
    step_directory,
)
from rehearsal.training.loop import SavedRollouts


def _sample(uid: str, *, length: int, bootstrap: bool) -> Sample:
    steps = [
        ChunkStep(
            policy_inputs={
                "observation/image": torch.randint(
                    0, 255, (2, 2, 3), dtype=torch.uint8
                ),
                "observation/state": torch.randn(5),
                "nested": {"mask": torch.tensor([True, False])},
            },
            actions=torch.randn(4, 2),
            logprob=torch.randn(()),
            value=torch.randn(()) if bootstrap else None,
            reward=0.1 + chunk / 3,
            terminated=chunk == length - 1 and not bootstrap,
            truncated=False,
            policy_version=7,
            # The first chunk's reward-model verdict was invalid.
            reward_valid=chunk > 0,
        )
        for chunk in range(length)
    ]
    return Sample(
        uid=uid,
        embodiment="realworld",
        group=(3, 1),
        member=1,
        task_id=2,
        steps=steps,
        bootstrap_value=torch.tensor(0.25) if bootstrap else None,
        metadata={
            "anchor": "stack/0@20",
            "tags": {"stage": 1},
            "reward_info": [
                {"final": torch.tensor([1.5]), "label": "ok", "p": np.float32(0.5)}
            ]
            * length,
        },
    )


def _assert_same(saved: Sample, loaded: Sample) -> None:
    assert (loaded.uid, loaded.group, loaded.member, loaded.task_id) == (
        saved.uid,
        saved.group,
        saved.member,
        saved.task_id,
    )
    assert loaded.embodiment == saved.embodiment
    assert loaded.length == saved.length and loaded.end == saved.end
    for a, b in zip(saved.steps, loaded.steps, strict=True):
        for key in ("observation/image", "observation/state"):
            assert torch.equal(a.policy_inputs[key], b.policy_inputs[key])
            assert a.policy_inputs[key].dtype == b.policy_inputs[key].dtype
        assert torch.equal(
            a.policy_inputs["nested"]["mask"], b.policy_inputs["nested"]["mask"]
        )
        assert torch.equal(a.actions, b.actions) and torch.equal(a.logprob, b.logprob)
        assert (a.value is None) == (b.value is None)
        if a.value is not None:
            assert torch.equal(a.value, b.value)
        assert a.reward_valid == b.reward_valid
        assert (a.reward, a.terminated, a.truncated, a.policy_version) == (
            b.reward,
            b.terminated,
            b.truncated,
            b.policy_version,
        )
    if saved.bootstrap_value is None:
        assert loaded.bootstrap_value is None
    else:
        assert torch.equal(saved.bootstrap_value, loaded.bootstrap_value)
    info = loaded.metadata["reward_info"][0]
    assert torch.equal(info["final"], torch.tensor([1.5]))
    assert info["label"] == "ok" and info["p"] == 0.5
    assert loaded.metadata["tags"] == {"stage": 1}


def test_samples_round_trip_bit_for_bit(tmp_path):
    samples = [
        _sample("a", length=2, bootstrap=True),
        _sample("b", length=1, bootstrap=False),
    ]
    directory = save_samples(tmp_path / "x", samples, info={"step": 3})
    loaded, info = load_samples(directory)
    assert info == {"step": 3}
    for saved, back in zip(samples, loaded, strict=True):
        _assert_same(saved, back)
    # Nothing half-written is left behind.
    assert sorted(path.name for path in directory.iterdir()) == [
        "samples.json",
        "samples.safetensors",
    ]


def test_a_step_reads_every_rank_in_order(tmp_path):
    for rank in (1, 0):
        save_samples(
            step_directory(tmp_path, 4, rank),
            [_sample(f"r{rank}", length=1, bootstrap=False)],
        )
    assert [sample.uid for sample in load_step(tmp_path, 4)] == ["r0", "r1"]
    with pytest.raises(FileNotFoundError):
        load_step(tmp_path, 5)
    # Uncommitted legacy data stays inspectable, never a training input.
    with pytest.raises(ValueError, match="committed"):
        SavedRollouts(tmp_path, embodiments=("realworld",)).generate(4)


def _saved_step(root, step=0):
    directory = root / f"step_{step:06d}"
    groups, ranks = [], []
    for rank in (0, 1):
        samples = []
        for member in (0, 1):
            sample = _sample(f"r{rank}{member}", length=1, bootstrap=False)
            sample.group = (step, rank)
            sample.member = member
            samples.append(sample)
        save_samples(
            step_directory(root, step, rank),
            samples,
            info={"step": step, "rank": rank, "groups": 1},
        )
        groups.append({"group_id": [step, rank], "seeds": [1, 2], "dropped": None})
        ranks.append({"rank": rank, "groups": 1, "samples": 2})
    (directory / "groups.json").write_text(json.dumps(groups))
    manifest = {"version": 1, "step": step, "ranks": ranks}
    (directory / "_COMMITTED.json").write_text(json.dumps(manifest))
    return directory


def test_replay_keeps_workers_and_honors_group_filters(tmp_path):
    directory = _saved_step(tmp_path)
    groups = directory / "groups.json"
    rows = json.loads(groups.read_text())
    rows[0]["dropped"] = "same_scores"
    # Filter by group ID, independent of review file order.
    groups.write_text(json.dumps(rows[::-1]))
    assert {
        rank: [s.uid for s in samples]
        for rank, samples in load_step_by_worker(tmp_path, 0).items()
    } == {0: ["r00", "r01"], 1: ["r10", "r11"]}
    rollout = SavedRollouts(tmp_path, embodiments=("realworld",)).generate(0)
    assert [s.uid for s in rollout.samples] == ["r10", "r11"]
    assert rollout.holders == {"r00": 0, "r01": 0, "r10": 1, "r11": 1}


def test_replay_distinguishes_missing_input_gap_and_end(tmp_path):
    replay = SavedRollouts(tmp_path, embodiments=("realworld",))
    with pytest.raises(FileNotFoundError, match="step_000004"):
        replay.generate(4)
    _saved_step(tmp_path, 4)
    replay.generate(4)
    with pytest.raises(ContextsExhausted):
        replay.generate(5)
    _saved_step(tmp_path, 6)
    with pytest.raises(ValueError, match="Missing rollout step .*step_000005"):
        replay.generate(5)


@pytest.mark.parametrize(
    "missing",
    [
        "_COMMITTED.json",
        "groups.json",
        "rank_001",
        "rank_000/samples.json",
        "rank_001/samples.safetensors",
    ],
)
def test_existing_step_with_missing_files_is_not_end_of_replay(tmp_path, missing):
    replay = SavedRollouts(tmp_path, embodiments=("realworld",))
    _saved_step(tmp_path)
    replay.generate(0)
    path = _saved_step(tmp_path, 1) / missing
    path.rename(tmp_path / "removed")
    with pytest.raises(ValueError, match="step_000001"):
        replay.generate(1)


@pytest.mark.parametrize("file", ["samples.json", "samples.safetensors"])
def test_replay_identifies_the_step_with_corrupt_samples(tmp_path, file):
    path = _saved_step(tmp_path) / "rank_000" / file
    path.write_bytes(b"[]")
    with pytest.raises(ValueError, match="Invalid rollout step .*step_000000"):
        SavedRollouts(tmp_path, embodiments=("realworld",)).generate(0)


@pytest.mark.parametrize(
    "file,change,reason",
    [
        ("_COMMITTED.json", lambda m: m.update(version=2), "version"),
        ("rank_001/samples.json", lambda m: m["samples"].pop(), "sample count"),
        (
            "rank_001/samples.json",
            lambda m: m["samples"][0].pop("embodiment"),
            "embodiment",
        ),
        ("groups.json", lambda rows: rows.pop(), r"step_000000.*\(0, 1\)"),
    ],
)
def test_replay_rejects_inconsistent_metadata(tmp_path, file, change, reason):
    path = _saved_step(tmp_path) / file
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=reason):
        SavedRollouts(tmp_path, embodiments=("realworld",)).generate(0)


def test_unsavable_metadata_is_refused(tmp_path):
    sample = _sample("a", length=1, bootstrap=False)
    sample.metadata["object"] = object()
    with pytest.raises(TypeError, match="Cannot save"):
        save_samples(tmp_path, [sample])


def test_mixed_replay_checks_only_kept_rows_by_configured_name(tmp_path):
    from rehearsal.policies.openpi.backend import OpenPIBackend

    directory = _saved_step(tmp_path)
    groups = directory / "groups.json"
    rows = json.loads(groups.read_text())
    rows[0]["dropped"] = "same_scores"
    groups.write_text(json.dumps(rows))
    # Only arm_b was kept. Its position comes from the whole run, never
    # from the robots that happen to be present on this step.
    samples = load_step_by_worker(tmp_path, 0)[1]
    for sample in samples:
        sample.embodiment = "arm_b"
        sample.steps[0].policy_inputs["embodiment"] = torch.tensor(1)

    def read(names):
        save_samples(step_directory(tmp_path, 0, 1), samples)
        return SavedRollouts(
            tmp_path,
            embodiments=names,
            validate_input=OpenPIBackend().validate_replay_input,
        ).generate(0)

    pair = ("arm_a", "arm_b")
    assert [s.uid for s in read(pair).samples] == ["r10", "r11"]
    with pytest.raises(ValueError, match="embodiment index"):
        read(("arm_b", "arm_c"))
    with pytest.raises(ValueError, match="arm_b"):
        read(("arm_a", "arm_c"))


@pytest.mark.parametrize(
    "bad", [None, torch.tensor([1]), torch.tensor(True), torch.tensor(1.0)]
)
def test_openpi_rejects_malformed_replay_routes(bad):
    from rehearsal.policies.openpi.backend import OpenPIBackend

    backend = OpenPIBackend()
    with pytest.raises(ValueError, match="embodiment"):
        backend.validate_replay_input({"embodiment": bad}, 1)
    with pytest.raises(ValueError, match="embodiment"):
        backend.validate_replay_input({}, 0)
    backend.validate_replay_input({"embodiment": torch.tensor(0)}, 0)
