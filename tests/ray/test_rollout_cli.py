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

"""``rehearsal.cli.rollout`` end to end on an explicitly owned CPU Ray cluster.

Run with ``RAY_ADDRESS`` pointing at a cluster you started for this test with
``tests/`` on its ``PYTHONPATH`` (the workers import the fake models from
``tests/_fakes``); the test never discovers or joins a cluster on its own.
"""

import json
import os

import pytest

pytestmark = pytest.mark.ray
pytest.importorskip("ray")

if "RAY_ADDRESS" not in os.environ:
    pytest.skip("set RAY_ADDRESS to an owned CPU Ray cluster", allow_module_level=True)

from _fakes.recipe import on_defaults, rollout_reward  # noqa: E402

from rehearsal.cli.rollout import run_rollout  # noqa: E402
from rehearsal.embodiment_config import resolve_config  # noqa: E402
from rehearsal.rollout.storage import load_step  # noqa: E402
from rehearsal.training.loop import SavedRollouts  # noqa: E402


def test_rollout_only_runs_and_saves_every_step(tmp_path):
    cfg = on_defaults(
        {
            "embodiments": {"realworld": {}},
            "env": {
                "train": {
                    "env_type": "realworld",
                    "max_imagined_chunks_per_episode": 3,
                }
            },
            "algorithm": {"group_size": 2, "rollout_epoch": 1},
            "world_model_env": {"total_num_envs": 8, "model": {}},
            "reward_model": rollout_reward(),
            "world_model": {"seed": 1},
            "runner": {"logger": {"log_path": str(tmp_path / "logs")}},
            "rollout": {
                "context": {"source": "_fakes.rollout:FakeSource"},
                "steps": 2,
                "workers": 2,
                "save": {"dir": str(tmp_path / "rollouts"), "videos": 1},
            },
        }
    )
    cfg = resolve_config(cfg)
    history = run_rollout(cfg, models="_fakes.rollout:build_models")
    assert [metrics["step"] for metrics in history] == [0, 1]
    assert all(metrics["kept_branches"] == 8 for metrics in history)
    for metrics in history:
        assert metrics["step_s"] == metrics["perf/rollout_time"]
        assert (
            metrics["perf/rollout/branches_per_sec"] == 8 / metrics["perf/rollout_time"]
        )
        assert "perf/rollout/branches_per_gpu_sec" not in metrics
        assert (
            metrics["perf/rollout/wm_router/requests"]
            == metrics["perf/rollout/wm_http/requests"]
        )
    report = json.loads((tmp_path / "logs/deployment.json").read_text())
    assert report["phase"] == "finished"
    assert all("trainer" not in row for row in report["slots"])
    assert {worker["role"] for worker in report["workers"]} == {
        "rollout",
        "world_model",
    }
    assert all(m["perf/rollout/wm_http/sent_bytes"] > 0 for m in history)
    lines = (tmp_path / "rollouts/rollout_metrics.jsonl").read_text().splitlines()
    assert [json.loads(line)["step"] for line in lines] == [0, 1]
    for file in ("config.yaml", "config.realworld.yaml"):
        assert (tmp_path / "rollouts" / file).is_file()
    replay = SavedRollouts(tmp_path / "rollouts", embodiments=("realworld",))
    for step in (0, 1):
        samples = load_step(tmp_path / "rollouts", step)
        assert [s.uid for s in replay.generate(step).samples] == [
            s.uid for s in samples
        ]
        assert [s.group for s in samples] == [(step, g) for g in range(4) for _ in "ab"]
        assert (tmp_path / f"rollouts/step_00000{step}/rank_001/branches.mp4").exists()


def test_separate_node_rollout_uses_only_remote_wm_endpoints(tmp_path):
    """Four policy slots on one Ray node and four WM slots on the other."""
    import ray
    from _fakes.rollout import rollout_cfg

    ray.init(address=os.environ["RAY_ADDRESS"])
    try:
        cpus = [node["Resources"].get("CPU") for node in ray.nodes() if node["Alive"]]
    finally:
        ray.shutdown()
    if cpus != [4, 4]:
        pytest.skip("requires two Ray nodes of four CPUs each")
    cfg = rollout_cfg(tmp_path, workers=4, steps=1)
    cfg.rollout.placement.policy = [0, 1, 2, 3]
    cfg.rollout.placement.world_model = [4, 5, 6, 7]
    (metrics,) = run_rollout(cfg, models="_fakes.rollout:build_models")
    report = json.loads((tmp_path / "logs/deployment.json").read_text())
    assert {e["node"] for e in report["world_endpoints"]} == {
        report["slots"][4]["node"]
    }
    assert report["slots"][4]["node"] != report["slots"][0]["node"]
    assert report["routes"] == [[0, 1, 2, 3]] * 4
    assert metrics["kept_branches"] == 8
    assert (
        metrics["perf/rollout/wm_router/branches"]
        == metrics["perf/rollout/wm_http/branches"]
    )
    sent, received, remote = (
        metrics["perf/rollout/wm_http/" + key]
        for key in ("sent_bytes", "received_bytes", "cross_node_bytes")
    )
    assert remote == sent + received and sent > 0 and received > 0
