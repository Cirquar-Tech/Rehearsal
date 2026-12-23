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

"""Placement and actor groups on an explicitly owned CPU Ray cluster.

Run with ``bash scripts/run_ray_tests.sh``, which starts a private cluster for
it and sets ``RAY_ADDRESS``; the test never discovers or joins a cluster on its
own.
"""

import os

import pytest
import torch

pytestmark = pytest.mark.ray
ray = pytest.importorskip("ray")

if "RAY_ADDRESS" not in os.environ:
    pytest.skip("set RAY_ADDRESS to an owned CPU Ray cluster", allow_module_level=True)

from rehearsal.ray.actor_group import ActorGroup  # noqa: E402
from rehearsal.ray.placement import create_placement  # noqa: E402


@pytest.fixture(scope="module")
def connected():
    ray.init(address=os.environ["RAY_ADDRESS"], namespace="rehearsal-ray-test")
    yield
    ray.shutdown()


@ray.remote
class _Rank:
    def env(self):
        keys = (
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "EXTRA",
        )
        return {key: os.environ.get(key) for key in keys}

    def all_reduce(self, value):
        torch.distributed.init_process_group("gloo")
        tensor = torch.tensor([float(value)])
        torch.distributed.all_reduce(tensor)
        torch.distributed.destroy_process_group()
        return float(tensor)


def test_bundles_are_ordered_and_actors_get_the_distributed_env(connected):
    placement = create_placement(4, bundle={"CPU": 1})
    try:
        assert sorted(b.index for b in placement.bundles) == [0, 1, 2, 3]
        group = ActorGroup(
            _Rank, placement, placement.bundles[:3], num_cpus=1, env={"EXTRA": "x"}
        )
        envs = ray.get(group.call("env"))
        assert [env["RANK"] for env in envs] == ["0", "1", "2"]
        assert {env["WORLD_SIZE"] for env in envs} == {"3"}
        assert {env["EXTRA"] for env in envs} == {"x"}
        assert len({(env["MASTER_ADDR"], env["MASTER_PORT"]) for env in envs}) == 1
        # Every rank joins one gloo job through the env:// rendezvous.
        sums = ray.get(group.call_each("all_reduce", [((r,), {}) for r in range(3)]))
        assert sums == [3.0, 3.0, 3.0]
        group.kill()
    finally:
        placement.remove()
