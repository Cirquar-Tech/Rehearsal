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

"""Reward servers that span a group of rollout workers' GPUs."""

import pytest
from _fakes import rollout as fakes
from _fakes.rollout import rollout_cfg

from rehearsal.ray.pool import LocalWorkers
from rehearsal.rollout.manager import RolloutManager
from rehearsal.rollout.worker import RolloutWorker
from rehearsal.rollout.world_model_worker import WorldModelWorker
from rehearsal.serving.plan import ServingPlan, reward_server_groups

MODELS = "_fakes.rollout:build_endpoint_models"


def test_groups_are_consecutive_gpus_of_one_node():
    placements = [
        {"node": "b", "gpus": "1"},
        {"node": "a", "gpus": "3"},
        {"node": "a", "gpus": "0"},
        {"node": "b", "gpus": "0"},
        {"node": "a", "gpus": "2"},
        {"node": "a", "gpus": "1"},
    ]
    assert reward_server_groups(placements, 2) == [[2, 5], [4, 1], [3, 0]]
    assert reward_server_groups(placements, 1) == [[2], [5], [4], [1], [3], [0]]
    with pytest.raises(ValueError, match="not a multiple"):
        reward_server_groups(placements[:3], 2)


class GroupWorker(RolloutWorker):
    """A worker on GPU ``rank`` of one node whose group server is a fake."""

    def placement(self):
        return {"node": "n0", "gpus": str(self.rank)}

    def start_reward_server(self, gpus):
        if gpus is None:
            return None
        self._group_server = fakes.FakeGroupServer(
            f"http://n0:{9000 + self.rank}", gpus
        )
        return self._group_server.url


def test_device_identity_uses_ray_node_and_visible_uuid(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import ray

    cfg = rollout_cfg(tmp_path, srt=True)
    policy = RolloutWorker(cfg, models=MODELS, rank=0)
    world = WorldModelWorker(cfg, models=MODELS, rank=0)
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    node = "node-a"
    monkeypatch.setattr(
        ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: node)
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-b")
    placements = [policy.placement(), world.placement()]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a")
    placements.append(world.placement())
    node = "node-b"
    placements.append(policy.placement())
    assert reward_server_groups(placements, 1) == [[2], [0], [3]]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(RuntimeError, match="one visible GPU"):
        policy.placement()


def _manager(tmp_path, phase, workers=4):
    cfg = rollout_cfg(tmp_path / phase, srt=True, phases=fakes.PLANS[phase])
    cfg.embodiments.realworld.reward_model.server.gpus_per_server = 2
    fakes.EVENTS.clear()
    pool = LocalWorkers(
        [GroupWorker(cfg, models=MODELS, rank=r) for r in range(workers)]
    )
    manager = RolloutManager(cfg, pool)
    manager.init_workers()
    return manager, pool


@pytest.mark.parametrize("phase", ["inline", "after_generation"])
def test_a_group_shares_its_first_workers_server(tmp_path, phase):
    manager, pool = _manager(tmp_path, phase)
    try:
        endpoints = [worker.models.endpoint for worker in pool.workers]
        assert [e.urls for e in endpoints] == [
            ("http://n0:9000",),
            ("http://n0:9000",),
            ("http://n0:9002",),
            ("http://n0:9002",),
        ]
        servers = [w._group_server for w in pool.workers]
        assert servers[0].gpus == "0,1" and servers[2].gpus == "2,3"
        assert servers[1] is None and servers[3] is None
        result = manager.generate(0)
        assert result.samples
        first_rollout = fakes.EVENTS.index("world_model.rollout")
        # Every server woke before any branch was generated (and scored).
        wakes = [i for i, e in enumerate(fakes.EVENTS) if e == "reward.reload"]
        if phase == "inline":
            assert len(wakes) == 4 and max(wakes) < first_rollout
            assert "perf/rollout/generation/wake_time" in result.metrics
        else:
            assert len(wakes) == 4
            assert min(wakes) > max(
                i for i, e in enumerate(fakes.EVENTS) if e == "world_model.rollout"
            )
    finally:
        manager.shutdown()
    assert all(s.stopped for s in servers if s is not None)


def test_a_started_server_stops_even_if_init_never_ran(tmp_path):
    cfg = rollout_cfg(tmp_path, srt=True)
    worker = GroupWorker(cfg, models=MODELS, rank=0)
    worker.start_reward_server("0,1")
    server = worker._group_server
    worker.shutdown()
    assert server.stopped


class WorldHost(WorldModelWorker):
    def __init__(self, cfg, *, node, gpu):
        super().__init__(cfg, models=MODELS, rank=gpu)
        self.node = node

    def placement(self):
        return {"node": self.node, "gpus": str(self.rank)}

    def start_reward_server(self, gpus):
        if gpus is None:
            return None
        self._group_server = fakes.FakeGroupServer(
            f"http://{self.node}:{9000 + self.rank}", gpus
        )
        return self._group_server.url


@pytest.mark.parametrize("width", [1, 2])
def test_reward_groups_span_union_of_devices_and_world_only_nodes(tmp_path, width):
    cfg = rollout_cfg(tmp_path, srt=True, phases=fakes.PLANS["after_generation"])
    cfg.embodiments.realworld.reward_model.server.gpus_per_server = width
    policies = [GroupWorker(cfg, models=MODELS, rank=i) for i in range(2)]
    # n0 is shared, n1 only serves world models. There are four distinct
    # GPUs, even though five actors participate.
    replicas = [
        WorldHost(cfg, node="n0", gpu=0),
        WorldHost(cfg, node="n1", gpu=0),
        WorldHost(cfg, node="n1", gpu=1),
    ]
    manager = RolloutManager(
        cfg, LocalWorkers(policies), world_models=LocalWorkers(replicas)
    )
    manager.init_workers()
    try:
        assert replicas[0]._group_server is None
        servers = [
            w._group_server for w in policies + replicas if w._group_server is not None
        ]
        assert len(servers) == 4 // width
        routes = {url for worker in policies for url in worker.models.endpoint.urls}
        assert routes == {s.url for s in servers}
        assert manager.generate(0).samples
        assert all(server.events == ["wake", "sleep"] for server in servers)
    finally:
        manager.shutdown()
    assert all(server.stopped for server in servers)


def test_external_reward_servers_are_never_managed(tmp_path):
    cfg = rollout_cfg(tmp_path, srt=True)
    cfg.embodiments.realworld.reward_model.server.urls = ["http://external:9080"]
    policy = GroupWorker(cfg, models=MODELS, rank=0)
    wm = WorldHost(cfg, node="n1", gpu=0)
    manager = RolloutManager(
        cfg, LocalWorkers([policy]), world_models=LocalWorkers([wm]), rollout_gpus=2
    )
    manager.init_workers()
    try:
        assert manager.serving_plan is None
        assert policy.models.endpoint.urls == ("http://external:9080",)
        assert policy._group_server is wm._group_server is None
        assert "perf/rollout/branches_per_gpu_sec" not in manager.generate(0).metrics
    finally:
        manager.shutdown()


def test_uneven_policy_counts_keep_all_local_servers_on_their_nodes():
    placements = [
        {"node": str(node), "gpus": str(gpu)}
        for node, count in enumerate((1, 2, 3, 2))
        for gpu in range(count)
    ]
    placements += [
        {"node": str(node), "gpus": str(gpu)} for node in range(4) for gpu in range(8)
    ]
    plan = ServingPlan.for_srt(placements, 8, 1)
    assert len({host for row in plan.routes for host in row}) == 32
    for rank, row in enumerate(plan.routes):
        assert all(placements[host]["node"] == placements[rank]["node"] for host in row)


def test_each_server_is_ready_while_clients_run_their_hooks(tmp_path, monkeypatch):
    manager, pool = _manager(tmp_path, "after_generation")
    servers = [w._group_server for w in pool.workers if w._group_server is not None]
    transitions = []

    def hook(action):
        def check():
            assert all(s.events[-1] == "wake" for s in servers)
            transitions.append(action)

        return check

    for worker in pool.workers:
        monkeypatch.setattr(worker.models.reward, "reload", hook("resume"))
        monkeypatch.setattr(worker.models.reward, "offload", hook("release"))
    try:
        for step in (0, 1):
            manager.generate(step)
            manager.sleep()
        assert transitions == (["resume"] * 4 + ["release"] * 4) * 2
    finally:
        manager.shutdown()


def test_one_failed_host_unwinds_already_started_groups(tmp_path, monkeypatch):
    cfg = rollout_cfg(tmp_path, srt=True)
    workers = [GroupWorker(cfg, models=MODELS, rank=r) for r in range(2)]
    manager = RolloutManager(cfg, LocalWorkers(workers))
    launched = []

    def fail(gpus):
        launched.append(workers[0]._group_server)
        raise RuntimeError("second server failed")

    monkeypatch.setattr(workers[1], "start_reward_server", fail)
    with pytest.raises(RuntimeError, match="second server failed"):
        manager.init_workers()
    assert launched[0].stopped
    assert workers[0]._group_server is None


@pytest.fixture
def managed_hosts(monkeypatch):
    """Exercise the real host's SRT spec, substituting only the launcher."""
    import ray

    servers = []

    def launch(spec):
        url = f"http://n0:{9000 + len(servers)}"
        server = fakes.FakeGroupServer(url, spec.gpus)
        server.endpoint = url
        server.spec = spec
        server.health = lambda: not server.stopped
        server.deployment = lambda: {"url": url, "gpus": spec.gpus}
        servers.append(server)
        return server

    monkeypatch.setattr(ray.util, "get_node_ip_address", lambda: "n0")
    monkeypatch.setattr("rehearsal.rollout.models.launch", launch)
    return servers


def _controllers(cfg, nodes):
    from rehearsal.rollout.models import RewardController

    class Controller(RewardController):
        def placement(self):
            return {"node": nodes[self.rank], "gpus": str(6 + self.rank)}

    return LocalWorkers(
        [Controller(cfg, models=MODELS, rank=i) for i in range(len(nodes))]
    )


@pytest.mark.parametrize("phase", ["inline", "after_generation"])
def test_resident_reward_pool_stays_up_across_training(tmp_path, managed_hosts, phase):
    cfg = rollout_cfg(tmp_path, srt=True, phases=fakes.PLANS[phase])
    cfg.rollout.placement.reward_mode = "dedicated"
    cfg.rollout.placement.reward_slots = [6, 7]
    clients = [GroupWorker(cfg, models=MODELS, rank=i) for i in range(2)]
    controllers = _controllers(cfg, ("n0", "n0"))
    manager = RolloutManager(cfg, LocalWorkers(clients), reward_controllers=controllers)
    try:
        manager.init_workers()
        assert manager.serving_plan is None
        assert all(worker._group_server is None for worker in clients)
        assert [host.gpus for host in managed_hosts] == ["6", "7"]
        assert all(not host.spec.release_memory for host in managed_hosts)
        for worker in clients:
            assert worker.models.endpoint.urls == tuple(
                host.url for host in managed_hosts
            )
        for step in range(2):
            assert manager.generate(step).samples
            manager.sleep()
            assert all(host.health() and not host.events for host in managed_hosts)
        managed_hosts[1].stopped = True
        with pytest.raises(
            RuntimeError, match="Dedicated reward server 1 is unavailable"
        ):
            manager.generate(2)
    finally:
        manager.shutdown()
    assert all(host.stopped for host in managed_hosts)


def test_dedicated_startup_failure_stops_prior_hosts(
    tmp_path, managed_hosts, monkeypatch
):
    cfg = rollout_cfg(tmp_path, srt=True)
    cfg.rollout.placement.reward_mode = "dedicated"
    cfg.rollout.placement.reward_slots = [6, 7]
    controllers = _controllers(cfg, ("n0", "n1"))

    def fail():
        raise RuntimeError("second controller failed")

    monkeypatch.setattr(controllers.workers[1], "init", fail)
    manager = RolloutManager(
        cfg,
        LocalWorkers([GroupWorker(cfg, models=MODELS, rank=0)]),
        reward_controllers=controllers,
    )
    with pytest.raises(RuntimeError, match="second controller failed"):
        manager.init_workers()
    assert len(managed_hosts) == 1 and managed_hosts[0].stopped


@pytest.mark.parametrize("width", [1, 2])
def test_dp_host_can_own_multiple_colocated_servers(tmp_path, managed_hosts, width):
    cfg = rollout_cfg(tmp_path, srt=True, phases=fakes.PLANS["after_generation"])
    cfg.embodiments.realworld.reward_model.server.gpus_per_server = width

    class Policy(RolloutWorker):
        def placement(self):
            return {"node": "n0", "gpus": "0"}

    class Engine(WorldModelWorker):
        def placement(self):
            return {"node": "n0", "gpus": "0,1,2,3"}

    client = Policy(cfg, models=MODELS, rank=0)
    wm = Engine(cfg, models=MODELS, rank=0)
    manager = RolloutManager(
        cfg, LocalWorkers([client]), world_models=LocalWorkers([wm])
    )
    try:
        manager.init_workers()
        assert [server.gpus for server in managed_hosts] == (
            ["0", "1", "2", "3"] if width == 1 else ["0,1", "2,3"]
        )
        assert all(server.spec.release_memory for server in managed_hosts)
        assert client.models.endpoint.urls == tuple(
            server.url for server in managed_hosts
        )
        assert manager.generate(0).samples
        assert all(server.events == ["wake", "sleep"] for server in managed_hosts)
    finally:
        manager.shutdown()
    assert all(server.stopped for server in managed_hosts)


def test_worker_masks_engine_before_cuda_initialization(tmp_path, monkeypatch):
    import os

    import torch

    cfg = rollout_cfg(tmp_path)
    cfg.rollout.placement.world_model_gpus_per_engine = 2
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1")
    monkeypatch.setenv("REHEARSAL_ENGINE_DEVICES", "GPU-1,GPU-4")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="Cannot bind"):
        WorldModelWorker(cfg, models=MODELS, rank=0)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    worker = WorldModelWorker(cfg, models=MODELS, rank=0)
    assert worker.device_ids == ("GPU-1", "GPU-4")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-1,GPU-4"


def test_deployment_records_processes_without_endpoint_tokens(tmp_path):
    import json
    from types import SimpleNamespace

    from rehearsal.ray.deployment import layout, write_deployment
    from rehearsal.ray.placement import Bundle

    cfg = rollout_cfg(tmp_path)
    cfg.actor.ranks = 1
    slots = layout(cfg, 1, training=True, colocated=True)
    trainers = LocalWorkers(
        [SimpleNamespace(deployment=lambda: {"pid": 101, "rank": 0})]
    )
    placement = SimpleNamespace(bundles=[Bundle(0, "127.0.0.1", ("GPU-1",), "n0")])
    manager = RolloutManager(
        cfg, LocalWorkers([RolloutWorker(cfg, models=MODELS, rank=0)])
    )
    try:
        manager.init_workers()
        endpoint = manager.world_endpoints[0]
        write_deployment(cfg, slots, placement, manager, trainers, phase="ready")
        raw = (tmp_path / "logs" / "deployment.json").read_text()
        assert endpoint.token and endpoint.token not in raw
        assert (
            manager.router.endpoint.token and manager.router.endpoint.token not in raw
        )
        report = json.loads(raw)
        assert report["slots"][0]["trainer"]["pid"] == 101
        assert report["slots"][0]["world_engine"] == 0
        assert report["world_endpoints"][0]["url"] == endpoint.url
        assert report["routes"] == [[0]]
        assert [worker["role"] for worker in report["workers"]] == [
            "rollout",
            "world_model",
        ]
    finally:
        manager.shutdown()
