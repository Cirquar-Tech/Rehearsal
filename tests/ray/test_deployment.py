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


"""The two inference pools are independent of which slots they share."""

from types import SimpleNamespace

import pytest
from _fakes.recipe import on_defaults

from rehearsal.ray.deployment import layout
from rehearsal.ray.placement import Bundle


def deployment_config(options):
    return on_defaults(
        {
            "embodiments": {"realworld": {"env": {"train": {"env_type": "realworld"}}}},
            **options,
        }
    )


def devices(n, width=8):
    return [
        Bundle(i, f"10.1.0.{i // width + 1}", (str(i % width),), str(i // width))
        for i in range(n)
    ]


def test_default_reserves_physical_slots_once(monkeypatch):
    cfg = deployment_config({"actor": {"ranks": 32}})
    plan = layout(cfg, 32, training=True, colocated=True)
    assert plan.policy == plan.world_model == plan.trainers == tuple(range(32))
    assert plan.trainer_nodes(devices(32)) == tuple(b.node for b in devices(32))
    local_pools = [list(range(i // 8 * 8, i // 8 * 8 + 8)) for i in range(32)]
    assert plan.routes(devices(32)) == local_pools
    monkeypatch.setattr(
        "rehearsal.ray.deployment.create_placement",
        lambda count, **kw: (count, kw["bundle"]),
    )
    assert plan.reserve(32, 10) == (32, {"CPU": 3, "GPU": 1})
    seen = []

    def actor(cls, placement, bundles, **kwargs):
        seen.append((cls, bundles, kwargs["num_gpus"]))
        return SimpleNamespace(actors=[])

    monkeypatch.setattr("rehearsal.ray.deployment.ActorGroup", actor)
    monkeypatch.setattr(
        "rehearsal.rollout.manager.RolloutManager",
        lambda policies, group, **kwargs: kwargs["routes"],
    )
    from rehearsal.ray.deployment import rollout_groups

    routes = rollout_groups(cfg, "test", plan, SimpleNamespace(bundles=devices(32)), [])
    assert routes == local_pools
    assert seen[0][0] is not seen[1][0]
    assert seen[0][1] == seen[1][1] == devices(32)
    assert [g[2] for g in seen] == [0.25, 0.25]


def test_split_keeps_all_32_trainers_and_local_routes():
    policy = [i for i in range(32) if i % 8 < 2]
    wm = [i for i in range(32) if i not in policy]
    cfg = deployment_config(
        {"rollout": {"placement": {"policy": policy, "world_model": wm}}}
    )
    plan = layout(cfg, 32, training=True, colocated=True)
    assert plan.policy == tuple(policy)
    assert plan.slots == len(plan.trainers) == 32
    assert plan.inference_roles == 1
    assert plan.routes(devices(32)) == [
        list(range(i // 2 * 6, i // 2 * 6 + 6)) for i in range(8)
    ]


def test_partial_overlap_routes_every_replica():
    cfg = deployment_config(
        {"rollout": {"placement": {"policy": [0, 2], "world_model": [0, 1, 2, 3]}}}
    )
    plan = layout(cfg, 4, training=False)
    assert plan.routes(devices(4)) == [[0, 1, 2, 3], [0, 1, 2, 3]]
    assert plan.routes(devices(4, 2)) == [[0, 1], [2, 3]]
    assert plan.routes(devices(4, 1)) == [[0, 1], [2, 3]]


def test_disjoint_trainers_and_saved_data():
    cfg = deployment_config(
        {
            "actor": {"ranks": 2},
            "weight_syncer": {"type": "tensors"},
            "rollout": {"workers": 2},
        }
    )
    plan = layout(cfg, 4, training=True)
    assert plan.trainers == (0, 1)
    assert plan.policy == plan.world_model == (2, 3)
    assert not plan.shared
    assert plan.trainer_nodes(devices(4)) is None
    cfg.rollout.load_dir = "saved"
    train_only = layout(cfg, 2, training=True)
    assert train_only.policy == train_only.world_model == ()
    assert train_only.slots == 2
    assert train_only.trainer_nodes(devices(2)) is None


@pytest.mark.parametrize(
    "policy,wm", [([0], [2]), ([0, 0], [1]), ([-1], [0]), ([], [0]), (None, [0])]
)
def test_invalid_slots_rejected_before_reserving(policy, wm):
    cfg = deployment_config(
        {"rollout": {"placement": {"policy": policy, "world_model": wm}}}
    )
    with pytest.raises(ValueError, match="rollout.placement|contiguous"):
        layout(cfg, 4, training=False)


def test_placement_timeout_relinquishes_reservation(monkeypatch):
    from rehearsal.ray import placement

    pg = SimpleNamespace(ready=lambda: object())
    removed = []
    monkeypatch.setattr(placement, "placement_group", lambda *a, **kw: pg)
    monkeypatch.setattr(placement, "remove_placement_group", removed.append)
    monkeypatch.setattr(placement.ray, "available_resources", lambda: {})
    with pytest.raises(TimeoutError, match="reserve"):
        placement.create_placement(2, bundle={"GPU": 1}, timeout_s=0)
    assert removed == [pg]


def test_weight_transport_is_selectable_in_a_real_example():
    from rehearsal.embodiment_config import resolve_config
    from rehearsal.examples import compose_example

    cfg = compose_example(
        "robodojo/toy",
        [
            "actor.ranks=4",
            "rollout.colocated=false",
            "weight_syncer=tensors",
            "rollout.placement.policy=[0,2]",
            "rollout.placement.world_model=[1,3]",
        ],
    )
    assert cfg.weight_syncer.type == "tensors"
    assert layout(resolve_config(cfg), 8, training=True).world_model == (5, 7)


def _serving(tmp_path, *, dp=1, reward=(), pp=1):
    from _fakes.rollout import rollout_cfg

    cfg = rollout_cfg(tmp_path, srt=True)
    cfg.embodiments.realworld.world_model_env.model.model_type = "saros"
    cfg.rollout.placement.world_model_gpus_per_engine = dp
    if reward:
        cfg.rollout.placement.reward_mode = "dedicated"
        cfg.rollout.placement.reward_slots = list(reward)
    cfg.embodiments.realworld.reward_model.server.gpus_per_server = pp
    cfg.embodiments.realworld.reward_model.server.options.engine_args.pp_size = pp
    return cfg


@pytest.mark.parametrize(
    ("dp", "reserved", "pp", "ranks", "engines"),
    [(2, 0, 1, 32, 12), (1, 1, 1, 28, 20), (2, 2, 2, 24, 8), (6, 0, 1, 32, 4)],
)
@pytest.mark.parametrize("training", [False, True])
def test_four_node_serving_layout(tmp_path, dp, reserved, pp, ranks, engines, training):
    reward = [i for i in range(32) if i % 8 >= 8 - reserved]
    cfg = _serving(tmp_path, dp=dp, reward=reward, pp=pp)
    policy = [i for i in range(ranks) if i % (8 - reserved) < 2]
    cfg.rollout.placement.policy = policy
    cfg.rollout.placement.world_model = [i for i in range(ranks) if i not in policy]
    plan = layout(cfg, 32, training=training, colocated=training)
    bundles = devices(32)
    plan.check_devices(bundles)
    assert plan.slots == 32
    assert plan.reward == tuple(reward)
    assert not set(reward).intersection(plan.trainers + plan.policy + plan.world_model)
    assert len(plan.trainers) == (ranks if training else 0)
    assert plan.policy_home == (tuple(policy) if training else None)
    trainer_nodes = tuple(b.node for b in bundles if b.index not in reward)
    assert plan.trainer_nodes(bundles) == (trainer_nodes if training else None)
    assert plan.policy == (0, 1, 8, 9, 16, 17, 24, 25)
    assert len(plan.engines(bundles)) == engines
    assert len(plan.reward_groups(bundles)) == len(reward) // pp
    for rank, route in enumerate(plan.routes(bundles)):
        assert len(route) == engines // 4
        for engine in route:
            assert all(
                bundles[slot].node == bundles[plan.policy[rank]].node
                for slot in plan.engines(bundles)[engine]
            )


def test_rollout_groups_pass_only_their_owned_devices(monkeypatch, tmp_path):
    from rehearsal.ray.deployment import rollout_groups

    cfg = _serving(tmp_path, dp=2, reward=[1, 5], pp=2)
    plan = layout(cfg, 8, training=True, colocated=True)
    seen = []

    def capture(cls, placement, bundles, **kwargs):
        seen.append(([bundle.index for bundle in bundles], kwargs["engine_devices"]))
        return SimpleNamespace(actors=[])

    monkeypatch.setattr("rehearsal.ray.deployment.ActorGroup", capture)
    monkeypatch.setattr(
        "rehearsal.rollout.manager.RolloutManager", lambda cfg, group, **kw: kw
    )
    pools = rollout_groups(cfg, "test", plan, SimpleNamespace(bundles=devices(8)), [])
    assert pools["reward_controllers"] is not None
    # Six shared policy and WM slots (three DP engines) plus two dedicated.
    assert pools["rollout_gpus"] == 8
    assert pools["routes"] == [[0, 1, 2]] * 6
    assert seen == [
        ([0, 2, 3, 4, 6, 7], None),
        ([0, 3, 6], [("0", "2"), ("3", "4"), ("6", "7")]),
        ([1], [("1", "5")]),
    ]


def test_disjoint_training_excludes_dedicated_devices_but_replay_skips_services(
    tmp_path,
):
    cfg = _serving(tmp_path, reward=[0, 4])
    cfg.actor.ranks = 3
    cfg.weight_syncer.type = "tensors"
    plan = layout(cfg, 8, training=True)
    assert plan.trainers == (1, 2, 3)
    assert plan.policy == plan.world_model == (5, 6, 7)
    assert plan.policy_home is None
    cfg.rollout.load_dir = "saved"
    cfg.actor.ranks = None
    replay = layout(cfg, 8, training=True)
    assert replay.trainers == tuple(range(8))
    assert replay.reward == replay.policy == replay.world_model == ()


@pytest.mark.parametrize("slots", [None, [], [1, 1], [-1], [True], [0.5], [8]])
def test_invalid_dedicated_slots_fail_before_reserving(tmp_path, slots):
    cfg = _serving(tmp_path)
    cfg.rollout.placement.reward_mode = "dedicated"
    cfg.rollout.placement.reward_slots = slots
    with pytest.raises(ValueError, match="reward_slots"):
        layout(cfg, 8, training=False)


def test_dedicated_servers_need_a_managed_srt(tmp_path):
    from _fakes.recipe import rollout_reward

    cfg = _serving(tmp_path, reward=[7])
    cfg.embodiments.realworld.reward_model.server.urls = ["http://external:19000"]
    with pytest.raises(ValueError, match="managed SRT"):
        layout(cfg, 8, training=False)
    cfg.embodiments.realworld.reward_model = rollout_reward()
    with pytest.raises(ValueError, match="managed SRT"):
        layout(cfg, 8, training=False)


def test_invalid_dp_or_cross_node_group_rejected_before_worker_start(tmp_path):
    cfg = _serving(tmp_path, dp=2)
    cfg.embodiments.realworld.world_model_env.model.model_type = (
        "_fakes.plugins:CounterBackend"
    )
    with pytest.raises(ValueError, match="supports_data_parallelism"):
        layout(cfg, 8, training=False)
    cfg.embodiments.realworld.world_model_env.model.model_type = "cosmos"
    with pytest.raises(ValueError, match="multiple"):
        layout(cfg, 7, training=False)
    plan = layout(cfg, 8, training=False)
    with pytest.raises(ValueError, match="world-model GPUs"):
        plan.check_devices(devices(8, 3))
    with pytest.raises(ValueError, match="duplicate"):
        plan.check_devices(devices(7) + devices(1))
    cfg = _serving(tmp_path, reward=[3, 7], pp=2)
    with pytest.raises(ValueError, match="reward GPUs"):
        layout(cfg, 8, training=False).check_devices(devices(8, 4))
    cfg = _serving(tmp_path, pp=2)
    with pytest.raises(ValueError, match="reward GPUs"):
        layout(cfg, 8, training=False).check_devices(devices(8, 3))


def test_dp_engine_launch_and_contiguous_port_cleanup(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from rehearsal.serving.sglang.diffusion.launch import DiffusionSpec
    from rehearsal.serving.sglang.launcher import launch
    from rehearsal.utils import ports

    lock = ports.ProcessPortLock(tmp_path)
    monkeypatch.setattr(ports, "NODE_PORTS", lock)
    factory = Mock()
    scheduler = factory.return_value
    scheduler.health.return_value = {"alive": True, "responsive": True}
    scheduler.shutdown.return_value = []
    spec = DiffusionSpec.for_model(
        factory,
        "asset",
        batch_size=3,
        serving={"release_memory": True, "reply_timeout_s": 1, "batching_delay_ms": 1},
    )
    handle = launch(spec.with_replicas(3))
    try:
        kwargs = factory.call_args.kwargs
        assert kwargs["gpu"] == 0 and kwargs["dp_size"] == 3
        assert kwargs["batching_max_size"] == 3
        args = kwargs["server_args"]
        assert args["strict_ports"]
        reserved = [
            args["port"],
            args["master_port"],
            *(args["scheduler_port"] + i for i in range(3)),
        ]
        assert len(set(reserved)) == 5
        assert all(not lock.acquire(port) for port in reserved)
        handle.wake()
        handle.sleep()
        assert scheduler.sleep.call_count == 2 and scheduler.wake.call_count == 1
    finally:
        handle.close()
    scheduler.shutdown.assert_called_once()
    for port in reserved:
        assert lock.acquire(port)
        lock.release(port)


def test_dp_reports_real_replies_by_pid_and_keeps_branch_order(monkeypatch):
    import asyncio
    from unittest.mock import Mock

    from rehearsal.serving.sglang.diffusion import engine as diffusion

    class Engine(diffusion.SGLangEngine):
        _plugin_module = "test.model"
        _pipeline_name = "test"

        def _build_requests(self, pids):
            return pids

        def _parse_outputs(self, results, pids):
            return results

    backend = Mock()
    backend.max_timeout_s.return_value = 1800
    backend.build_server_args.side_effect = lambda **kw: SimpleNamespace(**kw)
    backend.launch.return_value = [
        SimpleNamespace(pid=pid, is_alive=lambda: True) for pid in (11, 22)
    ]
    replied = []

    async def forward(pid, **kwargs):
        if pid == 22:
            await asyncio.sleep(0.01)
        replied.append(pid)
        return SimpleNamespace(info={"worker_pid": pid})

    backend.make_client.return_value.forward = forward
    monkeypatch.setattr(diffusion, "_process_tree", lambda processes: [])
    monkeypatch.setattr(diffusion, "terminate_process_tree", lambda *args, **kw: [])
    monkeypatch.setattr(diffusion, "_gpu_memory_by_pid", lambda: {11: 256})
    engine = Engine(
        "unused",
        dp_size=2,
        backend=backend,
        server_args={"master_port": 20111, "scheduler_port": 20112},
    )
    try:
        assert engine.server_args.num_gpus == engine.server_args.dp_size == 2
        outputs = engine._serve([22, 11, 11])
        assert replied == [11, 11, 22]
        assert [item.info["worker_pid"] for item in outputs] == [22, 11, 11]
        first, second = engine.deployment()["replicas"]
        assert [first["completed_branches"], second["completed_branches"]] == [2, 1]
        assert [first["gpu_memory_bytes"], second["gpu_memory_bytes"]] == [256, None]
    finally:
        engine.shutdown()


def test_teardown_releases_other_groups_and_reservation_on_failure(monkeypatch):
    from rehearsal.ray.deployment import close_deployment

    events = []

    def fail():
        events.append("failure")
        raise RuntimeError("one actor failure")

    monkeypatch.setattr(
        "rehearsal.ray.deployment.ray.shutdown", lambda: events.append("ray")
    )
    manager = SimpleNamespace(shutdown=lambda: events.append("manager"))
    placement = SimpleNamespace(remove=lambda: events.append("reservation"))
    groups = [
        SimpleNamespace(kill=lambda: events.append("trainers")),
        SimpleNamespace(kill=fail),
    ]
    with pytest.raises(RuntimeError, match="actor failure"):
        close_deployment(manager, groups, placement)
    assert events == ["manager", "failure", "trainers", "reservation", "ray"]


def test_contiguous_scheduler_ports_roll_back_a_partial_lease(tmp_path, monkeypatch):
    from contextlib import ExitStack

    from rehearsal.utils import ports

    lock = ports.ProcessPortLock(tmp_path)
    monkeypatch.setattr(ports, "NODE_PORTS", lock)
    monkeypatch.setattr(ports, "port_candidates", lambda *args: [22000, 22001, 22002])
    assert lock.acquire(22002)
    try:
        with pytest.raises(RuntimeError, match="scheduler ports"), ExitStack() as stack:
            ports.engine_server_args(stack, 2)
        for port in (22000, 22001):
            assert lock.acquire(port)
            lock.release(port)
    finally:
        lock.release(22002)
