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

"""Exercise startup, failure unwinding and host-only control without a GPU."""

import asyncio
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
import torch
from _fakes.plugins import CounterBackend
from _fakes.rollout import (
    PLANS,
    A,
    FakeRewardModel,
    FakeWorldModel,
    P,
    context,
    rollout_cfg,
)
from _fakes.sglang_server import FakeSglangServer

from rehearsal.core.reward import RewardSpec, SRTSpec
from rehearsal.core.world_model import BaseWorldModel
from rehearsal.embodiment_config import EmbodimentConfigs
from rehearsal.ray.pool import LocalWorkers, RayWorkers, control
from rehearsal.rewards.sglang import http
from rehearsal.rollout.manager import RolloutManager
from rehearsal.rollout.worker import RolloutWorker
from rehearsal.rollout.world_model_worker import WorldModelWorker
from rehearsal.services import reward_server
from rehearsal.serving.sglang.diffusion.launch import DiffusionSpec
from rehearsal.serving.sglang.launcher import launch


@pytest.fixture
def srt(tmp_path, monkeypatch):
    """Real HTTP control messages. Replace only the child process and its port."""
    server = FakeSglangServer()
    events = []
    process = SimpleNamespace(poll=lambda: None, returncode=None)

    def spawn(command, *, env, **kwargs):
        assert env["CUDA_VISIBLE_DEVICES"] == "0,1"
        assert kwargs["start_new_session"]
        events.append("spawn")
        return process

    def lease(stack):
        stack.callback(events.append, "release port")
        return urlsplit(server.url).port

    monkeypatch.setattr(reward_server, "leased_port", lease)
    monkeypatch.setattr(
        reward_server, "subprocess", SimpleNamespace(Popen=spawn, STDOUT=-2, DEVNULL=-3)
    )
    monkeypatch.setattr(
        reward_server, "stop_process_group", lambda p: events.append("stop")
    )
    section = rollout_cfg(tmp_path, srt=True).embodiments.realworld.reward_model
    section.model.path = "/your/path/models/test"
    section.server.gpus_per_server = 2
    section.server.options.engine_args.pp_size = 2
    spec = reward_server.SRTLaunchSpec(
        section, SRTSpec(3, fp32_lm_head=True), "127.0.0.1", "0,1", tmp_path / "log"
    )
    try:
        yield spec, server, events
    finally:
        server.close()


@pytest.mark.parametrize("weights", [False, True])
def test_only_the_host_controls_srt_residency(srt, weights):
    spec, server, events = srt
    spec.cfg.server.options.release_weights = weights
    handle = launch(spec)
    try:
        assert handle.endpoint == server.url and server.released and handle.sleeping
        handle.sleep()
        server.status = 503
        with pytest.raises(http.SglangRewardError):
            handle.wake()
        assert handle.sleeping
        server.status = 200
        handle.wake()
        handle.wake()
        assert not handle.sleeping and not server.released
        server.status = 503
        with pytest.raises(http.SglangRewardError):
            handle.sleep()
        assert not handle.sleeping
        server.status = 200
        handle.sleep()
        expected = ["kv_cache", "cuda_graph"] + (["weights"] if weights else [])
        assert server.memory_tags == [expected] * 3
    finally:
        handle.close()
        handle.close()
    assert events == ["spawn", "stop", "release port"]
    assert not handle.health()


@pytest.mark.parametrize("failure", ["client", "initial_release"])
def test_srt_cleanup_before_publication(srt, failure, monkeypatch):
    spec, _, events = srt

    def fail(*args, **kwargs):
        raise RuntimeError(failure)

    if failure == "client":
        monkeypatch.setattr(http, "SglangServerClient", fail)
    else:
        monkeypatch.setattr(http.SglangServerClient, "_post", fail)
    with pytest.raises(RuntimeError, match=failure):
        launch(spec)
    assert events == ["spawn", "stop", "release port"]


class Scheduler:
    def __init__(self, *, server_args):
        assert server_args["master_port"] != server_args["scheduler_port"]
        self.events = ["start"]
        self.predictor = FakeWorldModel()

    def rollout(self, request):
        assert self.events[-1] not in {"sleep", "close"}
        return self.predictor.rollout(request)

    def health(self):
        self.events.append("ping")
        return {"alive": True, "responsive": True}

    def sleep(self):
        self.events.append("sleep")

    def wake(self):
        self.events.append("wake")

    def shutdown(self):
        self.events.append("close")
        return []


def record_schedulers(monkeypatch):
    created = []
    scheduler = Scheduler

    def factory(**kwargs):
        created.append(scheduler(**kwargs))
        return created[-1]

    monkeypatch.setattr(f"{__name__}.Scheduler", factory)
    return created


class ClientModel(BaseWorldModel):
    def __init__(self, client):
        super().__init__()
        self.client = client

    def rollout(self, request):
        return self.client.rollout(request)


class CustomDiffusion(CounterBackend):
    def serving_spec(self, model_cfg):
        return DiffusionSpec(Scheduler, release_memory=model_cfg.park)

    def build(self, model_cfg, torch_dtype=None, *, engine):
        return ClientModel(engine)


@pytest.mark.parametrize("park", [True, False])
def test_custom_wm_borrows_one_engine_through_two_phases(tmp_path, park, monkeypatch):
    created = record_schedulers(monkeypatch)
    cfg = rollout_cfg(tmp_path)
    cfg.embodiments.realworld.world_model_env.model = {
        "model_type": f"{__name__}:CustomDiffusion",
        "precision": "fp32",
        "park": park,
    }
    worker = WorldModelWorker(cfg, rank=0)

    async def run():
        from rehearsal.services import WorldModelClient
        from rehearsal.services.world_model import WorldModelTransport

        transport = WorldModelTransport.from_config(cfg.rollout.services.world_model)
        policy = WorldModelClient([endpoint], options=transport)
        try:
            await generate(policy)
        finally:
            await policy.close()

    async def generate(policy):
        ctx = context(0)
        ctx = ctx.with_metadata({**ctx.metadata, "embodiment": "realworld"})
        for _ in range(2):
            worker.wake()
            worker.wake()
            step = await policy.step(ctx, torch.zeros(P, A))
            ctx = step.next_context
            worker.sleep()
            worker.sleep()
        assert ctx.metadata["step_count"] == 2 * P

    try:
        endpoint = worker.init()
        (scheduler,) = created
        if park:

            def premature_release():
                pytest.fail("Adapter already parked by the launcher")

            with monkeypatch.context() as before_wake:
                before_wake.setattr(worker.model, "offload", premature_release)
                worker.sleep()
        client = worker.model.members["realworld"].client
        for control_method in ("shutdown", "close", "sleep", "wake", "endpoint"):
            assert not hasattr(client, control_method)
        asyncio.run(run())
        assert len(scheduler.predictor.seen) == 2
    finally:
        worker.shutdown()
        worker.shutdown()
    expected = ["sleep", "wake", "sleep", "wake", "sleep"] if park else []
    assert scheduler.events == ["start", "ping", *expected, "close"]


def test_failure_after_launch_closes_injected_engine(tmp_path, monkeypatch):
    cfg = rollout_cfg(tmp_path)
    cfg.embodiments.realworld.world_model_env.model = {
        "model_type": f"{__name__}:CustomDiffusion",
        "precision": "fp32",
        "park": True,
    }
    seen = record_schedulers(monkeypatch)

    def fail(self, *args, engine):
        raise RuntimeError("adapter build")

    monkeypatch.setattr(CustomDiffusion, "build", fail)
    worker = WorldModelWorker(cfg)
    with pytest.raises(RuntimeError, match="adapter build"):
        worker.init()
    worker.shutdown()
    assert seen[0].events == ["start", "ping", "sleep", "close"]


def test_timed_out_barrier_stops_the_pool_without_advancing(monkeypatch):
    import ray

    events = []

    class Group:
        def call_each(self, method, args):
            events.append(method)
            return [object()]

        def kill(self):
            events.append("kill")

    def timeout(refs, timeout):
        assert timeout == 5 and len(refs) == 2
        raise ray.exceptions.GetTimeoutError("busy")

    monkeypatch.setattr(ray, "get", timeout)
    pool = RayWorkers(Group())
    with pytest.raises(TimeoutError, match="sleep"):
        control([(pool, "sleep", [()]), (pool, "sleep_reward_server", [()])], timeout=5)
    assert events == ["sleep", "sleep_reward_server", "kill"]


@pytest.mark.parametrize("late_success", [True, False])
def test_readiness_never_restarts_its_timeout(srt, monkeypatch, late_success):
    spec, _, events = srt
    now, budgets = [0.0], []
    spec.cfg.server.options.timeout_seconds = 3

    def advance(seconds):
        now[0] += seconds

    def probe(self, *args, timeout):
        budgets.append(timeout)
        if len(budgets) == 1:
            raise http.SglangRewardError("not ready")
        if late_success:
            advance(2)
        else:
            raise http.SglangRewardError("not ready")

    clock = SimpleNamespace(monotonic=lambda: now[0], sleep=advance)
    monkeypatch.setattr(reward_server, "time", clock)
    monkeypatch.setattr(http.SglangServerClient, "_call", probe)
    with pytest.raises(http.SglangRewardError, match="within 3 s"):
        launch(spec)
    assert budgets == [3, 1]
    assert events == ["spawn", "stop", "release port"]


class RemoteReward:
    def spec(self, cfg):
        return RewardSpec(srt=SRTSpec(3))

    def build(self, cfg, *, urls):
        model = FakeRewardModel()
        model.urls = urls
        return model


def test_custom_diffusion_and_srt_share_one_host_across_phases(
    tmp_path, monkeypatch, srt
):
    """A WM-only device leads a PP pair. The policy is a read-only client."""
    import ray

    created = record_schedulers(monkeypatch)
    spec, server, events = srt
    cfg = rollout_cfg(tmp_path, phases=PLANS["after_generation"])
    cfg.embodiments.realworld.actor.model = {
        "model_type": "_fakes.plugins:PolicyBackend",
        "model_path": "",
    }
    cfg.embodiments.realworld.world_model_env.model = {
        "model_type": f"{__name__}:CustomDiffusion",
        "precision": "fp32",
        "park": True,
        "image_size": None,
    }
    cfg.embodiments.realworld.reward_model = spec.cfg
    cfg.embodiments.realworld.reward_model.type = f"{__name__}:RemoteReward"
    policy, wm = RolloutWorker(cfg), WorldModelWorker(cfg)
    monkeypatch.setattr(ray.util, "get_node_ip_address", lambda: "127.0.0.1")
    monkeypatch.setattr(policy, "placement", lambda: {"node": "n0", "gpus": "1"})
    monkeypatch.setattr(wm, "placement", lambda: {"node": "n0", "gpus": "0"})
    manager = RolloutManager(
        cfg, LocalWorkers([policy]), world_models=LocalWorkers([wm])
    )
    manager.init_workers()
    try:
        (scheduler,) = created
        assert wm._group_server.endpoint == server.url
        assert policy._group_server is None
        assert policy.models.reward.members["realworld"].urls == (server.url,)

        def check_ready():
            assert scheduler.events[-1] == "sleep"
            assert not server.released

        monkeypatch.setattr(policy.models.reward, "reload", check_ready)
        monkeypatch.setattr(policy.models.reward, "offload", check_ready)
        # Colocated eval_at_start can sleep all roles before the first wake.
        manager.sleep()
        assert server.released
        for step in (0, 1):
            assert manager.generate(step).samples
            manager.sleep()
            assert server.released
    finally:
        manager.shutdown()
    assert scheduler.events == [
        "start",
        "ping",
        "sleep",
        "wake",
        "sleep",
        "wake",
        "sleep",
        "close",
    ]
    assert (
        server.paths()
        == ["/health_generate", "/release_memory_occupation"]
        + ["/resume_memory_occupation", "/release_memory_occupation"] * 2
    )
    assert events == ["spawn", "stop", "release port"]


def test_normal_stop_lets_srt_drain_its_own_workers(monkeypatch):
    events = []
    process = SimpleNamespace(
        pid=371, terminate=lambda: events.append("drain"), poll=lambda: 0
    )
    monkeypatch.setattr(reward_server, "group_alive", lambda group: False)
    monkeypatch.setattr(
        reward_server.os, "killpg", lambda *_: events.append("kill group")
    )
    reward_server.stop_process_group(process)
    assert events == ["drain"]


@pytest.mark.parametrize("plan", ["inline", "after_generation"])
def test_local_reward_starts_resident_and_parks_before_deferred_generation(
    tmp_path, plan
):
    from rehearsal.rollout.models import RewardEndpoint, build_rollout_models

    cfg = rollout_cfg(tmp_path, phases=PLANS[plan])
    cfg.embodiments.realworld.actor.model = {
        "model_type": "_fakes.plugins:PolicyBackend",
        "model_path": "",
    }
    models = build_rollout_models(
        EmbodimentConfigs(cfg),
        device=torch.device("cpu"),
        reward_endpoint=RewardEndpoint(()),
    )
    try:
        assert models.reward.members["realworld"].residency == (
            [] if plan == "inline" else ["offload"]
        )
        models.sleep()
        models.sleep()
        models.wake()
        models.wake()
        assert models.reward.members["realworld"].residency == ["offload", "reload"]
    finally:
        models.close()


def test_managed_srt_rejects_missing_placement_before_build(tmp_path):
    cfg = rollout_cfg(tmp_path, srt=True)
    manager = RolloutManager(
        cfg,
        LocalWorkers([RolloutWorker(cfg)]),
        world_models=LocalWorkers([WorldModelWorker(cfg)]),
    )
    with pytest.raises(ValueError, match="GPU placement"):
        manager.init_workers()
