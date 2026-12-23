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

"""Rollouts of a run over several embodiments: one anchor table, the
``anchor_uniform`` sampler, routed models and one-embodiment batches."""

import asyncio
import json
from collections import Counter

import pytest
import torch
from _fakes.mixed import (
    BAJIE_OFFSET,
    CHUNKS,
    EmbodimentSource,
    OneEmbodimentPolicy,
    compose_mixed,
    mixed_rollout_cfg,
)
from _fakes.reward_protocols import protocol_path
from _fakes.rollout import FakeRewardModel, FakeWorldModel

from rehearsal.core.observation import EMBODIMENTS
from rehearsal.core.reward import RewardModelRequest
from rehearsal.core.world_model import WorldModelRolloutRequest
from rehearsal.core.world_model_io import EMBODIMENT, WorldModelContext
from rehearsal.data.anchors import AnchorRef
from rehearsal.embodiment_config import EmbodimentConfigs, resolve_config
from rehearsal.ray.pool import LocalWorkers
from rehearsal.rollout.contexts import (
    ContextSpec,
    MultiEmbodimentContextSource,
    build_context_source,
    resolve_sampler,
)
from rehearsal.rollout.embodiment_models import (
    EmbodimentRewardModels,
    EmbodimentWorldModels,
)
from rehearsal.rollout.imagined import EmbodimentOptions
from rehearsal.rollout.manager import RolloutManager
from rehearsal.rollout.sample import ChunkStep, Sample
from rehearsal.rollout.samplers import (
    AnchorUniformSampler,
    RetireFullSampler,
    TaskUniformSampler,
)
from rehearsal.rollout.storage import load_samples, load_step, save_samples
from rehearsal.rollout.videos import VideoRecorder
from rehearsal.rollout.worker import RolloutWorker, rollout_options
from rehearsal.training.loop import SavedRollouts


def _source(tmp_path, anchors):
    cfg = mixed_rollout_cfg(tmp_path)
    for member in cfg.embodiments.values():
        member.rollout.context.source_args.anchors = anchors
    return build_context_source(
        ContextSpec.from_config(cfg.rollout), EmbodimentConfigs(cfg)
    )


def test_one_anchor_table_over_every_embodiment(tmp_path):
    source = _source(tmp_path, 3)
    anchors = source.anchors()
    # Embodiments by name, each one's anchors in its source's order.
    assert [a.key for a in anchors] == [
        *(f"bajie/stack/{i}@0" for i in range(3)),
        *(f"realworld/stack/{i}@0" for i in range(3)),
    ]
    assert [a.embodiment for a in anchors] == ["bajie"] * 3 + ["realworld"] * 3
    assert [a.index for a in anchors] == list(range(6))
    # One task name, two tasks: ids over (embodiment, task).
    assert source.tasks == (("bajie", "stack"), ("realworld", "stack"))
    assert [a.task_id for a in anchors] == [0] * 3 + [1] * 3
    assert {a.task for a in anchors} == {"stack"}
    assert anchors[4].attrs == {"success": False}

    context = source.build(anchors[1])
    assert context.metadata[EMBODIMENT] == "bajie"
    states = context.condition_observations[-1]["states"]
    torch.testing.assert_close(states, torch.full((1, 3), 1.0 + BAJIE_OFFSET))
    assert source.build(anchors[4]).metadata[EMBODIMENT] == "realworld"
    moved = AnchorRef(key=anchors[1].key, task="stack", task_id=0, index=4)
    with pytest.raises(KeyError, match="not in this source"):
        source.build(moved)
    source.close()
    assert all(member.closed for member in source.sources.values())


def test_the_identity_follows_every_embodiments_data(tmp_path):
    first = _source(tmp_path, 3).identity()
    assert _source(tmp_path, 3).identity() == first
    assert _source(tmp_path, 4).identity() != first
    other = MultiEmbodimentContextSource(
        {"realworld": EmbodimentSource(anchors=3), "bajie": EmbodimentSource(anchors=3)}
    )
    assert other.identity() != first


def test_manager_and_worker_pass_each_sources_own_arguments(monkeypatch, tmp_path):
    built = []

    class Recording(EmbodimentSource):
        def __init__(self, cfg, *, camera_count, cameras):
            super().__init__(anchors=camera_count)
            assert "embodiments" not in cfg
            assert cfg.rollout.model.model_path == cfg.actor.model.model_path
            assert isinstance(cameras, dict) and len(cameras) == camera_count
            built.append((cfg.env.train.env_type, camera_count))

    monkeypatch.setattr("rehearsal.rollout.contexts.EmbodimentContextSource", Recording)
    raw = compose_mixed(
        overrides=[
            "+rollout.context.source_args.camera_count=${world_model.num_images_in_input}",
            "+rollout.context.source_args.cameras=${actor.model.openpi.cameras}",
        ]
    )
    raw.runner.logger.log_path = str(tmp_path)
    cfg = resolve_config(raw)
    manager = RolloutManager(cfg, LocalWorkers([]))
    worker = RolloutWorker(cfg, models=MODELS, rank=0)
    try:
        info = worker.init()
        assert info["source_identity"] == manager.source_identity
        assert built == [("bajie", 2), ("realworld", 3)] * 2
    finally:
        worker.shutdown()


def test_a_failed_factory_closes_already_opened_sources(tmp_path, monkeypatch):
    first = EmbodimentSource()

    def factory(cfg):
        if cfg.env.train.env_type == "bajie":
            return first
        raise RuntimeError("cannot open dataset")

    monkeypatch.setattr("rehearsal.rollout.contexts.EmbodimentContextSource", factory)
    with pytest.raises(RuntimeError, match="cannot open dataset"):
        build_context_source(
            ContextSpec(), EmbodimentConfigs(mixed_rollout_cfg(tmp_path))
        )
    assert first.closed


def _anchors(counts):
    refs = []
    for task_id, count in enumerate(counts):
        for frame in range(count):
            refs.append(
                AnchorRef(
                    key=f"t{task_id}@{frame}",
                    task=f"t{task_id}",
                    task_id=task_id,
                    index=len(refs),
                )
            )
    return refs


def test_anchor_uniform_draws_tasks_as_often_as_they_have_anchors():
    anchors = _anchors([9, 1])
    draws = AnchorUniformSampler(anchors, group_size=1, seed=0).sample(0, 4000)
    by_task = Counter(draw.anchor.task for draw in draws)
    assert by_task["t0"] / 4000 == pytest.approx(0.9, abs=0.03)
    task_uniform = TaskUniformSampler(anchors, group_size=1, seed=0).sample(0, 4000)
    assert Counter(d.anchor.task for d in task_uniform)["t0"] / 4000 == pytest.approx(
        0.5, abs=0.03
    )
    # Refills draw from a stream of their own, reproducibly.
    sampler = AnchorUniformSampler(anchors, group_size=1, seed=0)
    sampler.sample(1, 3)
    again = AnchorUniformSampler(anchors, group_size=1, seed=0)
    again.sample(1, 3)
    assert [d.anchor.key for d in sampler.sample(1, 5)] == [
        d.anchor.key for d in again.sample(1, 5)
    ]


def test_with_one_task_anchor_uniform_is_task_uniform():
    anchors = _anchors([5])
    first = AnchorUniformSampler(anchors, group_size=1, seed=3).sample(2, 50)
    second = TaskUniformSampler(anchors, group_size=1, seed=3).sample(2, 50)
    assert [d.anchor.key for d in first] == [d.anchor.key for d in second]


def test_retire_full_draws_with_either_draw():
    anchors = _anchors([9, 1])
    spec = ContextSpec(sampler="retire_full", sampler_args={"draw": "anchor_uniform"})
    sampler = resolve_sampler(spec)(anchors, group_size=2, seed=0)
    assert isinstance(sampler, RetireFullSampler)
    expected = AnchorUniformSampler(anchors, group_size=2, seed=0).sample(0, 50)
    assert [d.anchor.key for d in sampler.sample(0, 50)] == [
        d.anchor.key for d in expected
    ]
    default = RetireFullSampler(anchors, group_size=2, seed=0).sample(0, 50)
    tasks = TaskUniformSampler(anchors, group_size=2, seed=0).sample(0, 50)
    assert [d.anchor.key for d in default] == [d.anchor.key for d in tasks]
    with pytest.raises(ValueError, match="draw must be one of"):
        RetireFullSampler(anchors, group_size=2, seed=0, draw="other")


MODELS = "_fakes.mixed:build_mixed_models"


def _manager(cfg, workers=2):
    pool = LocalWorkers(
        [RolloutWorker(cfg, models=MODELS, rank=rank) for rank in range(workers)]
    )
    manager = RolloutManager(cfg, pool)
    manager.init_workers()
    return manager, pool


def test_worker_applies_only_the_selected_robots_state_transform(tmp_path):
    cfg = mixed_rollout_cfg(tmp_path)
    cfg.embodiments.realworld.env.train.embodiment_path = "_fakes.robots:OffsetArm"
    manager, pool = _manager(cfg, workers=1)
    try:
        env = pool.workers[0].env
        observation = {"states": 3}
        for name, expected in [("realworld", 4), ("bajie", 3)]:
            context = WorldModelContext(metadata={EMBODIMENT: name})
            prepared = env.policy_observation(observation, context)
            assert prepared["states"] == expected
            assert prepared[EMBODIMENTS] == [name]
        assert observation == {"states": 3}
    finally:
        manager.shutdown()


def test_one_explicit_member_keeps_named_contexts_and_replay(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "rehearsal.rollout.contexts.EmbodimentContextSource", EmbodimentSource
    )
    saved = tmp_path / "rollouts"
    cfg = mixed_rollout_cfg(tmp_path, save={"dir": str(saved), "videos": 0})
    del cfg.embodiments.bajie
    cfg.rollout.context.source = "embodiment"
    manager, pool = _manager(cfg, workers=1)
    try:
        worker = pool.workers[0]
        assert list(worker.options.embodiments) == ["realworld"]
        step = manager.generate(0)
        assert set(worker.models.policy.batches) == {"realworld"}
    finally:
        manager.shutdown()

    replay = SavedRollouts(saved, embodiments=("realworld",)).generate(0)
    assert [s.uid for s in replay.samples] == [s.uid for s in step.samples]
    assert all(s.embodiment == "realworld" for s in replay.samples)
    assert all(s.metadata["anchor"].startswith("realworld/") for s in replay.samples)
    with pytest.raises(ValueError, match="realworld"):
        SavedRollouts(saved, embodiments=("bajie",)).generate(0)


@pytest.mark.parametrize(
    "phases", [None, [["policy", "world_model"], ["reward"]]], ids=["one", "two"]
)
def test_a_step_rolls_out_both_embodiments_in_their_own_batches(tmp_path, phases):
    rollout = {"save": {"dir": str(tmp_path / "rollouts"), "videos": 0}}
    if phases is not None:
        rollout["phases"] = phases
    cfg = mixed_rollout_cfg(tmp_path, **rollout)
    assert set(rollout_options(cfg).embodiments) == {"bajie", "realworld"}
    manager, pool = _manager(cfg)
    try:
        step = manager.generate(0)
        policies = [worker.models.policy for worker in pool.workers]
    finally:
        manager.shutdown()
    embodiments = {sample.embodiment for sample in step.samples}
    assert embodiments == {"bajie", "realworld"}
    for sample in step.samples:
        # Each embodiment's own chunk budget, and its own task id.
        assert sample.length <= CHUNKS[sample.embodiment]
        assert sample.task_id == ("bajie", "realworld").index(sample.embodiment)
        assert sample.metadata["anchor"].startswith(f"{sample.embodiment}/")
    # The fake models asserted one embodiment per batch; both were batched.
    assert {name for policy in policies for name in policy.batches} == embodiments
    metrics = step.metrics
    for name in embodiments:
        own = [s for s in step.samples if s.embodiment == name]
        assert metrics[f"rollout/{name}/branches"] == len(own)
        assert metrics[f"rollout/{name}/chunks"] == sum(s.length for s in own)
        assert metrics[f"rollout/{name}/groups"] == len(own) / 2
        assert metrics[f"rollout/{name}/score_mean"] == pytest.approx(
            sum(s.score for s in own) / len(own)
        )
    assert metrics["rollout/branches"] == 8.0
    groups = json.loads((tmp_path / "rollouts/step_000000/groups.json").read_text())
    assert [row["embodiment"] for row in groups] == [
        s.embodiment for s in step.samples[::2]
    ]
    saved = load_step(tmp_path / "rollouts", 0)
    assert [s.embodiment for s in saved] == [s.embodiment for s in step.samples]


def test_routed_world_models_convert_each_embodiments_actions():
    seen = {}

    class Recording(FakeWorldModel):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def rollout(self, request):
            seen[self.name] = (request.actions, request.history_actions)
            return super().rollout(request)

    models = EmbodimentWorldModels(
        {"bajie": Recording("bajie"), "realworld": Recording("realworld")},
        {"bajie": lambda actions: torch.as_tensor(actions) * 10, "realworld": None},
    )
    for name in ("bajie", "realworld"):
        context = WorldModelContext(
            condition_observations=[
                {"states": torch.zeros(1, 3), "images": {}},
                {"states": torch.ones(1, 3), "images": {}},
            ],
            condition_actions=[torch.full((2,), 0.5)],
            metadata={EMBODIMENT: name, "anchor_id": 0, "step_count": 0},
        )
        request = WorldModelRolloutRequest.from_policy_actions(
            [context], torch.ones(1, 4, 2)
        )
        models.rollout(request)
    actions, history = seen["bajie"]
    torch.testing.assert_close(actions, torch.full((1, 4, 2), 10.0))
    torch.testing.assert_close(history[0], torch.full((1, 2), 5.0))
    torch.testing.assert_close(seen["realworld"][0], torch.ones(1, 4, 2))
    assert models.offload() == {"module_offloaded": 2.0}
    assert models.reload() == {"module_reloaded": 2.0}


def test_routed_reward_models_score_each_embodiments_chunks():
    class Recording(FakeRewardModel):
        def __init__(self, name, timing):
            super().__init__()
            self.name, self.timing, self.requests = name, timing, []

        def request_metadata(self, **kwargs):
            return {EMBODIMENT: [self.name] * len(kwargs["scoring_indices"])}

        def score(self, request):
            self.requests.append(request.metadata)
            return super().score(request)

        def consume_timing(self):
            return {"server_time": self.timing}

    members = {"bajie": Recording("bajie", 1.0), "realworld": Recording("r", 2.0)}
    models = EmbodimentRewardModels(members)
    contexts = [WorldModelContext(metadata={EMBODIMENT: "realworld"})] * 2
    metadata = models.request_metadata(
        current_obs={},
        actions=None,
        output=None,
        contexts=contexts,
        scoring_indices=[0, 1],
    )
    assert metadata == {EMBODIMENT: ["r", "r"]}
    observation = {"states": torch.zeros(2, 3)}
    models.score(
        RewardModelRequest(
            observations=observation,
            next_observations=[observation],
            actions=torch.zeros(2, 4, 2),
            metadata=metadata,
            embodiment="realworld",
        )
    )
    assert members["realworld"].requests == [{EMBODIMENT: ["r", "r"]}]
    assert not members["bajie"].requests
    assert models.consume_timing() == {"server_time": 3.0}
    models.close()
    assert all(member.closed for member in members.values())


def _sample(embodiment):
    step = ChunkStep(
        policy_inputs={"x": torch.zeros(2)},
        actions=torch.zeros(4, 2),
        logprob=torch.tensor(-1.0),
        value=None,
        reward=1.0,
        terminated=True,
        truncated=False,
        policy_version=0,
    )
    return Sample(
        uid="0-0-0",
        group=(0, 0),
        member=0,
        task_id=1,
        steps=[step],
        metadata={"anchor": "a"},
        embodiment=embodiment,
    )


def test_saved_samples_always_name_their_embodiment(tmp_path):
    save_samples(tmp_path, [_sample("bajie")])
    assert load_samples(tmp_path)[0][0].embodiment == "bajie"
    (tree,) = json.loads((tmp_path / "samples.json").read_text())["samples"]
    assert tree["embodiment"] == "bajie"


def test_videos_resize_each_embodiments_recorded_frame_to_its_view_size():
    from types import SimpleNamespace

    recorder = VideoRecorder(branches=2)
    plans = [SimpleNamespace(group_id=(0, index), size=1) for index in range(2)]
    recorder.begin(plans)
    for index, size in enumerate(((4, 6), (2, 2))):
        image = torch.zeros(1, 8, 8, 3, dtype=torch.uint8)
        recorder.on_chunk(
            SimpleNamespace(
                plan=plans[index],
                member=0,
                chunk=0,
                options=EmbodimentOptions(2, 0, size, 10),
                observation={"images": {"head": image}},
                imagined=SimpleNamespace(observations=[]),
            )
        )
    first, second = recorder._clips.values()
    assert first.frames[0].shape == (4, 6, 3) and second.frames[0].shape == (2, 2, 3)


def test_a_mixed_config_reads_no_embodiment_from_the_run(tmp_path):
    # Nothing outside embodiments names an embodiment: the rollout options
    # read every embodiment's from its own config.
    cfg = mixed_rollout_cfg(tmp_path)
    cfg.embodiments.realworld.world_model.visualization.fps = 20
    assert "env" not in cfg
    options = rollout_options(cfg).embodiments
    assert {name: own.max_chunks for name, own in options.items()} == CHUNKS
    assert options["realworld"].video_fps == 20
    assert (
        options["bajie"].video_fps
        == cfg.embodiments.bajie.world_model.visualization.fps
    )


@pytest.mark.parametrize("operation", ["act", "value"])
def test_a_policy_batch_holds_one_embodiments_rows(operation):
    from rehearsal.services.policy import LocalPolicyService

    policy = OneEmbodimentPolicy()
    service = LocalPolicyService(policy, max_batch=2, max_delay_s=0.1)

    async def run():
        submit = getattr(service, operation)
        observation = {"states": torch.zeros(1, 3), "task_descriptions": ["t"]}
        await asyncio.gather(
            *(
                submit({**observation, EMBODIMENTS: [name]})
                for name in ("bajie", "realworld", "bajie", "realworld")
            )
        )

    try:
        asyncio.run(run())
        assert policy.batches == ["bajie", "realworld"]
    finally:
        service.close()


def test_the_worker_builds_a_world_model_per_embodiment_on_one_backend(
    tmp_path, monkeypatch
):
    from rehearsal.rollout import models as rollout_models

    built = {}

    class Backend:
        def spec(self, cfg):
            from rehearsal.core.specs import WorldModelSpec

            space = {"bajie": "joint11", "realworld": "joint14"}[cfg.env.train.env_type]
            return WorldModelSpec(2, 20, space, ("head",))

        def embodiments_serving_spec(self, configs):
            return None

        def runtime_cfg(self, cfg, model_cfg):
            model_cfg.chunks = cfg.env.train.max_imagined_chunks_per_episode
            return model_cfg

        def build_embodiments(self, model_cfgs, torch_dtype):
            built.update(model_cfgs)
            return {name: FakeWorldModel() for name in model_cfgs}

    monkeypatch.setattr(
        "rehearsal.world_models.get_world_model_backend", lambda name: Backend()
    )
    cfg = mixed_rollout_cfg(tmp_path)
    from contextlib import ExitStack

    with ExitStack() as owned:
        model, engine = rollout_models.build_world_model(EmbodimentConfigs(cfg), owned)
        assert engine is None
    assert isinstance(model, EmbodimentWorldModels)
    assert sorted(model.members) == ["bajie", "realworld"]
    assert set(model.converts) == {"bajie", "realworld"}
    assert all(callable(convert) for convert in model.converts.values())
    # Each embodiment's runtime config is derived from its own config.
    assert {name: own.chunks for name, own in built.items()} == CHUNKS


def test_one_reward_server_and_a_reward_model_per_embodiment(tmp_path, monkeypatch):
    from rehearsal.rollout import models as rollout_models

    clients = []

    def build(cfg, *, urls):
        clients.append((cfg.env.train.env_type, urls))
        return FakeRewardModel()

    monkeypatch.setattr("rehearsal.rewards.build_reward_model", build)
    from _fakes.recipe import srt_reward

    cfg = mixed_rollout_cfg(tmp_path)
    for member in cfg.embodiments.values():
        member.reward_model = {**srt_reward(), "protocol": member.reward_model.protocol}
    reward = rollout_models._reward_model(EmbodimentConfigs(cfg), urls=("http://h:1",))
    assert isinstance(reward, EmbodimentRewardModels)
    assert clients == [
        ("bajie", ("http://h:1",)),
        ("realworld", ("http://h:1",)),
    ]
    from rehearsal.core.reward import SRTSpec
    from rehearsal.rewards.sglang.serve import run_server_section

    section, shape = run_server_section(cfg)
    assert shape == SRTSpec(3, fp32_lm_head=True)
    assert section.protocol == protocol_path("bajie", "sparse")
