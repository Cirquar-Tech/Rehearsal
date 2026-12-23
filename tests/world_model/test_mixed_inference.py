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

"""Two native robot schemas sharing a diffusion worker, with CPU stand-ins for weights."""

from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _fakes.gigaworld import write_gigaworld_checkpoint
from _fakes.realworld import make_realworld_config
from _fakes.recipe import on_defaults
from _fakes.robodojo import make_robodojo_config
from omegaconf import OmegaConf

from rehearsal.core.observation import IMAGES
from rehearsal.core.world_model import WorldModelRolloutRequest
from rehearsal.core.world_model_io import (
    EMBODIMENT,
    ROLLOUT_CHUNK_INDEX,
    WorldModelContext,
)
from rehearsal.embodiment_config import EmbodimentConfigs
from rehearsal.embodiments import embodiment_for_cfg
from rehearsal.embodiments.robodojo.embodiment import NATIVE_STATE
from rehearsal.rollout.models import build_world_model
from rehearsal.world_models.cosmos import config as cc
from rehearsal.world_models.cosmos.backend import CosmosBackend
from rehearsal.world_models.cosmos.contracts import load_protocols, select_protocol
from rehearsal.world_models.cosmos.serving import contract as cosmos
from rehearsal.world_models.gigaworld.backend import GigaWorldBackend
from rehearsal.world_models.gigaworld.config import GigaWorldConfig
from rehearsal.world_models.gigaworld.memory import MemoryLayout
from rehearsal.world_models.gigaworld.model import MEMORY
from rehearsal.world_models.gigaworld.pipeline import GigaWorldPipeline
from rehearsal.world_models.gigaworld.serving import contract as giga
from rehearsal.world_models.saros.world_model import EmbodimentRegistry

NAMES = ("realworld", "robodojo")
ROBOT_PAIRS = [NAMES, ("arm_a", "robodojo")]
DATASETS = ("aloha_arx_x5", "robodojo_arx_x5")
CHUNK = 4
SIZE = (64, 96)
JOINTS = np.array([0.2, -0.3, 0.5, 0.2, -0.3, 0.2, 0.4] * 2, dtype=np.float32)


@pytest.fixture
def robots(tmp_path, monkeypatch):
    for name in NAMES:
        (tmp_path / name).mkdir()
    aloha = make_realworld_config(tmp_path / NAMES[0], monkeypatch)
    dojo = make_robodojo_config(tmp_path / NAMES[1])
    return [aloha, dojo]


@pytest.fixture
def giga_export(robots, tmp_path):
    registry = EmbodimentRegistry()
    controls = {}
    for index, (_, payload) in enumerate(robots):
        path = write_gigaworld_checkpoint(
            tmp_path / NAMES[index] / "giga",
            payload,
            DATASETS[index],
            view_size=SIZE,
            condition_states=2,
            prediction_frames=CHUNK,
        )
        single = GigaWorldConfig.load(path)
        registry.register(single.embodiments.get(0), index)
        controls[index] = single.controls[0]
    joint = replace(
        single,
        embodiments=registry,
        controls=controls,
        temporal=replace(single.temporal, fps="per_embodiment"),
    )
    joint.save(tmp_path / "gigaworld_config.json")
    return joint


@pytest.fixture
def cosmos_export(robots, tmp_path):
    return _cosmos_export(robots, tmp_path, NAMES)


def _cosmos_export(robots, tmp_path, names):
    registry = EmbodimentRegistry()
    layouts = {}
    entries = {}
    for index, (_, payload) in enumerate(robots):
        source = EmbodimentRegistry.from_dict(payload["embodiments"])
        spec = source.get(source.resolve(DATASETS[index]))
        registry.register(spec, index)
        layout = cc.CosmosEmbodiment(
            domain_id=index + 1,
            action_segments=(cc.ActionSegment("whole", 0, 20),),
            cameras=spec.visual.camera_keys,
            per_view_size=SIZE,
        )
        layouts[index] = layout
        entries[names[index]] = {
            "conditioning": "registry",
            "embodiment": DATASETS[index],
            "embodiment_id": index,
            "action_dim": 20,
            "state_dim": spec.state.dim,
            "views": list(layout.cameras),
            "height": SIZE[0],
            "width": SIZE[1],
            "chunk_length": CHUNK,
            "fps": spec.fps,
            "action_stream_dim": layout.action_dim,
            "state_stream_dim": spec.state.encoded_dim,
            "max_action_dim": 64,
            "domain_id": layout.domain_id,
            "base_fps": 24.0,
            "temporal_compression_factor": 4,
            "temporal_modality_margin": 15000,
        }
    config = cc.CosmosConfig(
        temporal=cc.CosmosTemporalConfig(num_frames=CHUNK + 1),
        embodiments=registry,
        cosmos_embodiments=layouts,
    )
    config.save(tmp_path / "cosmos_config.json")
    envelope = {"version": 2, "contracts": entries}
    (tmp_path / cc.SERVING_CONTRACT_FILENAME).write_text(json.dumps(envelope))
    return config


def _configs(robots, export, path, names=NAMES):
    configs = {}
    for index, (cfg, _) in enumerate(robots):
        entry = export.embodiments.get(index)
        name = names[index]
        train = {"env_type": name, "embodiment_path": None}
        model = dict(cfg, embodiment=name)
        serving = {
            "batching_delay_ms": 50.0,
            "reply_timeout_s": 1800.0,
            "release_memory": False,
            "warmup": True,
        }
        model.update(
            checkpoint_dir=str(path),
            cameras=[
                camera.removeprefix("observation.images.")
                for camera in entry.visual.camera_keys
            ],
            seed=3,
            num_inference_steps=20,
            serving=serving,
        )
        world = {
            "inference_micro_batch_size": 4,
            "num_images_in_input": 3,
            "target_length": CHUNK,
        }
        if isinstance(export, GigaWorldConfig):
            world.update(condition_length=2)
            serving.update(compile=False)
            model.update(
                model_type="gigaworld",
                assets_dir=str(path),
                domain=DATASETS[index],
                state_transform=None,
            )
            history = export.temporal.history_frames
        else:
            world.update(condition_length=1)
            model.update(model_type="cosmos", view_padding_y=0, sigma_shift=5.0)
            history = 0
        if name == "arm_a":
            train["embodiment_path"] = "_fakes.robots:ArmA"
            model["embodiment"] = f"_fakes.robots:{model['model_type']}_arm_a"
        configs[name] = OmegaConf.create(
            {
                "env": {"train": train},
                "world_model": world,
                "world_model_env": {"model": model},
                "offline_data": {"history_frames": history},
            }
        )
    return configs


def _mixed_rollout(backend, configs, rollout):
    for cfg in configs.values():
        backend.validate_offline_cfg(cfg, embodiment_for_cfg(cfg))
    backend.validate_embodiments(configs)

    def launch(spec):
        assert spec.factory.keywords["batching_max_size"] == 4
        return SimpleNamespace(
            endpoint=SimpleNamespace(rollout=rollout), close=lambda: None
        )

    # The overlay order must not change checkpoint IDs or branch routing.
    cfg = OmegaConf.create(
        {
            "embodiments": dict(reversed(configs.items())),
            "rollout": on_defaults({}).rollout,
        }
    )
    with pytest.MonkeyPatch.context() as patch, ExitStack() as owned:
        patch.setattr("rehearsal.rollout.models.launch", launch)
        models, engine = build_world_model(EmbodimentConfigs(cfg), owned)
        assert all(
            member.engine is engine.endpoint for member in models.members.values()
        )
        contexts = _interleaved(models)
        if "arm_a" in configs:
            assert models.members["arm_a"].adapter.chunks == 2
        return contexts


def _interleaved(models):
    contexts = {}
    for name, model in models.members.items():
        obs = {
            IMAGES: {
                camera: torch.full((1, *SIZE, 3), view, dtype=torch.uint8)
                for view, camera in enumerate(model.cameras)
            },
            "states": torch.from_numpy(JOINTS)[None],
        }
        if name == "robodojo":
            obs["extras"] = {
                NATIVE_STATE: torch.from_numpy(
                    model.adapter.kinematics.forward(JOINTS)
                )[None]
            }
        contexts[name] = WorldModelContext(
            condition_observations=[obs] * model.condition_length,
            condition_actions=[torch.zeros(14)] * (model.condition_length - 1),
            task_description="Lift the cup",
            metadata={EMBODIMENT: name, ROLLOUT_CHUNK_INDEX: 0, "step_count": 0},
        )
    for name in (*contexts, *contexts):
        context = contexts[name]
        actions = torch.from_numpy(JOINTS).expand(1, CHUNK, -1).clone()
        result = models.rollout(
            WorldModelRolloutRequest.from_policy_actions([context], actions)
        )
        np.testing.assert_allclose(
            result.observations[-1]["states"][0].numpy(), JOINTS, atol=1e-4
        )
        contexts[name] = result.next_contexts[0]
        assert contexts[name].metadata[EMBODIMENT] == name
    return contexts


@pytest.mark.parametrize("names", ROBOT_PAIRS, ids=["builtins", "external+builtin"])
def test_gigaworld_native_clocks_controls_and_memory(
    robots, giga_export, tmp_path, names
):
    config = giga_export
    with pytest.raises(ValueError, match="fps"):
        replace(config, temporal=replace(config.temporal, fps=30.0))
    pipeline = GigaWorldPipeline()
    pipeline.config = config
    pipeline.layout = MemoryLayout()
    pipeline.vae = SimpleNamespace(channels=config.memory_shape(0)[0])
    pipeline.transformer = SimpleNamespace(proj_out=torch.nn.Linear(1, 1))
    pipeline.dtype = torch.float32
    calls = []

    def rollout(branches, *, embodiment, num_inference_steps):
        (branch,) = branches
        registered = giga.validate_branch(branch, config, embodiment)
        index = config.resolve(registered)
        signature = giga.request_signature(
            branch, embodiment=registered, num_inference_steps=num_inference_steps
        )
        assert (
            signature["embodiment"] == config.embodiments.get(index).name
            and "seed" not in signature
        )
        memory = pipeline.empty_memory(1, index)
        if len(calls) < 2:
            assert branch.memory is None
        else:
            np.testing.assert_array_equal(branch.memory, index + 1)
            memory = torch.from_numpy(branch.memory)[None]
        request = pipeline.prepare_chunk(
            embodiment=registered,
            frames=torch.from_numpy(branch.frames)[None],
            states=[torch.from_numpy(branch.states)],
            actions=torch.from_numpy(branch.actions)[None],
            references=torch.from_numpy(branch.reference)[None],
            seeds=[branch.seed],
            memory=memory,
            tasks=[branch.task],
        )
        controls = pipeline.render_controls(request)
        assert controls.shape == (1, 3, CHUNK + 1, *SIZE, 3)
        inputs = pipeline.denoising_inputs(
            request,
            controls=torch.zeros(1),
            current=memory[:, :, 0:1],
            text=torch.zeros(1),
        )
        torch.testing.assert_close(
            inputs.timestamps[0],
            torch.arange(-1, CHUNK + 1) / (30 if index == 0 else 25),
        )
        assert inputs.embodiment_ids.item() == index
        calls.append(index)
        return [
            SimpleNamespace(
                frames=np.repeat(branch.frames[:, None], CHUNK, axis=1),
                states=np.repeat(branch.states[-1:], CHUNK, axis=0),
                memory=memory[0].numpy() + (index + 1),
            )
        ]

    contexts = _mixed_rollout(
        GigaWorldBackend(), _configs(robots, config, tmp_path, names), rollout
    )
    assert calls == [0, 1, 0, 1]
    for index, name in enumerate(names):
        np.testing.assert_array_equal(contexts[name].metadata[MEMORY], 2 * (index + 1))


@pytest.mark.parametrize("names", ROBOT_PAIRS, ids=["builtins", "external+builtin"])
def test_cosmos_distinguishes_arx_x5_protocols(robots, tmp_path, names):
    config = _cosmos_export(robots, tmp_path, names)
    protocols = load_protocols(tmp_path)
    assert protocols[names[0]]["embodiment"] == "aloha_arx_x5"
    assert protocols["robodojo"]["embodiment"] == "robodojo_arx_x5"
    with pytest.raises(TypeError):
        protocols[names[0]]["views"][0] = "bad"
    assert select_protocol(tmp_path, "robodojo")[0] == "robodojo"
    with pytest.raises(ValueError, match="no serving contract"):
        select_protocol(tmp_path, "unitree")
    calls = []

    def rollout(branches, *, num_inference_steps, sigma_shift):
        (branch,) = branches
        cosmos.validate_branch(branch, protocols[branch.contract_id])
        calls.append((branch.contract_id, branch.state.size))
        return [
            SimpleNamespace(
                frames=np.repeat(branch.frames[:, None], CHUNK + 1, axis=1),
                states=np.repeat(branch.state[None], CHUNK + 1, axis=0),
            )
        ]

    _mixed_rollout(CosmosBackend(), _configs(robots, config, tmp_path, names), rollout)
    assert calls == [(names[0], 14), ("robodojo", 16)] * 2


@pytest.mark.parametrize(
    "key",
    [
        "action_stream_dim",
        "state_stream_dim",
        "state_dim",
        "domain_id",
        "views",
        "fps",
        "embodiment_id",
    ],
)
def test_cosmos_rejects_mislabeled_streams(cosmos_export, tmp_path, key):
    path = tmp_path / cc.SERVING_CONTRACT_FILENAME
    raw = json.loads(path.read_text())
    item = raw["contracts"]["robodojo"]
    item[key] = item["views"][::-1] if key == "views" else 999
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="training entry"):
        load_protocols(tmp_path)


def test_cosmos_keeps_flat_exports_single(cosmos_export, robots, tmp_path):
    path = tmp_path / cc.SERVING_CONTRACT_FILENAME
    raw = json.loads(path.read_text())
    entries = raw["contracts"]
    entries["robodojo"] = entries["realworld"]
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="reuse training entry"):
        load_protocols(tmp_path)
    path.write_text(json.dumps(entries["realworld"]))
    assert select_protocol(tmp_path, "realworld")[0] == ""
    with pytest.raises(ValueError, match="joint serving contract"):
        CosmosBackend().validate_embodiments(_configs(robots, cosmos_export, tmp_path))


@pytest.mark.parametrize(
    "backend,export",
    [(CosmosBackend(), "cosmos_export"), (GigaWorldBackend(), "giga_export")],
)
def test_shared_worker_rejects_incompatible_settings(
    request, backend, export, robots, tmp_path
):
    configs = _configs(robots, request.getfixturevalue(export), tmp_path)
    cfg = configs["robodojo"]
    cfg.world_model.inference_micro_batch_size = 3
    from rehearsal.config import validate_model_based_cfg

    run = OmegaConf.create(
        {
            "embodiments": configs,
            "rollout": {"load_dir": None},
            "runner": {"eval_at_start": False, "imagined_eval_interval": 0},
        }
    )
    with pytest.raises(ValueError, match="inference_micro_batch_size"):
        validate_model_based_cfg(run)
    cfg.world_model.inference_micro_batch_size = 4
    model = cfg.world_model_env.model
    model.serving.warmup = False
    with pytest.raises(ValueError, match="serving"):
        backend.validate_embodiments(configs)
    model.serving.warmup = True
    if isinstance(backend, GigaWorldBackend):
        model.assets_dir = "/your/path/other"
        with pytest.raises(ValueError, match="assets_dir"):
            backend.validate_embodiments(configs)
        model.assets_dir = str(tmp_path)
    model.checkpoint_dir = "/your/path/other"
    with pytest.raises(ValueError, match="checkpoint_dir"):
        backend.validate_embodiments(configs)


@pytest.fixture
def native_cpu(monkeypatch):
    from _fakes import sglang_standalone

    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    pytest.importorskip("sglang.multimodal_gen")
    state = sglang_standalone.module_state()
    try:
        sglang_standalone.set_unit_server_args()
        yield
    finally:
        sglang_standalone.restore_module_state(state)


def test_cosmos_native_groups_warmup_and_registry_decode(
    native_cpu, cosmos_export, tmp_path, monkeypatch
):
    from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler

    from rehearsal.serving.sglang.diffusion.group import GroupState
    from rehearsal.world_models.cosmos.serving import conditioners, pipeline, stages
    from rehearsal.world_models.cosmos.serving.execution import Protocol, Runtime
    from rehearsal.world_models.gigaworld.serving.pipeline import (
        GigaWorldSamplingParams,
    )

    monkeypatch.setattr(
        conditioners.cond, "text_token_ids", lambda text, tokenizer: [1, 2]
    )
    protocols = {
        name: Protocol(entry, conditioners.make_conditioner(entry, tmp_path, None))
        for name, entry in load_protocols(tmp_path).items()
    }
    transformer = torch.nn.Module()
    transformer.proj_in = torch.nn.Linear(1, 1)
    transformer.encode_text = lambda tokens: SimpleNamespace(
        lengths=[len(t) for t in tokens]
    )
    transformer.rope_cache = lambda positions, dtype: positions
    runtime = Runtime(transformer, None, None, protocols)
    args = SimpleNamespace(
        pipeline_config=SimpleNamespace(
            warmup_group_size=2, supports_sequential_dit_inference=lambda: False
        )
    )
    groups = []
    scheduler = object.__new__(Scheduler)
    scheduler.server_args = args

    def build_request(server_args, branch, signature, *, request_id, warmup):
        assert warmup and branch.contract_id == signature["contract_id"]
        params = pipeline.CosmosWMSamplingParams(
            request_id=request_id, prompt=branch.task, seed=branch.seed, **signature
        )
        return SimpleNamespace(
            request_id=request_id,
            sampling_params=params,
            extra={cosmos.INPUT_KEY: branch.wire_inputs()},
            metrics=None,
        )

    monkeypatch.setattr(pipeline, "make_request", build_request)
    worker = SimpleNamespace(
        runtime=runtime, execute_group=lambda requests, args: groups.append(requests)
    )
    assert pipeline.CosmosWMPipeline.warm_up(worker, args) == {"groups": 4}
    assert [[b.sampling_params.contract_id for b in group] for group in groups] == [
        ["realworld"],
        ["realworld"] * 2,
        ["robodojo"],
        ["robodojo"] * 2,
    ]

    def signature(request):
        return dict(scheduler._sampling_param_signature_items(request))

    for group in [groups[1], groups[3]]:
        assert signature(group[0]) == signature(group[1])
        assert "seed" not in signature(group[0])
    assert (
        signature(groups[0][0])["contract_id"] != signature(groups[2][0])["contract_id"]
    )
    for key in DATASETS:
        result = signature(
            SimpleNamespace(sampling_params=GigaWorldSamplingParams(embodiment=key))
        )
        assert result["embodiment"] == key and "seed" not in result
    request = stages.CosmosRequestStage(runtime)
    with pytest.raises(ValueError, match="contract_id"):
        request.forward_group({}, [groups[0][0], groups[2][0]], args)
    monkeypatch.setattr(
        stages,
        "encode_frames",
        lambda vae, frames, device: torch.zeros(len(frames), 4, 1, 4, 6),
    )
    monkeypatch.setattr(
        stages,
        "decode_views",
        lambda vae, latents: torch.zeros(
            len(latents), CHUNK + 1, *SIZE, 3, dtype=torch.uint8
        ),
    )
    for group in groups:
        name = group[0].sampling_params.contract_id
        index = NAMES.index(name)
        state = GroupState(tuple(item.request_id for item in group))
        request.forward_group(state, group, args)
        stages.CosmosConditionEncodeStage(runtime).forward_group(state, group, args)
        stages.CosmosTextEncodingStage(runtime).forward_group(state, group, args)
        assert state["domain_ids"].tolist() == [index + 1] * len(group)
        if len(group) > 1:
            assert not torch.equal(state["payload"][0], state["payload"][1])
        assert not state["payload"][
            :, :, 20 + cosmos_export.embodiment(index).state.encoded_dim :
        ].any()
        # Decode the clean payload to check training normalization round-trips.
        state["payload"] = state["clean_payload"]
        stages.CosmosDecodeStage(runtime).forward_group(state, group, args)
        outputs = stages.CosmosOutputStage(runtime).forward_group(state, group, args)
        for item, output in zip(group, outputs, strict=True):
            ((_, states, info),) = output.output
            assert info["contract_id"] == name
            assert states.shape == (CHUNK + 1, (14, 16)[index])
            np.testing.assert_allclose(
                states[0], item.extra[cosmos.INPUT_KEY]["state"], atol=1e-6
            )


def _capture_scheduler():
    # Keep the engine's branch validation, signature and response paths.
    def make_request(server_args, *, request_id, branch, signature):
        return signature

    return SimpleNamespace(
        server_args=None, backend=SimpleNamespace(make_request=make_request)
    )


def test_cosmos_engine_binds_each_reply_to_its_branch(cosmos_export, tmp_path):
    from rehearsal.world_models.cosmos.serving.engine import CosmosSGLangEngine

    protocols = load_protocols(tmp_path)
    client = SimpleNamespace(
        contracts=protocols,
        _resources=_capture_scheduler(),
        _next_request_id=lambda: "test",
        _output_error=CosmosSGLangEngine._output_error,
    )
    branches = [
        cosmos.warmup_branch(
            protocols[name],
            state=np.zeros(protocols[name]["state_dim"]),
            seed=i,
            contract_id=name,
        )
        for i, name in enumerate(NAMES)
    ]
    signatures = CosmosSGLangEngine._build_requests(client, branches)
    assert [entry["contract_id"] for entry in signatures] == list(NAMES)
    with pytest.raises(ValueError, match="Unknown Cosmos contract_id"):
        CosmosSGLangEngine._build_requests(
            client, [replace(branches[0], contract_id="")]
        )
    replies = [
        SimpleNamespace(
            output=[(branch.frames, branch.state, {"contract_id": branch.contract_id})]
        )
        for branch in branches
    ]
    assert len(CosmosSGLangEngine._parse_outputs(client, replies, branches)) == 2
    with pytest.raises(cosmos.CosmosServingError, match="contract_id"):
        CosmosSGLangEngine._parse_outputs(client, replies[::-1], branches)


def test_gigaworld_engine_checks_canonical_reply_after_alias_resolution(giga_export):
    from rehearsal.world_models.gigaworld.serving.engine import GigaWorldSGLangEngine

    client = SimpleNamespace(
        _config=giga_export,
        _resources=_capture_scheduler(),
        _next_request_id=lambda: "test",
        _output_error=GigaWorldSGLangEngine._output_error,
    )
    branch = giga.GigaWorldBranch(
        frames=np.zeros((3, *SIZE, 3), np.uint8),
        states=np.zeros((2, 14)),
        actions=np.zeros((CHUNK, 20)),
        reference=np.zeros(14),
        task="test",
        seed=0,
    )
    requests = GigaWorldSGLangEngine._build_requests(
        client, [branch], embodiment=DATASETS[0]
    )
    expected = giga_export.embodiments.get(0).name
    assert requests[0]["embodiment"] == expected
    reply = SimpleNamespace(
        output=[(branch.frames, branch.states, branch.memory, {"embodiment": expected})]
    )
    assert (
        len(
            GigaWorldSGLangEngine._parse_outputs(
                client, [reply], [branch], embodiment=DATASETS[0]
            )
        )
        == 1
    )
    with pytest.raises(giga.GigaWorldServingError, match="embodiment"):
        GigaWorldSGLangEngine._parse_outputs(
            client, [reply], [branch], embodiment=DATASETS[1]
        )
