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

"""CPU coverage of diffusion engine ownership and model-specific conditioning."""

import random
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from _fakes.realworld import make_realworld_config

from rehearsal.serving.sglang.diffusion import engine as diffusion
from rehearsal.serving.sglang.diffusion.engine import (
    EngineResources,
    SGLangEngine,
    SGLangServerBackend,
    SGLangServingError,
)
from rehearsal.serving.sglang.diffusion.execution import GroupMember
from rehearsal.serving.sglang.diffusion.launch import DiffusionSpec
from rehearsal.serving.sglang.launcher import launch
from rehearsal.utils import ports
from rehearsal.world_models.cosmos.conditioning.transforms import (
    ActionTransformPipeline,
)
from rehearsal.world_models.cosmos.config import CosmosPromptConfig
from rehearsal.world_models.cosmos.serving import CosmosSGLangEngine
from rehearsal.world_models.cosmos.serving.conditioning import (
    action_stream,
    idle_frames,
    payload,
)
from rehearsal.world_models.gigaworld.memory import (
    MemoryLayout,
    append_history,
    assemble_memory,
)
from rehearsal.world_models.gigaworld.serving import GigaWorldSGLangEngine
from rehearsal.world_models.saros.serving import SarosSGLangEngine
from rehearsal.world_models.saros.serving.contract import (
    SarosBranch,
    canonical_views_json,
    request_signature,
)
from rehearsal.world_models.saros.serving.execution import (
    group_request,
    rollout_outputs,
)
from rehearsal.world_models.saros.serving.runtime import SarosServingRuntime
from rehearsal.world_models.saros.world_model import SarosConfig


@pytest.mark.parametrize(
    ("model", "engine"),
    [
        ("saros", SarosSGLangEngine),
        ("cosmos", CosmosSGLangEngine),
        ("gigaworld", GigaWorldSGLangEngine),
    ],
)
def test_diffusion_plugins_share_one_lifecycle(model, engine):
    assert issubclass(engine, SGLangEngine)
    assert engine._plugin_module == f"rehearsal.world_models.{model}.serving.plugin"


@pytest.mark.parametrize("failure", ["factory", "health", "sleep", None])
def test_diffusion_releases_ports_and_engine_on_failure_or_close(
    tmp_path, monkeypatch, failure
):
    lock = ports.ProcessPortLock(tmp_path)
    monkeypatch.setattr(ports, "NODE_PORTS", lock)
    reserved = []
    engine = Mock()
    engine.shutdown.return_value = []
    engine.health.return_value = {"alive": True, "responsive": failure != "health"}
    if failure == "sleep":
        engine.sleep.side_effect = RuntimeError("test sleep")

    def factory(*, server_args):
        reserved.extend(server_args.values())
        if failure == "factory":
            raise RuntimeError("test factory")
        return engine

    spec = DiffusionSpec(factory, release_memory=True)
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            launch(spec)
    else:
        handle = launch(spec)
        assert handle.endpoint.rollout is engine.rollout and handle.sleeping
        assert all(not lock.acquire(port) for port in reserved)
        handle.close()
        handle.close()
    assert len(set(reserved)) == 2
    assert engine.shutdown.call_count == int(failure != "factory")
    for port in reserved:
        assert lock.acquire(port)
        lock.release(port)


class _TestEngine(SGLangEngine):
    _plugin_module = "test.model"
    _pipeline_name = "TestPipeline"


@pytest.mark.parametrize(
    ("scenario", "error"),
    [
        ("second_rank", "second rank"),
        ("eof", "before readiness"),
        ("error", "failed to initialize"),
        ("timeout", "timed out"),
        ("ready", None),
    ],
)
def test_scheduler_launch_reaps_started_workers(monkeypatch, scenario, error):
    """Exercise real spawn, readiness pipes, and teardown without loading CUDA."""

    def spec(*, rank, pipe_writer, **kwargs):
        if rank == 1:
            raise RuntimeError("cannot build second rank")
        # Queue the reply here. The spawned process just sleeps until reaped.
        if scenario in {"error", "ready"}:
            pipe_writer.send({"status": scenario})
        return 60

    if scenario == "timeout":

        def no_reply(pending, timeout):
            assert pending and 0 < timeout <= 1800
            return []

        monkeypatch.setattr(diffusion, "wait", no_reply)
    runtime = "sglang.multimodal_gen.runtime."
    for name, module in {
        "managers.worker_bootstrap": SimpleNamespace(
            SchedulerProcessSpec=spec,
            ServerArgsPayload=SimpleNamespace(capture=lambda args: args),
            bootstrap_scheduler_process=time.sleep,
        ),
        "observability.metrics": SimpleNamespace(configure_metrics=Mock()),
        "utils.logging_utils": SimpleNamespace(configure_logger=Mock()),
    }.items():
        monkeypatch.setitem(sys.modules, runtime + name, module)

    started = []
    backend = Mock(error=SGLangServingError)
    backend.max_timeout_s.return_value = 1800
    backend.build_server_args.return_value = SimpleNamespace(
        enable_metrics=False,
        num_gpus=2 if scenario == "second_rank" else 1,
        nnodes=1,
        node_rank=0,
    )

    def launch_workers(args, *, timeout_s):
        for process in SGLangServerBackend.launch(backend, args, timeout_s=timeout_s):
            started.append(process)
            yield process

    backend.launch = launch_workers
    ports = {"master_port": 20111, "scheduler_port": 20112}
    try:
        if error:
            with pytest.raises(SGLangServingError, match=error):
                _TestEngine("unused", backend=backend, server_args=ports)
            backend.make_client.assert_not_called()
        else:
            backend.make_client.return_value.forward = AsyncMock()
            engine = _TestEngine("unused", backend=backend, server_args=ports)
            assert engine.shutdown(timeout_s=0) == []
            backend.make_client.assert_called_once()
        assert len(started) == 1
        assert not started[0].is_alive()
    finally:
        for process in started:
            if process.is_alive():
                process.kill()
                process.join()


@pytest.mark.parametrize("fail", [False, True])
def test_engine_releases_its_temporary_directory(tmp_path, fail):
    from rehearsal.serving.sglang.diffusion.manifest import (
        Component,
        write_model_directory,
    )

    directory = write_model_directory(
        tmp_path,
        pipeline_class_name="TestPipeline",
        components={"test": Component("example", "Test", config={})},
    )
    backend = Mock()
    backend.max_timeout_s.return_value = 1800
    backend.launch.return_value = []
    if fail:
        backend.build_server_args.side_effect = ValueError("bad server arguments")
        with pytest.raises(ValueError, match="bad server arguments"):
            _TestEngine(directory, backend=backend)
    else:
        engine = _TestEngine(directory, backend=backend)
        try:
            assert len(list(tmp_path.glob("*/model_index.json"))) == 1
        finally:
            engine.shutdown()
    assert list(tmp_path.iterdir()) == []


def test_failed_diffusion_client_initialization_closes_the_partial_client():
    client = Mock()
    client.initialize.side_effect = ValueError("client initialization failed")
    backend = Mock()
    backend.max_timeout_s.return_value = 1800
    backend.launch.return_value = []
    backend.make_client.return_value = client
    with pytest.raises(ValueError, match="client initialization failed"):
        _TestEngine(
            "unused",
            backend=backend,
            server_args={"master_port": 20111, "scheduler_port": 20112},
        )
    client.close.assert_called_once()


def test_shutdown_does_not_resolve_reaped_worker_pids(monkeypatch):
    import psutil

    lookup = Mock()
    monkeypatch.setattr(psutil, "Process", lookup)
    dead = SimpleNamespace(pid=123, is_alive=lambda: False)
    assert diffusion._process_tree([dead]) == []
    lookup.assert_not_called()


def test_scheduler_itself_is_reaped_only_by_multiprocessing(monkeypatch):
    import psutil

    root, compiler = Mock(), Mock()
    root.children.return_value = [compiler]
    monkeypatch.setattr(psutil, "Process", lambda pid: root)
    assert diffusion._process_tree([Mock(pid=101)]) == [compiler]


def test_shutdown_retains_children_when_scheduler_exits_on_request(monkeypatch):
    import psutil

    resources = EngineResources()
    scheduler = Mock(pid=None)
    scheduler.is_alive.return_value = True
    compiler = Mock()

    async def shutdown(*args, **kwargs):
        scheduler.is_alive.return_value = False

    def descendants(processes):
        return [compiler] if scheduler.is_alive() else []

    monkeypatch.setattr(diffusion, "_process_tree", descendants)
    monkeypatch.setattr(psutil, "wait_procs", lambda handles, timeout: (handles, []))
    resources.processes = [scheduler]
    resources.client = SimpleNamespace(forward=shutdown, close=Mock())
    resources.backend = SimpleNamespace(shutdown_request=lambda: "shutdown")
    resources.start_loop()
    assert resources.close(timeout_s=0) == []
    assert not scheduler.is_alive()
    scheduler.terminate.assert_not_called()
    compiler.terminate.assert_called_once()


def test_shared_engine_shutdown_releases_client_and_loop_once():
    resources = EngineResources()
    client = SimpleNamespace(forward=AsyncMock(), close=Mock())
    resources.client = client
    process = SimpleNamespace(
        pid=None,
        is_alive=Mock(return_value=True),
        join=Mock(),
        terminate=Mock(),
        kill=Mock(),
    )
    resources.processes = [process]
    resources.backend = SimpleNamespace(shutdown_request=lambda: "shutdown")
    process.terminate.side_effect = lambda: setattr(
        process.is_alive, "return_value", False
    )
    resources.start_loop()
    assert resources.close(timeout_s=0) == []
    assert resources.close(timeout_s=0) == []
    assert not resources.thread.is_alive()
    client.forward.assert_awaited_once_with("shutdown", timeout_ms=5000)
    client.close.assert_called_once()
    process.terminate.assert_called_once()
    process.kill.assert_not_called()


def test_gigaworld_memory_preserves_first_frame_and_latest_history():
    layout = MemoryLayout(long=4, mid=2, short=1)
    memory = torch.arange(8.0).view(1, 1, 8, 1, 1)
    updated = append_history(
        memory, torch.tensor([8.0, 9.0]).view(1, 1, 2, 1, 1), layout
    )
    parts = assemble_memory(updated, layout)
    assert parts.long.flatten().tolist() == [3, 4, 5, 6]
    assert parts.mid.flatten().tolist() == [7, 8]
    assert parts.short.flatten().tolist() == [0, 9]
    assert parts.short_positions.tolist() == [0, 7]
    assert layout.window_positions(2).tolist() == [8, 9]


def test_cosmos_osc_rotation_and_native_payload_channels():
    actions = np.zeros((8, 12), dtype=np.float32)
    stream = action_stream(actions)
    assert stream.shape == (8, 15)
    assert idle_frames(stream, fps=20) == 8
    config = {
        "chunk_length": 8,
        "max_action_dim": 64,
        "action_stream_dim": 15,
        "state_stream_dim": 20,
    }
    result = payload(stream, torch.ones(20), config)
    assert result.shape == (17, 64)
    torch.testing.assert_close(result[:8, :15], stream)
    assert not result[:8, 15:].any() and not result[8:, :15].any()
    assert (result[8:, 15:35] == 1).all() and not result[:, 35:].any()


def test_cosmos_registry_uses_the_checkpoint_caption_and_state_layout():
    config = SimpleNamespace(
        model=SimpleNamespace(max_action_dim=12),
        prompt=SimpleNamespace(
            format_prompt_as_json=True, append_duration_fps_timestamps=True
        ),
    )
    transform = ActionTransformPipeline(config)
    data = transform(
        {
            "mode": "forward_dynamics",
            "ai_caption": "Lift the cup.",
            "viewpoint": "third_person_view",
            "conditioning_fps": torch.tensor(20),
            "video": torch.zeros(3, 5, 240, 320, dtype=torch.uint8),
            "action": torch.ones(4, 3),
            "state": torch.full((5, 4), 2.0),
        }
    )
    assert data["action"].shape == (9, 12)
    assert (data["action"][:4, :3] == 1).all() and not data["action"][:4, 3:].any()
    assert not data["action"][4:, :3].any() and (data["action"][4:, 3:7] == 2).all()
    assert not data["action"][:, 7:].any()
    assert data["ai_caption"]["fps"] == 20
    assert "Lift the cup" in str(data["ai_caption"])
    assert data["video"].shape[-2:] == tuple(data["image_size"][:2])


@pytest.mark.parametrize("idle_count", [0, 4])
def test_cosmos_plain_caption_preserves_idle_frames_without_sampling(idle_count):
    config = SimpleNamespace(
        model=SimpleNamespace(max_action_dim=12),
        prompt=CosmosPromptConfig(
            format_prompt_as_json=False,
            append_viewpoint_info=False,
            append_duration_fps_timestamps=False,
            append_resolution_info=False,
        ),
    )
    transform = ActionTransformPipeline(config)
    sample = {
        "mode": "forward_dynamics",
        "ai_caption": "Lift the cup.",
        "idle_frames": torch.tensor(idle_count),
        "video": torch.zeros(3, 5, 240, 320, dtype=torch.uint8),
        "action": torch.ones(4, 3),
    }
    rng = random.getstate()
    caption = transform(sample)["ai_caption"]
    assert random.getstate() == rng
    assert caption == f"Lift the cup. IdleFrames: {idle_count} out of 4."


def test_saros_group_keeps_native_clocks_masks_and_order(tmp_path, monkeypatch):
    cfg, sidecar = make_realworld_config(tmp_path, monkeypatch)
    world = SarosConfig.from_dict(sidecar)
    runtime = SarosServingRuntime(
        world, transformer=torch.nn.Identity(), vae=torch.nn.Identity(), device="cpu"
    )

    def member(index):
        branch = SarosBranch(
            condition_images=np.full(
                (len(cfg["view_metadata"]), 5, 16, 16, 3), index, np.uint8
            ),
            actions=np.ones((24, 20), np.float32),
            condition_states=np.ones((5, 14), np.float32),
            action_valid_mask=np.array([False, False] + [True] * 22),
            state_valid_mask=np.array([False, False, True, True, True]),
            task=f"task {index}",
            seed=index,
        )
        signature = request_signature(
            branch,
            embodiment=cfg["domain"],
            views_json=canonical_views_json(cfg["view_metadata"]),
            prediction_frames=20,
            num_inference_steps=3,
            sigma_shift=5.0,
        )
        return GroupMember(
            str(index),
            SimpleNamespace(prompt=branch.task, seed=index, **signature),
            branch.wire_inputs(),
        )

    members = [member(3), member(7)]
    prepared = runtime.prepare_request(group_request(members))
    assert prepared.condition_images[:, 0, 0, 0, 0, 0].tolist() == [3, 7]
    assert tuple(prepared.task_texts) == ("task 3", "task 7")
    assert not prepared.actions[:, :2].any()
    assert not prepared.action_timestamps[:, :2].any()
    inputs = runtime.prepare_denoising(
        prepared, torch.zeros(2, len(cfg["view_metadata"]), 48, 2, 1, 1), seed=[3, 7]
    )
    assert inputs.actions.shape == (2, 24, 64)
    torch.testing.assert_close(inputs.state_times[0], torch.arange(25) / 30)
    frames = torch.zeros(2, len(cfg["view_metadata"]), 20, 3, 1, 1)
    frames[1] = 1
    result = SimpleNamespace(frames=frames, states=None, state_timestamps=None)
    outputs = rollout_outputs(result, members)
    assert outputs[0][0].max() == 0 and outputs[1][0].min() == 255
    assert outputs[1][3]["group_request_ids"] == ["3", "7"]


@pytest.mark.gpu
@pytest.mark.parametrize(
    "model,architecture",
    [
        ("saros", "SarosWanTransformer3DModel"),
        ("cosmos", "CosmosWMTransformer"),
        ("gigaworld", "GigaWorldHeliosTransformer"),
    ],
)
def test_sglang_resolves_external_plugins_in_a_fresh_process(model, architecture):
    """Run SGLang discovery exactly once per interpreter, as a WM replica does."""
    if not torch.cuda.is_available():
        pytest.skip("SGLang plugin discovery needs CUDA")
    import os
    import subprocess
    import sys

    package = f"rehearsal.world_models.{model}.serving"
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """
import importlib
import sys
from sglang.multimodal_gen.registry import get_pipeline_class
from sglang.multimodal_gen.runtime.models.registry import ModelRegistry
package, architecture = sys.argv[1:]
name = importlib.import_module(package + ".contract").PIPELINE_NAME
pipeline = get_pipeline_class(name)
assert pipeline.__module__ == package + ".pipeline"
cls, _ = ModelRegistry.resolve_model_cls([architecture])
assert cls.__module__ == package + ".dit" and cls.__name__ == architecture
""",
            package,
            architecture,
        ],
        env={**os.environ, "SGLANG_EXTERNAL_MODEL_PACKAGE": package + ".plugin"},
        check=True,
        timeout=180,
    )
