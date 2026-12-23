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

"""The GigaWorld backend's requests, memory chaining and outputs, against a fake engine.

The RoboCasa test configuration uses three 256x256 views, native16, 5 condition
states, 20 predicted frames, an 80-frame history and a [48, 20, 16, 48] memory.
"""

import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _paths import FIXTURES_DIR
from omegaconf import OmegaConf

from rehearsal.core.observation import IMAGES
from rehearsal.core.world_model import WorldModelRolloutRequest
from rehearsal.core.world_model_io import (
    FIRST_FRAME,
    HISTORY_FRAMES,
    ROLLOUT_CHUNK_INDEX,
    WorldModelContext,
)
from rehearsal.embodiments.robocasa.poses import yaw_only_base
from rehearsal.serving.sglang.launcher import launch
from rehearsal.world_models import get_world_model_backend
from rehearsal.world_models.gigaworld.backend import GigaWorldBackend
from rehearsal.world_models.gigaworld.model import (
    MEMORY,
    GigaWorldWorldModel,
    gigaworld_serving_options,
    load_gigaworld_config,
    resolve_state_transform,
)

CAMERAS = ("left", "right", "wrist")
CHUNK, ACTION_DIM, STATE_DIM, SIZE = 20, 12, 16, 256
MEMORY_SHAPE = (48, 20, 16, 48)
SERVING = {
    "compile": True,
    "batching_delay_ms": 50.0,
    "reply_timeout_s": 1800.0,
    "release_memory": False,
    "warmup": True,
}


class _Engine:
    """Predicts frames current + seed + step, states 10*step, and a memory
    holding how many history frames (or 1000 + the old memory) it saw."""

    def __init__(self, checkpoint, assets, **kwargs):
        self.checkpoint, self.assets, self.kwargs = checkpoint, assets, kwargs
        self.sleeping = False
        self.calls, self.events = [], []

    def health(self):
        return {"alive": True, "responsive": True}

    def rollout(self, branches, *, embodiment, num_inference_steps):
        self.calls.append((list(branches), embodiment, num_inference_steps))
        predictions = []
        for branch in branches:
            steps = np.arange(1, CHUNK + 1).reshape(1, -1, 1, 1, 1)
            frames = (
                branch.frames[:, None].astype(np.int64) + branch.seed + steps
            ) % 256
            states = np.repeat(branch.states[-1:], CHUNK, axis=0).astype(np.float32)
            states[:, 0] += 10 * np.arange(1, CHUNK + 1)
            # A base orientation with roll/pitch errors for the state transform.
            states[:, 10:14] = [0.003, -0.002, 0.6, 0.8]
            if branch.memory is not None:
                memory = np.full(MEMORY_SHAPE, 1000 + branch.memory.flat[0], np.float32)
            else:
                count = (
                    0
                    if branch.history_frames is None
                    else branch.history_frames.shape[1]
                )
                memory = np.full(MEMORY_SHAPE, count, np.float32)
            predictions.append(
                SimpleNamespace(
                    frames=frames.astype(np.uint8), states=states, memory=memory
                )
            )
        return predictions

    def sleep(self):
        self.sleeping = True
        self.events.append("sleep")

    def wake(self):
        self.sleeping = False
        self.events.append("wake")

    def shutdown(self):
        self.events.append("shutdown")
        return []


@pytest.fixture
def checkpoint(tmp_path):
    shutil.copy(FIXTURES_DIR / "gigaworld/gigaworld_config.json", tmp_path)
    return tmp_path


def _cfg(checkpoint, *, serving=None, **overrides):
    return OmegaConf.create(
        {
            "checkpoint_dir": str(checkpoint),
            "assets_dir": str(checkpoint),
            "embodiment": "robocasa",
            "domain": "robocasa_osc12",
            "cameras": list(CAMERAS),
            "seed": 7,
            "num_inference_steps": 20,
            "condition_length": 5,
            "target_length": CHUNK,
            "inference_micro_batch_size": 8,
            "state_transform": None,
            "serving": {**SERVING, **(serving or {})},
            **overrides,
        }
    )


def _model(checkpoint, **overrides):
    engines = []

    def factory(path, assets, **kwargs):
        engines.append(_Engine(path, assets, **kwargs))
        return engines[-1]

    return GigaWorldWorldModel(
        _cfg(checkpoint, **overrides), engine_factory=factory
    ), engines


def _observation(value):
    return {
        IMAGES: {
            camera: torch.full((1, SIZE, SIZE, 3), value + view, dtype=torch.uint8)
            for view, camera in enumerate(CAMERAS)
        },
        "states": (torch.arange(STATE_DIM, dtype=torch.float32) + value)[None],
    }


def _context(value, *, conditions=5, history=None, chunk_index=0):
    metadata = {ROLLOUT_CHUNK_INDEX: chunk_index, "step_count": 0}
    if history:
        metadata[HISTORY_FRAMES] = {
            camera: torch.full((history, SIZE, SIZE, 3), view, dtype=torch.uint8)
            for view, camera in enumerate(CAMERAS)
        }
        metadata[FIRST_FRAME] = {
            camera: torch.full((SIZE, SIZE, 3), 50 + view, dtype=torch.uint8)
            for view, camera in enumerate(CAMERAS)
        }
    return WorldModelContext(
        condition_observations=[_observation(value + i) for i in range(conditions)],
        condition_actions=[torch.zeros(ACTION_DIM)] * (conditions - 1),
        task_description=f"task {value}",
        metadata=metadata,
    )


def _request(contexts):
    policy = torch.rand(len(contexts), CHUNK, ACTION_DIM)
    return WorldModelRolloutRequest.from_policy_actions(
        contexts, policy, lambda a: a * 2
    ), policy


def test_the_backend_is_registered():
    assert isinstance(get_world_model_backend("gigaworld"), GigaWorldBackend)


def test_backend_borrows_the_worker_scheduler(checkpoint, monkeypatch):
    from rehearsal.world_models.gigaworld import serving

    engines = []

    def factory(*args, **kwargs):
        engines.append(_Engine(*args, **kwargs))
        return engines[-1]

    monkeypatch.setattr(serving, "GigaWorldSGLangEngine", factory)
    cfg = _cfg(checkpoint, serving={"release_memory": True})
    backend = get_world_model_backend("gigaworld")
    handle = launch(backend.serving_spec(cfg))
    model = backend.build(cfg, engine=handle.endpoint)
    assert model.engine is handle.endpoint
    handle.wake()
    model.offload()
    model.close()
    assert engines[0].events == ["sleep", "wake"]
    handle.close()
    assert engines[0].events == ["sleep", "wake", "shutdown"]


def test_engine_starts_on_the_checkpoint_assets_and_micro_batch(checkpoint):
    model, (engine,) = _model(checkpoint)
    assert engine.checkpoint == engine.assets == checkpoint.resolve()
    assert engine.kwargs["batching_max_size"] == 8 and engine.kwargs["dp_size"] == 1
    assert engine.kwargs["compile"] is True and engine.kwargs["warmup"] is True
    assert set(engine.kwargs["server_args"]) == {"master_port", "scheduler_port"}
    assert engine.events == []
    assert model.reload() == {"module_reloaded": 0.0}
    model.close()
    assert engine.events == ["shutdown"]


def test_robocasa_backend_declares_executed_actions():
    from _fakes.recipe import compose_case

    cfg = compose_case("robocasa", wm="gigaworld")
    spec = get_world_model_backend("gigaworld").spec(cfg)
    assert spec.action_space == "executed_osc12"


def test_release_memory_sleeps_outside_rollouts(checkpoint):
    model, (engine,) = _model(checkpoint, serving={"release_memory": True})
    assert engine.events == ["sleep"]
    assert model.reload()["module_reloaded"] == 1.0
    assert model.offload()["module_offloaded"] == 1.0
    assert engine.events == ["sleep", "wake", "sleep"]


def test_first_chunk_sends_history_then_the_returned_memory(checkpoint):
    model, (engine,) = _model(
        checkpoint, state_transform="rehearsal.embodiments.robocasa.poses:yaw_only_base"
    )
    # A mid-episode anchor with 30 recorded frames before it, and one at frame 0.
    contexts = [_context(10, history=30), _context(20, conditions=1)]
    request, policy = _request(contexts)
    output = model.rollout(request)
    ((branches, embodiment, steps),) = engine.calls
    assert (embodiment, steps) == ("robocasa_osc12", 20)
    assert [branch.seed for branch in branches] == [7, 7]
    assert [branch.task for branch in branches] == ["task 10", "task 20"]
    first, second = branches
    assert first.frames.shape == (3, SIZE, SIZE, 3) and (first.frames[2] == 16).all()
    assert first.states.shape == (5, STATE_DIM) and first.states.dtype == np.float64
    np.testing.assert_array_equal(first.states[:, 0], np.arange(10, 15))
    np.testing.assert_array_equal(first.actions, (policy[0] * 2).double().numpy())
    assert first.memory is None
    assert first.history_frames.shape == (3, 30, SIZE, SIZE, 3)
    assert (first.history_frames[1] == 1).all() and (first.first_frame[2] == 52).all()
    assert second.states.shape == (1, STATE_DIM)
    assert second.memory is second.history_frames is second.first_frame is None

    assert len(output.observations) == CHUNK
    last = output.observations[-1]
    assert tuple(last[IMAGES]) == CAMERAS and last[IMAGES]["wrist"].shape == (
        2,
        SIZE,
        SIZE,
        3,
    )
    assert (last[IMAGES]["wrist"][0] == 16 + 7 + CHUNK).all()
    states = last["states"]
    assert states.dtype == torch.float32 and states.shape == (2, STATE_DIM)
    assert states[:, 0].tolist() == [14 + 10 * CHUNK, 20 + 10 * CHUNK]
    # The predicted base orientation keeps only its heading.
    torch.testing.assert_close(states, yaw_only_base(states))
    assert states[0, 10:12].tolist() == [0.0, 0.0]

    nxt = output.next_contexts
    for context, history in zip(nxt, (30, 0), strict=True):
        assert (
            HISTORY_FRAMES not in context.metadata
            and FIRST_FRAME not in context.metadata
        )
        assert context.metadata[MEMORY].shape == MEMORY_SHAPE
        assert (context.metadata[MEMORY] == history).all()
        assert len(context.condition_observations) == 5
    # The anchor contexts keep their history (the offline cache shares them).
    assert HISTORY_FRAMES in contexts[0].metadata

    nxt = [c.with_metadata({**c.metadata, ROLLOUT_CHUNK_INDEX: 1}) for c in nxt]
    model.rollout(_request(nxt)[0])
    branches = engine.calls[-1][0]
    assert [branch.seed for branch in branches] == [8, 8]
    assert (branches[0].memory == 30).all() and branches[0].history_frames is None
    # The second chunk starts from the last predicted frame and 5 states.
    assert (branches[0].frames[0] == (10 + 4 + 7 + CHUNK) % 256).all()
    assert branches[0].states.shape == (5, STATE_DIM)
    assert branches[0].states[-1, 0] == 14 + 10 * CHUNK


def test_a_context_with_memory_and_history_is_refused(checkpoint):
    model, _ = _model(checkpoint)
    context = _context(10, history=20)
    context.metadata[MEMORY] = np.zeros(MEMORY_SHAPE, np.float32)
    with pytest.raises(ValueError, match="memory or history, not both"):
        model.rollout(_request([context])[0])


def test_views_of_another_size_are_resized_to_the_served_size(checkpoint):
    model, (engine,) = _model(checkpoint)
    context = _context(10, conditions=1, history=3)
    context.condition_observations[-1][IMAGES]["left"] = torch.full(
        (1, 128, 96, 3), 9, dtype=torch.uint8
    )
    context.metadata[HISTORY_FRAMES]["right"] = torch.full(
        (3, 64, 64, 3), 4, dtype=torch.uint8
    )
    model.rollout(_request([context])[0])
    (branch,) = engine.calls[0][0]
    assert branch.frames.shape == (3, SIZE, SIZE, 3) and (branch.frames[0] == 9).all()
    assert branch.history_frames.shape == (3, 3, SIZE, SIZE, 3)
    assert (branch.history_frames[1] == 4).all()
    context.condition_observations[-1][IMAGES]["left"] = torch.zeros(
        (1, 128, 96, 4), dtype=torch.uint8
    )
    with pytest.raises(ValueError, match="uint8 RGB \\[H,W,3\\]"):
        model.rollout(_request([context])[0])


def test_serving_options_and_state_transform_are_checked():
    options = gigaworld_serving_options({**SERVING, "reply_timeout_s": 60})
    assert options["reply_timeout_s"] == 60.0
    with pytest.raises(ValueError, match="must set exactly"):
        gigaworld_serving_options({**SERVING, "native_blocks": True})
    with pytest.raises(ValueError, match="must set exactly"):
        gigaworld_serving_options({**SERVING, "sigma": 1})
    with pytest.raises(ValueError, match="must set exactly"):
        gigaworld_serving_options({k: v for k, v in SERVING.items() if k != "compile"})
    with pytest.raises(ValueError, match="compile must be boolean"):
        gigaworld_serving_options({**SERVING, "compile": 1})
    assert resolve_state_transform(None) is None
    assert resolve_state_transform(
        "rehearsal.embodiments.robocasa.poses:yaw_only_base"
    ) is (yaw_only_base)
    with pytest.raises(ValueError, match=r"package\.module:function"):
        resolve_state_transform("yaw_only_base")
    with pytest.raises(ValueError, match="not callable"):
        resolve_state_transform("rehearsal.embodiments.robocasa.poses:BASE_QUAT")


def test_a_directory_without_a_sidecar_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a GigaWorld checkpoint"):
        load_gigaworld_config(tmp_path)
