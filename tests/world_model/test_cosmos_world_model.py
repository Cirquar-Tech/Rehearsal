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

"""The Cosmos backend's requests and outputs, against a fake Cosmos engine."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rehearsal.core.observation import IMAGES
from rehearsal.core.world_model import WorldModelRolloutRequest
from rehearsal.core.world_model_io import ROLLOUT_CHUNK_INDEX, WorldModelContext
from rehearsal.serving.sglang.launcher import launch
from rehearsal.world_models import get_world_model_backend
from rehearsal.world_models.cosmos.model import (
    CosmosWorldModel,
    cosmos_serving_options,
    load_cosmos_contract,
)

CAMERAS = ("left", "right", "wrist")
CHUNK, ACTION_DIM, STATE_DIM, SIZE = 4, 12, 16, 8


class _Engine:
    """Predicts each view's input frame plus seed and step, and states 10*step."""

    def __init__(self, checkpoint, **kwargs):
        self.checkpoint, self.kwargs = checkpoint, kwargs
        self.sleeping = False
        self.calls, self.events = [], []

    def health(self):
        return {"alive": True, "responsive": True}

    def rollout(self, branches, *, num_inference_steps, sigma_shift):
        self.calls.append((list(branches), num_inference_steps, sigma_shift))
        predictions = []
        for branch in branches:
            steps = np.arange(CHUNK + 1).reshape(1, -1, 1, 1, 1)
            frames = (
                branch.frames[:, None].astype(np.int64) + branch.seed + steps
            ) % 256
            states = np.repeat(branch.state[None], CHUNK + 1, axis=0)
            states[:, 0] += 10 * np.arange(CHUNK + 1)
            predictions.append(
                SimpleNamespace(frames=frames.astype(np.uint8), states=states)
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
    contract = {
        "embodiment": "robocasa",
        "views": list(CAMERAS),
        "height": SIZE,
        "width": SIZE,
        "chunk_length": CHUNK,
        "action_dim": ACTION_DIM,
        "state_dim": STATE_DIM,
    }
    (tmp_path / "cosmos_wm_serving.json").write_text(json.dumps(contract))
    return tmp_path


#: The Cosmos recipes' serving settings, but
#: resident between rollouts.
SERVING = {
    "batching_delay_ms": 50.0,
    "reply_timeout_s": 1800.0,
    "release_memory": False,
    "warmup": True,
}


def _cfg(checkpoint, *, serving=None, **overrides):
    return OmegaConf.create(
        {
            "checkpoint_dir": str(checkpoint),
            "embodiment": "robocasa",
            "view_padding_y": 0,
            "image_size": [SIZE, SIZE],
            "cameras": list(CAMERAS),
            "seed": 7,
            "num_inference_steps": 30,
            "sigma_shift": 5.0,
            "condition_length": 1,
            "target_length": CHUNK,
            "inference_micro_batch_size": 4,
            "serving": {**SERVING, **(serving or {})},
            **overrides,
        }
    )


def _context(value, chunk_index=0, size=SIZE):
    observation = {
        IMAGES: {
            camera: torch.full((size, size, 3), value + view, dtype=torch.uint8)
            for view, camera in enumerate(CAMERAS)
        },
        "states": torch.arange(STATE_DIM, dtype=torch.float32) + value,
    }
    return WorldModelContext(
        condition_observations=[observation],
        condition_actions=[],
        task_description=f"task {value}",
        metadata={ROLLOUT_CHUNK_INDEX: chunk_index, "step_count": 0},
    )


def _model(checkpoint, **overrides):
    engines = []

    def factory(path, **kwargs):
        engines.append(_Engine(path, **kwargs))
        return engines[-1]

    return CosmosWorldModel(
        _cfg(checkpoint, **overrides), engine_factory=factory
    ), engines


def test_backend_borrows_the_worker_scheduler(checkpoint, monkeypatch):
    from rehearsal.world_models.cosmos import serving

    engines = []

    def factory(*args, **kwargs):
        engines.append(_Engine(*args, **kwargs))
        return engines[-1]

    monkeypatch.setattr(serving, "CosmosSGLangEngine", factory)
    cfg = _cfg(checkpoint, serving={"release_memory": True})
    backend = get_world_model_backend("cosmos")
    handle = launch(backend.serving_spec(cfg))
    model = backend.build(cfg, engine=handle.endpoint)
    assert model.engine is handle.endpoint
    handle.wake()
    model.offload()
    model.close()
    assert engines[0].events == ["sleep", "wake"]
    handle.close()
    assert engines[0].events == ["sleep", "wake", "shutdown"]


def test_engine_starts_on_the_checkpoint_with_the_micro_batch(checkpoint):
    model, (engine,) = _model(checkpoint)
    assert engine.checkpoint == checkpoint.resolve()
    assert engine.kwargs["batching_max_size"] == 4
    assert engine.kwargs["dp_size"] == 1 and engine.kwargs["warmup"] is True
    assert set(engine.kwargs["server_args"]) == {"master_port", "scheduler_port"}
    assert engine.events == []  # release_memory is off by default
    assert model.reload() == {"module_reloaded": 0.0}
    assert model.offload() == {"module_offloaded": 0.0}
    model.close()
    assert engine.events == ["shutdown"]


def test_robocasa_backend_declares_executed_actions():
    from _fakes.recipe import compose_case

    cfg = compose_case("robocasa", wm="cosmos")
    spec = get_world_model_backend("cosmos").spec(cfg)
    assert spec.action_space == "executed_osc12"


def test_release_memory_sleeps_outside_rollouts(checkpoint):
    model, (engine,) = _model(checkpoint, serving={"release_memory": True})
    assert engine.events == ["sleep"]
    assert model.reload()["module_reloaded"] == 1.0
    assert model.offload()["module_offloaded"] == 1.0
    assert engine.events == ["sleep", "wake", "sleep"]


def test_rollout_sends_current_views_state_chunk_and_seed(checkpoint):
    model, (engine,) = _model(checkpoint)
    # The second context is larger and is resized to the served size.
    contexts = [_context(10), _context(20, chunk_index=3, size=2 * SIZE)]
    policy = torch.arange(2 * CHUNK * ACTION_DIM, dtype=torch.float32).reshape(
        2, CHUNK, ACTION_DIM
    )
    output = model.rollout(
        WorldModelRolloutRequest.from_policy_actions(contexts, policy, lambda a: a * 2)
    )
    ((branches, steps, shift),) = engine.calls
    assert (steps, shift) == (30, 5.0)
    assert [branch.seed for branch in branches] == [7, 10]
    assert [branch.task for branch in branches] == ["task 10", "task 20"]
    for index, branch in enumerate(branches):
        assert (
            branch.frames.shape == (3, SIZE, SIZE, 3)
            and branch.frames.dtype == np.uint8
        )
        np.testing.assert_array_equal(branch.actions, (policy[index] * 2).numpy())
        assert branch.state.dtype == np.float64 and branch.state.shape == (STATE_DIM,)
    assert (branches[1].frames[2] == 22).all()  # uniform frames survive the resize

    # Row 0 reconstructs the input: the chunk is rows 1..T.
    assert len(output.observations) == CHUNK
    first, last = output.observations[0], output.observations[-1]
    assert tuple(last[IMAGES]) == CAMERAS
    assert last[IMAGES]["wrist"].shape == (2, SIZE, SIZE, 3)
    assert (last[IMAGES]["wrist"][0] == 12 + 7 + CHUNK).all()
    assert first["states"].dtype == torch.float32
    assert first["states"][:, 0].tolist() == [10 + 10, 20 + 10]
    assert last["task_descriptions"] == ["task 10", "task 20"]
    nxt = output.next_contexts[0]
    assert len(nxt.condition_observations) == 1
    assert nxt.condition_observations[0]["states"][0] == 10 + 10 * CHUNK
    metadata = dict(output.metadata)
    assert set(metadata.pop("timing")) == {
        "prepare_time",
        "engine_time",
        "postprocess_time",
    }
    assert metadata == {"prediction_type": "dense", "chunk_width": CHUNK}


def test_four_views_are_padded_only_on_the_engine_boundary(checkpoint):
    cameras = (*CAMERAS, "extra")
    path = checkpoint / "cosmos_wm_serving.json"
    contract = json.loads(path.read_text())
    pad = 2
    contract.update(views=cameras, height=SIZE + 2 * pad)
    path.write_text(json.dumps(contract))
    model, (engine,) = _model(checkpoint, cameras=cameras, view_padding_y=pad)
    context = _context(1)
    pixels = torch.arange(SIZE * SIZE * 3, dtype=torch.uint8).reshape(SIZE, SIZE, 3)
    views = {name: pixels + i for i, name in enumerate(cameras)}
    context.condition_observations[0][IMAGES] = views
    output = model.rollout(
        WorldModelRolloutRequest.from_policy_actions(
            [context], torch.zeros(1, CHUNK, ACTION_DIM)
        )
    )
    (branch,) = engine.calls[0][0]
    assert branch.frames.shape == (4, SIZE + 2 * pad, SIZE, 3)
    assert not branch.frames[:, :pad].any() and not branch.frames[:, -pad:].any()
    next_views = output.next_contexts[0].condition_observations[-1][IMAGES]
    for i, name in enumerate(cameras):
        np.testing.assert_array_equal(branch.frames[i, pad:-pad], views[name].numpy())
        expected = views[name] + branch.seed + CHUNK
        torch.testing.assert_close(output.observations[-1][IMAGES][name][0], expected)
        torch.testing.assert_close(next_views[name], expected)
    model.close()


@pytest.mark.parametrize("padding", [-1, True, 1])
def test_view_padding_must_match_the_checkpoint(checkpoint, padding):
    from rehearsal.embodiments import get_embodiment

    model = _cfg(checkpoint, view_padding_y=padding)
    cfg = SimpleNamespace(
        world_model_env=SimpleNamespace(model=model),
        world_model=SimpleNamespace(
            condition_length=1, target_length=CHUNK, num_images_in_input=len(CAMERAS)
        ),
    )
    with pytest.raises(ValueError, match="view_padding_y"):
        get_world_model_backend("cosmos").validate_offline_cfg(
            cfg, get_embodiment("robocasa")
        )


def test_serving_options_reject_keys_from_other_backends():
    options = cosmos_serving_options({**SERVING, "reply_timeout_s": 60})
    assert options["reply_timeout_s"] == 60.0 and "compile" not in options
    with pytest.raises(ValueError, match="must set exactly"):
        cosmos_serving_options({**SERVING, "compile": True})
    with pytest.raises(ValueError, match="must set exactly"):
        cosmos_serving_options({"reply_timeout_s": 60})
    with pytest.raises(ValueError, match="warmup must be boolean"):
        cosmos_serving_options({**SERVING, "warmup": "yes"})
    with pytest.raises(ValueError, match="reply_timeout_s must be finite and positive"):
        cosmos_serving_options({**SERVING, "reply_timeout_s": 0})


def test_an_unconverted_checkpoint_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="converted Cosmos serving checkpoint"):
        load_cosmos_contract(tmp_path)
