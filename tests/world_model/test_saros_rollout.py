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

"""Weightless checks for the exact Saros inference and REHEARSAL tensor contracts."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from _fakes.realworld import make_realworld_config
from _fakes.recipe import saros_sampling, saros_serving
from PIL import Image

from rehearsal.core.observation import CAMERA_KEY_PREFIX, IMAGES
from rehearsal.embodiments.aloha_realworld.saros_adapter import RealWorldWanAdapter
from rehearsal.utils.ports import ephemeral_port_range
from rehearsal.world_models.saros import bridge as saros_bridge
from rehearsal.world_models.saros.serving.contract import (
    SarosBranch,
    SarosPrediction,
    SarosServingAssets,
    SarosServingShape,
)

#: Camera names of the generic Saros fake sidecar, in its view order.
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def _pil_bilinear(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    height, width = size
    resized = Image.fromarray(image.numpy()).resize(
        (width, height), Image.Resampling.BILINEAR
    )
    return torch.from_numpy(np.array(resized, dtype=np.uint8))


class _Engine:
    """Records the requests a real ``SarosSGLangEngine`` would serve.

    Each branch predicts its last condition frame for every step; its states
    carry its seed. Groups follow ``batching_max_size`` in submission order.
    """

    def __init__(self, checkpoint: str, assets: Any, **kwargs: Any) -> None:
        self.checkpoint, self.assets, self.kwargs = checkpoint, assets, kwargs
        self.calls: list[dict[str, Any]] = []
        self.events: list[str] = []
        self.sleeping = False
        self.closed = False

    def health(self):
        return {"alive": True, "responsive": True}

    def sleep(self) -> None:
        self.events.append("sleep")
        self.sleeping = True

    def wake(self) -> None:
        self.events.append("wake")
        self.sleeping = False

    def shutdown(self) -> list[int]:
        self.closed = True
        return []

    def rollout(self, branches: list[Any], **kwargs: Any) -> list[Any]:
        assert not self.sleeping, "rollout while asleep"
        assert all(isinstance(branch, SarosBranch) for branch in branches)
        self.calls.append({"branches": copy.deepcopy(branches), **kwargs})
        size = self.kwargs["batching_max_size"]
        predictions = []
        for start in range(0, len(branches), size):
            group = [f"r{index}" for index in range(start, start + size)][
                : len(branches) - start
            ]
            for branch in branches[start : start + size]:
                last = branch.condition_images[:, -1]
                frames = np.repeat(
                    last[:, None], kwargs["prediction_frames"], axis=1
                ).copy()
                states = np.full(
                    (kwargs["prediction_frames"], 14), float(branch.seed), np.float32
                )
                predictions.append(
                    SarosPrediction(frames, states, None, {"group_request_ids": group})
                )
        # A deliberately mutating server must not touch caller images.
        for branch in branches:
            branch.condition_images[...] = 0
            branch.condition_states[...] = 0
        return predictions


def _api(engine_type: Any = _Engine) -> SimpleNamespace:
    return SimpleNamespace(
        SarosSGLangEngine=engine_type,
        SarosBranch=SarosBranch,
        SarosServingAssets=SarosServingAssets,
        SarosServingShape=SarosServingShape,
    )


@pytest.fixture
def bridge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request: pytest.FixtureRequest
) -> Any:
    engines: list[_Engine] = []

    def factory(*args: Any, **kwargs: Any) -> _Engine:
        engines.append(_Engine(*args, **kwargs))
        return engines[-1]

    cfg = {
        "init_checkpoint": str(tmp_path / "weights.safetensors"),
        "vae_path": str(tmp_path / "vae"),
        "text_encoder_path": str(tmp_path / "text_encoder"),
        "tokenizer_path": str(tmp_path / "tokenizer"),
        "domain": "aloha_arx_x5",
        "image_size": list(
            p if isinstance(p := getattr(request, "param", (2, 4)), tuple) else (2, 4)
        ),
        "view_metadata": [{"camera_key": CAMERA_KEY_PREFIX + c} for c in CAMERAS],
        "condition_length": 5,
        "target_length": 20,
        **saros_sampling(),
        "inference_micro_batch_size": 1,
        # Resident between rollouts unless the test asks.
        "serving": saros_serving(release_memory=False),
    }
    sidecar = {
        "version": 1,
        "embodiments": {
            "embodiments": [
                {
                    "id": 16,
                    "name": "aloha_arx_x5_commanded_eef_16",
                    "dataset": "aloha_arx_x5",
                    "action": {"dim": 20},
                    "state": {"dim": 14},
                }
            ]
        },
    }
    release = getattr(request, "param", None) == "release_memory"
    if release:
        cfg["image_size"] = [2, 4]
        cfg["serving"] = saros_serving(release_memory=True)
    realworld_cfg, payload = make_realworld_config(tmp_path / "realworld", monkeypatch)
    adapter = RealWorldWanAdapter(realworld_cfg, payload)
    monkeypatch.setattr(saros_bridge, "validate_saros_config", lambda *a, **k: sidecar)
    monkeypatch.setattr(saros_bridge, "_load_api", lambda: _api(factory))
    model = saros_bridge.SarosRolloutBridge(cfg, adapter=adapter)
    (engine,) = engines
    # A worker reloads the frozen model before every rollout phase.
    model.reload()
    return SimpleNamespace(model=model, engine=engine)


def _branches(bridge: Any) -> list[Any]:
    """Every branch submitted so far, in order."""
    return [branch for call in bridge.engine.calls for branch in call["branches"]]


def _inputs(
    view_size: tuple[int, int] = (2, 4),
) -> tuple[dict[str, Any], torch.Tensor]:
    height, width = view_size
    frames = torch.empty(2, 5, 3, height, width, 3, dtype=torch.uint8)
    for batch in range(2):
        for time in range(5):
            for view in range(3):
                pixels = frames[batch, time, view]
                pixels[..., 0] = batch * 80 + view * 10 + time
                pixels[..., 1] = (torch.arange(height) % 251)[:, None]
                pixels[..., 2] = (torch.arange(width) % 253)[None, :]
    return {
        "history_frames": frames,
        "history_actions": torch.arange(2 * 4 * 20).reshape(2, 4, 20).float(),
        "history_action_valid_mask": torch.tensor(
            [[False, False, False, True], [True, True, True, True]]
        ),
        "history_states": torch.arange(2 * 5 * 14).reshape(2, 5, 14).float() / 100,
        "history_state_valid_mask": torch.tensor(
            [[False, False, False, True, True], [True, True, True, True, True]]
        ),
        "task_description": ["pass block left", "pass block right"],
        "wan_rollout_seed": [0, 1],
    }, torch.arange(2 * 20 * 20).reshape(2, 20, 20).float()


def test_the_engine_serves_the_configured_shape_and_sleeps_until_reloaded(
    bridge: Any, tmp_path: Path
) -> None:
    model, engine = bridge.model, bridge.engine
    assert model.wan_module is model
    assert model.rollout_method_name == "rollout_step"
    assert model.require_predicted_states
    assert engine.checkpoint == str((tmp_path / "weights.safetensors").resolve())
    assert engine.assets == SarosServingAssets(
        vae=str((tmp_path / "vae").resolve()),
        text_encoder=str((tmp_path / "text_encoder").resolve()),
        tokenizer=str((tmp_path / "tokenizer").resolve()),
    )
    kwargs = engine.kwargs
    assert kwargs["dp_size"] == 1
    assert kwargs["batching_max_size"] == model.inference_micro_batch_size == 1
    assert kwargs["compile"] is True and "native_blocks" not in kwargs
    assert kwargs["batching_delay_ms"] == 50.0
    assert kwargs["reply_timeout_s"] == 1800.0
    # Reserved ports, not ones the kernel picks (EADDRINUSE at start-up).
    assert set(kwargs["server_args"]) == {"master_port", "scheduler_port"}
    low, high = ephemeral_port_range()
    assert not any(low <= port <= high for port in kwargs["server_args"].values())
    (shape,) = kwargs["warmup_shapes"]
    assert shape == SarosServingShape(
        embodiment="aloha_arx_x5",
        condition_frames=5,
        prediction_frames=20,
        height=2,
        width=4,
        views=tuple({"camera_key": CAMERA_KEY_PREFIX + c} for c in CAMERAS),
    )
    assert list(model.parameters()) == []
    model.train()
    assert not model.training
    # By default the engine stays on the GPU: reload and offload do nothing.
    assert model.offload() == {"module_offloaded": 0.0}
    assert model.reload() == {"module_reloaded": 0.0}
    assert engine.events == []
    model.close()
    assert engine.closed


@pytest.mark.parametrize("bridge", ["release_memory"], indirect=True)
def test_release_memory_sleeps_the_engine_outside_rollouts(bridge: Any) -> None:
    model, engine = bridge.model, bridge.engine
    # Started asleep like a CPU-loaded model; the fixture reloaded it once.
    assert engine.events == ["sleep", "wake"]
    assert model.reload()["module_reloaded"] == 0.0
    offloaded = model.offload()
    assert offloaded["module_offloaded"] == 1.0 and offloaded["sleep_seconds"] >= 0
    assert model.offload() == {"module_offloaded": 0.0}
    reloaded = model.reload(device="cuda:3")
    assert reloaded["module_reloaded"] == 1.0 and reloaded["wake_seconds"] >= 0
    assert engine.events == ["sleep", "wake", "sleep", "wake"]


@pytest.mark.parametrize("tuple_tasks", [False, True])
@pytest.mark.parametrize("bridge", [(2, 4), (256, 256), (240, 320)], indirect=True)
def test_layout_colors_masks_sampling_and_native_states_are_exact(
    bridge: Any, tuple_tasks: bool
) -> None:
    height, width = bridge.model.height, bridge.model.width
    states, actions = _inputs((height, width))
    if tuple_tasks:
        states["task_description"] = tuple(states["task_description"])
    original = copy.deepcopy(states)
    output = bridge.model.rollout_step(states, actions)
    (call,) = bridge.engine.calls
    assert call["embodiment"] == "aloha_arx_x5"
    assert call["prediction_frames"] == 20
    assert call["num_inference_steps"] == 50
    assert call["sigma_shift"] == 5.0
    assert [view["camera_key"] for view in call["views"]] == [
        CAMERA_KEY_PREFIX + camera for camera in CAMERAS
    ]
    assert len(output.observations) == 20
    assert output.metadata["prediction_type"] == "dense"
    assert output.metadata["chunk_width"] == 20
    assert output.metadata["actual_micro_batch_sizes"] == [1, 1]
    assert bridge.model.cameras == CAMERAS
    for index, branch in enumerate(call["branches"]):
        assert branch.condition_images.shape == (3, 5, height, width, 3)
        for view in range(3):
            np.testing.assert_array_equal(
                branch.condition_images[view],
                original["history_frames"][index, :, view].numpy(),
            )
        np.testing.assert_array_equal(
            branch.actions[:4], original["history_actions"][index].numpy()
        )
        np.testing.assert_array_equal(branch.actions[4:], actions[index].numpy())
        np.testing.assert_array_equal(
            branch.action_valid_mask[:4],
            original["history_action_valid_mask"][index].numpy(),
        )
        assert branch.action_valid_mask[4:].all()
        np.testing.assert_array_equal(
            branch.condition_states, original["history_states"][index].numpy()
        )
        np.testing.assert_array_equal(
            branch.state_valid_mask,
            original["history_state_valid_mask"][index].numpy(),
        )
        assert branch.task == original["task_description"][index]
        assert branch.seed == index
    torch.testing.assert_close(states["history_frames"], original["history_frames"])
    torch.testing.assert_close(states["history_states"], original["history_states"])
    for observation in output.observations:
        assert observation["task_descriptions"] == list(original["task_description"])
        assert "states" not in observation
        assert observation["wan_native_states"].shape == (2, 14)
        assert observation["wan_native_states"][0].sum() == 0
        assert observation["wan_native_states"][1].sum() == 14
        assert set(observation) == {IMAGES, "wan_native_states", "task_descriptions"}
        assert tuple(observation[IMAGES]) == CAMERAS
        for view, camera in enumerate(CAMERAS):
            image = observation[IMAGES][camera]
            assert image.dtype == torch.uint8
            assert image.shape == (2, height, width, 3)
            torch.testing.assert_close(image, original["history_frames"][:, -1, view])
    output.observations[0]["task_descriptions"][0] = "changed downstream"
    assert states["task_description"] == original["task_description"]
    assert all(
        obs["task_descriptions"] == list(original["task_description"])
        for obs in output.observations[1:]
    )


def test_branches_are_submitted_together_and_grouped_by_the_micro_batch_size(
    bridge: Any,
) -> None:
    bridge.engine.kwargs["batching_max_size"] = 2
    states, actions = _inputs()
    output = bridge.model.rollout_step(states, actions)
    (call,) = bridge.engine.calls
    assert [branch.seed for branch in call["branches"]] == [0, 1]
    assert all(branch.reference_pose_xyzw is not None for branch in call["branches"])
    assert output.metadata["actual_micro_batch_sizes"] == [2]
    for observation in output.observations:
        torch.testing.assert_close(
            observation["wan_native_states"][:, 0], torch.tensor([0.0, 1.0])
        )


def test_seeds_follow_branches_across_reordering_and_retries(bridge: Any) -> None:
    states, actions = _inputs()
    reordered = {
        key: value.flip(0) if isinstance(value, torch.Tensor) else value[::-1]
        for key, value in states.items()
    }
    first = bridge.model.rollout_step(reordered, actions.flip(0))
    second = bridge.model.rollout_step(reordered, actions.flip(0))
    assert [branch.seed for branch in _branches(bridge)] == [1, 0, 1, 0]
    for output in (first, second):
        assert all(
            obs["task_descriptions"] == reordered["task_description"]
            for obs in output.observations
        )
    torch.testing.assert_close(
        first.final_obs["wan_native_states"], second.final_obs["wan_native_states"]
    )


@pytest.mark.parametrize("bridge", ["release_memory"], indirect=True)
def test_a_rollout_while_offloaded_fails_instead_of_waking(bridge: Any) -> None:
    bridge.model.offload()
    states, actions = _inputs()
    with pytest.raises(AssertionError, match="asleep"):
        bridge.model.rollout_step(states, actions)


def test_native_serving_api_imports_without_sglang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rehearsal.world_models.saros import serving

    assert saros_bridge._load_api() is serving
    monkeypatch.setattr(saros_bridge.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="SGLang Diffusion"):
        saros_bridge.load_saros_engine_class()


def test_chunk_reference_metadata_uses_each_last_native_state_in_xyzw_order(bridge):
    states, actions = _inputs()
    original = states["history_states"].clone()
    bridge.model.rollout_step(states, actions)
    fk = bridge.model.adapter.fk
    for index, branch in enumerate(_branches(bridge)):
        pose = torch.from_numpy(fk.endposes_from_qpos(original[index, -1].numpy()))
        expected = pose[:, [0, 1, 2, 4, 5, 6, 3]].reshape(14)
        np.testing.assert_allclose(
            branch.reference_pose_xyzw.reshape(14), expected.double().numpy()
        )
        np.testing.assert_array_equal(branch.condition_states, original[index].numpy())
    torch.testing.assert_close(states["history_states"], original)


def test_chunk_reference_requires_valid_last_native_state(bridge):
    states, actions = _inputs()
    states["history_state_valid_mask"][0, -1] = False
    with pytest.raises(ValueError, match="action reference"):
        bridge.model.rollout_step(states, actions)
    assert not bridge.engine.calls


def test_base_serving_runs_compiled_blocks_and_needs_every_setting() -> None:
    from rehearsal.world_models.saros.contract import saros_serving_options

    assert saros_serving_options(saros_serving()) == {
        "compile": True,
        "batching_delay_ms": 50.0,
        "reply_timeout_s": 1800.0,
        "release_memory": True,
    }
    assert saros_serving_options(saros_serving(compile=False))["compile"] is False
    with pytest.raises(ValueError, match="must set exactly"):
        saros_serving_options({"compile": True})
    # The rewritten Saros engine has no native_blocks option.
    with pytest.raises(ValueError, match="must set exactly"):
        saros_serving_options({**saros_serving(), "native_blocks": True})


@pytest.mark.parametrize(
    "value,message",
    [
        ({"dp_size": 2}, "must set exactly"),
        ({"compile": "true"}, "boolean"),
        ({"release_memory": 1}, "boolean"),
        ({"batching_delay_ms": -1}, "non-negative"),
        ({"reply_timeout_s": 0}, "positive"),
        ({"reply_timeout_s": float("inf")}, "finite"),
    ],
)
def test_serving_options_are_validated(value: dict, message: str) -> None:
    from rehearsal.world_models.saros.contract import saros_serving_options

    with pytest.raises(ValueError, match=message):
        saros_serving_options(saros_serving(**value))


def test_float_history_frames_become_uint8(bridge: Any) -> None:
    states, actions = _inputs()
    states["history_frames"] = states["history_frames"].float()
    bridge.model.rollout_step(states, actions)
    assert _branches(bridge)[0].condition_images.dtype == np.uint8
