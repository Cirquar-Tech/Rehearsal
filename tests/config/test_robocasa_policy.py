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

"""Camera, padded z-score and original EMA state contracts without large weights."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _fakes.robocasa import observation, policy_assets
from _paths import REPO_ROOT
from omegaconf import OmegaConf
from openpi import transforms
from openpi.shared.normalize import NormStats
from openpi_client import image_tools

from rehearsal.embodiments.robocasa.policy_observation import robocasa_policy_states
from rehearsal.embodiments.robocasa.poses import native_to_policy_state
from rehearsal.policies.openpi.contracts import (
    openpi_tokenizer_path,
    validate_checkpoint,
)
from rehearsal.policies.openpi.dataconfig import get_openpi_config
from rehearsal.policies.openpi.policies.robocasa_policy import (
    RoboCasaInputs,
    RoboCasaOutputs,
)
from rehearsal.policies.openpi.policy import OpenPIInputs


def _camera_inputs(source):
    """Read the camera mapping and resolution from the OpenPI config."""
    openpi = OmegaConf.to_container(
        OmegaConf.load(
            REPO_ROOT / "configs/embodiment/robocasa.yaml"
        ).actor.model.openpi
    )
    # Wan/RM camera order is left/right/wrist; OpenPI's is left/wrist/right.
    assert list(openpi["cameras"].items()) == [
        ("observation/image", "left"),
        ("observation/wrist_image", "wrist"),
        ("observation/right_image", "right"),
    ]
    assert openpi["image_resolution"] == [224, 224]
    robot = SimpleNamespace(cameras=openpi["cameras"])
    inputs = OpenPIInputs(
        config=SimpleNamespace(image_resolution=openpi["image_resolution"]),
        embodiments={"robocasa": robot},
    )
    return inputs._camera_inputs(source, robot.cameras)


def _native_observation(frame, batch):
    """The fake's RoboCasa observation, one ``[H, W, 3]`` (or batched) per camera."""
    source = observation(frame)
    # Every camera is one RGB frame per row: drop any leading singleton view axis.
    images = {
        name: image.reshape(256, 256, 3) for name, image in source["images"].items()
    }
    if batch is not None:
        images = {
            name: image.unsqueeze(0).repeat(batch, 1, 1, 1)
            for name, image in images.items()
        }
        source["states"] = source["states"].unsqueeze(0).repeat(batch, 1)
    source["images"] = images
    source["task_descriptions"] = ["exact instruction"] * (batch or 1)
    return source


@pytest.mark.parametrize("batch", [None, 1, 3])
def test_policy_camera_order_native_state_and_private_rgb_copies(batch):
    source = _native_observation(3, batch)
    before = copy.deepcopy(source)
    # The world-model env worker hands the policy embodiment policy states.
    env_obs = {**source, "states": robocasa_policy_states(source)}
    result = _camera_inputs(env_obs)
    shape = () if batch is None else (batch,)
    assert set(result) == {
        "prompt",
        "observation/state",
        "observation/image",
        "observation/wrist_image",
        "observation/right_image",
    }
    assert result["prompt"] == source["task_descriptions"]
    assert result["observation/state"].shape == (*shape, 16)
    for target, value in (
        ("observation/image", 3),  # left
        ("observation/wrist_image", 5),  # wrist
        ("observation/right_image", 4),  # right
    ):
        assert result[target].shape == (*shape, 224, 224, 3)
        assert result[target].dtype == torch.uint8
        # Square 256 -> 224 resize-with-pad needs no padding.
        assert (result[target] == value).all()
    # The shared observation keeps its native 256x256 cameras.
    for name, image in before["images"].items():
        torch.testing.assert_close(source["images"][name], image)
    torch.testing.assert_close(source["states"], before["states"])
    result["observation/image"].zero_()
    assert (source["images"]["left"] == 3).all()


def test_resize_matches_original_client_and_offline_policy_state_is_preserved():
    source = _native_observation(0, None)
    source["images"]["left"] = torch.from_numpy(
        np.random.default_rng(7).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    )
    recorded = source["states"].clone()
    recorded[3:7] *= -1  # preserve exact recorded sign
    source["extras"] = {"policy_states": recorded}
    states = robocasa_policy_states(source)
    torch.testing.assert_close(states, recorded)
    env_obs = {**source, "states": states}
    result = _camera_inputs(env_obs)
    np.testing.assert_array_equal(
        result["observation/image"].numpy(),
        image_tools.resize_with_pad(source["images"]["left"].numpy(), 224, 224),
    )
    torch.testing.assert_close(result["observation/state"], recorded)


def test_policy_states_rotate_native_grip_states_without_recorded_ones():
    source = _native_observation(5, 2)
    states = robocasa_policy_states(source)
    np.testing.assert_allclose(
        states.numpy(), native_to_policy_state(source["states"].numpy())
    )
    assert states.shape == (2, 16) and states.dtype == torch.float32
    # A private copy: the native observation states are untouched.
    states.zero_()
    assert source["states"].abs().sum() > 0


@pytest.mark.parametrize(
    "recorded",
    [torch.zeros(15), torch.zeros(2, 16), torch.full((16,), float("nan"))],
)
def test_policy_states_reject_mismatched_recorded_states(recorded):
    source = _native_observation(0, None)
    source["extras"] = {"policy_states": recorded}
    with pytest.raises(ValueError, match="native16 batch shape"):
        robocasa_policy_states(source)


def test_policy_input_requires_every_configured_camera():
    source = _native_observation(0, None)
    del source["images"]["wrist"]
    with pytest.raises(ValueError, match="no camera 'wrist'"):
        _camera_inputs(source)


def test_pad_before_zscore_and_inverse_returns_only_raw_osc12():
    data = {
        key: np.full((224, 224, 3), i, np.uint8)
        for i, key in enumerate(
            ("observation/image", "observation/wrist_image", "observation/right_image")
        )
    }
    data.update(
        {
            "observation/state": np.arange(16, dtype=np.float32),
            "actions": np.arange(240, dtype=np.float32).reshape(20, 12),
            "prompt": "place bread",
        }
    )
    padded = RoboCasaInputs()(data)
    assert padded["state"].shape == (32,)
    assert padded["actions"].shape == (20, 32)
    assert all(padded["image_mask"].values())
    assert not padded["state"][16:].any() and not padded["actions"][:, 12:].any()
    stats = {
        key: NormStats(mean=np.ones(32) * 2, std=np.arange(32) + 1)
        for key in ("state", "actions")
    }
    normalized = transforms.Normalize(stats, use_quantiles=False)(padded)
    np.testing.assert_allclose(
        normalized["state"], (padded["state"] - 2) / (np.arange(32) + 1 + 1e-6)
    )
    restored = transforms.Unnormalize(stats, use_quantiles=False)(normalized)
    np.testing.assert_allclose(
        RoboCasaOutputs()(restored)["actions"], data["actions"], atol=2e-5
    )
    assert RoboCasaOutputs()(restored)["actions"].max() > 1  # no global clipping


def test_external_policy_stats_path_and_normalization(tmp_path, monkeypatch):
    cache = tmp_path / "openpi"
    tokenizer = cache / "big_vision/paligemma_tokenizer.model"
    tokenizer.parent.mkdir(parents=True)
    tokenizer.write_bytes(b"local-tokenizer-fixture")
    monkeypatch.setenv("OPENPI_DATA_HOME", str(cache))
    monkeypatch.setattr(
        "rehearsal.policies.openpi.dataconfig.robocasa_dataconfig.ModelTransformFactory",
        lambda: lambda model: transforms.Group(),
    )
    root = policy_assets(tmp_path / "policy")
    validate_checkpoint("_fakes.policy_configs:robocasa", root)
    config = get_openpi_config("_fakes.policy_configs:robocasa", model_path=root)
    data = config.data.create(config.assets_dirs, config.model)
    assert not data.use_quantile_norm and config.model.discrete_state_input
    assert data.asset_id == "test_robocasa"
    assert len(data.norm_stats["state"].mean) == 32
    path = Path(root) / "config.json"
    meta = json.loads(path.read_text())
    meta["normalization"]["use_quantile_norm"] = True
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="use_quantile_norm must be False"):
        validate_checkpoint("_fakes.policy_configs:robocasa", root)


def test_missing_or_expired_tokenizer_fails_without_download(tmp_path, monkeypatch):
    from openpi.shared import download

    monkeypatch.setenv("OPENPI_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(
        download, "maybe_download", lambda *a, **kw: pytest.fail("No download")
    )
    with pytest.raises(FileNotFoundError, match="OPENPI_DATA_HOME"):
        openpi_tokenizer_path()
    path = tmp_path / "big_vision/paligemma_tokenizer.model"
    path.parent.mkdir()
    path.write_bytes(b"local-tokenizer-fixture")
    assert openpi_tokenizer_path() == path
    monkeypatch.setattr(download, "_should_invalidate_cache", lambda *a: True)
    with pytest.raises(ValueError, match="expired"):
        openpi_tokenizer_path()
