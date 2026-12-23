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


"""Saros context conversion: named cameras, history frames and actions."""

import copy

import numpy as np
import pytest
import torch
from _fakes.saros import make_saros_config
from PIL import Image

from rehearsal.core.observation import IMAGES
from rehearsal.core.world_model_io import WorldModelContext
from rehearsal.world_models.saros.contract import validate_wan_temporal_config
from rehearsal.world_models.saros.data import (
    context_to_rollout_state,
    saros_cameras,
    saros_view_frames,
)

#: Camera names of the fake Saros sidecar, in its view_metadata order.
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
SIZE = (4, 6)


def _pattern(height: int, width: int, seed: int) -> torch.Tensor:
    """A non-constant uint8 RGB frame, so a resize changes pixel values."""
    rows = torch.arange(height)[:, None, None]
    cols = torch.arange(width)[None, :, None]
    channels = torch.arange(3)[None, None, :]
    return ((rows * 37 + cols * 11 + channels * 53 + seed * 29) % 256).to(torch.uint8)


def _pil_bilinear(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    height, width = size
    resized = Image.fromarray(image.numpy()).resize(
        (width, height), Image.Resampling.BILINEAR
    )
    return torch.from_numpy(np.array(resized, dtype=np.uint8))


def test_saros_cameras_follow_view_metadata(tmp_path) -> None:
    cfg, _ = make_saros_config(tmp_path)
    assert saros_cameras(cfg["view_metadata"]) == CAMERAS
    reordered = list(reversed(cfg["view_metadata"]))
    assert saros_cameras(reordered) == tuple(reversed(CAMERAS))
    assert saros_cameras(cfg["view_metadata"][:2]) == CAMERAS[:2]


@pytest.mark.parametrize("key", ["cam_high", "main_images", "observation.images."])
def test_saros_cameras_reject_keys_that_are_not_recording_cameras(key) -> None:
    with pytest.raises(ValueError, match="Camera keys must look like|Invalid camera"):
        saros_cameras([{"camera_key": key}])


def test_saros_resizes_a_native_camera_with_pil_bilinear() -> None:
    native = _pattern(8, 10, seed=1)
    frames = saros_view_frames(
        {IMAGES: {"cam_high": native}}, cameras=("cam_high",), image_size=SIZE
    )
    assert frames.dtype == torch.float32
    assert frames.shape == (1, *SIZE, 3)
    expected = _pil_bilinear(native, SIZE)
    assert not torch.equal(expected, native[: SIZE[0], : SIZE[1]])
    torch.testing.assert_close(frames[0], expected.float(), rtol=0, atol=0)


def test_saros_leaves_an_already_sized_camera_unchanged() -> None:
    image = _pattern(*SIZE, seed=2)
    original = image.clone()
    for value in (image, image.unsqueeze(0), image.numpy()):
        frames = saros_view_frames(
            {IMAGES: {"cam_high": value}}, cameras=("cam_high",), image_size=SIZE
        )
        torch.testing.assert_close(frames[0], original.float(), rtol=0, atol=0)
    assert torch.equal(image, original)


def test_saros_selects_cameras_in_view_order_regardless_of_dict_order() -> None:
    images = {
        camera: _pattern(*SIZE, seed=index) for index, camera in enumerate(CAMERAS)
    }
    shuffled = {
        "cam_right_wrist": images["cam_right_wrist"],
        "unused": _pattern(*SIZE, seed=9),
        "cam_high": images["cam_high"],
        "cam_left_wrist": images["cam_left_wrist"],
    }
    frames = saros_view_frames({IMAGES: shuffled}, cameras=CAMERAS, image_size=SIZE)
    assert frames.shape == (3, *SIZE, 3)
    for view, camera in enumerate(CAMERAS):
        torch.testing.assert_close(frames[view], images[camera].float(), rtol=0, atol=0)
    reversed_frames = saros_view_frames(
        {IMAGES: shuffled}, cameras=tuple(reversed(CAMERAS)), image_size=SIZE
    )
    torch.testing.assert_close(reversed_frames, frames.flip(0), rtol=0, atol=0)


def test_saros_mixes_native_and_sized_cameras_per_camera() -> None:
    native = _pattern(8, 12, seed=3)
    sized = _pattern(*SIZE, seed=4)
    frames = saros_view_frames(
        {IMAGES: {"cam_high": native, "cam_left_wrist": sized}},
        cameras=("cam_high", "cam_left_wrist"),
        image_size=SIZE,
    )
    torch.testing.assert_close(
        frames[0], _pil_bilinear(native, SIZE).float(), rtol=0, atol=0
    )
    torch.testing.assert_close(frames[1], sized.float(), rtol=0, atol=0)


def test_saros_raises_on_a_missing_camera() -> None:
    observation = {IMAGES: {"cam_high": _pattern(*SIZE, seed=0)}}
    with pytest.raises(ValueError, match="no camera 'cam_left_wrist'"):
        saros_view_frames(observation, cameras=CAMERAS, image_size=SIZE)
    with pytest.raises(ValueError, match="no camera 'cam_high'"):
        saros_view_frames(
            {IMAGES: {"cam_high": None}}, cameras=("cam_high",), image_size=SIZE
        )


@pytest.mark.parametrize(
    "image",
    [
        torch.zeros(*SIZE, 3, dtype=torch.float32),
        torch.zeros(3, *SIZE, dtype=torch.uint8),
        torch.zeros(2, *SIZE, 3, dtype=torch.uint8),
        torch.zeros(1, 2, *SIZE, 3, dtype=torch.uint8),
    ],
)
def test_saros_rejects_frames_that_are_not_one_uint8_rgb_image(image) -> None:
    with pytest.raises(ValueError, match="must be one uint8 RGB"):
        saros_view_frames(
            {IMAGES: {"cam_high": image}}, cameras=("cam_high",), image_size=SIZE
        )


def test_rollout_state_history_frames_are_condition_by_view() -> None:
    native = (8, 12)
    observations = [
        {
            IMAGES: {
                camera: _pattern(*native, seed=10 * frame + view)
                for view, camera in enumerate(reversed(CAMERAS))
            },
            "states": torch.full((1, 2), float(frame)),
        }
        for frame in range(5)
    ]
    original = copy.deepcopy(observations)
    state = context_to_rollout_state(
        WorldModelContext(condition_observations=observations, task_description="t"),
        cameras=CAMERAS,
        image_size=SIZE,
        state_keys=("states",),
    )
    assert set(state) == {
        "state",
        "history_frames",
        "step_count",
        "task_description",
    }
    assert state["history_frames"].shape == (5, 3, *SIZE, 3)
    for frame, observation in enumerate(original):
        for view, camera in enumerate(CAMERAS):
            torch.testing.assert_close(
                state["history_frames"][frame, view],
                _pil_bilinear(observation[IMAGES][camera], SIZE).float(),
                rtol=0,
                atol=0,
            )
    torch.testing.assert_close(state["state"], torch.full((2,), 4.0))
    assert state["task_description"] == "t"
    for frame, observation in enumerate(observations):
        for camera in CAMERAS:
            assert torch.equal(
                observation[IMAGES][camera], original[frame][IMAGES][camera]
            )


@pytest.mark.parametrize(
    ("condition_frame_length", "num_frames", "chunk"),
    [
        (1, 9, 8),
        (5, 13, 8),
        (9, 17, 8),
    ],
)
def test_validate_wan_temporal_config_accepts_latent_boundary_condition_windows(
    condition_frame_length,
    num_frames,
    chunk,
):
    temporal = validate_wan_temporal_config(
        num_frames=num_frames,
        condition_frame_length=condition_frame_length,
        chunk=chunk,
    )

    assert temporal["condition_frame_length"] == condition_frame_length
    assert temporal["num_frames"] == num_frames


@pytest.mark.parametrize(
    ("condition_frame_length", "num_frames", "chunk", "match"),
    [
        (3, 11, 8, "condition_length % 4 == 1"),
        (5, 12, 7, "target_length % 4 == 0"),
    ],
)
def test_validate_wan_temporal_config_rejects_invalid_temporal_settings(
    condition_frame_length,
    num_frames,
    chunk,
    match,
):
    with pytest.raises(ValueError, match=match):
        validate_wan_temporal_config(
            num_frames=num_frames,
            condition_frame_length=condition_frame_length,
            chunk=chunk,
        )
