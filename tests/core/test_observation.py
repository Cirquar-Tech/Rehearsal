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

"""Camera names come from recording keys; consumers select cameras by name."""

import pytest
import torch

from rehearsal.core.observation import (
    IMAGES,
    camera_images,
    camera_name,
)


@pytest.mark.parametrize(
    ("key", "name"),
    [
        ("observation.images.head", "head"),
        ("observation.images.left_wrist", "left_wrist"),
        ("observation.images.wrist", "wrist"),
    ],
)
def test_camera_name_is_the_recording_key_suffix(key, name):
    assert camera_name(key) == name


@pytest.mark.parametrize(
    "key",
    [
        "observation.images.",
        "observation.images.left/rgb",
        "observation.image.left",
        "observation.state",
        "images.left",
        "left",
        "main_images",
        "extra_view_images[0]",
        "",
        None,
        3,
    ],
)
def test_camera_name_rejects_other_keys(key):
    with pytest.raises(ValueError):
        camera_name(key)


def _observation():
    return {
        IMAGES: {
            "left": torch.zeros(2, 4, 4, 3, dtype=torch.uint8),
            "right": torch.ones(2, 4, 4, 3, dtype=torch.uint8),
            "wrist": torch.full((2, 4, 4, 3), 2, dtype=torch.uint8),
        },
        "states": torch.zeros(2, 16),
        "task_descriptions": ["a", "b"],
    }


@pytest.mark.parametrize(
    "cameras",
    [
        ("left", "right", "wrist"),
        ("left", "wrist", "right"),
        ("wrist",),
        ["right", "left"],
    ],
)
def test_camera_images_follow_the_requested_order(cameras):
    observation = _observation()
    selected = camera_images(observation, cameras)
    assert len(selected) == len(cameras)
    for camera, image in zip(cameras, selected, strict=True):
        # The very tensor the observation holds: selection never copies.
        assert image is observation[IMAGES][camera]


def test_camera_images_accepts_a_generator_and_no_cameras():
    observation = _observation()
    assert camera_images(observation, ()) == []
    selected = camera_images(observation, (name for name in ("right", "left")))
    assert [int(image.max()) for image in selected] == [1, 0]


@pytest.mark.parametrize("missing", ["head", "main_images", "Left"])
def test_camera_images_rejects_a_missing_camera(missing):
    with pytest.raises(ValueError, match=rf"no camera {missing!r}"):
        camera_images(_observation(), ("left", missing))


def test_camera_images_rejects_a_none_camera():
    observation = _observation()
    observation[IMAGES]["wrist"] = None
    with pytest.raises(ValueError, match="no camera 'wrist'"):
        camera_images(observation, ("wrist",))
