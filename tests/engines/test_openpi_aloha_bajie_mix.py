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

"""Aloha and BAJIE transforms using external test configs.

``tests/fixtures/openpi/aloha_bajie_mix_transforms.json`` holds synthetic
statistics and rows with the outputs of the policy's own training transforms
(listed in its ``source``): the normalized model state of each input row, and
the environment actions of given model actions. Tokenization is left out on
both sides.
"""

import json

import numpy as np
import pytest
from _paths import REPO_ROOT
from openpi import transforms
from openpi.shared import normalize

from rehearsal.policies.openpi import openpi_transforms
from rehearsal.policies.openpi.dataconfig import (
    bajie_dataconfig,
    get_openpi_config,
    realworld_aloha_dataconfig,
)

FIXTURE = REPO_ROOT / "tests/fixtures/openpi/aloha_bajie_mix_transforms.json"
REFERENCE = json.loads(FIXTURE.read_text())
#: Rehearsal input key -> the branch's camera, per config.
CAMERAS = {
    "bajie": {
        "observation/image": "head",
        "observation/extra_view_image": "right_wrist",
    },
    "realworld": {
        "observation/image": "cam_high",
        "observation/wrist_image": "cam_left_wrist",
        "observation/extra_view_image": "cam_right_wrist",
    },
}


@pytest.fixture(autouse=True)
def without_tokenizer(monkeypatch):
    def model_transforms():
        return lambda model: transforms.Group(
            inputs=[
                transforms.ResizeImages(224, 224),
                transforms.PadStatesAndActions(32),
            ]
        )

    for module in (bajie_dataconfig, realworld_aloha_dataconfig):
        monkeypatch.setattr(module, "ModelTransformFactory", model_transforms)


@pytest.mark.parametrize("embodiment", sorted(CAMERAS))
def test_transforms_match_the_training_branch(tmp_path, embodiment):
    config_name = f"_fakes.policy_configs:{embodiment}"
    reference = REFERENCE[embodiment]
    stats = {
        name: normalize.NormStats(**{k: np.asarray(v) for k, v in values.items()})
        for name, values in reference["norm_stats"].items()
    }
    config = get_openpi_config(config_name, model_path=str(tmp_path))
    normalize.save(tmp_path / "assets" / config.data.assets.asset_id, stats)
    data = config.data.create(config.assets_dirs, config.model)
    assert data.use_quantile_norm
    inputs, outputs = openpi_transforms(config_name, data, stats)
    prepare, finish = transforms.compose(inputs), transforms.compose(outputs)
    rng = np.random.default_rng(0)
    for row in reference["rows"]:
        sample = {
            key: rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
            for key in CAMERAS[embodiment]
        }
        sample["observation/state"] = np.asarray(row["state"], dtype=np.float32)
        sample["prompt"] = "a task"
        prepared = prepare(sample)
        assert prepared["image_mask"] == row["image_mask"]
        assert prepared["state"].dtype == np.dtype(row["model_state_dtype"])
        np.testing.assert_array_equal(prepared["state"], row["model_state"])
        for key, slot in zip(
            CAMERAS[embodiment],
            ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
            if len(CAMERAS[embodiment]) == 3
            else ("base_0_rgb", "right_wrist_0_rgb"),
            strict=True,
        ):
            np.testing.assert_array_equal(prepared["image"][slot], sample[key])
        actions = finish(
            {
                "state": prepared["state"],
                "actions": np.asarray(row["model_actions"], dtype=np.float32),
            }
        )["actions"]
        assert actions.dtype == np.dtype(row["actions_dtype"])
        np.testing.assert_array_equal(actions, row["actions"])


def test_bajie_left_wrist_is_a_masked_black_image():
    config = get_openpi_config("_fakes.policy_configs:bajie")
    from rehearsal.policies.openpi.policies.bajie_policy import BAJIEInputs

    image = np.full((224, 224, 3), 7, dtype=np.uint8)
    inputs = BAJIEInputs()(
        {
            "observation/image": image,
            "observation/extra_view_image": image,
            "observation/state": np.zeros(11),
        }
    )
    assert not inputs["image"]["left_wrist_0_rgb"].any()
    assert inputs["image_mask"]["left_wrist_0_rgb"] == np.False_
    assert inputs["state"].dtype == np.float32
    assert config.model.action_horizon == 20 and config.model.pi05


def test_bounded_actions_decode_without_epsilon_or_clipping():
    from rehearsal.policies.openpi.normalization import bounded_actions

    stats = normalize.NormStats(
        mean=np.zeros(2),
        std=np.ones(2),
        q01=np.array([-2.0, 0.0]),
        q99=np.array([2.0, 0.0]),
    )
    actions = np.array([[1.5, 0.3, 9.0], [-1.0, -1.0, 4.0]], dtype=np.float32)
    decoded = bounded_actions(actions, stats)
    assert decoded.dtype == np.float32
    # Beyond the bounds, the constant value decodes to its lower end, padding passes.
    np.testing.assert_array_equal(decoded, [[3.0, 0.0, 9.0], [-2.0, 0.0, 4.0]])
