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

"""Aloha's rubric reward: three views side by side, judged from pictures alone,
on windows of the real recordings."""

import json
import shutil

import numpy as np
import pytest
import torch
from _fakes.realworld import (
    RUBRIC_ID,
    realworld_data_config,
    write_lerobot_source,
    write_rubric_files,
)
from _fakes.reward_protocols import protocol_path
from PIL import Image

from rehearsal.core.observation import IMAGES
from rehearsal.core.world_model_io import ROLLOUT_CHUNK_INDEX, WorldModelEnvOutput
from rehearsal.data.anchors import SUBTASK
from rehearsal.embodiments import get_embodiment
from rehearsal.embodiments.aloha_realworld.contexts import (
    CAMERAS,
    RealWorldOfflineContextDataset,
)
from rehearsal.embodiments.aloha_realworld.rubric import RUBRICS
from rehearsal.embodiments.aloha_realworld.rubric_reward import (
    AlohaRealWorldRubricRewardModel,
)
from rehearsal.rewards.adapters import HfChatAdapter
from rehearsal.rewards.rubric_spec import load_protocol
from rehearsal.rollout.episode import initial_observation

PROTOCOL = load_protocol(protocol_path("realworld", "rubric"))


def make_judge(rubrics):
    judge = AlohaRealWorldRubricRewardModel.__new__(AlohaRealWorldRubricRewardModel)
    torch.nn.Module.__init__(judge)
    judge.protocol = PROTOCOL
    judge.image_spec, judge.prompt_spec = PROTOCOL.images, PROTOCOL.prompt
    judge.adapter = HfChatAdapter.__new__(HfChatAdapter)
    judge.adapter.images = PROTOCOL.images
    judge.adapter.fit_images = lambda images: images
    judge.rubrics = rubrics
    judge.soft_weight = 0.2
    judge.best_rewards = None
    judge.inference_micro_batch_size = 1
    return judge


def test_the_protocol_reads_alohas_three_views_from_pictures_alone():
    checked = AlohaRealWorldRubricRewardModel.check_protocol(
        {"protocol": protocol_path("realworld", "rubric")}
    )
    assert checked.cameras == CAMERAS == get_embodiment("realworld").cameras
    assert PROTOCOL.window_length == 40
    # One server scores Aloha and BAJIE windows: one processor for both.
    bajie = load_protocol(protocol_path("bajie", "rubric"))
    assert PROTOCOL.images.engine_processor_kwargs == (
        bajie.images.engine_processor_kwargs
    )


def test_each_window_observation_is_three_views_side_by_side():
    views = {
        camera: torch.full((240, 320, 3), 40 * (index + 1), dtype=torch.uint8)
        for index, camera in enumerate(CAMERAS)
    }
    (picture,) = make_judge({}).prompt_images({IMAGES: views})
    assert picture.size == (768, 256)
    pixels = np.asarray(picture)
    for index in range(3):
        cell = pixels[:, index * 256 : (index + 1) * 256]
        assert (cell[32:224] == 40 * (index + 1)).all()
        assert not cell[:32].any() and not cell[224:].any()
    # A recorded 480x640 frame is resized as a generated 240x320 one is.
    native = torch.from_numpy(
        np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    )
    (picture,) = make_judge({}).prompt_images({IMAGES: dict.fromkeys(CAMERAS, native)})
    tile = Image.fromarray(native.numpy()).resize((256, 192), Image.Resampling.BICUBIC)
    np.testing.assert_array_equal(np.asarray(picture)[32:224, :256], np.asarray(tile))


def test_rubric_files_are_aloha_files(tmp_path):
    rubrics, windows = write_rubric_files(tmp_path)
    assert RUBRICS.load(rubrics)[RUBRIC_ID]["subtask"]["id"] == RUBRIC_ID
    assert RUBRICS.windows(windows)["window_length"] == 40
    payload = json.loads(rubrics.read_text())
    payload["format"] = "bajie_rubric_set"
    rubrics.write_text(json.dumps(payload))
    with pytest.raises(
        ValueError, match="Aloha rubrics_path must be a realworld_rubric_set"
    ):
        RUBRICS.rubric_set(rubrics)


@pytest.fixture(scope="module")
def _sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("realworld") / "data"
    write_lerobot_source(root, "demo", success=True, instruction="handover bottle")
    write_lerobot_source(root, "rollout", success=False, instruction="handover bottle")
    write_lerobot_source(root, "other", success=False, length=62)
    return root


def test_windows_carry_their_subtask_to_the_rubric_prompt(tmp_path, _sources):
    root = tmp_path / "data"
    shutil.copytree(_sources, root)
    subtask = {
        "key": RUBRIC_ID,
        "goal": "Pick up the bottle with the left gripper.",
        "hands": ["left"],
        "object": "bottle",
    }
    rubrics, windows = write_rubric_files(
        tmp_path,
        episodes={
            "demo/0": {
                "task": "handover",
                "windows": [{"frame": 1, "subtask": subtask}],
            },
            # The terminal frame has no next transition: never a start.
            "rollout/0": {
                "task": "handover",
                "windows": [{"frame": 41, "subtask": subtask}],
            },
        },
    )
    config = {
        **realworld_data_config(root),
        "tasks": ["handover"],
        "sampling": "windows",
        "windows_path": str(windows),
    }
    dataset = RealWorldOfflineContextDataset(config)
    assert len(dataset) == 1 and dataset.excluded_incomplete_windows == 1
    (anchor,) = dataset.anchor_refs()
    assert anchor.key == "handover/demo/0@1" and anchor.attrs["subtask"] == RUBRIC_ID
    context = dataset[0]
    assert context.metadata[SUBTASK] == subtask
    assert context.task_description == "handover bottle"
    # Two 20-step chunks complete the window; the reward model reads the
    # window's subtask and the anchor's frame first.
    judge = make_judge(RUBRICS.load(rubrics))
    anchor_observation = initial_observation(context)
    frames = [
        {
            IMAGES: {
                c: torch.zeros(1, 240, 320, 3, dtype=torch.uint8) for c in CAMERAS
            },
        }
        for _ in range(20)
    ]
    selections = None
    for chunk in range(2):
        metadata = {**context.metadata, ROLLOUT_CHUNK_INDEX: chunk}
        current = context.with_metadata(metadata)
        output = WorldModelEnvOutput(
            observations=frames, next_contexts=[current.with_metadata(metadata)]
        )
        requested = judge.request_metadata(
            current_obs=anchor_observation,
            actions=torch.zeros(1, 20, 14),
            output=output,
            contexts=[current],
            scoring_indices=[0],
        )
        context = output.next_contexts[0]
        selections = requested["rubric_selections"]
        if chunk == 0:
            assert requested["rubric_windows"] == [None]
    (window,) = requested["rubric_windows"]
    assert len(window) == 40
    assert window[0][IMAGES]["head"].shape == (480, 640, 3)
    (selection,) = selections
    system, user = judge._messages(context.task_description, window, selection)
    flattened = "".join(item.get("text", "<image>") for item in user["content"])
    task, subtask, *_ = flattened.splitlines()
    assert task == context.task_description
    fields = json.loads(subtask)
    assert fields["id"] == RUBRIC_ID
    for name in ("goal", "hands", "object"):
        assert fields[name] == selection[name]
    assert flattened.count("<image>") == 40
