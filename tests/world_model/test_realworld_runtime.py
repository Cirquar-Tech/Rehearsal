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

"""LeRobot, horizon, native-state, image and FK boundaries without GPU weights."""

import copy
import random
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _fakes.realworld import (
    make_realworld_config,
    realworld_data_config,
    write_lerobot_source,
)
from _fakes.saros import embodiment_entry, write_saros_sidecar
from omegaconf import OmegaConf
from openpi_client import image_tools
from PIL import Image

from rehearsal.core.observation import IMAGES
from rehearsal.core.world_model import WorldModelRolloutRequest
from rehearsal.core.world_model_io import (
    FIRST_FRAME,
    HISTORY_FRAMES,
    ROLLOUT_CHUNK_INDEX,
)
from rehearsal.embodiments import get_embodiment
from rehearsal.embodiments.aloha_realworld.actions import (
    endpose_to_reference_actions,
)
from rehearsal.embodiments.aloha_realworld.contexts import (
    CAMERAS,
    RealWorldOfflineContextDataset,
)
from rehearsal.embodiments.aloha_realworld.kinematics import AlohaForwardKinematics
from rehearsal.policies.openpi.policy import OpenPIInputs, PolicyEmbodiment
from rehearsal.rollout.episode import horizon_truncations
from rehearsal.world_models.saros import WanWorldModel
from rehearsal.world_models.saros import bridge as saros_bridge
from rehearsal.world_models.saros.contract import validate_saros_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def _pil_bilinear(image, size):
    height, width = size
    resized = Image.fromarray(np.asarray(image)).resize(
        (width, height), Image.Resampling.BILINEAR
    )
    return torch.from_numpy(np.array(resized, dtype=np.uint8))


@pytest.fixture(scope="module")
def _sources(tmp_path_factory):
    # Encoding native RGB is the slow part; write once, copy per test.
    root = tmp_path_factory.mktemp("realworld") / "data"
    write_lerobot_source(root, "demo", success=True, instruction="handover bottle")
    write_lerobot_source(root, "rollout", success=False, instruction="handover_bottle")
    write_lerobot_source(root, "other", success=False, length=62)
    return root


@pytest.fixture
def data(tmp_path, _sources):
    root = tmp_path / "data"
    shutil.copytree(_sources, root)
    config = realworld_data_config(root)
    return config, RealWorldOfflineContextDataset(config)


def test_index_sources_and_past_only_commands_across_files(data):
    config, dataset = data
    assert dataset.summary()["episodes"] == 3
    assert len(dataset) == 10
    a, b = dataset[1], dataset[4]  # frame20, spanning the synthetic file boundary
    assert a.task_description == "handover bottle"
    assert b.task_description == "handover_bottle"
    assert (
        a.metadata["offline_source"]["episode_id"]
        == b.metadata["offline_source"]["episode_id"]
        == 0
    )
    assert (
        a.metadata["offline_source"]["episode_identity"]
        != b.metadata["offline_source"]["episode_identity"]
    )
    assert len(a.condition_observations) == 5
    np.testing.assert_allclose(
        torch.stack(a.condition_actions)[:, 0], [1.16, 1.17, 1.18, 1.19]
    )
    np.testing.assert_allclose(
        [obs["states"][0, 0] for obs in a.condition_observations],
        [0.16, 0.17, 0.18, 0.19, 0.20],
    )
    for obs in a.condition_observations:
        assert tuple(obs[IMAGES]) == CAMERAS
        assert all(obs[IMAGES][c].shape == (1, 480, 640, 3) for c in CAMERAS)
        assert all(obs[IMAGES][c].dtype == torch.uint8 for c in CAMERAS)
        for key in ("main_images", "wrist_images", "extra_view_images"):
            assert key not in obs
    for view, camera in enumerate(CAMERAS):
        assert [
            obs[IMAGES][camera][0, 0, 0].tolist() for obs in a.condition_observations
        ] == [[frame, 10 + view, 200] for frame in range(16, 21)]
    assert "task_success" not in a.condition_observations[-1]
    assert len(dataset[0].condition_actions) == 0
    assert RealWorldOfflineContextDataset(config).identity == dataset.identity


def test_history_frames_carry_the_recorded_past_across_files(data):
    config, plain = data
    config = {**config, "history_frames": 12, "history_image_size": [6, 8]}
    dataset = RealWorldOfflineContextDataset(config)
    assert dataset.identity != plain.identity
    a = dataset[4]  # frame 20 of "rollout", whose rows span two files at 18
    for view, camera in enumerate(CAMERAS):
        history = a.metadata[HISTORY_FRAMES][camera]
        assert history.shape == (12, 6, 8, 3) and history.dtype == torch.uint8
        assert history[:, 0, 0].tolist() == [
            [frame, 10 + view, 200] for frame in range(8, 20)
        ]
        assert a.metadata[FIRST_FRAME][camera][0, 0].tolist() == [0, 10 + view, 200]
    # The condition observations keep native RGB.
    assert a.condition_observations[-1][IMAGES][CAMERAS[0]].shape == (1, 480, 640, 3)
    assert [obs["states"][0, 0].item() for obs in a.condition_observations] == (
        pytest.approx([0.16, 0.17, 0.18, 0.19, 0.20])
    )
    assert HISTORY_FRAMES not in dataset[3].metadata  # anchor at frame 0


def test_anchor_refs_name_each_anchor_by_task_directory_episode_and_frame(data):
    _, dataset = data
    refs = dataset.anchor_refs()
    assert [ref.index for ref in refs] == list(range(len(dataset)))
    assert len({ref.key for ref in refs}) == len(refs)
    for ref in refs:
        context = dataset[ref.index]
        source = context.metadata["offline_source"]
        assert ref.task == context.metadata["task"]
        assert ref.task_id == dataset.tasks.index(ref.task)
        assert (
            ref.key == f"{ref.task}/{source['episode_identity']}@{ref.attrs['frame']}"
        )
        assert ref.attrs["episode"] == source["episode_identity"]
    assert {ref.attrs["success"] for ref in refs} == {True, False}


def test_sampler_is_uniform_over_tasks_and_deterministic(data):
    _, dataset = data
    rng = random.Random(4)
    sequence = [dataset.sample_index(rng) for _ in range(10000)]
    rng = random.Random(4)
    assert sequence == [dataset.sample_index(rng) for _ in sequence]
    # Tasks have different anchor counts. The larger task cannot dominate.
    assert abs(sum(i < 6 for i in sequence) / len(sequence) - 0.5) < 0.025


def test_episode_limits_are_source_specific_and_never_cap_success(data):
    _, dataset = data
    success, failed, other = dataset[2], dataset[5], dataset[8]
    success.metadata["episode_elapsed_steps"] = 100000
    flags = horizon_truncations(
        [success, failed, other], chunk_width=20, max_episode_steps=1
    )
    assert not flags[0].any()  # global cap and original success tail are ignored
    assert flags[1, -1] and not flags[1, :-1].any()
    assert not flags[2].any()  # length62 at frame40, unlike length42


def test_openpi_resizes_native_cameras_with_pad_without_touching_the_observation(
    data,
):
    _, dataset = data
    obs = dataset[1].condition_observations[-1]
    assert obs["task_descriptions"] == ["handover bottle"]
    before = copy.deepcopy(obs)
    openpi = OmegaConf.to_container(
        OmegaConf.load(
            REPO_ROOT / "configs/embodiment/aloha_realworld.yaml"
        ).actor.model.openpi
    )
    assert openpi["cameras"] == {
        "observation/image": "head",
        "observation/wrist_image": "left_wrist",
        "observation/extra_view_image": "right_wrist",
    }
    assert openpi["image_resolution"] == [224, 224]
    inputs = OpenPIInputs(
        config=SimpleNamespace(image_resolution=openpi["image_resolution"]),
        embodiments={
            "realworld": PolicyEmbodiment(openpi["cameras"], 14, 14, dict, dict)
        },
    )
    processed = inputs._camera_inputs(obs, openpi["cameras"])
    assert set(processed) == {"prompt", "observation/state", *openpi["cameras"]}
    assert processed["prompt"] == ["handover bottle"]
    assert processed["observation/state"].shape == (1, 14)
    for key, camera in openpi["cameras"].items():
        reference = image_tools.resize_with_pad(
            before[IMAGES][camera].numpy(), 224, 224
        )
        assert processed[key].shape == (1, 224, 224, 3)
        np.testing.assert_array_equal(processed[key].numpy(), reference)
        # The policy input is a copy; the shared observation stays native.
        processed[key].zero_()
        torch.testing.assert_close(obs[IMAGES][camera], before[IMAGES][camera])
    with pytest.raises(ValueError, match="no camera 'head'"):
        inputs._camera_inputs(
            {**obs, IMAGES: {"left_wrist": obs[IMAGES]["left_wrist"]}},
            openpi["cameras"],
        )


def test_saved_aloha_states_use_native_gripper_positions():
    metadata = get_embodiment("realworld").transition_metadata(None, chunk_idx=0)
    for key in ("policy_qpos14", "wm_joint14"):
        schema = metadata["state_schema"][key]
        assert schema["units"] == (["rad"] * 6 + ["native_gripper_position"]) * 2
        assert schema["gripper_semantics"] == "SDK_native_position_unclipped"


def test_fk_uses_urdf_joint_frames_and_native_gripper_units(tmp_path, monkeypatch):
    cfg, _ = make_realworld_config(tmp_path, monkeypatch)
    fk = AlohaForwardKinematics(cfg["realworld_urdf_path"])
    q = np.zeros((1, 14))
    q[0, 0] = np.pi / 2
    q[0, [6, 13]] = [7.5, -2.0]
    pose = fk.endposes_from_qpos(q)
    np.testing.assert_allclose(pose[0, 0, :3], [0.1, 0.5, 0], atol=1e-6)
    np.testing.assert_allclose(pose[0, 1, :3], [0.6, 0, 0], atol=1e-6)
    np.testing.assert_allclose(
        pose[0, 0, 3:7], [np.sqrt(0.5), 0, 0, np.sqrt(0.5)], atol=1e-6
    )
    np.testing.assert_array_equal(pose[0, :, 7], [7.5, -2.0])


@pytest.mark.parametrize(
    "damage",
    ["urdf", "domain", "state_width", "offset", "gripper_action", "gripper_state"],
)
def test_realworld_sidecar_is_strict(tmp_path, monkeypatch, damage):
    cfg, payload = make_realworld_config(tmp_path, monkeypatch)
    assert validate_saros_config(cfg, condition_length=5, target_length=20) == payload
    if damage == "urdf":
        embodiment_entry(payload)["state"]["source"]["eef_kinematics"][0][
            "tip_link"
        ] = "other"
    elif damage == "domain":
        cfg["domain"] = "droid"
    elif damage == "state_width":
        embodiment_entry(payload)["state"]["dim"] = 16
    elif damage == "offset":
        embodiment_entry(payload)["action"]["source"]["source_action_contract"][
            "prepared_target_row_offset"
        ] = 1
    elif damage == "gripper_action":
        embodiment_entry(payload)["action"]["fields"][2]["unit"] = (
            "native_gripper_ratio"
        )
    else:
        embodiment_entry(payload)["state"]["fields"][1]["unit"] = "native_gripper_ratio"
    write_saros_sidecar(cfg, payload)
    with pytest.raises(ValueError):
        validate_saros_config(cfg, condition_length=5, target_length=20)


def _saros_config() -> type:
    """The native sidecar parser."""
    from rehearsal.world_models.saros.world_model import SarosConfig

    return SarosConfig


class NativeEngine:
    """Records served branches; predicts each last frame and fixed states."""

    def __init__(self, *args, **kwargs):
        self.calls = []
        self.sleeping = False

    def health(self):
        return {"alive": True, "responsive": True}

    def shutdown(self):
        return []

    def sleep(self):
        self.sleeping = True

    def wake(self):
        self.sleeping = False

    def rollout(self, branches, **kwargs):
        from rehearsal.world_models.saros.serving.contract import SarosPrediction

        self.calls.append({"branches": copy.deepcopy(branches), **kwargs})
        native = np.arange(20 * 14, dtype=np.float32).reshape(20, 14) / 100
        return [
            SarosPrediction(
                np.repeat(branch.condition_images[:, -1:], 20, axis=1),
                native.copy(),
                None,
                {"group_request_ids": [f"r{index}"]},
            )
            for index, branch in enumerate(branches)
        ]


def _serve_with(monkeypatch, engine):
    from rehearsal.world_models.saros import serving as api

    monkeypatch.setattr(
        saros_bridge,
        "_load_api",
        lambda: SimpleNamespace(
            SarosSGLangEngine=lambda *a, **k: engine,
            SarosBranch=api.SarosBranch,
            SarosServingAssets=api.SarosServingAssets,
            SarosServingShape=api.SarosServingShape,
        ),
    )


def test_two_chunk_rollout_preserves_native_states_and_actual_command_history(
    tmp_path, monkeypatch, data
):
    config_dir = tmp_path / "assets"
    config_dir.mkdir()
    cfg, _ = make_realworld_config(config_dir, monkeypatch)
    engine = NativeEngine()
    _serve_with(monkeypatch, engine)
    cfg.update(condition_length=5, target_length=20)  # the worker runtime cfg
    model = WanWorldModel(cfg)
    model.reload()
    _, dataset = data
    contexts = [dataset[0], dataset[4]]  # padded C1 and full C5 in one batch
    raw = torch.full((2, 20, 14), 0.7)
    raw[..., 6] = 4.0
    raw[..., 13] = -2.0
    # The env worker steps the model in its declared space.
    convert = get_embodiment("realworld").action_converter("eef_world16", cfg)
    assert convert(raw).shape == (2, 20, 16)
    first = model.rollout(
        WorldModelRolloutRequest.from_policy_actions(contexts, raw, convert)
    )
    assert engine.calls[0]["embodiment"] == "aloha_arx_x5"
    branches = engine.calls[0]["branches"]
    call = branches[1]
    assert call.condition_states.shape == (5, 14)
    assert call.task == "handover_bottle"
    assert branches[0].state_valid_mask.tolist() == [False, False, False, False, True]
    assert not branches[0].action_valid_mask[:4].any()
    # Saros resizes each native 480x640 camera to its 240x320 views itself.
    assert model.cameras == CAMERAS and model.image_size == (240, 320)
    for index, context in enumerate(contexts):
        images = branches[index].condition_images
        assert images.shape == (3, 5, 240, 320, 3)
        frames = context.condition_observations
        frames = [frames[0]] * (5 - len(frames)) + frames  # left-padded history
        for view, camera in enumerate(CAMERAS):
            for time, obs in enumerate(frames):
                expected = _pil_bilinear(obs[IMAGES][camera][0], (240, 320))
                np.testing.assert_array_equal(images[view, time], expected.numpy())
    assert all(
        first.observations[-1][IMAGES][camera].shape == (2, 240, 320, 3)
        for camera in CAMERAS
    )
    fk = model.adapter.fk
    anchor = model.adapter.reference_endpose(contexts[1])
    expected = endpose_to_reference_actions(
        fk.endposes_from_qpos(torch.stack(contexts[1].condition_actions).numpy()),
        anchor,
    )
    np.testing.assert_allclose(call.actions[:4], expected, atol=1e-6)
    np.testing.assert_array_equal(call.actions[4:, 9], np.full(20, 4.0))
    np.testing.assert_array_equal(call.actions[4:, 19], np.full(20, -2.0))
    torch.testing.assert_close(
        first.observations[-1]["states"][0], torch.arange(266, 280).float() / 100
    )
    assert "endpose" not in first.observations[-1]
    assert first.next_contexts[1].metadata["episode_elapsed_steps"] == 40
    # The env worker advances each stepped branch's chunk counter.
    second_contexts = [
        context.with_metadata({**context.metadata, ROLLOUT_CHUNK_INDEX: 1})
        for context in first.next_contexts
    ]
    # Next contexts keep the policy's joints, not Wan rows.
    torch.testing.assert_close(
        torch.stack(second_contexts[1].condition_actions), raw[1, -4:]
    )
    model.rollout(
        WorldModelRolloutRequest.from_policy_actions(second_contexts, raw, convert)
    )
    second = engine.calls[1]["branches"][1]
    assert second.seed == 1
    # Generated history is encoded at the new anchor exactly like recorded history.
    reference = model.adapter.reference_endpose(second_contexts[1])
    expected = endpose_to_reference_actions(
        fk.endposes_from_qpos(raw[1, -4:].numpy()), reference
    )
    np.testing.assert_array_equal(second.actions[:4], expected)
    np.testing.assert_allclose(
        second.condition_states[-1], first.observations[-1]["states"][1]
    )


def test_context_length_is_the_recipes(data):
    config, _ = data
    dataset = RealWorldOfflineContextDataset(config, context_length=3)
    context = dataset[2]  # Anchor frame 40.
    assert len(context.condition_observations) == 3
    assert context.metadata["context_start_step"] == 38
    assert len(context.condition_actions) == 2


def test_rehearsal_and_saros_resolve_domains_alike(tmp_path, monkeypatch):
    """Config validation resolves without importing Saros; both must agree."""
    from _fakes.robocasa import make_robocasa_config

    from rehearsal.world_models.saros.contract import resolve_embodiment

    SarosConfig = _saros_config()
    _, aloha = make_realworld_config(tmp_path / "aloha", monkeypatch)
    _, robocasa = make_robocasa_config(tmp_path / "robocasa")
    # One embodiment per robot: the dataset is a source of the robot, and the
    # per-dataset entry it replaced is retired.
    robot = copy.deepcopy(robocasa)
    entries = robot["embodiments"]["embodiments"]
    retired = copy.deepcopy(entries[-1])
    entries[-1].update(
        name="robocasa_panda_omron",
        dataset="robocasa_panda_omron",
        sources=[
            {"name": "eval", "dataset": "robocasa_eval", "provenance": {}},
            {"name": "osc12", "dataset": "robocasa_osc12", "provenance": {}},
        ],
    )
    retired.update(
        id=retired["id"] + 1,
        name="robocasa_osc12_raw_20",
        dataset="robocasa_osc12",
        status="retired",
        superseded_by=retired["id"],
    )
    entries.append(retired)
    for payload, domain in (
        (aloha, "aloha_arx_x5"),
        (robocasa, "robocasa_panda_omron"),
        (robot, "robocasa_osc12"),
        (robot, "robocasa_eval"),
        (robot, "robocasa_osc12_raw_20"),
    ):
        rehearsal = resolve_embodiment(payload, domain)
        assert rehearsal.id == SarosConfig.from_dict(payload).embodiments.resolve(
            domain
        )
    assert resolve_embodiment(robot, "robocasa_osc12").name == "robocasa_panda_omron"
