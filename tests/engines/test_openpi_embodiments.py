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

"""One pi0.5 policy serving two embodiments with different cameras and transforms.

Rows share a storage layout. Each log-probability covers the row's own action
values, and the Qwen critic reads its own views. A one-parameter velocity
field stands in for the model."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _fakes.qwen_critic import VIEWS, TinyBackbone, TinyProcessor
from _fakes.qwen_critic import critic as make_critic
from _fakes.qwen_critic import observations as critic_observations

pytest.importorskip(
    "openpi",
    reason="OpenPI is installed by scripts/install.sh, not by pip install -e .",
)

from rehearsal.core.observation import EMBODIMENTS
from rehearsal.policies.openpi import flow
from rehearsal.policies.openpi.backend import OpenPIBackend
from rehearsal.policies.openpi.policy import (
    Pi05Policy,
    PolicyEmbodiment,
)
from rehearsal.training.batch import stack_inputs

STEPS, SIZE, TOKENS = 5, 8, 6
#: Each embodiment's OpenPI input -> camera, action width and state width.
CAMERAS = {
    "bajie": {"observation/image": "head", "observation/extra_view_image": "right"},
    "realworld": {
        "observation/image": "head",
        "observation/wrist_image": "left",
        "observation/extra_view_image": "right",
    },
}
WIDTHS = {"bajie": 11, "realworld": 14}
#: What each embodiment's input transform adds to the model state: the
#: transform a row went through shows in its model state.
OFFSETS = {"bajie": 100.0, "realworld": 200.0}
SLOTS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def _inputs(name):
    keys = list(CAMERAS[name])

    def transform(row):
        state = np.zeros(32, dtype=np.float32)
        state[: row["observation/state"].shape[0]] = row["observation/state"]
        images = [row[key] for key in keys]
        if name == "bajie":  # A black, masked left wrist, as BAJIE's.
            images.insert(1, np.zeros_like(images[0]))
        return {
            "image": dict(zip(SLOTS, images, strict=True)),
            "image_mask": dict.fromkeys(SLOTS, np.True_),
            "state": state + OFFSETS[name],
            "tokenized_prompt": np.full(TOKENS, len(row["prompt"])),
            "tokenized_prompt_mask": np.ones(TOKENS, dtype=bool),
        }

    return transform


def _outputs(name):
    def transform(row):
        return {"actions": row["actions"][:, : WIDTHS[name]] * 2}

    return transform


class _TinyPolicy(Pi05Policy):
    """The policy's own bookkeeping over a field ``theta * tanh(x)``."""

    def __init__(self, names=("realworld", "bajie")) -> None:
        torch.nn.Module.__init__(self)
        self._rollout_rng = flow.RolloutRNG(torch.initial_seed())
        self.config = SimpleNamespace(
            num_steps=STEPS,
            action_horizon=20,
            action_dim=32,
            action_chunk=10,
            # The widest embodiment's, as get_policy_config widens it.
            action_env_dim=14,
            image_resolution=(SIZE, SIZE),
            ignore_last=False,
            noise_level=0.5,
        )
        self.theta = torch.nn.Parameter(torch.tensor(0.1))
        self.set_embodiments(
            {
                name: PolicyEmbodiment(
                    cameras=CAMERAS[name],
                    action_dim=WIDTHS[name],
                    action_env_dim=WIDTHS[name],
                    inputs=_inputs(name),
                    outputs=_outputs(name),
                )
                for name in names
            }
        )

    def _numerics(self):
        import contextlib

        return contextlib.nullcontext()

    def _preprocess_observation(self, observation, train):
        self.seen = observation
        return [], [], torch.zeros(0), torch.zeros(0), observation.state

    def _prefix(self, images, image_masks, tokens, token_masks):
        return None, None

    def _velocity(self, state, x_t, time, prefix_mask, cache):
        return self.theta * torch.tanh(x_t)


def _observation(name, rows, value):
    images = {
        camera: torch.full((rows, SIZE, SIZE, 3), value + index, dtype=torch.uint8)
        for index, camera in enumerate(("head", "left", "right"))
        if camera in CAMERAS[name].values()
    }
    return {
        "images": images,
        "states": torch.arange(rows * WIDTHS[name]).reshape(rows, -1).float(),
        "task_descriptions": [f"task {name} {row}" for row in range(rows)],
        EMBODIMENTS: [name] * rows,
    }


def _rows(result, rows):
    inputs = result["forward_inputs"]
    return [{key: value[row] for key, value in inputs.items()} for row in range(rows)]


def test_single_embodiment_preparation_and_action_replay():
    policy = _TinyPolicy(("realworld",))
    observation = _observation("realworld", 2, 10)
    prepared = policy.prepare_observation(observation)
    assert list(prepared.groups) == ["realworld"]
    assert prepared.index.tolist() == [0, 0]
    torch.testing.assert_close(
        prepared.batch["state"][:, :14], observation["states"] + OFFSETS["realworld"]
    )
    actions, result = policy.sample_actions(prepared)
    assert actions.shape == (2, 10, 14)
    assert result["prev_values"] is None
    inputs = result["forward_inputs"]
    torch.testing.assert_close(
        inputs["observation/state"][:, :14], observation["states"]
    )
    assert inputs["state_width"].tolist() == [14, 14]
    assert inputs["embodiment"].tolist() == [0, 0]
    backend = OpenPIBackend()
    for row in _rows(result, 2):
        backend.validate_replay_input(row, 0)
    with pytest.raises(ValueError, match="index 0"):
        backend.validate_replay_input({}, 0)
    replayed = policy(inputs)
    torch.testing.assert_close(replayed["logprobs"], result["prev_logprobs"])


@pytest.mark.parametrize("names", [("realworld",), ("realworld", "bajie")])
def test_external_camera_keys_round_trip_without_slashes(monkeypatch, names):
    cameras = {"front": "head", "wrist_l": "left", "wrist_r": "right"}
    monkeypatch.setitem(CAMERAS, "realworld", cameras)
    policy = _TinyPolicy(names)
    _, result = policy.predict_action_batch(_observation("realworld", 2, 27))
    inputs = result["forward_inputs"]
    assert (inputs["front"] == 27).all()
    replayed = policy.prepare_observation.from_stored(inputs)
    torch.testing.assert_close(replayed.images, policy.seen.images)
    torch.testing.assert_close(replayed.tokenized_prompt, policy.seen.tokenized_prompt)


def test_prepared_batch_can_be_shared_without_rerunning_input_transforms():
    policy = _TinyPolicy()
    observation = _observation("realworld", 3, 25)
    observation[EMBODIMENTS] = ["bajie", "realworld", "bajie"]
    before = torch.get_rng_state()
    prepared = policy.prepare_observation(observation)
    assert torch.equal(before, torch.get_rng_state())
    assert not hasattr(policy, "seen")
    assert prepared.groups["bajie"][0].tolist() == [0, 2]
    assert prepared.groups["realworld"][0].tolist() == [1]
    expected = observation["states"] + torch.tensor([[100.0], [200.0], [100.0]])
    torch.testing.assert_close(prepared.batch["state"][:, :14], expected)
    first_image = prepared.batch["image"]["base_0_rgb"].clone()
    seeds = [7, 8, 9]
    actions, result = policy.sample_actions(prepared, sampling_seeds=seeds)
    torch.testing.assert_close(prepared.batch["state"][:, :14], expected)
    torch.testing.assert_close(prepared.batch["image"]["base_0_rgb"], first_image)
    assert result["prev_values"] is None
    baseline_actions, baseline = policy.predict_action_batch(
        observation, sampling_seeds=seeds
    )
    torch.testing.assert_close(actions, baseline_actions)
    torch.testing.assert_close(result, baseline)


@pytest.mark.parametrize("seeded", [False, True])
def test_ppo_bootstrap_preserves_actor_sampling(seeded):
    from _fakes.critic import StateCritic

    from rehearsal.policies.openpi.actor_critic import ActorCritic

    torch.manual_seed(41)
    actor = _TinyPolicy().eval()
    if seeded:
        # Explicit requests should agree even on workers with different streams.
        torch.manual_seed(73)
    ppo = ActorCritic(_TinyPolicy(), StateCritic(0.25, torch.float32)).eval()
    obs = _observation("realworld", 3, 25)
    obs[EMBODIMENTS] = ["bajie", "realworld", "bajie"]

    def compare_actions(seeds):
        kwargs = {"sampling_seeds": seeds} if seeded else {}
        baseline, expected = actor.predict_action_batch(obs, **kwargs)
        actions, result = ppo.predict_action_batch(obs, **kwargs)
        torch.testing.assert_close(actions, baseline, rtol=0, atol=0)
        assert torch.equal(result["prev_logprobs"], expected["prev_logprobs"])
        assert "sampling_seeds" not in result["forward_inputs"]
        for key in ("chains", "denoise_inds"):
            assert torch.equal(
                result["forward_inputs"][key], expected["forward_inputs"][key]
            )
        return result["prev_values"]

    values = compare_actions([1, 2, 3])
    assert torch.equal(ppo.predict_value_batch(obs), values)
    compare_actions([4, 5, 6])


def test_each_batch_uses_its_embodiments_cameras_and_transforms():
    torch.manual_seed(0)
    policy = _TinyPolicy()
    actions, result = policy.predict_action_batch(_observation("bajie", 2, 10))
    assert actions.shape == (2, 10, 11)
    model_state = policy.seen.state
    assert (model_state[:, 11:] == OFFSETS["bajie"]).all()
    assert result["prev_logprobs"].shape == (2,)
    stored = result["forward_inputs"]
    # One layout for every embodiment: every camera (BAJIE has no left
    # wrist), the state at the model's width with its own, padded actions.
    assert set(stored) >= {
        "observation/image",
        "observation/wrist_image",
        "observation/extra_view_image",
        "embodiment",
        "state_width",
    }
    assert not stored["observation/wrist_image"].any()
    assert (stored["observation/image"] == 10).all()
    assert stored["observation/state"].shape == (2, 32)
    assert not stored["observation/state"][:, 11:].any()
    assert stored["state_width"].tolist() == [11, 11]
    assert stored["embodiment"].tolist() == [0, 0]  # bajie, by name
    stored_actions = stored["action"].reshape(2, 10, 14)
    torch.testing.assert_close(stored_actions[..., :11], actions)
    assert not stored_actions[..., 11:].any()
    other, _ = policy.predict_action_batch(_observation("realworld", 1, 50))
    assert other.shape == (1, 10, 14)


def test_mixed_storage_preserves_all_decoded_channels_outside_the_loss():
    def unitree_outputs(row):
        actions = row["actions"][:, :19].copy()
        actions[:, 18] = 42.0
        return {"actions": actions}

    policy = _TinyPolicy()
    policy.config.action_env_dim = 18
    aloha = policy.prepare_observation.embodiments["realworld"]
    unitree = dataclasses.replace(
        aloha, action_dim=19, action_env_dim=18, outputs=unitree_outputs
    )
    policy.set_embodiments({"unitree": unitree, "realworld": aloha})
    short, first = policy.predict_action_batch(_observation("realworld", 1, 12))
    obs = _observation("realworld", 1, 15)
    obs[EMBODIMENTS] = ["unitree"]
    obs["states"] = torch.arange(19).reshape(1, -1).float()
    wide, second = policy.predict_action_batch(obs)
    assert short.shape == (1, 10, 14) and wide.shape == (1, 10, 19)
    inputs = stack_inputs(_rows(first, 1) + _rows(second, 1))
    stored = inputs["action"].view(2, 10, 19)
    torch.testing.assert_close(stored[0, :, :14], short[0])
    assert not stored[0, :, 14:].any()
    torch.testing.assert_close(stored[1], wide[0])
    assert (stored[1, :, 18] == 42).all()
    expected = torch.cat([first["prev_logprobs"], second["prev_logprobs"]])
    inputs["chains"][1, :, :, 18] += 10
    torch.testing.assert_close(policy(inputs)["logprobs"], expected)


def test_rows_of_two_embodiments_train_in_one_batch():
    torch.manual_seed(1)
    policy = _TinyPolicy()
    _, bajie = policy.predict_action_batch(_observation("bajie", 2, 10))
    _, realworld = policy.predict_action_batch(_observation("realworld", 2, 50))
    # A micro-batch interleaves the embodiments' rows.
    rows = _rows(realworld, 2) + _rows(bajie, 2)
    order = [2, 0, 3, 1]
    inputs = stack_inputs([rows[index] for index in order])
    recomputed = policy(inputs)
    sampled = torch.cat([realworld["prev_logprobs"], bajie["prev_logprobs"]])[order]
    torch.testing.assert_close(recomputed["logprobs"], sampled, atol=1e-5, rtol=1e-5)
    # Each row went through its own embodiment's transforms, in row order.
    observation = policy.prepare_observation.from_stored(inputs)
    assert observation.state[:, -1].tolist() == [100.0, 200.0, 100.0, 200.0]
    bajie_rows = observation.state[[0, 2]]
    torch.testing.assert_close(
        bajie_rows[:, :11], bajie["forward_inputs"]["observation/state"][:, :11] + 100
    )
    assert not (observation.images["left_wrist_0_rgb"][[0, 2]] > -1).any()


def test_a_rows_log_probability_sums_its_own_action_values():
    policy = _TinyPolicy()
    logprobs = torch.randn(4, 10, 14)
    index = torch.tensor([1, 0, 1, 0])
    summed = policy._chunk_logprobs(logprobs, index)
    for row, width in enumerate([14, 11, 14, 11]):
        # As a one-embodiment policy's rows are summed.
        expected = logprobs[row : row + 1, :, :width].reshape(1, -1).sum(-1)
        torch.testing.assert_close(summed[row : row + 1], expected, rtol=0, atol=0)
    # The backend's chunk sum of a row's sum is the row's sum.
    rows = OpenPIBackend().forward_rows(
        lambda **kwargs: {"logprobs": summed}, {}, with_values=False
    )
    torch.testing.assert_close(rows.logprobs, summed, rtol=0, atol=0)


IMAGE = 31


class _ViewsProcessor(TinyProcessor):
    """One patch and one image token per view."""

    def __call__(self, *, text, images, **kwargs):
        encoded = super().__call__(text=text, images=images, **kwargs)
        encoded["input_ids"][0, : len(images)] = IMAGE
        encoded["image_grid_thw"] = torch.ones(len(images), 3, dtype=torch.long)
        return encoded


class _ViewsBackbone(TinyBackbone):
    """Assigns each image to its row by the rows' image tokens, as Qwen does."""

    def forward(self, input_ids, pixel_values, **kwargs):
        grids = kwargs["image_grid_thw"]
        images = pixel_values.float().split(grids.prod(-1).tolist())
        per_image = torch.stack([image.mean(0) for image in images])
        counts = (input_ids == IMAGE).sum(-1).tolist()
        visual = torch.stack([chunk.sum(0) for chunk in per_image.split(counts)])
        hidden = self.embedding(input_ids) + self.vision(visual / 255)[:, None]
        return SimpleNamespace(last_hidden_state=hidden)


def test_the_critic_reads_each_rows_own_views_and_state():
    critic = make_critic(state_dim=14)
    critic.backbone, critic.processor = _ViewsBackbone(), _ViewsProcessor()
    bajie = dataclasses.replace(
        critic.critic_config,
        views={"head": VIEWS["head"], "right_wrist": VIEWS["right_wrist"]},
        state_dim=11,
    )
    observation = critic_observations(2)
    state = observation["states"]
    with torch.no_grad():
        critic.set_embodiments({"bajie": bajie, "realworld": critic.critic_config})
        mixed = {
            name: critic.prepare_inputs({**observation, EMBODIMENTS: [name] * 2}, state)
            for name in ("bajie", "realworld")
        }
        assert mixed["bajie"]["image_grid_thw"].shape == (2, 3, 3)
        assert not mixed["bajie"]["image_grid_thw"][:, 2].any()
        assert mixed["bajie"]["state"].shape == (2, 14)
        assert not mixed["bajie"]["state"][:, 11:].any()
        batch = {
            key: torch.cat([mixed["bajie"][key], mixed["realworld"][key]])
            for key in mixed["bajie"]
        }
        values = critic(batch)["values"]
        # Each row alone, unpadded: its own views, its state padded with zeros.
        critic.set_embodiments({})
        alone = critic._prepare_inputs(observation, state, config=bajie)[0]
        alone["state"] = torch.nn.functional.pad(alone["state"], (0, 3))
        torch.testing.assert_close(values[:2], critic(alone)["values"])
        own = critic.prepare_inputs(observation, state)
        torch.testing.assert_close(values[2:], critic(own)["values"])


@pytest.mark.parametrize("bins", [2, 201])
@pytest.mark.parametrize("proprio", [True, False])
def test_interleaved_ppo_uses_normalized_states_and_can_skip_actor(
    monkeypatch, bins, proprio
):
    from rehearsal.policies.openpi.actor_critic import ActorCritic

    views = {"head": "Head", "left": "Left wrist", "right": "Right wrist"}
    critic = make_critic(views=views, bins=bins, proprio=proprio)
    critic.backbone, critic.processor = _ViewsBackbone(), _ViewsProcessor()
    configs = {
        name: dataclasses.replace(
            critic.critic_config,
            views={k: views[k] for k in cameras.values()},
            state_dim=WIDTHS[name],
        )
        for name, cameras in CAMERAS.items()
    }
    critic.set_embodiments(configs)
    model = ActorCritic(_TinyPolicy(), critic).eval()
    obs = _observation("realworld", 3, 25)
    obs[EMBODIMENTS] = ["bajie", "realworld", "bajie"]
    groups = []
    handle = critic.register_forward_pre_hook(
        lambda module, args: groups.append(len(args[0]["state"]))
    )
    try:
        _, result = model.predict_action_batch(obs)
    finally:
        handle.remove()
    assert groups == [2, 1]
    inputs = result["forward_inputs"]
    if proprio:
        assert inputs["critic_state"][:, 0].tolist() == [100, 214, 128]
        assert not inputs["critic_state"][[0, 2], 11:].any()
    else:
        assert inputs["critic_state"].shape == (3, 0)
    assert not inputs["critic_image_grid_thw"][[0, 2], 2].any()
    rows = OpenPIBackend().forward_rows(model, inputs, with_values=True)
    torch.testing.assert_close(rows.values, result["prev_values"].reshape(-1))
    monkeypatch.setattr(
        model.actor,
        "_sample",
        lambda *a, **kw: pytest.fail("sampled an action during bootstrap"),
    )
    monkeypatch.setattr(
        model.actor,
        "_prefix",
        lambda *a, **kw: pytest.fail("encoded the actor prefix during bootstrap"),
    )
    torch.testing.assert_close(model.predict_value_batch(obs), rows.values)
