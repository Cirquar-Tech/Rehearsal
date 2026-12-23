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

"""Flow-SDE sampling and its log-probability (rehearsal.policies.openpi.flow), and
the pi0.5 policy's chain bookkeeping with a tiny velocity field in place of
the model.

The flow functions reproduce OpenPI's flow-matching outputs bit for bit on GPU;
these tests pin their closed forms and the guards around degenerate scales.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from _fakes.recipe import compose_case

from rehearsal.policies.openpi import flow, get_policy_config
from rehearsal.policies.openpi.backend import OpenPIBackend


def test_schedule_runs_uniformly_from_one_to_zero():
    torch.testing.assert_close(
        flow.schedule(5, "cpu"), torch.tensor([1.0, 0.8, 0.6, 0.4, 0.2, 0.0])
    )


def test_sde_sigmas_use_the_second_time_on_the_first_step():
    times = flow.schedule(5, "cpu")
    sigmas = flow.sde_sigmas(times, torch.tensor(0.5))
    expected = 0.5 * torch.sqrt(
        torch.tensor([1 / (1 - 0.8), 0.8 / 0.2, 0.6 / 0.4, 0.4 / 0.6, 0.2 / 0.8])
    )
    assert sigmas.shape == (5,)
    torch.testing.assert_close(sigmas, expected)


@pytest.mark.parametrize("ignore_last", [False, True])
def test_sde_step_comes_from_the_torch_generator(ignore_last):
    torch.manual_seed(3)
    first = [flow.sde_step(5, ignore_last=ignore_last) for _ in range(200)]
    torch.manual_seed(3)
    again = [flow.sde_step(5, ignore_last=ignore_last) for _ in range(200)]
    assert first == again
    assert set(first) == set(range(4 if ignore_last else 5))


def _interpolation(rows=3):
    torch.manual_seed(0)
    clean, noise = torch.randn(rows, 4, 2), torch.randn(rows, 4, 2)
    return clean, noise


@pytest.mark.parametrize("step", range(5))
def test_ode_transition_follows_the_straight_path(step):
    """With the exact velocity an ODE step lands on the next interpolant."""
    clean, noise = _interpolation()
    times = flow.schedule(5, "cpu")
    index = torch.full((3,), step)
    t, t_next = times[step], times[step + 1]
    x_t = t * noise + (1 - t) * clean
    mean, std = flow.transition(x_t, noise - clean, times, index, None)
    torch.testing.assert_close(mean, t_next * noise + (1 - t_next) * clean)
    assert not std.any()


@pytest.mark.parametrize("step", range(5))
def test_sde_transition_matches_the_flow_sde_closed_form(step):
    clean, noise = _interpolation()
    times = flow.schedule(5, "cpu")
    sigmas = flow.sde_sigmas(times, torch.tensor(0.5))
    index = torch.full((3,), step)
    t, t_next = times[step], times[step + 1]
    delta, sigma = t - t_next, sigmas[step]
    x_t = t * noise + (1 - t) * clean
    mean, std = flow.transition(x_t, noise - clean, times, index, sigmas)
    expected = clean * (1 - t_next) + noise * (t_next - sigma**2 * delta / (2 * t))
    torch.testing.assert_close(mean, expected)
    torch.testing.assert_close(
        std, torch.full_like(x_t, float(torch.sqrt(delta) * sigma))
    )


def test_transition_takes_each_rows_own_step():
    clean, noise = _interpolation()
    times = flow.schedule(5, "cpu")
    sigmas = flow.sde_sigmas(times, torch.tensor(0.5))
    index = torch.tensor([0, 2, 4])
    t = times[index][:, None, None]
    x_t = t * noise + (1 - t) * clean
    mean, std = flow.transition(x_t, noise - clean, times, index, sigmas)
    for row, step in enumerate(index.tolist()):
        alone, alone_std = flow.transition(
            x_t[row : row + 1],
            (noise - clean)[row : row + 1],
            times,
            torch.tensor([step]),
            sigmas,
        )
        torch.testing.assert_close(mean[row : row + 1], alone)
        torch.testing.assert_close(std[row : row + 1], alone_std)


def test_positive_std_matches_the_gaussian_closed_form():
    sample = torch.tensor([0.25, -1.5])
    mean = torch.tensor([0.0, -1.0])
    std = torch.tensor([0.5, 2.0])
    expected = (
        -torch.log(std)
        - 0.5 * math.log(2 * math.pi)
        - 0.5 * ((sample - mean) / std) ** 2
    )
    torch.testing.assert_close(flow.gaussian_logprob(sample, mean, std), expected)


def test_zero_std_contributes_no_log_density():
    """ODE steps are deterministic, so they add no density."""
    result = flow.gaussian_logprob(
        torch.tensor([1.0, 2.0]), torch.tensor([0.0, 2.0]), torch.zeros(2)
    )
    torch.testing.assert_close(result, torch.zeros(2))


@pytest.mark.parametrize("bad", [-1.0, -1e-8, float("nan")])
def test_non_positive_and_nan_std_do_not_leak(bad):
    """A negative or NaN scale must not poison the PPO ratio of the batch."""
    std = torch.tensor([1.0, 0.0, 2.0, bad])
    result = flow.gaussian_logprob(torch.zeros(4), torch.zeros(4), std)
    assert torch.isfinite(result).all(), result
    torch.testing.assert_close(result[0], torch.tensor(-0.5 * math.log(2 * math.pi)))
    torch.testing.assert_close(
        result[2], torch.tensor(-math.log(2.0) - 0.5 * math.log(2 * math.pi))
    )
    assert result[1] == 0.0 and result[3] == 0.0


def test_infinite_std_is_not_degenerate():
    result = flow.gaussian_logprob(
        torch.zeros(1), torch.zeros(1), torch.tensor([float("inf")])
    )
    assert result[0] == float("-inf")


# ----- the policy's chains, with a tiny velocity field -----

pytest.importorskip(
    "openpi",
    reason="OpenPI is installed by scripts/install.sh, not by pip install -e .",
)

from rehearsal.policies.openpi.policy import Pi05Policy  # noqa: E402

ROWS, STEPS = 4, 5


class _TinyPolicy(Pi05Policy):
    """Pi05Policy's sampling and training forward over a one-parameter field
    ``theta * tanh(x)`` without a backbone."""

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)
        self._rollout_rng = flow.RolloutRNG(torch.initial_seed())
        self.config = SimpleNamespace(
            num_steps=STEPS,
            action_horizon=20,
            action_dim=32,
            action_chunk=10,
            action_env_dim=14,
            ignore_last=False,
            noise_level=0.5,
        )
        self.theta = torch.nn.Parameter(torch.tensor(0.1))
        self.prepare_observation = SimpleNamespace(
            embodiments={"realworld": self.config},
            from_stored=lambda inputs: SimpleNamespace(state=inputs["state"]),
        )

    def _preprocess_observation(self, observation, train):
        return [], [], torch.zeros(0), torch.zeros(0), observation.state

    def _prefix(self, images, image_masks, tokens, token_masks):
        return None, None

    def _velocity(self, state, x_t, time, prefix_mask, cache):
        return self.theta * torch.tanh(x_t)


def _sample_and_recompute(policy, monkeypatch, step):
    monkeypatch.setattr(flow, "sde_step", lambda steps, ignore_last, generator: step)
    state = torch.zeros(ROWS, 14)
    sampled = policy._sample(SimpleNamespace(state=state), mode="train")
    forward_inputs = {
        "state": state,
        "embodiment": torch.zeros(ROWS, dtype=torch.long),
        "chains": sampled["chains"],
        "denoise_inds": sampled["denoise_inds"],
    }
    return sampled, policy(forward_inputs)


@pytest.mark.parametrize("step", range(STEPS))
def test_training_forward_recomputes_the_rollout_logprob(monkeypatch, step):
    """Same weights, same stored chain: the PPO/GRPO ratio is exactly one."""
    torch.manual_seed(42)
    policy = _TinyPolicy()
    sampled, recomputed = _sample_and_recompute(policy, monkeypatch, step)
    assert sampled["chains"].shape == (ROWS, STEPS + 1, 20, 32)
    torch.testing.assert_close(sampled["chains"][:, -1], sampled["actions"])
    assert (sampled["denoise_inds"] == step).all()
    assert sampled["prev_logprobs"].shape == (ROWS, 10, 14)
    assert recomputed["logprobs"].shape == (ROWS,)
    assert not torch.equal(sampled["actions"][0], sampled["actions"][1])
    assert sampled["prev_logprobs"].abs().sum() > 0
    ratio = (recomputed["logprobs"] - sampled["prev_logprobs"].sum((1, 2))).exp()
    torch.testing.assert_close(ratio, torch.ones(ROWS), atol=1e-5, rtol=1e-5)
    assert "prev_values" not in sampled and "values" not in recomputed
    (-(ratio * torch.tensor([-1.5, -0.5, 0.5, 1.5])).mean()).backward()
    assert torch.isfinite(policy.theta.grad) and policy.theta.grad.abs() > 0


def test_engine_streams_advance_only_on_unseeded_rollout():
    def worker(seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return _TinyPolicy()

    first, second, other = worker(42), worker(42), worker(43)
    obs = SimpleNamespace(state=torch.zeros(ROWS, 14))
    before = torch.get_rng_state()
    initial = first._sample(obs, mode="train")
    torch.testing.assert_close(
        initial, second._sample(obs, mode="train"), rtol=0, atol=0
    )
    assert not torch.equal(
        initial["chains"], other._sample(obs, mode="train")["chains"]
    )
    first._sample(obs, mode="train", sampling_seeds=[1, 2, 3, 4])
    assert torch.equal(torch.get_rng_state(), before)
    first._sample(obs, mode="eval")
    torch.rand(13)
    following = first._sample(obs, mode="train")
    assert not torch.equal(initial["chains"], following["chains"])
    torch.testing.assert_close(
        following, second._sample(obs, mode="train"), rtol=0, atol=0
    )


def test_sampling_seeds_follow_rows_with_one_sde_draw_per_batch(monkeypatch):
    draws = []
    draw = flow.sde_step

    def record(*args, **kwargs):
        draws.append(draw(*args, **kwargs))
        return draws[-1]

    monkeypatch.setattr(flow, "sde_step", record)
    seeds = [10, 18, 10, 23]
    order = [1, 3, 2, 0]
    state = torch.zeros(ROWS, 14)
    torch.manual_seed(13)
    policy = _TinyPolicy()
    first = policy._sample(
        SimpleNamespace(state=state), mode="train", sampling_seeds=seeds
    )
    torch.manual_seed(67)
    second = _TinyPolicy()._sample(
        SimpleNamespace(state=state[order]),
        mode="train",
        sampling_seeds=[seeds[i] for i in order],
    )
    assert len(draws) == 2 and draws[0] == draws[1]
    assert (first["denoise_inds"] == draws[0]).all()
    assert torch.equal(first["chains"][0], first["chains"][2])
    assert not torch.equal(first["chains"][0], first["chains"][1])
    for key, tensor in first.items():
        torch.testing.assert_close(tensor[order], second[key], rtol=0, atol=0)
    replay = policy(
        {
            "state": state,
            "embodiment": torch.zeros(ROWS, dtype=torch.long),
            "chains": first["chains"],
            "denoise_inds": first["denoise_inds"],
        }
    )
    torch.testing.assert_close(replay["logprobs"], first["prev_logprobs"].sum((1, 2)))


def test_sampling_seed_count_must_match_rows():
    obs = SimpleNamespace(state=torch.zeros(ROWS, 14))
    with pytest.raises(ValueError, match="one sampling seed per action row"):
        _TinyPolicy()._sample(obs, mode="train", sampling_seeds=[1])


def test_eval_mode_samples_without_a_stochastic_step():
    policy = _TinyPolicy()
    state = torch.zeros(ROWS, 14)
    outputs = []
    for _ in range(2):
        torch.manual_seed(7)
        outputs.append(policy._sample(SimpleNamespace(state=state), mode="eval"))
    first, second = outputs
    assert (first["denoise_inds"] == -1).all()
    assert not first["prev_logprobs"].any()
    torch.testing.assert_close(first["actions"], second["actions"], rtol=0, atol=0)
    # Every step is an ODE step: the chain follows the field deterministically.
    times = flow.schedule(STEPS, "cpu")
    x_t = first["chains"][:, 0]
    for step in range(STEPS):
        index = torch.full((ROWS,), step)
        x_t, _ = flow.transition(
            x_t, policy.theta * torch.tanh(x_t), times, index, None
        )
    torch.testing.assert_close(first["actions"], x_t.detach())


def test_policy_computes_in_bf16_with_default_attention_kernels():
    """Sampling and the training forward run under ``_numerics``: bf16
    autocast, and the attention kernels of a fresh process even where an
    import disabled one (SGLang disables cuDNN attention)."""
    policy = SimpleNamespace(parameters=lambda: iter([torch.zeros(1)]))
    enabled = torch.backends.cuda.cudnn_sdp_enabled()
    torch.backends.cuda.enable_cudnn_sdp(False)
    try:
        with Pi05Policy._numerics(policy):
            assert torch.backends.cuda.cudnn_sdp_enabled()
            assert torch.is_autocast_enabled("cpu")
            assert torch.get_autocast_dtype("cpu") == torch.bfloat16
        # The setting stays for the backward's activation recomputation.
        assert torch.backends.cuda.cudnn_sdp_enabled()
    finally:
        torch.backends.cuda.enable_cudnn_sdp(enabled)


@pytest.mark.parametrize("algorithm", ["ppo", "grpo"])
def test_openpi_actor_has_only_action_parameters(algorithm):
    config = get_policy_config(compose_case("robodojo", algorithm).actor.model)
    with torch.device("meta"):
        model = Pi05Policy(config)
    assert model.action_out_proj.weight.shape == (32, 1024)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert not any("rotary_emb" in name for name in model.state_dict())
    assert not hasattr(model, "value_head")
    assert not hasattr(model, "qwen_critic")


def _unitree_policy(algorithm):
    policy = _TinyPolicy()
    cfg = compose_case("unitree", algorithm)
    policy.config = get_policy_config(cfg.actor.model)
    policy.prepare_observation.embodiments = {"unitree": policy.config}
    # Independent parameters isolate direct gradients from denoising interactions.
    policy.theta = torch.nn.Parameter(torch.zeros(policy.config.action_dim))
    return policy


@pytest.mark.parametrize("algorithm", ["ppo", "sequence_advantage", "grpo"])
def test_unitree_lift_excluded_from_sampled_and_replayed_logprobs(algorithm):
    torch.manual_seed(42)
    policy = _unitree_policy(algorithm)
    state = torch.zeros(ROWS, 19)
    sample = policy._sample(SimpleNamespace(state=state), mode="train")
    assert sample["prev_logprobs"].shape == (ROWS, 20, 18)
    assert sample["chains"].shape == (ROWS, STEPS + 1, 20, 32)
    old = sample["prev_logprobs"].sum((1, 2))
    inputs = {
        "state": state,
        "embodiment": torch.zeros(ROWS, dtype=torch.long),
        "chains": sample["chains"],
        "denoise_inds": sample["denoise_inds"],
    }
    with torch.no_grad():
        policy.theta[18] = 1.0
    new = OpenPIBackend().forward_rows(policy, inputs, with_values=False).logprobs
    ratio = (new - old).exp()
    torch.testing.assert_close(ratio, torch.ones_like(ratio))
    ratio.sum().backward()
    assert policy.theta.grad[:18].ne(0).all()
    assert not policy.theta.grad[18:].any()
