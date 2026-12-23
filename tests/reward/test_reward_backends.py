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

"""External reward plugins through the actual factories and rollout phases."""

from types import SimpleNamespace

import pytest
import torch
from _fakes.mixed import prepared_mixed_recipe
from _fakes.recipe import named_run, server_options
from _fakes.rollout import PLANS, FakePolicy, rollout_cfg
from _fakes.sglang_server import FakeSglangServer
from omegaconf import OmegaConf, open_dict

from rehearsal.config import validate_model_based_cfg
from rehearsal.core.reward import (
    BaseRewardModel,
    RewardSpec,
    SRTSpec,
    WorldRewardOutput,
)
from rehearsal.embodiment_config import EmbodimentConfigs, resolve_config
from rehearsal.ray.pool import LocalWorkers
from rehearsal.rewards import reward_spec
from rehearsal.rewards.config import (
    normalize_reward_model_cfg,
    normalize_srt_cfg,
    validate_shared_reward,
    with_server_urls,
)
from rehearsal.rewards.protocol import ImageSpec, PromptSpec, read_protocol
from rehearsal.rewards.scoring import ScoringModel
from rehearsal.rewards.sglang.serve import run_server_section, server_arguments
from rehearsal.rollout.manager import RolloutManager
from rehearsal.rollout.worker import RolloutWorker


class ActionCost(BaseRewardModel):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def score(self, request):
        return WorldRewardOutput(
            rewards=-self.scale * request.actions.square().mean(dim=-1)
        )


class ActionCostBackend:
    def normalize(self, cfg):
        reward = cfg.reward_model
        reward.scale = float(reward.scale)
        if reward.scale < 0:
            raise ValueError("scale must be nonnegative")

    def spec(self, cfg):
        return RewardSpec()

    def build(self, cfg, *, urls):
        assert urls == ()
        return ActionCost(cfg.reward_model.scale)


class RenameScale(ActionCostBackend):
    def normalize(self, cfg):
        reward = cfg.reward_model
        if "gain" in reward:
            reward.scale = reward.pop("gain")
        super().normalize(cfg)


def test_mixed_workers_keep_only_normalized_reward_settings(tmp_path, monkeypatch):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    backend = f"{__name__}:RenameScale"
    with open_dict(cfg):
        cfg.reward_model = {"type": backend, "gain": "2"}
        for entry in cfg.embodiments.values():
            del entry["reward_model"]
    for _ in range(2):
        cfg = validate_model_based_cfg(cfg)
        for name, sub in EmbodimentConfigs(cfg).items():
            assert sub.reward_model == {"type": backend, "scale": 2.0}
            assert cfg.embodiments[name].reward_model == sub.reward_model


class TokenCount(ScoringModel):
    """A text-only plugin using the common prompt check and SRT executor."""

    def __init__(self, section):
        self.prompt = PromptSpec(user="{task}")
        super().__init__(section, prompt=self.prompt, images=ImageSpec(cameras=()))

    def _configure_answers(self):
        self.stop = self.adapter.eos_token_ids()

    def score(self, request):
        prompts = [
            self.prompt.messages({"task": task}, [])
            for task in request.task_descriptions
        ]
        outputs = self.executor.generate(prompts, self.stop, 3)
        rewards = torch.zeros(request.actions.shape[:2])
        rewards[:, -1] = torch.tensor([len(answer["token_ids"]) for answer in outputs])
        return WorldRewardOutput(rewards=rewards)


class TokenCountBackend:
    def normalize(self, cfg):
        normalize_srt_cfg(cfg, keys={"fp32"})

    def spec(self, cfg):
        return RewardSpec(srt=SRTSpec(0, fp32_lm_head=cfg.reward_model.fp32))

    def build(self, cfg, *, urls):
        assert isinstance(urls, tuple)
        return TokenCount(with_server_urls(cfg, urls))


class TextProcessor:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def __init__(self):
        self.tokenizer = SimpleNamespace(eos_token_id=7)

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"][0]["text"]

    def __call__(self, **kwargs):
        return {"input_ids": torch.tensor([[1, 2, 3]])}


def local_reward(scale=0.25):
    return {"type": f"{__name__}:ActionCostBackend", "scale": scale}


def text_reward(url=None):
    return {
        "type": f"{__name__}:TokenCountBackend",
        "model": {"path": "/your/path/text"},
        "inference_micro_batch_size": 4,
        "max_length": 128,
        "fp32": True,
        "server": {
            "options": server_options("sparse"),
            "gpus_per_server": 1,
            "urls": None if url is None else [url],
        },
    }


def rollout(tmp_path, monkeypatch, reward, phase):
    cfg = rollout_cfg(tmp_path, phases=PLANS[phase])
    member = cfg.embodiments.realworld
    member.world_model_env.model.model_type = "_fakes.plugins:CounterBackend"
    member.reward_model = reward
    normalize_reward_model_cfg(member)
    monkeypatch.setattr(
        "rehearsal.rollout.models.build_policy", lambda cfg, device: FakePolicy()
    )
    worker = RolloutWorker(cfg, rank=0)
    manager = RolloutManager(cfg, LocalWorkers([worker]))
    try:
        manager.init_workers()
        assert worker._group_server is None
        assert manager.world_models.workers[0]._group_server is None
        samples = manager.generate(0).samples
        assert samples
        return [step for sample in samples for step in sample.steps]
    finally:
        manager.shutdown()


def test_local_plugin_has_identical_inline_and_deferred_scoring(tmp_path, monkeypatch):
    def unexpected():
        pytest.fail("Local scoring must not load a processor.")

    monkeypatch.setattr("rehearsal.rewards.common.processor_class", unexpected)
    inline = rollout(tmp_path, monkeypatch, local_reward("0.25"), "inline")
    deferred = rollout(tmp_path, monkeypatch, local_reward("0.25"), "after_generation")
    for left, right in zip(inline, deferred, strict=True):
        expected = -0.25 * left.actions.square().mean(-1).sum()
        assert left.reward == right.reward == pytest.approx(float(expected))


def test_external_srt_plugin_uses_the_assigned_server(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "rehearsal.rewards.common.processor_class", lambda: TextProcessor
    )
    server = FakeSglangServer()
    try:
        steps = rollout(
            tmp_path, monkeypatch, text_reward(server.url), "after_generation"
        )
        assert all(step.reward == 3.0 for step in steps)
        # One prompt token check, then one generate per chunk. No residency calls.
        assert server.paths() == ["/generate"] * (1 + len(steps))
        assert server.requests[0][1]["return_prompt_token_ids"]
    finally:
        server.close()


def test_standalone_server_only_needs_reward_config(monkeypatch):
    from rehearsal.rewards.sglang import serve

    cfg = OmegaConf.create(
        {"reward_model": text_reward(), "env": {"train": {"env_type": "realworld"}}}
    )
    monkeypatch.setattr("rehearsal.examples.compose_example", lambda *_: named_run(cfg))
    commands = []
    monkeypatch.setattr(
        serve.os, "execve", lambda _, command, env: commands.append(command)
    )
    serve.main(["recipe", "--gpu", "0"])
    assert "--enable-fp32-lm-head" in commands[0]


def test_external_plugin_drives_server_launch_options():
    cfg = OmegaConf.create(
        {"reward_model": text_reward(), "env": {"train": {"env_type": "realworld"}}}
    )
    normalize_reward_model_cfg(cfg)
    section, shape = run_server_section(resolve_config(named_run(cfg)))
    args = server_arguments(section, host="h", port=1, shape=shape)
    assert "--enable-fp32-lm-head" in args
    assert "--enable-multimodal" not in args
    assert "--limit-mm-data-per-request" not in args
    assert args[args.index("--max-total-tokens") + 1] == "512"


def test_local_plugin_rejects_invalid_config_and_srt_launch():
    cfg = OmegaConf.create(
        {"reward_model": local_reward(-1), "env": {"train": {"env_type": "realworld"}}}
    )
    with pytest.raises(ValueError, match="scale must be nonnegative"):
        normalize_reward_model_cfg(cfg)
    cfg.reward_model.scale = 1
    normalize_reward_model_cfg(cfg)
    assert reward_spec(cfg) == RewardSpec()
    with pytest.raises(ValueError, match="does not use SGLang SRT"):
        run_server_section(resolve_config(named_run(cfg)))


def test_mixed_local_plugins_and_shared_srt_compatibility():
    a = OmegaConf.create({"reward_model": local_reward(1)})
    b = OmegaConf.create({"reward_model": local_reward(2)})
    cfgs = {"left": a, "right": b}
    validate_shared_reward(cfgs)
    a.reward_model = text_reward()
    with pytest.raises(ValueError, match=r"reward_model\.type differs"):
        validate_shared_reward(cfgs)
    b.reward_model = text_reward()
    b.reward_model.fp32 = False
    with pytest.raises(ValueError, match="fp32_lm_head"):
        validate_shared_reward(cfgs)


def test_external_protocol_is_checked_against_the_callers_type(tmp_path):
    path = tmp_path / "custom.yaml"
    path.write_text("type: judge\n")
    assert read_protocol(path, "judge")[1] == {"type": "judge"}
    with pytest.raises(ValueError, match="judge protocol"):
        read_protocol(path, "other")
