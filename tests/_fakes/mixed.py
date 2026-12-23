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

"""Two embodiments in one run, from the fakes of :mod:`_fakes.rollout`.

``realworld`` and ``bajie`` contexts both start from the fake contexts; a
``bajie`` one's states are offset by :data:`BAJIE_OFFSET`, so a branch's
embodiment shows in its numbers. Both embodiments name their one task
``stack``. The fake models check that every batch holds one embodiment.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from _fakes.reward_protocols import protocol_path
from _fakes.rollout import FakePolicy, FakeRewardModel, FakeSource, FakeWorldModel
from omegaconf import OmegaConf

from rehearsal.core.observation import EMBODIMENTS
from rehearsal.core.world_model_io import EMBODIMENT
from rehearsal.rollout.embodiment_models import (
    EmbodimentRewardModels,
    EmbodimentWorldModels,
)

NAMES = ("bajie", "realworld")
#: The test-only configs of runs over several embodiments.
CONFIGS = Path(__file__).resolve().parents[1] / "fixtures/mixed"
#: The world-model files every embodiment of a run shares.
SHARED_FILES = (
    "init_checkpoint",
    "saros_config_path",
    "vae_path",
    "text_encoder_path",
    "tokenizer_path",
)
BAJIE_OFFSET = 0.25
#: Each embodiment's chunk budget in :func:`mixed_rollout_cfg`.
CHUNKS = {"realworld": 3, "bajie": 2}


class EmbodimentSource(FakeSource):
    """:class:`FakeSource` of one embodiment; its states are offset."""

    def __init__(self, cfg: Any = None, *, anchors: int = 4, offset: float = 0.0):
        super().__init__(cfg, anchors=anchors)
        self.offset = offset

    def identity(self):
        return {**super().identity(), "offset": self.offset}

    def build(self, anchor):
        built = super().build(anchor)
        observation = dict(built.condition_observations[-1])
        observation["states"] = observation["states"] + self.offset
        built.condition_observations = [observation]
        return built


def mixed_source(cfg: Any, *, anchors: int = 4) -> EmbodimentSource:
    """One source per robot, called with its own merged configuration."""
    offset = BAJIE_OFFSET if cfg.env.train.env_type == "bajie" else 0.0
    return EmbodimentSource(cfg, anchors=anchors, offset=offset)


def batch_embodiment(names: list[str]) -> str:
    """The one embodiment of a batch's rows."""
    assert len(set(names)) == 1, f"a batch mixes embodiments: {names}"
    return names[0]


class OneEmbodimentPolicy(FakePolicy):
    """:class:`FakePolicy` whose every batch is one embodiment's."""

    def __init__(self) -> None:
        super().__init__()
        self.batches: list[str] = []

    def predict_action_batch(self, env_obs, mode="train", compute_values=True):
        self.batches.append(batch_embodiment(env_obs[EMBODIMENTS]))
        return super().predict_action_batch(env_obs, mode, compute_values)

    def predict_value_batch(self, env_obs):
        self.batches.append(batch_embodiment(env_obs[EMBODIMENTS]))
        return super().predict_value_batch(env_obs)


class EmbodimentWorldModel(FakeWorldModel):
    """:class:`FakeWorldModel` that serves one embodiment."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name

    def rollout(self, request):
        names = [context.metadata[EMBODIMENT] for context in request.contexts]
        assert batch_embodiment(names) == self.name
        return super().rollout(request)


class EmbodimentRewardModel(FakeRewardModel):
    """:class:`FakeRewardModel` that scores one embodiment's chunks."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name

    def request_metadata(
        self, *, current_obs, actions, output, contexts, scoring_indices
    ):
        names = [context.metadata[EMBODIMENT] for context in contexts]
        assert batch_embodiment(names) == self.name
        # A plugin may use the same key as the framework's routing label.
        return {EMBODIMENT: [f"plugin:{names[i]}" for i in scoring_indices]}

    def score(self, request):
        assert request.embodiment == self.name
        assert batch_embodiment(request.metadata[EMBODIMENT]) == f"plugin:{self.name}"
        return super().score(request)


def build_mixed_models(cfg, *, device, log_dir, name, reward_endpoint=None):
    """Rollout models of both embodiments, for the rollout worker."""
    from _fakes.rollout import FakeModels

    del cfg, log_dir, name
    return FakeModels(
        policy=OneEmbodimentPolicy(),
        world_model=EmbodimentWorldModels(
            {name: EmbodimentWorldModel(name) for name in NAMES},
            dict.fromkeys(NAMES),
        ),
        convert=None,
        reward=EmbodimentRewardModels(
            {name: EmbodimentRewardModel(name) for name in NAMES}
        ),
        device=device,
    )


def build_mixed_toy_models(cfg, *, device, log_dir, name, reward_endpoint=None):
    """:func:`_fakes.rollout.build_noisy_toy_models` with both embodiments'
    world and reward models."""
    from _fakes.rollout import build_noisy_toy_models

    models = build_noisy_toy_models(cfg, device=device, log_dir=log_dir, name=name)
    mixed = build_mixed_models(cfg, device=device, log_dir=log_dir, name=name)
    models.world_model, models.reward = mixed.world_model, mixed.reward
    return models


def mixed_rollout_cfg(tmp_path, *, recipe="grpo", group_size=2, actor=None, **rollout):
    """A run over both fake embodiments: 8 anchors, 8 branches a step."""
    from _fakes.recipe import on_defaults, rollout_reward

    from rehearsal.embodiment_config import resolve_config

    cfg = on_defaults(
        {
            "actor": actor or {},
            "embodiments": {
                name: {
                    "env": {
                        "train": {
                            "env_type": name,
                            "max_imagined_chunks_per_episode": CHUNKS[name],
                            "max_episode_steps": 0,
                        }
                    },
                    "reward_model": {"protocol": protocol_path(name, "sparse")},
                }
                for name in NAMES
            },
            "algorithm": {
                "group_size": group_size,
                "rollout_epoch": 1,
                "update_epoch": 2,
            },
            "world_model_env": {"total_num_envs": 8, "model": {}},
            "reward_model": rollout_reward(),
            "world_model": {"seed": 3},
            "runner": {"logger": {"log_path": str(tmp_path / "logs")}},
            "rollout": {
                "context": {
                    "source": "_fakes.mixed:mixed_source",
                    "sampler": "anchor_uniform",
                },
                "services": {
                    name: {"max_batch": 4, "max_delay_ms": 1}
                    for name in ("policy", "world_model", "reward")
                },
                **rollout,
            },
        },
        algorithm=recipe,
    )
    return resolve_config(cfg)


def mixed_training_cfg(tmp_path, recipe, **rollout):
    """Resolve the shared toy policy before the two members are expanded."""
    return mixed_rollout_cfg(
        tmp_path,
        recipe=recipe,
        group_size=2 if recipe == "grpo" else 1,
        actor={
            "seed": 11,
            "micro_batch_size": 4,
            "global_batch_size": 8,
            "model": {
                "model_type": "_fakes.toy_policy:ToyBackend",
                "seed": 0,
                "mixed": False,
            },
            "optim": {"lr": 1e-2, "value_lr": 1e-2, "adam_beta2": 0.999},
        },
        **rollout,
    )


def mixed_policy_assets(root: Path) -> str:
    """The Aloha + BAJIE checkpoint files both recipe gates read, header-only."""
    from _fakes.bajie import bajie_policy_assets

    from rehearsal.policies.openpi.contracts import checkpoint_contract

    bajie_policy_assets(root)
    stats = (
        Path(root) / checkpoint_contract("_fakes.policy_configs:realworld").norm_stats
    )
    stats.parent.mkdir(parents=True)
    ones = [1.0] * 14
    stats.write_text(
        json.dumps(
            {
                "norm_stats": {
                    name: {
                        "mean": [0.0] * 14,
                        "std": ones,
                        "q01": [-1.0] * 14,
                        "q99": ones,
                    }
                    for name in ("state", "actions")
                }
            }
        )
    )
    return str(root)


def compose_mixed(name: str = "aloha_bajie", overrides=()) -> Any:
    """A test-only config of ``tests/fixtures/mixed`` over the shared groups."""
    from hydra import compose, initialize_config_dir

    from rehearsal.examples import SEARCH_PATH

    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.1"):
        cfg = compose(config_name=name, overrides=[SEARCH_PATH, *overrides])
    for body, overlay in cfg.embodiments.items():
        if "reward_model" in overlay and OmegaConf.is_missing(
            overlay.reward_model, "protocol"
        ):
            overlay.reward_model.protocol = protocol_path(body, cfg.reward_model.type)
    return cfg


def prepared_mixed_recipe(tmp_path, monkeypatch, overrides=()) -> Any:
    """One synthetic policy, world model and reward across two embodiments."""
    from _fakes import bajie as bajie_fakes
    from _fakes import realworld as realworld_fakes
    from _fakes.saros import embodiment_entry, write_saros_sidecar

    cfg = compose_mixed(overrides=overrides)
    (tmp_path / "world_model").mkdir()
    (tmp_path / "bajie_assets").mkdir()
    realworld, payload = realworld_fakes.make_realworld_config(
        tmp_path / "world_model", monkeypatch
    )
    bajie, bajie_payload = bajie_fakes.make_bajie_config(tmp_path / "bajie_assets")
    entry = embodiment_entry(bajie_payload)
    entry["id"] = 17
    payload["embodiments"]["embodiments"].append(entry)
    write_saros_sidecar(realworld, payload)
    bajie.update({key: realworld[key] for key in SHARED_FILES})
    policy = mixed_policy_assets(tmp_path / "policy")
    (tmp_path / "reward").mkdir()
    (tmp_path / "reward/config.json").write_text("{}")
    fakes = {"realworld": realworld_fakes, "bajie": bajie_fakes}
    for name, local in (("realworld", realworld), ("bajie", bajie)):
        section = cfg.embodiments[name]
        section.world_model_env.model = OmegaConf.merge(
            OmegaConf.to_container(section.world_model_env.model, resolve=True),
            local,
        )
        section.actor.model.model_path = policy
        section.reward_model.model.path = str(tmp_path / "reward")
        section.offline_data.root = str(tmp_path / name)
        if cfg.reward_model.type == "rubric":
            (tmp_path / f"{name}_rubric").mkdir()
            rubrics, windows = fakes[name].write_rubric_files(
                tmp_path / f"{name}_rubric"
            )
            section.reward_model.rubrics_path = str(rubrics)
            section.offline_data.windows_path = str(windows)
    return cfg
