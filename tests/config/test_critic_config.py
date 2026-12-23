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

"""PPO critic selection, Qwen asset validation and critic-free GRPO."""

import json
from pathlib import Path

import pytest
from _fakes.critic import StateCriticBackend
from _fakes.mixed import compose_mixed
from _fakes.qwen_critic import local_qwen_assets
from _fakes.recipe import compose_case, named_run

from rehearsal.critics import critic_backend, validate_critic
from rehearsal.critics.qwen.backend import QwenCriticBackend
from rehearsal.critics.qwen.config import CriticConfig, get_critic_config
from rehearsal.embodiment_config import (
    EmbodimentConfigs,
    policy_model_cfg,
    resolve_config,
    validate_policy_configs,
)
from rehearsal.examples import compose_example

#: Realworld camera -> prompt label, as configs/embodiment/aloha_realworld.yaml.
VIEWS = {
    "head": "Head camera",
    "left_wrist": "Left wrist camera",
    "right_wrist": "Right wrist camera",
}
CRITIC_SELECTIONS = [
    pytest.param([], id="qwen"),
    pytest.param(
        ["critic=custom", "actor.model.critic.type=_fakes.critic:StateCriticBackend"],
        id="custom",
    ),
]


@pytest.mark.parametrize(
    "settings",
    [
        {"num_bins": 1},
        {"num_bins": True},
        {"value_max": 0.0},
        {"value_min": float("nan")},
        {"misspelled": 1},
        {"model_path": None},
        {"model_path": " "},
        {"views": None},
        {"views": {}},
        {"views": ["head", "left_wrist"]},
        {"views": {"head": ""}},
        {"views": {"": "Head camera"}},
        {"image_size": [240]},
        {"image_size": [240, 0]},
        {"image_size": [240.0, 320]},
        {"image_size": [True, 320]},
        {"inference_backend": "unknown"},
        {"vision_attn_implementation": "eager"},
        {"inference_backend": "local_vllm"},
    ],
)
def test_reject_invalid_critic_configuration(settings):
    valid = {"model_path": "/your/path/qwen", "views": VIEWS, "state_dim": 14}
    with pytest.raises(ValueError):
        CriticConfig.from_mapping({**valid, **settings})


def test_yaml_selects_qwen_and_requires_existing_local_assets(
    aloha_config_factory, tmp_path
):
    path = local_qwen_assets(tmp_path / "qwen")
    cfg = aloha_config_factory(overrides=[f"actor.model.critic.model_path={path}"])
    validate_critic(cfg)
    config = get_critic_config(cfg.actor.model)
    assert not config.freeze_backbone
    assert (config.num_bins, config.value_min, config.value_max) == (2, 0.0, 1.0)
    # The embodiment yaml names the critic's cameras and its own input size.
    assert dict(config.views) == VIEWS
    assert list(config.views) == ["head", "left_wrist", "right_wrist"]
    assert config.image_size == (240, 320)
    assert config.validate_assets() == Path(path)
    (Path(path) / "model.safetensors").unlink()
    with pytest.raises(ValueError, match="downloads are disabled"):
        config.validate_assets()
    # Config validation stays off the filesystem (CI has no models).
    cfg.actor.model.critic.model_path = str(tmp_path / "absent")
    validate_critic(cfg)


@pytest.mark.parametrize(
    "override, message",
    [
        ("actor.model.critic=null", r"critic\.type"),
        ("actor.model.critic=invalid", r"critic\.type"),
        ("actor.model.critic.type=_fakes.critic:StateCritic", "CriticBackend class"),
        ("critic=custom", r"critic\.type"),
        ("~actor.model.critic.type", r"critic\.type"),
        ("actor.model.critic.type=mlp", r"Unknown critic.*mlp"),
    ],
)
def test_ppo_requires_a_known_critic(override, message):
    cfg = compose_case("robodojo", "ppo", overrides=[override])
    with pytest.raises(ValueError, match=message):
        validate_critic(cfg)


class DerivedQwenBackend(QwenCriticBackend):
    """An external critic reusing Qwen configuration and validation."""


@pytest.mark.parametrize("backend", [QwenCriticBackend, DerivedQwenBackend])
def test_qwen_backend_can_be_selected_by_import_path(backend):
    name = f"{backend.__module__}:{backend.__name__}"
    cfg = compose_case("robodojo", "ppo", overrides=[f"actor.model.critic.type={name}"])
    validate_critic(cfg)
    assert type(critic_backend(cfg.actor.model)) is backend
    assert get_critic_config(cfg.actor.model).num_bins == 2
    assert cfg.actor.model.critic.type == name


@pytest.mark.parametrize("selection", CRITIC_SELECTIONS)
@pytest.mark.parametrize("seed", ["null", "false", "0.5"])
def test_all_ppo_critics_require_an_integer_init_seed(selection, seed):
    cfg = compose_case(
        "robodojo",
        "ppo",
        overrides=[*selection, f"actor.model.critic.init_seed={seed}"],
    )
    with pytest.raises(ValueError, match=r"critic\.init_seed"):
        validate_critic(cfg)


@pytest.mark.parametrize("selection", CRITIC_SELECTIONS)
def test_trainer_and_rollout_share_the_critic_init_seed(selection):
    from rehearsal.training.actor import trainer_spec

    cfg = compose_case("robodojo", "ppo", overrides=[*selection, "actor.seed=73"])
    validate_critic(cfg)
    cfg = resolve_config(named_run(cfg))
    trainer = trainer_spec(cfg)
    assert trainer.model_cfg.critic.init_seed == trainer.seed == 73
    rollout = policy_model_cfg(EmbodimentConfigs(cfg), rollout=True)
    assert rollout.critic.init_seed == trainer.seed
    cfg.embodiments.robodojo.actor.model.critic.init_seed = 19
    trainer = trainer_spec(cfg)
    assert trainer.model_cfg.critic.init_seed == 19
    assert policy_model_cfg(EmbodimentConfigs(cfg), rollout=True).critic.init_seed == 19
    assert trainer.seed == 73


@pytest.mark.parametrize(
    "overrides, bins", [([], 2), (["actor.model.critic.num_bins=201"], 201)]
)
def test_ppo_composes_qwen_by_default(overrides, bins):
    raw = compose_example("robodojo/toy", ["algorithm=ppo", *overrides])
    cfg = EmbodimentConfigs(resolve_config(raw)).first
    validate_critic(cfg)
    critic = get_critic_config(cfg.actor.model)
    assert cfg.actor.model.critic.type == "qwen_distributional"
    assert critic.model_path == cfg.paths.critic
    assert critic.num_bins == bins


def test_grpo_does_not_require_critic_assets():
    cfg = EmbodimentConfigs(resolve_config(compose_example("robodojo/toy"))).first
    assert cfg.algorithm.advantage_fn == "rehearsal.training.advantages:grpo"
    assert set(cfg.actor.model.critic) == {"views", "image_size", "state_dim"}
    assert not cfg.actor.model.add_value_head
    validate_critic(cfg)


def test_grpo_recipe_can_enable_an_external_critic():
    from rehearsal.training.actor import trainer_spec

    cfg = resolve_config(
        compose_example(
            "robodojo/toy",
            [
                "algorithm=grpo",
                "actor.model.add_value_head=true",
                "actor.seed=23",
                "critic=custom",
                "actor.model.critic.type=_fakes.critic:StateCriticBackend",
                "algorithm.advantage_fn=rehearsal.training.advantages:sequence_advantage",
                "algorithm.value_chunks=first",
            ],
        )
    )
    member = EmbodimentConfigs(cfg).first
    validate_critic(member)
    assert member.actor.model.critic.init_seed == 23
    assert member.algorithm.group_size == 4
    trainer = trainer_spec(cfg)
    assert trainer.loss.critic
    assert "critic" in trainer.optim.groups


def test_grpo_ignores_critic_selection_and_per_robot_overrides():
    raw = compose_mixed(
        overrides=[
            "algorithm=grpo",
            "+embodiments.bajie.actor.model.critic.type=unknown",
            "embodiments.bajie.actor.model.critic.image_size=[256,256]",
        ]
    )
    robots = EmbodimentConfigs(resolve_config(raw))
    validate_policy_configs(robots)
    for cfg in robots.values():
        validate_critic(cfg)


class SharedScaleCritic(StateCriticBackend):
    def shared_config(self, config):
        return {**super().shared_config(config), "scale": config["scale"]}


def test_external_critic_owns_its_shared_settings():
    raw = compose_mixed(
        overrides=[
            "critic=custom",
            f"actor.model.critic.type={__name__}:SharedScaleCritic",
            "+actor.model.critic.scale=0.25",
            "+embodiments.bajie.actor.model.critic.state_indices=[0,1]",
            "+embodiments.realworld.actor.model.critic.state_indices=[3]",
        ]
    )
    robots = EmbodimentConfigs(resolve_config(raw))
    validate_policy_configs(robots)
    model = policy_model_cfg(robots)
    assert model.embodiments.bajie.critic.state_indices == [0, 1]
    assert model.embodiments.realworld.critic.state_indices == [3]
    robots["bajie"].actor.model.critic.scale = 0.5
    with pytest.raises(ValueError, match="critic.scale"):
        validate_policy_configs(robots)


@pytest.mark.parametrize("selection", CRITIC_SELECTIONS)
def test_critic_initialization_uses_one_seed_across_robots(selection):
    robots = EmbodimentConfigs(resolve_config(compose_mixed(overrides=selection)))
    robots["bajie"].actor.model.critic.init_seed += 1
    with pytest.raises(ValueError, match="critic.init_seed"):
        validate_policy_configs(robots)


@pytest.mark.parametrize("mixed", [False, True])
def test_custom_critic_inherits_only_embodiment_metadata_and_init_seed(mixed):
    backend = "_fakes.critic:StateCriticBackend"
    overrides = [
        "algorithm=ppo",
        "critic=custom",
        "actor.seed=73",
        f"actor.model.critic.type={backend}",
        "+actor.model.critic.scale=0.2",
    ]
    if mixed:
        cfg = compose_mixed(overrides=overrides)
        expected = {"bajie": (2, 11), "realworld": (3, 14)}
    else:
        cfg = compose_example("robodojo/toy", overrides)
        expected = {"robodojo": (3, 14)}
    configs = EmbodimentConfigs(resolve_config(cfg))
    assert configs.keys() == expected.keys()
    for name, sub in configs.items():
        validate_critic(sub)
        critic = sub.actor.model.critic
        assert set(critic) == {
            "type",
            "scale",
            "views",
            "image_size",
            "state_dim",
            "init_seed",
        }
        assert critic.init_seed == 73
        assert (critic.type, critic.scale) == (backend, 0.2)
        assert (len(critic.views), critic.state_dim) == expected[name]


@pytest.mark.parametrize("change", ["text_only", "missing_processor", "missing_shard"])
def test_wrong_architecture_or_incomplete_assets_fail(tmp_path, change):
    path = Path(local_qwen_assets(tmp_path / "qwen"))
    if change == "text_only":
        config = json.loads((path / "config.json").read_text())
        del config["vision_config"]
        (path / "config.json").write_text(json.dumps(config))
    elif change == "missing_processor":
        (path / "tokenizer.json").unlink()
    else:
        (path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"weight": "missing.safetensors"}})
        )
    with pytest.raises(ValueError):
        CriticConfig.from_mapping(
            {
                "type": "qwen_distributional",
                "model_path": str(path),
                "views": VIEWS,
                "state_dim": 14,
            }
        ).validate_assets()


def test_qwen_critic_requires_state_dim_only_with_proprioception():
    qwen = {
        "type": "qwen_distributional",
        "model_path": "/your/path/qwen",
        "views": VIEWS,
    }
    with pytest.raises(ValueError, match=r"requires critic\.state_dim"):
        CriticConfig.from_mapping(qwen)
    config = CriticConfig.from_mapping({**qwen, "state_dim": 12})
    assert config.state_dim == 12 and config.proprioception_dim == 12
    blind = CriticConfig.from_mapping({**qwen, "use_proprioception": False})
    assert blind.state_dim is None and blind.proprioception_dim == 0


def test_realworld_yaml_sets_the_qwen_critic_state_dim(aloha_config_factory, tmp_path):
    path = local_qwen_assets(tmp_path / "qwen")
    cfg = aloha_config_factory(
        overrides=[
            "actor.model.critic.type=qwen_distributional",
            f"actor.model.critic.model_path={path}",
        ]
    )
    validate_critic(cfg)
    assert get_critic_config(cfg.actor.model).state_dim == 14
    cfg.actor.model.critic.state_dim = None
    with pytest.raises(ValueError, match=r"requires critic\.state_dim"):
        validate_critic(cfg)


@pytest.mark.parametrize(
    "views",
    [
        {"head": "Head camera", "front": "Front camera"},
        {"robot0_agentview_left": "Left camera"},
    ],
)
def test_qwen_critic_views_must_be_embodiment_cameras(
    views, aloha_config_factory, tmp_path
):
    path = local_qwen_assets(tmp_path / "qwen")
    cfg = aloha_config_factory(
        overrides=[
            "actor.model.critic.type=qwen_distributional",
            f"actor.model.critic.model_path={path}",
        ]
    )
    cfg.actor.model.critic.views = views
    with pytest.raises(ValueError, match=r"are not realworld cameras"):
        validate_critic(cfg)
    # A subset of the embodiment's cameras is accepted.
    cfg.actor.model.critic.views = {"head": "Head camera"}
    validate_critic(cfg)
    assert list(get_critic_config(cfg.actor.model).views) == ["head"]


def test_mixed_critic_uses_widest_state_and_per_embodiment_views(monkeypatch):
    import torch
    from _fakes.qwen_critic import TinyBackbone, TinyProcessor

    from rehearsal.critics.qwen.model import QwenDistributionalCritic

    def load(config, dtype):
        return QwenDistributionalCritic(
            config, TinyBackbone().to(dtype), TinyProcessor()
        )

    monkeypatch.setattr(QwenDistributionalCritic, "from_local_checkpoint", load)
    cfg = compose_mixed()
    cfg.actor.seed = 97
    model = policy_model_cfg(EmbodimentConfigs(resolve_config(cfg)))
    critic = critic_backend(model).build(model, torch.float32)
    assert critic.critic_config.state_dim == 14
    assert critic.max_views == 3
    bajie = critic.embodiments["bajie"]
    aloha = critic.embodiments["realworld"]
    assert critic.critic_config.init_seed == bajie.init_seed == aloha.init_seed == 97
    assert bajie.state_dim == 11 and list(bajie.views) == ["head", "right_wrist"]
    assert aloha.state_dim == 14 and list(aloha.views) == list(VIEWS)


def test_critic_has_no_vllm_inference_backend(aloha_config_factory, tmp_path):
    path = local_qwen_assets(tmp_path / "qwen")
    cfg = aloha_config_factory(
        overrides=[
            "actor.model.critic.type=qwen_distributional",
            f"actor.model.critic.model_path={path}",
            "+actor.model.critic.inference_backend=local_vllm",
        ]
    )
    with pytest.raises(ValueError, match="inference_backend"):
        validate_critic(cfg)
