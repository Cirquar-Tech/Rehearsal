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

"""Public component groups agree on views, assets and interfaces."""

from pathlib import Path

import pytest
from _fakes.recipe import compose_case, server_options
from omegaconf import OmegaConf

from rehearsal.embodiment_config import EmbodimentConfigs, resolve_config
from rehearsal.examples import compose_example
from rehearsal.rewards.config import normalize_reward_model_cfg
from rehearsal.rewards.sparse import load_sparse_protocol


@pytest.mark.parametrize(
    "robot", ["robocasa", "robodojo", "realworld", "bajie", "unitree"]
)
@pytest.mark.parametrize("kind", ["sparse", "rubric"])
def test_non_toy_groups_need_an_external_protocol(robot, kind):
    cfg = EmbodimentConfigs(
        resolve_config(
            compose_example("robodojo/toy", [f"reward_model={robot}_{kind}"])
        )
    ).first
    assert OmegaConf.is_missing(cfg.reward_model, "protocol")
    with pytest.raises(ValueError, match=r"reward_model\.protocol"):
        normalize_reward_model_cfg(cfg)


@pytest.mark.parametrize(
    ("body", "directory", "filename", "domain"),
    [
        ("robodojo", "robodojo", "ARX-X5.urdf", "robodojo_arx_x5"),
        ("aloha", "aloha", "ARX-X5.urdf", "aloha_arx_x5"),
        ("bajie", "bajie", "BAJIE.urdf", "bajie"),
        ("unitree", "unitree", "Unitree-G1-D.urdf", "unitree_g1d_dex1"),
    ],
)
def test_saros_robot_assets_and_domains(body, directory, filename, domain):
    cfg = compose_case(body, wm="saros")
    model = cfg.world_model_env.model
    assert model.domain == domain
    path = Path(model[f"{cfg.env.train.env_type}_urdf_path"])
    assert path == Path(cfg.paths.model_root) / directory / filename


def test_realworld_composes_its_data_and_models():
    cfg = compose_case("aloha")
    data = cfg.offline_data
    assert set(data.tasks) == set(data.task_sources)
    assert {s.directory for s in data.task_sources.handover} == {"demo", "rollout"}
    assert cfg.env.train.max_episode_steps == 0
    assert cfg.actor.model.embodiment == "_fakes.policy_configs:realworld"
    assert "policy_image_preprocessing" not in cfg.world_model_env
    assert dict(cfg.actor.model.openpi.cameras) == {
        "observation/image": "head",
        "observation/wrist_image": "left_wrist",
        "observation/extra_view_image": "right_wrist",
    }
    assert list(cfg.actor.model.openpi.image_resolution) == [224, 224]
    assert cfg.world_model_env.model.embodiment == "aloha_realworld_v1"
    assert (
        cfg.world_model_env.model.realworld_policy_state_source
        == "predicted_native_joint14_v1"
    )
    assert cfg.runner.resume_dir is None
    assert not cfg.runner.eval_at_start and cfg.runner.imagined_eval_interval == 0


def test_realworld_keeps_frozen_saros_contract():
    cfg = compose_case("aloha")
    model = cfg.world_model_env.model
    assert cfg.seed == 42
    assert cfg.env.train.env_type == "realworld"
    assert model.model_type == "saros"
    assert "wan_impl" not in model and "wan_pipeline" not in model
    assert str(model.init_checkpoint).endswith("aloha/saros/model.safetensors")
    assert str(model.saros_config_path).endswith("saros_config.json")
    assert model.image_size == [240, 320]
    assert cfg.offline_data.native_view_size == [480, 640]
    assert "view_size" not in cfg.offline_data
    assert "image_preprocessing" not in cfg.offline_data
    protocol = load_sparse_protocol(cfg.reward_model.protocol)
    assert protocol.images.cameras == ("head", "left_wrist", "right_wrist")
    assert model.embodiment == "aloha_realworld_v1"
    assert model.realworld_policy_state_source == "predicted_native_joint14_v1"
    assert model.num_inference_steps == 50
    assert model.sigma_shift == 5.0
    assert model.seed == 0
    assert cfg.world_model.condition_length == 5
    assert cfg.world_model.target_length == 20
    assert "reward" not in cfg.world_model
    assert cfg.reward_model.type == "sparse"
    # The colocated preset releases the weights outside scoring.
    options = OmegaConf.to_container(cfg.reward_model.server.options)
    assert options == server_options("sparse", release_weights=True)
    assert cfg.reward_model.inference_micro_batch_size == 20
    assert protocol.frames == "all"
    assert cfg.reward_model.reward == "binary"
    assert protocol.images.swap_red_blue is False
    assert cfg.algorithm.bootstrap_on_truncation is False
    assert "world_model_trainer" not in cfg and "reward_model_trainer" not in cfg
    assert "buffer" not in cfg
    assert cfg.actor.model.num_steps == 5
    assert cfg.actor.model.openpi.noise_level == 0.5
    assert cfg.runner.save_interval > 0


def test_ppo_and_sparse_reward_groups_are_compatible():
    cfg = compose_case("aloha")
    assert cfg.algorithm.advantage_fn == "rehearsal.training.advantages:gae"
    assert cfg.algorithm.group_size == 1 and cfg.algorithm.get("grpo") is None
    assert cfg.algorithm.gamma == 0.99 and cfg.algorithm.gae_lambda == 0.95
    assert cfg.algorithm.normalize_advantages is True
    assert (
        cfg.actor.model.add_value_head and cfg.actor.model.openpi.discrete_state_input
    )
    assert cfg.actor.model.openpi.ignore_last is True
    assert cfg.world_model.inference_micro_batch_size == 4
    assert cfg.reward_model.type == "sparse"
    assert cfg.reward_model.inference_micro_batch_size == 20
    protocol = load_sparse_protocol(cfg.reward_model.protocol)
    assert protocol.prompt.chat_template_kwargs == {"enable_thinking": False}
    assert cfg.reward_model.success_threshold == 0.5
    assert protocol.terminate_on_success
    assert cfg.offline_data.windows_path is None
    assert cfg.offline_data.sampling == "uniform_anchors"


def test_saros_allows_explicit_asset_overrides():
    cfg = compose_case(
        "aloha",
        overrides=[
            "paths.realworld.urdf=/your/path/arm.urdf",
            "paths.realworld.world_model=/your/path/saros/model.safetensors",
            "paths.realworld.saros_config=/your/path/saros/saros_config.json",
        ],
    )
    assert cfg.world_model_env.model.realworld_urdf_path == "/your/path/arm.urdf"
    assert (
        cfg.world_model_env.model.init_checkpoint
        == "/your/path/saros/model.safetensors"
    )
    assert (
        cfg.world_model_env.model.saros_config_path
        == "/your/path/saros/saros_config.json"
    )
