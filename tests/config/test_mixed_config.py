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

"""A run over several embodiments: composition, derived configs and the
run-level checks, on the test-only Aloha + BAJIE recipe."""

from pathlib import Path

import pytest
from _fakes.mixed import compose_mixed, prepared_mixed_recipe
from _fakes.recipe import compose_case, named_run
from _fakes.reward_protocols import protocol_path
from omegaconf import OmegaConf, open_dict

from rehearsal.config import validate_model_based_cfg
from rehearsal.embodiment_config import (
    EmbodimentConfigs,
    policy_model_cfg,
    resolve_config,
    save_configs,
)
from rehearsal.policies import get_policy_backend
from rehearsal.rewards import SRTSpec
from rehearsal.rewards.config import validate_shared_reward
from rehearsal.rewards.sglang.serve import (
    run_server_section,
    server_arguments,
)
from rehearsal.rollout.worker import RolloutWorker, rollout_options
from rehearsal.world_models import get_world_model_backend


def test_each_overlay_composes_under_its_embodiment():
    cfg = compose_mixed()
    robots = EmbodimentConfigs(resolve_config(cfg))
    assert robots.multiple and robots.names == ("bajie", "realworld")
    realworld, bajie = cfg.embodiments.realworld, cfg.embodiments.bajie
    # The overlays' _global_ header gives way to the defaults-list package.
    assert realworld.env.train.env_type == "realworld"
    assert bajie.world_model_env.model.domain == "bajie"
    assert realworld.actor.model.embodiment == ("_fakes.policy_configs:realworld")
    # Each reward model's own protocol and checkpoint under its embodiment;
    # the sparse group's shared serving settings in the run's reward_model.
    assert bajie.reward_model.protocol == protocol_path("bajie", "sparse")
    assert set(bajie.reward_model) == {"protocol", "model"}
    assert cfg.reward_model.type == "sparse"
    assert OmegaConf.is_missing(cfg.reward_model, "protocol")
    # Nothing outside embodiments names an embodiment.
    assert OmegaConf.is_missing(cfg.env.train, "env_type")


def test_each_member_resolves_its_own_interpolations():
    cfg = compose_mixed()
    robots = EmbodimentConfigs(resolve_config(cfg))
    bajie = robots["bajie"]
    assert "embodiments" not in bajie
    assert OmegaConf.is_struct(bajie)
    assert bajie.env.train.env_type == "bajie"
    # Interpolations resolve in the embodiment's own config.
    assert bajie.offline_data.image_size == [240, 320]
    assert bajie.offline_data.root == str(Path(cfg.paths.bajie.data).absolute())
    assert bajie.reward_model.type == "sparse"
    assert bajie.reward_model.protocol == protocol_path("bajie", "sparse")
    assert bajie.reward_model.server == cfg.reward_model.server
    realworld = robots["realworld"]
    assert realworld.world_model.num_images_in_input == 3
    assert bajie.world_model.num_images_in_input == 2
    # Only model parameters resolve in the member scope.
    assert bajie.algorithm == cfg.algorithm
    assert bajie.rollout.services == cfg.rollout.services
    assert bajie.rollout.model.model_path == str(
        Path(cfg.paths.bajie.policy).absolute()
    )
    # Derived configs are copies.
    bajie.algorithm.update_epoch = 7
    assert cfg.algorithm.update_epoch != 7
    assert list(robots) == ["bajie", "realworld"]


def test_one_member_uses_the_same_mapping_and_single_backend():
    cfg = resolve_config(named_run(compose_case("bajie")))
    robots = EmbodimentConfigs(cfg)
    assert not robots.multiple
    assert robots.names == ("bajie",)
    assert robots.first is robots["bajie"]
    assert "embodiments" not in robots.first
    policy = policy_model_cfg(EmbodimentConfigs(cfg))
    assert list(policy.embodiments) == ["bajie"]
    assert policy.embodiments.bajie.embodiment == robots.first.actor.model.embodiment
    section, shape = run_server_section(cfg)
    assert section == robots.first.reward_model and shape == SRTSpec(
        2, fp32_lm_head=True
    )


@pytest.mark.parametrize("embodiments", [None, {}, []])
def test_a_run_requires_a_nonempty_mapping_of_members(embodiments):
    cfg = compose_case("bajie")
    if embodiments is not None:
        with open_dict(cfg):
            cfg.embodiments = embodiments
    with pytest.raises(ValueError, match="embodiments"):
        validate_model_based_cfg(cfg)


def test_the_mixed_recipe_validates_every_embodiment(tmp_path, monkeypatch):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    cfg = validate_model_based_cfg(cfg)
    saved = tmp_path / "config.yaml"
    OmegaConf.save(cfg, saved)
    cfg = OmegaConf.load(saved)
    cfg = validate_model_based_cfg(cfg)
    # Protocol normalization on the driver survives worker-side derivation.
    for sub in EmbodimentConfigs(cfg).values():
        assert Path(sub.reward_model.protocol).is_absolute()
    model = policy_model_cfg(EmbodimentConfigs(cfg))
    # The first embodiment's actor.model, with every embodiment's own.
    assert model.embodiment == "_fakes.policy_configs:bajie"
    assert {name: sub.action_dim for name, sub in model.embodiments.items()} == {
        "bajie": 11,
        "realworld": 14,
    }
    assert model.embodiments.realworld.embodiment == ("_fakes.policy_configs:realworld")


def test_rollout_options_resolve_templates_in_each_robot(tmp_path, monkeypatch):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    # Only the overlays provide a critic image size. The chunk budgets differ.
    cfg.world_model_env.model.image_size = "${actor.model.critic.image_size}"
    cfg.env.train.max_imagined_chunks_per_episode = "${world_model.num_images_in_input}"
    for robot in cfg.embodiments.values():
        with open_dict(robot.world_model_env.model):
            del robot.world_model_env.model.image_size

    checked = resolve_config(cfg).embodiments
    cfg = validate_model_based_cfg(cfg)
    saved = tmp_path / "config.yaml"
    OmegaConf.save(cfg, saved)
    worker = RolloutWorker(cfg, rank=0)
    try:
        options = worker.options.embodiments
    finally:
        worker.shutdown()
    assert options == rollout_options(OmegaConf.load(saved)).embodiments
    assert options.keys() == checked.keys()
    for name, sub in checked.items():
        assert options[name].video_view_size == tuple(
            sub["actor"]["model"]["critic"]["image_size"]
        )
        assert options[name].max_chunks == sub["world_model"]["num_images_in_input"]


def test_one_reward_server_serves_every_protocol(tmp_path, monkeypatch):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    cfg = resolve_config(cfg)
    sections = [sub.reward_model for sub in EmbodimentConfigs(cfg).values()]
    assert [Path(s.protocol).stem for s in sections] == [
        "fixture_bajie_sparse",
        "fixture_realworld_sparse",
    ]
    section, shape = run_server_section(cfg)
    assert section == sections[0]
    # BAJIE sends two views a frame, Aloha three.
    assert shape == SRTSpec(3, fp32_lm_head=True)
    arguments = server_arguments(section, host="h", port=1, shape=shape)
    limit = arguments[arguments.index("--limit-mm-data-per-request") + 1]
    assert limit == '{"image": 3}'


def _set(cfg, key, value):
    OmegaConf.update(cfg, key, value, force_add=True)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        (
            "embodiments.bajie.world_model_env.model.vae_path",
            "other_vae",
            r"One Saros engine serves every embodiment.*vae_path",
        ),
        (
            "embodiments.bajie.world_model_env.model.serving.compile",
            False,
            r"differ in \['world_model_env.model.serving'\]",
        ),
        (
            "embodiments.realworld.actor.model.openpi.noise_level",
            0.3,
            r"One policy serves every embodiment.*openpi.noise_level",
        ),
        (
            "embodiments.bajie.actor.model.critic.image_size",
            [256, 256],
            r"critic.image_size",
        ),
        (
            "embodiments.bajie.reward_model.inference_micro_batch_size",
            4,
            r"One reward model scores every embodiment.*inference_micro_batch_size",
        ),
        ("runner.eval_at_start", True, "no simulator evaluation"),
        ("embodiments.bajie.algorithm.update_epoch", 2, r"run's \['algorithm'\]"),
        ("embodiments.bajie.world_model.seed", 23, r"world_model.seed"),
        (
            "embodiments.bajie.world_model_env.total_num_envs",
            16,
            r"world_model_env.total_num_envs",
        ),
        (
            "embodiments.bajie.world_model.inference_micro_batch_size",
            123,
            r"inference_micro_batch_size",
        ),
        ("embodiments.bajie.world_model_env.model.precision", "float32", r"precision"),
        ("embodiments.bajie.actor.optim.lr", 1.0, r"run's \['actor.optim'\]"),
    ],
)
def test_a_run_over_several_embodiments_shares_its_models(
    tmp_path, monkeypatch, key, value, message
):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    if key.endswith("vae_path"):
        # Another VAE that exists: the embodiment's own checks pass.
        (tmp_path / value).mkdir()
        (tmp_path / value / "config.json").write_text("{}")
        value = str(tmp_path / value)
    _set(cfg, key, value)
    with pytest.raises(ValueError, match=message):
        validate_model_based_cfg(cfg)


def test_the_policy_checkpoint_is_one(tmp_path, monkeypatch):
    from _fakes.mixed import mixed_policy_assets

    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    cfg.embodiments.bajie.actor.model.model_path = mixed_policy_assets(
        tmp_path / "other_policy"
    )
    with pytest.raises(ValueError, match=r"actor.model.*model_path"):
        validate_model_based_cfg(cfg)


@pytest.mark.parametrize("name", ["bajie", "realworld"])
def test_missing_openpi_config_identifies_the_embodiment(tmp_path, monkeypatch, name):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    cfg.embodiments[name].actor.model.embodiment = None
    with pytest.raises(ValueError, match=f"embodiments.{name}.actor.model.embodiment"):
        validate_model_based_cfg(cfg)


def test_rollout_checkpoint_needs_every_embodiments_statistics(tmp_path, monkeypatch):
    from _fakes.mixed import mixed_policy_assets

    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    root = tmp_path / "rollout"
    cfg.rollout.model.model_path = mixed_policy_assets(root)
    (root / "assets/test_realworld/norm_stats.json").unlink()
    with pytest.raises(FileNotFoundError, match="rollout/assets/test_realworld"):
        validate_model_based_cfg(cfg)


def test_an_entry_is_named_after_its_embodiment(tmp_path, monkeypatch):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    OmegaConf.set_struct(cfg, False)
    cfg.embodiments.aloha = cfg.embodiments.pop("realworld")
    with pytest.raises(ValueError, match="named after its embodiment"):
        validate_model_based_cfg(cfg)


def test_every_embodiment_passes_its_own_checks(tmp_path, monkeypatch):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    cfg.embodiments.bajie.world_model.num_images_in_input = 3
    with pytest.raises(ValueError, match="every configured view"):
        validate_model_based_cfg(cfg)


def test_a_custom_world_model_serves_one_embodiment_by_default():
    backend = "_fakes.plugins:CounterBackend"
    with pytest.raises(ValueError, match="serves one embodiment per run"):
        get_world_model_backend(backend).validate_embodiments({"a": {}, "b": {}})


def test_a_policy_backend_serves_one_embodiment_per_run_by_default():
    backend = get_policy_backend("_fakes.toy_policy:ToyBackend")
    with pytest.raises(ValueError, match="serves one embodiment per run"):
        backend.validate_embodiments({"a": {}, "b": {}})


def test_reward_models_of_one_run_share_the_server(tmp_path, monkeypatch):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    cfgs = EmbodimentConfigs(resolve_config(cfg))
    validate_shared_reward(cfgs)
    cfgs["realworld"].reward_model.max_length = 4096
    with pytest.raises(ValueError, match=r"differs in \['max_length'\]"):
        validate_shared_reward(cfgs)


@pytest.mark.parametrize(
    "overrides",
    [
        ["algorithm=grpo"],
        ["algorithm=sequence_advantage"],
    ],
    ids=["grpo", "sequence_advantage"],
)
def test_every_algorithm_validates_over_several_embodiments(
    tmp_path, monkeypatch, overrides
):
    cfg = prepared_mixed_recipe(tmp_path, monkeypatch, overrides)
    assert (
        validate_model_based_cfg(cfg).algorithm.advantage_fn
        == cfg.algorithm.advantage_fn
    )


def test_a_world_model_of_one_embodiment_per_run_refuses_a_mixed_run(
    tmp_path, monkeypatch
):
    from rehearsal.core.world_model import WorldModelBackend
    from rehearsal.world_models.saros.backend import SarosBackend

    cfg = prepared_mixed_recipe(tmp_path, monkeypatch)
    # Each member is valid on its own. Only the shared engine is unsupported.
    monkeypatch.setattr(
        SarosBackend, "validate_embodiments", WorldModelBackend.validate_embodiments
    )
    with pytest.raises(ValueError, match="world model serves one embodiment"):
        validate_model_based_cfg(cfg)


def test_resolve_freezes_run_fields_before_merging_members(tmp_path):
    from rehearsal.training.loop import loop_options

    raw = compose_mixed(overrides=["runner.logger.log_path=logs/mixed"])
    raw.runner.max_epochs = "${world_model.num_images_in_input}"
    raw.actor.micro_batch_size = "${actor.model.action_dim}"
    raw.rollout.context.source_args = {
        "camera_count": "${world_model.num_images_in_input}"
    }
    original = OmegaConf.to_container(raw)
    cfg = resolve_config(raw)
    assert OmegaConf.to_container(raw) == original
    assert Path(cfg.runner.logger.log_path) == Path("logs/mixed").absolute()
    assert Path(cfg.paths.model_root).is_absolute()
    assert Path(cfg.paths.data_root).is_absolute()
    assert cfg.runner.max_epochs == 3
    assert loop_options(cfg).micro_batch_rows == 7
    assert "model" not in cfg.actor
    assert "model" not in cfg.rollout
    assert "source_args" not in cfg.rollout.context
    assert "offline_data" not in cfg
    assert set(cfg.world_model) == {"seed"}
    assert set(cfg.world_model_env) == {"total_num_envs"}
    assert list(cfg.embodiments) == ["bajie", "realworld"]
    assert "${" not in OmegaConf.to_yaml(cfg)
    save_configs(cfg, tmp_path)
    saved = OmegaConf.load(tmp_path / "config.yaml")
    assert saved == cfg == resolve_config(saved)
    for name, width, cameras in (("bajie", 11, 2), ("realworld", 14, 3)):
        entry = cfg.embodiments[name]
        assert set(entry.actor) == {"model"}
        assert entry.actor.model.openpi.action_env_dim == width
        assert entry.rollout.context.source_args.camera_count == cameras
        member = EmbodimentConfigs(saved)[name]
        assert member.actor.micro_batch_size == 7
        assert member.runner.max_epochs == 3
        assert member.rollout.context.source_args.camera_count == cameras
        assert member == OmegaConf.load(tmp_path / f"config.{name}.yaml")


@pytest.mark.parametrize("mixed", [False, True])
def test_saved_run_and_member_files_agree(tmp_path, mixed):
    from rehearsal.examples import compose_example

    overrides = ["runner.logger.log_path=logs/example"]
    raw = (
        compose_mixed(overrides=overrides)
        if mixed
        else compose_example("robodojo/toy", overrides)
    )
    cfg = resolve_config(raw)
    directory = tmp_path / "run"
    save_configs(cfg, directory)
    assert OmegaConf.load(directory / "config.yaml") == cfg
    for name, member in EmbodimentConfigs(cfg).items():
        assert OmegaConf.load(directory / f"config.{name}.yaml") == member


def test_only_member_fields_can_override_rollout_settings():
    raw = compose_mixed()
    _set(raw, "embodiments.bajie.rollout.context.sampler", "task_uniform")
    with pytest.raises(ValueError, match="rollout.context.sampler"):
        resolve_config(raw)


def test_member_can_override_source_defaults_with_falsy_values():
    raw = compose_mixed()
    raw.rollout.context.source_args = {"limit": 2, "active": True, "label": "all"}
    _set(
        raw,
        "embodiments.bajie.rollout.context.source_args",
        {"limit": 0, "active": False, "label": None},
    )
    cfg = resolve_config(raw)
    assert cfg.embodiments.bajie.rollout.context.source_args == {
        "limit": 0,
        "active": False,
        "label": None,
    }
    assert (
        cfg.embodiments.realworld.rollout.context.source_args
        == raw.rollout.context.source_args
    )


def test_run_can_reference_an_explicit_member_but_never_selects_one_implicitly():
    from omegaconf.errors import InterpolationToMissingValueError

    raw = compose_mixed()
    raw.runner.logger.experiment_name = (
        "run-${embodiments.realworld.env.train.env_type}"
    )
    cfg = resolve_config(raw)
    assert cfg.runner.logger.experiment_name == "run-realworld"
    assert (
        EmbodimentConfigs(cfg)["bajie"].runner.logger.experiment_name == "run-realworld"
    )
    raw.runner.logger.experiment_name = "run-${env.train.env_type}"
    with pytest.raises(InterpolationToMissingValueError, match="env.train.env_type"):
        resolve_config(raw)
