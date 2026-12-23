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

"""Training and rollout launchers with fake Ray and training processes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from _fakes.recipe import CONFIGS, compose_case, named_run
from _fakes.reward_protocols import protocol_path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

from rehearsal import examples
from rehearsal.cli import launch, ray_session
from rehearsal.cli.train import run_training
from rehearsal.embodiment_config import EmbodimentConfigs, resolve_config, save_configs

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def isolated_environment():
    """The launcher mutates os.environ for its children; restore it per test."""
    saved = dict(os.environ)
    for key in list(os.environ):
        if key.startswith("REHEARSAL_"):
            del os.environ[key]
    for key in ("RAY_ADDRESS", "RUN_TAG"):
        os.environ.pop(key, None)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.mark.parametrize(
    "key,value",
    [
        ("advantage_fn", "not_a_path"),
        ("advantage_fn", "missing_algorithm_module:estimate"),
        ("advantage_fn", "math:pi"),
        ("policy_loss_fn", "torch:function_that_does_not_exist"),
        ("policy_loss_fn", []),
        ("clip_ratio_high", "typo"),
        ("clip_ratio_low", "typo"),
    ],
)
def test_invalid_algorithm_setting_fails_before_starting_a_run(
    tmp_path, monkeypatch, key, value
):
    monkeypatch.setattr("rehearsal.cli.train._run", Mock(return_value=[]))
    cfg = named_run(compose_case("robodojo", "grpo"))
    path = tmp_path / "run"
    cfg.runner.logger.log_path = str(path)
    cfg.algorithm[key] = value
    with pytest.raises(ValueError, match=f"algorithm.{key}"):
        run_training(resolve_config(cfg))
    assert not path.exists()


def test_rollout_saves_configs_once_and_preserves_prior_runs(tmp_path, monkeypatch):
    import ray
    from _fakes.rollout import rollout_cfg

    from rehearsal.cli.rollout import run_rollout
    from rehearsal.ray import deployment
    from rehearsal.ray.pool import LocalWorkers
    from rehearsal.rollout.manager import RolloutManager
    from rehearsal.rollout.worker import RolloutWorker

    def local_manager(cfg, models, *_):
        worker = RolloutWorker(cfg, models=models, rank=0)
        return RolloutManager(cfg, LocalWorkers([worker]))

    monkeypatch.setattr(ray_session, "init_ray", Mock())
    monkeypatch.setattr(ray, "cluster_resources", lambda: {})
    monkeypatch.setattr(ray, "shutdown", Mock())
    monkeypatch.setattr(deployment, "layout", Mock())
    monkeypatch.setattr(deployment, "rollout_groups", local_manager)
    monkeypatch.setattr(deployment, "write_deployment", Mock())
    save = Mock(wraps=save_configs)
    monkeypatch.setattr("rehearsal.embodiment_config.save_configs", save)

    out = tmp_path / "rollouts"
    cfg = rollout_cfg(tmp_path, steps=2, save={"dir": str(out)})
    models = "_fakes.rollout:build_models"
    history = run_rollout(cfg, models=models)
    assert [row["step"] for row in history] == [0, 1]
    save.assert_called_once_with(cfg, out)
    configs = [out / "config.yaml", out / "config.realworld.yaml"]
    original = [path.read_bytes() for path in configs]

    cfg.seed += 1
    with pytest.raises(FileExistsError, match="step_000000"):
        run_rollout(cfg, models=models)
    assert [path.read_bytes() for path in configs] == original


def test_toy_is_the_default_and_can_be_discovered():
    assert launch.DEFAULT_RECIPE == "robodojo/toy"
    assert launch.DEFAULT_RECIPE in examples.example_names()


def test_user_example_is_discovered_and_composed(tmp_path, monkeypatch, fake_ray):
    (tmp_path / "private").mkdir()
    (tmp_path / "private/run.yaml").write_text(
        "# @package _global_\n"
        "defaults: [/base, _self_]\n"
        "embodiments: {sample: {env: {train: {env_type: sample}}}}\n"
        "cluster: {num_nodes: 1}\n"
        "runner: {logger: {experiment_name: local_run}}\n"
    )
    monkeypatch.setattr(examples, "EXAMPLES", tmp_path)
    assert examples.example_names() == ["private/run"]
    assert launch.main(["--config", "private/run", "runner.max_epochs=5"]) == 0
    _, launched = fake_ray
    ((name, overrides, log_dir, _),) = launched
    assert name == "private/run" and overrides == ["runner.max_epochs=5"]
    assert log_dir.name == "local_run-launch-test"


def test_check_config_resolves_overrides_without_ray_or_training(fake_ray, capsys):
    calls, launched = fake_ray
    os.environ["RAY_ADDRESS"] = "external-head:6379"
    args = [
        "--check-config",
        "cluster.num_nodes=2",
        "embodiments.robodojo.offline_data.tasks=[stack_blocks]",
    ]
    assert launch.main(args) == 0
    result = capsys.readouterr().out
    assert "${" not in result
    configs = OmegaConf.create(result)
    assert set(configs.embodiments) == {"robodojo"}
    cfg = configs.embodiments.robodojo
    assert configs.cluster.num_nodes == 2
    assert cfg.env.train.env_type == "robodojo"
    assert cfg.offline_data.tasks == ["stack_blocks"]
    assert configs.runner.logger.experiment_name == "robodojo_toy"
    assert calls() == "" and launched == []


def test_check_config_requires_named_members(capsys):
    assert launch.check_config(compose_case("robodojo")) == 2
    result = capsys.readouterr()
    assert result.out == ""
    assert "embodiments" in result.err


def test_check_config_reports_missing_plugin_paths(fake_ray, capsys):
    calls, launched = fake_ray
    assert launch.main(["--check-config", "wm=custom", "reward_model=custom"]) == 2
    result = capsys.readouterr()
    assert result.out == ""
    assert "Missing config values" in result.err
    assert "world_model_env.model.model_type" in result.err
    assert "reward_model.type" in result.err
    assert calls() == "" and launched == []


def test_check_config_resolves_custom_plugins_without_importing_them(fake_ray, capsys):
    calls, launched = fake_ray
    overrides = [
        "wm=custom",
        "world_model_env.model.model_type=my_plugins.wm:Backend",
        "reward_model=custom",
        "reward_model.type=my_plugins.reward:Backend",
    ]
    assert launch.main(["--check-config", *overrides]) == 0
    cfg = OmegaConf.create(capsys.readouterr().out).embodiments.robodojo
    assert cfg.world_model_env.model.model_type == "my_plugins.wm:Backend"
    assert cfg.reward_model.type == "my_plugins.reward:Backend"
    assert calls() == "" and launched == []


def test_check_config_reports_missing_interpolation_target(fake_ray, capsys):
    calls, launched = fake_ray
    assert launch.main(["--check-config", "runner.logger.experiment_name=???"]) == 2
    result = capsys.readouterr()
    assert result.out == ""
    assert "runner.logger.experiment_name" in result.err
    assert "Traceback" not in result.err
    assert calls() == "" and launched == []


@pytest.mark.parametrize("backend", ["cosmos", "gigaworld"])
def test_shared_plugin_template_survives_save_and_reload(backend, tmp_path, capsys):
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.1"):
        cfg = compose(
            config_name="base",
            overrides=[
                "+embodiment@embodiments.realworld=aloha_realworld",
                "+embodiment@embodiments.robodojo=robodojo",
                f"+wm={backend}",
                "+algorithm=grpo",
                "runner.logger.experiment_name=mixed",
                "runner.logger.log_path=logs/mixed",
                "world_model_env.model.embodiment=${env.train.env_type}",
                "+embodiments.realworld.actor.model.embodiment=_fakes.policy_configs:realworld",
                "embodiments.realworld.offline_data.tasks=[handover]",
                "embodiments.realworld.offline_data.task_sources={handover:[]}",
                "embodiments.robodojo.offline_data.tasks=[stack_bowls]",
                "embodiments.robodojo.actor.model.model_path=${paths.realworld.policy}",
            ],
        )
    if backend == "gigaworld":
        cfg.world_model_env.model.domain = "robodojo_arx_x5"
        with open_dict(cfg.embodiments.realworld.world_model_env.model):
            cfg.embodiments.realworld.world_model_env.model.domain = "aloha_arx_x5"
    # The common template also applies when a robot has no local WM section.
    with open_dict(cfg.embodiments.robodojo):
        del cfg.embodiments.robodojo.world_model_env
    assert launch.check_config(cfg) == 0
    checked = OmegaConf.create(capsys.readouterr().out)
    before = OmegaConf.to_container(cfg, resolve=False)
    path = tmp_path / "config.yaml"
    save_configs(resolve_config(cfg), tmp_path)
    assert OmegaConf.to_container(cfg, resolve=False) == before
    saved = OmegaConf.load(path)
    assert saved == checked
    assert "model" not in saved.rollout
    for name, sub in EmbodimentConfigs(saved).items():
        assert sub.world_model_env.model.embodiment == name
        assert sub.rollout.model.model_path == saved.paths.realworld.policy
        assert sub == OmegaConf.load(tmp_path / f"config.{name}.yaml")


def test_check_config_resolves_each_embodiment_in_a_mixed_run(
    monkeypatch, fake_ray, capsys
):
    calls, launched = fake_ray
    monkeypatch.setattr(examples, "EXAMPLES", ROOT / "tests/fixtures")
    args = ["--check-config", "--config", "mixed/aloha_bajie", "runner.max_epochs=2"]
    args.extend(
        [
            "actor.micro_batch_size=${actor.model.action_dim}",
            "+rollout.context.source_args.camera_count=${world_model.num_images_in_input}",
        ]
    )
    assert launch.main(args) == 2
    errors = capsys.readouterr().err
    for name in ("realworld", "bajie"):
        assert f"{name}.reward_model.protocol" in errors
        args.append(
            f"embodiments.{name}.reward_model.protocol={protocol_path(name, 'sparse')}"
        )
    assert launch.main(args) == 0
    result = capsys.readouterr().out
    assert "${" not in result
    configs = OmegaConf.create(result)
    assert set(configs.embodiments) == {"realworld", "bajie"}
    assert configs.runner.max_epochs == 2
    assert configs.actor.micro_batch_size == 7
    for name, dim in (("realworld", 14), ("bajie", 11)):
        cfg = configs.embodiments[name]
        assert cfg.env.train.env_type == name
        assert cfg.actor.model.action_dim == dim
        assert cfg.rollout.context.source_args.camera_count == (
            2 if name == "bajie" else 3
        )
        assert cfg.rollout.model.model_path == cfg.actor.model.model_path
        assert cfg.reward_model.protocol == protocol_path(name, "sparse")
    assert calls() == "" and launched == []


@pytest.mark.parametrize(
    ("argv", "recipe", "overrides"),
    [
        ([], "robodojo/toy", []),
        (["--config", "private/run"], "private/run", []),
        (["--config", "x", "a=1", "+b=2", "~c"], "x", ["a=1", "+b=2", "~c"]),
        (["--config", "x", "--", "--weird=1"], "x", ["--weird=1"]),
    ],
)
def test_arguments_are_an_example_and_overrides(argv, recipe, overrides):
    args = launch.parse_args(argv)
    assert (args.recipe, args.overrides) == (recipe, overrides)


def test_a_bare_name_is_not_an_override():
    with pytest.raises(SystemExit):
        launch.parse_args(["private/run"])


@pytest.mark.parametrize("name", ["missing", "robodojo/missing"])
def test_unknown_example_exits_before_any_composition(capsys, monkeypatch, name):
    monkeypatch.setattr(
        launch, "compose_example", lambda *args: pytest.fail("composed")
    )
    assert launch.main(["--config", name]) == 2
    assert f"Unknown example: {name}" in capsys.readouterr().err


@pytest.fixture
def fake_ray(tmp_path, monkeypatch):
    """A ray CLI that records calls and reports TEST_ACTIVE_NODES nodes."""
    calls = tmp_path / "ray_calls"
    ray = tmp_path / "bin" / "ray"
    ray.parent.mkdir()
    ray.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >> {calls}\n'
        'printf "Active:\\n %s node_fake\\nPending:\\n 9 node_other\\n" "$TEST_ACTIVE_NODES"\n'
    )
    ray.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(ray.with_name("python")))
    launched = []
    monkeypatch.setattr(
        launch,
        "run_training",
        lambda recipe, overrides, log_dir: (
            launched.append((recipe, overrides, log_dir, os.environ.get("RAY_ADDRESS")))
            or 0
        ),
    )
    os.environ["RUN_TAG"] = "launch-test"
    monkeypatch.setattr(ray_session.time, "sleep", lambda seconds: None)
    clock = iter(range(0, 10**6, 20))
    monkeypatch.setattr(ray_session.time, "monotonic", lambda: next(clock))

    def read_calls():
        return calls.read_text() if calls.exists() else ""

    return read_calls, launched


@pytest.mark.parametrize(
    ("overrides", "nodes"),
    [
        ([], 1),
        (["cluster.num_nodes=2"], 2),
        (["cluster.num_nodes=3", "cluster.num_nodes=1"], 1),
    ],
)
def test_only_a_one_node_example_runs_without_a_cluster(
    fake_ray, capsys, overrides, nodes
):
    calls, launched = fake_ray
    status = launch.main(overrides)
    assert calls() == ""
    if nodes == 1:
        # The training process starts a cluster of its own.
        assert status == 0
        assert [(r, o, address) for r, o, _, address in launched] == [
            (launch.DEFAULT_RECIPE, overrides, None)
        ]
    else:
        assert status == 1 and launched == []
        assert f"requires {nodes} Ray nodes" in capsys.readouterr().err


@pytest.mark.parametrize("available", [3, 4])
def test_external_ray_must_have_every_recipe_node(fake_ray, capsys, available):
    calls, launched = fake_ray
    os.environ.update(
        {"RAY_ADDRESS": "external-head:6379", "TEST_ACTIVE_NODES": str(available)}
    )
    status = launch.main(["cluster.num_nodes=4"])
    if available == 4:
        assert calls() == "status --address=external-head:6379\n"
        assert status == 0 and launched[0][3] == "external-head:6379"
    else:
        assert status == 1 and launched == []
        assert (
            "Ray has 3 active node(s), but the recipe requires 4"
            in capsys.readouterr().err
        )


def test_logs_default_to_the_experiment_and_run_tag(fake_ray):
    _, launched = fake_ray
    assert launch.main(["--config", launch.DEFAULT_RECIPE]) == 0
    ((_, _, log_dir, _),) = launched
    assert log_dir == Path("logs/robodojo_toy-launch-test").absolute()


def test_ray_status_counts_only_active_nodes():
    status = "Active:\n 2 node_a\n 1 node_b\nPending:\n 5 node_c\nRecent failures:\n"
    assert ray_session.active_nodes(status) == 3
    assert ray_session.active_nodes("no cluster") == 0


def test_training_records_command_log_and_environment(tmp_path, monkeypatch, capsys):
    python = tmp_path / "python"
    python.write_text('#!/usr/bin/env bash\nprintf "argv=%s\\n" "$*"\nexit 3\n')
    python.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(python))
    logs = tmp_path / "logs"
    assert launch.run_training("recipe-x", ["a=1"], logs) == 3
    environment = json.loads((logs / "environment.json").read_text())
    assert set(environment) == {"python", "platform", "rehearsal", "distributions"}
    assert environment["python"]["executable"] == str(python)
    assert "omegaconf" in {name.lower() for name in environment["distributions"]}
    command = (logs / "command.sh").read_text()
    assert (
        f"-m rehearsal.cli.train --config-dir {ROOT / 'examples'} "
        f"--config-name recipe-x a=1 runner.logger.log_path={logs}"
    ) in command
    run_log = (logs / "run.log").read_text()
    assert run_log in capsys.readouterr().out


def test_train_sh_requires_an_executable_runtime(tmp_path):
    result = subprocess.run(
        ["bash", str(ROOT / "train.sh"), "--help"],
        env={"PATH": os.defpath, "REHEARSAL_VENV": str(tmp_path / "missing")},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "REHEARSAL runtime Python is not executable" in result.stderr


def test_train_sh_runs_its_own_checkout(tmp_path):
    python = tmp_path / "venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/usr/bin/env bash\nprintf "%s|%s\\n" "$PYTHONPATH" "$*"\n')
    python.chmod(0o755)
    result = subprocess.run(
        ["bash", str(ROOT / "train.sh"), "--config", "x", "a=1"],
        env={"PATH": os.defpath, "REHEARSAL_VENV": str(tmp_path / "venv")},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == f"{ROOT}|-m rehearsal.cli.launch --config x a=1\n"
