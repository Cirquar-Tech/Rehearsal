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

"""Check Git ignore rules, lint hooks and CI configuration.

The hook and CI checks cover several past failures.

* ``.pre-commit-config.yaml`` pinned ruff ``v0.14.3`` while CI installed
  ``0.16.4``, so a commit could satisfy the hook and fail the gate on a rule the
  hook did not have.
* The ruff hook ran ``--preview --fix``, enabling unstable rules that CI's
  ``select`` set does not check. One ``--all-files`` run rewrote 99 files.
* ``check_missing_init.py`` sat in ``tests/`` for a long time, documented in a
  table and wired into nothing at all.

These are configuration facts, so nothing else in the suite would notice them.
The configs are parsed as YAML rather than grepped, so a mention in a comment
cannot satisfy an assertion.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

# tests/ is on sys.path via conftest; see tests/_paths.py.
from _paths import REPO_ROOT

_REPO_ROOT = REPO_ROOT
_CI_PATH = _REPO_ROOT / ".github" / "workflows" / "ci.yml"
_PRE_COMMIT_PATH = _REPO_ROOT / ".pre-commit-config.yaml"


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _hook(repo_substring: str, hook_id: str) -> dict[str, Any]:
    for repo in _load(_PRE_COMMIT_PATH)["repos"]:
        if repo_substring not in str(repo.get("repo", "")):
            continue
        for hook in repo["hooks"]:
            if hook.get("id") == hook_id:
                return {**hook, "_rev": repo.get("rev")}
    raise AssertionError(f"no {hook_id!r} hook from a repo matching {repo_substring!r}")


def _ci_run_commands() -> list[str]:
    """Every shell command any CI job runs."""
    commands: list[str] = []
    for job in _load(_CI_PATH)["jobs"].values():
        for step in job.get("steps", []):
            if "run" in step:
                commands.append(str(step["run"]))
    return commands


def test_gitignore_private_files_and_shared_configs(tmp_path: Path) -> None:
    """Exercise Git's matching rules without the developer's own excludes."""
    env = {"HOME": str(tmp_path), "PATH": os.environ["PATH"]}
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, env=env, check=True)
    shutil.copyfile(_REPO_ROOT / ".gitignore", tmp_path / ".gitignore")
    private = [
        "configs/paths/local.yaml",
        "examples/robodojo/local_cluster.yaml",
        "configs/reward_model/protocols/private.yaml",
        ".aws/credentials",
        ".ssh/config",
        "id_ed25519",
        "certs/client.key",
        ".pypirc",
        ".ruff_cache/index",
        "wandb/run/config.yaml",
        "var/run/command.sh",
        "results/robocasa/manifest.json",
        "results/robocasa/recordings/task/episode_000.hdf5",
        "runs/toy/command.sh",
        "checkpoints/global_step_1/actor/model_state_dict/full_weights.pt",
        "rollouts/step_1/_COMMITTED.json",
        "recordings/task/episode_000.hdf5",
        "metrics.jsonl",
        "tensorboard/metadata.json",
        "experiment/events.out.tfevents.123.host",
    ]
    shared = [
        "configs/paths/default.yaml",
        "configs/paths/shared.yaml",
        "examples/robodojo/toy.yaml",
        "examples/robot/demo.yaml",
        "configs/reward_model/protocols/robodojo_toy.yaml",
        "rehearsal/embodiment_config.py",
        "tests/fixtures/results/expected.json",
        "tests/fixtures/saros/goldens.safetensors",
    ]
    ignored = subprocess.check_output(
        ["git", "check-ignore", "--stdin"],
        cwd=tmp_path,
        env=env,
        input="\n".join(private + shared),
        text=True,
    )
    assert ignored.splitlines() == private


def test_ruff_version_matches_between_pre_commit_and_ci() -> None:
    ci_version = _load(_CI_PATH).get("env", {}).get("RUFF_VERSION")
    assert ci_version, "ci.yml must define env.RUFF_VERSION as the single source"

    hook_rev = _hook("ruff-pre-commit", "ruff")["_rev"]
    assert hook_rev, "the ruff hook must pin a rev"

    assert hook_rev.lstrip("v") == str(ci_version), (
        f"ruff hook pins {hook_rev} but CI installs {ci_version}; the hook and "
        "the gate must check the same rules."
    )

    dev = (_REPO_ROOT / "requirements/dev.in").read_text(encoding="utf-8").split()
    assert f"ruff=={ci_version}" in dev, (
        f"requirements/dev.in must pin ruff=={ci_version}, the version CI checks with"
    )


def test_ci_installs_the_pinned_ruff_rather_than_a_literal() -> None:
    """A hard-coded version in the install step is how the skew reappears."""
    installs = [
        cmd for cmd in _ci_run_commands() if "pip install" in cmd and "ruff" in cmd
    ]

    assert installs, "no CI step installs ruff"
    for command in installs:
        assert "${RUFF_VERSION}" in command, command


def test_ruff_hook_does_not_enable_preview_rules() -> None:
    """Preview rules are not in CI's select set, so fixing them is pure churn."""
    args = _hook("ruff-pre-commit", "ruff").get("args", [])

    assert "--preview" not in args, args
    assert "--fix" in args, "the hook exists to fix your own staged files"


@pytest.mark.parametrize(
    "command",
    [
        "tools/check_missing_init.py",
        "tools/affected_tests.py --verify",
    ],
)
def test_ci_runs_the_repository_checks(command: str) -> None:
    """A check that nothing invokes is not a check."""
    assert any(command in cmd for cmd in _ci_run_commands()), (
        f"no ci.yml step runs {command}"
    )


def test_pre_commit_runs_the_missing_init_check() -> None:
    entry = _hook("local", "check-missing-init")["entry"]

    assert "tools/check_missing_init.py" in entry


def test_ci_ray_discovery_finds_every_ray_module() -> None:
    """The ray runner greps for the marker; that grep must match the tree.

    scripts/run_ray_tests.sh discovers modules with grep rather than pytest's
    collect tree, so a narrowed glob or a moved marker would make it run zero
    modules and still pass. The script guards the empty case; this pins that CI
    runs it and that its pattern agrees with the tree.
    """
    assert "bash scripts/run_ray_tests.sh" in _ci_run_commands()
    needle = "^pytestmark = pytest.mark.ray"
    runner = (_REPO_ROOT / "scripts/run_ray_tests.sh").read_text(encoding="utf-8")
    assert f"'{needle}'" in runner, (
        "the ray runner must discover modules with the anchored pattern "
        f"{needle!r}; an unanchored one also matches files that merely mention "
        "the marker, including this one"
    )

    marked = {
        path.name
        for path in (_REPO_ROOT / "tests").rglob("test_*.py")
        if any(
            line == "pytestmark = pytest.mark.ray"
            for line in path.read_text(encoding="utf-8").splitlines()
        )
    }

    assert marked, "no module carries pytest.mark.ray"
    assert "test_repo_tooling.py" not in marked
    # Guard the two whose Ray usage is load-bearing for the split.
    assert {"test_actor_group.py", "test_train.py"} <= marked


def test_no_pytest_config_competes_with_tests_pytest_ini() -> None:
    """Two config sources would silently change rootdir and marker strictness."""
    pyproject = (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert "[tool.pytest.ini_options]" not in pyproject
    assert (_REPO_ROOT / "tests" / "pytest.ini").is_file()


def test_wandb_runtime_dependency_matches_the_package_and_constraints() -> None:
    """The offline default logger must be installed explicitly at one version."""
    project = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_dependencies = project["project"]["dependencies"]
    expected = "wandb==0.19.11"
    assert [item for item in package_dependencies if item.startswith("wandb")] == [
        expected
    ]
    for name in ("runtime.in", "runtime.constraints"):
        requirements = (_REPO_ROOT / "requirements" / name).read_text(encoding="utf-8")
        entries = [line.split("#", 1)[0].strip() for line in requirements.splitlines()]
        assert [item for item in entries if item.startswith("wandb")] == [expected]


def test_markers_used_in_the_suite_are_all_registered() -> None:
    """--strict-markers makes an unregistered marker an error, not a warning."""
    ini = (_REPO_ROOT / "tests" / "pytest.ini").read_text(encoding="utf-8")

    assert "--strict-markers" in ini
    for marker in ("ray", "distributed", "gpu"):
        assert f"{marker}:" in ini, f"marker {marker!r} is used but not registered"
