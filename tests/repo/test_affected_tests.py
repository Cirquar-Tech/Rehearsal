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

"""``tools/affected_tests.py`` must never quietly select too few tests.

The tool decides which tests a change can affect. Its failure mode is silent and
expensive: under-select, and a regression ships with a green local run. So the
properties asserted here are mostly about *over*-selection being preserved --
transitive reachability, and the fail-safe for paths no rule covers.
"""

from __future__ import annotations

import importlib.util
import subprocess

import pytest

# tests/ is on sys.path via conftest; see tests/_paths.py.
from _paths import REPO_ROOT

_REPO_ROOT = REPO_ROOT
_TOOL_PATH = _REPO_ROOT / "tools" / "affected_tests.py"

_spec = importlib.util.spec_from_file_location("affected_tests", _TOOL_PATH)
assert _spec is not None and _spec.loader is not None
affected_tests = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(affected_tests)

ALL_TEST_MODULES = {path.name for path in (_REPO_ROOT / "tests").rglob("test_*.py")}


def _select(*paths: str) -> set[str]:
    selected, _ = affected_tests.select(list(paths))
    return selected


def test_every_test_module_is_reachable_from_some_path() -> None:
    """A test no change can select would silently never run."""
    assert affected_tests._verify() == 0


def test_path_rules_name_only_real_test_modules() -> None:
    declared = {name for _, tests in affected_tests.PATH_RULES for name in tests}
    declared |= set(affected_tests.ALWAYS)

    assert declared <= ALL_TEST_MODULES, sorted(declared - ALL_TEST_MODULES)


def test_a_leaf_change_selects_its_own_test_and_little_else() -> None:
    selected = _select("rehearsal/cli/ray_session.py")

    assert "test_launch.py" in selected
    assert len(selected) < 5, sorted(selected)


def test_a_module_no_test_imports_directly_still_selects_its_dependents() -> None:
    """The transitive-closure property, and the reason direct imports won't do.

    Nothing under ``tests/`` names ``rehearsal/core/world_model_io.py`` directly in
    most of the modules that reach it through the rollout and the trainer. A
    direct-import selector would return far fewer and be unsafe.
    """
    selected = _select("rehearsal/core/world_model_io.py")

    assert len(selected) > 10, sorted(selected)
    assert "test_loop.py" in selected


@pytest.mark.parametrize(
    "changed",
    [
        "examples/robodojo/toy.yaml",
        "configs/embodiment/aloha_realworld.yaml",
        "tests/fixtures/case.yaml",
    ],
)
def test_a_config_change_selects_the_tests_that_read_configs(changed: str) -> None:
    selected = _select(changed)

    assert "test_recipe_consistency.py" in selected
    assert "test_collection_config.py" in selected
    assert "test_unitree_config.py" in selected
    assert "test_openpi_flow.py" in selected
    assert "test_rubric_spec.py" in selected
    # No import edge exists for YAML files, so this can only come from PATH_RULES.
    assert "test_storage.py" not in selected


@pytest.mark.parametrize(
    "changed", ["configs/base.yaml", "configs/algorithm/grpo.yaml"]
)
def test_algorithm_defaults_select_function_and_training_tests(changed):
    assert {
        "test_algorithm_functions.py",
        "test_advantages.py",
        "test_policy_loss.py",
        "test_train.py",
    } <= _select(changed)


@pytest.mark.parametrize(
    "changed",
    [
        "rehearsal/embodiments/robodojo/cosmos_contract.py",
        "rehearsal/embodiments/aloha_realworld/gigaworld_contract.py",
        "tests/_fakes/robots.py",
    ],
)
def test_lazy_world_model_entries_select_single_and_mixed_tests(changed):
    assert {
        "test_realworld_config.py",
        "test_external_embodiment.py",
        "test_mixed_inference.py",
    } <= _select(changed)


def test_an_unrecognized_path_selects_everything() -> None:
    """Fail safe: unknown change means the map does not cover it, so run it all."""
    assert _select("some/new/thing.conf") == ALL_TEST_MODULES


def test_changing_the_selector_or_conftest_selects_everything() -> None:
    for path in ("tests/conftest.py", "tools/affected_tests.py"):
        assert _select(path) == ALL_TEST_MODULES, path


def test_documentation_only_changes_select_nothing() -> None:
    assert _select("docs/architecture.zh-CN.md", "README.md") == set()


def test_gitignore_selects_repository_tooling() -> None:
    assert _select(".gitignore") == {"test_repo_tooling.py"}


def test_changed_from_expands_untracked_directories(monkeypatch) -> None:
    """An untracked data tree must not collapse to one unselectable directory."""
    calls: list[list[str]] = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        if command[1] == "merge-base":
            stdout = "base-commit\n"
        elif command[1] == "status":
            stdout = (
                "?? rehearsal/embodiments/aloha_realworld/assets/new_geometry.json\n"
            )
        else:
            stdout = ""
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(affected_tests.subprocess, "run", fake_run)

    assert affected_tests._changed_from("origin/main") == [
        "rehearsal/embodiments/aloha_realworld/assets/new_geometry.json"
    ]
    assert ["git", "status", "--porcelain", "--untracked-files=all"] in calls


def test_a_python_change_always_rechecks_license_headers() -> None:
    """test_license_headers reads every tracked .py file, so it is never optional."""
    assert "test_license_headers.py" in _select("rehearsal/config.py")


@pytest.mark.parametrize(
    "changed, expected",
    [
        ("rehearsal/envs/sim_service.py", "test_sim_service.py"),
        ("rehearsal/training/metrics.py", "test_metrics.py"),
        ("rehearsal/training/losses.py", "test_batch_and_losses.py"),
        ("rehearsal/training/loop.py", "test_loop.py"),
        ("rehearsal/rollout/evaluation.py", "test_evaluation.py"),
        (
            "rehearsal/embodiments/aloha_realworld/actions.py",
            "test_aloha_chunk_anchor.py",
        ),
        ("train.sh", "test_launch.py"),
        ("configs/wm/custom.yaml", "test_custom_wm.py"),
        (
            "configs/reward_model/protocols/robodojo_toy.yaml",
            "test_robodojo_rubric_reward.py",
        ),
        ("tests/fixtures/mixed/aloha_bajie.yaml", "test_mixed_config.py"),
        ("examples/robodojo/toy.yaml", "test_launch.py"),
    ],
)
def test_a_change_selects_the_test_that_covers_it(changed: str, expected: str) -> None:
    assert expected in _select(changed)
