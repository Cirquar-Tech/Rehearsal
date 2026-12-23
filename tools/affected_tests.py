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

"""Pick the test modules a set of changed files can affect.

``AGENTS.md`` asks contributors to "run the affected tests, not just the ones you
wrote", but offered no way to know which those are, so in practice everyone runs
the whole suite. This computes the answer.

Selection is derived, never hand-maintained, because a hand-kept map rots
silently: the import graph under ``rehearsal/`` is parsed with ``ast`` and inverted, so
a change to a leaf selects every test that reaches it transitively. Direct
imports alone would be *unsafe* -- no test names
``rehearsal/training/batch.py``, yet many test modules exercise it
through the trainer and the loop.

Two things import analysis cannot see, so they are declared explicitly below:
``PATH_RULES`` for tests that read ``configs/``, ``scripts/`` or ``requirements/``
off disk, and ``ALWAYS`` for tests whose subject is the repository itself.

The default is to over-select. A path matching no rule selects the whole suite,
because a selector that silently returns too few tests is worse than no selector
at all.

Usage
    python tools/affected_tests.py --changed-from origin/main
    python tools/affected_tests.py rehearsal/rollout/worker.py
    python tools/affected_tests.py --changed-from HEAD~1 --format pytest
    python tools/affected_tests.py --verify        # CI: the map covers every test
"""

from __future__ import annotations

import argparse
import ast
import functools
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REHEARSAL_ROOT = _REPO_ROOT / "rehearsal"
_TESTS_ROOT = _REPO_ROOT / "tests"

#: Tests whose subject is the repository itself, keyed by the paths that can
#: invalidate them. ``test_license_headers`` reads the header of every tracked
#: ``.py`` file, so any Python change can break it.
ALWAYS: dict[str, tuple[str, ...]] = {
    "test_license_headers.py": ("*.py", "tests/fixtures/license_manifest.json"),
    "test_package_imports.py": ("rehearsal/**",),
    # Its subject is this file. Editing this file also trips SELECT_ALL_PATHS
    # below, so the whole suite runs anyway; the entry is what makes --verify
    # able to see that the module is reachable at all.
    "test_affected_tests.py": ("tools/affected_tests.py",),
    # Repository checks cover Git ignore rules, hooks and CI settings.
    "test_repo_tooling.py": (
        ".github/workflows/ci.yml",
        ".gitignore",
        ".pre-commit-config.yaml",
        "tests/pytest.ini",
        "pyproject.toml",
    ),
}

#: Tests that compose a launchable example or a fixture from shared Hydra groups.
COMPOSE_TESTS: tuple[str, ...] = (
    "test_recipe_consistency.py",
    "test_plugin_configs.py",
    "test_reward_backends.py",
    "test_sglang_launcher.py",
    "test_sglang_gpu.py",
    "test_robodojo_config.py",
    "test_bajie_config.py",
    "test_unitree_config.py",
    "test_openpi_flow.py",
    "test_rubric_spec.py",
    "test_mixed_config.py",
    "test_external_embodiment.py",
    "test_mixed_examples.py",
    "test_robocasa_config.py",
    "test_realworld_config.py",
    "test_critic_config.py",
    "test_custom_critic.py",
    "test_collection_config.py",
    "test_fsdp_config_validation.py",
    "test_runner_observability_config.py",
    "test_policy_config.py",
    "test_offline_config.py",
    "test_mbrl_entry_scripts.py",
    "test_robodojo_contexts.py",
    "test_trainer_spec.py",
    "test_algorithm_functions.py",
    "test_backends.py",
    "test_base_world_model.py",
    "test_custom_wm.py",
    "test_cosmos_world_model.py",
    "test_gigaworld_world_model.py",
    "test_deployment.py",
    "test_launch.py",
)

#: World-model entries loaded lazily by name or from a plugin path have no
#: static import edge to the config and shared-engine tests.
WM_EMBODIMENT_TESTS = (
    "test_external_embodiment.py",
    "test_realworld_config.py",
    "test_robocasa_config.py",
    "test_robodojo_config.py",
    "test_bajie_config.py",
    "test_unitree_world_models.py",
    "test_gigaworld_embodiments.py",
    "test_gigaworld_world_model.py",
    "test_cosmos_world_model.py",
    "test_robodojo_cosmos.py",
    "test_mixed_inference.py",
    "test_saros_embodiments.py",
    "test_saros_shared_engine.py",
)

#: These tests exercise algorithms using the recipe defaults in _fakes.recipe.
ALGORITHM_TESTS = (
    "test_algorithm.py",
    "test_algorithm_functions.py",
    "test_advantages.py",
    "test_batch_and_losses.py",
    "test_dp_schedule.py",
    "test_loop.py",
    "test_mixed_training.py",
    "test_policy_loss.py",
    "test_sequence_advantage.py",
    "test_shared_device.py",
    "test_train.py",
    "test_trainer.py",
    "test_weight_sync.py",
    "test_weight_sync_ray.py",
)

#: Non-import dependencies: a test reads these paths from disk.
#:
#: Globs are matched against repo-relative POSIX paths with :meth:`Path.match`
#: semantics extended by a ``prefix/`` check, so ``configs/`` covers the tree.
PATH_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Hydra loads groups and test fixtures through `defaults:`.
    ("configs/", COMPOSE_TESTS),
    ("rehearsal/embodiments/*/*_contract.py", WM_EMBODIMENT_TESTS),
    ("tests/_fakes/robots.py", WM_EMBODIMENT_TESTS),
    ("configs/base.yaml", ALGORITHM_TESTS),
    ("configs/algorithm/", ALGORITHM_TESTS),
    (
        "configs/reward_model/protocols/",
        ("test_reward_protocol.py", "test_robodojo_rubric_reward.py"),
    ),
    ("examples/*/*.yaml", COMPOSE_TESTS),
    ("tests/fixtures/case.yaml", COMPOSE_TESTS),
    ("tests/fixtures/mixed/", COMPOSE_TESTS),
    ("scripts/", ("test_mbrl_entry_scripts.py",)),
    (
        "scripts/runtime_env.sh",
        ("test_runtime_env.py", "test_mbrl_entry_scripts.py"),
    ),
    ("train.sh", ("test_runtime_env.py", "test_launch.py")),
    ("requirements/", ("test_mbrl_entry_scripts.py",)),
    ("patches/", ("test_mbrl_entry_scripts.py",)),
    ("pyproject.toml", ("test_mbrl_entry_scripts.py",)),
    # The installer verifies the built-in engines.
    (
        "scripts/install.sh",
        (
            "test_saros_contract.py",
            "test_saros_rollout.py",
            "test_realworld_runtime.py",
            "test_wan_rollout_contract.py",
        ),
    ),
    ("NOTICE", ("test_license_headers.py",)),
    ("LICENSE", ("test_license_headers.py",)),
    ("THIRD_PARTY_NOTICES.md", ("test_license_headers.py",)),
    ("licenses/", ("test_license_headers.py",)),
    ("docs/PROVENANCE.md", ("test_license_headers.py",)),
)

#: Changing these invalidates the selection itself, so fall back to everything.
SELECT_ALL_PATHS: tuple[str, ...] = (
    "tests/conftest.py",
    "tests/pytest.ini",
    "tools/affected_tests.py",
)

#: Paths that no test reads. Documentation-only changes select nothing.
NO_TEST_PATHS: tuple[str, ...] = (
    "docs/",
    "playground/",
    "README.md",
    "README.zh-CN.md",
    "CONTRIBUTING.md",
    "AGENTS.md",
    "CLAUDE.md",
    "CODE_OF_CONDUCT.md",
    "CITATION.cff",
)


def _module_name_for(path: Path) -> str | None:
    """The ``rehearsal.*`` module name a file under ``rehearsal/`` defines."""
    try:
        relative = path.resolve().relative_to(_REHEARSAL_ROOT)
    except ValueError:
        return None
    if relative.suffix != ".py":
        return None
    if relative.name == "__init__.py":
        parts = relative.parent.parts
        return "rehearsal" if not parts else f"rehearsal.{'.'.join(parts)}"
    return f"rehearsal.{'.'.join(relative.with_suffix('').parts)}"


def _all_rehearsal_modules() -> dict[str, Path]:
    modules: dict[str, Path] = {}
    for py_file in sorted(_REHEARSAL_ROOT.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        name = _module_name_for(py_file)
        if name:
            modules[name] = py_file
    return modules


def _resolve(target: str, known: set[str]) -> str | None:
    """Map an imported name onto the closest real module.

    ``from rehearsal.envs import registry`` names a module; ``from rehearsal.config import
    validate_cfg`` names a symbol. Walk down to the longest prefix that exists.
    """
    if target in known:
        return target
    parts = target.split(".")
    while len(parts) > 1:
        parts.pop()
        candidate = ".".join(parts)
        if candidate in known:
            return candidate
    return None


def _imports_of(path: Path, module_name: str, known: set[str]) -> set[str]:
    """Every ``rehearsal.*`` module a file imports, including inside functions.

    In-function imports are load-bearing here: ``rehearsal/config.py`` defers three of
    them to break cycles, and ``rehearsal/envs/__init__.py`` defers the LIBERO loader
    so importing the package stays cheap.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return set()

    package = module_name.rsplit(".", 1)[0] if "." in module_name else module_name
    if path.name == "__init__.py":
        package = module_name

    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "rehearsal" or alias.name.startswith("rehearsal."):
                    resolved = _resolve(alias.name, known)
                    if resolved:
                        found.add(resolved)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base_parts = package.split(".")
                trimmed = base_parts[: len(base_parts) - (node.level - 1)]
                base = ".".join(trimmed) if trimmed else "rehearsal"
                root = f"{base}.{node.module}" if node.module else base
            else:
                root = node.module or ""
            if not (root == "rehearsal" or root.startswith("rehearsal.")):
                continue
            resolved_root = _resolve(root, known)
            if resolved_root:
                found.add(resolved_root)
            for alias in node.names:
                resolved = _resolve(f"{root}.{alias.name}", known)
                if resolved:
                    found.add(resolved)
    return found


@functools.lru_cache(maxsize=1)
def build_graph() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Return ``(importers, test_imports)``.

    ``importers[m]`` is the set of ``rehearsal`` modules importing ``m`` directly.
    ``test_imports[t]`` is the set of ``rehearsal`` modules test module ``t`` imports.

    Cached: parsing 157 modules plus every test module takes long enough that
    callers invoking :func:`select` repeatedly would notice.
    """
    modules = _all_rehearsal_modules()
    known = set(modules)

    importers: dict[str, set[str]] = {name: set() for name in modules}
    for name, path in modules.items():
        for target in _imports_of(path, name, known):
            if target != name:
                importers.setdefault(target, set()).add(name)

    test_imports: dict[str, set[str]] = {}
    for test_path in sorted(_TESTS_ROOT.rglob("test_*.py")):
        if "__pycache__" in test_path.parts:
            continue
        test_imports[test_path.name] = _imports_of(test_path, test_path.stem, known)
    return importers, test_imports


def _dependents(changed_modules: set[str], importers: dict[str, set[str]]) -> set[str]:
    """Transitive closure of "who imports this", including the seeds."""
    seen = set(changed_modules)
    queue = list(changed_modules)
    while queue:
        current = queue.pop()
        for importer in importers.get(current, ()):
            if importer not in seen:
                seen.add(importer)
                queue.append(importer)
    return seen


def _matches(relative: str, rule: str) -> bool:
    if rule.endswith("/"):
        return relative.startswith(rule)
    if "*" in rule:
        return Path(relative).match(rule)
    return relative == rule


def select(changed: list[str]) -> tuple[set[str], list[str]]:
    """Return ``(test module basenames, reasons)`` for the changed paths."""
    importers, test_imports = build_graph()
    all_tests = set(test_imports)

    selected: set[str] = set()
    reasons: list[str] = []
    changed_modules: set[str] = set()

    for raw in changed:
        relative = Path(raw).as_posix()

        if any(_matches(relative, rule) for rule in SELECT_ALL_PATHS):
            return all_tests, [f"{relative}: invalidates selection, running everything"]

        if relative in all_tests or relative.startswith("tests/"):
            name = Path(relative).name
            if name in all_tests:
                selected.add(name)
                reasons.append(f"{relative}: the test module itself")
                continue

        matched = False
        for rule, tests in PATH_RULES:
            if _matches(relative, rule):
                selected.update(tests)
                reasons.append(f"{relative}: path rule {rule!r}")
                matched = True

        for test_name, rules in ALWAYS.items():
            if any(_matches(relative, rule) for rule in rules):
                selected.add(test_name)
                matched = True

        module = _module_name_for(_REPO_ROOT / relative)
        if module:
            changed_modules.add(module)
            matched = True
        elif relative.startswith("rehearsal/"):
            # A non-Python file inside the package (a packaged YAML, say).
            matched = True

        if any(_matches(relative, rule) for rule in NO_TEST_PATHS):
            matched = True

        if not matched:
            return all_tests, [
                f"{relative}: no rule covers this path, running everything"
            ]

    if changed_modules:
        affected = _dependents(changed_modules, importers)
        for test_name, imported in test_imports.items():
            if imported & affected:
                selected.add(test_name)
        reasons.append(
            f"{len(changed_modules)} changed module(s) reach "
            f"{len(affected)} rehearsal module(s)"
        )

    return selected & all_tests, reasons


def _changed_from(ref: str) -> list[str]:
    merge_base = subprocess.run(
        ["git", "merge-base", "HEAD", ref],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
    )
    base = merge_base.stdout.strip() if merge_base.returncode == 0 else ref
    result = subprocess.run(
        ["git", "diff", "--name-only", base, "--"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line for line in result.stdout.splitlines() if line.strip()]
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    for line in status.stdout.splitlines():
        if line[3:].strip():
            tracked.append(line[3:].strip())
    return sorted(set(tracked))


def _test_paths(names: set[str]) -> list[str]:
    lookup = {
        path.name: path.relative_to(_REPO_ROOT).as_posix()
        for path in _TESTS_ROOT.rglob("test_*.py")
        if "__pycache__" not in path.parts
    }
    return sorted(lookup[name] for name in names if name in lookup)


def _verify() -> int:
    """Fail if any test module could never be selected.

    A test that no source path reaches would silently never run in selected
    mode, which is the failure this whole tool exists to avoid.
    """
    importers, test_imports = build_graph()
    declared = {name for _, tests in PATH_RULES for name in tests} | set(ALWAYS)
    unreachable = sorted(
        name
        for name, imported in test_imports.items()
        if not imported and name not in declared
    )
    stale = sorted(declared - set(test_imports))

    if unreachable:
        print("Test modules no source path can select:", file=sys.stderr)
        for name in unreachable:
            print(f"  {name}", file=sys.stderr)
        print(
            "\nAdd a PATH_RULES entry (or an ALWAYS entry) in "
            "tools/affected_tests.py so a change can select it.",
            file=sys.stderr,
        )
    if stale:
        print("Rules naming test modules that do not exist:", file=sys.stderr)
        for name in stale:
            print(f"  {name}", file=sys.stderr)

    if unreachable or stale:
        return 1
    print(
        f"OK: {len(test_imports)} test modules, every one reachable "
        f"({len(importers)} rehearsal modules in the graph)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", help="Changed paths, repo-relative.")
    parser.add_argument(
        "--changed-from",
        metavar="REF",
        help="Derive changed paths from git diff against REF, plus the worktree.",
    )
    parser.add_argument(
        "--format",
        choices=("paths", "pytest", "names"),
        default="paths",
        help="paths: one per line. pytest: a single argument string. names: basenames.",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Print why each test was selected, to stderr.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check that every test module is reachable, then exit.",
    )
    args = parser.parse_args()

    if args.verify:
        return _verify()

    changed = list(args.paths)
    if args.changed_from:
        changed.extend(_changed_from(args.changed_from))
    if not changed:
        parser.error("give paths or --changed-from REF")

    selected, reasons = select(sorted(set(changed)))
    if args.explain:
        for reason in reasons:
            print(f"# {reason}", file=sys.stderr)
        print(f"# {len(selected)} test module(s) selected", file=sys.stderr)

    if args.format == "names":
        for name in sorted(selected):
            print(name)
    elif args.format == "pytest":
        print(" ".join(_test_paths(selected)))
    else:
        for path in _test_paths(selected):
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
