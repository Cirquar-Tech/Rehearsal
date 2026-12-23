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

"""Shared test configuration and fixtures.

Fixtures live here rather than in individual modules when more than one module
needs them, because a duplicated fixture drifts: the two copies of
``isolated_registry`` differed in whether they restored state on failure, and the
two copies of the gloo process-group helper drifted apart. Reusable *objects* (fake channels, fake worker groups,
observation builders) live in ``tests/_fakes/`` instead; only fixtures belong
here.
"""

import os
import sys
from pathlib import Path

# Limit thread overhead for small tensors. Set these before importing torch
# so spawned processes inherit the same limits.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "4")

import pytest  # noqa: E402

_TESTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_DIR.parent


# Offline config validation requires OpenPI's local tokenizer and never
# downloads it. Hosts without that cache get a stub so config tests stay
# hermetic; a host that has the real cache keeps using it.
def _openpi_tokenizer_cache() -> None:
    root = Path(
        os.environ.get("OPENPI_DATA_HOME") or Path.home() / ".cache/openpi"
    ).expanduser()
    if (root / "big_vision/paligemma_tokenizer.model").is_file():
        return
    stub = Path(f"/tmp/rehearsal-openpi-cache-test-{os.getuid()}")
    tokenizer = stub / "big_vision/paligemma_tokenizer.model"
    tokenizer.parent.mkdir(parents=True, exist_ok=True)
    if not tokenizer.is_file():
        tokenizer.write_bytes(b"test-tokenizer-stub")
    os.environ["OPENPI_DATA_HOME"] = str(stub)


_openpi_tokenizer_cache()


# Every test is single-host, so gloo and tensorpipe use loopback whatever
# interface the host's shell names. Set before Ray starts so that its workers
# inherit it.
for _name in ("GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME"):
    os.environ[_name] = "lo"

# ``tests/`` itself must be importable so test modules in subdirectories can do
# ``from _fakes.channels import FakeChannel``. pytest's prepend import mode
# already inserts this directory because this conftest lives in it, but relying
# on that side effect is what made the old cross-module test imports fragile, so
# state it outright.
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

# Ray ships actor classes to worker processes by module path, so a worker must be
# able to import the test module that defines them. Workers inherit this
# process's environment but not the sys.path entries pytest adds for test
# directories, which is why an actor defined in a test module otherwise dies with
# "ModuleNotFoundError: No module named 'test_channel'".
#
# Every test subdirectory is listed, not just ``tests/``: the modules are
# imported by bare basename (there are no ``__init__.py`` files under ``tests/``,
# deliberately -- the ``draccus`` dependency already installs a top-level
# ``tests`` package into site-packages, so making this tree a package named
# ``tests`` would be shadowed by it).
_IMPORTABLE_DIRS = [_TESTS_DIR, *sorted(p for p in _TESTS_DIR.iterdir() if p.is_dir())]
_WANTED = [
    str(path)
    for path in _IMPORTABLE_DIRS
    if path.name not in {"__pycache__", "fixtures"}
]
_existing = os.environ.get("PYTHONPATH", "")
_entries = _existing.split(os.pathsep) if _existing else []
_missing = [entry for entry in _WANTED if entry not in _entries]
if _missing:
    os.environ["PYTHONPATH"] = os.pathsep.join([*_missing, *_entries])


@pytest.fixture
def repo_root() -> Path:
    """The repository root.

    Tests must anchor paths here rather than using a relative path: three tests
    in the old ``test_model_based_policy.py`` read ``configs/...`` relative to the
    process's cwd and so passed only when pytest happened to be invoked from the
    repository root.
    """
    return _REPO_ROOT


def pytest_addoption(parser):
    parser.addoption(
        "--real-data",
        action="store_true",
        help="also run the real_data reproductions of reference runs",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--real-data"):
        return
    skip = pytest.mark.skip(reason="real-data reproduction; run with --real-data")
    for item in items:
        if "real_data" in item.keywords:
            item.add_marker(skip)
