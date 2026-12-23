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

"""Where the repository root is, independent of how deep a test module sits.

Test modules used ``Path(__file__).resolve().parents[1]``, which silently became
wrong the moment the suite grew subdirectories -- ``parents[1]`` then points at
``tests/`` rather than the repository. Anchoring on a marker file instead means
moving a module between subdirectories cannot break its path handling.

Not named ``test_*``, so pytest does not collect it. Importable as ``_paths``
because ``tests/conftest.py`` puts ``tests/`` on ``sys.path``.
"""

from pathlib import Path

#: Files that only ever exist at the repository root.
_ROOT_MARKERS = ("pyproject.toml", "train.sh")


def _find_repo_root() -> Path:
    for candidate in Path(__file__).resolve().parents:
        if all((candidate / marker).exists() for marker in _ROOT_MARKERS):
            return candidate
    raise RuntimeError(
        f"no repository root above {__file__}: expected one of {_ROOT_MARKERS}"
    )


REPO_ROOT = _find_repo_root()
CONFIGS_DIR = REPO_ROOT / "configs"
TESTS_DIR = REPO_ROOT / "tests"
FIXTURES_DIR = TESTS_DIR / "fixtures"
