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

"""The installed distribution, ``rehearsal.__version__``, and pyproject must agree.

A version that exists only in ``pyproject.toml`` is invisible at runtime; one
that exists only on the package is invisible to pip. The test pins the
agreement, not a particular number, so a bump only has to touch
``rehearsal/version.py`` and ``pyproject.toml``.
"""

from __future__ import annotations

import ast
import tomllib
from importlib.metadata import version as distribution_version

from _paths import REPO_ROOT

from rehearsal import __version__
from rehearsal.version import __version__ as module_version


def _version_from_version_py() -> str:
    tree = ast.parse(
        (REPO_ROOT / "rehearsal" / "version.py").read_text(encoding="utf-8")
    )
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "__version__":
                return ast.literal_eval(node.value)
    raise AssertionError("rehearsal/version.py does not assign __version__")


def test_version_sources_agree() -> None:
    from_file = _version_from_version_py()
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]["version"]
    assert from_file, "rehearsal/version.py must set a non-empty __version__"
    assert (
        from_file
        == pyproject
        == module_version
        == __version__
        == distribution_version("rehearsal")
    )
