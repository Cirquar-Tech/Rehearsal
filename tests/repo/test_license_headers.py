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

"""Guard the copyright headers the provenance audit established.

Rehearsal includes code derived from Apache-2.0 projects. Section 4(c) of that
licence requires every derived file to retain its upstream copyright notices, and 4(b)
requires modified files to say they were modified. Those notices are one line at
the top of a file, which makes them easy to delete by accident during a refactor
and impossible to notice in review -- so they are asserted here instead.

`tests/fixtures/license_manifest.json` records each file's provenance. Do not
edit it to make this test pass: change it only when a file's provenance changed.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

# tests/ is on sys.path via conftest; see tests/_paths.py.
from _paths import REPO_ROOT as _REPO_ROOT

REPO_ROOT = _REPO_ROOT
MANIFEST_PATH = REPO_ROOT / "tests" / "fixtures" / "license_manifest.json"

OUR_HOLDER = "Cirquar Technologies"
OUR_NOTICE = "Copyright 2026 Cirquar Technologies"
CHANGE_NOTICE = "has been modified from its original version"
OUR_LICENCE_MARK = "Licensed under the Apache License, Version 2.0"
THIRD_PARTY_MARK = "includes third-party code used under the Apache License"
APACHE_TEXT = "licenses/LICENSE-Apache-2.0.txt"
# Directories whose headers belong to their upstream and are never rewritten.
EXCLUDED_PREFIXES = ("third_party/", "var/")


def _manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _working_tree_python_files() -> list[str]:
    """Include new source files before staging and omit deleted ones."""
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [
        line
        for line in out.stdout.splitlines()
        if not line.startswith(EXCLUDED_PREFIXES) and (REPO_ROOT / line).is_file()
    ]


def _header(path: Path) -> str:
    """The leading comment block, which is where every notice lives."""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            if lines:
                # A blank line inside the block is fine; stop once code starts.
                lines.append("")
                continue
            continue
        if not stripped.startswith("#"):
            break
        lines.append(stripped)
    return "\n".join(lines)


def test_manifest_is_present_and_populated():
    manifest = _manifest()
    assert manifest["upstream_files"], "the upstream file list must not be empty"
    assert manifest["own_files"], "the own-file list must not be empty"


def test_every_python_file_has_a_copyright_header():
    missing = [
        path
        for path in _working_tree_python_files()
        if "copyright" not in _header(REPO_ROOT / path).lower()
    ]
    assert not missing, "files with no copyright header:\n  " + "\n  ".join(missing)


def test_upstream_files_retain_their_notices():
    """Apache-2.0 section 4(c): a derived file keeps its upstream attribution."""
    dropped = []
    for path, notices in _manifest()["upstream_files"].items():
        target = REPO_ROOT / path
        if not target.is_file():
            continue  # deletions are a provenance change, not a licence breach
        header = _header(target)
        for notice in notices:
            if notice not in header:
                dropped.append(f"{path}: lost {notice!r}")
    assert not dropped, "upstream copyright notices were removed:\n  " + "\n  ".join(
        dropped
    )


def test_modified_upstream_files_declare_the_modification():
    """Apache-2.0 section 4(b): say so when you change someone else's file."""
    undeclared = []
    for path in _manifest()["upstream_files"]:
        target = REPO_ROOT / path
        if not target.is_file():
            continue
        header = _header(target)
        # Only files we put our own name on are claiming to be modified by us.
        if OUR_HOLDER in header and CHANGE_NOTICE not in header:
            undeclared.append(path)
    assert not undeclared, (
        "files carrying our copyright without a change notice:\n  "
        + "\n  ".join(undeclared)
    )


def test_every_file_leads_with_our_apache_notice():
    """Every file is ours under Apache-2.0; our notice leads every header."""
    wrong = []
    for path in _working_tree_python_files():
        header = _header(REPO_ROOT / path)
        lines = [
            line.lstrip("# ").strip()
            for line in header.splitlines()
            if line and not line.startswith("#!")
        ]
        if not lines or lines[0] != OUR_NOTICE or OUR_LICENCE_MARK not in header:
            wrong.append(path)
    assert not wrong, "files without our leading Apache notice:\n  " + "\n  ".join(
        wrong
    )


def test_upstream_files_state_their_licence_terms():
    """Upstream portions name the applicable licence and its text."""
    missing = []
    for path, notices in _manifest()["upstream_files"].items():
        target = REPO_ROOT / path
        if not target.is_file():
            continue
        header = " ".join(_header(target).split())
        if "SPDX-License-Identifier: OpenMDW-1.1" in notices:
            assert "licenses/LICENSE-OpenMDW-1.1.txt" in header
        elif THIRD_PARTY_MARK not in header or APACHE_TEXT not in header:
            missing.append(path)
    assert not missing, "derived files missing the third-party statement:\n  " + (
        "\n  ".join(missing)
    )


def test_own_files_claim_no_upstream_authorship():
    """Our own files must not carry someone else's notice."""
    contaminated = []
    for path in _manifest()["own_files"]:
        target = REPO_ROOT / path
        if not target.is_file():
            continue
        header = _header(target)
        if OUR_LICENCE_MARK not in header:
            contaminated.append(f"{path}: no Apache notice")
        for foreign in ("RLinf", "LIBERO", "Bytedance", "HuggingFace", "Google"):
            if foreign in header:
                contaminated.append(f"{path}: still credits {foreign}")
        if THIRD_PARTY_MARK in header:
            contaminated.append(f"{path}: claims third-party code")
    assert not contaminated, "own files with a wrong header:\n  " + "\n  ".join(
        contaminated
    )


def test_no_file_is_both_upstream_and_own():
    manifest = _manifest()
    overlap = set(manifest["upstream_files"]) & set(manifest["own_files"])
    assert not overlap, f"files classified both ways: {sorted(overlap)}"


@pytest.mark.parametrize(
    "path",
    ["NOTICE", "THIRD_PARTY_NOTICES.md", "LICENSE", "docs/PROVENANCE.md"],
)
def test_attribution_paperwork_exists(path):
    assert (REPO_ROOT / path).is_file(), f"{path} is required for redistribution"


def test_upstream_licence_texts_ship_with_the_repo():
    """Apache-2.0 section 4(a): the licence travels with the work."""
    licences = REPO_ROOT / "licenses"
    assert licences.is_dir(), "licenses/ must exist"
    names = {p.name for p in licences.iterdir()}
    for required in (
        "LICENSE-Apache-2.0.txt",
        "LICENSE-OpenMDW-1.1.txt",
        "NOTICE-cosmos-framework.txt",
    ):
        assert required in names, f"licenses/{required} is missing"


def test_world_model_sources_keep_their_upstream_attributions():
    upstream = _manifest()["upstream_files"]
    for path in ("wan_video_dit.py", "wan_video_text_encoder.py"):
        notices = upstream[f"rehearsal/world_models/saros/models/{path}"]
        assert any("DiffSynth-Studio" in notice for notice in notices)
    notices = upstream["rehearsal/world_models/cosmos/conditioning/pose_utils.py"]
    assert "SPDX-License-Identifier: OpenMDW-1.1" in notices
    assert "Portions derived from NVIDIA cosmos-framework," in notices
