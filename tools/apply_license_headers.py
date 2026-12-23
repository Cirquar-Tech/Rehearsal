#!/usr/bin/env python3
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

"""Rewrite copyright headers from the tracked licence manifest.

Every tracked Python file is licensed under the Apache License 2.0 and
starts with our copyright and licence notice.
``tests/fixtures/license_manifest.json`` lists the files that still contain third-party
code and the notices each must keep; those files add, below our notice:

    a statement that they include third-party code used under the Apache
    License 2.0 (whose text ships in ``licenses/``), the retained upstream
    copyright notices verbatim (Apache-2.0 section 4(c)), and the section 4(b)
    notice that we modified them.

Every other file carries our notice only. Retained notices come from the
manifest; nothing here decides provenance.

Dry-run is the default.  Pass --apply to write.

    python tools/apply_license_headers.py                 # show the plan
    python tools/apply_license_headers.py --apply         # write it
    python tools/apply_license_headers.py --only rehearsal/config.py --apply
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "tests" / "fixtures" / "license_manifest.json"
# Their headers belong to their upstream and are never rewritten.
EXCLUDED_PREFIXES = ("third_party/", "var/")

HOLDER = "Cirquar Technologies"
YEAR = 2026

COPYRIGHT_RE = re.compile(r"copyright", re.IGNORECASE)
SHEBANG_RE = re.compile(r"^#!")
CODING_RE = re.compile(r"^#.*coding[:=]")
MODIFIED_RE = re.compile(r"modified from its original version", re.IGNORECASE)
# Phrases that mark a header line as licence boilerplate rather than a comment
# the file actually needs.  Anything outside the run they form is preserved
# verbatim -- file-level ruff directives live there, and dropping one changes behaviour.
BOILERPLATE_PHRASES = (
    "licensed under the apache",
    "you may not use this file",
    "obtain a copy of the license",
    "apache.org/licenses",
    "required by applicable law",
    "distributed under the license",
    "without warranties or conditions",
    "see the license for",
    "limitations under the license",
    "portions derived from",
    "modified from its original version",
    "includes third-party code",
    "spdx-license-identifier:",
    "version 2.0 (licenses/",
    "and keeps their notices",
)


def is_licence_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped.startswith("#"):
        return False
    if COPYRIGHT_RE.search(stripped):
        return True
    low = stripped.lower()
    return any(phrase in low for phrase in BOILERPLATE_PHRASES)


OURS = f"""# Copyright {YEAR} {HOLDER}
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
# limitations under the License.""".splitlines()

THIRD_PARTY = """#
# This file includes third-party code used under the Apache License,
# Version 2.0 (licenses/LICENSE-Apache-2.0.txt; see THIRD_PARTY_NOTICES.md),
# and keeps their notices:""".splitlines()

CHANGE_NOTICE = f"# This file has been modified from its original version by {HOLDER}."


@dataclass
class Split:
    """A source file cut into the parts a header rewrite cares about."""

    preamble: list[str]  # shebang / coding lines, kept verbatim on top
    header: list[str]  # the whole leading comment block
    body: list[str]  # everything from the first real statement onward
    gap: list[str]  # blank lines between the comment block and the body
    before: list[str]  # header lines above the licence run -- preserved
    after: list[str]  # header lines below the licence run -- preserved

    @property
    def has_licence(self) -> bool:
        return any(is_licence_line(line) for line in self.header)


def _trim_blank_edges(lines: list[str]) -> list[str]:
    out = list(lines)
    while out and (not out[0].strip() or out[0].strip() == "#"):
        out.pop(0)
    while out and (not out[-1].strip() or out[-1].strip() == "#"):
        out.pop()
    return out


def split_file(text: str) -> Split:
    lines = text.splitlines()
    preamble: list[str] = []
    i = 0
    while i < len(lines) and (SHEBANG_RE.match(lines[i]) or CODING_RE.match(lines[i])):
        preamble.append(lines[i])
        i += 1
    header: list[str] = []
    while i < len(lines) and (
        not lines[i].strip() or lines[i].lstrip().startswith("#")
    ):
        header.append(lines[i])
        i += 1
    gap: list[str] = []
    while header and not header[-1].strip():
        gap.insert(0, header.pop())

    # Replace only the licence run; keep whatever sits around it.
    marks = [n for n, line in enumerate(header) if is_licence_line(line)]
    if marks:
        before = _trim_blank_edges(header[: marks[0]])
        after = _trim_blank_edges(header[marks[-1] + 1 :])
    else:
        before, after = [], _trim_blank_edges(header)
    return Split(
        preamble=preamble,
        header=header,
        body=lines[i:],
        gap=gap,
        before=before,
        after=after,
    )


def build_header(notices: list[str] | None) -> list[str]:
    """Our notice, plus the retained third-party notices for derived files."""
    if not notices:
        return list(OURS)
    statement = THIRD_PARTY
    if "SPDX-License-Identifier: OpenMDW-1.1" in notices:
        statement = [
            "#",
            "# This file includes third-party code used under OpenMDW-1.1",
            "# (licenses/LICENSE-OpenMDW-1.1.txt, see THIRD_PARTY_NOTICES.md).",
        ]
    return OURS + statement + [f"# {notice}" for notice in notices] + [CHANGE_NOTICE]


def render(split: Split, licence: list[str]) -> str:
    parts = list(split.preamble)
    if split.before:
        parts += split.before + [""]
    parts += licence
    if split.after:
        parts += [""] + split.after
    if split.body:
        # Preserve the file's own spacing; only supply a gap when there is none.
        parts += (split.gap or [""]) + split.body
    return "\n".join(parts).rstrip("\n") + "\n"


def tracked_python_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "*.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [
        line
        for line in out.splitlines()
        if line and not line.startswith(EXCLUDED_PREFIXES)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--apply", action="store_true", help="write the changes")
    parser.add_argument(
        "--only", action="append", default=None, help="limit to these paths"
    )
    args = parser.parse_args()

    upstream = json.loads(args.manifest.read_text(encoding="utf-8"))["upstream_files"]
    paths = args.only or tracked_python_files()
    changed = []
    for relative in paths:
        path = REPO_ROOT / relative
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        split = split_file(text)
        new_text = render(split, build_header(upstream.get(relative)))
        if new_text == text:
            continue
        changed.append((relative, "derived" if relative in upstream else "own"))
        if args.apply:
            path.write_text(new_text, encoding="utf-8")

    verb = "rewrote" if args.apply else "would rewrite"
    counts = Counter(kind for _, kind in changed)
    print(f"{verb} {len(changed)} files ({dict(counts)})")
    for relative, kind in changed:
        print(f"  {kind:<8} {relative}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
