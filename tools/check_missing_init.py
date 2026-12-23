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

"""Fail when a directory of ``rehearsal/`` holds modules but no ``__init__.py``.

Such a directory imports as a namespace package in a source checkout and is
left out of a wheel, so its modules exist in development only. Run by CI and
the ``check-missing-init`` pre-commit hook.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = REPO_ROOT / "rehearsal"


def packages_without_init(package: Path = PACKAGE) -> list[Path]:
    """Directories under ``package`` with modules but no ``__init__.py``."""
    module_dirs = {
        module.parent
        for module in package.rglob("*.py")
        if "__pycache__" not in module.parts and module.name != "__init__.py"
    }
    return sorted(d for d in module_dirs if not (d / "__init__.py").is_file())


def main() -> int:
    missing = packages_without_init()
    for directory in missing:
        print(f"no __init__.py: {directory.relative_to(REPO_ROOT)}", file=sys.stderr)
    if not missing:
        print("OK: every package directory under rehearsal/ has __init__.py")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
