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

"""Every module under ``rehearsal/`` imports.

The cheapest broad check in the suite: a stale import after a rename or a
deletion, an ``__init__`` re-exporting a removed name, or a module importing
a package that is no dependency at all fails here, one test per module so the
failure names it. Only modules needing a known optional runtime package
(installed by ``scripts/install.sh``, not by pip) may skip; an unknown
missing package is a failure, since it looks the same as a broken import.

Note that a module deleted from this tree can still import in a worktree that
shares another checkout's editable install; the discovery below only lists
files that exist here.
"""

import importlib

import pytest
import torch
from _paths import REPO_ROOT

PACKAGE_ROOT = REPO_ROOT / "rehearsal"

#: Third-party packages ``pip install -e ".[dev]"`` does not install.
OPTIONAL_RUNTIME_PACKAGES = frozenset(
    {
        "bddl",
        "libero",
        "liberopro",
        "liberoplus",
        "mujoco",
        "openpi",
        "robomimic",
        "robosuite",
    }
)


def _module_name(path) -> str:
    parts = list(path.relative_to(REPO_ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


MODULES = sorted(
    _module_name(path)
    for path in PACKAGE_ROOT.rglob("*.py")
    if "__pycache__" not in path.parts
)


# These modules bind SGLang's accelerator kernels at import. The public
# backends and their config/engine factories must still import on CPU.
GPU_MODULES = {
    "rehearsal.serving.sglang.diffusion.group",
    "rehearsal.world_models.gigaworld.serving.codec",
    "rehearsal.world_models.gigaworld.serving.runtime",
    *(
        f"rehearsal.world_models.{name}.serving.{module}"
        for name in ("saros", "cosmos", "gigaworld")
        for module in ("dit", "pipeline", "stages", "plugin")
    ),
}


def test_discovery_covers_the_package() -> None:
    """A broken discovery would turn every import test into none."""
    assert GPU_MODULES <= set(MODULES)
    assert len(MODULES) > 100, MODULES
    assert {"rehearsal", "rehearsal.config", "rehearsal.training.loop"} <= set(MODULES)
    for package in ("envs", "world_models", "embodiments", "policies", "rollout"):
        assert any(name.startswith(f"rehearsal.{package}.") for name in MODULES), (
            package
        )


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module: str) -> None:
    if module in GPU_MODULES and not torch.cuda.is_available():
        pytest.skip("SGLang kernel registration needs CUDA")
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as error:
        missing = (error.name or "").partition(".")[0]
        if missing in OPTIONAL_RUNTIME_PACKAGES:
            pytest.skip(f"{module} needs {missing!r} from scripts/install.sh")
        raise AssertionError(
            f"{module} does not import: no module named {missing!r} (add it to "
            "OPTIONAL_RUNTIME_PACKAGES only if it is an optional runtime package)"
        ) from error
