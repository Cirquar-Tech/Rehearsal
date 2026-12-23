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

"""The runtime bootstrap that every entry point sources, without models or Ray."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = ROOT / "scripts/runtime_env.sh"


def _toolkit(root: Path, release: str = "13.0") -> Path:
    nvcc = root / "bin/nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text(
        f'#!/bin/sh\n[ "$1" = --version ] || exit 1\necho "Cuda compilation tools, release {release}, V{release}.88"\n'
    )
    nvcc.chmod(0o755)
    return root.resolve()


def _bootstrap(
    root: Path, *keys: str, environment: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run the bootstrap and emit selected environment values as JSON."""
    return subprocess.run(
        [
            "bash",
            "-c",
            'set -euo pipefail; source "$1"; rehearsal_bootstrap_runtime "$2"; '
            'shift 2; exec "$@"',
            "runtime-test",
            str(BOOTSTRAP),
            str(root),
            sys.executable,
            "-c",
            "import json, os, sys; "
            "print(json.dumps({key: os.environ.get(key) for key in sys.argv[1:]}))",
            *keys,
        ],
        env={"PATH": os.defpath, **(environment or {})},
        capture_output=True,
        text=True,
        check=False,
    )


#: The process defaults every Rehearsal process shares.
PROCESS_DEFAULTS = {
    "PYTHONNOUSERSITE": "1",
    "PYTHONUNBUFFERED": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "RAY_USAGE_STATS_ENABLED": "0",
}
TRANSPORT_PROXIES = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "grpc_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "GRPC_PROXY",
)


def test_defaults_use_the_repository_runtime(tmp_path: Path) -> None:
    keys = ("REHEARSAL_PYTHON", "TORCH_HOME", "OPENPI_DATA_HOME")
    result = _bootstrap(tmp_path, *keys, *PROCESS_DEFAULTS)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "REHEARSAL_PYTHON": str(tmp_path / ".venv/bin/python"),
        # The libraries' own cache locations.
        "TORCH_HOME": None,
        "OPENPI_DATA_HOME": None,
        **PROCESS_DEFAULTS,
    }
    assert not (tmp_path / ".venv").exists()


def test_set_values_win_and_transport_proxies_are_cleared(tmp_path: Path) -> None:
    chosen = {"TOKENIZERS_PARALLELISM": "true", "CUDA_DEVICE_ORDER": "FASTEST_FIRST"}
    environment = {
        **chosen,
        **dict.fromkeys(TRANSPORT_PROXIES, "http://proxy.invalid:1"),
        "NO_PROXY": "localhost",
        "WANDB_HTTPS_PROXY": "http://proxy.invalid:1",
    }
    keys = (*chosen, *TRANSPORT_PROXIES, "NO_PROXY", "WANDB_HTTPS_PROXY")
    result = _bootstrap(tmp_path, *keys, environment=environment)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        **chosen,
        **dict.fromkeys(TRANSPORT_PROXIES),
        "NO_PROXY": "localhost",
        "WANDB_HTTPS_PROXY": "http://proxy.invalid:1",
    }


def test_a_runtime_installed_elsewhere_is_selected_by_rehearsal_venv(
    tmp_path: Path,
) -> None:
    root = tmp_path / "checkout"
    root.mkdir()
    elsewhere = tmp_path / "runtimes/rehearsal"
    for venv, expected in ((str(elsewhere), elsewhere), ("envs/a", root / "envs/a")):
        result = _bootstrap(
            root, "REHEARSAL_PYTHON", environment={"REHEARSAL_VENV": venv}
        )
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == {
            "REHEARSAL_PYTHON": str(expected / "bin/python")
        }


def test_a_local_runtime_file_is_not_read(tmp_path: Path) -> None:
    keys = ("REHEARSAL_CUDA_HOME", "CUDA_HOME")
    before = _bootstrap(tmp_path, *keys)
    (tmp_path / "var").mkdir()
    (tmp_path / "var/runtime.env").write_text("REHEARSAL_CUDA_HOME=/your/path/cuda\n")
    result = _bootstrap(tmp_path, *keys)
    assert result.returncode == 0, result.stderr
    assert result.stdout == before.stdout


def test_explicit_toolkit_overrides_cuda_home(tmp_path: Path) -> None:
    """SGLang needs nvcc, the runtime's ninja and the CUDA 13 wheel libraries."""
    toolkit = _toolkit(tmp_path / "custom toolkit")
    other = _toolkit(tmp_path / "other")
    libraries = tmp_path / ".venv/lib/python3.11/site-packages/nvidia/cu13/lib"
    libraries.mkdir(parents=True)
    result = _bootstrap(
        tmp_path,
        "CUDA_HOME",
        "PATH",
        "LD_LIBRARY_PATH",
        environment={"REHEARSAL_CUDA_HOME": str(toolkit), "CUDA_HOME": str(other)},
    )
    assert result.returncode == 0, result.stderr
    values = json.loads(result.stdout)
    assert values["CUDA_HOME"] == str(toolkit)
    assert values["PATH"].split(os.pathsep)[:2] == [
        str(tmp_path / ".venv/bin"),
        str(toolkit / "bin"),
    ]
    assert values["LD_LIBRARY_PATH"] == str(libraries)


def test_cuda_home_precedes_path_when_compatible(tmp_path: Path) -> None:
    preferred = _toolkit(tmp_path / "preferred")
    other = _toolkit(tmp_path / "other")
    result = _bootstrap(
        tmp_path,
        "REHEARSAL_CUDA_HOME",
        environment={"CUDA_HOME": str(preferred), "PATH": f"{other}/bin:{os.defpath}"},
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["REHEARSAL_CUDA_HOME"] == str(preferred)


def test_discovery_skips_incompatible_versions_and_follows_nvcc_symlink(
    tmp_path: Path,
) -> None:
    old = _toolkit(tmp_path / "old", "12.6")
    newer = _toolkit(tmp_path / "newer", "13.1")
    target = _toolkit(tmp_path / "cuda 13.0")
    link = tmp_path / "links/nvcc"
    link.parent.mkdir()
    link.symlink_to(target / "bin/nvcc")
    result = _bootstrap(
        tmp_path,
        "REHEARSAL_CUDA_HOME",
        "CUDA_HOME",
        "PATH",
        environment={
            "CUDA_HOME": str(old),
            "PATH": f"{newer}/bin:{link.parent}:{os.defpath}",
        },
    )
    assert result.returncode == 0, result.stderr
    values = json.loads(result.stdout)
    assert values["REHEARSAL_CUDA_HOME"] == values["CUDA_HOME"] == str(target)
    assert values["PATH"].split(os.pathsep)[1] == str(target / "bin")


def test_invalid_explicit_toolkit_never_falls_back(tmp_path: Path) -> None:
    valid = _toolkit(tmp_path / "valid")
    for bad in (tmp_path / "missing", _toolkit(tmp_path / "wrong", "12.6")):
        result = _bootstrap(
            tmp_path,
            environment={"REHEARSAL_CUDA_HOME": str(bad), "CUDA_HOME": str(valid)},
        )
        assert result.returncode == 2
        assert "Invalid REHEARSAL_CUDA_HOME" in result.stderr
        assert str(bad) in result.stderr
