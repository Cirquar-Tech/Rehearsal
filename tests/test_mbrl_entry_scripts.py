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

import ast
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

from _fakes.recipe import compose_case, named_run
from omegaconf import OmegaConf

from rehearsal.config import validate_model_based_cfg
from rehearsal.embodiment_config import EmbodimentConfigs

ROOT = Path(__file__).resolve().parents[1]


def test_offline_training_uses_frozen_model_backends(monkeypatch, tmp_path):
    from _fakes.realworld import make_realworld_config, realworld_policy_assets

    policy = realworld_policy_assets(tmp_path / "realworld-policy")
    cfg = compose_case("aloha", overrides=[f"paths.realworld.policy={policy}"])
    model, _ = make_realworld_config(tmp_path, monkeypatch)
    cfg.world_model_env.model = OmegaConf.merge(
        OmegaConf.to_container(cfg.world_model_env.model, resolve=True), model
    )
    cfg = EmbodimentConfigs(validate_model_based_cfg(named_run(cfg))).first
    assert cfg.actor.model.model_type == "openpi"
    assert cfg.env.train.env_type == "realworld"
    assert cfg.world_model_env.model.model_type == "saros"
    assert "wan_impl" not in cfg.world_model_env.model
    assert "wan_pipeline" not in cfg.world_model_env.model
    assert "world_model_trainer" not in cfg
    assert "reward_model_trainer" not in cfg


def test_ci_installs_native_world_models():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    assert "submodules:" not in workflow
    assert "third_party" not in workflow
    assert "if: false" not in workflow
    assert not re.search(r"REHEARSAL_\w+_REPOSITORY\b", workflow)
    assert "secrets." not in workflow
    assert workflow.count("REHEARSAL_CUDA_HOME=/usr/local/cuda-13.0") == 2
    # Hosted runners are VMs without the container-injected libEGL.so.1 that
    # the installer's OpenGL precheck loads.
    assert workflow.count("libglvnd0 libglx0 libopengl0 libegl1") == 2


def test_ci_caches_the_causal_conv1d_wheel_by_its_build_identity():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()

    assert (
        workflow.count(
            "REHEARSAL_CAUSAL_CONV1D_WHEEL_DIR: ${{ runner.temp }}/causal-conv1d"
        )
        == 2
    )
    assert workflow.count("uses: actions/cache/restore@v4") == 2
    assert workflow.count("uses: actions/cache/save@v4") == 2
    (key,) = {
        line.strip()
        for line in workflow.splitlines()
        if line.strip().startswith('echo "key=causal-conv1d-')
    }
    for part in (
        "${RUNNER_OS}",
        "${python}",
        "torch${torch}",
        "cuda${cuda}",
        "arch${REHEARSAL_TORCH_CUDA_ARCH_LIST}",
        "${sdist}",
    ):
        assert part in key


def test_installer_uses_only_builtin_world_model_engines():
    installer = (ROOT / "scripts/install.sh").read_text()
    assert set(re.findall(r"REHEARSAL_\w+_REPOSITORY\b", installer)) == {
        "REHEARSAL_OPENPI_REPOSITORY"
    }
    assert "third_party" not in installer
    assert "diffsynth" not in installer.lower()
    for backend in ("saros", "cosmos", "gigaworld"):
        assert f"from rehearsal.world_models.{backend}." in installer
    assert "saros.training" not in installer


def test_installation_excludes_perceptual_metrics_and_backbone_downloads():
    for path in ("requirements/runtime.in", "pyproject.toml", "scripts/install.sh"):
        text = (ROOT / path).read_text().lower()
        assert "lpips" not in text, path
        assert "alexnet" not in text, path


def test_rehearsal_shell_entrypoints_are_syntax_valid():
    scripts = (
        ROOT / "scripts" / "install.sh",
        ROOT / "train.sh",
        ROOT / "scripts" / "runtime_env.sh",
    )
    for script in scripts:
        subprocess.run(["bash", "-n", str(script)], check=True, cwd=ROOT)


def test_install_help_has_no_install_side_effects():
    result = subprocess.run(
        ["bash", "scripts/install.sh", "--help"],
        check=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert "Install the REHEARSAL runtime" in result.stdout
    assert "--venv DIR" in result.stdout
    assert "REHEARSAL_VENV" in result.stdout
    assert "libglvnd0 libglx0 libopengl0" in result.stdout
    # No simulator is installed into or beside this runtime.
    assert "LIBERO" not in result.stdout
    assert "robotwin" not in result.stdout.lower()


def test_qwen_fastpath_spec_pins_the_kernels_and_preserves_core_versions():
    """Wheels come from the spec; causal-conv1d is built from a pinned sdist."""
    from packaging.requirements import Requirement

    requirements = ROOT / "requirements"
    runtime = (requirements / "runtime.in").read_text().splitlines()
    fastpath = (requirements / "qwen_fastpath.in").read_text().splitlines()
    constraints = (requirements / "runtime.constraints").read_text().splitlines()
    installer = (ROOT / "scripts" / "install.sh").read_text()
    assert "-r qwen_fastpath.in" in runtime
    assert "-c runtime.constraints" in fastpath
    packages = {
        requirement.name: requirement
        for line in fastpath
        if line.strip() and not line.startswith(("#", "-"))
        for requirement in [Requirement(line)]
    }
    assert set(packages) == {"flash-linear-attention", "fla-core"}
    assert packages["flash-linear-attention"].extras == {"cuda"}
    assert str(packages["flash-linear-attention"].specifier) == "==0.5.2"
    assert str(packages["fla-core"].specifier) == "==0.5.2"
    assert (
        "causal-conv1d/causal_conv1d-1.7.0.tar.gz" in installer
        or "/causal_conv1d-1.7.0.tar.gz" in installer
    )
    assert "CAUSAL_CONV1D_FORCE_BUILD=TRUE" in installer
    for pin in (
        "torch==2.14.1",
        "torchvision==0.29.1",
        "transformers==5.19.0",
        "triton==3.8.0",
        "flash-linear-attention==0.5.2",
        "fla-core==0.5.2",
        "causal-conv1d==1.7.0",
    ):
        assert pin in constraints


_FAKE_RUNTIME_PYTHON = """#!/usr/bin/env bash
# Stands in for the runtime interpreter: reports a build identity, "builds" a
# wheel and records each pip invocation.
set -eu
if [[ "$1" == -c ]]; then
    echo "${FAKE_IDENTITY}"
    exit 0
fi
echo "$*" >> "${FAKE_LOG}"
if [[ "$3" == wheel ]]; then
    while (($# > 0)); do
        if [[ "$1" == --wheel-dir ]]; then
            touch "$2/causal_conv1d-1.7.0-cp311-cp311-linux_x86_64.whl"
        fi
        shift
    done
fi
"""


def _install_causal_conv1d(tmp_path, wheel_dir, identity):
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True, exist_ok=True)
    python = venv / "bin" / "python"
    python.write_text(_FAKE_RUNTIME_PYTHON)
    python.chmod(0o755)
    log = tmp_path / "pip.log"
    log.write_text("")
    env = {
        key: value
        for key, value in os.environ.items()
        if key != "REHEARSAL_CAUSAL_CONV1D_WHEEL_DIR"
    }
    env.update(FAKE_IDENTITY=identity, FAKE_LOG=str(log))
    if wheel_dir is not None:
        env["REHEARSAL_CAUSAL_CONV1D_WHEEL_DIR"] = str(wheel_dir)
    subprocess.run(
        [
            "bash",
            "-c",
            'source "$1" && install_causal_conv1d "$2" /your/path/cuda',
            "bash",
            str(ROOT / "scripts" / "install.sh"),
            str(venv),
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    return log.read_text().splitlines()


def test_causal_conv1d_builds_from_the_pinned_sdist_by_default(tmp_path):
    (call,) = _install_causal_conv1d(tmp_path, None, "id")

    assert call.startswith("-m pip install ")
    assert "--no-deps --no-build-isolation causal-conv1d @ https://" in call
    assert call.endswith("/causal_conv1d-1.7.0.tar.gz")


def test_causal_conv1d_wheel_dir_reuses_only_a_matching_build(tmp_path):
    wheel_dir = tmp_path / "wheels"
    wheel = wheel_dir / "causal_conv1d-1.7.0-cp311-cp311-linux_x86_64.whl"

    # Cold: build from the pinned sdist into the directory, then install that.
    build, install = _install_causal_conv1d(tmp_path, wheel_dir, "torch=2.14.1")
    assert build.startswith("-m pip wheel ")
    assert f"--wheel-dir {wheel_dir} causal-conv1d @ https://" in build
    assert install == f"-m pip install --no-deps {wheel}"
    assert (wheel_dir / "causal-conv1d.identity").read_text() == "torch=2.14.1\n"

    # Warm: the same identity installs the kept wheel without building.
    assert _install_causal_conv1d(tmp_path, wheel_dir, "torch=2.14.1") == [
        f"-m pip install --no-deps {wheel}"
    ]

    # Any change to what the binary depends on rebuilds it.
    build, install = _install_causal_conv1d(tmp_path, wheel_dir, "torch=2.15.0")
    assert build.startswith("-m pip wheel ")
    assert (wheel_dir / "causal-conv1d.identity").read_text() == "torch=2.15.0\n"


def test_wan_runtime_has_no_flash_attention_2_build():
    """No FA2 wheel exists for torch 2.14 / CUDA 13; Saros uses PyTorch varlen."""
    requirements = ROOT / "requirements"
    assert not (requirements / "wan_attention.in").exists()
    assert "wan_attention.in" not in (requirements / "runtime.in").read_text()
    assert "flash-attn==" not in (requirements / "runtime.constraints").read_text()


def test_single_runtime_spec_pins_the_model_stack():
    requirements = (ROOT / "requirements" / "runtime.in").read_text()
    constraints = (ROOT / "requirements" / "runtime.constraints").read_text()
    dev_requirements = (ROOT / "requirements" / "dev.in").read_text()
    installer = (ROOT / "scripts" / "install.sh").read_text()
    openpi_patch = (
        ROOT / "patches" / "openpi" / "rehearsal-metadata.patch"
    ).read_text()

    assert "-c runtime.constraints" in requirements
    assert "-c runtime.constraints" in dev_requirements
    for pin in (
        "torch==2.14.1",
        "torchvision==0.29.1",
        "transformers==5.19.0",
        "sglang[diffusion]==0.5.22",
        "ray[default]==2.55.0",
        "matplotlib==3.10.8",
    ):
        assert pin in requirements, pin
    # RoboTwin's simulator stack and its gym wrapper left the runtime with it.
    declared = {
        line.split("==")[0].strip().lower()
        for line in requirements.splitlines()
        if line.strip() and not line.lstrip().startswith(("#", "-"))
    }
    for removed in (
        "gym",
        "lxml",
        "mplib",
        "pyperclip",
        "sapien",
        "toppra",
        "transforms3d",
        "trimesh",
    ):
        assert removed not in declared, removed
    assert "import gym\n" not in installer
    assert "gym.__version__" not in installer
    # Built by the installer, never resolved by pip.
    assert "openpi @" not in requirements
    # LIBERO and its renderer stack are gone from the runtime.
    for removed in ("libero", "robosuite", "mujoco", "bddl", "easydict"):
        assert removed not in requirements.lower(), removed
        assert removed not in installer.lower(), removed

    # gym-aloha and dm-control are imported nowhere in REHEARSAL; the OpenPI patch
    # drops gym-aloha, which also capped mujoco below 3.0.
    assert '-    "gym-aloha>=0.1.1",' in openpi_patch
    for dropped in ("gym-aloha", "dm-control", "mujoco==2.3.7"):
        assert dropped not in constraints, dropped
    # LeRobot pins gymnasium exactly and nothing else here needs a newer one.
    assert "gymnasium==0.29.1" in constraints

    # No second environment, no interpreter wrapper, no separate spec.
    assert not (ROOT / "requirements" / "simulator").exists()
    assert not (ROOT / "scripts" / "rehearsal-simulator-python").exists()
    assert "conda" not in installer

    # Constraint provenance carried over from the pre-merge resolution.
    assert "datasets==4.8.5" in constraints
    assert "huggingface-hub==1.33.0" in constraints
    # SGLang pins opencv-python-headless; one cv2 means both at the same build.
    assert "opencv-python==4.10.0.84" in constraints
    assert "opencv-python-headless==4.10.0.84" in constraints
    assert "rerun-sdk==0.23.1" in constraints
    assert "tokenizers==0.23.2" in constraints
    assert "sglang==0.5.22" in constraints


def test_installer_builds_at_final_path_and_pins_every_source():
    installer = (ROOT / "scripts" / "install.sh").read_text()

    assert ".rehearsal-env-stage" not in installer
    assert '"${python311}" -m venv "${rehearsal_venv}"' in installer
    assert "REHEARSAL_PYTHON311" in installer
    assert "GIT_LFS_SKIP_SMUDGE" in installer
    assert "rehearsal-metadata.patch" in installer
    assert "c5dc4b9296a1a4739bf52828f28a579f12dce763" in installer
    assert "0.1.0+rehearsal.tf519.noaloha.torch214.c5dc4b9" in installer
    assert "rehearsal-torch214.patch" in installer
    assert "already exists; remove it to reinstall" in installer
    assert "--resume-retries 10" in installer
    assert "--timeout 120" in installer
    assert "fetch_pinned_checkout" in installer
    assert "--filter=blob:none" not in installer
    assert 'cd "${rehearsal_venv}"' in installer


def test_installer_validates_cuda_before_the_runtime_path(tmp_path):
    # An existing target stops the installer after the toolkit check, before pip.
    nvcc = tmp_path / "toolkit/bin/nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text(
        '#!/bin/sh\necho "Cuda compilation tools, release 13.0, V13.0.88"\n'
    )
    nvcc.chmod(0o755)
    env = {"PATH": f"{nvcc.parent}:{os.defpath}"}
    command = ["bash", "scripts/install.sh", "--venv", str(tmp_path)]
    found = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    assert found.returncode == 2
    assert str(nvcc.parents[1].resolve()) in found.stdout
    assert "already exists" in found.stderr

    env["REHEARSAL_CUDA_HOME"] = str(tmp_path / "missing")
    invalid = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    assert invalid.returncode == 2
    assert "Invalid REHEARSAL_CUDA_HOME" in invalid.stderr


def test_without_a_toolkit_only_installation_requires_cuda(tmp_path):
    # Isolate this case from any CUDA installation on the test runner.
    result = subprocess.run(
        [
            "bash",
            "-c",
            """
            source scripts/install.sh
            rehearsal_cuda_candidates() { :; }
            rehearsal_bootstrap_runtime "$1"
            [[ -z "${CUDA_HOME-}" && -z "${REHEARSAL_CUDA_HOME-}" ]]
            install_rehearsal_runtime --venv "$1"
            """,
            "test",
            str(tmp_path),
        ],
        cwd=ROOT,
        env={"PATH": os.defpath},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "CUDA 13.0 toolkit not found" in result.stderr


def test_installer_uses_only_the_python311_it_is_given(tmp_path):
    def find(python):
        return subprocess.run(
            ["bash", "-c", "source scripts/install.sh; find_python311"],
            cwd=ROOT,
            env={"PATH": os.defpath, "REHEARSAL_PYTHON311": python},
            capture_output=True,
            text=True,
        )

    found = find(sys.executable)
    assert found.returncode == 0, found.stderr
    assert found.stdout.strip() == sys.executable
    other = tmp_path / "python"
    other.write_text("#!/bin/sh\nexit 1\n")
    other.chmod(0o755)
    missing = find(str(other))
    assert missing.returncode == 1
    assert "Python 3.11 was not found" in missing.stderr


def test_installer_validation_imports_only_existing_rehearsal_names():
    """The installer's final import check must not name removed REHEARSAL code.

    It runs only after a full multi-gigabyte install, so a stale name there
    (the removed ``load_qwen35_dependencies``) failed every fresh install while
    already-built runtimes kept working.
    """
    installer = (ROOT / "scripts" / "install.sh").read_text()
    start = installer.index("run_in_rehearsal_runtime -c '\nimport importlib.metadata")
    body_start = installer.index("\n", start) + 1
    body = installer[body_start : installer.index("\n'\n", body_start)]
    names = [
        (node.module, alias.name)
        for node in ast.walk(ast.parse(body))
        if isinstance(node, ast.ImportFrom)
        and node.module is not None
        and node.module.split(".")[0] == "rehearsal"
        for alias in node.names
    ]

    assert names, "the installer validation imports no REHEARSAL code"
    for module, name in names:
        assert hasattr(importlib.import_module(module), name), f"{module}.{name}"


def test_installer_extra_index_is_overridable_and_reaches_every_pip_install():
    installer = (ROOT / "scripts" / "install.sh").read_text()

    # No mirror unless one is given.
    assert (
        'readonly PIP_EXTRA_INDEX_URL="${REHEARSAL_PIP_EXTRA_INDEX_URL-}"' in installer
    )
    # Safe expansion keeps an empty array from tripping "set -u".
    expansion = '${PIP_EXTRA_INDEX_ARGS[@]+"${PIP_EXTRA_INDEX_ARGS[@]}"}'
    # Every pip install: bootstrap, requirements and the editable rehearsal.
    assert installer.count(expansion) == 3
    for network_args in ("PIP_BOOTSTRAP_NETWORK_ARGS", "PIP_NETWORK_ARGS"):
        assert '"${' + network_args + '[@]}" ' + expansion in installer


def test_installer_exit_traps_can_read_their_cleanup_state():
    """Regression: an EXIT trap runs after the installing function returned.

    Declaring this state with "local" left it out of scope inside the trap, so
    under "set -u" the trap itself aborted. That skipped the cleanup, left a
    half-built environment behind, and reported success for a failed install.
    """
    installer = (ROOT / "scripts" / "install.sh").read_text()
    lines = installer.splitlines()

    for variable in (
        "rehearsal_venv",
        "rehearsal_created",
        "openpi_source_dir",
        "openpi_wheel_dir",
    ):
        assert f"local {variable}=" not in installer
        assert f"local -a {variable}" not in installer
        # Declared at script scope, hence unindented.
        assert any(line.startswith(f"{variable}=") for line in lines), (
            f"{variable} is not script-scoped"
        )

    # The handler must propagate the real status; "return" from an EXIT trap
    # leaves the shell's exit status untouched.
    assert 'return "${status}"' not in installer
    assert installer.count('exit "${status}"') == 1


def test_installer_traps_cover_interrupts_and_partial_environments():
    """A Ctrl-C must not leave a half-built environment in place.

    Bash does not run an EXIT trap for an untrapped signal, so an interrupted
    install would leave a partial environment behind.
    """
    installer = (ROOT / "scripts" / "install.sh").read_text()

    handler = "cleanup_rehearsal_install"
    assert f"trap {handler} EXIT" in installer
    assert f"trap '{handler} 130' INT" in installer
    assert f"trap '{handler} 143' TERM" in installer

    # One handler disarming, one success path releasing; no bare EXIT trap is
    # left, otherwise a signal would bypass cleanup again.
    assert installer.count("trap - EXIT INT TERM") == 2
    assert "trap - EXIT\n" not in installer

    # On a signal, $? still holds the last completed command's status, usually
    # 0, so the handler takes its status as an argument instead.
    assert installer.count('status="$1"') == 1

    # Claimed before creation, so an interrupt inside `python -m venv` still
    # removes the partial runtime.
    assert installer.index("rehearsal_created=1") < installer.index(
        '"${python311}" -m venv "${rehearsal_venv}"'
    )


def test_openpi_metadata_patch_is_well_formed():
    patch_path = ROOT / "patches" / "openpi" / "rehearsal-metadata.patch"

    result = subprocess.run(
        ["git", "apply", "--numstat", str(patch_path)],
        check=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert "pyproject.toml" in result.stdout
    patch = patch_path.read_text()
    assert 'version = "0.1.0+rehearsal.tf519.noaloha.c5dc4b9"' in patch
    assert '"transformers==5.19.0"' in patch
    # SGLang pins imageio==2.36.0, below upstream OpenPI's floor.
    assert '+    "imageio>=2.36.0",' in patch
    # Dropping gym-aloha is what frees mujoco to the version LIBERO needs.
    assert '-    "gym-aloha>=0.1.1",' in patch


def test_rehearsal_launchers_do_not_use_global_process_cleanup():
    forbidden = ("ray stop", "pkill", "killall")
    for launcher in (
        ROOT / "train.sh",
        ROOT / "rehearsal/cli/launch.py",
        ROOT / "rehearsal/cli/ray_session.py",
    ):
        source = launcher.read_text()
        assert all(command not in source for command in forbidden)


def test_cosmos_runs_in_the_one_runtime():
    """Cosmos3 serves in the same runtime as Saros."""
    installer = (ROOT / "scripts" / "install.sh").read_text()
    assert "--runtime" not in installer
    assert ".venv-" not in installer
    assert not (ROOT / "requirements" / "cosmos").exists()
    assert not (ROOT / "patches" / "openpi" / "rehearsal-torch210.patch").exists()
    runtime = (ROOT / "requirements" / "runtime.in").read_text()
    assert "cosmos-framework" not in runtime
    assert all(name in runtime.split() for name in ("loguru", "attrs", "hydra-core"))
    assert runtime.count("flash_attn_3-3.0.1-cp310-abi3-manylinux_2_28_x86_64.whl") == 1
    assert "load_cosmos_engine_class" in installer
