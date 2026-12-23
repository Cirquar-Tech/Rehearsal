#!/usr/bin/env bash

set -Eeuo pipefail

readonly ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/runtime_env.sh"
readonly OPENPI_REPOSITORY="${REHEARSAL_OPENPI_REPOSITORY:-https://github.com/RLinf/openpi.git}"
readonly OPENPI_COMMIT="c5dc4b9296a1a4739bf52828f28a579f12dce763"
# causal-conv1d (Qwen3.5 fast path) has no torch 2.14 / CUDA 13 wheel: build
# this sdist against the selected CUDA 13.0 toolkit.
readonly CAUSAL_CONV1D_SDIST="https://files.pythonhosted.org/packages/f4/d1/eba27735f31bd5527d39a3c7f693e6ded7b844cab275db719a15ad37b6cd/causal_conv1d-1.7.0.tar.gz"
readonly -a PIP_BOOTSTRAP_NETWORK_ARGS=(--retries 10 --timeout 120)
readonly -a PIP_NETWORK_ARGS=(--retries 10 --resume-retries 10 --timeout 120)
# An additional pip index (a nearby PyPI mirror) for every pip install; exact
# requirements stay fixed across indexes. None by default.
readonly PIP_EXTRA_INDEX_URL="${REHEARSAL_PIP_EXTRA_INDEX_URL-}"
PIP_EXTRA_INDEX_ARGS=()
if [[ -n "${PIP_EXTRA_INDEX_URL}" ]]; then
    PIP_EXTRA_INDEX_ARGS=(--extra-index-url "${PIP_EXTRA_INDEX_URL}")
fi
readonly -a PIP_EXTRA_INDEX_ARGS

# State the EXIT traps below need, deliberately script-scoped. An EXIT trap runs
# after the installing function has already returned, so function-local values
# are out of scope by then: under `set -u` that aborts the trap itself, which
# silently skips the cleanup and discards the real exit status.
rehearsal_venv=""
rehearsal_created=0
openpi_source_dir=""
openpi_wheel_dir=""

usage() {
    cat <<'EOF'
Install the REHEARSAL runtime.

Usage:
  bash scripts/install.sh [options]

Options:
  --venv DIR      Runtime directory (default: .venv; or set REHEARSAL_VENV)
  -h, --help      Show this help

One environment holds the whole stack: OpenPI, the world models (Saros, Cosmos3
and GigaWorld-1, included in Rehearsal) and SGLang
0.5.22, which serves the world models and the reward models, on torch 2.14.1 /
CUDA 13. Installation and training look for CUDA Toolkit 13.0 in CUDA_HOME,
on PATH, then in /usr/local/cuda-13.0 and /usr/local/cuda. SGLang compiles
kernels at runtime and causal-conv1d is built from source. Policy,
world-model, reward and environment workers all run under one interpreter, and
`rehearsal` stays editable for every one of them. No simulator is installed: RoboCasa and
realworld train from recordings. The runtime directory must not exist yet; to reinstall,
remove it first.

Requires Python 3.11 exactly: REHEARSAL_PYTHON311, else python3.11 on PATH. The
pinned OpenCV build loads GLVND, so the OpenGL libraries must be installed
(apt-get install -y libglvnd0 libglx0 libopengl0).

Network overrides:
  REHEARSAL_OPENPI_REPOSITORY   OpenPI Git URL or local bare repository
  REHEARSAL_PIP_EXTRA_INDEX_URL Additional pip index, such as a nearby PyPI mirror
                           (default: none)

Runtime:
  REHEARSAL_CUDA_HOME           Override CUDA 13.0 toolkit discovery (optional)
  REHEARSAL_TORCH_CUDA_ARCH_LIST  causal-conv1d build targets (default: 8.0;9.0)
  REHEARSAL_CAUSAL_CONV1D_WHEEL_DIR
                           Keep the built causal-conv1d wheel in this directory
                           and reuse it when the sdist, Python, torch, CUDA and
                           build targets match (unset: build every time)
EOF
}

fetch_pinned_checkout() {
    local repository="$1"
    local commit="$2"
    local destination="$3"
    local label="$4"

    git -C "${destination}" init
    git -C "${destination}" remote add origin "${repository}"
    git -C "${destination}" fetch --depth 1 origin "${commit}"
    git -C "${destination}" checkout --detach FETCH_HEAD
    [[ "$(git -C "${destination}" rev-parse HEAD)" == "${commit}" ]] || {
        echo "${label} checkout did not resolve to ${commit}." >&2
        return 1
    }
}

find_python311() {
    local python="${REHEARSAL_PYTHON311:-python3.11}"
    if "${python}" -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 11))' \
        >/dev/null 2>&1; then
        command -v "${python}"
        return 0
    fi
    echo "Python 3.11 was not found: install one (for example uv python install 3.11) and set REHEARSAL_PYTHON311 to it, or put python3.11 on PATH." >&2
    return 1
}

# Build causal-conv1d from the pinned sdist against the runtime's torch. With
# REHEARSAL_CAUSAL_CONV1D_WHEEL_DIR set, the built wheel is kept there together with
# the identity it was built for (sdist, Python, torch, CUDA, architectures) and
# reused by later installs whose identity matches; on a mismatch the wheel there
# is rebuilt and replaced.
install_causal_conv1d() {
    local venv="$1"
    local cuda_home="$2"
    local arch_list="${REHEARSAL_TORCH_CUDA_ARCH_LIST:-8.0;9.0}"
    local wheel_dir="${REHEARSAL_CAUSAL_CONV1D_WHEEL_DIR:-}"
    local requirement="causal-conv1d @ ${CAUSAL_CONV1D_SDIST}"
    local -a build_env=(
        PATH="${venv}/bin:${cuda_home}/bin:${PATH}"
        CUDA_HOME="${cuda_home}"
        CAUSAL_CONV1D_FORCE_BUILD=TRUE
        TORCH_CUDA_ARCH_LIST="${arch_list}"
        MAX_JOBS="${MAX_JOBS:-16}"
    )

    if [[ -z "${wheel_dir}" ]]; then
        env "${build_env[@]}" "${venv}/bin/python" -m pip install \
            "${PIP_NETWORK_ARGS[@]}" --no-deps --no-build-isolation "${requirement}"
        return
    fi

    local identity stamp="${wheel_dir}/causal-conv1d.identity"
    local -a wheels=()
    identity="$("${venv}/bin/python" -c '
import sys

import torch

print(
    f"sdist={sys.argv[1]} python=cp{sys.version_info[0]}{sys.version_info[1]} "
    f"torch={torch.__version__} cuda={torch.version.cuda} arch={sys.argv[2]}"
)
' "${CAUSAL_CONV1D_SDIST}" "${arch_list}")"
    mkdir -p "${wheel_dir}"
    mapfile -t wheels < <(find "${wheel_dir}" -maxdepth 1 -type f -name 'causal_conv1d-*.whl')
    if ((${#wheels[@]} == 1)) && [[ -f "${stamp}" && "$(<"${stamp}")" == "${identity}" ]]; then
        echo "Reusing the causal-conv1d wheel in ${wheel_dir} (${identity})."
        "${venv}/bin/python" -m pip install --no-deps "${wheels[0]}"
        return
    fi

    echo "Building causal-conv1d into ${wheel_dir} (${identity})."
    rm -f -- "${stamp}" ${wheels[@]+"${wheels[@]}"}
    env "${build_env[@]}" "${venv}/bin/python" -m pip wheel \
        "${PIP_NETWORK_ARGS[@]}" --no-deps --no-build-isolation \
        --wheel-dir "${wheel_dir}" "${requirement}"
    mapfile -t wheels < <(find "${wheel_dir}" -maxdepth 1 -type f -name 'causal_conv1d-*.whl')
    if ((${#wheels[@]} != 1)); then
        echo "The causal-conv1d build left ${#wheels[@]} wheels in ${wheel_dir}." >&2
        return 1
    fi
    "${venv}/bin/python" -m pip install --no-deps "${wheels[0]}"
    printf '%s\n' "${identity}" > "${stamp}"
}

install_rehearsal_runtime() {
    rehearsal_venv="${REHEARSAL_VENV:-}"

    while (($# > 0)); do
        case "$1" in
            --venv)
                [[ -n "${2:-}" ]] || {
                    echo "--venv requires a directory." >&2
                    return 2
                }
                rehearsal_venv="$2"
                shift 2
                ;;
            -h|--help)
                usage
                return 0
                ;;
            *)
                echo "Unknown option: $1" >&2
                usage >&2
                return 2
                ;;
        esac
    done

    rehearsal_venv="$(realpath -m "${rehearsal_venv:-${ROOT_DIR}/.venv}")"
    local requirements_dir="${ROOT_DIR}/requirements"
    if [[ "${rehearsal_venv}" == "/" || "${rehearsal_venv}" == "${ROOT_DIR}" ]]; then
        echo "Refusing unsafe runtime path: ${rehearsal_venv}" >&2
        return 2
    fi
    local cuda_home
    cuda_home="$(rehearsal_find_cuda_home)" || return 2
    if [[ -z "${cuda_home}" ]]; then
        echo "CUDA 13.0 toolkit not found. Install it or set REHEARSAL_CUDA_HOME to the directory containing bin/nvcc." >&2
        return 2
    fi
    echo "Using CUDA Toolkit 13.0 at ${cuda_home}"
    if [[ -e "${rehearsal_venv}" ]]; then
        echo "${rehearsal_venv} already exists; remove it to reinstall." >&2
        return 2
    fi

    local python311
    python311="$(find_python311)"

    # A failed or interrupted install leaves neither scratch directories nor a
    # partial runtime behind.
    cleanup_rehearsal_install() {
        local status=$?
        if (($# > 0)); then
            status="$1"
        fi
        trap - EXIT INT TERM
        local scratch
        for scratch in "${openpi_source_dir}" "${openpi_wheel_dir}"; do
            if [[ -n "${scratch}" && -d "${scratch}" ]]; then
                rm -rf -- "${scratch}"
            fi
        done
        if [[ "${status}" -ne 0 && "${rehearsal_created}" -eq 1 && -e "${rehearsal_venv}" ]]; then
            echo "REHEARSAL runtime installation failed; removing ${rehearsal_venv}." >&2
            rm -rf -- "${rehearsal_venv}"
        fi
        exit "${status}"
    }
    trap cleanup_rehearsal_install EXIT
    trap 'cleanup_rehearsal_install 130' INT
    trap 'cleanup_rehearsal_install 143' TERM

    # LeRobot tracks test artifacts with Git LFS; REHEARSAL needs its source, not
    # those checkout-time weights. Avoid making installation depend on LFS.
    export GIT_LFS_SKIP_SMUDGE="${GIT_LFS_SKIP_SMUDGE:-1}"

    run_in_rehearsal_runtime() {
        PYTHONNOUSERSITE=1 "${rehearsal_venv}/bin/python" "$@"
    }

    rehearsal_created=1
    "${python311}" -m venv "${rehearsal_venv}"
    "${rehearsal_venv}/bin/python" -m pip install --upgrade \
        "${PIP_BOOTSTRAP_NETWORK_ARGS[@]}" ${PIP_EXTRA_INDEX_ARGS[@]+"${PIP_EXTRA_INDEX_ARGS[@]}"} \
        pip==25.1.1 setuptools==75.8.0 wheel==0.45.1 \
        build==1.2.2.post1 hatchling==1.27.0

    openpi_source_dir="$(mktemp -d /tmp/rehearsal-openpi-source.XXXXXX)"
    openpi_wheel_dir="$(mktemp -d /tmp/rehearsal-openpi-wheel.XXXXXX)"
    fetch_pinned_checkout \
        "${OPENPI_REPOSITORY}" "${OPENPI_COMMIT}" "${openpi_source_dir}" OpenPI
    git -C "${openpi_source_dir}" apply \
        "${ROOT_DIR}/patches/openpi/rehearsal-metadata.patch"
    git -C "${openpi_source_dir}" apply \
        "${ROOT_DIR}/patches/openpi/rehearsal-torch214.patch"
    local source_date_epoch
    source_date_epoch="$(git -C "${openpi_source_dir}" show -s --format=%ct HEAD)"
    SOURCE_DATE_EPOCH="${source_date_epoch}" \
        "${rehearsal_venv}/bin/python" -m build --wheel --no-isolation \
        --outdir "${openpi_wheel_dir}" "${openpi_source_dir}"
    SOURCE_DATE_EPOCH="${source_date_epoch}" \
        "${rehearsal_venv}/bin/python" -m build --wheel --no-isolation \
        --outdir "${openpi_wheel_dir}" \
        "${openpi_source_dir}/packages/openpi-client"
    local openpi_wheel openpi_client_wheel
    openpi_wheel="$(find "${openpi_wheel_dir}" -maxdepth 1 -type f -name 'openpi-*.whl' -print -quit)"
    openpi_client_wheel="$(find "${openpi_wheel_dir}" -maxdepth 1 -type f -name 'openpi_client-*.whl' -print -quit)"
    [[ -f "${openpi_wheel}" && -f "${openpi_client_wheel}" ]] || {
        echo "OpenPI wheel build did not produce both distributions." >&2
        return 1
    }

    "${rehearsal_venv}/bin/python" -m pip install \
        "${PIP_NETWORK_ARGS[@]}" ${PIP_EXTRA_INDEX_ARGS[@]+"${PIP_EXTRA_INDEX_ARGS[@]}"} \
        -r "${requirements_dir}/runtime.in" \
        -r "${requirements_dir}/dev.in" \
        "${openpi_client_wheel}" "${openpi_wheel}"
    "${rehearsal_venv}/bin/python" -m pip install \
        "${PIP_NETWORK_ARGS[@]}" ${PIP_EXTRA_INDEX_ARGS[@]+"${PIP_EXTRA_INDEX_ARGS[@]}"} \
        -c "${requirements_dir}/runtime.constraints" \
        -e "${ROOT_DIR}"

    # Build against torch from this runtime; ninja comes from the runtime too.
    install_causal_conv1d "${rehearsal_venv}" "${cuda_home}"

    # Validate outside the source tree, so that project metadata in the
    # repository root is not mistaken for part of the runtime's package set.
    (
        cd "${rehearsal_venv}"
        "${rehearsal_venv}/bin/python" -m pip check
    )
    # One validation for one environment: every worker imports from this
    # interpreter, so the whole model stack must import together.
    (
        cd "${rehearsal_venv}"
        run_in_rehearsal_runtime -c '
import importlib.metadata
import importlib.util

import gymnasium
import numpy
import ray
import torch
import torchvision
import transformers
import rehearsal
from openpi.models.pi0_config import Pi0Config
from transformers import Qwen3_5Model
from rehearsal.critics.qwen.fsdp import FSDPCompatibleQwenVision
from rehearsal.policies.openpi.policy import Pi05Policy
from rehearsal.policies.openpi.pi0_compat import PI0PytorchCompat
from rehearsal.training.loop import train

assert ray.__version__ == "2.55.0"
assert numpy.__version__ == "2.2.6", numpy.__version__
assert torch.__version__.startswith("2.14.1")
assert torchvision.__version__.startswith("0.29.1")
assert transformers.__version__ == "5.19.0"
assert torch.version.cuda is not None
assert torch.version.cuda.startswith("13.0")
assert torch.distributed.is_nccl_available()
assert gymnasium.__version__ == "0.29.1", gymnasium.__version__
assert importlib.metadata.version("openpi") == "0.1.0+rehearsal.tf519.noaloha.torch214.c5dc4b9"
requirements = importlib.metadata.requires("openpi") or []
assert "transformers==5.19.0" in requirements
assert not any(requirement.startswith("gym-aloha") for requirement in requirements)
with torch.device("meta"):
    model = PI0PytorchCompat(Pi0Config(pi05=True, dtype="float32"))
assert model.paligemma_with_expert.gemma_expert.model.layers[0].__class__.__name__ == "GemmaDecoderLayer"
import causal_conv1d  # noqa: F401
import sglang
from rehearsal.world_models.cosmos.model import load_cosmos_engine_class
from rehearsal.world_models.gigaworld.model import load_gigaworld_engine_class
from rehearsal.world_models.saros.bridge import load_saros_engine_class

assert sglang.__version__ == "0.5.22"
assert importlib.util.find_spec("sglang.multimodal_gen") is not None
# Check the installed engine entry points without importing CUDA kernels.
for load in (load_saros_engine_class, load_cosmos_engine_class, load_gigaworld_engine_class):
    assert load().__module__.startswith("rehearsal.")
assert importlib.metadata.version("flash-attn-3") == "3.0.1"
'
    )

    "${rehearsal_venv}/bin/pip" --version
    "${rehearsal_venv}/bin/ray" --version
    "${rehearsal_venv}/bin/torchrun" --help >/dev/null

    rm -rf -- "${openpi_source_dir}" "${openpi_wheel_dir}"
    openpi_source_dir=""
    openpi_wheel_dir=""

    trap - EXIT INT TERM
    echo "REHEARSAL runtime is ready:"
    echo "  python:   ${rehearsal_venv}/bin/python"
}

# Sourcing defines the functions without installing (the tests do this).
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    install_rehearsal_runtime "$@"
fi
