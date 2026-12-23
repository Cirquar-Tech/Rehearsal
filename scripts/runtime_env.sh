#!/usr/bin/env bash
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

# The installer and every launch use the same toolkit selection. Sourcing
# this file only defines functions, leaving the caller's environment intact.

rehearsal_cuda_candidates() {
    if [[ -n "${REHEARSAL_CUDA_HOME:-}" ]]; then
        printf '%s\n' "${REHEARSAL_CUDA_HOME}"
        return
    fi
    if [[ -n "${CUDA_HOME:-}" ]]; then
        printf '%s\n' "${CUDA_HOME}"
    fi
    # PATH may contain several releases or a symlink to a toolkit's nvcc.
    local nvcc
    while IFS= read -r nvcc; do
        nvcc="$(realpath "${nvcc}")" || continue
        printf '%s\n' "${nvcc%/bin/nvcc}"
    done < <(type -aP nvcc)
    printf '%s\n' /usr/local/cuda-13.0 /usr/local/cuda
}

# Print the first compatible toolkit root. An empty result lets CPU-only
# commands such as --check-config run on machines without a toolkit.
rehearsal_find_cuda_home() {
    local home version
    while IFS= read -r home; do
        [[ -x "${home}/bin/nvcc" ]] || continue
        version="$("${home}/bin/nvcc" --version 2>/dev/null)" || continue
        if [[ "${version}" == *"release 13.0,"* ]]; then
            realpath "${home}"
            return
        fi
    done < <(rehearsal_cuda_candidates)
    if [[ -n "${REHEARSAL_CUDA_HOME:-}" ]]; then
        echo "Invalid REHEARSAL_CUDA_HOME=${REHEARSAL_CUDA_HOME}: expected a CUDA 13.0 toolkit with bin/nvcc." >&2
        return 2
    fi
}

# Ray workers inherit the environment of the shell that runs `ray start`.
rehearsal_bootstrap_runtime() {
    local root="$1"
    # The one runtime for every world model: .venv in the repository, or
    # REHEARSAL_VENV for one installed elsewhere (install.sh --venv DIR); a
    # relative REHEARSAL_VENV is relative to the repository.
    local runtime_dir="${REHEARSAL_VENV:-.venv}"
    [[ "${runtime_dir}" == /* ]] || runtime_dir="${root}/${runtime_dir}"
    export REHEARSAL_PYTHON="${runtime_dir}/bin/python"
    # SGLang compiles kernels at runtime (nvcc from the CUDA 13.0 toolkit,
    # ninja from the runtime) and preloads torch_memory_saver, whose hook
    # links the CUDA 13 runtime shipped as a wheel. Every worker inherits
    # these from the driver.
    local cuda_home
    cuda_home="$(rehearsal_find_cuda_home)" || return 2
    if [[ -n "${cuda_home}" ]]; then
        export REHEARSAL_CUDA_HOME="${cuda_home}" CUDA_HOME="${cuda_home}"
        export PATH="${runtime_dir}/bin:${cuda_home}/bin:${PATH}"
    fi
    local cuda_runtime="${runtime_dir}/lib/python3.11/site-packages/nvidia/cu13/lib"
    if [[ -d "${cuda_runtime}" ]]; then
        export LD_LIBRARY_PATH="${cuda_runtime}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
    # Process defaults every Rehearsal process shares; a value already set wins.
    export PYTHONNOUSERSITE="${PYTHONNOUSERSITE-1}"  # only the runtime's packages
    export PYTHONUNBUFFERED="${PYTHONUNBUFFERED-1}"
    export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM-false}"
    # Many processes per node compile with torch.compile: one compile thread each.
    export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS-1}"
    # GPU indices in nvidia-smi's order, the same in every process.
    export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER-PCI_BUS_ID}"
    export RAY_USAGE_STATS_ENABLED="${RAY_USAGE_STATS_ENABLED-0}"
    # Ray's own gRPC transport is direct, and gRPC honours these variables. W&B
    # takes its proxy from WANDB_HTTPS_PROXY instead.
    unset http_proxy https_proxy all_proxy grpc_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY GRPC_PROXY
}
