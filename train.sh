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
#
# Launch an offline MBRL recipe; see `bash train.sh --help` and rehearsal/cli/launch.py.

set -Eeuo pipefail

readonly ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${ROOT_DIR}/scripts/runtime_env.sh"
rehearsal_bootstrap_runtime "${ROOT_DIR}"
# Relative paths in the config (assets, logs) are relative to the repository.
cd "${ROOT_DIR}"

if [[ ! -x "${REHEARSAL_PYTHON}" ]]; then
    echo "REHEARSAL runtime Python is not executable: ${REHEARSAL_PYTHON}" >&2
    echo "Install it with: bash scripts/install.sh" >&2
    exit 1
fi
# Run this checkout's code in the launcher and every Ray worker it starts.
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
exec "${REHEARSAL_PYTHON}" -m rehearsal.cli.launch "$@"
