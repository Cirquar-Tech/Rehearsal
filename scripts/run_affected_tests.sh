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
# Run the test modules the given paths can affect.
#
#   scripts/run_affected_tests.sh rehearsal/envs/sim_service.py
#   scripts/run_affected_tests.sh --changed-from origin/main
#   scripts/run_affected_tests.sh            # everything dirty vs origin/main
#
# Ray-marked modules are excluded: they each need their own interpreter and
# cluster. When selection includes one, the command that runs it is printed.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/runtime_env.sh"
rehearsal_bootstrap_runtime "${ROOT_DIR}"
cd "${ROOT_DIR}"
PYTHON="${REHEARSAL_PYTHON}"

if [[ $# -eq 0 ]]; then
    set -- --changed-from origin/main
fi

selected="$("${PYTHON}" tools/affected_tests.py "$@" --format pytest)"

if [[ -z "${selected}" ]]; then
    echo "No test module is affected by these paths."
    exit 0
fi

# Report ray modules rather than running them in this process.
ray_selected=()
run_selected=()
for module in ${selected}; do
    if grep -q '^pytestmark = pytest.mark.ray' "${module}" 2>/dev/null; then
        ray_selected+=("${module}")
    else
        run_selected+=("${module}")
    fi
done

if [[ ${#ray_selected[@]} -gt 0 ]]; then
    echo "Ray modules affected; run them with:"
    echo "    bash scripts/run_ray_tests.sh ${ray_selected[*]}"
fi

if [[ ${#run_selected[@]} -eq 0 ]]; then
    exit 0
fi

echo "Running ${#run_selected[@]} affected test module(s)."
exec "${PYTHON}" -m pytest -q -m "not ray" "${run_selected[@]}"
