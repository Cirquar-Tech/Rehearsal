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
# Run the ray-marked test modules: bash scripts/run_ray_tests.sh [MODULE...]
#
# Ray state leaks between modules inside one pytest process, so each module runs
# in an interpreter of its own against a fresh private CPU cluster. Each cluster
# runs in its own process group and is stopped by signalling that group: `ray
# stop` would stop every Ray process of the user on the machine. Without
# arguments, every module carrying `pytestmark = pytest.mark.ray` runs.

set -uo pipefail

readonly ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/runtime_env.sh"
rehearsal_bootstrap_runtime "${ROOT_DIR}" || exit 1
cd "${ROOT_DIR}"
readonly RAY="$(dirname "${REHEARSAL_PYTHON}")/ray"

if (($# > 0)); then
    modules=("$@")
else
    # Anchored on the assignment: an unanchored pattern also matches files that
    # merely mention the marker.
    mapfile -t modules < <(grep -rl '^pytestmark = pytest.mark.ray' tests --include='test_*.py' | sort)
    if ((${#modules[@]} == 0)); then
        echo "No ray-marked modules were found; the marker split is broken." >&2
        exit 1
    fi
fi

exit_code=0
for module in "${modules[@]}"; do
    echo "::group::${module}"
    temp_dir="$(mktemp -d)"
    # Free ports for the listeners whose defaults are fixed (6379, 10001,
    # 52365): another Ray cluster on the same machine may hold them, and one
    # listener that fails to bind stops the whole cluster.
    read -r port client_port agent_port < <("${REHEARSAL_PYTHON}" -c '
import socket
sockets = [socket.socket() for _ in range(3)]
for s in sockets:
    s.bind(("127.0.0.1", 0))
print(*(s.getsockname()[1] for s in sockets))
')
    # The workers import the fakes under tests/.
    PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/tests" setsid "${RAY}" start --head --block \
        --port "${port}" --ray-client-server-port "${client_port}" \
        --dashboard-agent-listen-port "${agent_port}" --num-cpus 8 --num-gpus 0 \
        --temp-dir "${temp_dir}" --include-dashboard false --disable-usage-stats \
        >"${temp_dir}/start.log" 2>&1 &
    cluster=$!
    until grep -q 'Ray runtime started' "${temp_dir}/start.log"; do
        if ! kill -0 "${cluster}" 2>/dev/null; then
            cat "${temp_dir}/start.log" >&2
            break
        fi
        sleep 1
    done
    if kill -0 "${cluster}" 2>/dev/null; then
        RAY_ADDRESS="127.0.0.1:${port}" "${REHEARSAL_PYTHON}" -m pytest -q -m ray "${module}" || exit_code=1
        kill -TERM -- "-${cluster}"
    else
        echo "The Ray cluster for ${module} did not start." >&2
        exit_code=1
    fi
    wait "${cluster}" 2>/dev/null
    rm -rf "${temp_dir}"
    echo "::endgroup::"
done
exit "${exit_code}"
