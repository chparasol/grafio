#!/usr/bin/env bash
# End-to-end GPU Direct regression for a configured remote NVMe-oF target.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/env_setup.sh"

TRID="${TRID:-}"
GPU="${GPU:-0}"
NSID="${NSID:-1}"
LBA="${LBA:-0}"
LBA_COUNT="${LBA_COUNT:-1}"
LOCAL_CTRL_PATH="${LOCAL_CTRL_PATH:-/dev/libnvm0}"
CACHE_WORKERS="${CACHE_WORKERS:-8}"
REDUCTION_WORKERS="${REDUCTION_WORKERS:-4}"
REDUCTION_THREADS="${REDUCTION_THREADS:-256}"
ARRAY_WORKERS="${ARRAY_WORKERS:-8}"

PAGE_CACHE_BINARY="${PAGE_CACHE_BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-page-cache-smoke}"
GPU_DIRECT_PROBE_BINARY="${GPU_DIRECT_PROBE_BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-gpu-direct-probe}"
CACHE_BENCH_BINARY="${CACHE_BENCH_BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-cache-bench}"
ENV_PROBE_SCRIPT="${ENV_PROBE_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_gpu_direct_env_probe.sh}"
GDRDRV_ENSURE_SCRIPT="${GDRDRV_ENSURE_SCRIPT:-${ROOT_DIR}/scripts/ensure_gdrdrv_device.sh}"
GPU_DIRECT_PROBE_SCRIPT="${GPU_DIRECT_PROBE_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_gpu_direct_probe.sh}"
CACHE_BENCH_SCRIPT="${CACHE_BENCH_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_cache_bench_multiqueue.sh}"
REDUCTION_COMPARE_SCRIPT="${REDUCTION_COMPARE_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_reduction_bench_compare.sh}"
ARRAY_COMPARE_SCRIPT="${ARRAY_COMPARE_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_array_bench_compare.sh}"

require_executable() {
  local path="$1"
  if [[ ! -x "${path}" ]]; then
    echo "Missing executable: ${path}" >&2
    exit 1
  fi
}

run_step() {
  local name="$1"
  shift
  echo
  echo "==> ${name}"
  "$@"
}

if [[ -z "${TRID}" ]]; then
  echo "TRID is not set. Configure GRAFIO_REMOTE_TRID in scripts/env.local.sh." >&2
  exit 1
fi

require_executable "${PAGE_CACHE_BINARY}"
require_executable "${GPU_DIRECT_PROBE_BINARY}"
require_executable "${CACHE_BENCH_BINARY}"
require_executable "${ENV_PROBE_SCRIPT}"
require_executable "${GDRDRV_ENSURE_SCRIPT}"
require_executable "${GPU_DIRECT_PROBE_SCRIPT}"
require_executable "${CACHE_BENCH_SCRIPT}"
require_executable "${REDUCTION_COMPARE_SCRIPT}"
require_executable "${ARRAY_COMPARE_SCRIPT}"

run_step "Ensure GDRCopy device" "${GDRDRV_ENSURE_SCRIPT}"
run_step "GPU Direct environment probe" "${ENV_PROBE_SCRIPT}"

run_step "Page-cache GPU Direct smoke" \
  env BAM_PAGE_CACHE_SMOKE_GPU_DIRECT=1 "${PAGE_CACHE_BINARY}" \
  -r "${TRID}" -n "${NSID}" -l "${LBA}" -u "${GPU}" -p "${LOCAL_CTRL_PATH}"

run_step "GPU Direct probe" \
  env TRID="${TRID}" GPU="${GPU}" NSID="${NSID}" LBA="${LBA}" \
  LBA_COUNT="${LBA_COUNT}" BINARY="${GPU_DIRECT_PROBE_BINARY}" "${GPU_DIRECT_PROBE_SCRIPT}"

run_step "Remote cache benchmark with GPU Direct" \
  env TRID="${TRID}" GPU="${GPU}" WORKERS="${CACHE_WORKERS}" \
  BINARY="${CACHE_BENCH_BINARY}" BAM_REMOTE_GPU_DIRECT=1 "${CACHE_BENCH_SCRIPT}"

run_step "Reduction GPU Direct benchmark" \
  env TRID="${TRID}" WORKERS="${REDUCTION_WORKERS}" THREADS="${REDUCTION_THREADS}" \
  "${REDUCTION_COMPARE_SCRIPT}"

run_step "Array GPU Direct benchmark" \
  env TRID="${TRID}" WORKERS="${ARRAY_WORKERS}" "${ARRAY_COMPARE_SCRIPT}"

echo
echo "Remote GPU Direct regression passed."
