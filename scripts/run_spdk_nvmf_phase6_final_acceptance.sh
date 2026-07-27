#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRID="${TRID:-}"
GPU="${GPU:-0}"
CACHE_WORKERS="${CACHE_WORKERS:-8}"
REDUCTION_WORKERS="${REDUCTION_WORKERS:-4}"
REDUCTION_THREADS="${REDUCTION_THREADS:-256}"
ARRAY_WORKERS="${ARRAY_WORKERS:-8}"

ENV_PROBE_SCRIPT="${ENV_PROBE_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_gpu_direct_env_probe.sh}"
GDRDRV_ENSURE_SCRIPT="${GDRDRV_ENSURE_SCRIPT:-${ROOT_DIR}/scripts/ensure_gdrdrv_device.sh}"
GPU_DIRECT_PROBE_SCRIPT="${GPU_DIRECT_PROBE_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_gpu_direct_probe.sh}"
CACHE_REGRESSION_SCRIPT="${CACHE_REGRESSION_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_phase6_gpu_direct_regression.sh}"
REDUCTION_COMPARE_SCRIPT="${REDUCTION_COMPARE_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_reduction_bench_compare.sh}"
ARRAY_COMPARE_SCRIPT="${ARRAY_COMPARE_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_array_bench_compare.sh}"

require_executable() {
  local path="$1"
  if [[ ! -x "${path}" ]]; then
    echo "Missing executable script: ${path}" >&2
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
  echo "TRID is not set." >&2
  echo "Example:" >&2
  echo "  TRID='trtype:rdma adrfam:ipv4 traddr:89.72.32.5 trsvcid:4420 subnqn:nqn.2025-09.io.spdk:gds5' ${BASH_SOURCE[0]}" >&2
  exit 1
fi

require_executable "${ENV_PROBE_SCRIPT}"
require_executable "${GDRDRV_ENSURE_SCRIPT}"
require_executable "${GPU_DIRECT_PROBE_SCRIPT}"
require_executable "${CACHE_REGRESSION_SCRIPT}"
require_executable "${REDUCTION_COMPARE_SCRIPT}"
require_executable "${ARRAY_COMPARE_SCRIPT}"

run_step \
  "Ensure GDRCopy device" \
  "${GDRDRV_ENSURE_SCRIPT}"

run_step \
  "GPU_DIRECT environment probe" \
  "${ENV_PROBE_SCRIPT}"

run_step \
  "GPU_DIRECT probe" \
  env \
  TRID="${TRID}" \
  GPU="${GPU}" \
  "${GPU_DIRECT_PROBE_SCRIPT}"

run_step \
  "Cache GPU_DIRECT regression" \
  env \
  TRID="${TRID}" \
  GPU="${GPU}" \
  WORKERS="${CACHE_WORKERS}" \
  "${CACHE_REGRESSION_SCRIPT}"

run_step \
  "Reduction bounce vs GPU_DIRECT" \
  env \
  TRID="${TRID}" \
  WORKERS="${REDUCTION_WORKERS}" \
  THREADS="${REDUCTION_THREADS}" \
  "${REDUCTION_COMPARE_SCRIPT}"

run_step \
  "Array bounce vs GPU_DIRECT" \
  env \
  TRID="${TRID}" \
  WORKERS="${ARRAY_WORKERS}" \
  "${ARRAY_COMPARE_SCRIPT}"

echo
echo "Phase 6 final acceptance passed."
