#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRID="${TRID:-}"
GPU="${GPU:-0}"
WORKERS="${WORKERS:-8}"

GPU_DIRECT_PROBE_BINARY="${GPU_DIRECT_PROBE_BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-gpu-direct-probe}"
CACHE_BENCH_BINARY="${CACHE_BENCH_BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-cache-bench}"
GDRDRV_ENSURE_SCRIPT="${GDRDRV_ENSURE_SCRIPT:-${ROOT_DIR}/scripts/ensure_gdrdrv_device.sh}"

require_binary() {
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
  echo "TRID is not set." >&2
  echo "Example:" >&2
  echo "  TRID='trtype:rdma adrfam:ipv4 traddr:89.72.32.5 trsvcid:4420 subnqn:nqn.2025-09.io.spdk:gds5' ${BASH_SOURCE[0]}" >&2
  exit 1
fi

require_binary "${GPU_DIRECT_PROBE_BINARY}"
require_binary "${CACHE_BENCH_BINARY}"
if [[ ! -x "${GDRDRV_ENSURE_SCRIPT}" ]]; then
  echo "Missing executable script: ${GDRDRV_ENSURE_SCRIPT}" >&2
  exit 1
fi

run_step \
  "Ensure GDRCopy device" \
  "${GDRDRV_ENSURE_SCRIPT}"

run_step \
  "GPU_DIRECT probe" \
  env \
  TRID="${TRID}" \
  GPU="${GPU}" \
  BINARY="${GPU_DIRECT_PROBE_BINARY}" \
  "${ROOT_DIR}/scripts/run_spdk_nvmf_gpu_direct_probe.sh"

run_step \
  "Remote cache benchmark with GPU_DIRECT" \
  env \
  TRID="${TRID}" \
  GPU="${GPU}" \
  WORKERS="${WORKERS}" \
  BINARY="${CACHE_BENCH_BINARY}" \
  BAM_REMOTE_GPU_DIRECT=1 \
  "${ROOT_DIR}/scripts/run_spdk_nvmf_cache_bench_multiqueue.sh"

echo
echo "Phase 6 GPU_DIRECT regression passed."
