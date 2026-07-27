#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRID="${TRID:-}"
GPU="${GPU:-0}"
NSID="${NSID:-1}"
LBA="${LBA:-0}"
LBA_COUNT="${LBA_COUNT:-1}"
LOCAL_CTRL_PATH="${LOCAL_CTRL_PATH:-/dev/libnvm0}"
WORKERS="${WORKERS:-8}"

GPU_BOUNCE_BINARY="${GPU_BOUNCE_BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-gpu-bounce-smoke}"
PAGE_CACHE_BINARY="${PAGE_CACHE_BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-page-cache-smoke}"
CACHE_BENCH_BINARY="${CACHE_BENCH_BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-cache-bench}"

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

require_binary "${GPU_BOUNCE_BINARY}"
require_binary "${PAGE_CACHE_BINARY}"
require_binary "${CACHE_BENCH_BINARY}"

run_step \
  "GPU bounce smoke" \
  "${GPU_BOUNCE_BINARY}" \
  -r "${TRID}" \
  -n "${NSID}" \
  -l "${LBA}" \
  -c "${LBA_COUNT}" \
  -u "${GPU}"

run_step \
  "Page-cache smoke" \
  "${PAGE_CACHE_BINARY}" \
  -r "${TRID}" \
  -n "${NSID}" \
  -l "${LBA}" \
  -u "${GPU}" \
  -p "${LOCAL_CTRL_PATH}"

run_step \
  "Remote cache benchmark baseline" \
  env \
  TRID="${TRID}" \
  GPU="${GPU}" \
  WORKERS="${WORKERS}" \
  BINARY="${CACHE_BENCH_BINARY}" \
  "${ROOT_DIR}/scripts/run_spdk_nvmf_cache_bench_multiqueue.sh"

echo
echo "Phase 5 remote regression passed."
