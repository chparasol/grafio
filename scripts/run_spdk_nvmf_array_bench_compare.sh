#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_SCRIPT="${RUN_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_array_bench_remote.sh}"
TRID="${TRID:-}"
WORKERS="${WORKERS:-8}"
LOG_DIR="${LOG_DIR:-/tmp}"
BOUNCE_LOG="${BOUNCE_LOG:-${LOG_DIR}/array_bounce.log}"
GPU_DIRECT_LOG="${GPU_DIRECT_LOG:-${LOG_DIR}/array_gpu_direct.log}"

if [[ -z "${TRID}" ]]; then
  echo "TRID is not set."
  echo "Example:"
  echo "  TRID='trtype:rdma adrfam:ipv4 traddr:89.72.32.5 trsvcid:4420 subnqn:nqn.2025-09.io.spdk:gds5' ${BASH_SOURCE[0]}"
  exit 1
fi

if [[ ! -x "${RUN_SCRIPT}" ]]; then
  echo "Missing executable script: ${RUN_SCRIPT}"
  exit 1
fi

mkdir -p "${LOG_DIR}"

echo "==> array bounce"
TRID="${TRID}" BAM_REMOTE_GPU_DIRECT=0 WORKERS="${WORKERS}" \
  "${RUN_SCRIPT}" | tee "${BOUNCE_LOG}"

echo
echo "==> array gpu_direct"
TRID="${TRID}" BAM_REMOTE_GPU_DIRECT=1 WORKERS="${WORKERS}" \
  "${RUN_SCRIPT}" | tee "${GPU_DIRECT_LOG}"

echo
echo "==> bounce summary"
grep -E 'mode=|Elapsed Time:|Read Ops/sec:|Effective Bandwidth|Array Logical Metrics:|Element Read Ops:|Logical Data Size|Logical Bandwidth|Array Remote Metrics:|Remote Page Read Ops:|Remote Data Size|Remote Bandwidth|Cache Miss Ratio|Read Amplification|remote active_workers=|remote debug issue_delta|remote bridge_debug|Remote ring backend failure|status=-11|status=-1' "${BOUNCE_LOG}" || true

echo
echo "==> gpu_direct summary"
grep -E 'mode=|Elapsed Time:|Read Ops/sec:|Effective Bandwidth|Array Logical Metrics:|Element Read Ops:|Logical Data Size|Logical Bandwidth|Array Remote Metrics:|Remote Page Read Ops:|Remote Data Size|Remote Bandwidth|Cache Miss Ratio|Read Amplification|remote active_workers=|remote debug issue_delta|remote bridge_debug|Remote ring backend failure|status=-11|status=-1' "${GPU_DIRECT_LOG}" || true
