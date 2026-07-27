#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_SCRIPT="${RUN_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_reduction_bench_remote.sh}"
TRID="${TRID:-}"
WORKERS="${WORKERS:-4}"
THREADS="${THREADS:-256}"
LOG_DIR="${LOG_DIR:-/tmp}"
BOUNCE_LOG="${BOUNCE_LOG:-${LOG_DIR}/reduction_bounce_t${THREADS}.log}"
GPU_DIRECT_LOG="${GPU_DIRECT_LOG:-${LOG_DIR}/reduction_gpu_direct_t${THREADS}.log}"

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

echo "==> reduction bounce"
TRID="${TRID}" BAM_REMOTE_GPU_DIRECT=0 WORKERS="${WORKERS}" THREADS="${THREADS}" \
  "${RUN_SCRIPT}" | tee "${BOUNCE_LOG}"

echo
echo "==> reduction gpu_direct"
TRID="${TRID}" BAM_REMOTE_GPU_DIRECT=1 WORKERS="${WORKERS}" THREADS="${THREADS}" \
  "${RUN_SCRIPT}" | tee "${GPU_DIRECT_LOG}"

echo
echo "==> bounce summary"
grep -E 'mode=|total in gpu:|remote active_workers=|remote debug issue_delta|remote bridge_debug|TotalTime|Remote ring backend failure|status=-11|status=-1' "${BOUNCE_LOG}" || true

echo
echo "==> gpu_direct summary"
grep -E 'mode=|total in gpu:|remote active_workers=|remote debug issue_delta|remote bridge_debug|TotalTime|Remote ring backend failure|status=-11|status=-1' "${GPU_DIRECT_LOG}" || true
