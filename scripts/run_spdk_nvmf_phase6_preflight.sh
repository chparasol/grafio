#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRID="${TRID:-}"
GPU="${GPU:-0}"
NSID="${NSID:-1}"
LBA="${LBA:-0}"
LBA_COUNT="${LBA_COUNT:-1}"
WORKERS="${WORKERS:-8}"
LOCAL_CTRL_PATH="${LOCAL_CTRL_PATH:-/dev/libnvm0}"

PHASE5_SCRIPT="${PHASE5_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_phase5_remote_regression.sh}"
GPU_DIRECT_SCRIPT="${GPU_DIRECT_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_gpu_direct_probe.sh}"

if [[ -z "${TRID}" ]]; then
  echo "TRID is not set." >&2
  echo "Example:" >&2
  echo "  TRID='trtype:rdma adrfam:ipv4 traddr:89.72.32.5 trsvcid:4420 subnqn:nqn.2025-09.io.spdk:gds5' ${BASH_SOURCE[0]}" >&2
  exit 1
fi

if [[ ! -x "${PHASE5_SCRIPT}" ]]; then
  echo "Missing script: ${PHASE5_SCRIPT}" >&2
  exit 1
fi

if [[ ! -x "${GPU_DIRECT_SCRIPT}" ]]; then
  echo "Missing script: ${GPU_DIRECT_SCRIPT}" >&2
  exit 1
fi

echo "==> Phase 5 remote regression"
env \
  TRID="${TRID}" \
  GPU="${GPU}" \
  NSID="${NSID}" \
  LBA="${LBA}" \
  LBA_COUNT="${LBA_COUNT}" \
  WORKERS="${WORKERS}" \
  LOCAL_CTRL_PATH="${LOCAL_CTRL_PATH}" \
  "${PHASE5_SCRIPT}"

echo
echo "==> GPU_DIRECT probe"
env \
  TRID="${TRID}" \
  GPU="${GPU}" \
  NSID="${NSID}" \
  LBA="${LBA}" \
  LBA_COUNT="${LBA_COUNT}" \
  "${GPU_DIRECT_SCRIPT}"

echo
echo "Phase 6 preflight passed."
echo "Expected GPU_DIRECT result: either ENOTSUP boundary mode or active direct submit path."
