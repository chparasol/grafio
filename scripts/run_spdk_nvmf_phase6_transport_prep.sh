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

PREFLIGHT_SCRIPT="${PREFLIGHT_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_phase6_preflight.sh}"
ENV_PROBE_SCRIPT="${ENV_PROBE_SCRIPT:-${ROOT_DIR}/scripts/run_spdk_nvmf_gpu_direct_env_probe.sh}"

if [[ -z "${TRID}" ]]; then
  echo "TRID is not set." >&2
  echo "Example:" >&2
  echo "  TRID='trtype:rdma adrfam:ipv4 traddr:89.72.32.5 trsvcid:4420 subnqn:nqn.2025-09.io.spdk:gds5' ${BASH_SOURCE[0]}" >&2
  exit 1
fi

if [[ ! -x "${PREFLIGHT_SCRIPT}" ]]; then
  echo "Missing script: ${PREFLIGHT_SCRIPT}" >&2
  exit 1
fi

if [[ ! -x "${ENV_PROBE_SCRIPT}" ]]; then
  echo "Missing script: ${ENV_PROBE_SCRIPT}" >&2
  exit 1
fi

echo "==> Phase 6 software preflight"
env \
  TRID="${TRID}" \
  GPU="${GPU}" \
  NSID="${NSID}" \
  LBA="${LBA}" \
  LBA_COUNT="${LBA_COUNT}" \
  WORKERS="${WORKERS}" \
  LOCAL_CTRL_PATH="${LOCAL_CTRL_PATH}" \
  "${PREFLIGHT_SCRIPT}"

echo
echo "==> GPU_DIRECT environment probe"
"${ENV_PROBE_SCRIPT}"
