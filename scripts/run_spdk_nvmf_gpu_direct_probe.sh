#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY="${BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-gpu-direct-probe}"
TRID="${TRID:-}"
GPU="${GPU:-0}"
NSID="${NSID:-1}"
LBA="${LBA:-0}"
LBA_COUNT="${LBA_COUNT:-1}"

if [[ -z "${TRID}" ]]; then
  echo "TRID is not set."
  echo "Example:"
  echo "  TRID='trtype:rdma adrfam:ipv4 traddr:89.72.32.5 trsvcid:4420 subnqn:nqn.2025-09.io.spdk:gds5' ${BASH_SOURCE[0]}"
  exit 1
fi

if [[ ! -x "${BINARY}" ]]; then
  echo "Missing executable: ${BINARY}"
  exit 1
fi

"${BINARY}" \
  -r "${TRID}" \
  -n "${NSID}" \
  -l "${LBA}" \
  -c "${LBA_COUNT}" \
  -u "${GPU}"
