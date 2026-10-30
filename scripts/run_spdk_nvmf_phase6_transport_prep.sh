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

TEST_REMOTE_SCRIPT="${TEST_REMOTE_SCRIPT:-${ROOT_DIR}/scripts/test_remote.sh}"

if [[ -z "${TRID}" ]]; then
  echo "TRID is not set." >&2
  echo "Example:" >&2
  echo "  TRID='trtype:rdma adrfam:ipv4 traddr:89.72.32.5 trsvcid:4420 subnqn:nqn.2025-09.io.spdk:gds5' ${BASH_SOURCE[0]}" >&2
  exit 1
fi

if [[ ! -x "${TEST_REMOTE_SCRIPT}" ]]; then
  echo "Missing script: ${TEST_REMOTE_SCRIPT}" >&2
  exit 1
fi

echo "run_spdk_nvmf_phase6_transport_prep.sh is retained as a compatibility wrapper." >&2
exec env \
  TRID="${TRID}" GPU="${GPU}" NSID="${NSID}" LBA="${LBA}" \
  LBA_COUNT="${LBA_COUNT}" CACHE_WORKERS="${WORKERS}" \
  LOCAL_CTRL_PATH="${LOCAL_CTRL_PATH}" "${TEST_REMOTE_SCRIPT}"
