#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY="${BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-cache-bench}"
TRID="${TRID:-}"
GPU="${GPU:-0}"
# Default to the current conservative baseline.
WORKERS="${WORKERS:-8}"

if [[ -z "${TRID}" ]]; then
  echo "TRID is not set."
  echo "Example:"
  echo "  TRID='trtype:rdma adrfam:ipv4 traddr:89.72.32.5 trsvcid:4420 subnqn:nqn.2025-09.io.spdk:gds5' WORKERS=8 ${BASH_SOURCE[0]}"
  exit 1
fi

if [[ ! -x "${BINARY}" ]]; then
  echo "Missing executable: ${BINARY}"
  exit 1
fi

"${BINARY}" \
  -g "${GPU}" \
  -k 1 \
  --scan_bytes 4194304 \
  --cache_bytes 524288 \
  --dataset_bytes 33554432 \
  -P 4096 \
  -t 4096 \
  -b 64 \
  -d 64 \
  -q "${WORKERS}" \
  -r 1 \
  -T 0 \
  -R "${TRID}" \
  -N 1
