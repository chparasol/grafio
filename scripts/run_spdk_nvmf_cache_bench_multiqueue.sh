#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY="${BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-cache-bench}"
TRID="${TRID:-}"
GPU="${GPU:-0}"
# Default to the current conservative baseline.
WORKERS="${WORKERS:-8}"
ASYNC_PAGE_CACHE_WINDOW="${ASYNC_PAGE_CACHE_WINDOW:-0}"
ACCESS_TYPE="${ACCESS_TYPE:-0}"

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

BAM_REMOTE_GPU_DIRECT=1 "${BINARY}" \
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
  --remote_workers "${WORKERS}" \
  -r 1 \
  --access_type "${ACCESS_TYPE}" \
  -T 0 \
  --async_page_cache_window "${ASYNC_PAGE_CACHE_WINDOW}" \
  -R "${TRID}" \
  -N 1
