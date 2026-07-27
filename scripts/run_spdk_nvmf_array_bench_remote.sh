#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY="${BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-array-bench}"
TRID="${TRID:-}"
GPU="${GPU:-0}"
WORKERS="${WORKERS:-8}"
DATASET_BYTES="${DATASET_BYTES:-33554432}"
CACHE_BYTES="${CACHE_BYTES:-524288}"
TOTAL_OPS="${TOTAL_OPS:-4096}"
ACCESS_PATTERN="${ACCESS_PATTERN:-random}"
PAGE_SIZE="${PAGE_SIZE:-4096}"
THREADS="${THREADS:-4096}"
BLOCK_SIZE="${BLOCK_SIZE:-64}"
QUEUE_DEPTH="${QUEUE_DEPTH:-64}"
NUM_QUEUES="${NUM_QUEUES:-4}"
RING_DEPTH="${RING_DEPTH:-128}"
MAX_OUTSTANDING="${MAX_OUTSTANDING:-64}"
SUBMIT_BATCH="${SUBMIT_BATCH:-64}"
COMPLETION_BATCH="${COMPLETION_BATCH:-64}"
BOUNCE_BUFFERS="${BOUNCE_BUFFERS:-64}"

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
  --dataset_bytes "${DATASET_BYTES}" \
  --cache_bytes "${CACHE_BYTES}" \
  --total_ops "${TOTAL_OPS}" \
  --access_pattern "${ACCESS_PATTERN}" \
  --distribution uniform \
  --page_size "${PAGE_SIZE}" \
  --threads "${THREADS}" \
  --blk_size "${BLOCK_SIZE}" \
  --queue_depth "${QUEUE_DEPTH}" \
  --num_queues "${NUM_QUEUES}" \
  --ring_depth "${RING_DEPTH}" \
  --max_outstanding "${MAX_OUTSTANDING}" \
  --submit_batch "${SUBMIT_BATCH}" \
  --completion_batch "${COMPLETION_BATCH}" \
  --bounce_buffers "${BOUNCE_BUFFERS}" \
  -R "${TRID}" \
  -N 1 \
  -W "${WORKERS}"
