#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY="${BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-block-bench}"
TRID="${TRID:-}"
GPU="${GPU:-0}"
WORKERS="${WORKERS:-8}"
REMOTE_QUEUE_DEPTH="${REMOTE_QUEUE_DEPTH:-256}"
REMOTE_QUEUE_REQUESTS="${REMOTE_QUEUE_REQUESTS:-512}"
THREADS="${THREADS:-4096}"
PAGES="${PAGES:-${THREADS}}"
BLOCK_SIZE="${BLOCK_SIZE:-64}"
DATASET_PAGES="${DATASET_PAGES:-4194304}"
TOTAL_BYTES="${TOTAL_BYTES:-$((THREADS * 4096))}"
BAM_REMOTE_MAX_OUTSTANDING="${BAM_REMOTE_MAX_OUTSTANDING:-32}"
BAM_REMOTE_RING_DEPTH="${BAM_REMOTE_RING_DEPTH:-1024}"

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

for name in WORKERS REMOTE_QUEUE_DEPTH REMOTE_QUEUE_REQUESTS BAM_REMOTE_MAX_OUTSTANDING BAM_REMOTE_RING_DEPTH; do
  value="${!name}"
  if [[ ! "${value}" =~ ^[1-9][0-9]*$ ]]; then
    echo "${name} must be a positive integer: ${value}" >&2
    exit 1
  fi
done
if (( REMOTE_QUEUE_REQUESTS < REMOTE_QUEUE_DEPTH )); then
  echo "REMOTE_QUEUE_REQUESTS must be at least REMOTE_QUEUE_DEPTH" >&2
  exit 1
fi
if (( BAM_REMOTE_MAX_OUTSTANDING > REMOTE_QUEUE_DEPTH )); then
  echo "BAM_REMOTE_MAX_OUTSTANDING must not exceed REMOTE_QUEUE_DEPTH" >&2
  exit 1
fi
if (( BAM_REMOTE_RING_DEPTH <= BAM_REMOTE_MAX_OUTSTANDING )); then
  echo "BAM_REMOTE_RING_DEPTH must exceed BAM_REMOTE_MAX_OUTSTANDING" >&2
  exit 1
fi

BAM_REMOTE_MAX_OUTSTANDING="${BAM_REMOTE_MAX_OUTSTANDING}" \
BAM_REMOTE_RING_DEPTH="${BAM_REMOTE_RING_DEPTH}" \
"${BINARY}" \
  --gpu="${GPU}" \
  --pages="${PAGES}" \
  --page_size=4096 \
  --threads="${THREADS}" \
  --blk_size="${BLOCK_SIZE}" \
  --dataset_pages="${DATASET_PAGES}" \
  --total_bytes="${TOTAL_BYTES}" \
  --random=true \
  --access_type=0 \
  --remote_trid="${TRID}" \
  --remote_nsid=1 \
  --remote_workers="${WORKERS}" \
  --remote_queue_depth="${REMOTE_QUEUE_DEPTH}" \
  --remote_queue_requests="${REMOTE_QUEUE_REQUESTS}"
