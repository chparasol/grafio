#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY="${BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-block-bench}"
TRID="${TRID:-}"
GPU="${GPU:-0}"
WORKERS="${WORKERS:-8}"
THREADS="${THREADS:-4096}"
PAGES="${PAGES:-${THREADS}}"
BLOCK_SIZE="${BLOCK_SIZE:-64}"
QUEUE_DEPTH="${QUEUE_DEPTH:-64}"
NUM_QUEUES="${NUM_QUEUES:-4}"
DATASET_PAGES="${DATASET_PAGES:-4194304}"
TOTAL_BYTES="${TOTAL_BYTES:-$((THREADS * 4096))}"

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
  -p "${PAGES}" \
  -P 4096 \
  -t "${THREADS}" \
  -b "${BLOCK_SIZE}" \
  -d "${QUEUE_DEPTH}" \
  -q "${NUM_QUEUES}" \
  --dataset_pages="${DATASET_PAGES}" \
  -z "${TOTAL_BYTES}" \
  -r true \
  -o 0 \
  -R "${TRID}" \
  -N 1 \
  -W "${WORKERS}"
