#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY="${BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-reduction-bench}"
TRID="${TRID:-}"
GPU="${GPU:-0}"
WORKERS="${WORKERS:-4}"
INPUT_A="${INPUT_A:-/tmp/reduction_input}"
N_ELEMS="${N_ELEMS:-4194304}"
IMPL_TYPE="${IMPL_TYPE:-2}"
MEMALLOC="${MEMALLOC:-6}"
THREADS="${THREADS:-1024}"
PAGE_SIZE="${PAGE_SIZE:-4096}"
QUEUE_DEPTH="${QUEUE_DEPTH:-1024}"
NUM_QUEUES="${NUM_QUEUES:-128}"
CACHE_BYTES="${CACHE_BYTES:-4194304}"

if [[ -z "${TRID}" ]]; then
  echo "TRID is not set."
  echo "Example:"
  echo "  TRID='trtype:rdma adrfam:ipv4 traddr:89.72.32.5 trsvcid:4420 subnqn:nqn.2025-09.io.spdk:gds5' WORKERS=4 ${BASH_SOURCE[0]}"
  exit 1
fi

if [[ ! -x "${BINARY}" ]]; then
  echo "Missing executable: ${BINARY}"
  exit 1
fi

BAM_REMOTE_GPU_DIRECT=1 "${BINARY}" \
  -a "${INPUT_A}" \
  -g "${GPU}" \
  -k 1 \
  -v "${IMPL_TYPE}" \
  -m "${MEMALLOC}" \
  -s "${N_ELEMS}" \
  -t "${THREADS}" \
  -p "${PAGE_SIZE}" \
  -d "${QUEUE_DEPTH}" \
  -q "${NUM_QUEUES}" \
  -M "${CACHE_BYTES}" \
  -R "${TRID}" \
  -N 1 \
  -W "${WORKERS}"
