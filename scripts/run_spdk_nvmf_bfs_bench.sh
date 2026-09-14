#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY="${BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-bfs-bench}"
MODE="${MODE:-async}"
GRAPH="${GRAPH:-}"
TRID="${TRID:-}"
OFFSET="${OFFSET:-0}"
SRC="${SRC:-1}"
GPU="${GPU:-0}"
PAGE_SIZE="${PAGE_SIZE:-4096}"
CACHE_BYTES="${CACHE_BYTES:-536870912}"
WINDOW="${WINDOW:-8}"
WORKER_WARPS="${WORKER_WARPS:-4096}"
WORKERS="${WORKERS:-8}"
REPEAT="${REPEAT:-1}"
VERIFY="${VERIFY:-false}"
EXPERIMENT_FILE="${EXPERIMENT_FILE:-}"

if [[ ! -x "${BINARY}" ]]; then
  echo "Missing executable: ${BINARY}"
  exit 1
fi
if [[ "${MODE}" == all ]]; then
  for selected_mode in blocking pointer_control page_blocking sync async; do
    echo "========== BFS mode=${selected_mode} =========="
    MODE="${selected_mode}" "${BASH_SOURCE[0]}"
  done
  exit 0
fi
if [[ "${MODE}" != gpu && -z "${TRID}" ]]; then
  echo "TRID is required for MODE=${MODE}."
  exit 1
fi

run_one() {
  local graph="$1" offset="$2" source="$3" class="$4" verify="$5"
  if [[ ! -f "${graph}.col" || ! -f "${graph}.dst" ]]; then
    echo "Missing ${graph}.col or ${graph}.dst"
    return 1
  fi
  local edge_count edge_bytes
  edge_count="$(od -An -N8 -tu8 "${graph}.dst" | tr -d '[:space:]')"
  edge_bytes=$((edge_count * 8))
  if [[ "${class}" == large && "${edge_bytes}" -le "${CACHE_BYTES}" ]]; then
    echo "Performance graph ${graph} (${edge_bytes} bytes) does not exceed cache (${CACHE_BYTES} bytes)."
    return 1
  fi
  if [[ "${class}" == small && "${verify}" != true ]]; then
    echo "Small correctness graph ${graph} must set verify=true in the manifest."
    return 1
  fi

  local common=(-f "${graph}" --src "${source}" --repeat "${REPEAT}"
    --gpu "${GPU}" --threads 128 -p "${PAGE_SIZE}"
    --maxPCSize "${CACHE_BYTES}" --verify "${verify}"
    --frontier_worker_warps "${WORKER_WARPS}")
  case "${MODE}" in
    async)
      BAM_REMOTE_GPU_DIRECT=1 "${BINARY}" "${common[@]}" --loffset "${offset}" \
        --memalloc 6 --impl_type 28 --execution_mode 2 \
        --async_page_cache_window "${WINDOW}" --remote_trid "${TRID}" \
        --remote_nsid "${REMOTE_NSID:-1}" --remote_workers "${WORKERS}" \
        --remote_queue_depth "${REMOTE_QUEUE_DEPTH:-256}" \
        --remote_queue_requests "${REMOTE_QUEUE_REQUESTS:-512}" \
        --remote_max_outstanding "${REMOTE_MAX_OUTSTANDING:-32}" \
        --remote_ring_depth "${REMOTE_RING_DEPTH:-1024}" \
        --remote_submit_batch "${REMOTE_SUBMIT_BATCH:-32}" \
        --remote_completion_batch "${REMOTE_COMPLETION_BATCH:-32}" \
        --spdk_shm_id "${SPDK_SHM_ID:--1}" \
        --spdk_mem_mb "${SPDK_MEM_MB:-0}" \
        --spdk_single_seg "${SPDK_SINGLE_SEG:-false}"
      ;;
    sync)
      BAM_REMOTE_GPU_DIRECT=1 "${BINARY}" "${common[@]}" --loffset "${offset}" \
        --memalloc 6 --impl_type 28 --execution_mode 1 \
        --async_page_cache_window 1 --remote_trid "${TRID}" \
        --remote_nsid "${REMOTE_NSID:-1}" --remote_workers "${WORKERS}" \
        --remote_queue_depth "${REMOTE_QUEUE_DEPTH:-256}" \
        --remote_queue_requests "${REMOTE_QUEUE_REQUESTS:-512}" \
        --remote_max_outstanding "${REMOTE_MAX_OUTSTANDING:-32}" \
        --remote_ring_depth "${REMOTE_RING_DEPTH:-1024}" \
        --remote_submit_batch "${REMOTE_SUBMIT_BATCH:-32}" \
        --remote_completion_batch "${REMOTE_COMPLETION_BATCH:-32}" \
        --spdk_shm_id "${SPDK_SHM_ID:--1}" \
        --spdk_mem_mb "${SPDK_MEM_MB:-0}" \
        --spdk_single_seg "${SPDK_SINGLE_SEG:-false}"
      ;;
    pointer_control)
      BAM_REMOTE_GPU_DIRECT=1 "${BINARY}" "${common[@]}" --loffset "${offset}" \
        --memalloc 6 --impl_type 28 --execution_mode 4 \
        --async_page_cache_window 1 --remote_trid "${TRID}" \
        --remote_nsid "${REMOTE_NSID:-1}" --remote_workers "${WORKERS}" \
        --remote_queue_depth "${REMOTE_QUEUE_DEPTH:-256}" \
        --remote_queue_requests "${REMOTE_QUEUE_REQUESTS:-512}" \
        --remote_max_outstanding "${REMOTE_MAX_OUTSTANDING:-32}" \
        --remote_ring_depth "${REMOTE_RING_DEPTH:-1024}" \
        --remote_submit_batch "${REMOTE_SUBMIT_BATCH:-32}" \
        --remote_completion_batch "${REMOTE_COMPLETION_BATCH:-32}" \
        --spdk_shm_id "${SPDK_SHM_ID:--1}" \
        --spdk_mem_mb "${SPDK_MEM_MB:-0}" \
        --spdk_single_seg "${SPDK_SINGLE_SEG:-false}"
      ;;
    page_blocking)
      BAM_REMOTE_GPU_DIRECT=1 "${BINARY}" "${common[@]}" --loffset "${offset}" \
        --memalloc 6 --impl_type 28 --execution_mode 3 \
        --async_page_cache_window 1 --remote_trid "${TRID}" \
        --remote_nsid "${REMOTE_NSID:-1}" --remote_workers "${WORKERS}" \
        --remote_queue_depth "${REMOTE_QUEUE_DEPTH:-256}" \
        --remote_queue_requests "${REMOTE_QUEUE_REQUESTS:-512}" \
        --remote_max_outstanding "${REMOTE_MAX_OUTSTANDING:-32}" \
        --remote_ring_depth "${REMOTE_RING_DEPTH:-1024}" \
        --remote_submit_batch "${REMOTE_SUBMIT_BATCH:-32}" \
        --remote_completion_batch "${REMOTE_COMPLETION_BATCH:-32}" \
        --spdk_shm_id "${SPDK_SHM_ID:--1}" \
        --spdk_mem_mb "${SPDK_MEM_MB:-0}" \
        --spdk_single_seg "${SPDK_SINGLE_SEG:-false}"
      ;;
    blocking)
      BAM_REMOTE_GPU_DIRECT="${BAM_REMOTE_GPU_DIRECT:-1}" \
        "${BINARY}" "${common[@]}" --loffset "${offset}" --memalloc 6 \
        --impl_type 14 --execution_mode 0 --async_page_cache_window 0 \
        --remote_trid "${TRID}" --remote_nsid "${REMOTE_NSID:-1}" \
        --remote_workers "${WORKERS}" \
        --remote_queue_depth "${REMOTE_QUEUE_DEPTH:-256}" \
        --remote_queue_requests "${REMOTE_QUEUE_REQUESTS:-512}" \
        --remote_max_outstanding "${REMOTE_MAX_OUTSTANDING:-32}" \
        --remote_ring_depth "${REMOTE_RING_DEPTH:-1024}" \
        --remote_submit_batch "${REMOTE_SUBMIT_BATCH:-32}" \
        --remote_completion_batch "${REMOTE_COMPLETION_BATCH:-32}" \
        --spdk_shm_id "${SPDK_SHM_ID:--1}" \
        --spdk_mem_mb "${SPDK_MEM_MB:-0}" \
        --spdk_single_seg "${SPDK_SINGLE_SEG:-false}"
      ;;
    gpu)
      "${BINARY}" "${common[@]}" --memalloc 0 --impl_type 7 \
        --execution_mode 0 --async_page_cache_window 0
      ;;
    *) echo "MODE must be async, sync, pointer_control, page_blocking, blocking, or gpu"; return 1 ;;
  esac
}

if [[ -n "${EXPERIMENT_FILE}" ]]; then
  small_count="$(awk -F '\t' '$1 !~ /^#/ && $4 == "small" {n++} END {print n+0}' "${EXPERIMENT_FILE}")"
  large_count="$(awk -F '\t' '$1 !~ /^#/ && $4 == "large" {n++} END {print n+0}' "${EXPERIMENT_FILE}")"
  if [[ "${small_count}" -lt 1 || "${large_count}" -lt 2 ]]; then
    echo "Experiment manifest requires at least one small correctness graph and two large performance graphs."
    exit 1
  fi
  while IFS=$'\t' read -r graph offset source class verify; do
    [[ -z "${graph}" || "${graph}" == \#* ]] && continue
    echo "==> class=${class:-unspecified} graph=${graph} mode=${MODE}"
    run_one "${graph}" "${offset}" "${source}" "${class:-unspecified}" "${verify:-false}"
  done < "${EXPERIMENT_FILE}"
else
  if [[ -z "${GRAPH}" ]]; then
    echo "Set GRAPH to a graph basename, or EXPERIMENT_FILE to a TSV manifest."
    echo "Manifest columns: graph_basename<TAB>namespace_file_offset<TAB>source<TAB>class<TAB>verify"
    exit 1
  fi
  run_one "${GRAPH}" "${OFFSET}" "${SRC}" unspecified "${VERIFY}"
fi
