#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY="${BINARY:-${ROOT_DIR}/build/bin/spdk-nvmf-array-bench}"
TRID="${TRID:-}"
GPU="${GPU:-0}"
MODE="${MODE:-gpu_direct}"
PATTERN="${PATTERN:-sequential}"
DATASET_BYTES="${DATASET_BYTES:-536870912}"
RANDOM_PROBE_COUNT="${RANDOM_PROBE_COUNT:-131072}"
SCAN_BYTES="${SCAN_BYTES:-536870912}"
CACHE_BYTES="${CACHE_BYTES:-134217728}"
THREADS="${THREADS:-4096}"
WORKERS="${WORKERS:-8}"
OUTSTANDING_PER_WORKER="${OUTSTANDING_PER_WORKER:-32}"
RING_DEPTH="${RING_DEPTH:-1024}"
PAGE_SIZE_KIB_LIST="${PAGE_SIZE_KIB_LIST:-4 8 16 32 64 128 256 512 1024}"
REPEATS="${REPEATS:-3}"
RUN_TAG="${RUN_TAG:-$(date -u +%Y%m%dT%H%M%S_%N)}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/results/array_bench}"
ELEMENT_SIZE=8
BLOCK_SIZE=64

case "${MODE}" in
    gpu_direct) GPU_DIRECT=1 ;;
    bounce) GPU_DIRECT=0 ;;
    *) echo "ERROR: MODE must be gpu_direct or bounce" >&2; exit 1 ;;
esac

case "${PATTERN}" in
    sequential|random) ACCESS_PATTERN="${PATTERN}" ;;
    *) echo "ERROR: PATTERN must be sequential or random" >&2; exit 1 ;;
esac

if [[ -z "${TRID}" ]]; then
    echo "ERROR: TRID is not set" >&2
    echo "Example: TRID='trtype:rdma ...' ${BASH_SOURCE[0]}" >&2
    exit 1
fi

for value in DATASET_BYTES SCAN_BYTES RANDOM_PROBE_COUNT CACHE_BYTES THREADS WORKERS OUTSTANDING_PER_WORKER RING_DEPTH REPEATS; do
    current="${!value}"
    if [[ ! "${current}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: ${value} must be a positive integer: ${current}" >&2
        exit 1
    fi
done

if [[ "${PATTERN}" == "sequential" ]] && (( SCAN_BYTES % ELEMENT_SIZE != 0 )); then
    echo "ERROR: SCAN_BYTES must be divisible by uint64_t element size ${ELEMENT_SIZE}" >&2
    exit 1
fi

if (( THREADS % BLOCK_SIZE != 0 )); then
    echo "ERROR: THREADS must be a multiple of CUDA block size ${BLOCK_SIZE}" >&2
    exit 1
fi

if (( RING_DEPTH <= OUTSTANDING_PER_WORKER )); then
    echo "ERROR: RING_DEPTH must exceed OUTSTANDING_PER_WORKER" >&2
    exit 1
fi

if [[ ! -x "${BINARY}" ]]; then
    echo "ERROR: benchmark executable is missing: ${BINARY}" >&2
    exit 1
fi

if [[ "${PATTERN}" == "random" ]]; then
    TOTAL_OPS="${RANDOM_PROBE_COUNT}"
    WORKLOAD_TAG="${RANDOM_PROBE_COUNT}ops"
    WORKLOAD_DESCRIPTION="random_probe_count=${RANDOM_PROBE_COUNT} logical_useful_bytes=$((TOTAL_OPS * ELEMENT_SIZE))"
else
    TOTAL_OPS=$((SCAN_BYTES / ELEMENT_SIZE))
    WORKLOAD_TAG="${SCAN_BYTES}B"
    WORKLOAD_DESCRIPTION="logical_scan_bytes=${SCAN_BYTES}"
fi

LOGICAL_USEFUL_BYTES=$((TOTAL_OPS * ELEMENT_SIZE))

mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/array_read_${PATTERN}_${MODE}_${WORKLOAD_TAG}_cache${CACHE_BYTES}B_t${THREADS}_w${WORKERS}_${RUN_TAG}.log"

{
    echo "BAM fixed-logical-workload array benchmark"
    echo "mode=${MODE}"
    echo "access=${PATTERN}_read"
    echo "dataset_bytes=${DATASET_BYTES}"
    echo "element_size=${ELEMENT_SIZE}"
    echo "total_element_ops=${TOTAL_OPS}"
    echo "logical_useful_bytes=${LOGICAL_USEFUL_BYTES}"
    if [[ "${PATTERN}" == "random" ]]; then
        echo "random_probe_count=${RANDOM_PROBE_COUNT}"
    else
        echo "logical_scan_bytes=${SCAN_BYTES}"
    fi
    echo "cache_bytes=${CACHE_BYTES}"
    echo "cuda_threads=${THREADS}"
    echo "remote_workers=${WORKERS}"
    echo "num_queues=${WORKERS}"
    echo "ring_depth=${RING_DEPTH}"
    echo "outstanding_per_worker=${OUTSTANDING_PER_WORKER}"
    echo "submit_batch=${OUTSTANDING_PER_WORKER}"
    echo "completion_batch=${OUTSTANDING_PER_WORKER}"
    echo "max_total_outstanding=$((WORKERS * OUTSTANDING_PER_WORKER))"
    echo "page_sizes_kib=${PAGE_SIZE_KIB_LIST}"
    echo "repeats=${REPEATS}"
    if [[ "${PATTERN}" == "random" ]]; then
        echo "note=random mode fixes scalar element probes; remote payload depends on cache misses and page size"
    fi
} | tee "${LOG_FILE}"

for page_kib in ${PAGE_SIZE_KIB_LIST}; do
    if [[ ! "${page_kib}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: invalid page size: ${page_kib}" >&2
        exit 1
    fi

    page_size=$((page_kib * 1024))
    for value in DATASET_BYTES CACHE_BYTES; do
        current="${!value}"
        if (( current % page_size != 0 )); then
            echo "ERROR: ${value} must be divisible by page_size=${page_size}" >&2
            exit 1
        fi
    done
    if [[ "${PATTERN}" == "sequential" ]] && (( SCAN_BYTES % page_size != 0 )); then
        echo "ERROR: SCAN_BYTES must be divisible by page_size=${page_size}" >&2
        exit 1
    fi

    for ((repeat = 1; repeat <= REPEATS; repeat++)); do
        {
            echo
            echo "================================================================"
            echo "mode=${MODE} access=read pattern=${PATTERN} page_size=${page_kib}KiB ${WORKLOAD_DESCRIPTION} repeat=${repeat}/${REPEATS}"
            echo "element_ops=${TOTAL_OPS} logical_useful_bytes=${LOGICAL_USEFUL_BYTES} threads=${THREADS} workers=${WORKERS} ring_depth=${RING_DEPTH} outstanding_per_worker=${OUTSTANDING_PER_WORKER}"
            echo "================================================================"
        } | tee -a "${LOG_FILE}"

        BAM_REMOTE_GPU_DIRECT="${GPU_DIRECT}" \
        "${BINARY}" \
            --gpu="${GPU}" \
            --n_ctrls=1 \
            --dataset_bytes="${DATASET_BYTES}" \
            --cache_bytes="${CACHE_BYTES}" \
            --total_ops="${TOTAL_OPS}" \
            --access_pattern="${ACCESS_PATTERN}" \
            --distribution=uniform \
            --page_size="${page_size}" \
            --threads="${THREADS}" \
            --blk_size="${BLOCK_SIZE}" \
            --queue_depth="${OUTSTANDING_PER_WORKER}" \
            --num_queues="${WORKERS}" \
            --ring_depth="${RING_DEPTH}" \
            --max_outstanding="${OUTSTANDING_PER_WORKER}" \
            --submit_batch="${OUTSTANDING_PER_WORKER}" \
            --completion_batch="${OUTSTANDING_PER_WORKER}" \
            --bounce_buffers="${OUTSTANDING_PER_WORKER}" \
            --remote_trid="${TRID}" \
            --remote_nsid=1 \
            --remote_workers="${WORKERS}" 2>&1 | tee -a "${LOG_FILE}"
    done
done

echo "Result: ${LOG_FILE}"
