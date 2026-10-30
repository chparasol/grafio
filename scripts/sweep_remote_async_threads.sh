#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/env_setup.sh"
BIN="${BAM_SWEEP_BIN:-${ROOT_DIR}/build/bin/spdk-nvmf-block-bench}"
WORKERS_LIST="${BAM_SWEEP_WORKERS:-8 16 24 32 36}"
DEPTH="${BAM_SWEEP_DEPTH:-4}"
MAX_OUTSTANDING="${BAM_SWEEP_MAX_OUTSTANDING:-32}"
PREFERRED_THREADS="${BAM_SWEEP_PREFERRED_THREADS:-256}"
WARP_SIZE="${BAM_SWEEP_WARP_SIZE:-32}"
COARSE_STEP="${BAM_SWEEP_COARSE_STEP:-128}"
FINE_RADIUS="${BAM_SWEEP_FINE_RADIUS:-128}"
COARSE_REPEATS="${BAM_SWEEP_COARSE_REPEATS:-1}"
FINE_REPEATS="${BAM_SWEEP_FINE_REPEATS:-3}"

GPU="${BAM_SWEEP_GPU:-${GPU}}"
PAGES="${BAM_SWEEP_PAGES:-4096}"
PAGE_SIZE="${BAM_SWEEP_PAGE_SIZE:-4096}"
CLI_THREADS="${BAM_SWEEP_CLI_THREADS:-4096}"
BLOCK_SIZE="${BAM_SWEEP_BLOCK_SIZE:-64}"
DATASET_PAGES="${BAM_SWEEP_DATASET_PAGES:-4194304}"
TOTAL_BYTES="${BAM_SWEEP_TOTAL_BYTES:-8589934592}"
RANDOM_ACCESS="${BAM_SWEEP_RANDOM:-false}"
ACCESS_TYPE="${BAM_SWEEP_ACCESS_TYPE:-1}"

REMOTE_TRID="${BAM_SWEEP_REMOTE_TRID:-${TRID:-}}"
REMOTE_NSID="${BAM_SWEEP_REMOTE_NSID:-1}"
REMOTE_QUEUE_DEPTH="${BAM_SWEEP_REMOTE_QUEUE_DEPTH:-256}"
REMOTE_QUEUE_REQUESTS="${BAM_SWEEP_REMOTE_QUEUE_REQUESTS:-512}"
RING_DEPTH="${BAM_SWEEP_RING_DEPTH:-1024}"
SUBMIT_BATCH="${BAM_SWEEP_SUBMIT_BATCH:-32}"
COMPLETION_BATCH="${BAM_SWEEP_COMPLETION_BATCH:-32}"

RESULT_ROOT="${BAM_SWEEP_RESULT_ROOT:-${ROOT_DIR}/build/results/remote-async-thread-sweep}"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
RESULT_DIR="${RESULT_ROOT}/${RUN_ID}"
CSV="${RESULT_DIR}/runs.csv"
SUMMARY="${RESULT_DIR}/summary.csv"

is_positive_integer() {
    [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

for value in "${DEPTH}" "${MAX_OUTSTANDING}" "${PREFERRED_THREADS}" \
             "${WARP_SIZE}" "${COARSE_STEP}" "${COARSE_REPEATS}" "${FINE_REPEATS}" \
             "${CLI_THREADS}"; do
    if ! is_positive_integer "${value}"; then
        echo "Expected a positive integer, got: ${value}" >&2
        exit 1
    fi
done

if [[ ! -x "${BIN}" ]]; then
    echo "Benchmark binary is missing or not executable: ${BIN}" >&2
    exit 1
fi

if [[ -z "${REMOTE_TRID}" ]]; then
    echo "BAM_SWEEP_REMOTE_TRID or GRAFIO_REMOTE_TRID must be set." >&2
    exit 1
fi

if [[ "${ACCESS_TYPE}" == "1" && "${BAM_SWEEP_ALLOW_WRITE:-0}" != "1" ]]; then
    echo "This sweep uses access_type=1 and repeatedly overwrites the remote namespace." >&2
    echo "Set BAM_SWEEP_ALLOW_WRITE=1 after confirming that destructive write testing is safe." >&2
    exit 1
fi

mkdir -p "${RESULT_DIR}"
printf '%s\n' \
    'phase,workers,window,threads,contexts_per_thread_min,contexts_per_thread_max,repeat,bandwidth_gib_s,ops_per_sec,elapsed_time,log' \
    > "${CSV}"
printf '%s\n' \
    'workers,window,phase,threads,median_bandwidth_gib_s' \
    > "${SUMMARY}"

coarse_candidates() {
    local minimum="$1"
    local maximum="$2"
    local preferred="${PREFERRED_THREADS}"
    local candidate

    if (( preferred < minimum )); then
        preferred="${minimum}"
    elif (( preferred > maximum )); then
        preferred="${maximum}"
    fi

    {
        echo "${minimum}"
        echo "${preferred}"
        echo "${maximum}"
        candidate=$((((minimum + COARSE_STEP - 1) / COARSE_STEP) * COARSE_STEP))
        while (( candidate <= maximum )); do
            echo "${candidate}"
            candidate=$((candidate + COARSE_STEP))
        done
    } | sort -n -u
}

fine_candidates() {
    local minimum="$1"
    local maximum="$2"
    local center="$3"
    local start=$((center > FINE_RADIUS ? center - FINE_RADIUS : minimum))
    local end=$((center + FINE_RADIUS))
    local candidate

    (( start < minimum )) && start="${minimum}"
    (( end > maximum )) && end="${maximum}"
    candidate=$((((start + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE))

    {
        echo "${center}"
        echo "${minimum}"
        while (( candidate <= end )); do
            if (( candidate >= minimum && candidate <= maximum )); then
                echo "${candidate}"
            fi
            candidate=$((candidate + WARP_SIZE))
        done
    } | sort -n -u
}

median_bandwidth() {
    local phase="$1"
    local workers="$2"
    local threads="$3"

    awk -F, -v phase="${phase}" -v workers="${workers}" -v threads="${threads}" \
        'NR > 1 && $1 == phase && $2 == workers && $4 == threads { print $8 }' \
        "${CSV}" |
        sort -n |
        awk '
            { values[NR] = $1 }
            END {
                if (NR == 0) exit 1
                if (NR % 2 == 1) print values[(NR + 1) / 2]
                else print (values[NR / 2] + values[NR / 2 + 1]) / 2
            }
        '
}

run_one() {
    local phase="$1"
    local workers="$2"
    local window="$3"
    local threads="$4"
    local repeat="$5"
    local contexts_min=$((window / threads))
    local contexts_max=$(((window + threads - 1) / threads))
    local log="${RESULT_DIR}/${phase}-w${workers}-t${threads}-r${repeat}.log"
    local bandwidth
    local ops_per_sec
    local elapsed

    echo "[${phase}] workers=${workers} window=${window} threads=${threads}" \
         "contexts/thread=${contexts_min}..${contexts_max} repeat=${repeat}"

    if ! env -u BAM_REMOTE_ASYNC_WINDOW \
        BAM_REMOTE_GPU_DIRECT=1 \
        BAM_REMOTE_ASYNC_DEPTH="${DEPTH}" \
        BAM_REMOTE_ASYNC_THREADS="${threads}" \
        BAM_REMOTE_MAX_OUTSTANDING="${MAX_OUTSTANDING}" \
        BAM_REMOTE_RING_DEPTH="${RING_DEPTH}" \
        BAM_REMOTE_SUBMIT_BATCH="${SUBMIT_BATCH}" \
        BAM_REMOTE_COMPLETION_BATCH="${COMPLETION_BATCH}" \
        "${BIN}" \
        --gpu="${GPU}" \
        --pages="${PAGES}" \
        --page_size="${PAGE_SIZE}" \
        --threads="${CLI_THREADS}" \
        --blk_size="${BLOCK_SIZE}" \
        --dataset_pages="${DATASET_PAGES}" \
        --total_bytes="${TOTAL_BYTES}" \
        --random="${RANDOM_ACCESS}" \
        --access_type="${ACCESS_TYPE}" \
        --remote_trid="${REMOTE_TRID}" \
        --remote_nsid="${REMOTE_NSID}" \
        --remote_workers="${workers}" \
        --remote_queue_depth="${REMOTE_QUEUE_DEPTH}" \
        --remote_queue_requests="${REMOTE_QUEUE_REQUESTS}" \
        > "${log}" 2>&1; then
        echo "Benchmark failed; last 40 log lines:" >&2
        tail -n 40 "${log}" >&2
        exit 1
    fi

    bandwidth="$(awk '/Effective Bandwidth\(GiB\/s\):/ { value=$NF } END { print value }' "${log}")"
    ops_per_sec="$(awk '/^Ops\/sec:/ { value=$2 } END { print value }' "${log}")"
    elapsed="$(awk '/^Elapsed Time:/ { value=$3 } END { print value }' "${log}")"
    if [[ -z "${bandwidth}" || -z "${ops_per_sec}" || -z "${elapsed}" ]]; then
        echo "Could not parse benchmark result from ${log}" >&2
        exit 1
    fi

    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
        "${phase}" "${workers}" "${window}" "${threads}" \
        "${contexts_min}" "${contexts_max}" "${repeat}" \
        "${bandwidth}" "${ops_per_sec}" "${elapsed}" "${log}" \
        >> "${CSV}"
    echo "  bandwidth=${bandwidth} GiB/s"
}

run_phase() {
    local phase="$1"
    local workers="$2"
    local window="$3"
    local repeats="$4"
    shift 4
    local candidates=("$@")
    local ordered=()
    local repeat
    local threads

    for ((repeat = 1; repeat <= repeats; ++repeat)); do
        if command -v shuf >/dev/null 2>&1; then
            mapfile -t ordered < <(printf '%s\n' "${candidates[@]}" | shuf)
        else
            ordered=("${candidates[@]}")
        fi
        for threads in "${ordered[@]}"; do
            run_one "${phase}" "${workers}" "${window}" "${threads}" "${repeat}"
        done
    done
}

best_threads_for_phase() {
    local phase="$1"
    local workers="$2"
    shift 2
    local candidates=("$@")
    local best_threads=""
    local best_bandwidth="-1"
    local threads
    local median

    for threads in "${candidates[@]}"; do
        median="$(median_bandwidth "${phase}" "${workers}" "${threads}")"
        printf '%s,%s,%s,%s,%s\n' \
            "${workers}" "$((workers * MAX_OUTSTANDING))" "${phase}" \
            "${threads}" "${median}" >> "${SUMMARY}"
        if awk -v candidate="${median}" -v current="${best_bandwidth}" \
            'BEGIN { exit !(candidate > current) }'; then
            best_threads="${threads}"
            best_bandwidth="${median}"
        fi
    done

    echo "${best_threads}"
}

echo "Results: ${RESULT_DIR}"
echo "workers: ${WORKERS_LIST}"
echo "depth=${DEPTH} max_outstanding=${MAX_OUTSTANDING} preferred_threads=${PREFERRED_THREADS}"
echo "coarse_step=${COARSE_STEP} coarse_repeats=${COARSE_REPEATS}" \
     "fine_repeats=${FINE_REPEATS} fine_radius=${FINE_RADIUS}"
echo "total_bytes_per_run=${TOTAL_BYTES} access_type=${ACCESS_TYPE}"

for workers in ${WORKERS_LIST}; do
    if ! is_positive_integer "${workers}"; then
        echo "Invalid worker count: ${workers}" >&2
        exit 1
    fi

    window=$((workers * MAX_OUTSTANDING))
    minimum_threads=$(((window + DEPTH - 1) / DEPTH))
    maximum_threads="${window}"
    (( maximum_threads > CLI_THREADS )) && maximum_threads="${CLI_THREADS}"
    if (( minimum_threads > maximum_threads )); then
        echo "No legal async thread count for workers=${workers}:" \
             "minimum=${minimum_threads} maximum=${maximum_threads}" >&2
        exit 1
    fi

    mapfile -t coarse < <(coarse_candidates "${minimum_threads}" "${maximum_threads}")
    echo "workers=${workers} coarse candidates: ${coarse[*]}"
    run_phase coarse "${workers}" "${window}" "${COARSE_REPEATS}" "${coarse[@]}"
    coarse_best="$(best_threads_for_phase coarse "${workers}" "${coarse[@]}")"

    mapfile -t fine < <(fine_candidates "${minimum_threads}" "${maximum_threads}" "${coarse_best}")
    echo "workers=${workers} coarse_best=${coarse_best}; fine candidates: ${fine[*]}"
    run_phase fine "${workers}" "${window}" "${FINE_REPEATS}" "${fine[@]}"
    fine_best="$(best_threads_for_phase fine "${workers}" "${fine[@]}")"
    fine_best_bandwidth="$(median_bandwidth fine "${workers}" "${fine_best}")"
    echo "workers=${workers} best_threads=${fine_best}" \
         "median_bandwidth=${fine_best_bandwidth} GiB/s"
done

echo "Sweep complete."
echo "Per-run results: ${CSV}"
echo "Median summary: ${SUMMARY}"
