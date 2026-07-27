#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
GDS_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

GDSIO="${GDSIO:-/usr/local/cuda-13.0/gds/tools/gdsio}"
TEST_FILE="${TEST_FILE:-/mnt/gds_nvmf/testfile_16G}"
CUFILE_CONFIG="${CUFILE_CONFIG:-${GDS_ROOT}/cufile-strict.json}"
GPU="${GPU:-0}"
WORKERS="${WORKERS:-256}"
TOTAL_BYTES="${TOTAL_BYTES:-536870912}"
TOTAL_SIZE="${TOTAL_SIZE:-512M}"
REPEATS="${REPEATS:-3}"
RUN_TAG="${RUN_TAG:-$(date -u +%Y%m%dT%H%M%S_%N)}"
LOG_DIR="${LOG_DIR:-${GDS_ROOT}/results}"
IO_SIZES_KIB=(4 8 16 32 64 128 256 512 1024)

READ_LOG="${LOG_DIR}/gds_sync_read_${TOTAL_BYTES}B_w${WORKERS}_${RUN_TAG}.log"
WRITE_LOG="${LOG_DIR}/gds_sync_write_${TOTAL_BYTES}B_w${WORKERS}_${RUN_TAG}.log"

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

[[ -x "${GDSIO}" ]] || fail "gdsio is not executable: ${GDSIO}"
[[ -f "${TEST_FILE}" ]] || fail "test file does not exist: ${TEST_FILE}"
[[ -r "${CUFILE_CONFIG}" ]] || fail "cuFile config is not readable: ${CUFILE_CONFIG}"
[[ "${WORKERS}" =~ ^[1-9][0-9]*$ ]] || fail "WORKERS must be a positive integer"
[[ "${REPEATS}" =~ ^[1-9][0-9]*$ ]] || fail "REPEATS must be a positive integer"
[[ "${TOTAL_BYTES}" =~ ^[1-9][0-9]*$ ]] || fail "TOTAL_BYTES must be a positive integer"

mount_target="$(findmnt -n -o TARGET -T "${TEST_FILE}" 2>/dev/null || true)"
mount_options="$(findmnt -n -o OPTIONS -T "${TEST_FILE}" 2>/dev/null || true)"
[[ "${mount_target}" == "/mnt/gds_nvmf" ]] ||
    fail "${TEST_FILE} is not on /mnt/gds_nvmf (found ${mount_target:-unmounted})"
[[ ",${mount_options}," == *,rw,* ]] || fail "/mnt/gds_nvmf is not mounted read-write"

mkdir -p "${LOG_DIR}"
export CUFILE_ENV_PATH_JSON="${CUFILE_CONFIG}"

write_log_header() {
    local mode="$1"
    local log_file="$2"

    {
        echo "GDS fixed-workload blockbenchmark comparison"
        echo "mode=gds_sync"
        echo "access=sequential_${mode}"
        echo "xfer_type=0"
        echo "total_bytes=${TOTAL_BYTES}"
        echo "gds_workers=${WORKERS}"
        echo "estimated_max_total_outstanding=${WORKERS}"
        echo "gpu=${GPU}"
        echo "test_file=${TEST_FILE}"
        echo "io_sizes_kib=${IO_SIZES_KIB[*]}"
        echo "repeats=${REPEATS}"
        echo "gdsio=${GDSIO}"
        echo "cufile_config=${CUFILE_CONFIG}"
        echo
    } | tee "${log_file}"
}

run_group() {
    local mode="$1"
    local operation="$2"
    local log_file="$3"
    local io_kib repeat io_bytes expected_ops output result_line
    local completed_ops elapsed_seconds elapsed_us completed_bytes iops bandwidth status

    write_log_header "${mode}" "${log_file}"

    for io_kib in "${IO_SIZES_KIB[@]}"; do
        io_bytes=$((io_kib * 1024))
        (( TOTAL_BYTES % io_bytes == 0 )) || fail "${io_kib} KiB does not divide ${TOTAL_BYTES} bytes"
        expected_ops=$((TOTAL_BYTES / io_bytes))

        for ((repeat = 1; repeat <= REPEATS; ++repeat)); do
            {
                echo
                echo "================================================================"
                echo "mode=gds_sync access=${mode} io_size=${io_kib}KiB total_bytes=${TOTAL_BYTES} repeat=${repeat}/${REPEATS}"
                echo "workers=${WORKERS} xfer_type=0 expected_max_outstanding=${WORKERS}"
                echo "expected_ops=${expected_ops} expected_bytes=${TOTAL_BYTES}"
                echo "================================================================"
            } | tee -a "${log_file}"

            set +e
            output="$("${GDSIO}" \
                -f "${TEST_FILE}" \
                -d "${GPU}" \
                -m 0 \
                -w "${WORKERS}" \
                -s "${TOTAL_SIZE}" \
                -o 0 \
                -i "${io_kib}K" \
                -I "${operation}" \
                -x 0 \
                -J 2>&1)"
            gdsio_rc=$?
            set -e
            printf '%s\n' "${output}" | tee -a "${log_file}"
            (( gdsio_rc == 0 )) || fail "gdsio ${mode} ${io_kib}KiB repeat ${repeat} failed with rc=${gdsio_rc}"

            result_line="$(printf '%s\n' "${output}" | grep -m1 '^IoType:' || true)"
            [[ -n "${result_line}" ]] || fail "gdsio result line is missing"
            completed_ops="$(sed -n 's/.* ops: \([0-9][0-9]*\).*/\1/p' <<<"${result_line}")"
            elapsed_seconds="$(sed -n 's/.* total_time \([0-9][0-9.]*\) secs.*/\1/p' <<<"${result_line}")"
            [[ "${completed_ops}" =~ ^[0-9]+$ ]] || fail "could not parse completed ops"
            [[ -n "${elapsed_seconds}" ]] || fail "could not parse elapsed time"

            completed_bytes=$((completed_ops * io_bytes))
            read -r elapsed_us iops bandwidth < <(
                awk -v seconds="${elapsed_seconds}" -v ops="${completed_ops}" -v bytes="${completed_bytes}" \
                    'BEGIN { printf "%.0f %.6f %.6f\n", seconds * 1000000, ops / seconds, bytes / seconds / 1073741824 }'
            )
            if (( completed_ops == expected_ops && completed_bytes == TOTAL_BYTES )); then
                status="VALID"
            else
                status="INVALID_INCOMPLETE_WORKLOAD"
            fi

            {
                printf 'Elapsed Time: %s\tExpected Ops: %s\tCompleted Ops: %s\tData Size (bytes): %s\n' \
                    "${elapsed_us}" "${expected_ops}" "${completed_ops}" "${completed_bytes}"
                printf 'Ops/sec: %s\tEffective Bandwidth(GiB/s): %s\n' "${iops}" "${bandwidth}"
                echo "comparison_status=${status}"
            } | tee -a "${log_file}"
        done
    done
}

echo "Running fixed-workload GDS synchronous sequential reads..."
run_group read 0 "${READ_LOG}"

echo "Running fixed-workload GDS synchronous sequential writes..."
run_group write 1 "${WRITE_LOG}"

echo
echo "GDS synchronous blockbenchmark comparison completed."
echo "Read results:  ${READ_LOG}"
echo "Write results: ${WRITE_LOG}"
