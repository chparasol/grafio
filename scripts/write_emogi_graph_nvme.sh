#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_setup.sh"

readonly CONFIRMATION="I_UNDERSTAND_TARGET_DATA_WILL_BE_OVERWRITTEN"
readonly GIB=$((1024 * 1024 * 1024))

BINARY="${BINARY:-./bin/nvm-readwrite-bench}"
DATA_DIR="${DATA_DIR:-${GRAFIO_DATA_DIR:?GRAFIO_DATA_DIR is required; set it in scripts/env.local.sh}}"
TARGET_CAPACITY_BYTES="${TARGET_CAPACITY_BYTES:-}"
TARGET_DESCRIPTION="${TARGET_DESCRIPTION:-}"

if [[ "${GRAFIO_CONFIRM_DESTRUCTIVE_WRITE:-}" != "${CONFIRMATION}" ]]; then
  echo "Refusing destructive NVMe writes." >&2
  echo "Set GRAFIO_CONFIRM_DESTRUCTIVE_WRITE=${CONFIRMATION} after reviewing the targets." >&2
  exit 2
fi
if [[ -z "${TARGET_DESCRIPTION}" || -z "${TARGET_CAPACITY_BYTES}" ]]; then
  echo "TARGET_DESCRIPTION and TARGET_CAPACITY_BYTES are required." >&2
  exit 2
fi
if [[ ! "${TARGET_CAPACITY_BYTES}" =~ ^[0-9]+$ ]]; then
  echo "TARGET_CAPACITY_BYTES must be an integer." >&2
  exit 2
fi
if [[ ! -x "${BINARY}" ]]; then
  echo "Benchmark binary is not executable: ${BINARY}" >&2
  exit 1
fi

files=(
  GAP-kron.bel.dst GAP-kron.bel.val
  GAP-urand.bel.dst GAP-urand.bel.val
  com-Friendster.bel.dst com-Friendster.bel.val
  MOLIERE_2016.bel.dst MOLIERE_2016.bel.val
  uk-2007-05.bel.dst uk-2007-05.bel.val
  sk-2005.bel.dst sk-2005.bel.val
)
offset_gib=(0 32 64 128 160 192 224 288 320 352 384 416)

for index in "${!files[@]}"; do
  input="${DATA_DIR}/${files[index]}"
  if [[ ! -f "${input}" ]]; then
    echo "Input file does not exist: ${input}" >&2
    exit 1
  fi
  input_size="$(stat -c '%s' "${input}")"
  offset=$((offset_gib[index] * GIB))
  if (( offset > TARGET_CAPACITY_BYTES || input_size > TARGET_CAPACITY_BYTES - offset )); then
    echo "Write exceeds declared capacity: ${input} at byte ${offset}" >&2
    exit 1
  fi
done

echo "Writing graph data to confirmed target: ${TARGET_DESCRIPTION}" >&2
for index in "${!files[@]}"; do
  input="${DATA_DIR}/${files[index]}"
  offset=$((offset_gib[index] * GIB))
  "${BINARY}" -f "${input}" -p $((2 * 1024 * 1024)) -t $((2 * 1024 * 1024)) \
    -b 128 -i 16 --queue_depth 4096 --num_queues 128 -l "${offset}" -o 1
done
