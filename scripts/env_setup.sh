#!/usr/bin/env bash
# Source this file before running a Grafio script:
#   source scripts/env_setup.sh

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
LOCAL_CONFIG="${GRAFIO_ENV_FILE:-${SCRIPT_DIR}/env.local.sh}"

if [[ -f "${LOCAL_CONFIG}" ]]; then
  # shellcheck source=/dev/null
  source "${LOCAL_CONFIG}"
else
  echo "Grafio local configuration not found: ${LOCAL_CONFIG}" >&2
  echo "Copy scripts/env.example.sh to scripts/env.local.sh and adapt it for this machine." >&2
fi

export GRAFIO_ROOT="${ROOT_DIR}"
export BUILD_BAM_DIR="${BUILD_BAM_DIR:-${ROOT_DIR}/build-grafio}"
export GPU="${GPU:-${GRAFIO_GPU:-0}}"

if [[ -z "${SPDK_ROOT:-}" && -n "${GRAFIO_SPDK_ROOT:-}" ]]; then
  export SPDK_ROOT="${GRAFIO_SPDK_ROOT}"
fi
if [[ -z "${TRID:-}" && -n "${GRAFIO_REMOTE_TRID:-}" ]]; then
  export TRID="${GRAFIO_REMOTE_TRID}"
fi

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "Run: source ${BASH_SOURCE[0]}" >&2
  exit 2
fi
