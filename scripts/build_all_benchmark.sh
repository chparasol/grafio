#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/env_setup.sh"
SPDK_ROOT="${SPDK_ROOT:?SPDK_ROOT is required}"
BUILD_BAM_DIR="${BUILD_BAM_DIR:-${ROOT_DIR}/build-grafio}"

cd "${ROOT_DIR}"

# GPU Direct diagnostics. The bounce smoke test remains available separately.
SPDK_ROOT="${SPDK_ROOT}" BUILD_BAM_DIR="${BUILD_BAM_DIR}" \
  ./scripts/build_spdk_nvmf_page_cache_smoke.sh
SPDK_ROOT="${SPDK_ROOT}" ./scripts/build_spdk_nvmf_gpu_direct_probe.sh

# GPU Direct benchmarks.
SPDK_ROOT="${SPDK_ROOT}" BUILD_BAM_DIR="${BUILD_BAM_DIR}" \
  ./scripts/build_spdk_nvmf_bfs_bench.sh
SPDK_ROOT="${SPDK_ROOT}" BUILD_BAM_DIR="${BUILD_BAM_DIR}" \
  ./scripts/build_spdk_nvmf_cache_bench.sh
SPDK_ROOT="${SPDK_ROOT}" BUILD_BAM_DIR="${BUILD_BAM_DIR}" \
  ./scripts/build_spdk_nvmf_array_bench.sh
SPDK_ROOT="${SPDK_ROOT}" BUILD_BAM_DIR="${BUILD_BAM_DIR}" \
  ./scripts/build_spdk_nvmf_reduction_bench.sh
SPDK_ROOT="${SPDK_ROOT}" BUILD_BAM_DIR="${BUILD_BAM_DIR}" \
  ./scripts/build_spdk_nvmf_block_bench.sh
