#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/env_setup.sh"
SPDK_ROOT="${SPDK_ROOT:?SPDK_ROOT is required}"
BUILD_BAM_DIR="${BUILD_BAM_DIR:-${ROOT_DIR}/build-grafio}"

cd "${ROOT_DIR}"

# Build formal GPU Direct benchmarks only. Smoke/probe scripts remain manual
# diagnostics and are intentionally not included here.
export SPDK_ROOT BUILD_BAM_DIR
for build_script in \
  build_spdk_nvmf_bfs_bench.sh \
  build_spdk_nvmf_cache_bench.sh \
  build_spdk_nvmf_array_bench.sh \
  build_spdk_nvmf_reduction_bench.sh \
  build_spdk_nvmf_block_bench.sh; do
  "${ROOT_DIR}/scripts/${build_script}"
done
