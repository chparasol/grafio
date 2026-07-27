#!/bin/bash

set -e #遇到错误立即退出

cd ~/wuxuan/bam-master

# 第一组：smoke tests
SPDK_ROOT="$SPDK_ROOT" ./scripts/build_spdk_nvmf_gpu_bounce_smoke.sh
SPDK_ROOT="$SPDK_ROOT" BUILD_BAM_DIR="$BUILD_BAM_DIR"
./scripts/build_spdk_nvmf_page_cache_smoke.sh
SPDK_ROOT="$SPDK_ROOT" ./scripts/build_spdk_nvmf_gpu_direct_probe.sh

# 第二组：benchmark
SPDK_ROOT="$SPDK_ROOT" BUILD_BAM_DIR="$BUILD_BAM_DIR"
./scripts/build_spdk_nvmf_cache_bench.sh
SPDK_ROOT="$SPDK_ROOT" BUILD_BAM_DIR="$BUILD_BAM_DIR"
./scripts/build_spdk_nvmf_array_bench.sh
SPDK_ROOT="$SPDK_ROOT" BUILD_BAM_DIR="$BUILD_BAM_DIR"
./scripts/build_spdk_nvmf_reduction_bench.sh
SPDK_ROOT="$SPDK_ROOT" BUILD_BAM_DIR="$BUILD_BAM_DIR"
./scripts/build_spdk_nvmf_block_bench.sh