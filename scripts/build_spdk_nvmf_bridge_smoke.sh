#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPDK_ROOT="${SPDK_ROOT:-}"
OUTPUT="${ROOT_DIR}/build/bin/spdk-nvmf-bridge-smoke"

if [[ -z "${SPDK_ROOT}" ]]; then
  echo "SPDK_ROOT is not set."
  echo "Example: SPDK_ROOT=/path/to/spdk-25.09 ${BASH_SOURCE[0]}"
  exit 1
fi

PKGCONFIG_DIR="${SPDK_ROOT}/build/lib/pkgconfig"
if [[ ! -d "${PKGCONFIG_DIR}" ]]; then
  echo "Missing ${PKGCONFIG_DIR}."
  echo "Build SPDK first, for example:"
  echo "  cd \"${SPDK_ROOT}\""
  echo "  ./configure --with-rdma"
  echo "  make -j"
  exit 1
fi

mkdir -p "$(dirname "${OUTPUT}")"

SPDK_CFLAGS="$(PKG_CONFIG_PATH="${PKGCONFIG_DIR}" pkg-config --cflags spdk_nvme spdk_env_dpdk)"
SPDK_LIBS="$(PKG_CONFIG_PATH="${PKGCONFIG_DIR}" pkg-config --libs --static spdk_nvme spdk_env_dpdk)"
SYS_LIBS="$(PKG_CONFIG_PATH="${PKGCONFIG_DIR}" pkg-config --libs --static spdk_syslibs)"
SPDK_LIBDIRS="$(PKG_CONFIG_PATH="${PKGCONFIG_DIR}" pkg-config --libs-only-L --static spdk_nvme spdk_env_dpdk)"
SPDK_LIBS_NO_NVME="${SPDK_LIBS//-lspdk_nvme/}"
PROJECT_CFLAGS="-I${ROOT_DIR}/include"

RPATH_ARGS=()
for libdir_flag in ${SPDK_LIBDIRS}; do
  if [[ "${libdir_flag}" == -L* ]]; then
    libdir="${libdir_flag#-L}"
    RPATH_ARGS+=("-Wl,-rpath,${libdir}")
  fi
done

RPATH_ARGS+=("-Wl,-rpath,${SPDK_ROOT}/build/lib")

"${CC:-cc}" -std=c11 -O2 -Wall -Wextra \
  ${PROJECT_CFLAGS} \
  ${SPDK_CFLAGS} \
  -o "${OUTPUT}" \
  "${ROOT_DIR}/tools/spdk_nvmf_bridge_smoke.c" \
  "${ROOT_DIR}/src/nvmf/spdk_initiator_context.c" \
  "${ROOT_DIR}/src/nvmf/buffer_registry.c" \
  "${ROOT_DIR}/src/nvmf/bridge_queue_pair.c" \
  "${ROOT_DIR}/src/nvmf/descriptor_ring.c" \
  -pthread \
  "${RPATH_ARGS[@]}" \
  -Wl,--whole-archive "${SPDK_ROOT}/build/lib/libspdk_nvme.a" -Wl,--no-whole-archive \
  -Wl,--start-group \
  ${SPDK_LIBS_NO_NVME} \
  ${SYS_LIBS} \
  -lm \
  -Wl,--end-group

echo "Built ${OUTPUT}"
