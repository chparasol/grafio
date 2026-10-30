#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPDK_ROOT="${SPDK_ROOT:-}"
BUILD_BAM_DIR="${BUILD_BAM_DIR:-${ROOT_DIR}/build-grafio}"
NVCC="${NVCC:-nvcc}"
CXX="${CXX:-c++}"
GPU_ARCH="${GPU_ARCH:-89}"
OUTPUT="${OUTPUT:-${ROOT_DIR}/build/bin/spdk-nvmf-bfs-bench}"
OBJDIR="${ROOT_DIR}/build/obj/spdk_nvmf_bfs_bench"

if [[ -z "${SPDK_ROOT}" ]]; then
  echo "SPDK_ROOT is not set."
  echo "Example: SPDK_ROOT=/path/to/spdk GPU_ARCH=89 ${BASH_SOURCE[0]}"
  exit 1
fi
if [[ ! -d "${BUILD_BAM_DIR}/lib" ]]; then
  echo "Missing ${BUILD_BAM_DIR}/lib; build libnvm first."
  exit 1
fi

PKGCONFIG_DIR="${SPDK_ROOT}/build/lib/pkgconfig"
if [[ ! -d "${PKGCONFIG_DIR}" ]]; then
  echo "Missing ${PKGCONFIG_DIR}; build SPDK first."
  exit 1
fi

CUDA_BIN_DIR="$(cd "$(dirname "$(command -v "${NVCC}")")" && pwd)"
CUDA_ROOT="${CUDA_ROOT:-$(cd "${CUDA_BIN_DIR}/.." && pwd)}"
if [[ -d "${CUDA_ROOT}/lib64" ]]; then
  CUDA_LIBDIR="${CUDA_ROOT}/lib64"
  CUDA_INCLUDEDIR="${CUDA_ROOT}/include"
else
  CUDA_LIBDIR="${CUDA_ROOT}/targets/x86_64-linux/lib"
  CUDA_INCLUDEDIR="${CUDA_ROOT}/targets/x86_64-linux/include"
fi
if [[ ! -d "${CUDA_LIBDIR}" || ! -d "${CUDA_INCLUDEDIR}" ]]; then
  echo "Unable to locate CUDA libraries/includes under ${CUDA_ROOT}."
  exit 1
fi

mkdir -p "$(dirname "${OUTPUT}")" "${OBJDIR}"
SPDK_CFLAGS="$(PKG_CONFIG_PATH="${PKGCONFIG_DIR}" pkg-config --cflags spdk_nvme spdk_env_dpdk)"
SPDK_LIBS="$(PKG_CONFIG_PATH="${PKGCONFIG_DIR}" pkg-config --libs --static spdk_nvme spdk_env_dpdk)"
SYS_LIBS="$(PKG_CONFIG_PATH="${PKGCONFIG_DIR}" pkg-config --libs --static spdk_syslibs)"
SPDK_LIBDIRS="$(PKG_CONFIG_PATH="${PKGCONFIG_DIR}" pkg-config --libs-only-L --static spdk_nvme spdk_env_dpdk)"
SPDK_LIBS_NO_NVME="${SPDK_LIBS//-lspdk_nvme/}"
SPDK_LIBS_NO_NVME="${SPDK_LIBS_NO_NVME//-pthread/}"
SYS_LIBS="${SYS_LIBS//-pthread/}"
PROJECT_CFLAGS="-I${ROOT_DIR}/include -I${CUDA_INCLUDEDIR}"
GDR_LIBDIR="${GDR_LIBDIR:-/usr/local/lib}"
NVCC_FLAGS=(-std=c++17 -O2 -diag-suppress=1717 -DBAM_ENABLE_NVMF_REMOTE
  -gencode "arch=compute_${GPU_ARCH},code=sm_${GPU_ARCH}")

HOST_LINKER_ARGS=()
for libdir_flag in ${SPDK_LIBDIRS}; do
  [[ "${libdir_flag}" == -L* ]] &&
    HOST_LINKER_ARGS+=("-Wl,-rpath,${libdir_flag#-L}")
done
HOST_LINKER_ARGS+=("-Wl,-rpath,${SPDK_ROOT}/build/lib")
HOST_LINKER_ARGS+=("-Wl,-rpath,${CUDA_LIBDIR}")
HOST_LINKER_ARGS+=("-Wl,-rpath,${BUILD_BAM_DIR}/lib")
HOST_LINKER_ARGS+=("-Wl,-rpath,${GDR_LIBDIR}")

for source in spdk_initiator_context buffer_registry bridge_queue_pair descriptor_ring gpu_direct_backend; do
  "${CC:-cc}" -std=c11 -O2 -Wall -Wextra ${PROJECT_CFLAGS} ${SPDK_CFLAGS} \
    -c "${ROOT_DIR}/src/nvmf/${source}.c" -o "${OBJDIR}/${source}.o"
done

"${NVCC}" "${NVCC_FLAGS[@]}" -x cu ${PROJECT_CFLAGS} ${SPDK_CFLAGS} \
  -c "${ROOT_DIR}/src/nvmf/page_cache_remote_service.cpp" \
  -o "${OBJDIR}/page_cache_remote_service.o"
"${NVCC}" "${NVCC_FLAGS[@]}" ${PROJECT_CFLAGS} ${SPDK_CFLAGS} \
  -c "${ROOT_DIR}/benchmarks/bfs/main.cu" -o "${OBJDIR}/bfs_main.o"

"${CXX}" -std=c++17 -O2 -o "${OUTPUT}" \
  "${OBJDIR}/bfs_main.o" "${OBJDIR}/page_cache_remote_service.o" \
  "${OBJDIR}/spdk_initiator_context.o" "${OBJDIR}/buffer_registry.o" \
  "${OBJDIR}/bridge_queue_pair.o" "${OBJDIR}/descriptor_ring.o" \
  "${OBJDIR}/gpu_direct_backend.o" -pthread -L"${CUDA_LIBDIR}" \
  -L"${GDR_LIBDIR}" "${HOST_LINKER_ARGS[@]}" \
  -Wl,--whole-archive "${SPDK_ROOT}/build/lib/libspdk_nvme.a" \
  -Wl,--no-whole-archive -Wl,--start-group \
  -L"${BUILD_BAM_DIR}/lib" -lnvm ${SPDK_LIBS_NO_NVME} ${SYS_LIBS} \
  -lgdrapi -lcudart -lm -Wl,--end-group

echo "Built ${OUTPUT}"
