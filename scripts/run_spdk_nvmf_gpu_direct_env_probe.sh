#!/usr/bin/env bash
set -euo pipefail

resolve_cmd() {
  local name="$1"
  if command -v "${name}" >/dev/null 2>&1; then
    command -v "${name}"
    return 0
  fi

  if [[ -x "/usr/sbin/${name}" ]]; then
    echo "/usr/sbin/${name}"
    return 0
  fi

  if [[ -x "/sbin/${name}" ]]; then
    echo "/sbin/${name}"
    return 0
  fi

  return 1
}

print_kv() {
  printf "%s=%s\n" "$1" "$2"
}

trim() {
  sed 's/^[[:space:]]*//;s/[[:space:]]*$//'
}

gpu_name="unknown"
driver_version="unknown"
cuda_version="unknown"
gdrapi_present=0
gdrdrv_loaded=0
gdrdrv_device_present=0
gdrdrv_major="unknown"
gdrdrv_device_major="unknown"
gdrdrv_device_major_match=0
nvidia_peermem_loaded=0
ibv_present=0
rdma_device_count=0

NVIDIA_SMI_BIN="$(resolve_cmd nvidia-smi || true)"
NVCC_BIN="$(resolve_cmd nvcc || true)"
LDCONFIG_BIN="$(resolve_cmd ldconfig || true)"
LSMOD_BIN="$(resolve_cmd lsmod || true)"
IBV_DEVINFO_BIN="$(resolve_cmd ibv_devinfo || true)"

if [[ -n "${NVIDIA_SMI_BIN}" ]]; then
  gpu_line="$("${NVIDIA_SMI_BIN}" --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  if [[ -n "${gpu_line}" && "${gpu_line}" == *,* ]]; then
    gpu_name="$(echo "${gpu_line}" | cut -d',' -f1 | trim)"
    driver_version="$(echo "${gpu_line}" | cut -d',' -f2- | trim)"
  fi
fi

if [[ -n "${NVCC_BIN}" ]]; then
  cuda_version="$("${NVCC_BIN}" --version 2>/dev/null | tail -n 1 | trim || true)"
  if [[ -z "${cuda_version}" ]]; then
    cuda_version="unknown"
  fi
fi

if [[ -n "${LDCONFIG_BIN}" ]] && "${LDCONFIG_BIN}" -p 2>/dev/null | grep -q 'libgdrapi\.so'; then
  gdrapi_present=1
fi

if [[ -n "${LSMOD_BIN}" ]] && "${LSMOD_BIN}" | awk '{print $1}' | grep -qx 'gdrdrv'; then
  gdrdrv_loaded=1
fi

gdrdrv_major="$(awk '$2 == "gdrdrv" { print $1; exit }' /proc/devices)"
if [[ -z "${gdrdrv_major}" ]]; then
  gdrdrv_major="unknown"
fi

if [[ -e /dev/gdrdrv ]]; then
  gdrdrv_device_present=1
  if [[ -c /dev/gdrdrv ]]; then
    device_major_hex="$(stat -c '%t' /dev/gdrdrv)"
    if [[ -n "${device_major_hex}" ]]; then
      gdrdrv_device_major="$((16#${device_major_hex}))"
    fi
  fi
fi

if [[ "${gdrdrv_major}" != "unknown" && "${gdrdrv_device_major}" == "${gdrdrv_major}" ]]; then
  gdrdrv_device_major_match=1
fi

if [[ -n "${LSMOD_BIN}" ]] && "${LSMOD_BIN}" | awk '{print $1}' | grep -qx 'nvidia_peermem'; then
  nvidia_peermem_loaded=1
fi

if [[ -n "${IBV_DEVINFO_BIN}" ]]; then
  ibv_present=1
  rdma_device_count="$("${IBV_DEVINFO_BIN}" -l 2>/dev/null | awk '/^[[:space:]]*[0-9]+/{count++} END {print count+0}')"
fi

print_kv gpu_name "${gpu_name}"
print_kv nvidia_driver "${driver_version}"
print_kv cuda_toolkit "${cuda_version}"
print_kv gdrapi_present "${gdrapi_present}"
print_kv gdrdrv_loaded "${gdrdrv_loaded}"
print_kv gdrdrv_device_present "${gdrdrv_device_present}"
print_kv gdrdrv_major "${gdrdrv_major}"
print_kv gdrdrv_device_major "${gdrdrv_device_major}"
print_kv gdrdrv_device_major_match "${gdrdrv_device_major_match}"
print_kv nvidia_peermem_loaded "${nvidia_peermem_loaded}"
print_kv ibv_devinfo_present "${ibv_present}"
print_kv rdma_device_count "${rdma_device_count}"

if [[ "${gdrapi_present}" -eq 1 && "${gdrdrv_loaded}" -eq 1 && "${gdrdrv_device_present}" -eq 1 && "${gdrdrv_device_major_match}" -eq 1 && "${nvidia_peermem_loaded}" -eq 1 && "${ibv_present}" -eq 1 && "${rdma_device_count}" -gt 0 ]]; then
  echo "gpu_direct_env=ready_for_transport_integration"
else
  echo "gpu_direct_env=missing_prereqs"
fi
