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

run_privileged() {
  if [[ "${EUID}" -eq 0 ]]; then
    "$@"
  else
    sudo "$@"
  fi
}

device_major_decimal() {
  local path="$1"
  local major_hex

  if [[ ! -c "${path}" ]]; then
    return 1
  fi

  major_hex="$(stat -c '%t' "${path}")"
  if [[ -z "${major_hex}" ]]; then
    return 1
  fi

  printf "%d\n" "$((16#${major_hex}))"
}

MODPROBE_BIN="$(resolve_cmd modprobe || true)"
LDCONFIG_BIN="$(resolve_cmd ldconfig || true)"

if [[ -z "${MODPROBE_BIN}" ]]; then
  echo "modprobe not found; cannot ensure gdrdrv." >&2
  exit 1
fi

if ! lsmod | awk '{print $1}' | grep -qx 'gdrdrv'; then
  echo "[gdrdrv] loading module"
  run_privileged "${MODPROBE_BIN}" gdrdrv
fi

expected_major="$(awk '$2 == "gdrdrv" { print $1; exit }' /proc/devices)"
if [[ -z "${expected_major}" ]]; then
  echo "gdrdrv is loaded but no major was found in /proc/devices." >&2
  exit 1
fi

actual_major=""
if [[ -e /dev/gdrdrv ]]; then
  actual_major="$(device_major_decimal /dev/gdrdrv || true)"
fi

if [[ "${actual_major}" != "${expected_major}" ]]; then
  if [[ -n "${actual_major}" ]]; then
    echo "[gdrdrv] recreating /dev/gdrdrv major ${actual_major} -> ${expected_major}"
  else
    echo "[gdrdrv] creating /dev/gdrdrv major ${expected_major}"
  fi
  run_privileged rm -f /dev/gdrdrv
  run_privileged mknod -m 666 /dev/gdrdrv c "${expected_major}" 0
else
  echo "[gdrdrv] /dev/gdrdrv major ${actual_major} is current"
fi

run_privileged chmod 666 /dev/gdrdrv

if [[ -n "${LDCONFIG_BIN}" ]]; then
  run_privileged "${LDCONFIG_BIN}" || true
fi
