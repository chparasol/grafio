#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GDRDRV_ENSURE_SCRIPT="${GDRDRV_ENSURE_SCRIPT:-${ROOT_DIR}/scripts/ensure_gdrdrv_device.sh}"

echo "[cleanup] stop target processes"
sudo pkill -f 'search_disk|search_disk_hybrid|spdk_write' || true

echo "[cleanup] stop nvidia services"
sudo systemctl stop nvidia-persistenced || true
sudo systemctl stop nvidia-fabricmanager || true

echo "[cleanup] kill users of nvidia devices"
sudo fuser -kv /dev/nvidia* /dev/nvidia-uvm* 2>/dev/null || true

echo "[cleanup] wait"
sleep 2

echo "[cleanup] current nvidia modules"
lsmod | grep '^nvidia' || true

echo "[cleanup] nvidia holders"
find /sys/module/nvidia/holders -maxdepth 1 -mindepth 1 -printf '%f\n' 2>/dev/null || true

echo "[cleanup] unload dependent modules"
sudo modprobe -r gdrdrv nvidia_peermem nvidia_uvm nvidia_drm nvidia_modeset || true

echo "[cleanup] unload nvidia"
sudo modprobe -r nvidia || true

echo "[cleanup] remaining nvidia modules"
lsmod | grep -E '^(gdrdrv|nvidia|nvidia_peermem|nvidia_uvm|nvidia_modeset|nvidia_drm)' || true

echo "[reload] load nvidia"
sudo modprobe nvidia

echo "[reload] load compute/runtime modules"
sudo modprobe nvidia_uvm || true
sudo modprobe nvidia_peermem || true
sudo modprobe gdrdrv || true

echo "[reload] load optional display modules"
sudo modprobe nvidia_modeset || true
sudo modprobe nvidia_drm || true

echo "[reload] ensure gdr device"
"${GDRDRV_ENSURE_SCRIPT}" || true

echo "[reload] start nvidia services"
sudo systemctl start nvidia-persistenced || true
sudo systemctl start nvidia-fabricmanager || true

echo "[reload] final module state"
lsmod | grep -E '^(gdrdrv|nvidia|nvidia_peermem|nvidia_uvm|nvidia_modeset|nvidia_drm)' || true

echo "[reload] gdr device"
ls -l /dev/gdrdrv || true

echo "[done]"
