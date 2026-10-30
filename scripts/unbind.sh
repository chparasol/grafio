#!/usr/bin/env bash
set -euo pipefail

readonly CONFIRMATION="I_UNDERSTAND_NVME_DEVICES_WILL_GO_OFFLINE"

if [[ "${GRAFIO_CONFIRM_NVME_UNBIND:-}" != "${CONFIRMATION}" ]]; then
  echo "Refusing to unbind NVMe devices." >&2
  echo "Set GRAFIO_CONFIRM_NVME_UNBIND=${CONFIRMATION} and pass explicit PCI addresses." >&2
  exit 2
fi

if [[ "$#" -eq 0 ]]; then
  echo "Usage: $0 <PCI-address> [<PCI-address> ...]" >&2
  exit 2
fi

for pci_address in "$@"; do
  if [[ ! "${pci_address}" =~ ^[[:xdigit:]]{4}:[[:xdigit:]]{2}:[[:xdigit:]]{2}\.[0-7]$ ]]; then
    echo "Invalid PCI address: ${pci_address}" >&2
    exit 2
  fi

  unbind_path="/sys/bus/pci/devices/${pci_address}/driver/unbind"
  if [[ ! -w "${unbind_path}" ]]; then
    echo "Device is absent, already unbound, or not writable: ${pci_address}" >&2
    exit 1
  fi
done

for pci_address in "$@"; do
  echo "Unbinding explicitly selected NVMe device ${pci_address}" >&2
  printf '%s' "${pci_address}" > "/sys/bus/pci/devices/${pci_address}/driver/unbind"
done
