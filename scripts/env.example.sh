# Copy this file to scripts/env.local.sh and set values for this machine.
# The local file is deliberately ignored by Git.

export GRAFIO_SPDK_ROOT="/path/to/spdk"
export GRAFIO_GPU=0
export GRAFIO_REMOTE_TRID='trtype:rdma adrfam:ipv4 traddr:192.0.2.10 trsvcid:4420 subnqn:nqn.2025-01.io.spdk:target'
export GRAFIO_DATA_DIR="${HOME}/grafio-data"
