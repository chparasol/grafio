#ifndef BAM_NVMF_BRIDGE_H
#define BAM_NVMF_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#include "gpu_ioring.h"
#include "spdk_initiator_context.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SpdkTransportSpec {
    char trstring[32];
    char traddr[256];
    char trsvcid[32];
    char subnqn[256];
    char hostnqn[256];
    uint32_t adrfam;
} SpdkTransportSpec;

typedef struct SpdkInitiatorOpts {
    const char *name;
    int shm_id;
    int mem_size_mb;
    uint8_t hugepage_single_segments;
    uint8_t reserved0[3];
} SpdkInitiatorOpts;

typedef struct SpdkNamespaceInfo {
    uint32_t nsid;
    uint32_t sector_size;
    uint32_t md_size;
    uint32_t max_xfer_bytes;
    uint64_t num_sectors;
} SpdkNamespaceInfo;

typedef struct BridgeBounceOps {
    int (*register_host_buffer)(void *ctx, void *host_ptr, uint64_t size);
    int (*unregister_host_buffer)(void *ctx, void *host_ptr);
    int (*get_device_pointer)(void *ctx, void *host_ptr, uint64_t *device_addr);
    int (*create_copy_handle)(void *ctx, void **copy_handle);
    void (*destroy_copy_handle)(void *ctx, void *copy_handle);
    int (*enqueue_device_to_host)(void *ctx, void *copy_handle,
                                  void *host_dst, const void *device_src, uint64_t size);
    int (*enqueue_host_to_device)(void *ctx, void *copy_handle,
                                  void *device_dst, const void *host_src, uint64_t size);
    /* Returns 0 when complete, -EAGAIN while pending, or another negative errno. */
    int (*query_copy)(void *ctx, void *copy_handle);
    void *ctx;
} BridgeBounceOps;

typedef struct BufferRegion {
    uint32_t buffer_id;
    uint32_t kind;
    void *host_addr;
    uint64_t device_addr;
    uint64_t ioaddr;
    uint64_t length;
} BufferRegion;

typedef struct BridgeDirectOps {
    int (*submit)(void *ctx,
                  struct spdk_nvme_ns *ns,
                  struct spdk_nvme_qpair *qpair,
                  const struct spdk_initiator_namespace_info *ns_info,
                  const GpuIoDesc *request,
                  const BufferRegion *region,
                  struct spdk_initiator_completion *completion);
    void *ctx;
} BridgeDirectOps;

typedef struct BridgeQueuePairOpts {
    uint32_t worker_id;
    uint32_t remote_queue_depth;
    uint32_t remote_queue_requests;
    uint32_t max_outstanding;
    uint32_t submit_batch;
    uint32_t completion_batch;
    uint32_t bounce_buffer_count;
    uint32_t bounce_buffer_bytes;
    uint32_t bounce_copy_timeout_ms;
    uint32_t fixed_nsid;
    uint32_t flags;
    uint8_t cooperative_gpu_copy;
    uint8_t reserved0[3];
    BridgeBounceOps bounce_ops;
    BridgeDirectOps direct_ops;
} BridgeQueuePairOpts;

typedef struct BridgeQueuePairDebugCounters {
    uint64_t slot_alloc_eagain_count;
    uint64_t request_ring_empty_count;
    uint64_t bounce_buffer_eagain_count;
    uint64_t transport_submit_eagain_count;
    uint64_t completion_ring_full_count;
} BridgeQueuePairDebugCounters;

typedef struct BridgeQueuePairState {
    uint32_t outstanding_count;
    uint32_t qpair_outstanding_count;
    uint16_t qpair_id;
    uint8_t qpair_connected;
    uint8_t reserved0;
    int32_t qpair_failure_reason;
} BridgeQueuePairState;

enum bam_nvmf_bridge_capability_flags {
    BAM_NVMF_BRIDGE_CAP_GPU_BOUNCE_SUBMIT = 1u << 0,
    BAM_NVMF_BRIDGE_CAP_GPU_DIRECT_BUFFER_KIND = 1u << 1,
    BAM_NVMF_BRIDGE_CAP_GPU_DIRECT_SUBMIT = 1u << 2
};

typedef struct BridgeQueuePairCapabilities {
    uint32_t flags;
} BridgeQueuePairCapabilities;

typedef struct spdk_initiator_context SpdkInitiatorContext;
typedef struct BridgeQueuePair BridgeQueuePair;
typedef struct BufferRegistry BufferRegistry;

int buffer_registry_create(BufferRegistry **registry);
void buffer_registry_destroy(BufferRegistry *registry);
int buffer_registry_register_host_dma(BufferRegistry *registry, const BufferRegion *region);
int buffer_registry_register_gpu_memory(BufferRegistry *registry, const BufferRegion *region);
int buffer_registry_register_gpu_direct_memory(BufferRegistry *registry, const BufferRegion *region);
int buffer_registry_lookup(BufferRegistry *registry, uint32_t buffer_id, BufferRegion *region);
int buffer_registry_unregister(BufferRegistry *registry, uint32_t buffer_id);

int bridge_queue_pair_create(BridgeQueuePair **bridge,
                             SpdkInitiatorContext *initiator,
                             BufferRegistry *buffers,
                             const BridgeQueuePairOpts *opts);
void bridge_queue_pair_destroy(BridgeQueuePair *bridge);

int bridge_queue_pair_submit(BridgeQueuePair *bridge,
                             const GpuIoDesc *request,
                             GpuCompletionDesc *completion);

int bridge_queue_pair_attach_rings(BridgeQueuePair *bridge,
                                   const GpuRingView *request_ring,
                                   const GpuRingView *completion_ring);
int bridge_queue_pair_attach_bounce_ack_ring(BridgeQueuePair *bridge,
                                             const GpuRingView *ack_ring);
int bridge_queue_pair_poll_submit(BridgeQueuePair *bridge, uint32_t budget, uint32_t *submitted);
int bridge_queue_pair_poll_complete(BridgeQueuePair *bridge, uint32_t budget, uint32_t *completed);
int bridge_queue_pair_service(BridgeQueuePair *bridge,
                              uint32_t submit_budget,
                              uint32_t completion_budget,
                              uint32_t *submitted,
                              uint32_t *completed);
uint32_t bridge_queue_pair_outstanding(const BridgeQueuePair *bridge);
int bridge_queue_pair_fail_outstanding(BridgeQueuePair *bridge,
                                       int status_code,
                                       uint32_t *published);
int bridge_queue_pair_snapshot_state(const BridgeQueuePair *bridge,
                                     BridgeQueuePairState *state);
int bridge_queue_pair_snapshot_debug_counters(const BridgeQueuePair *bridge,
                                              BridgeQueuePairDebugCounters *counters);
int bridge_queue_pair_get_capabilities(const BridgeQueuePair *bridge,
                                       BridgeQueuePairCapabilities *caps);

#ifdef __cplusplus
}
#endif

#endif
