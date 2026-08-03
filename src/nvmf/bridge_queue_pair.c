#include "nvmf_bridge.h"

#include <stdatomic.h>

#include "spdk/env.h"
#include "spdk/nvme_spec.h"

struct bridge_bounce_buffer {
    void *host_addr;
    uint64_t device_addr;
    uint32_t bytes;
    bool in_use;
    bool host_registered;
};

struct bridge_request_slot {
    struct spdk_initiator_completion completion;
    GpuCompletionDesc completion_value;
    GpuCompletionDesc *completion_out;
    struct bridge_bounce_buffer *bounce;
    void *copy_handle;
    void *spdk_buffer_ptr;
    void *gpu_buffer_ptr;
    GpuIoDesc deferred_request;
    uint32_t bytes_requested;
    uint64_t user_tag;
    uint64_t bounce_copy_started_ticks;
    uint64_t bounce_token;
    uint64_t direct_completion_context;
    uint32_t generation;
    bool in_use;
    bool submitted_to_qpair;
    bool ready_to_publish;
    bool bounce_copy_pending;
    bool copy_gpu_to_bounce_before_submit;
    bool copy_bounce_to_gpu_on_completion;
    bool failure_published;
    bool cooperative_gpu_copy;
    bool cooperative_waiting_gpu;
    bool cooperative_phase_ready;
    bool direct_completion;
};

struct BridgeQueuePair {
    SpdkInitiatorContext *initiator;
    BufferRegistry *buffers;
    struct spdk_nvme_qpair *qpair;
    struct spdk_nvme_ns *ns;
    struct spdk_initiator_namespace_info ns_info;
    struct bridge_request_slot *slots;
    struct bridge_bounce_buffer *bounce_buffers;
    BridgeBounceOps bounce_ops;
    BridgeDirectOps direct_ops;
    uint32_t slot_count;
    uint32_t outstanding_count;
    uint32_t bounce_buffer_count;
    uint32_t bounce_buffer_bytes;
    uint64_t bounce_copy_timeout_ticks;
    uint32_t fixed_nsid;
    const GpuRingView *request_ring;
    const GpuRingView *completion_ring;
    const GpuRingView *bounce_ack_ring;
    atomic_uint_fast64_t slot_alloc_eagain_count;
    atomic_uint_fast64_t request_ring_empty_count;
    atomic_uint_fast64_t bounce_buffer_eagain_count;
    atomic_uint_fast64_t transport_submit_eagain_count;
    atomic_uint_fast64_t completion_ring_full_count;
    uint64_t service_loop_count;
    uint32_t worker_id;
    bool cooperative_gpu_copy;
};

struct bridge_buffer_binding {
    void *spdk_buffer;
    void *gpu_buffer_ptr;
    struct bridge_bounce_buffer *bounce;
    BufferRegion direct_region;
    bool copy_gpu_to_bounce_before_submit;
    bool copy_bounce_to_gpu_on_completion;
    bool use_direct_submit;
};

enum bridge_data_direction {
    BRIDGE_DATA_NONE = 0,
    BRIDGE_DATA_READ = 1,
    BRIDGE_DATA_WRITE = 2,
};

static bool
bridge_queue_pair_budget_reached(uint32_t count, uint32_t budget)
{
    return budget != 0 && count >= budget;
}

static int
bridge_queue_pair_request_direction(const GpuIoDesc *request)
{
    switch (request->opcode) {
    case BAM_NVMF_OP_READ:
        return BRIDGE_DATA_READ;
    case BAM_NVMF_OP_WRITE:
        return BRIDGE_DATA_WRITE;
    case BAM_NVMF_OP_FLUSH:
        return BRIDGE_DATA_NONE;
    case BAM_NVMF_OP_IO_RAW:
        if (request->raw_cdw0 == SPDK_NVME_OPC_READ) {
            return BRIDGE_DATA_READ;
        }
        if (request->raw_cdw0 == SPDK_NVME_OPC_WRITE) {
            return BRIDGE_DATA_WRITE;
        }
        return -ENOTSUP;
    default:
        return -ENOTSUP;
    }
}

static void
bridge_queue_pair_debug_inc(atomic_uint_fast64_t *counter)
{
    atomic_fetch_add_explicit(counter, 1, memory_order_relaxed);
}

static bool
bridge_queue_pair_bounce_copy_timed_out(const BridgeQueuePair *bridge,
                                        const struct bridge_request_slot *slot)
{
    return bridge->bounce_copy_timeout_ticks != 0 &&
           spdk_get_ticks() - slot->bounce_copy_started_ticks >=
               bridge->bounce_copy_timeout_ticks;
}

static struct bridge_bounce_buffer *
bridge_queue_pair_acquire_bounce_buffer(BridgeQueuePair *bridge)
{
    uint32_t i;

    for (i = 0; i < bridge->bounce_buffer_count; ++i) {
        if (!bridge->bounce_buffers[i].in_use) {
            bridge->bounce_buffers[i].in_use = true;
            memset(bridge->bounce_buffers[i].host_addr, 0, bridge->bounce_buffers[i].bytes);
            return &bridge->bounce_buffers[i];
        }
    }

    return NULL;
}

static void
bridge_queue_pair_release_bounce_buffer(struct bridge_bounce_buffer *bounce)
{
    if (bounce == NULL) {
        return;
    }

    bounce->in_use = false;
}

static struct bridge_request_slot *
bridge_queue_pair_alloc_slot(BridgeQueuePair *bridge)
{
    uint32_t i;

    for (i = 0; i < bridge->slot_count; ++i) {
        if (!bridge->slots[i].in_use) {
            struct bridge_request_slot *slot = &bridge->slots[i];
            void *copy_handle = slot->copy_handle;
            uint32_t generation = slot->generation + 1;

            if (generation == 0) {
                generation = 1;
            }

            memset(slot, 0, sizeof(*slot));
            slot->copy_handle = copy_handle;
            slot->generation = generation;
            slot->bounce_token = ((uint64_t)generation << 32) | i;
            slot->in_use = true;
            bridge->outstanding_count++;
            spdk_initiator_completion_reset(&slot->completion);
            return slot;
        }
    }

    return NULL;
}

static void
bridge_queue_pair_release_slot(BridgeQueuePair *bridge, struct bridge_request_slot *slot)
{
    void *copy_handle = slot->copy_handle;
    uint32_t generation = slot->generation;

    bridge_queue_pair_release_bounce_buffer(slot->bounce);
    memset(slot, 0, sizeof(*slot));
    slot->copy_handle = copy_handle;
    slot->generation = generation;
    if (bridge->outstanding_count > 0) {
        bridge->outstanding_count--;
    }
}

static void
bridge_queue_pair_fill_completion(struct bridge_request_slot *slot, int status_code, uint16_t flags)
{
    uint16_t nvme_status = 0;

    if (status_code != 0) {
        flags |= BAM_NVMF_CPL_F_NVME_ERROR;
    }

    if (slot->completion.done) {
        nvme_status = (uint16_t)((slot->completion.cpl.status.sct << 8) | slot->completion.cpl.status.sc);
    }

    slot->completion_value.user_tag = slot->user_tag;
    slot->completion_value.status_code = status_code;
    slot->completion_value.nvme_status = nvme_status;
    slot->completion_value.flags = flags |
        (slot->direct_completion ? BAM_NVMF_CPL_F_DIRECT_COMPLETION : 0);
    slot->completion_value.bytes_done = status_code == 0 ? slot->bytes_requested : 0;
    slot->completion_value.result_dw0 = slot->completion.done ? slot->completion.cpl.cdw0 : 0;
    slot->completion_value.reserved0 = slot->direct_completion ?
        slot->direct_completion_context : 0;
    slot->completion_value.bounce_device_addr = 0;
    slot->completion_value.bounce_token = 0;
}

static void
bridge_queue_pair_fill_bounce_ready(struct bridge_request_slot *slot, uint16_t ready_flag)
{
    memset(&slot->completion_value, 0, sizeof(slot->completion_value));
    slot->completion_value.user_tag = slot->user_tag;
    slot->completion_value.status_code = 0;
    slot->completion_value.flags = ready_flag;
    slot->completion_value.bytes_done = slot->bytes_requested;
    slot->completion_value.bounce_device_addr = slot->bounce->device_addr;
    slot->completion_value.bounce_token = slot->bounce_token;
    slot->cooperative_phase_ready = true;
    slot->bounce_copy_started_ticks = spdk_get_ticks();
}

static void
bridge_queue_pair_set_immediate_completion_route(const struct bridge_request_slot *slot,
                                                 GpuCompletionDesc *completion)
{
    if (slot->direct_completion) {
        completion->flags |= BAM_NVMF_CPL_F_DIRECT_COMPLETION;
        completion->reserved0 = slot->direct_completion_context;
    } else {
        completion->reserved0 = 0;
    }
}

static void
bridge_queue_pair_mark_error(struct bridge_request_slot *slot, int status_code, uint16_t flags)
{
    slot->completion.done = true;
    slot->completion.status = status_code;
    memset(&slot->completion.cpl, 0, sizeof(slot->completion.cpl));
    bridge_queue_pair_fill_completion(slot, status_code, BAM_NVMF_CPL_F_DONE | flags);
    slot->ready_to_publish = true;
}

static int
bridge_queue_pair_validate_request(BridgeQueuePair *bridge,
                                   const GpuIoDesc *request,
                                   struct bridge_buffer_binding *binding)
{
    BufferRegion region = {};
    uint32_t request_nsid;
    bool use_host_buffer;
    bool use_gpu_buffer;
    int rc;

    if (bridge == NULL || request == NULL || binding == NULL) {
        return -EINVAL;
    }

    if (request->opcode == BAM_NVMF_OP_INVALID) {
        return -EINVAL;
    }

    request_nsid = request->nsid != 0 ? request->nsid : bridge->fixed_nsid;
    if (request_nsid != 0 && request_nsid != bridge->ns_info.nsid) {
        return -EINVAL;
    }

    if (request->opcode == BAM_NVMF_OP_FLUSH) {
        return 0;
    }

    use_host_buffer = (request->flags & BAM_NVMF_DESC_F_USE_HOST_BUFFER) != 0;
    use_gpu_buffer = (request->flags & BAM_NVMF_DESC_F_USE_GPU_BUFFER) != 0;

    if (use_host_buffer == use_gpu_buffer) {
        return -EINVAL;
    }

    rc = buffer_registry_lookup(bridge->buffers, request->buffer_id, &region);
    if (rc != 0) {
        return rc;
    }

    if ((request->flags & BAM_NVMF_DESC_F_DIRECT_COMPLETION) != 0 &&
        (!use_gpu_buffer || region.kind != BAM_NVMF_BUFFER_GPU_DIRECT)) {
        return -ENOTSUP;
    }

    if (request->byte_size > UINT32_MAX) {
        return -E2BIG;
    }

    if (request->buffer_offset > region.length || request->byte_size > region.length - request->buffer_offset) {
        return -ERANGE;
    }

    if (request->nlb == 0) {
        return -EINVAL;
    }

    rc = spdk_initiator_context_validate_range(bridge->initiator, request->slba, request->nlb);
    if (rc != 0) {
        return rc;
    }

    if (request->byte_size != (uint64_t)bridge->ns_info.sector_size * request->nlb) {
        return -EINVAL;
    }

    if (use_host_buffer) {
        if (region.kind != BAM_NVMF_BUFFER_HOST_DMA || region.host_addr == NULL) {
            return -ENOTSUP;
        }

        binding->spdk_buffer = (uint8_t *)region.host_addr + request->buffer_offset;
        return 0;
    }

    rc = bridge_queue_pair_request_direction(request);
    if (rc <= BRIDGE_DATA_NONE) {
        return rc == BRIDGE_DATA_NONE ? -ENOTSUP : rc;
    }

    if (region.kind == BAM_NVMF_BUFFER_GPU_DIRECT) {
        if (bridge->direct_ops.submit == NULL) {
            /*
             * Phase 6 hook:
             * GPU-direct transport / memory-domain submission is not wired yet.
             * Keep the boundary explicit so future zero-copy work does not need
             * to overload the bounce-buffer path.
             */
            return -ENOTSUP;
        }

        binding->direct_region = region;
        binding->use_direct_submit = true;
        return 0;
    }

    if (region.kind != BAM_NVMF_BUFFER_GPU_BOUNCE || region.device_addr == 0) {
        return -ENOTSUP;
    }

    if (bridge->bounce_buffer_count == 0 || bridge->bounce_buffer_bytes == 0) {
        return -ENOTSUP;
    }

    if (!bridge->cooperative_gpu_copy &&
        (bridge->bounce_ops.enqueue_device_to_host == NULL ||
         bridge->bounce_ops.enqueue_host_to_device == NULL ||
         bridge->bounce_ops.query_copy == NULL)) {
        return -ENOTSUP;
    }

    if (request->byte_size > bridge->bounce_buffer_bytes) {
        return -E2BIG;
    }

    binding->bounce = bridge_queue_pair_acquire_bounce_buffer(bridge);
    if (binding->bounce == NULL) {
        bridge_queue_pair_debug_inc(&bridge->bounce_buffer_eagain_count);
        return -EAGAIN;
    }

    binding->spdk_buffer = binding->bounce->host_addr;
    binding->gpu_buffer_ptr = (void *)(uintptr_t)(region.device_addr + request->buffer_offset);

    if (rc == BRIDGE_DATA_WRITE) {
        binding->copy_gpu_to_bounce_before_submit = true;
    } else {
        binding->copy_bounce_to_gpu_on_completion = true;
    }

    return 0;
}

static int
bridge_queue_pair_submit_bounce_request(BridgeQueuePair *bridge,
                                        struct bridge_request_slot *slot,
                                        const GpuIoDesc *request)
{
    void *buffer_ptr = slot->spdk_buffer_ptr;
    int rc;

    switch (request->opcode) {
    case BAM_NVMF_OP_READ:
        rc = spdk_nvme_ns_cmd_read(bridge->ns, bridge->qpair, buffer_ptr,
                                   request->slba, request->nlb,
                                   spdk_initiator_completion_cb, &slot->completion, 0);
        break;
    case BAM_NVMF_OP_WRITE:
        rc = spdk_nvme_ns_cmd_write(bridge->ns, bridge->qpair, buffer_ptr,
                                    request->slba, request->nlb,
                                    spdk_initiator_completion_cb, &slot->completion, 0);
        break;
    case BAM_NVMF_OP_FLUSH:
        slot->bytes_requested = 0;
        rc = spdk_nvme_ns_cmd_flush(bridge->ns, bridge->qpair,
                                    spdk_initiator_completion_cb, &slot->completion);
        break;
    case BAM_NVMF_OP_IO_RAW: {
        struct spdk_nvme_cmd cmd = {};

        cmd.opc = (uint8_t)request->raw_cdw0;
        cmd.nsid = bridge->ns_info.nsid;
        cmd.cdw10 = (uint32_t)(request->slba & 0xffffffffu);
        cmd.cdw11 = (uint32_t)(request->slba >> 32);
        cmd.cdw12 = request->nlb - 1;
        rc = spdk_nvme_ctrlr_cmd_io_raw(spdk_initiator_context_get_ctrlr(bridge->initiator),
                                        bridge->qpair,
                                        &cmd,
                                        buffer_ptr,
                                        slot->bytes_requested,
                                        spdk_initiator_completion_cb,
                                        &slot->completion);
        break;
    }
    default:
        rc = -ENOTSUP;
        break;
    }

    if (rc == 0) {
        slot->submitted_to_qpair = true;
    }
    return rc;
}

static int
bridge_queue_pair_start_request(BridgeQueuePair *bridge,
                                struct bridge_request_slot *slot,
                                const GpuIoDesc *request,
                                GpuCompletionDesc *completion_target,
                                bool immediate_mode)
{
    struct bridge_buffer_binding binding = {};
    int rc;

    slot->completion_out = completion_target;
    slot->bytes_requested = (uint32_t)request->byte_size;
    slot->user_tag = request->user_tag;
    slot->direct_completion =
        (request->flags & BAM_NVMF_DESC_F_DIRECT_COMPLETION) != 0;
    slot->direct_completion_context = slot->direct_completion ? request->metadata0 : 0;

    rc = bridge_queue_pair_validate_request(bridge, request, &binding);
    if (rc != 0) {
        if (rc == -EAGAIN) {
            bridge_queue_pair_debug_inc(&bridge->transport_submit_eagain_count);
        }
        if (immediate_mode) {
            completion_target->user_tag = request->user_tag;
            completion_target->status_code = rc;
            completion_target->nvme_status = 0;
            completion_target->flags = BAM_NVMF_CPL_F_DONE | BAM_NVMF_CPL_F_BUFFER_ERROR;
            completion_target->bytes_done = 0;
            completion_target->result_dw0 = 0;
            bridge_queue_pair_set_immediate_completion_route(slot, completion_target);
            bridge_queue_pair_release_slot(bridge, slot);
            return rc;
        }

        bridge_queue_pair_mark_error(slot, rc, BAM_NVMF_CPL_F_BUFFER_ERROR);
        return 0;
    }

    slot->bounce = binding.bounce;
    slot->spdk_buffer_ptr = binding.spdk_buffer;
    slot->gpu_buffer_ptr = binding.gpu_buffer_ptr;
    slot->copy_gpu_to_bounce_before_submit = binding.copy_gpu_to_bounce_before_submit;
    slot->copy_bounce_to_gpu_on_completion = binding.copy_bounce_to_gpu_on_completion;

    if (bridge->cooperative_gpu_copy && slot->bounce != NULL) {
        slot->cooperative_gpu_copy = true;
        slot->deferred_request = *request;
        if (slot->copy_gpu_to_bounce_before_submit) {
            slot->copy_gpu_to_bounce_before_submit = false;
            slot->cooperative_waiting_gpu = true;
            bridge_queue_pair_fill_bounce_ready(slot,
                                                BAM_NVMF_CPL_F_BOUNCE_WRITE_READY);
            return 0;
        }
        /* READ is submitted now; the mapped address is published after NVMe. */
        slot->copy_bounce_to_gpu_on_completion = false;
    }

    if (binding.use_direct_submit) {
        rc = bridge->direct_ops.submit(bridge->direct_ops.ctx,
                                       bridge->ns,
                                       bridge->qpair,
                                       &bridge->ns_info,
                                       request,
                                       &binding.direct_region,
                                       &slot->completion);
        if (rc != 0) {
            if (immediate_mode) {
                completion_target->user_tag = request->user_tag;
                completion_target->status_code = rc;
                completion_target->nvme_status = 0;
                completion_target->flags = BAM_NVMF_CPL_F_DONE | BAM_NVMF_CPL_F_TRANSPORT_ERROR;
                completion_target->bytes_done = 0;
                completion_target->result_dw0 = 0;
                bridge_queue_pair_set_immediate_completion_route(slot, completion_target);
                bridge_queue_pair_release_slot(bridge, slot);
                return rc;
            }

            bridge_queue_pair_mark_error(slot, rc, BAM_NVMF_CPL_F_TRANSPORT_ERROR);
            return 0;
        }

        slot->submitted_to_qpair = true;
        return 0;
    }

    if (slot->copy_gpu_to_bounce_before_submit) {
        slot->deferred_request = *request;
        return 0;
    } else {
        rc = bridge_queue_pair_submit_bounce_request(bridge, slot, request);
    }

    if (rc != 0) {
        if (immediate_mode) {
            completion_target->user_tag = request->user_tag;
            completion_target->status_code = rc;
            completion_target->nvme_status = 0;
            completion_target->flags = BAM_NVMF_CPL_F_DONE | BAM_NVMF_CPL_F_TRANSPORT_ERROR;
            completion_target->bytes_done = 0;
            completion_target->result_dw0 = 0;
            bridge_queue_pair_set_immediate_completion_route(slot, completion_target);
            bridge_queue_pair_release_slot(bridge, slot);
            return rc;
        }

        bridge_queue_pair_mark_error(slot, rc, BAM_NVMF_CPL_F_TRANSPORT_ERROR);
        return 0;
    }

    slot->submitted_to_qpair = true;
    return 0;
}

static int
bridge_queue_pair_allocate_bounce_buffers(BridgeQueuePair *bridge, const BridgeQueuePairOpts *opts)
{
    uint32_t i;
    uint32_t cleanup_index;
    int rc;

    if (opts == NULL || opts->bounce_buffer_count == 0) {
        return 0;
    }

    if (opts->bounce_buffer_bytes == 0) {
        return -EINVAL;
    }
    if ((opts->bounce_ops.register_host_buffer == NULL) !=
        (opts->bounce_ops.unregister_host_buffer == NULL)) {
        return -EINVAL;
    }

    bridge->bounce_buffers = calloc(opts->bounce_buffer_count, sizeof(*bridge->bounce_buffers));
    if (bridge->bounce_buffers == NULL) {
        return -ENOMEM;
    }

    for (i = 0; i < opts->bounce_buffer_count; ++i) {
        bridge->bounce_buffers[i].host_addr = spdk_dma_zmalloc(opts->bounce_buffer_bytes, 0x1000, NULL);
        if (bridge->bounce_buffers[i].host_addr == NULL) {
            rc = -ENOMEM;
            goto error;
        }
        bridge->bounce_buffers[i].bytes = opts->bounce_buffer_bytes;

        if (opts->bounce_ops.register_host_buffer != NULL) {
            rc = opts->bounce_ops.register_host_buffer(opts->bounce_ops.ctx,
                                                       bridge->bounce_buffers[i].host_addr,
                                                       opts->bounce_buffer_bytes);
            if (rc != 0) {
                goto error;
            }
            bridge->bounce_buffers[i].host_registered = true;
        }
        if (opts->cooperative_gpu_copy) {
            if (opts->bounce_ops.get_device_pointer == NULL) {
                rc = -ENOTSUP;
                goto error;
            }
            rc = opts->bounce_ops.get_device_pointer(opts->bounce_ops.ctx,
                                                      bridge->bounce_buffers[i].host_addr,
                                                      &bridge->bounce_buffers[i].device_addr);
            if (rc != 0 || bridge->bounce_buffers[i].device_addr == 0) {
                rc = rc != 0 ? rc : -EFAULT;
                goto error;
            }
        }
    }

    bridge->bounce_buffer_count = opts->bounce_buffer_count;
    bridge->bounce_buffer_bytes = opts->bounce_buffer_bytes;
    bridge->bounce_ops = opts->bounce_ops;
    bridge->direct_ops = opts->direct_ops;
    bridge->cooperative_gpu_copy = opts->cooperative_gpu_copy != 0;
    return 0;

error:
    for (cleanup_index = 0; cleanup_index <= i; ++cleanup_index) {
        struct bridge_bounce_buffer *bounce = &bridge->bounce_buffers[cleanup_index];

        if (bounce->host_registered && opts->bounce_ops.unregister_host_buffer != NULL) {
            opts->bounce_ops.unregister_host_buffer(opts->bounce_ops.ctx, bounce->host_addr);
            bounce->host_registered = false;
        }
        if (bounce->host_addr != NULL) {
            spdk_dma_free(bounce->host_addr);
            bounce->host_addr = NULL;
        }
    }
    free(bridge->bounce_buffers);
    bridge->bounce_buffers = NULL;
    return rc;
}

static void
bridge_queue_pair_free_bounce_buffers(BridgeQueuePair *bridge)
{
    uint32_t i;

    if (bridge == NULL || bridge->bounce_buffers == NULL) {
        return;
    }

    for (i = 0; i < bridge->bounce_buffer_count; ++i) {
        struct bridge_bounce_buffer *bounce = &bridge->bounce_buffers[i];

        if (bounce->host_registered && bridge->bounce_ops.unregister_host_buffer != NULL) {
            bridge->bounce_ops.unregister_host_buffer(bridge->bounce_ops.ctx, bounce->host_addr);
            bounce->host_registered = false;
        }
        if (bounce->host_addr != NULL) {
            spdk_dma_free(bounce->host_addr);
            bounce->host_addr = NULL;
        }
    }
    free(bridge->bounce_buffers);
    bridge->bounce_buffers = NULL;
    bridge->bounce_buffer_count = 0;
}

static int
bridge_queue_pair_allocate_copy_handles(BridgeQueuePair *bridge)
{
    uint32_t i;
    int rc;

    if (bridge->bounce_buffer_count == 0 || bridge->cooperative_gpu_copy) {
        return 0;
    }
    if (bridge->bounce_ops.create_copy_handle == NULL ||
        bridge->bounce_ops.destroy_copy_handle == NULL ||
        bridge->bounce_ops.enqueue_device_to_host == NULL ||
        bridge->bounce_ops.enqueue_host_to_device == NULL ||
        bridge->bounce_ops.query_copy == NULL) {
        return -EINVAL;
    }

    for (i = 0; i < bridge->slot_count; ++i) {
        rc = bridge->bounce_ops.create_copy_handle(bridge->bounce_ops.ctx,
                                                   &bridge->slots[i].copy_handle);
        if (rc != 0) {
            while (i > 0) {
                --i;
                bridge->bounce_ops.destroy_copy_handle(bridge->bounce_ops.ctx,
                                                       bridge->slots[i].copy_handle);
                bridge->slots[i].copy_handle = NULL;
            }
            return rc;
        }
    }
    return 0;
}

static void
bridge_queue_pair_free_copy_handles(BridgeQueuePair *bridge)
{
    uint32_t i;

    if (bridge == NULL || bridge->slots == NULL ||
        bridge->bounce_ops.destroy_copy_handle == NULL) {
        return;
    }
    for (i = 0; i < bridge->slot_count; ++i) {
        if (bridge->slots[i].copy_handle != NULL) {
            bridge->bounce_ops.destroy_copy_handle(bridge->bounce_ops.ctx,
                                                   bridge->slots[i].copy_handle);
            bridge->slots[i].copy_handle = NULL;
        }
    }
}

int
bridge_queue_pair_create(BridgeQueuePair **bridge,
                         SpdkInitiatorContext *initiator,
                         BufferRegistry *buffers,
                         const BridgeQueuePairOpts *opts)
{
    BridgeQueuePair *new_bridge;
    uint32_t slot_count;
    uint32_t remote_queue_depth;
    uint32_t remote_queue_requests;
    int rc;

    if (bridge == NULL || initiator == NULL || buffers == NULL) {
        return -EINVAL;
    }

    new_bridge = calloc(1, sizeof(*new_bridge));
    if (new_bridge == NULL) {
        return -ENOMEM;
    }

    rc = spdk_initiator_context_get_namespace_info(initiator, &new_bridge->ns_info);
    if (rc != 0) {
        free(new_bridge);
        return rc;
    }

    new_bridge->initiator = initiator;
    new_bridge->buffers = buffers;
    new_bridge->ns = spdk_initiator_context_get_ns(initiator);
    new_bridge->fixed_nsid = opts != NULL ? opts->fixed_nsid : 0;
    new_bridge->worker_id = (opts != NULL) ? opts->worker_id : 0;
    if (opts != NULL) {
        new_bridge->bounce_ops = opts->bounce_ops;
        new_bridge->direct_ops = opts->direct_ops;
    }
    slot_count = (opts != NULL && opts->max_outstanding != 0) ? opts->max_outstanding : 64;
    remote_queue_depth =
        (opts != NULL && opts->remote_queue_depth != 0) ? opts->remote_queue_depth : 256;
    remote_queue_requests =
        (opts != NULL && opts->remote_queue_requests != 0) ? opts->remote_queue_requests : 512;
    if (remote_queue_requests < remote_queue_depth || slot_count > remote_queue_depth) {
        free(new_bridge);
        return -EINVAL;
    }

    new_bridge->slots = calloc(slot_count, sizeof(*new_bridge->slots));
    if (new_bridge->slots == NULL) {
        free(new_bridge);
        return -ENOMEM;
    }

    new_bridge->slot_count = slot_count;
    if (opts != NULL && opts->bounce_copy_timeout_ms != 0) {
        new_bridge->bounce_copy_timeout_ticks =
            (spdk_get_ticks_hz() * opts->bounce_copy_timeout_ms) / 1000;
    }
    rc = bridge_queue_pair_allocate_bounce_buffers(new_bridge, opts);
    if (rc != 0) {
        free(new_bridge->slots);
        free(new_bridge);
        return rc;
    }

    rc = bridge_queue_pair_allocate_copy_handles(new_bridge);
    if (rc != 0) {
        bridge_queue_pair_free_bounce_buffers(new_bridge);
        free(new_bridge->slots);
        free(new_bridge);
        return rc;
    }

    rc = spdk_initiator_context_alloc_io_qpair(initiator,
                                               remote_queue_depth,
                                               remote_queue_requests,
                                               &new_bridge->qpair);
    if (rc != 0) {
        bridge_queue_pair_free_copy_handles(new_bridge);
        bridge_queue_pair_free_bounce_buffers(new_bridge);
        free(new_bridge->slots);
        free(new_bridge);
        return rc;
    }

    *bridge = new_bridge;
    new_bridge->service_loop_count = 0;
    return 0;
}

void
bridge_queue_pair_destroy(BridgeQueuePair *bridge)
{
    if (bridge == NULL) {
        return;
    }

    spdk_initiator_context_free_io_qpair(&bridge->qpair);
    bridge_queue_pair_free_copy_handles(bridge);
    bridge_queue_pair_free_bounce_buffers(bridge);
    free(bridge->slots);
    free(bridge);
}

int
bridge_queue_pair_submit(BridgeQueuePair *bridge,
                         const GpuIoDesc *request,
                         GpuCompletionDesc *completion)
{
    struct bridge_request_slot *slot;

    if (bridge == NULL || request == NULL || completion == NULL) {
        return -EINVAL;
    }

    memset(completion, 0, sizeof(*completion));
    completion->user_tag = request->user_tag;

    slot = bridge_queue_pair_alloc_slot(bridge);
    if (slot == NULL) {
        bridge_queue_pair_debug_inc(&bridge->slot_alloc_eagain_count);
        return -EAGAIN;
    }

    return bridge_queue_pair_start_request(bridge, slot, request, completion, true);
}

int
bridge_queue_pair_attach_rings(BridgeQueuePair *bridge,
                               const GpuRingView *request_ring,
                               const GpuRingView *completion_ring)
{
    if (bridge == NULL || request_ring == NULL || completion_ring == NULL) {
        return -EINVAL;
    }

    if (request_ring->descs == NULL || request_ring->state == NULL ||
        completion_ring->descs == NULL || completion_ring->state == NULL) {
        return -EINVAL;
    }

    if (request_ring->desc_size != sizeof(GpuIoDesc) ||
        completion_ring->desc_size != sizeof(GpuCompletionDesc)) {
        return -EINVAL;
    }
    if ((request_ring->flags & BAM_GPU_RING_F_MPSC_SEQUENCE) != 0 &&
        request_ring->slot_sequences == NULL) {
        return -EINVAL;
    }

    bridge->request_ring = request_ring;
    bridge->completion_ring = completion_ring;
    return 0;
}

int
bridge_queue_pair_attach_bounce_ack_ring(BridgeQueuePair *bridge,
                                         const GpuRingView *ack_ring)
{
    if (bridge == NULL || ack_ring == NULL || ack_ring->descs == NULL ||
        ack_ring->state == NULL || ack_ring->desc_size != sizeof(GpuIoDesc)) {
        return -EINVAL;
    }
    bridge->bounce_ack_ring = ack_ring;
    return 0;
}

int
bridge_queue_pair_poll_submit(BridgeQueuePair *bridge, uint32_t budget, uint32_t *submitted)
{
    GpuIoDesc request = {};
    uint32_t submit_count = 0;
    int rc;

    if (bridge == NULL) {
        return -EINVAL;
    }

    if (submitted != NULL) {
        *submitted = 0;
    }

    if (bridge->request_ring == NULL || bridge->completion_ring == NULL) {
        return -ENOTSUP;
    }

    while (!bridge_queue_pair_budget_reached(submit_count, budget)) {
        struct bridge_request_slot *slot;

        slot = bridge_queue_pair_alloc_slot(bridge);
        if (slot == NULL) {
            bridge_queue_pair_debug_inc(&bridge->slot_alloc_eagain_count);
            break;
        }

        rc = gpu_request_ring_pop(bridge->request_ring, &request);
        if (rc == -EAGAIN) {
            bridge_queue_pair_debug_inc(&bridge->request_ring_empty_count);
            bridge_queue_pair_release_slot(bridge, slot);
            break;
        }
        if (rc != 0) {
            bridge_queue_pair_release_slot(bridge, slot);
            return rc;
        }

        slot->completion_out = &slot->completion_value;
        rc = bridge_queue_pair_start_request(bridge, slot, &request, &slot->completion_value, false);
        if (rc != 0) {
            return rc;
        }

        submit_count++;
    }

    if (submitted != NULL) {
        *submitted = submit_count;
    }

    return 0;
}

int
bridge_queue_pair_poll_complete(BridgeQueuePair *bridge, uint32_t budget, uint32_t *completed)
{
    uint32_t i;
    uint32_t completed_count = 0;
    int rc;

    if (bridge == NULL) {
        return -EINVAL;
    }

    if (completed != NULL) {
        *completed = 0;
    }

    /*
     * All bridges created from an initiator share the same controller and
     * admin qpair.  Give that qpair a single polling owner: allowing every
     * worker to enter the admin path can leave one worker holding ctrlr_lock
     * in the RDMA CM event path while all of the others block on that lock.
     * I/O qpairs remain private to their respective workers.
     */
    if (bridge->worker_id == 0 &&
        (bridge->service_loop_count & 0x3FF) == 0) {
        rc = spdk_initiator_context_process_admin(bridge->initiator);
        if (rc < 0) {
            return rc;
        }
    }

    rc = spdk_initiator_context_process_io(bridge->qpair);
    if (rc < 0) {
        return rc;
    }

    for (i = 0; i < bridge->slot_count; ++i) {
        struct bridge_request_slot *slot = &bridge->slots[i];

        if (!slot->in_use) {
            continue;
        }

        if (slot->cooperative_waiting_gpu && !slot->cooperative_phase_ready &&
            bridge_queue_pair_bounce_copy_timed_out(bridge, slot)) {
            fprintf(stderr,
                    "cooperative bounce GPU ack timeout worker=%u slot=%u tag=%llu bytes=%u\n",
                    bridge->worker_id, i, (unsigned long long)slot->user_tag,
                    slot->bytes_requested);
            return -ETIMEDOUT;
        }

        if (slot->copy_gpu_to_bounce_before_submit) {
            if (!slot->bounce_copy_pending) {
                rc = bridge->bounce_ops.enqueue_device_to_host(bridge->bounce_ops.ctx,
                                                               slot->copy_handle,
                                                               slot->bounce->host_addr,
                                                               slot->gpu_buffer_ptr,
                                                               slot->bytes_requested);
                if (rc != 0) {
                    bridge_queue_pair_fill_completion(slot,
                                                      rc,
                                                      BAM_NVMF_CPL_F_DONE |
                                                          BAM_NVMF_CPL_F_BUFFER_ERROR);
                    slot->ready_to_publish = true;
                    goto publish_if_ready;
                }
                slot->bounce_copy_pending = true;
                slot->bounce_copy_started_ticks = spdk_get_ticks();
            }

            rc = bridge->bounce_ops.query_copy(bridge->bounce_ops.ctx, slot->copy_handle);
            if (rc == -EAGAIN) {
                if (bridge_queue_pair_bounce_copy_timed_out(bridge, slot)) {
                    fprintf(stderr,
                            "bounce D2H timeout worker=%u slot=%u tag=%llu bytes=%u\n",
                            bridge->worker_id,
                            i,
                            (unsigned long long)slot->user_tag,
                            slot->bytes_requested);
                    return -ETIMEDOUT;
                }
                continue;
            }

            slot->bounce_copy_pending = false;
            if (rc != 0) {
                bridge_queue_pair_fill_completion(slot,
                                                  rc,
                                                  BAM_NVMF_CPL_F_DONE |
                                                      BAM_NVMF_CPL_F_BUFFER_ERROR);
                slot->ready_to_publish = true;
            } else {
                slot->copy_gpu_to_bounce_before_submit = false;
                rc = bridge_queue_pair_submit_bounce_request(bridge,
                                                             slot,
                                                             &slot->deferred_request);
                if (rc != 0) {
                    bridge_queue_pair_fill_completion(slot,
                                                      rc,
                                                      BAM_NVMF_CPL_F_DONE |
                                                          BAM_NVMF_CPL_F_TRANSPORT_ERROR);
                    slot->ready_to_publish = true;
                }
            }
        }

        if (slot->cooperative_gpu_copy && slot->submitted_to_qpair &&
            slot->completion.done && !slot->ready_to_publish &&
            !slot->cooperative_waiting_gpu) {
            if (slot->completion.status != 0) {
                bridge_queue_pair_fill_completion(slot, slot->completion.status,
                                                  BAM_NVMF_CPL_F_DONE);
                slot->ready_to_publish = true;
            } else if (slot->deferred_request.opcode == BAM_NVMF_OP_READ) {
                slot->submitted_to_qpair = false;
                slot->cooperative_waiting_gpu = true;
                bridge_queue_pair_fill_bounce_ready(slot,
                                                    BAM_NVMF_CPL_F_BOUNCE_READ_READY);
            } else {
                bridge_queue_pair_fill_completion(slot, 0, BAM_NVMF_CPL_F_DONE);
                slot->ready_to_publish = true;
            }
        }

        if (!slot->cooperative_gpu_copy && slot->submitted_to_qpair &&
            slot->completion.done && !slot->ready_to_publish) {
            if (slot->completion.status == 0 && slot->copy_bounce_to_gpu_on_completion) {
                if (slot->bounce == NULL || slot->gpu_buffer_ptr == NULL) {
                    bridge_queue_pair_fill_completion(slot,
                                                      -EIO,
                                                      BAM_NVMF_CPL_F_DONE | BAM_NVMF_CPL_F_BUFFER_ERROR);
                    slot->ready_to_publish = true;
                    continue;
                }

                if (!slot->bounce_copy_pending) {
                    rc = bridge->bounce_ops.enqueue_host_to_device(bridge->bounce_ops.ctx,
                                                                  slot->copy_handle,
                                                                  slot->gpu_buffer_ptr,
                                                                  slot->bounce->host_addr,
                                                                  slot->bytes_requested);
                    if (rc != 0) {
                        bridge_queue_pair_fill_completion(slot,
                                                          rc,
                                                          BAM_NVMF_CPL_F_DONE |
                                                              BAM_NVMF_CPL_F_BUFFER_ERROR);
                        slot->ready_to_publish = true;
                        continue;
                    }
                    slot->bounce_copy_pending = true;
                    slot->bounce_copy_started_ticks = spdk_get_ticks();
                }

                rc = bridge->bounce_ops.query_copy(bridge->bounce_ops.ctx,
                                                   slot->copy_handle);
                if (rc == -EAGAIN) {
                    if (bridge_queue_pair_bounce_copy_timed_out(bridge, slot)) {
                        fprintf(stderr,
                                "bounce H2D timeout worker=%u slot=%u tag=%llu bytes=%u\n",
                                bridge->worker_id,
                                i,
                                (unsigned long long)slot->user_tag,
                                slot->bytes_requested);
                        return -ETIMEDOUT;
                    }
                    continue;
                }
                slot->bounce_copy_pending = false;
                if (rc != 0) {
                    bridge_queue_pair_fill_completion(slot,
                                                      rc,
                                                      BAM_NVMF_CPL_F_DONE | BAM_NVMF_CPL_F_BUFFER_ERROR);
                    slot->ready_to_publish = true;
                    continue;
                }
                slot->copy_bounce_to_gpu_on_completion = false;
            }

            bridge_queue_pair_fill_completion(slot, slot->completion.status, BAM_NVMF_CPL_F_DONE);
            slot->ready_to_publish = true;
        }

publish_if_ready:
        if (slot->cooperative_phase_ready) {
            if (slot->completion_out != &slot->completion_value ||
                bridge->completion_ring == NULL) {
                return -ENOTSUP;
            }
            rc = gpu_completion_ring_push(bridge->completion_ring,
                                          &slot->completion_value);
            if (rc == -EAGAIN) {
                bridge_queue_pair_debug_inc(&bridge->completion_ring_full_count);
                break;
            }
            if (rc != 0) {
                return rc;
            }
            slot->cooperative_phase_ready = false;
            slot->bounce_copy_started_ticks = spdk_get_ticks();
            continue;
        }

        if (!slot->ready_to_publish) {
            continue;
        }

        if (slot->completion_out == &slot->completion_value && bridge->completion_ring != NULL) {
            rc = gpu_completion_ring_push(bridge->completion_ring, &slot->completion_value);
            if (rc == -EAGAIN) {
                bridge_queue_pair_debug_inc(&bridge->completion_ring_full_count);
                break;
            }
            if (rc != 0) {
                return rc;
            }
        } else if (slot->completion_out != NULL) {
            *slot->completion_out = slot->completion_value;
        }

        bridge_queue_pair_release_slot(bridge, slot);
        completed_count++;

        if (bridge_queue_pair_budget_reached(completed_count, budget)) {
            break;
        }
    }

    if (completed != NULL) {
        *completed = completed_count;
    }

    return 0;
}

static int
bridge_queue_pair_poll_bounce_acks(BridgeQueuePair *bridge, uint32_t budget,
                                   uint32_t *completed)
{
    GpuIoDesc ack = {};
    uint32_t processed_count = 0;
    uint32_t completed_count = 0;

    if (completed != NULL) {
        *completed = 0;
    }
    if (bridge == NULL || !bridge->cooperative_gpu_copy) {
        return 0;
    }
    if (bridge->bounce_ack_ring == NULL) {
        return -ENOTSUP;
    }

    while (!bridge_queue_pair_budget_reached(processed_count, budget)) {
        struct bridge_request_slot *slot;
        uint32_t slot_index;
        uint32_t generation;
        int rc = gpu_request_ring_pop(bridge->bounce_ack_ring, &ack);

        if (rc == -EAGAIN) {
            break;
        }
        if (rc != 0) {
            return rc;
        }

        slot_index = (uint32_t)(ack.metadata0 & 0xffffffffu);
        generation = (uint32_t)(ack.metadata0 >> 32);
        if (slot_index >= bridge->slot_count) {
            return -EINVAL;
        }
        slot = &bridge->slots[slot_index];
        if (!slot->in_use || slot->generation != generation ||
            slot->bounce_token != ack.metadata0 || slot->user_tag != ack.user_tag ||
            !slot->cooperative_waiting_gpu) {
            return -ESTALE;
        }

        if (ack.opcode == BAM_NVMF_OP_BOUNCE_READ_RELEASE) {
            if (slot->deferred_request.opcode != BAM_NVMF_OP_READ) {
                return -EINVAL;
            }
            slot->cooperative_waiting_gpu = false;
            bridge_queue_pair_release_slot(bridge, slot);
            completed_count++;
        } else if (ack.opcode == BAM_NVMF_OP_BOUNCE_WRITE_COMMIT) {
            if (slot->deferred_request.opcode != BAM_NVMF_OP_WRITE) {
                return -EINVAL;
            }
            atomic_thread_fence(memory_order_seq_cst);
            slot->cooperative_waiting_gpu = false;
            rc = bridge_queue_pair_submit_bounce_request(bridge, slot,
                                                         &slot->deferred_request);
            if (rc != 0) {
                bridge_queue_pair_fill_completion(slot, rc,
                                                  BAM_NVMF_CPL_F_DONE |
                                                      BAM_NVMF_CPL_F_TRANSPORT_ERROR);
                slot->ready_to_publish = true;
            }
        } else {
            return -EINVAL;
        }
        processed_count++;
    }

    if (completed != NULL) {
        *completed = completed_count;
    }
    return 0;
}

int
bridge_queue_pair_service(BridgeQueuePair *bridge,
                          uint32_t submit_budget,
                          uint32_t completion_budget,
                          uint32_t *submitted,
                          uint32_t *completed)
{
    uint32_t submit_count = 0;
    uint32_t complete_count = 0;
    uint32_t second_complete_count = 0;
    uint32_t ack_count = 0;
    int rc;

    bridge->service_loop_count++;

    rc = bridge_queue_pair_poll_bounce_acks(bridge, completion_budget, &ack_count);
    if (rc != 0) {
        return rc;
    }

    rc = bridge_queue_pair_poll_complete(bridge, completion_budget, &complete_count);
    if (rc != 0) {
        return rc;
    }

    rc = bridge_queue_pair_poll_submit(bridge, submit_budget, &submit_count);
    if (rc != 0 && rc != -EAGAIN) {
        return rc;
    }

    rc = bridge_queue_pair_poll_complete(bridge, completion_budget, &second_complete_count);
    if (rc != 0) {
        return rc;
    }

    if (submitted != NULL) {
        *submitted = submit_count;
    }
    if (completed != NULL) {
        *completed = ack_count + complete_count + second_complete_count;
    }

    return 0;
}

uint32_t
bridge_queue_pair_outstanding(const BridgeQueuePair *bridge)
{
    return bridge == NULL ? 0 : bridge->outstanding_count;
}

int
bridge_queue_pair_fail_outstanding(BridgeQueuePair *bridge,
                                   int status_code,
                                   uint32_t *published)
{
    uint32_t published_count = 0;
    uint32_t i;

    if (bridge == NULL || status_code == 0) {
        return -EINVAL;
    }

    if (published != NULL) {
        *published = 0;
    }

    for (i = 0; i < bridge->slot_count; ++i) {
        struct bridge_request_slot *slot = &bridge->slots[i];
        int rc;

        if (!slot->in_use || slot->failure_published) {
            continue;
        }

        bridge_queue_pair_fill_completion(slot,
                                          status_code,
                                          BAM_NVMF_CPL_F_DONE |
                                              BAM_NVMF_CPL_F_TRANSPORT_ERROR);

        if (slot->completion_out == &slot->completion_value &&
            bridge->completion_ring != NULL) {
            rc = gpu_completion_ring_push(bridge->completion_ring,
                                          &slot->completion_value);
            if (rc != 0) {
                if (rc == -EAGAIN) {
                    bridge_queue_pair_debug_inc(&bridge->completion_ring_full_count);
                }
                if (published != NULL) {
                    *published = published_count;
                }
                return rc;
            }
        } else if (slot->completion_out != NULL) {
            *slot->completion_out = slot->completion_value;
        }

        /*
         * Keep transport-owned slots and bounce buffers alive until qpair
         * teardown.  A disconnect callback may still reference the slot.
         */
        slot->failure_published = true;
        published_count++;
    }

    if (published != NULL) {
        *published = published_count;
    }
    return 0;
}

int
bridge_queue_pair_snapshot_state(const BridgeQueuePair *bridge,
                                 BridgeQueuePairState *state)
{
    if (bridge == NULL || state == NULL) {
        return -EINVAL;
    }

    memset(state, 0, sizeof(*state));
    state->outstanding_count = bridge->outstanding_count;
    if (bridge->qpair != NULL) {
        state->qpair_outstanding_count =
            spdk_nvme_qpair_get_num_outstanding_reqs(bridge->qpair);
        state->qpair_id = spdk_nvme_qpair_get_id(bridge->qpair);
        state->qpair_connected = spdk_nvme_qpair_is_connected(bridge->qpair) ? 1 : 0;
        state->qpair_failure_reason =
            (int32_t)spdk_nvme_qpair_get_failure_reason(bridge->qpair);
    }
    return 0;
}

int
bridge_queue_pair_snapshot_debug_counters(const BridgeQueuePair *bridge,
                                          BridgeQueuePairDebugCounters *counters)
{
    if (bridge == NULL || counters == NULL) {
        return -EINVAL;
    }

    memset(counters, 0, sizeof(*counters));
    counters->slot_alloc_eagain_count =
        atomic_load_explicit(&bridge->slot_alloc_eagain_count, memory_order_relaxed);
    counters->request_ring_empty_count =
        atomic_load_explicit(&bridge->request_ring_empty_count, memory_order_relaxed);
    counters->bounce_buffer_eagain_count =
        atomic_load_explicit(&bridge->bounce_buffer_eagain_count, memory_order_relaxed);
    counters->transport_submit_eagain_count =
        atomic_load_explicit(&bridge->transport_submit_eagain_count, memory_order_relaxed);
    counters->completion_ring_full_count =
        atomic_load_explicit(&bridge->completion_ring_full_count, memory_order_relaxed);
    return 0;
}

int
bridge_queue_pair_get_capabilities(const BridgeQueuePair *bridge,
                                   BridgeQueuePairCapabilities *caps)
{
    if (bridge == NULL || caps == NULL) {
        return -EINVAL;
    }

    memset(caps, 0, sizeof(*caps));
    caps->flags |= BAM_NVMF_BRIDGE_CAP_GPU_DIRECT_BUFFER_KIND;

    if (bridge->bounce_buffer_count != 0 &&
        bridge->bounce_buffer_bytes != 0 &&
        bridge->bounce_ops.enqueue_device_to_host != NULL &&
        bridge->bounce_ops.enqueue_host_to_device != NULL &&
        bridge->bounce_ops.query_copy != NULL) {
        caps->flags |= BAM_NVMF_BRIDGE_CAP_GPU_BOUNCE_SUBMIT;
    }

    if (bridge->direct_ops.submit != NULL) {
        caps->flags |= BAM_NVMF_BRIDGE_CAP_GPU_DIRECT_SUBMIT;
    }

    return 0;
}
