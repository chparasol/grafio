#include "nvmf_bridge.h"

#include <stdatomic.h>

static int
gpu_ring_init(GpuRingView *ring, void *descs, GpuRingState *state, uint32_t depth, uint32_t desc_size)
{
    if (ring == NULL || descs == NULL || state == NULL || depth < 2 || desc_size == 0) {
        return -EINVAL;
    }

    ring->descs = descs;
    ring->state = state;
    ring->depth = depth;
    ring->desc_size = desc_size;
    ring->slot_sequences = NULL;
    ring->mpsc_producer_pos = NULL;
    ring->flags = BAM_GPU_RING_F_NONE;
    ring->reserved0 = 0;

    state->producer_index = 0;
    state->consumer_index = 0;
    state->depth = depth;
    state->reserved0 = 0;
    state->mpsc_consumer_pos = 0;
    return 0;
}

static uint32_t
gpu_ring_next_index(uint32_t index, uint32_t depth)
{
    return (index + 1) % depth;
}

static int
gpu_ring_push(const GpuRingView *ring, const void *desc)
{
    uint32_t producer_index;
    uint32_t next_index;
    uint8_t *base;

    if (ring == NULL || ring->state == NULL || ring->descs == NULL || desc == NULL) {
        return -EINVAL;
    }

    producer_index = ring->state->producer_index;
    next_index = gpu_ring_next_index(producer_index, ring->depth);
    if (next_index == ring->state->consumer_index) {
        return -EAGAIN;
    }

    base = (uint8_t *)ring->descs;
    memcpy(base + ((size_t)producer_index * ring->desc_size), desc, ring->desc_size);
    atomic_thread_fence(memory_order_seq_cst);
    ring->state->producer_index = next_index;
    atomic_thread_fence(memory_order_seq_cst);
    return 0;
}

static int
gpu_ring_pop(const GpuRingView *ring, void *desc)
{
    uint32_t consumer_index;
    uint8_t *base;

    if (ring == NULL || ring->state == NULL || ring->descs == NULL || desc == NULL) {
        return -EINVAL;
    }

    consumer_index = ring->state->consumer_index;
    if (consumer_index == ring->state->producer_index) {
        return -EAGAIN;
    }

    base = (uint8_t *)ring->descs;
    atomic_thread_fence(memory_order_seq_cst);
    memcpy(desc, base + ((size_t)consumer_index * ring->desc_size), ring->desc_size);
    ring->state->consumer_index = gpu_ring_next_index(consumer_index, ring->depth);
    atomic_thread_fence(memory_order_seq_cst);
    return 0;
}

static int
gpu_ring_pop_mpsc(const GpuRingView *ring, void *desc)
{
    uint64_t consumer_pos;
    uint64_t sequence;
    uint32_t slot;
    uint8_t *base;

    if (ring == NULL || ring->state == NULL || ring->descs == NULL ||
        ring->slot_sequences == NULL || desc == NULL || ring->depth < 2) {
        return -EINVAL;
    }

    consumer_pos = ring->state->mpsc_consumer_pos;
    slot = (uint32_t)(consumer_pos % ring->depth);
    sequence = __atomic_load_n(&ring->slot_sequences[slot], __ATOMIC_ACQUIRE);
    if ((int64_t)(sequence - (consumer_pos + 1)) != 0) {
        return -EAGAIN;
    }

    base = (uint8_t *)ring->descs;
    memcpy(desc, base + ((size_t)slot * ring->desc_size), ring->desc_size);

    /* The descriptor has been copied into CPU-local storage.  Release the
     * slot for producer position consumer_pos + depth. */
    __atomic_store_n(&ring->slot_sequences[slot],
                     consumer_pos + ring->depth,
                     __ATOMIC_RELEASE);
    ring->state->mpsc_consumer_pos = consumer_pos + 1;
    return 0;
}

uint32_t
gpu_ring_count(const GpuRingView *ring)
{
    uint32_t producer_index;
    uint32_t consumer_index;

    if (ring == NULL || ring->state == NULL) {
        return 0;
    }

    if ((ring->flags & BAM_GPU_RING_F_MPSC_SEQUENCE) != 0) {
        uint64_t consumer_pos;
        uint32_t count = 0;

        if (ring->slot_sequences == NULL) {
            return 0;
        }
        consumer_pos = ring->state->mpsc_consumer_pos;
        while (count < ring->depth) {
            uint64_t pos = consumer_pos + count;
            uint32_t slot = (uint32_t)(pos % ring->depth);
            uint64_t sequence = __atomic_load_n(&ring->slot_sequences[slot],
                                                __ATOMIC_ACQUIRE);
            if ((int64_t)(sequence - (pos + 1)) != 0) {
                break;
            }
            count++;
        }
        return count;
    }

    producer_index = ring->state->producer_index;
    consumer_index = ring->state->consumer_index;
    if (producer_index >= consumer_index) {
        return producer_index - consumer_index;
    }

    return ring->depth - consumer_index + producer_index;
}

uint32_t
gpu_ring_space(const GpuRingView *ring)
{
    if (ring == NULL) {
        return 0;
    }

    if ((ring->flags & BAM_GPU_RING_F_MPSC_SEQUENCE) != 0) {
        return ring->depth - gpu_ring_count(ring);
    }
    return ring->depth - 1 - gpu_ring_count(ring);
}

int
gpu_request_ring_init(GpuRingView *ring, GpuIoDesc *descs, GpuRingState *state, uint32_t depth)
{
    return gpu_ring_init(ring, descs, state, depth, sizeof(GpuIoDesc));
}

int
gpu_request_ring_init_mpsc(GpuRingView *ring,
                           GpuIoDesc *descs,
                           GpuRingState *state,
                           uint64_t *slot_sequences,
                           uint32_t depth)
{
    uint32_t slot;
    int rc;

    if (slot_sequences == NULL) {
        return -EINVAL;
    }

    rc = gpu_ring_init(ring, descs, state, depth, sizeof(GpuIoDesc));
    if (rc != 0) {
        return rc;
    }

    for (slot = 0; slot < depth; ++slot) {
        slot_sequences[slot] = slot;
    }
    ring->slot_sequences = slot_sequences;
    ring->flags = BAM_GPU_RING_F_MPSC_SEQUENCE;
    return 0;
}

int
gpu_completion_ring_init(GpuRingView *ring, GpuCompletionDesc *descs, GpuRingState *state, uint32_t depth)
{
    return gpu_ring_init(ring, descs, state, depth, sizeof(GpuCompletionDesc));
}

int
gpu_request_ring_push(const GpuRingView *ring, const GpuIoDesc *desc)
{
    if (ring != NULL &&
        (ring->flags & BAM_GPU_RING_F_MPSC_SEQUENCE) != 0) {
        /* The MPSC producer position is intentionally device-resident. */
        return -ENOTSUP;
    }
    return gpu_ring_push(ring, desc);
}

int
gpu_request_ring_pop(const GpuRingView *ring, GpuIoDesc *desc)
{
    if (ring != NULL &&
        (ring->flags & BAM_GPU_RING_F_MPSC_SEQUENCE) != 0) {
        return gpu_ring_pop_mpsc(ring, desc);
    }
    return gpu_ring_pop(ring, desc);
}

int
gpu_completion_ring_push(const GpuRingView *ring, const GpuCompletionDesc *desc)
{
    return gpu_ring_push(ring, desc);
}

int
gpu_completion_ring_pop(const GpuRingView *ring, GpuCompletionDesc *desc)
{
    return gpu_ring_pop(ring, desc);
}
