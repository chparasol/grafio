#ifndef BAM_GPU_IORING_H
#define BAM_GPU_IORING_H

#include <errno.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum bam_nvmf_opcode {
    BAM_NVMF_OP_INVALID = 0,
    BAM_NVMF_OP_READ = 1,
    BAM_NVMF_OP_WRITE = 2,
    BAM_NVMF_OP_FLUSH = 3,
    BAM_NVMF_OP_ADMIN_RAW = 4,
    BAM_NVMF_OP_IO_RAW = 5,
    /* Cooperative cache-bounce control messages (GPU -> CPU ack ring only). */
    BAM_NVMF_OP_BOUNCE_READ_RELEASE = 6,
    BAM_NVMF_OP_BOUNCE_WRITE_COMMIT = 7
};

enum bam_nvmf_desc_flags {
    BAM_NVMF_DESC_F_NONE = 0,
    BAM_NVMF_DESC_F_FUA = 1u << 0,
    BAM_NVMF_DESC_F_LIMITED_RETRY = 1u << 1,
    BAM_NVMF_DESC_F_USE_HOST_BUFFER = 1u << 2,
    BAM_NVMF_DESC_F_USE_GPU_BUFFER = 1u << 3,
    BAM_NVMF_DESC_F_BYPASS_CACHE = 1u << 4,
    /* metadata0 contains a GPU-owned direct completion context index. */
    BAM_NVMF_DESC_F_DIRECT_COMPLETION = 1u << 5
};

enum bam_nvmf_completion_flags {
    BAM_NVMF_CPL_F_NONE = 0,
    BAM_NVMF_CPL_F_DONE = 1u << 0,
    BAM_NVMF_CPL_F_NVME_ERROR = 1u << 1,
    BAM_NVMF_CPL_F_TRANSPORT_ERROR = 1u << 2,
    BAM_NVMF_CPL_F_BUFFER_ERROR = 1u << 3,
    /* Intermediate completion: mapped bounce memory is ready for the GPU. */
    BAM_NVMF_CPL_F_BOUNCE_READ_READY = 1u << 4,
    BAM_NVMF_CPL_F_BOUNCE_WRITE_READY = 1u << 5,
    /* reserved0 contains the direct completion context index. */
    BAM_NVMF_CPL_F_DIRECT_COMPLETION = 1u << 6
};

enum bam_nvmf_remote_queue_state {
    BAM_NVMF_REMOTE_QUEUE_STOPPED = 0,
    BAM_NVMF_REMOTE_QUEUE_RUNNING = 1,
    BAM_NVMF_REMOTE_QUEUE_DRAINING = 2,
    BAM_NVMF_REMOTE_QUEUE_FAILED = 3
};

enum bam_nvmf_buffer_kind {
    BAM_NVMF_BUFFER_HOST_DMA = 0,
    BAM_NVMF_BUFFER_GPU_BOUNCE = 1,
    BAM_NVMF_BUFFER_GPU_DIRECT = 2
};

enum bam_gpu_bounce_job_state {
    BAM_GPU_BOUNCE_JOB_FREE = 0,
    BAM_GPU_BOUNCE_JOB_FILLING = 1,
    BAM_GPU_BOUNCE_JOB_READY = 2,
    BAM_GPU_BOUNCE_JOB_COPYING = 3,
    BAM_GPU_BOUNCE_JOB_DONE = 4
};

/* Device-resident mailbox consumed by cooperative copy warps in the workload
 * kernel.  Keeping this in device memory avoids polling mapped host memory for
 * every word of a page. */
typedef struct GpuBounceCopyJob {
    uint64_t src_addr;
    uint64_t dst_addr;
    uint64_t user_tag;
    uint32_t bytes;
    uint32_t state;
} GpuBounceCopyJob;

typedef struct GpuIoDesc {
    uint8_t opcode;
    uint8_t flags;
    uint16_t reserved0;
    uint32_t nsid;
    uint64_t slba;
    uint32_t nlb;
    uint32_t buffer_id;
    uint64_t buffer_offset;
    uint64_t byte_size;
    uint64_t user_tag;
    uint32_t queue_hint;
    uint32_t raw_cdw0;
    uint64_t metadata0;
} GpuIoDesc;

typedef struct GpuCompletionDesc {
    uint64_t user_tag;
    int32_t status_code;
    uint16_t nvme_status;
    uint16_t flags;
    uint32_t bytes_done;
    uint32_t result_dw0;
    uint64_t reserved0;
    uint64_t bounce_device_addr;
    uint64_t bounce_token;
} GpuCompletionDesc;

/* Host-pinned, device-mapped health state for one remote service worker. */
typedef struct GpuRemoteQueueStatus {
    int32_t service_error;
    uint32_t state;
} GpuRemoteQueueStatus;

typedef struct GpuRingState {
    uint32_t producer_index;
    uint32_t consumer_index;
    uint32_t depth;
    uint32_t reserved0;
    /* Monotonic position used only by a sequence-based MPSC consumer. */
    uint64_t mpsc_consumer_pos;
} GpuRingState;

enum bam_gpu_ring_flags {
    BAM_GPU_RING_F_NONE = 0,
    /* Multiple GPU producers, one CPU consumer, per-slot sequence protocol. */
    BAM_GPU_RING_F_MPSC_SEQUENCE = 1u << 0
};

typedef struct GpuRingView {
    void *descs;
    GpuRingState *state;
    uint32_t depth;
    uint32_t desc_size;
    /* MPSC-only metadata.  slot_sequences is mapped host memory; the producer
     * position is device memory because it is touched only by GPU producers. */
    uint64_t *slot_sequences;
    uint64_t *mpsc_producer_pos;
    uint32_t flags;
    uint32_t reserved0;
} GpuRingView;

int gpu_request_ring_init(GpuRingView *ring, GpuIoDesc *descs, GpuRingState *state, uint32_t depth);
int gpu_request_ring_init_mpsc(GpuRingView *ring,
                               GpuIoDesc *descs,
                               GpuRingState *state,
                               uint64_t *slot_sequences,
                               uint32_t depth);
int gpu_completion_ring_init(GpuRingView *ring, GpuCompletionDesc *descs, GpuRingState *state, uint32_t depth);
int gpu_request_ring_push(const GpuRingView *ring, const GpuIoDesc *desc);
int gpu_request_ring_pop(const GpuRingView *ring, GpuIoDesc *desc);
int gpu_completion_ring_push(const GpuRingView *ring, const GpuCompletionDesc *desc);
int gpu_completion_ring_pop(const GpuRingView *ring, GpuCompletionDesc *desc);
uint32_t gpu_ring_count(const GpuRingView *ring);
uint32_t gpu_ring_space(const GpuRingView *ring);

#ifdef __cplusplus
}
#endif

#if defined(__CUDACC__)
static __device__ __forceinline__ void
gpu_ring_relax_device(void)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(64);
#endif
}

static __device__ __forceinline__ void
gpu_ring_copy_to_device(volatile uint8_t *dst, const void *src, uint32_t size)
{
    const uint8_t *src_bytes = (const uint8_t *)src;
    uint32_t i;

    for (i = 0; i < size; ++i) {
        dst[i] = src_bytes[i];
    }
}

static __device__ __forceinline__ void
gpu_ring_copy_from_device(void *dst, const volatile uint8_t *src, uint32_t size)
{
    uint8_t *dst_bytes = (uint8_t *)dst;
    uint32_t i;

    for (i = 0; i < size; ++i) {
        dst_bytes[i] = src[i];
    }
}

static __device__ __forceinline__ int
gpu_ring_push_device(const GpuRingView *ring, const void *desc)
{
    volatile GpuRingState *state = (volatile GpuRingState *)ring->state;

    for (;;) {
        uint32_t producer_index = state->producer_index;
        uint32_t consumer_index = state->consumer_index;
        uint32_t next_index = (producer_index + 1) % ring->depth;
        volatile uint8_t *base;

        if (next_index == consumer_index) {
            gpu_ring_relax_device();
            continue;
        }

        base = (volatile uint8_t *)ring->descs;
        gpu_ring_copy_to_device(base + ((size_t)producer_index * ring->desc_size), desc, ring->desc_size);
        __threadfence_system();
        ((GpuRingState *)ring->state)->producer_index = next_index;
        __threadfence_system();
        return 0;
    }
}

static __device__ __forceinline__ int
gpu_ring_try_push_device(const GpuRingView *ring, const void *desc)
{
    volatile GpuRingState *state = (volatile GpuRingState *)ring->state;
    uint32_t producer_index = state->producer_index;
    uint32_t consumer_index = state->consumer_index;
    uint32_t next_index = (producer_index + 1) % ring->depth;
    volatile uint8_t *base;

    if (next_index == consumer_index) {
        return -EAGAIN;
    }

    base = (volatile uint8_t *)ring->descs;
    gpu_ring_copy_to_device(base + ((size_t)producer_index * ring->desc_size), desc, ring->desc_size);
    __threadfence_system();
    ((GpuRingState *)ring->state)->producer_index = next_index;
    __threadfence_system();
    return 0;
}

static __device__ __forceinline__ int
gpu_ring_pop_device(const GpuRingView *ring, void *desc)
{
    volatile GpuRingState *state = (volatile GpuRingState *)ring->state;

    for (;;) {
        uint32_t consumer_index = state->consumer_index;
        uint32_t producer_index = state->producer_index;
        const volatile uint8_t *base;

        if (consumer_index == producer_index) {
            gpu_ring_relax_device();
            continue;
        }

        base = (const volatile uint8_t *)ring->descs;
        __threadfence_system();
        gpu_ring_copy_from_device(desc, base + ((size_t)consumer_index * ring->desc_size), ring->desc_size);
        ((GpuRingState *)ring->state)->consumer_index = (consumer_index + 1) % ring->depth;
        __threadfence_system();
        return 0;
    }
}

static __device__ __forceinline__ int
gpu_ring_try_pop_device(const GpuRingView *ring, void *desc)
{
    volatile GpuRingState *state = (volatile GpuRingState *)ring->state;
    uint32_t consumer_index = state->consumer_index;
    uint32_t producer_index = state->producer_index;
    const volatile uint8_t *base;

    if (consumer_index == producer_index) {
        return -EAGAIN;
    }

    base = (const volatile uint8_t *)ring->descs;
    __threadfence_system();
    gpu_ring_copy_from_device(desc, base + ((size_t)consumer_index * ring->desc_size), ring->desc_size);
    ((GpuRingState *)ring->state)->consumer_index = (consumer_index + 1) % ring->depth;
    __threadfence_system();
    return 0;
}

static __device__ __forceinline__ int
gpu_request_ring_try_push_mpsc_device(const GpuRingView *ring,
                                      const GpuIoDesc *desc);

static __device__ __forceinline__ int
gpu_request_ring_push_device(const GpuRingView *ring, const GpuIoDesc *desc)
{
    if ((ring->flags & BAM_GPU_RING_F_MPSC_SEQUENCE) != 0) {
        for (;;) {
            const int rc = gpu_request_ring_try_push_mpsc_device(ring, desc);
            if (rc != -EAGAIN) {
                return rc;
            }
            gpu_ring_relax_device();
        }
    }
    return gpu_ring_push_device(ring, desc);
}

static __device__ __forceinline__ int
gpu_request_ring_try_push_device(const GpuRingView *ring, const GpuIoDesc *desc)
{
    if ((ring->flags & BAM_GPU_RING_F_MPSC_SEQUENCE) != 0) {
        return gpu_request_ring_try_push_mpsc_device(ring, desc);
    }
    return gpu_ring_try_push_device(ring, desc);
}

/* Bounded MPSC enqueue based on a monotonic producer position and one sequence
 * value per slot.  The CAS advances the producer position only after the
 * target slot is known to be free, so a full ring never creates an abandoned
 * ticket that would permanently stop the single consumer. */
static __device__ __forceinline__ int
gpu_request_ring_try_push_mpsc_device(const GpuRingView *ring,
                                      const GpuIoDesc *desc)
{
    unsigned long long *producer_pos;
    volatile uint64_t *slot_sequences;
    unsigned long long pos;

    if (ring == nullptr || desc == nullptr || ring->descs == nullptr ||
        ring->state == nullptr || ring->slot_sequences == nullptr ||
        ring->mpsc_producer_pos == nullptr || ring->depth < 2 ||
        ring->desc_size != sizeof(GpuIoDesc) ||
        (ring->flags & BAM_GPU_RING_F_MPSC_SEQUENCE) == 0) {
        return -EINVAL;
    }

    producer_pos = (unsigned long long *)ring->mpsc_producer_pos;
    slot_sequences = (volatile uint64_t *)ring->slot_sequences;
    pos = atomicAdd(producer_pos, 0ULL);

    for (;;) {
        const uint32_t slot = (uint32_t)(pos % ring->depth);
        const uint64_t sequence = slot_sequences[slot];
        const int64_t difference = (int64_t)(sequence - pos);

        if (difference == 0) {
            const unsigned long long observed =
                atomicCAS(producer_pos, pos, pos + 1ULL);
            if (observed == pos) {
                volatile uint8_t *base = (volatile uint8_t *)ring->descs;
                gpu_ring_copy_to_device(
                    base + ((size_t)slot * ring->desc_size),
                    desc,
                    ring->desc_size);
                /* Publish the descriptor before making this sequence visible
                 * to the host consumer. */
                __threadfence_system();
                slot_sequences[slot] = pos + 1ULL;
                __threadfence_system();
                return 0;
            }
            pos = observed;
            continue;
        }

        if (difference < 0) {
            return -EAGAIN;
        }

        /* Another producer moved ahead while this producer was observing the
         * slot.  Refresh the position and retry without taking a queue lock. */
        pos = atomicAdd(producer_pos, 0ULL);
    }
}

/* The caller serializes producers for this ring.  Lanes in lane_mask provide
 * one descriptor each; the subgroup leader writes the contiguous batch and
 * publishes producer_index once.  Having the leader perform every descriptor
 * store makes its single system fence sufficient to order the whole batch
 * before the producer update. */
static __device__ __forceinline__ int
gpu_request_ring_try_push_warp_batch_device(const GpuRingView *ring,
                                            const GpuIoDesc *desc,
                                            const unsigned int lane_mask)
{
    static_assert(sizeof(GpuIoDesc) % sizeof(uint32_t) == 0,
                  "GpuIoDesc must contain whole 32-bit words");
    constexpr uint32_t words_per_desc =
        sizeof(GpuIoDesc) / sizeof(uint32_t);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t leader = (uint32_t)(__ffs((int)lane_mask) - 1);
    const uint32_t batch_count = (uint32_t)__popc(lane_mask);
    uint32_t producer_index = 0;
    int rc = 0;

    if (lane == leader) {
        volatile GpuRingState *state =
            (volatile GpuRingState *)ring->state;
        if (ring->desc_size != sizeof(GpuIoDesc) || ring->depth < 2) {
            rc = -EINVAL;
        } else {
            const uint32_t consumer_index = state->consumer_index;
            uint32_t used;
            uint32_t space;

            producer_index = state->producer_index;
            used = producer_index >= consumer_index ?
                producer_index - consumer_index :
                ring->depth - consumer_index + producer_index;
            space = ring->depth - used - 1;
            if (batch_count > space) {
                rc = -EAGAIN;
            }
        }
    }

    rc = __shfl_sync(lane_mask, rc, leader);
    producer_index = __shfl_sync(lane_mask, producer_index, leader);
    if (rc != 0) {
        return rc;
    }

    {
        const uint32_t *local_words = (const uint32_t *)desc;
        volatile uint32_t *ring_words = (volatile uint32_t *)ring->descs;
        uint32_t batch_index = 0;

        for (uint32_t source_lane = 0; source_lane < 32; ++source_lane) {
            if ((lane_mask & (1u << source_lane)) == 0) {
                continue;
            }

            const uint32_t ring_index =
                (producer_index + batch_index) % ring->depth;
            for (uint32_t word = 0; word < words_per_desc; ++word) {
                const uint32_t value =
                    __shfl_sync(lane_mask, local_words[word], source_lane);
                if (lane == leader) {
                    ring_words[(size_t)ring_index * words_per_desc + word] = value;
                }
            }
            batch_index++;
        }
    }

    __syncwarp(lane_mask);
    if (lane == leader) {
        __threadfence_system();
        ((GpuRingState *)ring->state)->producer_index =
            (producer_index + batch_count) % ring->depth;
    }
    __syncwarp(lane_mask);
    return 0;
}

static __device__ __forceinline__ int
gpu_completion_ring_pop_device(const GpuRingView *ring, GpuCompletionDesc *desc)
{
    return gpu_ring_pop_device(ring, desc);
}

static __device__ __forceinline__ int
gpu_completion_ring_try_pop_device(const GpuRingView *ring, GpuCompletionDesc *desc)
{
    return gpu_ring_try_pop_device(ring, desc);
}

#endif

#endif
