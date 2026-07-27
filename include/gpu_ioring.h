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
    BAM_NVMF_DESC_F_BYPASS_CACHE = 1u << 4
};

enum bam_nvmf_completion_flags {
    BAM_NVMF_CPL_F_NONE = 0,
    BAM_NVMF_CPL_F_DONE = 1u << 0,
    BAM_NVMF_CPL_F_NVME_ERROR = 1u << 1,
    BAM_NVMF_CPL_F_TRANSPORT_ERROR = 1u << 2,
    BAM_NVMF_CPL_F_BUFFER_ERROR = 1u << 3,
    /* Intermediate completion: mapped bounce memory is ready for the GPU. */
    BAM_NVMF_CPL_F_BOUNCE_READ_READY = 1u << 4,
    BAM_NVMF_CPL_F_BOUNCE_WRITE_READY = 1u << 5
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
} GpuRingState;

typedef struct GpuRingView {
    void *descs;
    GpuRingState *state;
    uint32_t depth;
    uint32_t desc_size;
} GpuRingView;

int gpu_request_ring_init(GpuRingView *ring, GpuIoDesc *descs, GpuRingState *state, uint32_t depth);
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
gpu_request_ring_push_device(const GpuRingView *ring, const GpuIoDesc *desc)
{
    return gpu_ring_push_device(ring, desc);
}

static __device__ __forceinline__ int
gpu_request_ring_try_push_device(const GpuRingView *ring, const GpuIoDesc *desc)
{
    return gpu_ring_try_push_device(ring, desc);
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
