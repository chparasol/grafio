#include <cerrno>
#include <cinttypes>
#include <cstdint>
#include <exception>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unistd.h>

#include <cuda_runtime.h>

#include "nvmf_bridge.h"

#include "spdk/log.h"
#include "spdk/nvme_spec.h"

#define DEFAULT_LBA 0
#define DEFAULT_LBA_COUNT 1
#define DEFAULT_CUDA_DEVICE 0
#define WRITE_BUFFER_ID 1
#define READ_BUFFER_ID 2
#define RAW_READ_BUFFER_ID 3
#define REQUEST_RING_DEPTH 16
#define COMPLETION_RING_DEPTH 16

struct MappedBuffer {
    void *host_ptr;
    void *device_ptr;
    std::shared_ptr<void> owner;
};

static MappedBuffer
create_mapped_host_buffer(size_t size)
{
    void *host_ptr = NULL;
    void *device_ptr = NULL;
    cudaError_t err;
    MappedBuffer mapped = {};

    err = cudaHostAlloc(&host_ptr, size, cudaHostAllocMapped);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Failed to allocate mapped host memory: ") +
                                 cudaGetErrorString(err));
    }

    err = cudaHostGetDevicePointer(&device_ptr, host_ptr, 0);
    if (err != cudaSuccess) {
        cudaFreeHost(host_ptr);
        throw std::runtime_error(std::string("Failed to get mapped device pointer: ") +
                                 cudaGetErrorString(err));
    }

    mapped.host_ptr = host_ptr;
    mapped.device_ptr = device_ptr;
    mapped.owner = std::shared_ptr<void>(host_ptr, [](void *ptr) {
        cudaFreeHost(ptr);
    });
    return mapped;
}

enum gpu_smoke_step_flags {
    GPU_SMOKE_STEP_WRITE = 1u << 0,
    GPU_SMOKE_STEP_FLUSH = 1u << 1,
    GPU_SMOKE_STEP_READ = 1u << 2,
    GPU_SMOKE_STEP_RAW_READ = 1u << 3,
};

struct GpuSmokeStatus {
    int32_t status_code;
    uint32_t step_flags;
    uint32_t completions_seen;
    uint32_t done;
};

struct app_context {
    spdk_nvme_transport_id trid;
    SpdkInitiatorContext *initiator;
    BridgeQueuePair *bridge;
    BufferRegistry *buffers;
    uint32_t nsid;
    uint64_t lba;
    uint32_t lba_count;
    int cuda_device;
    int shm_id;
    int mem_size_mb;
    bool hugepage_single_segments;
    bool trid_specified;
};

static app_context g_app = {
    {},
    NULL,
    NULL,
    NULL,
    0,
    DEFAULT_LBA,
    DEFAULT_LBA_COUNT,
    DEFAULT_CUDA_DEVICE,
    -1,
    0,
    false,
    false,
};

static uint32_t
parse_u32(const char *value, const char *name)
{
    char *end = NULL;
    unsigned long parsed;

    errno = 0;
    parsed = strtoul(value, &end, 0);
    if (errno != 0 || end == value || *end != '\0' || parsed > UINT32_MAX) {
        fprintf(stderr, "Invalid %s: %s\n", name, value);
        exit(EXIT_FAILURE);
    }

    return static_cast<uint32_t>(parsed);
}

static uint64_t
parse_u64(const char *value, const char *name)
{
    char *end = NULL;
    unsigned long long parsed;

    errno = 0;
    parsed = strtoull(value, &end, 0);
    if (errno != 0 || end == value || *end != '\0') {
        fprintf(stderr, "Invalid %s: %s\n", name, value);
        exit(EXIT_FAILURE);
    }

    return static_cast<uint64_t>(parsed);
}

static void
usage(const char *program)
{
    printf("%s -r \"trtype:RDMA adrfam:IPv4 traddr:10.0.0.2 trsvcid:4420 subnqn:nqn...\" [options]\n",
           program);
    printf("options:\n");
    printf("  -r <trid>    NVMe-oF transport ID string\n");
    printf("  -n <nsid>    Namespace ID to use. Default: first active namespace\n");
    printf("  -l <lba>     Starting LBA. Default: %u\n", DEFAULT_LBA);
    printf("  -c <count>   Number of LBAs. Default: %u\n", DEFAULT_LBA_COUNT);
    printf("  -u <gpu>     CUDA device ID. Default: %u\n", DEFAULT_CUDA_DEVICE);
    printf("  -d <MB>      SPDK hugepage memory size in MB\n");
    printf("  -i <id>      SPDK shared memory group ID\n");
    printf("  -g           Use single file descriptor for hugepage segments\n");
    printf("  -L <flag>    Enable SPDK log flag\n");
    printf("  -h           Show this help\n");
}

static int
parse_args(int argc, char **argv)
{
    int op;
    int rc;

    while ((op = getopt(argc, argv, "r:n:l:c:u:d:i:gL:h")) != -1) {
        switch (op) {
        case 'r':
            rc = spdk_nvme_transport_id_parse(&g_app.trid, optarg);
            if (rc != 0) {
                fprintf(stderr, "Failed to parse transport ID: %s\n", optarg);
                return 1;
            }
            g_app.trid_specified = true;
            break;
        case 'n':
            g_app.nsid = parse_u32(optarg, "nsid");
            break;
        case 'l':
            g_app.lba = parse_u64(optarg, "lba");
            break;
        case 'c':
            g_app.lba_count = parse_u32(optarg, "lba_count");
            break;
        case 'u':
            g_app.cuda_device = static_cast<int>(parse_u32(optarg, "cuda_device"));
            break;
        case 'd':
            g_app.mem_size_mb = static_cast<int>(parse_u32(optarg, "mem_size_mb"));
            break;
        case 'i':
            g_app.shm_id = static_cast<int>(parse_u32(optarg, "shm_id"));
            break;
        case 'g':
            g_app.hugepage_single_segments = true;
            break;
        case 'L':
            rc = spdk_log_set_flag(optarg);
            if (rc < 0) {
                fprintf(stderr, "Unknown SPDK log flag: %s\n", optarg);
                return 1;
            }
            break;
        case 'h':
            usage(argv[0]);
            exit(EXIT_SUCCESS);
        default:
            usage(argv[0]);
            return 1;
        }
    }

    if (!g_app.trid_specified) {
        fprintf(stderr, "The -r option is required.\n");
        usage(argv[0]);
        return 1;
    }

    if (g_app.lba_count == 0) {
        fprintf(stderr, "lba_count must be greater than zero.\n");
        return 1;
    }

    return 0;
}

static int
register_buffer(uint32_t buffer_id, void *buffer, uint64_t length)
{
    BufferRegion region = {};

    region.buffer_id = buffer_id;
    region.kind = BAM_NVMF_BUFFER_HOST_DMA;
    region.host_addr = buffer;
    region.device_addr = 0;
    region.ioaddr = 0;
    region.length = length;
    return buffer_registry_register_host_dma(g_app.buffers, &region);
}

static void
cleanup(void)
{
    bridge_queue_pair_destroy(g_app.bridge);
    g_app.bridge = NULL;
    buffer_registry_destroy(g_app.buffers);
    g_app.buffers = NULL;
    spdk_initiator_context_destroy(g_app.initiator);
    g_app.initiator = NULL;
}

static __device__ int
wait_for_completion(const GpuRingView *completion_ring, uint64_t user_tag, GpuCompletionDesc *completion)
{
    int rc;

    for (;;) {
        rc = gpu_completion_ring_pop_device(completion_ring, completion);
        if (rc != 0) {
            return rc;
        }

        if (completion->user_tag != user_tag) {
            return -EIO;
        }

        if (completion->status_code != 0) {
            return completion->status_code;
        }

        if ((completion->flags & BAM_NVMF_CPL_F_DONE) == 0) {
            return -EIO;
        }

        return 0;
    }
}

static void
fill_pattern_host(uint8_t *buf, size_t size)
{
    for (size_t i = 0; i < size; ++i) {
        buf[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xffu);
    }
}

__global__ static void
gpu_ring_smoke_kernel(GpuRingView request_ring,
                      GpuRingView completion_ring,
                      uint32_t nsid,
                      uint64_t lba,
                      uint32_t lba_count,
                      uint64_t byte_size,
                      GpuSmokeStatus *status)
{
    GpuIoDesc request = {};
    GpuCompletionDesc completion = {};
    int rc;

    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    status->status_code = 0;
    status->step_flags = 0;
    status->completions_seen = 0;
    status->done = 0;

    request.opcode = BAM_NVMF_OP_WRITE;
    request.flags = BAM_NVMF_DESC_F_USE_HOST_BUFFER;
    request.nsid = nsid;
    request.slba = lba;
    request.nlb = lba_count;
    request.buffer_id = WRITE_BUFFER_ID;
    request.buffer_offset = 0;
    request.byte_size = byte_size;
    request.user_tag = 1;
    rc = gpu_request_ring_push_device(&request_ring, &request);
    if (rc != 0) {
        status->status_code = rc;
        status->done = 1;
        __threadfence_system();
        return;
    }

    rc = wait_for_completion(&completion_ring, 1, &completion);
    if (rc != 0) {
        status->status_code = rc;
        status->done = 1;
        __threadfence_system();
        return;
    }
    status->step_flags |= GPU_SMOKE_STEP_WRITE;
    status->completions_seen++;

    request = {};
    request.opcode = BAM_NVMF_OP_FLUSH;
    request.nsid = nsid;
    request.user_tag = 2;
    rc = gpu_request_ring_push_device(&request_ring, &request);
    if (rc != 0) {
        status->status_code = rc;
        status->done = 1;
        __threadfence_system();
        return;
    }

    rc = wait_for_completion(&completion_ring, 2, &completion);
    if (rc != 0) {
        status->status_code = rc;
        status->done = 1;
        __threadfence_system();
        return;
    }
    status->step_flags |= GPU_SMOKE_STEP_FLUSH;
    status->completions_seen++;

    request = {};
    request.opcode = BAM_NVMF_OP_READ;
    request.flags = BAM_NVMF_DESC_F_USE_HOST_BUFFER;
    request.nsid = nsid;
    request.slba = lba;
    request.nlb = lba_count;
    request.buffer_id = READ_BUFFER_ID;
    request.buffer_offset = 0;
    request.byte_size = byte_size;
    request.user_tag = 3;
    rc = gpu_request_ring_push_device(&request_ring, &request);
    if (rc != 0) {
        status->status_code = rc;
        status->done = 1;
        __threadfence_system();
        return;
    }

    rc = wait_for_completion(&completion_ring, 3, &completion);
    if (rc != 0) {
        status->status_code = rc;
        status->done = 1;
        __threadfence_system();
        return;
    }
    status->step_flags |= GPU_SMOKE_STEP_READ;
    status->completions_seen++;

    request = {};
    request.opcode = BAM_NVMF_OP_IO_RAW;
    request.flags = BAM_NVMF_DESC_F_USE_HOST_BUFFER;
    request.nsid = nsid;
    request.slba = lba;
    request.nlb = lba_count;
    request.buffer_id = RAW_READ_BUFFER_ID;
    request.buffer_offset = 0;
    request.byte_size = byte_size;
    request.user_tag = 4;
    request.raw_cdw0 = SPDK_NVME_OPC_READ;
    rc = gpu_request_ring_push_device(&request_ring, &request);
    if (rc != 0) {
        status->status_code = rc;
        status->done = 1;
        __threadfence_system();
        return;
    }

    rc = wait_for_completion(&completion_ring, 4, &completion);
    if (rc != 0) {
        status->status_code = rc;
        status->done = 1;
        __threadfence_system();
        return;
    }
    status->step_flags |= GPU_SMOKE_STEP_RAW_READ;
    status->completions_seen++;

    status->done = 1;
    __threadfence_system();
}

int
main(int argc, char **argv)
{
    spdk_initiator_opts initiator_opts = {};
    spdk_initiator_namespace_info ns_info = {};
    const spdk_nvme_ctrlr_data *cdata;
    BridgeQueuePairOpts bridge_opts = {};
    MappedBuffer request_descs = {};
    MappedBuffer completion_descs = {};
    MappedBuffer request_state = {};
    MappedBuffer completion_state = {};
    MappedBuffer status_buf = {};
    void *write_buf = NULL;
    void *read_buf = NULL;
    void *raw_read_buf = NULL;
    GpuIoDesc *host_request_descs;
    GpuCompletionDesc *host_completion_descs;
    GpuRingState *host_request_state;
    GpuRingState *host_completion_state;
    GpuSmokeStatus *host_status;
    volatile GpuSmokeStatus *poll_status;
    GpuRingView host_request_ring = {};
    GpuRingView host_completion_ring = {};
    GpuRingView device_request_ring = {};
    GpuRingView device_completion_ring = {};
    uint64_t byte_size;
    int rc;

    try {
        rc = parse_args(argc, argv);
        if (rc != 0) {
            return rc;
        }

        if (cudaSetDevice(g_app.cuda_device) != cudaSuccess) {
            fprintf(stderr, "Failed to set CUDA device %d.\n", g_app.cuda_device);
            return 1;
        }

        if (cudaFree(0) != cudaSuccess) {
            fprintf(stderr, "Failed to initialize CUDA runtime.\n");
            return 1;
        }

    initiator_opts.name = "spdk_nvmf_gpu_ring_smoke";
    initiator_opts.shm_id = g_app.shm_id;
    initiator_opts.mem_size_mb = g_app.mem_size_mb;
    initiator_opts.hugepage_single_segments = g_app.hugepage_single_segments;

    bridge_opts.worker_id = 0;
    bridge_opts.remote_queue_depth = 256;
    bridge_opts.remote_queue_requests = 512;
    bridge_opts.max_outstanding = 16;
    bridge_opts.submit_batch = 16;
    bridge_opts.completion_batch = 16;
    bridge_opts.bounce_buffer_count = 0;
    bridge_opts.bounce_buffer_bytes = 0;
    bridge_opts.fixed_nsid = 0;
    bridge_opts.flags = 0;

    rc = spdk_initiator_context_create(&g_app.initiator, &initiator_opts);
    if (rc != 0) {
        fprintf(stderr, "Unable to initialize SPDK env.\n");
        return 1;
    }

    printf("Connecting to %s %s %s\n", g_app.trid.trstring, g_app.trid.traddr, g_app.trid.subnqn);
    rc = spdk_initiator_context_connect(g_app.initiator, &g_app.trid);
    if (rc != 0) {
        fprintf(stderr, "spdk_nvme_connect failed.\n");
        cleanup();
        return 1;
    }

    cdata = spdk_initiator_context_get_ctrlr_data(g_app.initiator);
    printf("Connected controller model=%-20.20s serial=%-20.20s\n", cdata->mn, cdata->sn);

    rc = spdk_initiator_context_select_namespace(g_app.initiator, g_app.nsid);
    if (rc != 0) {
        if (g_app.nsid != 0) {
            fprintf(stderr, "Namespace %u is not active.\n", g_app.nsid);
        } else {
            fprintf(stderr, "No active namespace found.\n");
        }
        cleanup();
        return 1;
    }

    g_app.nsid = spdk_initiator_context_get_selected_nsid(g_app.initiator);
    rc = spdk_initiator_context_get_namespace_info(g_app.initiator, &ns_info);
    if (rc != 0) {
        fprintf(stderr, "No active namespace found.\n");
        cleanup();
        return 1;
    }

    rc = spdk_initiator_context_validate_range(g_app.initiator, g_app.lba, g_app.lba_count);
    if (rc != 0) {
        fprintf(stderr,
                "Requested range lba=%" PRIu64 " count=%" PRIu32 " exceeds namespace size=%" PRIu64 " sectors.\n",
                g_app.lba, g_app.lba_count, ns_info.num_sectors);
        cleanup();
        return 1;
    }

    printf("Using namespace id=%u sector_size=%u num_sectors=%" PRIu64 " gpu=%d\n",
           ns_info.nsid, ns_info.sector_size, ns_info.num_sectors, g_app.cuda_device);

    rc = buffer_registry_create(&g_app.buffers);
    if (rc != 0) {
        fprintf(stderr, "buffer_registry_create failed: %d\n", rc);
        cleanup();
        return 1;
    }

    bridge_opts.fixed_nsid = ns_info.nsid;
    rc = bridge_queue_pair_create(&g_app.bridge, g_app.initiator, g_app.buffers, &bridge_opts);
    if (rc != 0) {
        fprintf(stderr, "bridge_queue_pair_create failed: %d\n", rc);
        cleanup();
        return 1;
    }

    request_descs = create_mapped_host_buffer(REQUEST_RING_DEPTH * sizeof(GpuIoDesc));
    completion_descs = create_mapped_host_buffer(COMPLETION_RING_DEPTH * sizeof(GpuCompletionDesc));
    request_state = create_mapped_host_buffer(sizeof(GpuRingState));
    completion_state = create_mapped_host_buffer(sizeof(GpuRingState));
    status_buf = create_mapped_host_buffer(sizeof(GpuSmokeStatus));

    host_request_descs = static_cast<GpuIoDesc *>(request_descs.host_ptr);
    host_completion_descs = static_cast<GpuCompletionDesc *>(completion_descs.host_ptr);
    host_request_state = static_cast<GpuRingState *>(request_state.host_ptr);
    host_completion_state = static_cast<GpuRingState *>(completion_state.host_ptr);
    host_status = static_cast<GpuSmokeStatus *>(status_buf.host_ptr);
    poll_status = static_cast<volatile GpuSmokeStatus *>(status_buf.host_ptr);
    std::memset(host_status, 0, sizeof(*host_status));

    rc = gpu_request_ring_init(&host_request_ring,
                               host_request_descs,
                               host_request_state,
                               REQUEST_RING_DEPTH);
    if (rc != 0) {
        fprintf(stderr, "gpu_request_ring_init failed: %d\n", rc);
        cleanup();
        return 1;
    }

    rc = gpu_completion_ring_init(&host_completion_ring,
                                  host_completion_descs,
                                  host_completion_state,
                                  COMPLETION_RING_DEPTH);
    if (rc != 0) {
        fprintf(stderr, "gpu_completion_ring_init failed: %d\n", rc);
        cleanup();
        return 1;
    }

    device_request_ring.descs = request_descs.device_ptr;
    device_request_ring.state = static_cast<GpuRingState *>(request_state.device_ptr);
    device_request_ring.depth = REQUEST_RING_DEPTH;
    device_request_ring.desc_size = sizeof(GpuIoDesc);

    device_completion_ring.descs = completion_descs.device_ptr;
    device_completion_ring.state = static_cast<GpuRingState *>(completion_state.device_ptr);
    device_completion_ring.depth = COMPLETION_RING_DEPTH;
    device_completion_ring.desc_size = sizeof(GpuCompletionDesc);

    rc = bridge_queue_pair_attach_rings(g_app.bridge, &host_request_ring, &host_completion_ring);
    if (rc != 0) {
        fprintf(stderr, "bridge_queue_pair_attach_rings failed: %d\n", rc);
        cleanup();
        return 1;
    }

    byte_size = static_cast<uint64_t>(ns_info.sector_size) * g_app.lba_count;
    write_buf = spdk_dma_zmalloc(static_cast<size_t>(byte_size), 0x1000, NULL);
    read_buf = spdk_dma_zmalloc(static_cast<size_t>(byte_size), 0x1000, NULL);
    raw_read_buf = spdk_dma_zmalloc(static_cast<size_t>(byte_size), 0x1000, NULL);
    if (write_buf == NULL || read_buf == NULL || raw_read_buf == NULL) {
        fprintf(stderr, "DMA buffer allocation failed.\n");
        cleanup();
        return 1;
    }

    fill_pattern_host(static_cast<uint8_t *>(write_buf), static_cast<size_t>(byte_size));
    std::memset(read_buf, 0, static_cast<size_t>(byte_size));
    std::memset(raw_read_buf, 0, static_cast<size_t>(byte_size));

    rc = register_buffer(WRITE_BUFFER_ID, write_buf, byte_size);
    if (rc != 0) {
        fprintf(stderr, "register write buffer failed: %d\n", rc);
        spdk_dma_free(write_buf);
        spdk_dma_free(read_buf);
        spdk_dma_free(raw_read_buf);
        cleanup();
        return 1;
    }

    rc = register_buffer(READ_BUFFER_ID, read_buf, byte_size);
    if (rc != 0) {
        fprintf(stderr, "register read buffer failed: %d\n", rc);
        spdk_dma_free(write_buf);
        spdk_dma_free(read_buf);
        spdk_dma_free(raw_read_buf);
        cleanup();
        return 1;
    }

    rc = register_buffer(RAW_READ_BUFFER_ID, raw_read_buf, byte_size);
    if (rc != 0) {
        fprintf(stderr, "register raw-read buffer failed: %d\n", rc);
        spdk_dma_free(write_buf);
        spdk_dma_free(read_buf);
        spdk_dma_free(raw_read_buf);
        cleanup();
        return 1;
    }

    gpu_ring_smoke_kernel<<<1, 1>>>(device_request_ring,
                                    device_completion_ring,
                                    ns_info.nsid,
                                    g_app.lba,
                                    g_app.lba_count,
                                    byte_size,
                                    static_cast<GpuSmokeStatus *>(status_buf.device_ptr));
    if (cudaGetLastError() != cudaSuccess) {
        fprintf(stderr, "Failed to launch gpu_ring_smoke_kernel.\n");
        spdk_dma_free(write_buf);
        spdk_dma_free(read_buf);
        spdk_dma_free(raw_read_buf);
        cleanup();
        return 1;
    }

    while (poll_status->done == 0) {
        uint32_t submitted = 0;
        uint32_t completed = 0;

        rc = bridge_queue_pair_service(g_app.bridge, 16, 16, &submitted, &completed);
        if (rc != 0) {
            fprintf(stderr, "bridge_queue_pair_service failed: %d\n", rc);
            spdk_dma_free(write_buf);
            spdk_dma_free(read_buf);
            spdk_dma_free(raw_read_buf);
            cleanup();
            return 1;
        }
    }

    if (cudaDeviceSynchronize() != cudaSuccess) {
        fprintf(stderr, "CUDA synchronization failed.\n");
        spdk_dma_free(write_buf);
        spdk_dma_free(read_buf);
        spdk_dma_free(raw_read_buf);
        cleanup();
        return 1;
    }

    if (host_status->status_code != 0) {
        fprintf(stderr, "GPU ring kernel failed: %d\n", host_status->status_code);
        spdk_dma_free(write_buf);
        spdk_dma_free(read_buf);
        spdk_dma_free(raw_read_buf);
        cleanup();
        return 1;
    }

    if ((host_status->step_flags & GPU_SMOKE_STEP_WRITE) == 0 ||
        (host_status->step_flags & GPU_SMOKE_STEP_FLUSH) == 0 ||
        (host_status->step_flags & GPU_SMOKE_STEP_READ) == 0 ||
        (host_status->step_flags & GPU_SMOKE_STEP_RAW_READ) == 0) {
        fprintf(stderr, "GPU ring kernel missed expected completion steps.\n");
        spdk_dma_free(write_buf);
        spdk_dma_free(read_buf);
        spdk_dma_free(raw_read_buf);
        cleanup();
        return 1;
    }

    printf("GPU ring write ok: lba=%" PRIu64 " count=%" PRIu32 "\n", g_app.lba, g_app.lba_count);
    printf("GPU ring flush ok\n");
    printf("GPU ring read completion ok\n");
    printf("GPU ring raw read completion ok\n");

    if (std::memcmp(write_buf, read_buf, static_cast<size_t>(byte_size)) != 0) {
        fprintf(stderr, "GPU ring read data does not match what was written.\n");
        spdk_dma_free(write_buf);
        spdk_dma_free(read_buf);
        spdk_dma_free(raw_read_buf);
        cleanup();
        return 1;
    }
    printf("GPU ring read verify ok\n");

    if (std::memcmp(read_buf, raw_read_buf, static_cast<size_t>(byte_size)) != 0) {
        fprintf(stderr, "GPU ring raw read data does not match regular read data.\n");
        spdk_dma_free(write_buf);
        spdk_dma_free(read_buf);
        spdk_dma_free(raw_read_buf);
        cleanup();
        return 1;
    }
    printf("GPU ring raw read verify ok\n");

    if (gpu_ring_count(&host_request_ring) != 0 || gpu_ring_count(&host_completion_ring) != 0) {
        fprintf(stderr, "GPU ring count is not zero after completion drain.\n");
        spdk_dma_free(write_buf);
        spdk_dma_free(read_buf);
        spdk_dma_free(raw_read_buf);
        cleanup();
        return 1;
    }

        printf("GPU ring smoke test passed.\n");
        spdk_dma_free(write_buf);
        spdk_dma_free(read_buf);
        spdk_dma_free(raw_read_buf);
        cleanup();
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "Unexpected error: %s\n", e.what());
        cleanup();
        return 1;
    }
}
