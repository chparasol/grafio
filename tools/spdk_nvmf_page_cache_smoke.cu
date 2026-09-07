#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include <cuda_runtime.h>

#include "ctrl.h"
#include "nvmf_bridge.h"
#include "nvmf_gpu_direct.h"
#include "page_cache.h"
#include "page_cache_remote_backend.h"

#include "spdk/log.h"

#define DEFAULT_LBA 0
#define DEFAULT_CUDA_DEVICE 0
#define PAGE_CACHE_BUFFER_ID 100
#define WRITE_BUFFER_ID 1
#define READBACK_BUFFER_ID 2

struct SmokeStatus {
    int32_t status_code;
    uint32_t done;
    uint64_t observed_sum;
    uint64_t observed_reload;
    uint64_t observed_second_page;
};

struct CudaBounceContext {
    int device;
    cudaStream_t stream;
};

struct app_context {
    spdk_nvme_transport_id trid;
    SpdkInitiatorContext *initiator;
    BridgeQueuePair *bridge;
    BufferRegistry *buffers;
    GpuDirectBackend *direct_backend;
    uint32_t nsid;
    uint64_t lba;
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
    NULL,
    0,
    DEFAULT_LBA,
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
    printf("  -l <lba>     Starting LBA for first test page. Default: %u\n", DEFAULT_LBA);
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

    while ((op = getopt(argc, argv, "r:n:l:u:d:i:gL:h")) != -1) {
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

    return 0;
}

static int
register_host_buffer(uint32_t buffer_id, void *buffer, uint64_t length)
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

static int
register_gpu_buffer(uint32_t buffer_id, void *buffer, uint64_t length, bool gpu_direct)
{
    BufferRegion region = {};

    region.buffer_id = buffer_id;
    region.kind = gpu_direct ? BAM_NVMF_BUFFER_GPU_DIRECT : BAM_NVMF_BUFFER_GPU_BOUNCE;
    region.host_addr = NULL;
    region.device_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(buffer));
    region.ioaddr = 0;
    region.length = length;
    return gpu_direct ?
        buffer_registry_register_gpu_direct_memory(g_app.buffers, &region) :
        buffer_registry_register_gpu_memory(g_app.buffers, &region);
}

static int
cuda_register_host_buffer(void *ctx, void *host_ptr, uint64_t size)
{
    CudaBounceContext *copy_ctx = static_cast<CudaBounceContext *>(ctx);

    if (copy_ctx == NULL || host_ptr == NULL || size == 0) {
        return -EINVAL;
    }
    if (cudaSetDevice(copy_ctx->device) != cudaSuccess) {
        return -EIO;
    }
    return cudaHostRegister(host_ptr, static_cast<size_t>(size), cudaHostRegisterDefault) == cudaSuccess ?
        0 : -EIO;
}

static int
cuda_unregister_host_buffer(void *ctx, void *host_ptr)
{
    CudaBounceContext *copy_ctx = static_cast<CudaBounceContext *>(ctx);

    if (copy_ctx == NULL || host_ptr == NULL) {
        return -EINVAL;
    }
    if (cudaSetDevice(copy_ctx->device) != cudaSuccess) {
        return -EIO;
    }
    return cudaHostUnregister(host_ptr) == cudaSuccess ? 0 : -EIO;
}

static int
cuda_create_copy_handle(void *ctx, void **copy_handle)
{
    CudaBounceContext *copy_ctx = static_cast<CudaBounceContext *>(ctx);
    cudaEvent_t event = nullptr;

    if (copy_ctx == NULL || copy_handle == NULL) {
        return -EINVAL;
    }
    if (cudaSetDevice(copy_ctx->device) != cudaSuccess) {
        return -EIO;
    }
    if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
        return -EIO;
    }
    *copy_handle = static_cast<void *>(event);
    return 0;
}

static void
cuda_destroy_copy_handle(void *ctx, void *copy_handle)
{
    CudaBounceContext *copy_ctx = static_cast<CudaBounceContext *>(ctx);

    if (copy_ctx == NULL || copy_handle == NULL) {
        return;
    }
    if (cudaSetDevice(copy_ctx->device) == cudaSuccess) {
        cudaEventDestroy(static_cast<cudaEvent_t>(copy_handle));
    }
}

static int
cuda_enqueue_device_to_host(void *ctx, void *copy_handle,
                            void *host_dst, const void *device_src, uint64_t size)
{
    CudaBounceContext *copy_ctx = static_cast<CudaBounceContext *>(ctx);

    if (copy_ctx == NULL || copy_handle == NULL) {
        return -EINVAL;
    }
    if (cudaSetDevice(copy_ctx->device) != cudaSuccess) {
        return -EIO;
    }

    if (cudaMemcpyAsync(host_dst, device_src, static_cast<size_t>(size), cudaMemcpyDeviceToHost,
                        copy_ctx->stream) != cudaSuccess) {
        return -EIO;
    }
    if (cudaEventRecord(static_cast<cudaEvent_t>(copy_handle), copy_ctx->stream) != cudaSuccess) {
        return -EIO;
    }
    return 0;
}

static int
cuda_enqueue_host_to_device(void *ctx, void *copy_handle,
                            void *device_dst, const void *host_src, uint64_t size)
{
    CudaBounceContext *copy_ctx = static_cast<CudaBounceContext *>(ctx);

    if (copy_ctx == NULL || copy_handle == NULL) {
        return -EINVAL;
    }

    if (cudaSetDevice(copy_ctx->device) != cudaSuccess) {
        return -EIO;
    }

    if (cudaMemcpyAsync(device_dst, host_src, static_cast<size_t>(size), cudaMemcpyHostToDevice,
                        copy_ctx->stream) != cudaSuccess) {
        return -EIO;
    }
    if (cudaEventRecord(static_cast<cudaEvent_t>(copy_handle), copy_ctx->stream) != cudaSuccess) {
        return -EIO;
    }
    return 0;
}

static int
cuda_query_copy(void *ctx, void *copy_handle)
{
    CudaBounceContext *copy_ctx = static_cast<CudaBounceContext *>(ctx);
    cudaError_t status;

    if (copy_ctx == NULL || copy_handle == NULL) {
        return -EINVAL;
    }
    if (cudaSetDevice(copy_ctx->device) != cudaSuccess) {
        return -EIO;
    }
    status = cudaEventQuery(static_cast<cudaEvent_t>(copy_handle));
    if (status == cudaSuccess) {
        return 0;
    }
    return status == cudaErrorNotReady ? -EAGAIN : -EIO;
}

static int
wait_for_completion(BridgeQueuePair *bridge, GpuCompletionDesc *completion, const char *op_name)
{
    int rc;

    while ((completion->flags & BAM_NVMF_CPL_F_DONE) == 0) {
        rc = bridge_queue_pair_service(bridge, 16, 16, NULL, NULL);
        if (rc != 0) {
            fprintf(stderr, "%s: bridge service failed: %d\n", op_name, rc);
            return rc;
        }
    }

    if (completion->status_code != 0) {
        fprintf(stderr, "%s failed: status=%d nvme_status=0x%x\n",
                op_name, completion->status_code, completion->nvme_status);
        return completion->status_code;
    }

    return 0;
}

__global__ static void
page_cache_remote_contention_kernel(array_d_t<uint64_t> *array,
                                    SmokeStatus *status,
                                    uint32_t thread_count)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= thread_count) {
        return;
    }

    if (tid == 0) {
        status->status_code = 1;
        __threadfence_system();
    }
    bam_ptr<uint64_t> ptr(array);
    const uint64_t observed = ptr[0];
    if (tid == 0) {
        status->status_code = 2;
        __threadfence_system();
    }
    atomicAdd(reinterpret_cast<unsigned long long *>(&status->observed_sum),
              static_cast<unsigned long long>(observed));
    __threadfence_system();
    atomicAdd(&status->done, 1u);
    __threadfence_system();
}

__global__ static void
page_cache_remote_smoke_kernel(array_d_t<uint64_t> *array,
                               SmokeStatus *status,
                               uint64_t words_per_page,
                               uint64_t updated_word0,
                               uint64_t updated_word1)
{
    bam_ptr<uint64_t> ptr(array);
    uint64_t sum = 0;

    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    status->status_code = 0;
    status->done = 0;
    status->observed_sum = 0;
    status->observed_reload = 0;
    status->observed_second_page = 0;

    for (size_t i = 0; i < 8; ++i) {
        sum += ptr[i];
    }

    ptr[0] = updated_word0;
    status->observed_second_page = ptr[words_per_page];
    status->observed_reload = ptr[0];
    ptr[1] = updated_word1;
    status->observed_sum = sum;
    status->done = 1;
    __threadfence_system();
}

__global__ static void
page_cache_remote_error_status_kernel(page_cache_d_t *page_cache,
                                      SmokeStatus *status)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    status->status_code = page_cache_remote_queue_error(page_cache, 0);
    status->done = 1;
    __threadfence_system();
}

static void
cleanup(void)
{
    bridge_queue_pair_destroy(g_app.bridge);
    g_app.bridge = NULL;
    buffer_registry_destroy(g_app.buffers);
    g_app.buffers = NULL;
    gpu_direct_backend_destroy(g_app.direct_backend);
    g_app.direct_backend = NULL;
    spdk_initiator_context_destroy(g_app.initiator);
    g_app.initiator = NULL;
}

int
main(int argc, char **argv)
{
    struct spdk_initiator_opts initiator_opts = {};
    struct spdk_initiator_namespace_info ns_info = {};
    const struct spdk_nvme_ctrlr_data *cdata;
    BridgeQueuePairOpts bridge_opts = {};
    BridgeBounceOps bounce_ops = {};
    CudaBounceContext copy_ctx = {};
    page_cache_t *cache = nullptr;
    range_t<uint64_t> *range = nullptr;
    array_t<uint64_t> *array = nullptr;
    std::unique_ptr<PageCacheRemoteRingSet> rings;
    MappedBuffer status_buf = {};
    volatile SmokeStatus *poll_status;
    SmokeStatus *host_status;
    void *write_buf = NULL;
    void *readback_buf = NULL;
    GpuIoDesc request = {};
    GpuCompletionDesc completion = {};
    uint64_t page_size = 4096;
    uint64_t cache_pages = 1;
    uint64_t data_pages = 2;
    uint64_t words_per_page = page_size / sizeof(uint64_t);
    uint64_t num_elems = data_pages * words_per_page;
    uint64_t blocks_per_page = 0;
    uint64_t backing_page_start = 0;
    uint64_t expected_sum = 0;
    uint32_t contention_threads = 64;
    bool use_gpu_direct = false;
    const uint64_t updated_word0 = 0x1122334455667788ULL;
    const uint64_t updated_word1 = 0x8877665544332211ULL;
    std::vector<uint64_t> cache_words(8, 0);
    std::vector<uint8_t> original_pages(data_pages * page_size, 0);
    uint32_t page_slot = 0;
    int rc;

    try {
        rc = parse_args(argc, argv);
        if (rc != 0) {
            return rc;
        }
        const char *contention_threads_env = std::getenv("BAM_PAGE_CACHE_SMOKE_THREADS");
        if (contention_threads_env != nullptr) {
            contention_threads = parse_u32(contention_threads_env,
                                           "BAM_PAGE_CACHE_SMOKE_THREADS");
        }
        if (contention_threads == 0 || contention_threads > 256) {
            throw std::runtime_error("BAM_PAGE_CACHE_SMOKE_THREADS must be in [1, 256]");
        }
        const char *gpu_direct_env = std::getenv("BAM_PAGE_CACHE_SMOKE_GPU_DIRECT");
        use_gpu_direct = gpu_direct_env != nullptr &&
                         gpu_direct_env[0] != '\0' &&
                         std::strcmp(gpu_direct_env, "0") != 0;

        if (cudaSetDevice(g_app.cuda_device) != cudaSuccess || cudaFree(0) != cudaSuccess) {
            fprintf(stderr, "Failed to initialize CUDA device %d.\n", g_app.cuda_device);
            return 1;
        }

        if (cudaStreamCreateWithFlags(&copy_ctx.stream, cudaStreamNonBlocking) != cudaSuccess) {
            fprintf(stderr, "Failed to create CUDA bounce stream.\n");
            return 1;
        }
        copy_ctx.device = g_app.cuda_device;

        initiator_opts.name = "spdk_nvmf_page_cache_smoke";
        initiator_opts.shm_id = g_app.shm_id;
        initiator_opts.mem_size_mb = g_app.mem_size_mb;
        initiator_opts.hugepage_single_segments = g_app.hugepage_single_segments;

        rc = spdk_initiator_context_create(&g_app.initiator, &initiator_opts);
        if (rc != 0) {
            fprintf(stderr, "Unable to initialize SPDK env.\n");
            cudaStreamDestroy(copy_ctx.stream);
            return 1;
        }

        printf("Connecting to %s %s %s\n", g_app.trid.trstring, g_app.trid.traddr, g_app.trid.subnqn);
        rc = spdk_initiator_context_connect(g_app.initiator, &g_app.trid);
        if (rc != 0) {
            fprintf(stderr, "spdk_nvme_connect failed.\n");
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }

        cdata = spdk_initiator_context_get_ctrlr_data(g_app.initiator);
        printf("Connected controller model=%-20.20s serial=%-20.20s\n", cdata->mn, cdata->sn);

        rc = spdk_initiator_context_select_namespace(g_app.initiator, g_app.nsid);
        if (rc != 0) {
            fprintf(stderr, "No active namespace found.\n");
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }

        rc = spdk_initiator_context_get_namespace_info(g_app.initiator, &ns_info);
        if (rc != 0) {
            fprintf(stderr, "No namespace info.\n");
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }

        if (page_size % ns_info.sector_size != 0) {
            fprintf(stderr, "page_size must be aligned to sector_size.\n");
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }
        blocks_per_page = page_size / ns_info.sector_size;
        if (g_app.lba % blocks_per_page != 0 ||
            g_app.lba > ns_info.num_sectors ||
            data_pages > (ns_info.num_sectors - g_app.lba) / blocks_per_page) {
            fprintf(stderr, "test LBA must be page-aligned and cover two namespace pages.\n");
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }
        backing_page_start = g_app.lba / blocks_per_page;

        printf("Using namespace id=%u sector_size=%u num_sectors=%" PRIu64 " gpu=%d\n",
               ns_info.nsid, ns_info.sector_size, ns_info.num_sectors, g_app.cuda_device);

        rc = buffer_registry_create(&g_app.buffers);
        if (rc != 0) {
            fprintf(stderr, "buffer_registry_create failed: %d\n", rc);
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }

        if (use_gpu_direct) {
            rc = gpu_direct_backend_create(&g_app.direct_backend);
            if (rc != 0 ||
                gpu_direct_backend_get_bridge_ops(g_app.direct_backend,
                                                  &bridge_opts.direct_ops) != 0) {
                throw std::runtime_error("failed to initialize GPU Direct backend");
            }
        } else {
            bounce_ops.create_copy_handle = cuda_create_copy_handle;
            bounce_ops.destroy_copy_handle = cuda_destroy_copy_handle;
            bounce_ops.enqueue_device_to_host = cuda_enqueue_device_to_host;
            bounce_ops.enqueue_host_to_device = cuda_enqueue_host_to_device;
            bounce_ops.query_copy = cuda_query_copy;
            bounce_ops.register_host_buffer = cuda_register_host_buffer;
            bounce_ops.unregister_host_buffer = cuda_unregister_host_buffer;
            bounce_ops.ctx = &copy_ctx;
        }

        bridge_opts.worker_id = 0;
        bridge_opts.remote_queue_depth = 256;
        bridge_opts.remote_queue_requests = 512;
        bridge_opts.max_outstanding = 16;
        bridge_opts.submit_batch = 16;
        bridge_opts.completion_batch = 16;
        bridge_opts.bounce_buffer_count = use_gpu_direct ? 0 : 4;
        bridge_opts.bounce_buffer_bytes = static_cast<uint32_t>(page_size);
        bridge_opts.fixed_nsid = ns_info.nsid;
        bridge_opts.flags = 0;
        bridge_opts.bounce_ops = bounce_ops;

        rc = bridge_queue_pair_create(&g_app.bridge, g_app.initiator, g_app.buffers, &bridge_opts);
        if (rc != 0) {
            fprintf(stderr, "bridge_queue_pair_create failed: %d\n", rc);
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }
        printf("Created remote bridge (%s path).\n",
               use_gpu_direct ? "GPU Direct" : "bounce");

        RemotePageCacheConfig remote_cache_config = {
            ns_info.sector_size,
            1,
            16,
            ns_info.nsid,
            1,
            ns_info.num_sectors
        };
        cache = new page_cache_t(page_size,
                                 cache_pages,
                                 g_app.cuda_device,
                                 64,
                                 remote_cache_config);
        printf("Created remote-only page cache.\n");
        range = new range_t<uint64_t>(0,
                                      num_elems,
                                      backing_page_start,
                                      data_pages,
                                      0,
                                      page_size,
                                      cache,
                                      g_app.cuda_device);
        printf("Created two-page remote range.\n");
        std::vector<range_t<uint64_t> *> ranges(1, range);
        array = new array_t<uint64_t>(num_elems, 0, ranges, g_app.cuda_device);

        rings.reset(new PageCacheRemoteRingSet(g_app.cuda_device, 1, 16));
        rings->set_queue_status(0, BAM_NVMF_REMOTE_QUEUE_RUNNING, 0);
        printf("Created GPU request/completion rings.\n");

        rc = register_gpu_buffer(PAGE_CACHE_BUFFER_ID,
                                 cache->remote_backing_buffer_device_addr(),
                                 cache->remote_backing_buffer_bytes(),
                                 use_gpu_direct);
        if (rc != 0) {
            fprintf(stderr, "register page-cache backing buffer failed: %d\n", rc);
            delete array;
            delete range;
            delete cache;
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }

        cache->attach_remote_ring_backend(rings->device_request_rings(),
                                          rings->device_completion_rings(),
                                          rings->device_bounce_ack_rings(),
                                          nullptr,
                                          0,
                                          1,
                                          ns_info.sector_size,
                                          PAGE_CACHE_BUFFER_ID,
                                          use_gpu_direct ? 0 : PAGE_CACHE_REMOTE_F_BOUNCE_COPY,
                                          rings->device_queue_status(),
                                          ns_info.nsid,
                                          ns_info.num_sectors);
        printf("Attached remote-only page cache backend.\n");
        range->sync_cache_view();
        cuda_err_chk(cudaMemcpy(array->adt.d_ranges,
                                range->d_range_ptr,
                                sizeof(range_d_t<uint64_t>),
                                cudaMemcpyDeviceToDevice));

        rc = bridge_queue_pair_attach_rings(g_app.bridge,
                                            &rings->host_request_rings()[0],
                                            &rings->host_completion_rings()[0]);
        if (rc != 0) {
            fprintf(stderr, "bridge_queue_pair_attach_rings failed: %d\n", rc);
            delete array;
            delete range;
            delete cache;
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }
        rc = bridge_queue_pair_attach_bounce_ack_ring(
            g_app.bridge, &rings->host_bounce_ack_rings()[0]);
        if (rc != 0) {
            fprintf(stderr, "bridge_queue_pair_attach_bounce_ack_ring failed: %d\n", rc);
            delete array;
            delete range;
            delete cache;
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }
        printf("Attached bridge rings.\n");

        write_buf = spdk_dma_zmalloc(page_size, 0x1000, NULL);
        readback_buf = spdk_dma_zmalloc(page_size, 0x1000, NULL);
        if (write_buf == NULL || readback_buf == NULL) {
            fprintf(stderr, "host DMA buffer allocation failed.\n");
            delete array;
            delete range;
            delete cache;
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }

        for (size_t i = 0; i < 8; ++i) {
            expected_sum += i + 1;
        }

        rc = register_host_buffer(WRITE_BUFFER_ID, write_buf, page_size);
        if (rc != 0) {
            fprintf(stderr, "register host write buffer failed: %d\n", rc);
            spdk_dma_free(write_buf);
            if (readback_buf != NULL) {
                spdk_dma_free(readback_buf);
            }
            delete array;
            delete range;
            delete cache;
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }

        rc = register_host_buffer(READBACK_BUFFER_ID, readback_buf, page_size);
        if (rc != 0) {
            fprintf(stderr, "register host readback buffer failed: %d\n", rc);
            spdk_dma_free(write_buf);
            spdk_dma_free(readback_buf);
            delete array;
            delete range;
            delete cache;
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }

        for (uint64_t page_index = 0; page_index < data_pages; ++page_index) {
            std::memset(readback_buf, 0, page_size);
            request = {};
            completion = {};
            request.opcode = BAM_NVMF_OP_READ;
            request.flags = BAM_NVMF_DESC_F_USE_HOST_BUFFER;
            request.nsid = ns_info.nsid;
            request.slba = g_app.lba + page_index * blocks_per_page;
            request.nlb = static_cast<uint32_t>(blocks_per_page);
            request.buffer_id = READBACK_BUFFER_ID;
            request.byte_size = page_size;
            request.user_tag = 100 + page_index;
            rc = bridge_queue_pair_submit(g_app.bridge, &request, &completion);
            if (rc != 0 || wait_for_completion(g_app.bridge, &completion, "save original page") != 0) {
                throw std::runtime_error("failed to save original remote page");
            }
            std::memcpy(original_pages.data() + page_index * page_size,
                        readback_buf,
                        page_size);
        }
        printf("Saved original remote pages.\n");

        for (uint64_t page_index = 0; page_index < data_pages; ++page_index) {
            std::memset(write_buf, 0, page_size);
            for (size_t i = 0; i < 8; ++i) {
                static_cast<uint64_t *>(write_buf)[i] = page_index * 100 + i + 1;
            }

            request = {};
            completion = {};
            request.opcode = BAM_NVMF_OP_WRITE;
            request.flags = BAM_NVMF_DESC_F_USE_HOST_BUFFER;
            request.nsid = ns_info.nsid;
            request.slba = g_app.lba + page_index * blocks_per_page;
            request.nlb = static_cast<uint32_t>(blocks_per_page);
            request.buffer_id = WRITE_BUFFER_ID;
            request.byte_size = page_size;
            request.user_tag = 1 + page_index;

            rc = bridge_queue_pair_submit(g_app.bridge, &request, &completion);
            if (rc != 0 || wait_for_completion(g_app.bridge, &completion, "prefill write") != 0) {
                fprintf(stderr, "prefill write failed for page=%" PRIu64 ".\n", page_index);
                spdk_dma_free(write_buf);
                delete array;
                delete range;
                delete cache;
                cudaStreamDestroy(copy_ctx.stream);
                cleanup();
                return 1;
            }
        }
        printf("Prefilled remote test pages.\n");

        request = {};
        completion = {};
        request.opcode = BAM_NVMF_OP_FLUSH;
        request.nsid = ns_info.nsid;
        request.user_tag = 10;
        rc = bridge_queue_pair_submit(g_app.bridge, &request, &completion);
        if (rc != 0 || wait_for_completion(g_app.bridge, &completion, "prefill flush") != 0) {
            fprintf(stderr, "prefill flush failed.\n");
            spdk_dma_free(write_buf);
            spdk_dma_free(readback_buf);
            delete array;
            delete range;
            delete cache;
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }

        std::memset(readback_buf, 0, page_size);
        request = {};
        completion = {};
        request.opcode = BAM_NVMF_OP_READ;
        request.flags = BAM_NVMF_DESC_F_USE_HOST_BUFFER;
        request.nsid = ns_info.nsid;
        request.slba = g_app.lba;
        request.nlb = static_cast<uint32_t>(page_size / ns_info.sector_size);
        request.buffer_id = READBACK_BUFFER_ID;
        request.byte_size = page_size;
        request.user_tag = 3;

        rc = bridge_queue_pair_submit(g_app.bridge, &request, &completion);
        if (rc != 0 || wait_for_completion(g_app.bridge, &completion, "prefill readback") != 0) {
            fprintf(stderr, "prefill readback failed.\n");
            spdk_dma_free(write_buf);
            spdk_dma_free(readback_buf);
            delete array;
            delete range;
            delete cache;
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }

        for (size_t i = 0; i < 8; ++i) {
            uint64_t observed = static_cast<uint64_t *>(readback_buf)[i];
            uint64_t expected = i + 1;
            if (observed != expected) {
                fprintf(stderr,
                        "prefill readback mismatch at word %zu: observed=%" PRIu64 " expected=%" PRIu64 "\n",
                        i, observed, expected);
                spdk_dma_free(write_buf);
                spdk_dma_free(readback_buf);
                delete array;
                delete range;
                delete cache;
                cudaStreamDestroy(copy_ctx.stream);
                cleanup();
                return 1;
            }
        }

        status_buf = createMappedHostBuffer(sizeof(SmokeStatus));
        host_status = static_cast<SmokeStatus *>(status_buf.host_ptr);
        poll_status = static_cast<volatile SmokeStatus *>(status_buf.host_ptr);
        std::memset(host_status, 0, sizeof(*host_status));

        page_cache_remote_contention_kernel<<<1, contention_threads>>>(
            array->d_array_ptr,
            static_cast<SmokeStatus *>(status_buf.device_ptr),
            contention_threads);
        if (cudaGetLastError() != cudaSuccess) {
            fprintf(stderr, "Failed to launch page_cache_remote_contention_kernel.\n");
            spdk_dma_free(write_buf);
            spdk_dma_free(readback_buf);
            delete array;
            delete range;
            delete cache;
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }

        auto contention_report_time = std::chrono::steady_clock::now();
        while (poll_status->done < contention_threads) {
            rc = bridge_queue_pair_service(g_app.bridge, 16, 16, NULL, NULL);
            if (rc != 0) {
                fprintf(stderr, "bridge service failed during contention test: %d\n", rc);
                spdk_dma_free(write_buf);
                spdk_dma_free(readback_buf);
                delete array;
                delete range;
                delete cache;
                cudaStreamDestroy(copy_ctx.stream);
                cleanup();
                return 1;
            }
            const auto now = std::chrono::steady_clock::now();
            if (now - contention_report_time >= std::chrono::seconds(5)) {
                BridgeQueuePairDebugCounters counters = {};
                const GpuRingState *request_state = rings->host_request_rings()[0].state;
                const GpuRingState *completion_state = rings->host_completion_rings()[0].state;
                bridge_queue_pair_snapshot_debug_counters(g_app.bridge, &counters);
                fprintf(stderr,
                        "contention progress stage=%d done=%u req=%u/%u cpl=%u/%u "
                        "ring_empty=%" PRIu64 " bounce_eagain=%" PRIu64 "\n",
                        poll_status->status_code,
                        poll_status->done,
                        request_state->producer_index,
                        request_state->consumer_index,
                        completion_state->producer_index,
                        completion_state->consumer_index,
                        counters.request_ring_empty_count,
                        counters.bounce_buffer_eagain_count);
                contention_report_time = now;
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess ||
            host_status->observed_sum != contention_threads) {
            fprintf(stderr,
                    "page-cache contention verify failed: done=%u sum=%" PRIu64 "\n",
                    host_status->done,
                    host_status->observed_sum);
            spdk_dma_free(write_buf);
            spdk_dma_free(readback_buf);
            delete array;
            delete range;
            delete cache;
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }
        printf("Page-cache same-page contention verify ok: threads=%u\n",
               contention_threads);

        std::memset(host_status, 0, sizeof(*host_status));
        page_cache_remote_smoke_kernel<<<1, 1>>>(array->d_array_ptr,
                                                 static_cast<SmokeStatus *>(status_buf.device_ptr),
                                                 words_per_page,
                                                 updated_word0,
                                                 updated_word1);
        if (cudaGetLastError() != cudaSuccess) {
            fprintf(stderr, "Failed to launch page_cache_remote_smoke_kernel.\n");
            spdk_dma_free(write_buf);
            delete array;
            delete range;
            delete cache;
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }

        while (poll_status->done == 0) {
            rc = bridge_queue_pair_service(g_app.bridge, 16, 16, NULL, NULL);
            if (rc != 0) {
                fprintf(stderr, "bridge_queue_pair_service failed: %d\n", rc);
                spdk_dma_free(write_buf);
                delete array;
                delete range;
                delete cache;
                cudaStreamDestroy(copy_ctx.stream);
                cleanup();
                return 1;
            }
        }

        if (cudaDeviceSynchronize() != cudaSuccess) {
            fprintf(stderr, "CUDA synchronization failed.\n");
            spdk_dma_free(write_buf);
            delete array;
            delete range;
            delete cache;
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }

        if (host_status->status_code != 0) {
            fprintf(stderr, "page-cache kernel failed: %d\n", host_status->status_code);
            spdk_dma_free(write_buf);
            delete array;
            delete range;
            delete cache;
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }

        if (host_status->observed_sum != expected_sum ||
            host_status->observed_reload != updated_word0 ||
            host_status->observed_second_page != 101) {
            if (cudaMemcpy(&page_slot,
                           &range->rdt.pages[0].offset,
                           sizeof(page_slot),
                           cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(cache_words.data(),
                           static_cast<uint8_t *>(cache->remote_backing_buffer_device_addr()) +
                               (static_cast<uint64_t>(page_slot) * page_size),
                           cache_words.size() * sizeof(uint64_t),
                           cudaMemcpyDeviceToHost) == cudaSuccess) {
                fprintf(stderr, "page-cache selected slot=%u words:", page_slot);
                for (size_t i = 0; i < cache_words.size(); ++i) {
                    fprintf(stderr, " %" PRIu64, cache_words[i]);
                }
                fprintf(stderr, "\n");
            }
            fprintf(stderr,
                    "page-cache remote sequence verify failed: sum=%" PRIu64
                    " expected_sum=%" PRIu64 " reload=%" PRIu64
                    " expected_reload=%" PRIu64 " second_page=%" PRIu64 "\n",
                    host_status->observed_sum,
                    expected_sum,
                    host_status->observed_reload,
                    updated_word0,
                    host_status->observed_second_page);
            spdk_dma_free(write_buf);
            spdk_dma_free(readback_buf);
            delete array;
            delete range;
            delete cache;
            cudaStreamDestroy(copy_ctx.stream);
            cleanup();
            return 1;
        }

        cudaEvent_t flush_event = nullptr;
        if (cudaEventCreateWithFlags(&flush_event, cudaEventDisableTiming) != cudaSuccess) {
            throw std::runtime_error("failed to create page-cache flush event");
        }
        cache->flush_cache();
        cuda_err_chk(cudaEventRecord(flush_event));
        for (;;) {
            cudaError_t event_status = cudaEventQuery(flush_event);
            if (event_status == cudaSuccess) {
                break;
            }
            if (event_status != cudaErrorNotReady) {
                cudaEventDestroy(flush_event);
                throw std::runtime_error("page-cache flush kernel failed");
            }
            rc = bridge_queue_pair_service(g_app.bridge, 16, 16, NULL, NULL);
            if (rc != 0) {
                cudaEventDestroy(flush_event);
                throw std::runtime_error("bridge service failed during page-cache flush");
            }
        }
        cuda_err_chk(cudaEventDestroy(flush_event));

        request = {};
        completion = {};
        request.opcode = BAM_NVMF_OP_FLUSH;
        request.nsid = ns_info.nsid;
        request.user_tag = 20;
        rc = bridge_queue_pair_submit(g_app.bridge, &request, &completion);
        if (rc != 0 || wait_for_completion(g_app.bridge, &completion, "cache flush") != 0) {
            throw std::runtime_error("remote cache flush command failed");
        }

        std::memset(readback_buf, 0, page_size);
        request = {};
        completion = {};
        request.opcode = BAM_NVMF_OP_READ;
        request.flags = BAM_NVMF_DESC_F_USE_HOST_BUFFER;
        request.nsid = ns_info.nsid;
        request.slba = g_app.lba;
        request.nlb = static_cast<uint32_t>(blocks_per_page);
        request.buffer_id = READBACK_BUFFER_ID;
        request.byte_size = page_size;
        request.user_tag = 21;
        rc = bridge_queue_pair_submit(g_app.bridge, &request, &completion);
        if (rc != 0 || wait_for_completion(g_app.bridge, &completion, "cache readback") != 0) {
            throw std::runtime_error("remote cache readback failed");
        }
        if (static_cast<uint64_t *>(readback_buf)[0] != updated_word0 ||
            static_cast<uint64_t *>(readback_buf)[1] != updated_word1) {
            throw std::runtime_error("remote cache writeback data mismatch");
        }

        for (uint64_t page_index = 0; page_index < data_pages; ++page_index) {
            std::memcpy(write_buf,
                        original_pages.data() + page_index * page_size,
                        page_size);
            request = {};
            completion = {};
            request.opcode = BAM_NVMF_OP_WRITE;
            request.flags = BAM_NVMF_DESC_F_USE_HOST_BUFFER;
            request.nsid = ns_info.nsid;
            request.slba = g_app.lba + page_index * blocks_per_page;
            request.nlb = static_cast<uint32_t>(blocks_per_page);
            request.buffer_id = WRITE_BUFFER_ID;
            request.byte_size = page_size;
            request.user_tag = 200 + page_index;
            rc = bridge_queue_pair_submit(g_app.bridge, &request, &completion);
            if (rc != 0 || wait_for_completion(g_app.bridge, &completion, "restore original page") != 0) {
                throw std::runtime_error("failed to restore original remote page");
            }
        }
        request = {};
        completion = {};
        request.opcode = BAM_NVMF_OP_FLUSH;
        request.nsid = ns_info.nsid;
        request.user_tag = 210;
        rc = bridge_queue_pair_submit(g_app.bridge, &request, &completion);
        if (rc != 0 || wait_for_completion(g_app.bridge, &completion, "restore flush") != 0) {
            throw std::runtime_error("failed to flush restored remote pages");
        }

        for (uint64_t page_index = 0; page_index < data_pages; ++page_index) {
            std::memset(readback_buf, 0, page_size);
            request = {};
            completion = {};
            request.opcode = BAM_NVMF_OP_READ;
            request.flags = BAM_NVMF_DESC_F_USE_HOST_BUFFER;
            request.nsid = ns_info.nsid;
            request.slba = g_app.lba + page_index * blocks_per_page;
            request.nlb = static_cast<uint32_t>(blocks_per_page);
            request.buffer_id = READBACK_BUFFER_ID;
            request.byte_size = page_size;
            request.user_tag = 220 + page_index;
            rc = bridge_queue_pair_submit(g_app.bridge, &request, &completion);
            if (rc != 0 ||
                wait_for_completion(g_app.bridge, &completion, "verify restored page") != 0) {
                throw std::runtime_error("failed to read restored remote page");
            }
            if (std::memcmp(readback_buf,
                            original_pages.data() + page_index * page_size,
                            page_size) != 0) {
                throw std::runtime_error("restored remote page data mismatch");
            }
        }
        printf("Restored remote test pages and verified original data.\n");

        rings->set_queue_status(0, BAM_NVMF_REMOTE_QUEUE_FAILED, -EIO);
        std::memset(host_status, 0, sizeof(*host_status));
        page_cache_remote_error_status_kernel<<<1, 1>>>(
            cache->d_pc_ptr,
            static_cast<SmokeStatus *>(status_buf.device_ptr));
        cuda_err_chk(cudaDeviceSynchronize());
        if (host_status->done != 1 || host_status->status_code != -EIO) {
            throw std::runtime_error("remote queue failure did not propagate to the GPU");
        }

        printf("Page-cache remote read/evict/flush verify ok: sum=%" PRIu64 "\n",
               expected_sum);
        printf("Page-cache remote queue failure propagation verify ok.\n");
        printf("Page-cache remote smoke test passed.\n");

        spdk_dma_free(write_buf);
        spdk_dma_free(readback_buf);
        delete array;
        delete range;
        delete cache;
        cudaStreamDestroy(copy_ctx.stream);
        cleanup();
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "Unexpected error: %s\n", e.what());
        cleanup();
        return 1;
    }
}
