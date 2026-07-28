#include <cerrno>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include <cuda_runtime.h>

#include "nvmf_bridge.h"
#include "nvmf_gpu_direct.h"

#include "spdk/log.h"
#include "spdk/nvme_spec.h"

#define DEFAULT_LBA 0
#define DEFAULT_LBA_COUNT 1
#define DEFAULT_CUDA_DEVICE 0
#define DIRECT_WRITE_BUFFER_ID 1000
#define DIRECT_READ_BUFFER_ID 1001

struct DeviceBuffer {
    void *ptr;
    std::shared_ptr<void> owner;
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
    nullptr,
    nullptr,
    nullptr,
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
    char *end = nullptr;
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
    char *end = nullptr;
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

static DeviceBuffer
create_device_buffer(size_t size)
{
    void *ptr = nullptr;
    DeviceBuffer buffer = {};

    if (cudaMalloc(&ptr, size) != cudaSuccess) {
        throw std::runtime_error("Failed to allocate CUDA device buffer.");
    }

    buffer.ptr = ptr;
    buffer.owner = std::shared_ptr<void>(ptr, [](void *p) {
        cudaFree(p);
    });
    return buffer;
}

static int
wait_for_completion(GpuCompletionDesc *completion, const char *op_name)
{
    int rc;

    while ((completion->flags & BAM_NVMF_CPL_F_DONE) == 0) {
        rc = bridge_queue_pair_poll_complete(g_app.bridge, 0, nullptr);
        if (rc != 0) {
            fprintf(stderr, "%s: completion polling failed: %d\n", op_name, rc);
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

static void
cleanup(void)
{
    bridge_queue_pair_destroy(g_app.bridge);
    g_app.bridge = nullptr;
    buffer_registry_destroy(g_app.buffers);
    g_app.buffers = nullptr;
    spdk_initiator_context_destroy(g_app.initiator);
    g_app.initiator = nullptr;
}

int
main(int argc, char **argv)
{
    struct spdk_initiator_opts initiator_opts = {
        .name = "spdk_nvmf_gpu_direct_probe",
        .shm_id = -1,
        .mem_size_mb = 0,
        .hugepage_single_segments = false,
    };
    struct spdk_initiator_namespace_info ns_info = {};
    const struct spdk_nvme_ctrlr_data *cdata;
    BridgeQueuePairOpts bridge_opts = {
        .worker_id = 0,
        .remote_queue_depth = 256,
        .remote_queue_requests = 512,
        .max_outstanding = 16,
        .submit_batch = 16,
        .completion_batch = 16,
        .bounce_buffer_count = 0,
        .bounce_buffer_bytes = 0,
        .fixed_nsid = 0,
        .flags = 0,
        .bounce_ops = {},
        .direct_ops = {},
    };
    GpuDirectBackend *direct_backend = nullptr;
    DeviceBuffer write_buffer = {};
    DeviceBuffer read_buffer = {};
    BridgeQueuePairCapabilities caps = {};
    BufferRegion write_region = {};
    BufferRegion read_region = {};
    GpuIoDesc request = {};
    GpuCompletionDesc completion = {};
    std::vector<uint8_t> write_verify;
    std::vector<uint8_t> read_verify;
    uint64_t byte_size;
    int rc;

    rc = parse_args(argc, argv);
    if (rc != 0) {
        return rc;
    }

    if (cudaSetDevice(g_app.cuda_device) != cudaSuccess || cudaFree(0) != cudaSuccess) {
        fprintf(stderr, "Failed to initialize CUDA device %d\n", g_app.cuda_device);
        return 1;
    }

    initiator_opts.mem_size_mb = g_app.mem_size_mb;
    initiator_opts.shm_id = g_app.shm_id;
    initiator_opts.hugepage_single_segments = g_app.hugepage_single_segments;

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
        fprintf(stderr, "No active namespace found.\n");
        cleanup();
        return 1;
    }

    g_app.nsid = spdk_initiator_context_get_selected_nsid(g_app.initiator);
    rc = spdk_initiator_context_get_namespace_info(g_app.initiator, &ns_info);
    if (rc != 0) {
        fprintf(stderr, "Namespace info unavailable.\n");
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

    rc = gpu_direct_backend_create(&direct_backend);
    if (rc == 0) {
        rc = gpu_direct_backend_get_bridge_ops(direct_backend, &bridge_opts.direct_ops);
        if (rc != 0) {
            fprintf(stderr, "gpu_direct_backend_get_bridge_ops failed: %d\n", rc);
            gpu_direct_backend_destroy(direct_backend);
            cleanup();
            return 1;
        }
    } else {
        direct_backend = nullptr;
    }

    bridge_opts.fixed_nsid = ns_info.nsid;
    rc = bridge_queue_pair_create(&g_app.bridge, g_app.initiator, g_app.buffers, &bridge_opts);
    if (rc != 0) {
        fprintf(stderr, "bridge_queue_pair_create failed: %d\n", rc);
        gpu_direct_backend_destroy(direct_backend);
        cleanup();
        return 1;
    }

    rc = bridge_queue_pair_get_capabilities(g_app.bridge, &caps);
    if (rc != 0) {
        fprintf(stderr, "bridge_queue_pair_get_capabilities failed: %d\n", rc);
        gpu_direct_backend_destroy(direct_backend);
        cleanup();
        return 1;
    }
    printf("Bridge capabilities: gpu_bounce_submit=%u gpu_direct_buffer_kind=%u gpu_direct_submit=%u\n",
           (caps.flags & BAM_NVMF_BRIDGE_CAP_GPU_BOUNCE_SUBMIT) != 0 ? 1u : 0u,
           (caps.flags & BAM_NVMF_BRIDGE_CAP_GPU_DIRECT_BUFFER_KIND) != 0 ? 1u : 0u,
           (caps.flags & BAM_NVMF_BRIDGE_CAP_GPU_DIRECT_SUBMIT) != 0 ? 1u : 0u);
    if ((caps.flags & BAM_NVMF_BRIDGE_CAP_GPU_DIRECT_SUBMIT) == 0) {
        printf("Bridge direct path status: no direct_ops submit callback is configured.\n");
    }

    byte_size = (uint64_t)ns_info.sector_size * g_app.lba_count;
    try {
        write_buffer = create_device_buffer(static_cast<size_t>(byte_size));
        read_buffer = create_device_buffer(static_cast<size_t>(byte_size));
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        gpu_direct_backend_destroy(direct_backend);
        cleanup();
        return 1;
    }

    write_verify.resize(static_cast<size_t>(byte_size));
    read_verify.resize(static_cast<size_t>(byte_size));
    for (size_t i = 0; i < write_verify.size(); ++i) {
        write_verify[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xffu);
    }

    if (cudaMemcpy(write_buffer.ptr,
                   write_verify.data(),
                   static_cast<size_t>(byte_size),
                   cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(read_buffer.ptr, 0, static_cast<size_t>(byte_size)) != cudaSuccess) {
        fprintf(stderr, "Failed to initialize CUDA device buffers.\n");
        gpu_direct_backend_destroy(direct_backend);
        cleanup();
        return 1;
    }

    write_region.buffer_id = DIRECT_WRITE_BUFFER_ID;
    write_region.kind = BAM_NVMF_BUFFER_GPU_DIRECT;
    write_region.host_addr = nullptr;
    write_region.device_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(write_buffer.ptr));
    write_region.ioaddr = 0;
    write_region.length = byte_size;

    rc = buffer_registry_register_gpu_direct_memory(g_app.buffers, &write_region);
    if (rc != 0) {
        fprintf(stderr, "buffer_registry_register_gpu_direct_memory(write) failed: %d\n", rc);
        gpu_direct_backend_destroy(direct_backend);
        cleanup();
        return 1;
    }
    printf("GPU_DIRECT registration ok: buffer_id=%u bytes=%" PRIu64 "\n",
           write_region.buffer_id, write_region.length);

    read_region.buffer_id = DIRECT_READ_BUFFER_ID;
    read_region.kind = BAM_NVMF_BUFFER_GPU_DIRECT;
    read_region.host_addr = nullptr;
    read_region.device_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(read_buffer.ptr));
    read_region.ioaddr = 0;
    read_region.length = byte_size;

    rc = buffer_registry_register_gpu_direct_memory(g_app.buffers, &read_region);
    if (rc != 0) {
        fprintf(stderr, "buffer_registry_register_gpu_direct_memory(read) failed: %d\n", rc);
        gpu_direct_backend_destroy(direct_backend);
        cleanup();
        return 1;
    }

    request.opcode = BAM_NVMF_OP_WRITE;
    request.flags = BAM_NVMF_DESC_F_USE_GPU_BUFFER;
    request.nsid = ns_info.nsid;
    request.slba = g_app.lba;
    request.nlb = g_app.lba_count;
    request.buffer_id = DIRECT_WRITE_BUFFER_ID;
    request.buffer_offset = 0;
    request.byte_size = byte_size;
    request.user_tag = 0x474450524f424531ULL;

    rc = bridge_queue_pair_submit(g_app.bridge, &request, &completion);
    if (rc == -ENOTSUP) {
        printf("GPU_DIRECT probe result: recognized but not implemented in current bridge path (rc=%d)\n", rc);
        printf("Phase 6 status: buffer kind is separated correctly; transport direct path is the next implementation step.\n");
        gpu_direct_backend_destroy(direct_backend);
        cleanup();
        return 0;
    }
    if (rc != 0) {
        fprintf(stderr, "GPU_DIRECT write submit failed unexpectedly: rc=%d\n", rc);
        gpu_direct_backend_destroy(direct_backend);
        cleanup();
        return 1;
    }

    rc = wait_for_completion(&completion, "GPU_DIRECT write");
    if (rc != 0) {
        gpu_direct_backend_destroy(direct_backend);
        cleanup();
        return 1;
    }

    request = {};
    completion = {};
    request.opcode = BAM_NVMF_OP_FLUSH;
    request.nsid = ns_info.nsid;
    request.user_tag = 0x474450524f424532ULL;
    rc = bridge_queue_pair_submit(g_app.bridge, &request, &completion);
    if (rc != 0) {
        fprintf(stderr, "GPU_DIRECT flush submit failed: rc=%d\n", rc);
        gpu_direct_backend_destroy(direct_backend);
        cleanup();
        return 1;
    }

    rc = wait_for_completion(&completion, "GPU_DIRECT flush");
    if (rc != 0) {
        gpu_direct_backend_destroy(direct_backend);
        cleanup();
        return 1;
    }

    request = {};
    completion = {};
    request.opcode = BAM_NVMF_OP_READ;
    request.flags = BAM_NVMF_DESC_F_USE_GPU_BUFFER;
    request.nsid = ns_info.nsid;
    request.slba = g_app.lba;
    request.nlb = g_app.lba_count;
    request.buffer_id = DIRECT_READ_BUFFER_ID;
    request.buffer_offset = 0;
    request.byte_size = byte_size;
    request.user_tag = 0x474450524f424533ULL;
    rc = bridge_queue_pair_submit(g_app.bridge, &request, &completion);
    if (rc != 0) {
        fprintf(stderr, "GPU_DIRECT read submit failed: rc=%d\n", rc);
        gpu_direct_backend_destroy(direct_backend);
        cleanup();
        return 1;
    }

    rc = wait_for_completion(&completion, "GPU_DIRECT read");
    if (rc != 0) {
        gpu_direct_backend_destroy(direct_backend);
        cleanup();
        return 1;
    }

    if (cudaMemcpy(read_verify.data(),
                   read_buffer.ptr,
                   static_cast<size_t>(byte_size),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        fprintf(stderr, "Failed to copy GPU_DIRECT read buffer back to host.\n");
        gpu_direct_backend_destroy(direct_backend);
        cleanup();
        return 1;
    }

    if (read_verify != write_verify) {
        fprintf(stderr, "GPU_DIRECT verify failed: read data does not match write data.\n");
        gpu_direct_backend_destroy(direct_backend);
        cleanup();
        return 1;
    }

    printf("GPU_DIRECT probe result: direct submit path is active and data verify passed.\n");
    gpu_direct_backend_destroy(direct_backend);
    cleanup();
    return 0;
}
