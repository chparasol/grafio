#include "spdk/stdinc.h"

#include "spdk/log.h"
#include "spdk/nvme_spec.h"

#include "nvmf_bridge.h"

#define DEFAULT_LBA 0
#define DEFAULT_LBA_COUNT 1
#define WRITE_BUFFER_ID 1
#define READ_BUFFER_ID 2
#define RAW_READ_BUFFER_ID 3
#define REQUEST_RING_DEPTH 16
#define COMPLETION_RING_DEPTH 16
#define REQUEST_COUNT 4

struct app_context {
    struct spdk_nvme_transport_id trid;
    SpdkInitiatorContext *initiator;
    BridgeQueuePair *bridge;
    BufferRegistry *buffers;
    uint32_t nsid;
    uint64_t lba;
    uint32_t lba_count;
    int shm_id;
    int mem_size_mb;
    bool hugepage_single_segments;
    bool trid_specified;
};

static struct app_context g_app = {
    .nsid = 0,
    .lba = DEFAULT_LBA,
    .lba_count = DEFAULT_LBA_COUNT,
    .shm_id = -1,
    .mem_size_mb = 0,
    .hugepage_single_segments = false,
    .trid_specified = false,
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

    return (uint32_t)parsed;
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

    return (uint64_t)parsed;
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

    while ((op = getopt(argc, argv, "r:n:l:c:d:i:gL:h")) != -1) {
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
        case 'd':
            g_app.mem_size_mb = (int)parse_u32(optarg, "mem_size_mb");
            break;
        case 'i':
            g_app.shm_id = (int)parse_u32(optarg, "shm_id");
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

static void
fill_pattern(uint8_t *buf, size_t size)
{
    size_t i;

    for (i = 0; i < size; ++i) {
        buf[i] = (uint8_t)((i * 131u + 17u) & 0xffu);
    }
}

static int
register_buffer(uint32_t buffer_id, void *buffer, uint64_t length)
{
    BufferRegion region = {
        .buffer_id = buffer_id,
        .kind = BAM_NVMF_BUFFER_HOST_DMA,
        .host_addr = buffer,
        .device_addr = 0,
        .ioaddr = 0,
        .length = length,
    };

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

int
main(int argc, char **argv)
{
    struct spdk_initiator_opts initiator_opts = {
        .name = "spdk_nvmf_ring_smoke",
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
        .direct_ops = {0},
    };
    GpuIoDesc request_descs[REQUEST_RING_DEPTH] = {};
    GpuCompletionDesc completion_descs[COMPLETION_RING_DEPTH] = {};
    GpuRingState request_state = {};
    GpuRingState completion_state = {};
    GpuRingView request_ring = {};
    GpuRingView completion_ring = {};
    GpuIoDesc request = {};
    GpuCompletionDesc completion = {};
    void *write_buf = NULL;
    void *read_buf = NULL;
    void *raw_read_buf = NULL;
    uint64_t byte_size;
    uint32_t completions_seen = 0;
    bool write_done = false;
    bool flush_done = false;
    bool read_done = false;
    bool raw_read_done = false;
    int rc;

    rc = parse_args(argc, argv);
    if (rc != 0) {
        return rc;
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

    printf("Using namespace id=%u sector_size=%u num_sectors=%" PRIu64 "\n",
           ns_info.nsid, ns_info.sector_size, ns_info.num_sectors);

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

    rc = gpu_request_ring_init(&request_ring, request_descs, &request_state, REQUEST_RING_DEPTH);
    if (rc != 0) {
        fprintf(stderr, "gpu_request_ring_init failed: %d\n", rc);
        cleanup();
        return 1;
    }

    rc = gpu_completion_ring_init(&completion_ring, completion_descs, &completion_state, COMPLETION_RING_DEPTH);
    if (rc != 0) {
        fprintf(stderr, "gpu_completion_ring_init failed: %d\n", rc);
        cleanup();
        return 1;
    }

    rc = bridge_queue_pair_attach_rings(g_app.bridge, &request_ring, &completion_ring);
    if (rc != 0) {
        fprintf(stderr, "bridge_queue_pair_attach_rings failed: %d\n", rc);
        cleanup();
        return 1;
    }

    byte_size = (uint64_t)ns_info.sector_size * g_app.lba_count;
    write_buf = spdk_dma_zmalloc(byte_size, 0x1000, NULL);
    read_buf = spdk_dma_zmalloc(byte_size, 0x1000, NULL);
    raw_read_buf = spdk_dma_zmalloc(byte_size, 0x1000, NULL);
    if (write_buf == NULL || read_buf == NULL || raw_read_buf == NULL) {
        fprintf(stderr, "DMA buffer allocation failed.\n");
        rc = 1;
        goto out;
    }

    rc = register_buffer(WRITE_BUFFER_ID, write_buf, byte_size);
    if (rc != 0) {
        fprintf(stderr, "register write buffer failed: %d\n", rc);
        goto out;
    }

    rc = register_buffer(READ_BUFFER_ID, read_buf, byte_size);
    if (rc != 0) {
        fprintf(stderr, "register read buffer failed: %d\n", rc);
        goto out;
    }

    rc = register_buffer(RAW_READ_BUFFER_ID, raw_read_buf, byte_size);
    if (rc != 0) {
        fprintf(stderr, "register raw-read buffer failed: %d\n", rc);
        goto out;
    }

    fill_pattern(write_buf, byte_size);
    memset(read_buf, 0, byte_size);
    memset(raw_read_buf, 0, byte_size);

    request = (GpuIoDesc){
        .opcode = BAM_NVMF_OP_WRITE,
        .flags = BAM_NVMF_DESC_F_USE_HOST_BUFFER,
        .nsid = ns_info.nsid,
        .slba = g_app.lba,
        .nlb = g_app.lba_count,
        .buffer_id = WRITE_BUFFER_ID,
        .buffer_offset = 0,
        .byte_size = byte_size,
        .user_tag = 1,
    };
    rc = gpu_request_ring_push(&request_ring, &request);
    if (rc != 0) {
        fprintf(stderr, "push write request failed: %d\n", rc);
        goto out;
    }

    request = (GpuIoDesc){
        .opcode = BAM_NVMF_OP_FLUSH,
        .nsid = ns_info.nsid,
        .user_tag = 2,
    };
    rc = gpu_request_ring_push(&request_ring, &request);
    if (rc != 0) {
        fprintf(stderr, "push flush request failed: %d\n", rc);
        goto out;
    }

    request = (GpuIoDesc){
        .opcode = BAM_NVMF_OP_READ,
        .flags = BAM_NVMF_DESC_F_USE_HOST_BUFFER,
        .nsid = ns_info.nsid,
        .slba = g_app.lba,
        .nlb = g_app.lba_count,
        .buffer_id = READ_BUFFER_ID,
        .buffer_offset = 0,
        .byte_size = byte_size,
        .user_tag = 3,
    };
    rc = gpu_request_ring_push(&request_ring, &request);
    if (rc != 0) {
        fprintf(stderr, "push read request failed: %d\n", rc);
        goto out;
    }

    request = (GpuIoDesc){
        .opcode = BAM_NVMF_OP_IO_RAW,
        .flags = BAM_NVMF_DESC_F_USE_HOST_BUFFER,
        .nsid = ns_info.nsid,
        .slba = g_app.lba,
        .nlb = g_app.lba_count,
        .buffer_id = RAW_READ_BUFFER_ID,
        .buffer_offset = 0,
        .byte_size = byte_size,
        .user_tag = 4,
        .raw_cdw0 = SPDK_NVME_OPC_READ,
    };
    rc = gpu_request_ring_push(&request_ring, &request);
    if (rc != 0) {
        fprintf(stderr, "push raw-read request failed: %d\n", rc);
        goto out;
    }

    while (completions_seen < REQUEST_COUNT) {
        uint32_t submitted = 0;
        uint32_t completed = 0;

        rc = bridge_queue_pair_service(g_app.bridge, REQUEST_COUNT, REQUEST_COUNT, &submitted, &completed);
        if (rc != 0) {
            fprintf(stderr, "bridge_queue_pair_service failed: %d\n", rc);
            goto out;
        }

        while (gpu_completion_ring_pop(&completion_ring, &completion) == 0) {
            if (completion.status_code != 0) {
                fprintf(stderr, "completion user_tag=%" PRIu64 " failed: status=%d nvme_status=0x%x\n",
                        completion.user_tag, completion.status_code, completion.nvme_status);
                rc = completion.status_code;
                goto out;
            }

            switch (completion.user_tag) {
            case 1:
                write_done = true;
                printf("Ring write ok: lba=%" PRIu64 " count=%" PRIu32 "\n", g_app.lba, g_app.lba_count);
                break;
            case 2:
                flush_done = true;
                printf("Ring flush ok\n");
                break;
            case 3:
                read_done = true;
                printf("Ring read completion ok\n");
                break;
            case 4:
                raw_read_done = true;
                printf("Ring raw read completion ok\n");
                break;
            default:
                fprintf(stderr, "Unexpected completion user_tag=%" PRIu64 "\n", completion.user_tag);
                rc = -EINVAL;
                goto out;
            }

            completions_seen++;
        }
    }

    if (!write_done || !flush_done || !read_done || !raw_read_done) {
        fprintf(stderr, "Missing expected completions.\n");
        rc = -EIO;
        goto out;
    }

    if (memcmp(write_buf, read_buf, byte_size) != 0) {
        fprintf(stderr, "Ring read data does not match what was written.\n");
        rc = -EIO;
        goto out;
    }
    printf("Ring read verify ok\n");

    if (memcmp(read_buf, raw_read_buf, byte_size) != 0) {
        fprintf(stderr, "Ring raw read data does not match regular read data.\n");
        rc = -EIO;
        goto out;
    }
    printf("Ring raw read verify ok\n");

    if (gpu_ring_count(&request_ring) != 0 || gpu_ring_count(&completion_ring) != 0) {
        fprintf(stderr, "Ring count is not zero after completion drain.\n");
        rc = -EIO;
        goto out;
    }

    printf("Ring smoke test passed.\n");

out:
    if (write_buf != NULL) {
        spdk_dma_free(write_buf);
    }
    if (read_buf != NULL) {
        spdk_dma_free(read_buf);
    }
    if (raw_read_buf != NULL) {
        spdk_dma_free(raw_read_buf);
    }

    cleanup();
    return rc == 0 ? 0 : 1;
}
