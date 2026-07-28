#include "spdk/stdinc.h"

#include "spdk/log.h"
#include "spdk/nvme_spec.h"

#include "nvmf_bridge.h"

#define DEFAULT_LBA 0
#define DEFAULT_LBA_COUNT 1
#define WRITE_BUFFER_ID 1
#define READ_BUFFER_ID 2
#define RAW_READ_BUFFER_ID 3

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
wait_for_bridge_completion(GpuCompletionDesc *completion, const char *op_name)
{
    uint32_t completed = 0;
    int rc;

    while ((completion->flags & BAM_NVMF_CPL_F_DONE) == 0) {
        rc = bridge_queue_pair_poll_complete(g_app.bridge, 0, &completed);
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

static int
submit_bridge_request(const GpuIoDesc *request, GpuCompletionDesc *completion, const char *op_name)
{
    int rc;

    rc = bridge_queue_pair_submit(g_app.bridge, request, completion);
    if (rc != 0) {
        fprintf(stderr, "%s submit failed: %d\n", op_name, rc);
        return rc;
    }

    return wait_for_bridge_completion(completion, op_name);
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
        .name = "spdk_nvmf_bridge_smoke",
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
    GpuIoDesc request = {};
    GpuCompletionDesc completion = {};
    void *write_buf = NULL;
    void *read_buf = NULL;
    void *raw_read_buf = NULL;
    uint64_t byte_size;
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
    memset(&completion, 0, sizeof(completion));
    rc = submit_bridge_request(&request, &completion, "bridge write");
    if (rc != 0) {
        goto out;
    }
    printf("Bridge write ok: lba=%" PRIu64 " count=%" PRIu32 "\n", g_app.lba, g_app.lba_count);

    request = (GpuIoDesc){
        .opcode = BAM_NVMF_OP_FLUSH,
        .nsid = ns_info.nsid,
        .user_tag = 2,
    };
    memset(&completion, 0, sizeof(completion));
    rc = submit_bridge_request(&request, &completion, "bridge flush");
    if (rc != 0) {
        goto out;
    }
    printf("Bridge flush ok\n");

    memset(read_buf, 0, byte_size);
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
    memset(&completion, 0, sizeof(completion));
    rc = submit_bridge_request(&request, &completion, "bridge read");
    if (rc != 0) {
        goto out;
    }

    if (memcmp(write_buf, read_buf, byte_size) != 0) {
        fprintf(stderr, "Bridge read data does not match what was written.\n");
        rc = -EIO;
        goto out;
    }
    printf("Bridge read verify ok\n");

    memset(raw_read_buf, 0, byte_size);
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
    memset(&completion, 0, sizeof(completion));
    rc = submit_bridge_request(&request, &completion, "bridge raw read");
    if (rc != 0) {
        goto out;
    }

    if (memcmp(read_buf, raw_read_buf, byte_size) != 0) {
        fprintf(stderr, "Bridge raw read data does not match regular read data.\n");
        rc = -EIO;
        goto out;
    }
    printf("Bridge raw read verify ok\n");
    printf("Bridge smoke test passed.\n");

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
