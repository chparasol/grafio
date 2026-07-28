#include "spdk/stdinc.h"

#include "spdk/log.h"
#include "spdk/nvme_spec.h"

#include "spdk_initiator_context.h"

#define DEFAULT_LBA 0
#define DEFAULT_LBA_COUNT 1

struct app_context {
	struct spdk_nvme_transport_id trid;
	struct spdk_initiator_context *initiator;
	struct spdk_nvme_qpair *qpair;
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
	printf("\n");
	printf("transport ID examples:\n");
	printf("  RDMA: trtype:RDMA adrfam:IPv4 traddr:10.0.0.2 trsvcid:4420 subnqn:nqn.2016-06.io.spdk:cnode1\n");
	printf("  TCP : trtype:TCP  adrfam:IPv4 traddr:10.0.0.2 trsvcid:4420 subnqn:nqn.2016-06.io.spdk:cnode1\n");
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

static int
connect_controller(void)
{
	const struct spdk_nvme_ctrlr_data *cdata;
	int rc;

	printf("Connecting to %s %s %s\n", g_app.trid.trstring, g_app.trid.traddr, g_app.trid.subnqn);
	rc = spdk_initiator_context_connect(g_app.initiator, &g_app.trid);
	if (rc != 0) {
		fprintf(stderr, "spdk_nvme_connect failed.\n");
		return rc;
	}

	cdata = spdk_initiator_context_get_ctrlr_data(g_app.initiator);
	printf("Connected controller model=%-20.20s serial=%-20.20s\n", cdata->mn, cdata->sn);
	return 0;
}

static int
select_namespace(void)
{
	int rc;

	rc = spdk_initiator_context_select_namespace(g_app.initiator, g_app.nsid);
	if (rc != 0) {
		if (g_app.nsid != 0) {
			fprintf(stderr, "Namespace %u is not active.\n", g_app.nsid);
		} else {
			fprintf(stderr, "No active namespace found.\n");
		}
		return rc;
	}

	g_app.nsid = spdk_initiator_context_get_selected_nsid(g_app.initiator);
	return 0;
}

static int
verify_namespace_geometry(void)
{
	struct spdk_initiator_namespace_info info = {};
	int rc;

	rc = spdk_initiator_context_get_namespace_info(g_app.initiator, &info);
	if (rc != 0) {
		fprintf(stderr, "No active namespace found.\n");
		return rc;
	}

	rc = spdk_initiator_context_validate_range(g_app.initiator, g_app.lba, g_app.lba_count);
	if (rc != 0) {
		fprintf(stderr,
			"Requested range lba=%" PRIu64 " count=%" PRIu32 " exceeds namespace size=%" PRIu64 " sectors.\n",
			g_app.lba, g_app.lba_count, info.num_sectors);
		return rc;
	}

	printf("Using namespace id=%u sector_size=%u num_sectors=%" PRIu64 "\n",
	       info.nsid, info.sector_size, info.num_sectors);
	return 0;
}

static int
run_admin_identify(void)
{
	struct spdk_nvme_ctrlr_data *identify = NULL;
	const struct spdk_nvme_ctrlr_data *ctrlr_data;
	struct spdk_nvme_cmd cmd = {};
	struct spdk_initiator_completion completion = {};
	struct spdk_nvme_ctrlr *ctrlr;
	int rc;

	ctrlr = spdk_initiator_context_get_ctrlr(g_app.initiator);
	identify = spdk_dma_zmalloc(sizeof(*identify), 4096, NULL);
	if (identify == NULL) {
		fprintf(stderr, "admin identify buffer allocation failed.\n");
		return -ENOMEM;
	}

	cmd.opc = SPDK_NVME_OPC_IDENTIFY;
	cmd.cdw10 = SPDK_NVME_IDENTIFY_CTRLR;

	spdk_initiator_completion_reset(&completion);
	rc = spdk_nvme_ctrlr_cmd_admin_raw(ctrlr, &cmd, identify, sizeof(*identify),
					   spdk_initiator_completion_cb, &completion);
	if (rc != 0) {
		fprintf(stderr, "spdk_nvme_ctrlr_cmd_admin_raw(identify controller) failed: %d\n", rc);
		spdk_dma_free(identify);
		return rc;
	}

	rc = spdk_initiator_wait_for_admin(g_app.initiator, &completion, "admin identify controller");
	if (rc == 0) {
		ctrlr_data = spdk_initiator_context_get_ctrlr_data(g_app.initiator);
		printf("Admin raw identify ok: model=%-20.20s serial=%-20.20s\n", identify->mn, identify->sn);
		if (strncmp((const char *)identify->sn, (const char *)ctrlr_data->sn, sizeof(identify->sn)) != 0) {
			fprintf(stderr, "Admin identify serial does not match cached controller data.\n");
			rc = -EIO;
		}
	}

	spdk_dma_free(identify);
	return rc;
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
run_write(void *write_buf, uint64_t byte_size)
{
	struct spdk_initiator_completion completion = {};
	struct spdk_nvme_ns *ns;
	int rc;

	ns = spdk_initiator_context_get_ns(g_app.initiator);
	fill_pattern(write_buf, byte_size);

	spdk_initiator_completion_reset(&completion);
	rc = spdk_nvme_ns_cmd_write(ns, g_app.qpair, write_buf, g_app.lba, g_app.lba_count,
				    spdk_initiator_completion_cb, &completion, 0);
	if (rc != 0) {
		fprintf(stderr, "spdk_nvme_ns_cmd_write failed: %d\n", rc);
		return rc;
	}

	rc = spdk_initiator_wait_for_io(g_app.qpair, &completion, "write");
	if (rc == 0) {
		printf("Write ok: lba=%" PRIu64 " count=%" PRIu32 "\n", g_app.lba, g_app.lba_count);
	}

	return rc;
}

static int
run_flush(void)
{
	struct spdk_initiator_completion completion = {};
	struct spdk_nvme_ns *ns;
	int rc;

	ns = spdk_initiator_context_get_ns(g_app.initiator);
	spdk_initiator_completion_reset(&completion);
	rc = spdk_nvme_ns_cmd_flush(ns, g_app.qpair, spdk_initiator_completion_cb, &completion);
	if (rc != 0) {
		fprintf(stderr, "spdk_nvme_ns_cmd_flush failed: %d\n", rc);
		return rc;
	}

	rc = spdk_initiator_wait_for_io(g_app.qpair, &completion, "flush");
	if (rc == 0) {
		printf("Flush ok\n");
	}

	return rc;
}

static int
run_read_and_compare(void *write_buf, void *read_buf, uint64_t byte_size)
{
	struct spdk_initiator_completion completion = {};
	struct spdk_nvme_ns *ns;
	int rc;

	ns = spdk_initiator_context_get_ns(g_app.initiator);
	memset(read_buf, 0, byte_size);

	spdk_initiator_completion_reset(&completion);
	rc = spdk_nvme_ns_cmd_read(ns, g_app.qpair, read_buf, g_app.lba, g_app.lba_count,
				   spdk_initiator_completion_cb, &completion, 0);
	if (rc != 0) {
		fprintf(stderr, "spdk_nvme_ns_cmd_read failed: %d\n", rc);
		return rc;
	}

	rc = spdk_initiator_wait_for_io(g_app.qpair, &completion, "read");
	if (rc != 0) {
		return rc;
	}

	if (memcmp(write_buf, read_buf, byte_size) != 0) {
		fprintf(stderr, "Read data does not match what was written.\n");
		return -EIO;
	}

	printf("Read verify ok\n");
	return 0;
}

static int
run_raw_io_read_and_compare(void *read_buf, void *raw_read_buf, uint64_t byte_size)
{
	struct spdk_nvme_cmd cmd = {};
	struct spdk_initiator_completion completion = {};
	struct spdk_nvme_ctrlr *ctrlr;
	struct spdk_nvme_ns *ns;
	int rc;

	ctrlr = spdk_initiator_context_get_ctrlr(g_app.initiator);
	ns = spdk_initiator_context_get_ns(g_app.initiator);
	memset(raw_read_buf, 0, byte_size);

	cmd.opc = SPDK_NVME_OPC_READ;
	cmd.nsid = spdk_nvme_ns_get_id(ns);
	cmd.cdw10 = (uint32_t)(g_app.lba & 0xffffffffu);
	cmd.cdw11 = (uint32_t)(g_app.lba >> 32);
	cmd.cdw12 = g_app.lba_count - 1;

	spdk_initiator_completion_reset(&completion);
	rc = spdk_nvme_ctrlr_cmd_io_raw(ctrlr, g_app.qpair, &cmd, raw_read_buf,
					(uint32_t)byte_size, spdk_initiator_completion_cb, &completion);
	if (rc != 0) {
		fprintf(stderr, "spdk_nvme_ctrlr_cmd_io_raw(read) failed: %d\n", rc);
		return rc;
	}

	rc = spdk_initiator_wait_for_io(g_app.qpair, &completion, "raw read");
	if (rc != 0) {
		return rc;
	}

	if (memcmp(read_buf, raw_read_buf, byte_size) != 0) {
		fprintf(stderr, "Raw read data does not match regular read data.\n");
		return -EIO;
	}

	printf("Raw I/O read verify ok\n");
	return 0;
}

static void
cleanup(void)
{
	spdk_initiator_context_free_io_qpair(&g_app.qpair);
	spdk_initiator_context_destroy(g_app.initiator);
	g_app.initiator = NULL;
}

int
main(int argc, char **argv)
{
	struct spdk_initiator_opts initiator_opts = {
		.name = "spdk_nvmf_smoke",
		.shm_id = -1,
		.mem_size_mb = 0,
		.hugepage_single_segments = false,
	};
	struct spdk_initiator_namespace_info ns_info = {};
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

	rc = connect_controller();
	if (rc != 0) {
		cleanup();
		return 1;
	}

	rc = select_namespace();
	if (rc != 0) {
		cleanup();
		return 1;
	}

	rc = verify_namespace_geometry();
	if (rc != 0) {
		cleanup();
		return 1;
	}

	rc = spdk_initiator_context_alloc_io_qpair(g_app.initiator,
						       256,
						       512,
						       &g_app.qpair);
	if (rc != 0) {
		fprintf(stderr, "spdk_nvme_ctrlr_alloc_io_qpair failed.\n");
		cleanup();
		return 1;
	}

	rc = spdk_initiator_context_get_namespace_info(g_app.initiator, &ns_info);
	if (rc != 0) {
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

	rc = run_admin_identify();
	if (rc != 0) {
		goto out;
	}

	rc = run_write(write_buf, byte_size);
	if (rc != 0) {
		goto out;
	}

	rc = run_flush();
	if (rc != 0) {
		goto out;
	}

	rc = run_read_and_compare(write_buf, read_buf, byte_size);
	if (rc != 0) {
		goto out;
	}

	rc = run_raw_io_read_and_compare(read_buf, raw_read_buf, byte_size);
	if (rc != 0) {
		goto out;
	}

	printf("Smoke test passed.\n");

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
