#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "spdk_initiator_context.h"

#include <pthread.h>
#include <sched.h>

static char *
spdk_initiator_single_cpu_mask(int cpu)
{
	static const char hex[] = "0123456789abcdef";
	size_t digits;
	char *mask;

	if (cpu < 0) {
		return NULL;
	}

	digits = (size_t)cpu / 4 + 1;
	mask = calloc(digits + 3, 1);
	if (mask == NULL) {
		return NULL;
	}

	mask[0] = '0';
	mask[1] = 'x';
	memset(mask + 2, '0', digits);
	mask[2 + digits] = '\0';
	mask[2 + digits - 1 - ((size_t)cpu / 4)] = hex[1U << (cpu % 4)];
	return mask;
}

struct spdk_initiator_context {
	struct spdk_nvme_transport_id trid;
	struct spdk_nvme_ctrlr *ctrlr;
	struct spdk_nvme_ns *ns;
	uint32_t nsid;
	bool env_initialized;
};

static void
spdk_initiator_context_reset_ctrlr(struct spdk_initiator_context *ctx)
{
	if (ctx->ctrlr != NULL) {
		spdk_nvme_detach(ctx->ctrlr);
	}

	ctx->ctrlr = NULL;
	ctx->ns = NULL;
	ctx->nsid = 0;
	memset(&ctx->trid, 0, sizeof(ctx->trid));
}

int
spdk_initiator_context_create(struct spdk_initiator_context **ctx,
			      const struct spdk_initiator_opts *opts)
{
	struct spdk_initiator_context *new_ctx;
	struct spdk_env_opts env_opts = {};
	cpu_set_t allowed_cpus;
	char *core_mask = NULL;
	int affinity_saved = 0;
	int current_cpu;
	int env_rc;

	if (ctx == NULL) {
		return -EINVAL;
	}

	new_ctx = calloc(1, sizeof(*new_ctx));
	if (new_ctx == NULL) {
		return -ENOMEM;
	}

	env_opts.opts_size = sizeof(env_opts);
	spdk_env_opts_init(&env_opts);
	env_opts.name = (opts != NULL && opts->name != NULL) ? opts->name : "spdk_initiator";

	/*
	 * SPDK/DPDK pins the calling thread to its main lcore.  Preserve the
	 * affinity selected by the application and restore it after EAL setup so
	 * subsequently-created application threads do not inherit SPDK's default
	 * CPU 0 affinity.  Use the current CPU as the one and only EAL lcore; the
	 * page-cache service deliberately reserves that physical core for the
	 * main/CUDA thread.
	 */
	if (pthread_getaffinity_np(pthread_self(), sizeof(allowed_cpus),
				   &allowed_cpus) == 0) {
		affinity_saved = 1;
		current_cpu = sched_getcpu();
		if (current_cpu < 0 || current_cpu >= CPU_SETSIZE ||
		    !CPU_ISSET(current_cpu, &allowed_cpus)) {
			for (current_cpu = 0; current_cpu < CPU_SETSIZE; ++current_cpu) {
				if (CPU_ISSET(current_cpu, &allowed_cpus)) {
					break;
				}
			}
		}
		if (current_cpu < CPU_SETSIZE) {
			core_mask = spdk_initiator_single_cpu_mask(current_cpu);
			env_opts.core_mask = core_mask;
		}
	}

	if (opts != NULL) {
		if (opts->mem_size_mb > 0) {
			env_opts.mem_size = opts->mem_size_mb;
		}
		if (opts->shm_id >= 0) {
			env_opts.shm_id = opts->shm_id;
		}
		env_opts.hugepage_single_segments = opts->hugepage_single_segments;
	}

	env_rc = spdk_env_init(&env_opts);
	if (affinity_saved &&
	    pthread_setaffinity_np(pthread_self(), sizeof(allowed_cpus),
				   &allowed_cpus) != 0) {
		fprintf(stderr, "spdk initiator: failed to restore caller CPU affinity\n");
	}
	free(core_mask);

	if (env_rc < 0) {
		free(new_ctx);
		return -ENOMEM;
	}

	new_ctx->env_initialized = true;
	*ctx = new_ctx;
	return 0;
}

void
spdk_initiator_context_destroy(struct spdk_initiator_context *ctx)
{
	if (ctx == NULL) {
		return;
	}

	spdk_initiator_context_reset_ctrlr(ctx);

	if (ctx->env_initialized) {
		spdk_env_fini();
	}

	free(ctx);
}

int
spdk_initiator_context_connect(struct spdk_initiator_context *ctx,
			       const struct spdk_nvme_transport_id *trid)
{
	if (ctx == NULL || trid == NULL) {
		return -EINVAL;
	}

	spdk_initiator_context_reset_ctrlr(ctx);
	ctx->trid = *trid;
	ctx->ctrlr = spdk_nvme_connect(&ctx->trid, NULL, 0);
	if (ctx->ctrlr == NULL) {
		return -ENODEV;
	}

	return 0;
}

int
spdk_initiator_context_select_namespace(struct spdk_initiator_context *ctx,
				        uint32_t requested_nsid)
{
	uint32_t nsid;

	if (ctx == NULL || ctx->ctrlr == NULL) {
		return -ENODEV;
	}

	ctx->ns = NULL;
	ctx->nsid = 0;

	if (requested_nsid != 0) {
		ctx->ns = spdk_nvme_ctrlr_get_ns(ctx->ctrlr, requested_nsid);
		if (ctx->ns == NULL || !spdk_nvme_ns_is_active(ctx->ns)) {
			ctx->ns = NULL;
			return -ENODEV;
		}

		ctx->nsid = requested_nsid;
		return 0;
	}

	for (nsid = spdk_nvme_ctrlr_get_first_active_ns(ctx->ctrlr); nsid != 0;
	     nsid = spdk_nvme_ctrlr_get_next_active_ns(ctx->ctrlr, nsid)) {
		ctx->ns = spdk_nvme_ctrlr_get_ns(ctx->ctrlr, nsid);
		if (ctx->ns != NULL && spdk_nvme_ns_is_active(ctx->ns)) {
			ctx->nsid = nsid;
			return 0;
		}
	}

	return -ENODEV;
}

int
spdk_initiator_context_get_namespace_info(const struct spdk_initiator_context *ctx,
					  struct spdk_initiator_namespace_info *info)
{
	if (ctx == NULL || info == NULL || ctx->ns == NULL) {
		return -ENODEV;
	}

	info->nsid = spdk_nvme_ns_get_id(ctx->ns);
	info->sector_size = spdk_nvme_ns_get_sector_size(ctx->ns);
	info->num_sectors = spdk_nvme_ns_get_num_sectors(ctx->ns);
	return 0;
}

int
spdk_initiator_context_validate_range(const struct spdk_initiator_context *ctx,
				      uint64_t lba,
				      uint32_t lba_count)
{
	uint64_t num_sectors;

	if (ctx == NULL || ctx->ns == NULL) {
		return -ENODEV;
	}

	if (lba_count == 0) {
		return -EINVAL;
	}

	num_sectors = spdk_nvme_ns_get_num_sectors(ctx->ns);
	if (lba >= num_sectors || lba_count > num_sectors - lba) {
		return -ERANGE;
	}

	return 0;
}

int
spdk_initiator_context_alloc_io_qpair(struct spdk_initiator_context *ctx,
				      uint32_t queue_depth,
				      uint32_t queue_requests,
				      struct spdk_nvme_qpair **qpair)
{
	struct spdk_nvme_io_qpair_opts opts = {};

	if (ctx == NULL || qpair == NULL || ctx->ctrlr == NULL) {
		return -EINVAL;
	}

	if (queue_depth == 0 || queue_requests < queue_depth) {
		return -EINVAL;
	}

	spdk_nvme_ctrlr_get_default_io_qpair_opts(ctx->ctrlr, &opts, sizeof(opts));
	opts.io_queue_size = queue_depth;
	opts.io_queue_requests = queue_requests;

	*qpair = spdk_nvme_ctrlr_alloc_io_qpair(ctx->ctrlr, &opts, sizeof(opts));
	return *qpair == NULL ? -ENOMEM : 0;
}

void
spdk_initiator_context_free_io_qpair(struct spdk_nvme_qpair **qpair)
{
	if (qpair == NULL || *qpair == NULL) {
		return;
	}

	spdk_nvme_ctrlr_free_io_qpair(*qpair);
	*qpair = NULL;
}

int
spdk_initiator_context_process_admin(struct spdk_initiator_context *ctx)
{
	if (ctx == NULL || ctx->ctrlr == NULL) {
		return -ENODEV;
	}

	return spdk_nvme_ctrlr_process_admin_completions(ctx->ctrlr);
}

int
spdk_initiator_context_process_io(struct spdk_nvme_qpair *qpair)
{
	if (qpair == NULL) {
		return -EINVAL;
	}

	return spdk_nvme_qpair_process_completions(qpair, 0);
}

struct spdk_nvme_ctrlr *
spdk_initiator_context_get_ctrlr(struct spdk_initiator_context *ctx)
{
	return ctx == NULL ? NULL : ctx->ctrlr;
}

struct spdk_nvme_ns *
spdk_initiator_context_get_ns(struct spdk_initiator_context *ctx)
{
	return ctx == NULL ? NULL : ctx->ns;
}

uint32_t
spdk_initiator_context_get_selected_nsid(const struct spdk_initiator_context *ctx)
{
	return ctx == NULL ? 0 : ctx->nsid;
}

const struct spdk_nvme_ctrlr_data *
spdk_initiator_context_get_ctrlr_data(const struct spdk_initiator_context *ctx)
{
	if (ctx == NULL || ctx->ctrlr == NULL) {
		return NULL;
	}

	return spdk_nvme_ctrlr_get_data(ctx->ctrlr);
}

void
spdk_initiator_completion_reset(struct spdk_initiator_completion *completion)
{
	if (completion == NULL) {
		return;
	}

	memset(completion, 0, sizeof(*completion));
}

void
spdk_initiator_completion_cb(void *arg, const struct spdk_nvme_cpl *cpl)
{
	struct spdk_initiator_completion *completion = arg;

	if (completion == NULL || cpl == NULL) {
		return;
	}

	completion->done = true;
	completion->cpl = *cpl;
	completion->status = spdk_nvme_cpl_is_error(cpl) ? -EIO : 0;
}

int
spdk_initiator_wait_for_admin(struct spdk_initiator_context *ctx,
			      struct spdk_initiator_completion *completion,
			      const char *op_name)
{
	int rc;

	if (ctx == NULL || completion == NULL || op_name == NULL) {
		return -EINVAL;
	}

	while (!completion->done) {
		rc = spdk_initiator_context_process_admin(ctx);
		if (rc < 0) {
			fprintf(stderr, "%s: admin completion polling failed: %d\n", op_name, rc);
			return rc;
		}
	}

	if (completion->status != 0) {
		fprintf(stderr, "%s failed: %s\n", op_name,
			spdk_nvme_cpl_get_status_string(&completion->cpl.status));
	}

	return completion->status;
}

int
spdk_initiator_wait_for_io(struct spdk_nvme_qpair *qpair,
			   struct spdk_initiator_completion *completion,
			   const char *op_name)
{
	int rc;

	if (qpair == NULL || completion == NULL || op_name == NULL) {
		return -EINVAL;
	}

	while (!completion->done) {
		rc = spdk_initiator_context_process_io(qpair);
		if (rc < 0) {
			fprintf(stderr, "%s: completion polling failed: %d\n", op_name, rc);
			return rc;
		}
	}

	if (completion->status != 0) {
		spdk_nvme_qpair_print_completion(qpair, &completion->cpl);
		fprintf(stderr, "%s failed: %s\n", op_name,
			spdk_nvme_cpl_get_status_string(&completion->cpl.status));
	}

	return completion->status;
}
