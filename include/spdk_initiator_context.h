#ifndef BAM_SPDK_INITIATOR_CONTEXT_H
#define BAM_SPDK_INITIATOR_CONTEXT_H

#include "spdk/stdinc.h"
#include "spdk/env.h"
#include "spdk/nvme.h"

#ifdef __cplusplus
extern "C" {
#endif

struct spdk_initiator_opts {
	const char *name;
	int shm_id;
	int mem_size_mb;
	bool hugepage_single_segments;
};

struct spdk_initiator_namespace_info {
	uint32_t nsid;
	uint32_t sector_size;
	uint64_t num_sectors;
};

struct spdk_initiator_completion {
	bool done;
	int status;
	struct spdk_nvme_cpl cpl;
};

struct spdk_initiator_context;

int spdk_initiator_context_create(struct spdk_initiator_context **ctx,
				      const struct spdk_initiator_opts *opts);
void spdk_initiator_context_destroy(struct spdk_initiator_context *ctx);

int spdk_initiator_context_connect(struct spdk_initiator_context *ctx,
				       const struct spdk_nvme_transport_id *trid);
int spdk_initiator_context_select_namespace(struct spdk_initiator_context *ctx,
					        uint32_t requested_nsid);
int spdk_initiator_context_get_namespace_info(const struct spdk_initiator_context *ctx,
					       struct spdk_initiator_namespace_info *info);
int spdk_initiator_context_validate_range(const struct spdk_initiator_context *ctx,
					      uint64_t lba,
					      uint32_t lba_count);
int spdk_initiator_context_alloc_io_qpair(struct spdk_initiator_context *ctx,
					      uint32_t queue_depth,
					      uint32_t queue_requests,
					      struct spdk_nvme_qpair **qpair);
void spdk_initiator_context_free_io_qpair(struct spdk_nvme_qpair **qpair);
int spdk_initiator_context_process_admin(struct spdk_initiator_context *ctx);
int spdk_initiator_context_process_io(struct spdk_nvme_qpair *qpair);

struct spdk_nvme_ctrlr *spdk_initiator_context_get_ctrlr(struct spdk_initiator_context *ctx);
struct spdk_nvme_ns *spdk_initiator_context_get_ns(struct spdk_initiator_context *ctx);
uint32_t spdk_initiator_context_get_selected_nsid(const struct spdk_initiator_context *ctx);
const struct spdk_nvme_ctrlr_data *
spdk_initiator_context_get_ctrlr_data(const struct spdk_initiator_context *ctx);

void spdk_initiator_completion_reset(struct spdk_initiator_completion *completion);
void spdk_initiator_completion_cb(void *arg, const struct spdk_nvme_cpl *cpl);
int spdk_initiator_wait_for_admin(struct spdk_initiator_context *ctx,
				      struct spdk_initiator_completion *completion,
				      const char *op_name);
int spdk_initiator_wait_for_io(struct spdk_nvme_qpair *qpair,
				   struct spdk_initiator_completion *completion,
				   const char *op_name);

#ifdef __cplusplus
}
#endif

#endif
