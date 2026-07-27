#include "nvmf_gpu_direct.h"

#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <infiniband/verbs.h>

#include <gdrapi.h>

#include "spdk/dma.h"
#include "spdk/nvme.h"
#include "spdk/nvme_spec.h"

#define BAM_NVMF_GPU_DIRECT_PAGE_BYTES (64ULL * 1024ULL)
#define BAM_NVMF_GPU_DIRECT_DOMAIN_ID "BAM_GPU_DIRECT"
#define BAM_NVMF_GPU_DIRECT_DOMAIN_TYPE SPDK_DMA_DEVICE_TYPE_RDMA
#define BAM_NVMF_GPU_DIRECT_MR_ACCESS \
    (IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE)

struct gpu_direct_mr_cache_entry {
    void *pd;
    struct ibv_mr *mr;
};

struct gpu_direct_mapping {
    uint32_t buffer_id;
    uint64_t device_addr;
    uint64_t length;
    uint64_t aligned_device_addr;
    uint64_t aligned_length;
    void *bar_ptr;
    gdr_mh_t mh;
    bool pinned;
    bool mapped;
    struct gpu_direct_mr_cache_entry *mr_cache;
    uint32_t mr_count;
    uint32_t mr_capacity;
};

struct GpuDirectBackend {
    gdr_t gdr;
    pthread_mutex_t lock;
    struct spdk_memory_domain *domain;
    struct gpu_direct_mapping *mappings;
    uint32_t mapping_count;
    uint32_t mapping_capacity;
};

struct gpu_direct_submit_ctx {
    GpuDirectBackend *backend;
    BufferRegion region;
    struct spdk_initiator_completion *completion;
    uint64_t request_device_addr;
    uint32_t request_bytes;
    uint32_t next_offset;
    struct spdk_nvme_ns_cmd_ext_io_opts ext_opts;
};

static bool g_gpu_direct_backend_mode_logged = false;

static uint64_t
gpu_direct_align_down(uint64_t value)
{
    return value & ~(BAM_NVMF_GPU_DIRECT_PAGE_BYTES - 1);
}

static uint64_t
gpu_direct_align_up(uint64_t value)
{
    return (value + BAM_NVMF_GPU_DIRECT_PAGE_BYTES - 1) & ~(BAM_NVMF_GPU_DIRECT_PAGE_BYTES - 1);
}

static int
gpu_direct_backend_reserve_mappings(GpuDirectBackend *backend, uint32_t min_capacity)
{
    struct gpu_direct_mapping *new_mappings;
    uint32_t new_capacity;

    if (backend->mapping_capacity >= min_capacity) {
        return 0;
    }

    new_capacity = backend->mapping_capacity == 0 ? 8 : backend->mapping_capacity;
    while (new_capacity < min_capacity) {
        new_capacity *= 2;
    }

    new_mappings = realloc(backend->mappings, new_capacity * sizeof(*new_mappings));
    if (new_mappings == NULL) {
        return -ENOMEM;
    }

    backend->mappings = new_mappings;
    backend->mapping_capacity = new_capacity;
    return 0;
}

static int
gpu_direct_mapping_reserve_mrs(struct gpu_direct_mapping *mapping, uint32_t min_capacity)
{
    struct gpu_direct_mr_cache_entry *new_entries;
    uint32_t new_capacity;

    if (mapping->mr_capacity >= min_capacity) {
        return 0;
    }

    new_capacity = mapping->mr_capacity == 0 ? 4 : mapping->mr_capacity;
    while (new_capacity < min_capacity) {
        new_capacity *= 2;
    }

    new_entries = realloc(mapping->mr_cache, new_capacity * sizeof(*new_entries));
    if (new_entries == NULL) {
        return -ENOMEM;
    }

    mapping->mr_cache = new_entries;
    mapping->mr_capacity = new_capacity;
    return 0;
}

static void
gpu_direct_backend_release_mapping(GpuDirectBackend *backend, struct gpu_direct_mapping *mapping)
{
    uint32_t i;

    if (backend == NULL || mapping == NULL) {
        return;
    }

    for (i = 0; i < mapping->mr_count; ++i) {
        if (mapping->mr_cache[i].mr != NULL) {
            ibv_dereg_mr(mapping->mr_cache[i].mr);
        }
    }

    free(mapping->mr_cache);
    mapping->mr_cache = NULL;
    mapping->mr_count = 0;
    mapping->mr_capacity = 0;

    if (mapping->mapped) {
        gdr_unmap(backend->gdr, mapping->mh, mapping->bar_ptr, mapping->aligned_length);
    }

    if (mapping->pinned) {
        gdr_unpin_buffer(backend->gdr, mapping->mh);
    }

    memset(mapping, 0, sizeof(*mapping));
}

static int
gpu_direct_backend_create_mapping_locked(GpuDirectBackend *backend,
                                         const BufferRegion *region,
                                         struct gpu_direct_mapping **mapping_out)
{
    struct gpu_direct_mapping mapping = {};
    uint64_t mapping_end;
    int rc;

    if (backend == NULL || region == NULL || mapping_out == NULL) {
        return -EINVAL;
    }

    mapping.buffer_id = region->buffer_id;
    mapping.device_addr = region->device_addr;
    mapping.length = region->length;
    mapping.aligned_device_addr = gpu_direct_align_down(region->device_addr);
    mapping_end = gpu_direct_align_up(region->device_addr + region->length);
    mapping.aligned_length = mapping_end - mapping.aligned_device_addr;

    rc = gdr_pin_buffer(backend->gdr,
                        mapping.aligned_device_addr,
                        mapping.aligned_length,
                        0,
                        0,
                        &mapping.mh);
    if (rc != 0) {
        return -EIO;
    }
    mapping.pinned = true;

    rc = gdr_map(backend->gdr, mapping.mh, &mapping.bar_ptr, mapping.aligned_length);
    if (rc != 0) {
        gpu_direct_backend_release_mapping(backend, &mapping);
        return -EIO;
    }
    mapping.mapped = true;

    rc = gpu_direct_backend_reserve_mappings(backend, backend->mapping_count + 1);
    if (rc != 0) {
        gpu_direct_backend_release_mapping(backend, &mapping);
        return rc;
    }

    backend->mappings[backend->mapping_count] = mapping;
    *mapping_out = &backend->mappings[backend->mapping_count];
    backend->mapping_count++;
    return 0;
}

static int
gpu_direct_backend_find_mapping_locked(GpuDirectBackend *backend,
                                       const BufferRegion *region,
                                       struct gpu_direct_mapping **mapping_out)
{
    uint32_t i;

    if (backend == NULL || region == NULL || mapping_out == NULL) {
        return -EINVAL;
    }

    for (i = 0; i < backend->mapping_count; ++i) {
        struct gpu_direct_mapping *mapping = &backend->mappings[i];

        if (mapping->buffer_id == region->buffer_id &&
            mapping->device_addr == region->device_addr &&
            mapping->length == region->length) {
            *mapping_out = mapping;
            return 0;
        }
    }

    return gpu_direct_backend_create_mapping_locked(backend, region, mapping_out);
}

static int
gpu_direct_mapping_get_mr_locked(struct gpu_direct_mapping *mapping,
                                 struct ibv_pd *pd,
                                 struct ibv_mr **mr_out)
{
    struct ibv_mr *mr;
    uint32_t i;
    int rc;

    if (mapping == NULL || pd == NULL || mr_out == NULL) {
        return -EINVAL;
    }

    for (i = 0; i < mapping->mr_count; ++i) {
        if (mapping->mr_cache[i].pd == pd) {
            *mr_out = mapping->mr_cache[i].mr;
            return 0;
        }
    }

    mr = ibv_reg_mr(pd,
                    (void *)(uintptr_t)mapping->aligned_device_addr,
                    mapping->aligned_length,
                    BAM_NVMF_GPU_DIRECT_MR_ACCESS);
    if (mr == NULL) {
        fprintf(stderr,
                "GPU_DIRECT translation: ibv_reg_mr(gpu_va=%p len=%llu pd=%p) failed errno=%d\n",
                (void *)(uintptr_t)mapping->aligned_device_addr,
                (unsigned long long)mapping->aligned_length,
                (void *)pd,
                errno);
        return errno != 0 ? -errno : -EIO;
    }

    rc = gpu_direct_mapping_reserve_mrs(mapping, mapping->mr_count + 1);
    if (rc != 0) {
        ibv_dereg_mr(mr);
        return rc;
    }

    mapping->mr_cache[mapping->mr_count].pd = pd;
    mapping->mr_cache[mapping->mr_count].mr = mr;
    mapping->mr_count++;
    *mr_out = mr;
    return 0;
}

static int
gpu_direct_backend_get_dst_pd(struct spdk_memory_domain *dst_domain, struct ibv_pd **pd_out)
{
    struct spdk_memory_domain_rdma_ctx *rdma_ctx;
    size_t ctx_size;

    if (dst_domain == NULL || pd_out == NULL) {
        return -EINVAL;
    }

    rdma_ctx = spdk_memory_domain_get_user_context(dst_domain, &ctx_size);
    if (rdma_ctx == NULL || ctx_size < sizeof(*rdma_ctx) || rdma_ctx->ibv_pd == NULL) {
        return -ENOTSUP;
    }

    *pd_out = (struct ibv_pd *)rdma_ctx->ibv_pd;
    return 0;
}

static int
gpu_direct_backend_translate_memory(struct spdk_memory_domain *src_domain,
                                    void *src_domain_ctx,
                                    struct spdk_memory_domain *dst_domain,
                                    struct spdk_memory_domain_translation_ctx *dst_domain_ctx,
                                    void *addr,
                                    size_t len,
                                    struct spdk_memory_domain_translation_result *result)
{
    struct gpu_direct_submit_ctx *submit = src_domain_ctx;
    GpuDirectBackend *backend;
    struct gpu_direct_mapping *mapping = NULL;
    struct ibv_pd *pd = NULL;
    struct ibv_mr *mr = NULL;
    uint64_t device_addr;
    uint64_t offset;
    int rc;

    (void)src_domain;
    (void)dst_domain_ctx;

    if (submit == NULL || submit->backend == NULL || dst_domain == NULL ||
        addr == NULL || result == NULL) {
        return -EINVAL;
    }

    if (result->size < sizeof(*result) || len == 0) {
        return -EINVAL;
    }

    device_addr = (uint64_t)(uintptr_t)addr;
    if (device_addr < submit->request_device_addr ||
        len > submit->request_bytes ||
        device_addr - submit->request_device_addr > submit->request_bytes - len) {
        return -ERANGE;
    }

    rc = gpu_direct_backend_get_dst_pd(dst_domain, &pd);
    if (rc != 0) {
        return rc;
    }

    backend = submit->backend;

    pthread_mutex_lock(&backend->lock);
    rc = gpu_direct_backend_find_mapping_locked(backend, &submit->region, &mapping);
    if (rc == 0) {
        rc = gpu_direct_mapping_get_mr_locked(mapping, pd, &mr);
    }

    if (rc == 0) {
        offset = device_addr - mapping->aligned_device_addr;
        result->iov_count = 1;
        result->iov.iov_base = (void *)(uintptr_t)device_addr;
        result->iov.iov_len = len;
        result->iovs = NULL;
        result->dst_domain = dst_domain;
        result->rdma.lkey = mr->lkey;
        result->rdma.rkey = mr->rkey;
    }
    pthread_mutex_unlock(&backend->lock);

    return rc;
}

static void
gpu_direct_backend_reset_sgl(void *cb_arg, uint32_t offset)
{
    struct gpu_direct_submit_ctx *submit = cb_arg;

    if (submit == NULL) {
        return;
    }

    submit->next_offset = offset;
}

static int
gpu_direct_backend_next_sge(void *cb_arg, void **address, uint32_t *length)
{
    struct gpu_direct_submit_ctx *submit = cb_arg;
    uint32_t remaining;

    if (submit == NULL || address == NULL || length == NULL) {
        return -EINVAL;
    }

    if (submit->next_offset >= submit->request_bytes) {
        return -EINVAL;
    }

    remaining = submit->request_bytes - submit->next_offset;
    *address = (void *)(uintptr_t)(submit->request_device_addr + submit->next_offset);
    *length = remaining;
    submit->next_offset += remaining;
    return 0;
}

static void
gpu_direct_backend_completion_cb(void *arg, const struct spdk_nvme_cpl *cpl)
{
    struct gpu_direct_submit_ctx *submit = arg;

    if (submit == NULL) {
        return;
    }

    spdk_initiator_completion_cb(submit->completion, cpl);
    free(submit);
}

static int
gpu_direct_backend_submit_rw(GpuDirectBackend *backend,
                             struct spdk_nvme_ns *ns,
                             struct spdk_nvme_qpair *qpair,
                             const GpuIoDesc *request,
                             const BufferRegion *region,
                             struct spdk_initiator_completion *completion)
{
    struct gpu_direct_mapping *mapping = NULL;
    struct gpu_direct_submit_ctx *submit;
    int rc;

    if (backend == NULL || ns == NULL || qpair == NULL ||
        request == NULL || region == NULL || completion == NULL) {
        return -EINVAL;
    }

    submit = calloc(1, sizeof(*submit));
    if (submit == NULL) {
        return -ENOMEM;
    }

    submit->backend = backend;
    submit->region = *region;
    submit->completion = completion;
    submit->request_device_addr = region->device_addr + request->buffer_offset;
    submit->request_bytes = (uint32_t)request->byte_size;
    submit->next_offset = 0;
    submit->ext_opts.size = SPDK_SIZEOF(&submit->ext_opts, accel_sequence);
    submit->ext_opts.memory_domain = backend->domain;
    submit->ext_opts.memory_domain_ctx = submit;
    submit->ext_opts.io_flags = 0;

    pthread_mutex_lock(&backend->lock);
    rc = gpu_direct_backend_find_mapping_locked(backend, region, &mapping);
    pthread_mutex_unlock(&backend->lock);
    if (rc != 0) {
        free(submit);
        return rc;
    }

    if (!g_gpu_direct_backend_mode_logged) {
        fprintf(stderr,
                "GPU_DIRECT backend mode: memory_domain readv/writev active\n");
        g_gpu_direct_backend_mode_logged = true;
    }

    switch (request->opcode) {
    case BAM_NVMF_OP_READ:
        rc = spdk_nvme_ns_cmd_readv_ext(ns,
                                        qpair,
                                        request->slba,
                                        request->nlb,
                                        gpu_direct_backend_completion_cb,
                                        submit,
                                        gpu_direct_backend_reset_sgl,
                                        gpu_direct_backend_next_sge,
                                        &submit->ext_opts);
        break;
    case BAM_NVMF_OP_WRITE:
        rc = spdk_nvme_ns_cmd_writev_ext(ns,
                                         qpair,
                                         request->slba,
                                         request->nlb,
                                         gpu_direct_backend_completion_cb,
                                         submit,
                                         gpu_direct_backend_reset_sgl,
                                         gpu_direct_backend_next_sge,
                                         &submit->ext_opts);
        break;
    default:
        rc = -ENOTSUP;
        break;
    }

    if (rc != 0) {
        free(submit);
    }

    return rc;
}

static int
gpu_direct_backend_submit(void *ctx,
                          struct spdk_nvme_ns *ns,
                          struct spdk_nvme_qpair *qpair,
                          const struct spdk_initiator_namespace_info *ns_info,
                          const GpuIoDesc *request,
                          const BufferRegion *region,
                          struct spdk_initiator_completion *completion)
{
    GpuDirectBackend *backend = ctx;

    (void)ns_info;

    if (backend == NULL || ns == NULL || qpair == NULL ||
        request == NULL || region == NULL || completion == NULL) {
        return -EINVAL;
    }

    switch (request->opcode) {
    case BAM_NVMF_OP_READ:
    case BAM_NVMF_OP_WRITE:
        return gpu_direct_backend_submit_rw(backend, ns, qpair, request, region, completion);
    default:
        return -ENOTSUP;
    }
}

int
gpu_direct_backend_create(GpuDirectBackend **backend)
{
    GpuDirectBackend *new_backend;
    int rc;

    if (backend == NULL) {
        return -EINVAL;
    }

    new_backend = calloc(1, sizeof(*new_backend));
    if (new_backend == NULL) {
        return -ENOMEM;
    }

    new_backend->gdr = gdr_open();
    if (new_backend->gdr == NULL) {
        fprintf(stderr, "GPU_DIRECT backend create: gdr_open failed errno=%d (%s)\n",
                errno, strerror(errno));
        free(new_backend);
        return -ENODEV;
    }

    if (pthread_mutex_init(&new_backend->lock, NULL) != 0) {
        gdr_close(new_backend->gdr);
        free(new_backend);
        return -EIO;
    }

    rc = spdk_memory_domain_create(&new_backend->domain,
                                   BAM_NVMF_GPU_DIRECT_DOMAIN_TYPE,
                                   NULL,
                                   BAM_NVMF_GPU_DIRECT_DOMAIN_ID);
    if (rc != 0) {
        fprintf(stderr, "GPU_DIRECT backend create: spdk_memory_domain_create failed rc=%d\n",
                rc);
        pthread_mutex_destroy(&new_backend->lock);
        gdr_close(new_backend->gdr);
        free(new_backend);
        return rc;
    }

    spdk_memory_domain_set_translation(new_backend->domain, gpu_direct_backend_translate_memory);
    *backend = new_backend;
    return 0;
}

void
gpu_direct_backend_destroy(GpuDirectBackend *backend)
{
    uint32_t i;

    if (backend == NULL) {
        return;
    }

    if (backend->domain != NULL) {
        spdk_memory_domain_destroy(backend->domain);
    }

    for (i = 0; i < backend->mapping_count; ++i) {
        gpu_direct_backend_release_mapping(backend, &backend->mappings[i]);
    }

    free(backend->mappings);
    pthread_mutex_destroy(&backend->lock);
    if (backend->gdr != NULL) {
        gdr_close(backend->gdr);
    }
    free(backend);
}

int
gpu_direct_backend_get_bridge_ops(GpuDirectBackend *backend, BridgeDirectOps *ops)
{
    if (backend == NULL || ops == NULL) {
        return -EINVAL;
    }

    memset(ops, 0, sizeof(*ops));
    ops->submit = gpu_direct_backend_submit;
    ops->ctx = backend;
    return 0;
}
