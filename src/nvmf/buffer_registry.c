#include "nvmf_bridge.h"

struct BufferRegistry {
    BufferRegion *regions;
    uint32_t count;
    uint32_t capacity;
};

static int
buffer_registry_reserve(BufferRegistry *registry, uint32_t min_capacity)
{
    BufferRegion *new_regions;
    uint32_t new_capacity;

    if (registry->capacity >= min_capacity) {
        return 0;
    }

    new_capacity = registry->capacity == 0 ? 8 : registry->capacity;
    while (new_capacity < min_capacity) {
        new_capacity *= 2;
    }

    new_regions = realloc(registry->regions, new_capacity * sizeof(*new_regions));
    if (new_regions == NULL) {
        return -ENOMEM;
    }

    registry->regions = new_regions;
    registry->capacity = new_capacity;
    return 0;
}

static int
buffer_registry_register(BufferRegistry *registry, const BufferRegion *region, uint32_t expected_kind)
{
    BufferRegion existing = {};
    int rc;

    if (registry == NULL || region == NULL) {
        return -EINVAL;
    }

    if (region->kind != expected_kind) {
        return -EINVAL;
    }

    if (region->length == 0) {
        return -EINVAL;
    }

    if (expected_kind == BAM_NVMF_BUFFER_HOST_DMA && region->host_addr == NULL) {
        return -EINVAL;
    }

    if ((expected_kind == BAM_NVMF_BUFFER_GPU_BOUNCE ||
         expected_kind == BAM_NVMF_BUFFER_GPU_DIRECT) &&
        region->device_addr == 0) {
        return -EINVAL;
    }

    rc = buffer_registry_lookup(registry, region->buffer_id, &existing);
    if (rc == 0) {
        return -EEXIST;
    }

    rc = buffer_registry_reserve(registry, registry->count + 1);
    if (rc != 0) {
        return rc;
    }

    registry->regions[registry->count++] = *region;
    return 0;
}

int
buffer_registry_create(BufferRegistry **registry)
{
    if (registry == NULL) {
        return -EINVAL;
    }

    *registry = calloc(1, sizeof(**registry));
    return *registry == NULL ? -ENOMEM : 0;
}

void
buffer_registry_destroy(BufferRegistry *registry)
{
    if (registry == NULL) {
        return;
    }

    free(registry->regions);
    free(registry);
}

int
buffer_registry_register_host_dma(BufferRegistry *registry, const BufferRegion *region)
{
    return buffer_registry_register(registry, region, BAM_NVMF_BUFFER_HOST_DMA);
}

int
buffer_registry_register_gpu_memory(BufferRegistry *registry, const BufferRegion *region)
{
    return buffer_registry_register(registry, region, BAM_NVMF_BUFFER_GPU_BOUNCE);
}

int
buffer_registry_register_gpu_direct_memory(BufferRegistry *registry, const BufferRegion *region)
{
    return buffer_registry_register(registry, region, BAM_NVMF_BUFFER_GPU_DIRECT);
}

int
buffer_registry_lookup(BufferRegistry *registry, uint32_t buffer_id, BufferRegion *region)
{
    uint32_t i;

    if (registry == NULL || region == NULL) {
        return -EINVAL;
    }

    for (i = 0; i < registry->count; ++i) {
        if (registry->regions[i].buffer_id == buffer_id) {
            *region = registry->regions[i];
            return 0;
        }
    }

    return -ENOENT;
}

int
buffer_registry_unregister(BufferRegistry *registry, uint32_t buffer_id)
{
    uint32_t i;

    if (registry == NULL) {
        return -EINVAL;
    }

    for (i = 0; i < registry->count; ++i) {
        if (registry->regions[i].buffer_id == buffer_id) {
            memmove(&registry->regions[i],
                    &registry->regions[i + 1],
                    (registry->count - i - 1) * sizeof(registry->regions[0]));
            registry->count--;
            return 0;
        }
    }

    return -ENOENT;
}
