#ifndef BAM_NVMF_GPU_DIRECT_H
#define BAM_NVMF_GPU_DIRECT_H

#include "nvmf_bridge.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GpuDirectBackend GpuDirectBackend;

int gpu_direct_backend_create(GpuDirectBackend **backend);
void gpu_direct_backend_destroy(GpuDirectBackend *backend);
int gpu_direct_backend_get_bridge_ops(GpuDirectBackend *backend, BridgeDirectOps *ops);

#ifdef __cplusplus
}
#endif

#endif
