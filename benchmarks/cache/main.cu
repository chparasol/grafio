#include <cuda.h>
#include <nvm_ctrl.h>
#include <nvm_types.h>
#include <nvm_queue.h>
#include <nvm_util.h>
#include <nvm_admin.h>
#include <nvm_error.h>
#include <nvm_cmd.h>
#include <string>
#include <stdexcept>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <memory>
#include <random>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <ctrl.h>
#include <buffer.h>
#include "settings.h"
#include <event.h>
#include <queue.h>
#include <nvm_parallel_queue.h>
#include <nvm_io.h>
#include <page_cache.h>
#include <async_page_cache_window.h>
#ifdef BAM_ENABLE_NVMF_REMOTE
#include <page_cache_remote_service.h>
#include <page_cache_remote_backend.h>
#endif
#include <util.h>
#include <iostream>
#include <fstream>
#ifdef __DIS_CLUSTER__
#include <sisci_api.h>
#endif

using error = std::runtime_error;
using std::string;

static bool
env_flag_enabled(const char* name)
{
    const char* value = std::getenv(name);

    if (value == nullptr || *value == '\0') {
        return false;
    }

    return std::strcmp(value, "0") != 0 &&
           std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "FALSE") != 0 &&
           std::strcmp(value, "no") != 0 &&
           std::strcmp(value, "NO") != 0 &&
           std::strcmp(value, "off") != 0 &&
           std::strcmp(value, "OFF") != 0;
}

static uint32_t
env_u32_or(const char* name, uint32_t fallback)
{
    const char* value = std::getenv(name);
    char* end = nullptr;
    unsigned long parsed;

    if (value == nullptr || *value == '\0') {
        return fallback;
    }

    parsed = std::strtoul(value, &end, 0);
    if (end == nullptr || *end != '\0' || parsed > UINT32_MAX) {
        return fallback;
    }

    return static_cast<uint32_t>(parsed);
}




//uint32_t n_ctrls = 1;
const char* const ctrls_paths[] = {"/dev/libnvm0", "/dev/libnvm1", "/dev/libnvm4", "/dev/libnvm9", "/dev/libnvm2", "/dev/libnvm3", "/dev/libnvm5", "/dev/libnvm6", "/dev/libnvm7", "/dev/libnvm8"};

#ifdef BAM_ENABLE_NVMF_REMOTE
static PageCacheRemoteServiceOpts
make_remote_service_opts(const Settings& settings,
                         const uint32_t remote_worker_count,
                         const uint32_t page_size)
{
    PageCacheRemoteServiceOpts opts = {};

    opts.name = "nvm_cache_bench_remote";
    opts.trid = settings.remoteTrid;
    opts.requested_nsid = settings.remoteNsid;
    opts.cuda_device = settings.cudaDevice;
    opts.shm_id = settings.spdkShmId;
    opts.mem_size_mb = static_cast<int>(settings.spdkMemSizeMb);
    opts.hugepage_single_segments = settings.spdkHugepageSingleSegments;
    opts.worker_count = remote_worker_count;
    opts.remote_queue_depth = settings.remoteQueueDepth;
    opts.remote_queue_requests = settings.remoteQueueRequests;
    opts.max_outstanding = settings.remoteMaxOutstanding;
    opts.ring_depth = settings.remoteRingDepth;
    opts.submit_batch = settings.remoteSubmitBatch;
    opts.completion_batch = settings.remoteCompletionBatch;
    opts.bounce_buffer_count = env_u32_or("BAM_REMOTE_BOUNCE_BUFFERS", 128);
    opts.bounce_copy_timeout_ms =
        env_u32_or("BAM_REMOTE_BOUNCE_COPY_TIMEOUT_MS", 30000);
    opts.page_size = page_size;
    opts.enable_gpu_direct = env_flag_enabled("BAM_REMOTE_GPU_DIRECT");
    opts.enable_cooperative_gpu_bounce = !opts.enable_gpu_direct;

    return opts;
}

static void
sync_range_cache_view(range_t<uint64_t>* range, array_t<uint64_t>* array)
{
    range->sync_cache_view();
    cuda_err_chk(cudaMemcpy(array->adt.d_ranges + range->rdt.range_id,
                            range->d_range_ptr,
                            sizeof(range_d_t<uint64_t>),
                            cudaMemcpyDeviceToDevice));
}
#endif


template<typename T, bool CooperativeBounce>
/*
 * Ada supports fewer than 32 resident CTAs per SM.  Asking ptxas for 32 made
 * the sm_89 backend ignore the occupancy constraint and allocate 128
 * registers/thread, which cut cache-hit occupancy in half.  Sixteen 64-thread
 * CTAs is valid on L40S and keeps this kernel at 64 registers/thread.
 */
__global__ __launch_bounds__(64,16)
void random_access_warp(array_d_t<T>* dr, uint64_t total_page_reads, unsigned long long* sum, uint64_t type, uint32_t access_type, const uint64_t* assignment, uint64_t n_warps, size_t page_size, uint64_t stride, page_cache_d_t* pc) {

    if (CooperativeBounce && blockIdx.x == 0) {
        page_cache_remote_bounce_copy_service(pc, gridDim.x - 1);
        return;
    }

    const uint64_t worker_block = blockIdx.x - (CooperativeBounce ? 1u : 0u);
    const uint64_t tid = worker_block * blockDim.x + threadIdx.x;
    const uint64_t lane = tid % 32;
    const uint64_t old_warp_id = tid / 32;
    const uint64_t n_elems_per_page = page_size / sizeof(T);
    
    uint64_t nep = 1 + (n_warps - 1) / stride;
    uint64_t warp_id = (old_warp_id/nep) + ((old_warp_id % nep)* stride);

    T v = 0;
    if (warp_id < n_warps) {
        bam_ptr<T> ptr(dr);
        for (uint64_t request_id = warp_id;
             request_id < total_page_reads;
             request_id += n_warps) {
            // Each request has its own independently generated page number.
            // All entries are in [0, n_data_pages), so this cannot walk past
            // the end of the backing array.
            size_t cur_page = assignment[request_id];
//	    printf("warp_id: %llu\tcur_page: %llu\n", (unsigned long long) warp_id, (unsigned long long) cur_page);
            size_t start_idx = cur_page * n_elems_per_page + lane;

            for (size_t j = 0; j < n_elems_per_page; j += 32) {
//		printf("startidx: %llu\n", (unsigned long long) (start_idx+j));
                const size_t element_index = start_idx + j;
                if (access_type == 0) {
                    if (type == ORIG) {
                        v += (*dr)[element_index];
                    }
                    else {
                        v += ptr.read(element_index);
                    }
                }
                else {
                    const T write_value = static_cast<T>(element_index);
                    if (type == ORIG) {
                        (*dr)(element_index, write_value);
                    }
                    else {
                        ptr[element_index] = write_value;
                    }
                    v += write_value;
                }
            }

        }
        atomicAdd(sum, static_cast<unsigned long long>(v));
    }

    if (CooperativeBounce) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            atomicAdd(pc->remote_bounce_worker_blocks_done, 1u);
        }
    }

}

template<typename T, bool CooperativeBounce>
__global__ __launch_bounds__(64,16)
void sequential_access_warp(array_d_t<T>* dr, uint64_t total_page_reads, unsigned long long* sum, uint64_t type, uint32_t access_type, uint64_t n_warps, uint64_t n_data_pages, size_t page_size, page_cache_d_t* pc) {

    if (CooperativeBounce && blockIdx.x == 0) {
        page_cache_remote_bounce_copy_service(pc, gridDim.x - 1);
        return;
    }

    const uint64_t worker_block = blockIdx.x - (CooperativeBounce ? 1u : 0u);
    const uint64_t tid = worker_block * blockDim.x + threadIdx.x;
    const uint64_t lane = tid % 32;
    const uint64_t warp_id = tid / 32;
    const uint64_t n_elems_per_page = page_size / sizeof(T);
    T v = 0;
    if (warp_id < n_warps) {
	bam_ptr<T> ptr(dr);
        for (uint64_t request_id = warp_id;
             request_id < total_page_reads;
             request_id += n_warps) {
            size_t cur_page = request_id % n_data_pages;
//	    printf("warp_id: %llu\tcur_page: %llu\n", (unsigned long long) warp_id, (unsigned long long) cur_page);
            size_t start_idx = cur_page * n_elems_per_page + lane;

            for (size_t j = 0; j < n_elems_per_page; j += 32) {
//		printf("startidx: %llu\n", (unsigned long long) (start_idx+j));
                const size_t element_index = start_idx + j;
                if (access_type == 0) {
                    if (type == ORIG) {
                        v += (*dr)[element_index];
                    }
                    else {
                        v += ptr.read(element_index);
                    }
                }
                else {
                    const T write_value = static_cast<T>(element_index);
                    if (type == ORIG) {
                        (*dr)(element_index, write_value);
                    }
                    else {
                        ptr[element_index] = write_value;
                    }
                    v += write_value;
                }
            }

        }
        atomicAdd(sum, static_cast<unsigned long long>(v));
    }

    if (CooperativeBounce) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            atomicAdd(pc->remote_bounce_worker_blocks_done, 1u);
        }
    }

}

struct CacheAccessTaskPayload {
    uint64_t request_id;
    uint64_t logical_page;
};

/*
 * Each warp owns a small continuation window.  A task that misses retains a
 * PageCacheReadToken in shared memory; the warp then advances other tasks and
 * resumes the suspended task only after the page-cache API reports READY.
 * Write tasks dirty the page only after every lane has published its stores.
 */
template<typename T>
__global__ __launch_bounds__(64, 16)
void async_page_cache_access_warp(array_d_t<T>* dr,
                                uint64_t total_page_reads,
                                unsigned long long* sum,
                                const uint64_t* assignment,
                                uint64_t n_warps,
                                uint64_t n_data_pages,
                                size_t page_size,
                                uint64_t stride,
                                uint32_t random_access,
                                uint32_t access_type,
                                uint32_t window,
                                AsyncPageCacheStats* stats) {
    constexpr uint32_t kWarpsPerBlock = 2;
    __shared__ AsyncPageCacheTask<CacheAccessTaskPayload>
        tasks[kWarpsPerBlock][kMaxAsyncPageCacheWindow];
    __shared__ uint64_t next_request[kWarpsPerBlock];
    __shared__ int selected_task[kWarpsPerBlock];
    __shared__ int keep_running[kWarpsPerBlock];

    const uint32_t local_warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t physical_warp =
        (uint64_t)blockIdx.x * kWarpsPerBlock + local_warp;
    const uint64_t nep = 1 + (n_warps - 1) / stride;
    const uint64_t warp_id = random_access != 0 ?
        (physical_warp / nep) + ((physical_warp % nep) * stride) :
        physical_warp;
    const uint64_t elements_per_page = page_size / sizeof(T);
    range_d_t<T>* range = &dr->d_ranges[0];
    T local_sum = 0;

    if (warp_id >= n_warps) {
        return;
    }

    if (lane == 0) {
        next_request[local_warp] = warp_id;
        selected_task[local_warp] = -1;
        keep_running[local_warp] = 1;
        for (uint32_t slot = 0; slot < window; ++slot) {
            tasks[local_warp][slot] = {};
        }
    }
    __syncwarp();

    while (keep_running[local_warp] != 0) {
        if (lane == 0) {
            int selected = -1;
            uint32_t pending = 0;
            bool any_active = false;

            for (uint32_t slot = 0; slot < window; ++slot) {
                AsyncPageCacheTask<CacheAccessTaskPayload>* task =
                    &tasks[local_warp][slot];

                if (task->state == ASYNC_PAGE_CACHE_TASK_EMPTY &&
                    next_request[local_warp] < total_page_reads) {
                    task->payload.request_id = next_request[local_warp];
                    next_request[local_warp] += n_warps;
                    task->payload.logical_page = random_access != 0 ?
                        assignment[task->payload.request_id] :
                        task->payload.request_id % n_data_pages;
                    task->state = ASYNC_PAGE_CACHE_TASK_WAITING;
                    task->suspended = 0;
                    task->submission_counted = 0;
                    task->eviction_counted = 0;
                    task->follower_counted = 0;
                    task->token = {};
                }

                if (task->state == ASYNC_PAGE_CACHE_TASK_EMPTY) {
                    continue;
                }
                any_active = true;

                if (task->state == ASYNC_PAGE_CACHE_TASK_WAITING) {
                    uint32_t cache_slot = 0;
                    PageCacheReadStatus status;

                    if (task->token.pin_held) {
                        status = range->poll_page_read_async(
                            &task->token, 8, &cache_slot);
                    } else {
                        status = range->try_acquire_page_async(
                            task->payload.logical_page,
                            (uint32_t)(warp_id + slot),
                            (uint32_t)elements_per_page,
                            (uint32_t)(elements_per_page < 32 ?
                                elements_per_page : 32),
                            access_type != 0,
                            &task->token,
                            &cache_slot);
                    }

                    if (!task->eviction_counted &&
                        task->token.phase ==
                            PAGE_CACHE_READ_PHASE_EVICT_IN_FLIGHT) {
                        atomicAdd(&stats->eviction_writebacks, 1ULL);
                        task->eviction_counted = 1;
                    }

                    if (!task->submission_counted &&
                        task->token.phase == PAGE_CACHE_READ_PHASE_IN_FLIGHT) {
                        atomicAdd(&stats->submitted, 1ULL);
                        task->submission_counted = 1;
                    }
                    if (!task->follower_counted &&
                        task->token.phase == PAGE_CACHE_READ_PHASE_FOLLOWER) {
                        atomicAdd(&stats->duplicate_miss_joined, 1ULL);
                        task->follower_counted = 1;
                    }

                    if (status == PAGE_CACHE_READ_READY) {
                        task->state = ASYNC_PAGE_CACHE_TASK_READY;
                        if (task->suspended) {
                            atomicAdd(&stats->resumed, 1ULL);
                        }
                    } else if (status == PAGE_CACHE_READ_PENDING ||
                               status == PAGE_CACHE_READ_RETRY) {
                        if (!task->suspended) {
                            task->suspended = 1;
                            atomicAdd(&stats->suspended, 1ULL);
                        }
                        if (status == PAGE_CACHE_READ_RETRY) {
                            atomicAdd(&stats->retries, 1ULL);
                        }
                        pending++;
                    } else {
                        atomicAdd(&stats->errors, 1ULL);
                        page_cache_remote_fail(
                            "asynchronous page-cache access failed",
                            task->token.request.remote_queue,
                            task->token.request.opcode,
                            range->get_backing_page(task->payload.logical_page) *
                                range->cache.n_blocks_per_page,
                            range->cache.n_blocks_per_page,
                            task->token.cache_slot,
                            task->token.error != 0 ? task->token.error : -EIO);
                    }

                }

                if (task->state == ASYNC_PAGE_CACHE_TASK_READY && selected < 0) {
                    selected = (int)slot;
                }
            }

            atomicMax(&stats->max_pending_per_warp, pending);
            if (selected >= 0 && pending != 0) {
                atomicAdd(&stats->ready_while_pending, 1ULL);
            }
            selected_task[local_warp] = selected;
            keep_running[local_warp] =
                selected >= 0 || any_active ||
                next_request[local_warp] < total_page_reads;
        }
        __syncwarp();

        const int selected = selected_task[local_warp];
        if (selected >= 0) {
            AsyncPageCacheTask<CacheAccessTaskPayload>* task =
                &tasks[local_warp][selected];
            T* page_data = reinterpret_cast<T*>(
                range->get_cache_page_addr(task->token.cache_slot));
            for (uint64_t element = lane;
                 element < elements_per_page;
                 element += 32) {
                if (access_type == 0) {
                    local_sum += page_data[element];
                } else {
                    const T write_value = static_cast<T>(
                        task->payload.logical_page * elements_per_page + element);
                    page_data[element] = write_value;
                    local_sum += write_value;
                }
            }
            __syncwarp();
            if (lane == 0) {
                range->release_page_async(&task->token);
                reset_async_page_cache_task(task);
            }
        } else if (keep_running[local_warp] != 0) {
            __nanosleep(64);
        }
        __syncwarp();
    }

    atomicAdd(sum, static_cast<unsigned long long>(local_sum));
}


int main(int argc, char** argv) {

    Settings settings;
    try
    {
        settings.parseArguments(argc, argv);
    }
    catch (const string& e)
    {
        fprintf(stderr, "%s\n", e.c_str());
        fprintf(stderr, "%s\n", Settings::usageString(argv[0]).c_str());
        return 1;
    }


    cudaDeviceProp properties;
    if (cudaGetDeviceProperties(&properties, settings.cudaDevice) != cudaSuccess)
    {
        fprintf(stderr, "Failed to get CUDA device properties\n");
        return 1;
    }

    try {

        cuda_err_chk(cudaSetDevice(settings.cudaDevice));
        const bool remote_debug_verbose = env_flag_enabled("BAM_REMOTE_DEBUG_VERBOSE");
        std::vector<Controller*> ctrls;
        std::unique_ptr<page_cache_t> page_cache;
#ifdef BAM_ENABLE_NVMF_REMOTE
        std::unique_ptr<PageCacheRemoteService> remote_service;
        PageCacheRemoteServiceOpts remote_opts = {};
#endif
        const uint32_t remote_worker_count = settings.remoteWorkerCount;

        uint64_t b_size = 64;
        if (settings.numThreads % 32 != 0) {
            throw error("threads must be a multiple of the warp size (32)");
        }
        if (settings.stride == 0) {
            throw error("STRIDE must be greater than zero");
        }
        if (settings.accessType > 1) {
            throw error("access_type must be 0 (read) or 1 (write)");
        }
        uint64_t g_size = (settings.numThreads + b_size - 1)/b_size;//80*16;
        uint64_t n_warps = settings.numThreads / 32;


        uint64_t page_size = settings.pageSize;
        if (page_size % sizeof(uint64_t) != 0) {
            throw error("page_size must be a multiple of 8 bytes");
        }
        if (settings.datasetBytes % page_size != 0) {
            throw error("dataset_bytes must be an exact multiple of page_size");
        }
        if (settings.scanBytes % page_size != 0) {
            throw error("scan_bytes must be an exact multiple of page_size");
        }
        if (settings.warmupBytes % page_size != 0) {
            throw error("warmup_bytes must be an exact multiple of page_size");
        }
        if (settings.cacheBytes % page_size != 0) {
            throw error("cache_bytes must be an exact multiple of page_size");
        }
        if (settings.datasetBytes % sizeof(uint64_t) != 0) {
            throw error("dataset_bytes must be a multiple of the uint64_t element size");
        }

        const uint64_t n_pages = settings.cacheBytes / page_size;
        const uint64_t n_elems = settings.datasetBytes / sizeof(uint64_t);
        const uint64_t n_data_pages = settings.datasetBytes / page_size;
        const uint64_t measured_page_read_ops = settings.scanBytes / page_size;
        const uint64_t warmup_page_read_ops = settings.warmupBytes / page_size;
        const uint64_t max_page_read_ops = std::max(measured_page_read_ops,
                                                    warmup_page_read_ops);
        if (n_pages == 0 || n_data_pages == 0 || measured_page_read_ops == 0) {
            throw error("dataset_bytes, scan_bytes, and cache_bytes must each cover at least one page");
        }
        if (settings.asyncPageCacheWindow > kMaxAsyncPageCacheWindow) {
            throw error("async_page_cache_window must be between 0 and 32");
        }
        if (settings.asyncPageCacheWindow != 0 && settings.remoteTrid == nullptr) {
            throw error("asynchronous page-cache mode requires the remote-ring backend");
        }

#ifdef BAM_ENABLE_NVMF_REMOTE
        if (settings.remoteTrid != nullptr) {
            remote_opts = make_remote_service_opts(
                settings, remote_worker_count, static_cast<uint32_t>(page_size));

            remote_service.reset(new PageCacheRemoteService());
            remote_service->initialize(remote_opts);
            const auto& ns_info = remote_service->namespace_info();
            RemotePageCacheConfig remote_cache_config = {
                ns_info.sector_size,
                remote_opts.worker_count,
                remote_opts.max_outstanding,
                ns_info.nsid,
                1,
                ns_info.num_sectors
            };
            page_cache.reset(new page_cache_t(page_size,
                                              n_pages,
                                              settings.cudaDevice,
                                              (uint64_t)64,
                                              remote_cache_config));
            remote_service->attach_page_cache(page_cache.get());
        } else
#else
        if (settings.remoteTrid != nullptr) {
            throw error("This benchmark binary was built without BAM_ENABLE_NVMF_REMOTE");
        }
#endif
        {
            ctrls.resize(settings.n_ctrls);
            for (size_t i = 0; i < settings.n_ctrls; i++) {
                ctrls[i] = new Controller(ctrls_paths[i],
                                          settings.nvmNamespace,
                                          settings.cudaDevice,
                                          settings.queueDepth,
                                          settings.numQueues);
            }
            page_cache.reset(new page_cache_t(page_size,
                                              n_pages,
                                              settings.cudaDevice,
                                              ctrls[0][0],
                                              (uint64_t)64,
                                              ctrls,
                                              remote_worker_count));
        }

        #define TYPE uint64_t
        std::unique_ptr<range_t<uint64_t>> range(new range_t<uint64_t>(
            (uint64_t)0,
            (uint64_t)n_elems,
            (uint64_t)0,
            n_data_pages,
            (uint64_t)0,
            (uint64_t)page_size,
            page_cache.get(),
            settings.cudaDevice));
        std::vector<range_t<uint64_t>*> vr(1);
        vr[0] = range.get();
        std::unique_ptr<array_t<uint64_t>> array(
            new array_t<uint64_t>(n_elems, 0, vr, settings.cudaDevice));
        std::cout << "Cache Workload:" << std::endl
                  << "  Access: " << (settings.random ? "random_" : "sequential_")
                  << (settings.accessType == 0 ? "read" : "write") << std::endl
                  << "  Dataset Size (bytes): " << settings.datasetBytes << std::endl
                  << "  Warm-up Size (bytes): " << settings.warmupBytes << std::endl
                  << "  Measurement Size (bytes): " << settings.scanBytes << std::endl
                  << "  Cache Size (bytes): " << settings.cacheBytes << std::endl
                  << "  Page Size (bytes): " << page_size << std::endl
                  << "  Dataset Pages: " << n_data_pages << std::endl
                  << "  Cache Pages: " << n_pages << std::endl
                  << "  Warm-up Seed: " << settings.warmupSeed << std::endl
                  << "  Measurement Seed: " << settings.measurementSeed << std::endl
                  << "  CUDA Warps: " << n_warps << std::endl
                  << "  Async Page-Cache Window: "
                  << settings.asyncPageCacheWindow << std::endl;
        bool cooperative_bounce = false;
#ifdef BAM_ENABLE_NVMF_REMOTE
        std::vector<uint64_t> worker_submitted_before;
        std::vector<uint64_t> worker_completed_before;
        std::vector<uint64_t> worker_submitted_after;
        std::vector<uint64_t> worker_completed_after;
        std::vector<uint64_t> remote_queue_issue_before;
        std::vector<uint64_t> remote_queue_issue_after;
        std::vector<uint64_t> remote_queue_submit_lock_before;
        std::vector<uint64_t> remote_queue_submit_lock_after;
        PageCacheRemoteDebugCounters remote_debug_before = {};
        PageCacheRemoteDebugCounters remote_debug_after = {};
        PageCacheRemoteBridgeDebugCounters bridge_debug_before = {};
        PageCacheRemoteBridgeDebugCounters bridge_debug_after = {};
#endif

#ifdef BAM_ENABLE_NVMF_REMOTE
        if (remote_service) {
            const auto& ns_info = remote_service->namespace_info();
            cooperative_bounce = page_cache->cooperative_bounce_enabled();
            sync_range_cache_view(range.get(), array.get());
            remote_service->start();

            if (settings.asyncPageCacheWindow != 0 &&
                !remote_service->gpu_direct_enabled()) {
                throw error("asynchronous page-cache mode currently requires BAM_REMOTE_GPU_DIRECT=1");
            }

            std::cout << "backend=remote" << std::endl
                      << "local_controllers=0" << std::endl
                      << "remote_trid=" << settings.remoteTrid << std::endl
                      << "remote_nsid=" << ns_info.nsid << std::endl;
            std::cout << "remote page-cache backend enabled"
                      << " mode=" << (remote_service->gpu_direct_enabled() ? "gpu_direct" : "bounce")
                      << " workers=" << remote_opts.worker_count
                      << " remote_queue_depth=" << remote_opts.remote_queue_depth
                      << " remote_queue_requests=" << remote_opts.remote_queue_requests
                      << " ring_depth=" << remote_opts.ring_depth
                      << " max_outstanding=" << remote_opts.max_outstanding
                      << " submit_batch=" << remote_opts.submit_batch
                      << " completion_batch=" << remote_opts.completion_batch
                      << " nsid=" << ns_info.nsid
                      << " sector_size=" << ns_info.sector_size
                      << " num_sectors=" << ns_info.num_sectors
                      << std::endl;
        }
#endif
        uint64_t type = settings.type;

        uint64_t n_elems_per_page = page_size / sizeof(uint64_t);
        if (n_elems_per_page >
            std::numeric_limits<uint64_t>::max() / max_page_read_ops) {
            throw error("logical element-read count overflows uint64_t");
        }
        if (page_size > std::numeric_limits<uint64_t>::max() / max_page_read_ops) {
            throw error("logical byte count overflows uint64_t");
        }
        unsigned long long* d_req_count;
        cuda_err_chk(cudaMalloc(&d_req_count, sizeof(unsigned long long)));
        cuda_err_chk(cudaMemset(d_req_count, 0, sizeof(unsigned long long)));
        AsyncPageCacheStats* d_async_stats = nullptr;
        if (settings.asyncPageCacheWindow != 0) {
            cuda_err_chk(cudaMalloc(&d_async_stats, sizeof(AsyncPageCacheStats)));
            cuda_err_chk(cudaMemset(d_async_stats, 0, sizeof(AsyncPageCacheStats)));
        }
        uint64_t* d_assignment = nullptr;
        if (settings.random) {
            if (n_data_pages == 0) {
                throw error("random workload requires at least one complete data page");
            }
            const uint64_t assignment_count = max_page_read_ops;
            if (assignment_count > std::numeric_limits<size_t>::max() / sizeof(uint64_t)) {
                throw error("random assignment allocation is too large");
            }

            const size_t assignment_bytes =
                static_cast<size_t>(assignment_count) * sizeof(uint64_t);
            cuda_err_chk(cudaMalloc(&d_assignment, assignment_bytes));
        }
        
        cudaStream_t workload_stream = 0;

        const uint64_t phase_count = settings.warmupBytes == 0 ? 1 : 2;
        for(uint64_t id=0; id<phase_count;id++){
        const bool is_warmup = settings.warmupBytes != 0 && id == 0;
        const char* phase = is_warmup ? "warmup" : "measurement";
        const uint64_t phase_bytes = is_warmup ? settings.warmupBytes : settings.scanBytes;
        const uint64_t logical_page_read_ops = phase_bytes / page_size;
        const uint64_t phase_seed = is_warmup ? settings.warmupSeed : settings.measurementSeed;

        if (settings.random) {
            std::vector<uint64_t> assignment(logical_page_read_ops);
            std::mt19937_64 random_engine(phase_seed);
            std::uniform_int_distribution<uint64_t> page_distribution(0, n_data_pages - 1);
            for (uint64_t i = 0; i < logical_page_read_ops; i++) {
                assignment[i] = page_distribution(random_engine);
            }
            cuda_err_chk(cudaMemcpy(d_assignment, assignment.data(),
                                    static_cast<size_t>(logical_page_read_ops) * sizeof(uint64_t),
                                    cudaMemcpyHostToDevice));
        }

        array->reset_stats(workload_stream);
        cuda_err_chk(cudaMemsetAsync(d_req_count,
                                    0,
                                    sizeof(*d_req_count),
                                    workload_stream));
        if (d_async_stats != nullptr) {
            cuda_err_chk(cudaMemsetAsync(d_async_stats,
                                        0,
                                        sizeof(*d_async_stats),
                                        workload_stream));
        }
        cuda_err_chk(cudaStreamSynchronize(workload_stream));

#ifdef BAM_ENABLE_NVMF_REMOTE
        if (remote_service) {
            remote_service->snapshot_counts(&worker_submitted_before, &worker_completed_before);
            remote_debug_before = page_cache->snapshot_remote_debug_counters();
            if (remote_debug_verbose) {
                page_cache->snapshot_remote_queue_debug_counters(&remote_queue_issue_before,
                                                                 &remote_queue_submit_lock_before);
            }
            bridge_debug_before = remote_service->snapshot_bridge_debug_counters();
        }
#endif

        page_cache->prepare_cooperative_bounce_kernel(workload_stream);
        Event before(workload_stream);
                
        if (settings.asyncPageCacheWindow != 0) {
            async_page_cache_access_warp<TYPE><<<g_size, b_size, 0, workload_stream>>>(
                array->d_array_ptr,
                logical_page_read_ops,
                d_req_count,
                d_assignment,
                n_warps,
                n_data_pages,
                page_size,
                settings.stride,
                settings.random,
                settings.accessType,
                settings.asyncPageCacheWindow,
                d_async_stats);
        } else if (settings.random) {
            if (cooperative_bounce) {
                random_access_warp<TYPE, true><<<g_size + 1, b_size, 0, workload_stream>>>(array->d_array_ptr, logical_page_read_ops, d_req_count, type, settings.accessType, d_assignment, n_warps, page_size, settings.stride, page_cache->d_pc_ptr);
            } else {
                random_access_warp<TYPE, false><<<g_size, b_size, 0, workload_stream>>>(array->d_array_ptr, logical_page_read_ops, d_req_count, type, settings.accessType, d_assignment, n_warps, page_size, settings.stride, page_cache->d_pc_ptr);
            }
        }
        else {
            if (cooperative_bounce) {
                sequential_access_warp<TYPE, true><<<g_size + 1, b_size, 0, workload_stream>>>(array->d_array_ptr, logical_page_read_ops, d_req_count, type, settings.accessType, n_warps, n_data_pages, page_size, page_cache->d_pc_ptr);
            } else {
                sequential_access_warp<TYPE, false><<<g_size, b_size, 0, workload_stream>>>(array->d_array_ptr, logical_page_read_ops, d_req_count, type, settings.accessType, n_warps, n_data_pages, page_size, page_cache->d_pc_ptr);
            }
        }
        if (settings.accessType == 1) {
                page_cache->flush_cache(workload_stream);
        }
        Event after(workload_stream);

        cuda_err_chk(cudaDeviceSynchronize());

        unsigned long long checksum = 0;
        AsyncPageCacheStats async_stats = {};
        cuda_err_chk(cudaMemcpy(&checksum,
                                d_req_count,
                                sizeof(checksum),
                                cudaMemcpyDeviceToHost));
        if (d_async_stats != nullptr) {
            cuda_err_chk(cudaMemcpy(&async_stats,
                                    d_async_stats,
                                    sizeof(async_stats),
                                    cudaMemcpyDeviceToHost));
        }

        const RangeStats range_stats = array->snapshot_stats();
        const double hit_ratio = range_stats.logical_accesses == 0
            ? 0.0
            : static_cast<double>(range_stats.hit_accesses) /
                static_cast<double>(range_stats.logical_accesses);
        const double miss_ratio = range_stats.logical_accesses == 0
            ? 0.0
            : static_cast<double>(range_stats.miss_accesses) /
                static_cast<double>(range_stats.logical_accesses);

        double elapsed = after - before;
        const double elapsed_seconds = elapsed / 1000000.0;
        const uint64_t data = logical_page_read_ops * page_size;
        const double logical_page_iops =
            static_cast<double>(logical_page_read_ops) / elapsed_seconds;
        const double logical_bandwidth_gib_s =
            static_cast<double>(data) / elapsed_seconds / (1024ULL * 1024ULL * 1024ULL);
        std::cout << std::dec << "Phase: " << phase << " Iteration: " << id
                  << " trace_seed=" << phase_seed << std::endl;
        std::cout << std::dec << "Elapsed Time: " << elapsed
                  << "\tPage " << (settings.accessType == 0 ? "Read" : "Write")
                  << " Ops: " << logical_page_read_ops
                  << "\tData Size (bytes): " << data << std::endl;
        std::cout << std::dec << "IOPS: " << logical_page_iops
                  << "\tEffective Bandwidth(GiB/s): " << logical_bandwidth_gib_s
                  << std::endl;
        std::cout << "logical_accesses=" << range_stats.logical_accesses
                  << " hit_accesses=" << range_stats.hit_accesses
                  << " miss_accesses=" << range_stats.miss_accesses
                  << " cache_fill_reads=" << range_stats.cache_fill_reads
                  << " cache_hit_ratio=" << hit_ratio
                  << " cache_miss_ratio=" << miss_ratio
                  << std::endl;
        std::cout << "checksum=" << checksum << std::endl;
        if (d_async_stats != nullptr) {
            std::cout << "async_page_cache submitted=" << async_stats.submitted
                      << " eviction_writebacks="
                      << async_stats.eviction_writebacks
                      << " suspended=" << async_stats.suspended
                      << " resumed=" << async_stats.resumed
                      << " retries=" << async_stats.retries
                      << " duplicate_miss_joined="
                      << async_stats.duplicate_miss_joined
                      << " ready_while_pending="
                      << async_stats.ready_while_pending
                      << " max_pending_per_warp="
                      << async_stats.max_pending_per_warp
                      << " errors=" << async_stats.errors
                      << std::endl;
        }

#ifdef BAM_ENABLE_NVMF_REMOTE
        if (remote_service) {
            uint32_t active_workers = 0;
            uint64_t slot_alloc_eagain_delta;
            uint64_t bounce_buffer_eagain_delta;
            uint64_t transport_submit_eagain_delta;
            uint64_t completion_ring_full_delta;
            uint64_t remote_issue_delta;

            remote_service->snapshot_counts(&worker_submitted_after, &worker_completed_after);
            remote_debug_after = page_cache->snapshot_remote_debug_counters();
            if (remote_debug_verbose) {
                page_cache->snapshot_remote_queue_debug_counters(&remote_queue_issue_after,
                                                                 &remote_queue_submit_lock_after);
            }
            bridge_debug_after = remote_service->snapshot_bridge_debug_counters();
            remote_issue_delta = remote_debug_after.issue_count - remote_debug_before.issue_count;
            uint64_t physical_remote_reads = 0;
            for (size_t worker = 0; worker < worker_completed_after.size(); ++worker) {
                physical_remote_reads += worker_completed_after[worker] -
                    worker_completed_before[worker];
            }
            std::cout << "remote_metrics phase=" << phase
                      << " physical_remote_reads=" << physical_remote_reads
                      << " remote_bytes=" << physical_remote_reads * page_size
                      << std::endl;
            for (size_t worker = 0; worker < worker_submitted_after.size(); ++worker) {
                uint64_t submitted_delta = worker_submitted_after[worker] - worker_submitted_before[worker];
                uint64_t completed_delta = worker_completed_after[worker] - worker_completed_before[worker];
                if (submitted_delta != 0 || completed_delta != 0) {
                    active_workers++;
                }
            }
            std::cout << "remote iter=" << id
                      << " active_workers=" << active_workers
                      << "/" << remote_service->worker_count()
                      << std::endl;
            std::cout << "remote iter=" << id
                      << " debug issue_delta=" << remote_issue_delta
                      << " try_finish_pending_delta="
                      << (remote_debug_after.try_finish_pending_count - remote_debug_before.try_finish_pending_count)
                      << " retry_eagain_delta="
                      << (remote_debug_after.retry_eagain_count - remote_debug_before.retry_eagain_count)
                      << " submit_lock_eagain_delta="
                      << (remote_debug_after.submit_lock_eagain_count - remote_debug_before.submit_lock_eagain_count)
                      << " request_ring_full_eagain_delta="
                      << (remote_debug_after.request_ring_full_eagain_count -
                          remote_debug_before.request_ring_full_eagain_count)
                      << " completion_status_eagain_delta="
                      << (remote_debug_after.completion_status_eagain_count -
                          remote_debug_before.completion_status_eagain_count)
                      << " mailbox_hit_delta="
                      << (remote_debug_after.mailbox_hit_count - remote_debug_before.mailbox_hit_count)
                      << " mailbox_fallback_delta="
                      << (remote_debug_after.mailbox_fallback_count - remote_debug_before.mailbox_fallback_count)
                      << " progress_call_delta="
                      << (remote_debug_after.progress_call_count - remote_debug_before.progress_call_count)
                      << " progress_pop_delta="
                      << (remote_debug_after.progress_pop_count - remote_debug_before.progress_pop_count)
                      << " progress_empty_delta="
                      << (remote_debug_after.progress_empty_count - remote_debug_before.progress_empty_count)
                      << " progress_lock_busy_delta="
                      << (remote_debug_after.progress_lock_busy_count - remote_debug_before.progress_lock_busy_count)
                      << " progress_gate_skip_delta="
                      << (remote_debug_after.progress_gate_skip_count - remote_debug_before.progress_gate_skip_count)
                      << std::endl;
            if (remote_debug_verbose &&
                !remote_queue_issue_after.empty() &&
                remote_queue_issue_after.size() == remote_queue_submit_lock_after.size() &&
                remote_queue_issue_after.size() == remote_queue_issue_before.size() &&
                remote_queue_submit_lock_after.size() == remote_queue_submit_lock_before.size()) {
                std::cout << "remote iter=" << id << " queue_submit_debug";
                for (size_t queue = 0; queue < remote_queue_issue_after.size(); ++queue) {
                    std::cout << " q" << queue
                              << "=issue:"
                              << (remote_queue_issue_after[queue] - remote_queue_issue_before[queue])
                              << "/lock:"
                              << (remote_queue_submit_lock_after[queue] -
                                  remote_queue_submit_lock_before[queue]);
                }
                std::cout << std::endl;
            }
            slot_alloc_eagain_delta =
                bridge_debug_after.slot_alloc_eagain_count - bridge_debug_before.slot_alloc_eagain_count;
            bounce_buffer_eagain_delta =
                bridge_debug_after.bounce_buffer_eagain_count - bridge_debug_before.bounce_buffer_eagain_count;
            transport_submit_eagain_delta =
                bridge_debug_after.transport_submit_eagain_count -
                bridge_debug_before.transport_submit_eagain_count;
            completion_ring_full_delta =
                bridge_debug_after.completion_ring_full_count -
                bridge_debug_before.completion_ring_full_count;
            if (remote_debug_verbose ||
                slot_alloc_eagain_delta != 0 ||
                bounce_buffer_eagain_delta != 0 ||
                transport_submit_eagain_delta != 0 ||
                completion_ring_full_delta != 0) {
                std::cout << "remote iter=" << id
                          << " bridge_debug slot_alloc_eagain_delta="
                          << slot_alloc_eagain_delta
                          << " request_ring_empty_delta="
                          << (bridge_debug_after.request_ring_empty_count -
                              bridge_debug_before.request_ring_empty_count)
                          << " bounce_buffer_eagain_delta="
                          << bounce_buffer_eagain_delta
                          << " transport_submit_eagain_delta="
                          << transport_submit_eagain_delta
                          << " completion_ring_full_delta="
                          << completion_ring_full_delta
                          << std::endl;
            }
        }
#endif
        std::cout << std::endl;
        }

        cuda_err_chk(cudaDeviceSynchronize());

        if (d_assignment != nullptr) {
            cuda_err_chk(cudaFree(d_assignment));
        }
        if (d_async_stats != nullptr) {
            cuda_err_chk(cudaFree(d_async_stats));
        }
        cuda_err_chk(cudaFree(d_req_count));

#ifdef BAM_ENABLE_NVMF_REMOTE
        int remote_service_error = 0;
        if (remote_service) {
            remote_service->stop();
            remote_service_error = remote_service->service_error();
        }
#endif

        array.reset();
        range.reset();
        page_cache.reset();
#ifdef BAM_ENABLE_NVMF_REMOTE
        remote_service.reset();
#endif

        for (Controller* ctrl : ctrls) {
            delete ctrl;
        }

#ifdef BAM_ENABLE_NVMF_REMOTE
        if (remote_service_error != 0) {
            throw error(string("Remote page-cache bridge service failed: ") +
                        std::to_string(remote_service_error));
        }
#endif

    }
    catch (const error& e) {
        fprintf(stderr, "Unexpected error: %s\n", e.what());
        return 1;
    }



}
