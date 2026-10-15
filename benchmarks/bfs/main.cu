/* References:
 *
 *      Baseline
 *          Harish, Pawan, and P. J. Narayanan.
 *          "Accelerating large graph algorithms on the GPU using CUDA."
 *          International conference on high-performance computing.
 *          Springer, Berlin, Heidelberg, 2007.
 *
 *      Coalesce
 *          Hong, Sungpack, et al.
 *          "Accelerating CUDA graph algorithms at maximum warp."
 *          Acm Sigplan Notices 46.8 (2011): 267-276.
 *
 */

#include <cuda.h>
#include <fstream>
#include <stdint.h>
#include <stdio.h>
#include <iostream>
#include <string.h>
#include <getopt.h>
//#include "helper_cuda.h"
#include <algorithm>
#include <vector>
#include <numeric>
#include <iterator>
#include <math.h>
#include <chrono>
#include <ctime>
#include <ratio>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <stdexcept>
#include <memory>
#include <queue>
#include <limits>
#include <cerrno>
#include <cstdlib>

#include <nvm_ctrl.h>
#include <nvm_types.h>
#include <nvm_queue.h>
#include <nvm_util.h>
#include <nvm_admin.h>
#include <nvm_error.h>
#include <nvm_cmd.h>
#include <buffer.h>
#include "settings.h"
#include <ctrl.h>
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
#include <chrono>
#include <iostream>

using error = std::runtime_error;
using std::string;

static bool env_flag_enabled(const char* name)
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

static uint32_t env_u32_or(const char* name, uint32_t fallback)
{
    const char* value = std::getenv(name);
    char* end = nullptr;
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    const unsigned long parsed = std::strtoul(value, &end, 0);
    if (end == nullptr || *end != '\0' || parsed > UINT32_MAX) {
        return fallback;
    }
    return static_cast<uint32_t>(parsed);
}

static cudaError_t advise_gpu_memory(const void* pointer,
                                     size_t bytes,
                                     cudaMemoryAdvise advice,
                                     int device)
{
#if CUDART_VERSION >= 13000
    cudaMemLocation location = {cudaMemLocationTypeDevice, device};
    return cudaMemAdvise(pointer, bytes, advice, location);
#else
    return cudaMemAdvise(pointer, bytes, advice, device);
#endif
}

#ifdef BAM_ENABLE_NVMF_REMOTE
static PageCacheRemoteServiceOpts
make_remote_service_opts(const Settings& settings, uint32_t page_size)
{
    PageCacheRemoteServiceOpts opts = {};
    opts.name = "nvm_bfs_bench_remote";
    opts.trid = settings.remoteTrid;
    opts.requested_nsid = settings.remoteNsid;
    opts.cuda_device = settings.cudaDevice;
    opts.shm_id = settings.spdkShmId;
    opts.mem_size_mb = static_cast<int>(settings.spdkMemSizeMb);
    opts.hugepage_single_segments = settings.spdkHugepageSingleSegments;
    opts.worker_count = settings.remoteWorkerCount;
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
    opts.enable_cooperative_gpu_bounce = false;
    return opts;
}

static void sync_range_cache_view(range_t<uint64_t>* range,
                                  array_t<uint64_t>* array)
{
    range->sync_cache_view();
    cuda_err_chk(cudaMemcpy(array->adt.d_ranges + range->rdt.range_id,
                            range->d_range_ptr,
                            sizeof(range_d_t<uint64_t>),
                            cudaMemcpyDeviceToDevice));
}
#endif
//const char* const ctrls_paths[] = {"/dev/libnvm0","/dev/libnvm1",   "/dev/libnvm2", "/dev/libnvm3", "/dev/libnvm4", "/dev/libnvm5", "/dev/libnvm6", "/dev/libnvm7", "/dev/libnvm8", "/dev/libnvm9"};
const char* const sam_ctrls_paths[] = {"/dev/libnvm0", "/dev/libnvm1", "/dev/libnvm4", "/dev/libnvm9", "/dev/libnvm2", "/dev/libnvm3", "/dev/libnvm5", "/dev/libnvm6", "/dev/libnvm7", "/dev/libnvm8"};
const char* const intel_ctrls_paths[] = {"/dev/libnvm0", "/dev/libnvm1", "/dev/libnvm2", "/dev/libnvm3", "/dev/libnvm4", "/dev/libnvm5", "/dev/libnvm6", "/dev/libnvm7", "/dev/libnvm8", "/dev/libnvm9"};
//const char* const ctrls_paths[] = {"/dev/libnvm0"};
#define UINT64MAX 0xFFFFFFFFFFFFFFFF

#define MYINFINITY 0xFFFFFFFF

#define WARP_SHIFT 5
#define WARP_SIZE 32

#define CHUNK_SHIFT 3
#define CHUNK_SIZE (1 << CHUNK_SHIFT)

#define BLOCK_NUM 1024ULL

typedef uint64_t EdgeT;

struct LegacyBlockingProfileSummary {
    unsigned long long sampled_warps;
    unsigned long long sampled_edges;
    unsigned long long warps_with_blocking_miss;
    unsigned long long edges_behind_first_blocking_miss;
    unsigned long long total_cycles;
    unsigned long long bfs_compute_cycles;
    unsigned long long cache_access_cycles;
    unsigned long long miss_submit_cycles;
    unsigned long long remote_wait_cycles;
    unsigned long long coalesced_wait_cycles;
    unsigned long long frontier_control_cycles;
    unsigned long long blocked_suffix_histogram[7];
};

__forceinline__ __host__ __device__
uint64_t legacy_profile_mix64(uint64_t value)
{
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebULL;
    value ^= value >> 31;
    return value;
}

typedef enum {
    BASELINE = 0,
    COALESCE = 1,
    COALESCE_CHUNK = 2,
    BASELINE_PC = 3,
    COALESCE_PC = 4, 
    COALESCE_CHUNK_PC = 5,
    FRONTIER_BASELINE = 6,
    FRONTIER_COALESCE = 7,
    FRONTIER_BASELINE_PC = 8,
    FRONTIER_COALESCE_PC = 9,
    BASELINE_PTR_PC = 10,
    COALESCE_PTR_PC = 11,
    COALESCE_CHUNK_PTR_PC = 12,
    FRONTIER_BASELINE_PTR_PC = 13,
    FRONTIER_COALESCE_PTR_PC = 14,
    COALESCE_HASH = 15,
    COALESCE_HASH_PTR_PC = 16,
    COALESCE_COARSE = 18, 
    COALESCE_HASH_COARSE = 19, 
    COALESCE_COARSE_PTR_PC = 20, 
    COALESCE_HASH_COARSE_PTR_PC = 21, 
    COALESCE_HASH_HALF = 22, 
    COALESCE_HASH_HALF_PTR_PC = 23, 
    OPTIMIZED=26,
    OPTIMIZED_PC=27,
    FRONTIER_WINDOW_PC=28,
} impl_type;

enum FrontierWindowMode : uint32_t {
    FRONTIER_WINDOW_SYNC = 1,
    FRONTIER_WINDOW_ASYNC = 2,
    /* Explicit one-page-at-a-time control.  Unlike SYNC, it uses the
     * historical blocking page acquire path and carries no request token. */
    FRONTIER_WINDOW_BLOCKING = 3,
    /* Page-aware control that keeps the window-kernel task executor but
     * reads edges through legacy bam_ptr.  It isolates executor organization
     * from tokenized page acquisition. */
    FRONTIER_WINDOW_POINTER_CONTROL = 4,
};

static constexpr uint32_t kFrontierWindowThreads = 128;
static constexpr uint32_t kFrontierWindowWarpsPerBlock =
    kFrontierWindowThreads / WARP_SIZE;

typedef enum {
    GPUMEM = 0,
    UVM_READONLY = 1,
    UVM_DIRECT = 2,
    UVM_READONLY_NVLINK = 3,
    UVM_DIRECT_NVLINK = 4,
    DRAGON_MAP = 5,
    BAFS_DIRECT = 6,
} mem_type;

static bool is_page_cache_impl(impl_type type)
{
    return type == BASELINE_PC || type == COALESCE_PC ||
           type == COALESCE_CHUNK_PC || type == FRONTIER_BASELINE_PC ||
           type == FRONTIER_COALESCE_PC ||
           type == FRONTIER_COALESCE_PTR_PC ||
           type == COALESCE_COARSE_PTR_PC ||
           type == COALESCE_HASH_PTR_PC ||
           type == COALESCE_HASH_COARSE_PTR_PC ||
           type == COALESCE_HASH_HALF_PTR_PC || type == OPTIMIZED_PC ||
           type == FRONTIER_WINDOW_PC;
}

static bool is_frontier_impl(impl_type type)
{
    return type == FRONTIER_BASELINE || type == FRONTIER_COALESCE ||
           type == FRONTIER_BASELINE_PC ||
           type == FRONTIER_COALESCE_PC ||
           type == FRONTIER_COALESCE_PTR_PC ||
           type == FRONTIER_WINDOW_PC;
}

static std::vector<uint32_t>
cpu_bfs_labels(const std::vector<uint64_t>& offsets,
               const std::vector<uint64_t>& edges,
               uint32_t source)
{
    const size_t vertex_count = offsets.size() - 1;
    std::vector<uint32_t> labels(vertex_count, MYINFINITY);
    std::queue<uint32_t> frontier;
    labels[source] = 0;
    frontier.push(source);
    while (!frontier.empty()) {
        const uint32_t vertex = frontier.front();
        frontier.pop();
        for (uint64_t edge = offsets[vertex]; edge < offsets[vertex + 1];
             ++edge) {
            if (edge >= edges.size() || edges[edge] >= vertex_count) {
                throw error("graph contains an out-of-range edge");
            }
            const uint32_t neighbor = static_cast<uint32_t>(edges[edge]);
            if (labels[neighbor] == MYINFINITY) {
                labels[neighbor] = labels[vertex] + 1;
                frontier.push(neighbor);
            }
        }
    }
    return labels;
}



//TODO: Templatize
//TODO: winnerList is initialized to UINT64MAX
// launch params - number of vertices and each thread does a scatter operation. 
__global__ __launch_bounds__(128,16)
void kernel_first_vertex_step1(uint64_t vertex_count, uint64_t *vertexList, uint64_t num_elems_in_cl, unsigned long long int *winnerList){
   const uint64_t tid = blockDim.x * blockIdx.x + threadIdx.x; 

   if(tid < vertex_count){
       unsigned long long int clid = (unsigned long long int) vertexList[tid]/(unsigned long long int)num_elems_in_cl;
       atomicMin(&(winnerList[clid]), tid);
   }
}



//TODO: Templatize the kernel for clstart and clend.
//TODO: launch param: number of CL lines in the data. 
__global__ __launch_bounds__(128,16)
void kernel_first_vertex_step2(uint64_t n_cachelines, uint64_t *vertexList, unsigned long long int *winnerList, uint64_t num_elems_in_cl, uint64_t *firstVertexList){

    const uint64_t tid = blockDim.x * blockIdx.x + threadIdx.x; 
    
    //const uint64_t clstart = tid*num_elems_in_cl; 
    //const uint64_t clend   = (tid+1)*num_elems_in_cl; 

    //check if the cacheline is filled by backtracking. If the winner array has value of RANDMAX, then it should be filled by the backtracking.
    if(tid < n_cachelines){
        uint64_t wid = winnerList[tid]; 
        if(wid!=UINT64MAX){

            uint64_t winVertval = vertexList[wid];

            uint64_t fringes = winVertval % num_elems_in_cl;
            if((fringes == 0)){
                firstVertexList[tid] = wid;
                bool backtrack = false; 
                uint64_t i =1; 
                while(!backtrack){
     //               printf("I got called : %llu\n", i);
                    backtrack = true; 
                    int64_t tmptid = (int64_t)tid- (int64_t)i;
                    if(tmptid>=0){
                        uint64_t pwid = winnerList[tid-i]; 
                        if(pwid == UINT64MAX){
                            backtrack  = false; 
                            firstVertexList[tid-i] = wid-1; 
                        }
                        else {
                            backtrack = true; 
                        }
                    }
                    i++; 
                }
            } else {
                wid                  = wid - 1; 
                uint64_t currVertval = vertexList[wid]; 
                uint64_t nsize       = winVertval - currVertval - fringes; 

                uint64_t backtrackItr = (nsize + num_elems_in_cl)/num_elems_in_cl; 
                for(uint64_t i = 0; i < backtrackItr ; i++){
                    if( (tid-i)>=0 )
                       firstVertexList[tid-i] = wid; //TODO: does this required to be atomicMin?  
                }
            }
        }
    }
}

__global__ __launch_bounds__(128,16)
void kernel_verify(uint64_t count, unsigned long long int *list, uint64_t condval, uint8_t type){
    const uint64_t tid = blockDim.x * blockIdx.x + threadIdx.x; 
    
    if(tid < count){
        switch(type){
            case 1: {
                    if(list[tid] != condval){
                        printf("index %llu is incorrect and has value :%llu \n",(unsigned long long int) tid, list[tid]);
                    }
                    break;
            }
            case 2: {
                    if(list[tid] == condval){
                        printf("index %llu is incorrect and has value :%llu \n",(unsigned long long int) tid, list[tid]);
                    }
                    break;
            }
        }
    }
}






__global__ __launch_bounds__(128,16)
void kernel_frontier_baseline(unsigned int *label, const unsigned int level, const uint64_t vertex_count,
                                const uint64_t *vertexList, const EdgeT *edgeList, const uint64_t curr_frontier_size, unsigned long long int *changed,
                                const uint32_t *curr_frontier, uint32_t *next_frontier) {
    //const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    //const uint64_t warpIdx = tid >> WARP_SHIFT;
    const uint32_t laneIdx = tid &  ((1 << WARP_SHIFT) - 1);

    if (tid < curr_frontier_size) {
        const uint32_t nid = curr_frontier[tid];
        const uint64_t start = vertexList[nid];
        const uint64_t end = vertexList[nid+1];

        for (uint64_t i = start; i < end; i++) {
            const EdgeT next = edgeList[i];

            if(label[next] == MYINFINITY) {
                //unsigned int prev = atomicExch(label+next, level+1);
                //if (prev == MYINFINITY) {
                    //performance code
                    // unsigned int pre_val = atomicCAS(&(label[next]),(unsigned int)MYINFINITY,(unsigned int)(level+1));
                    // if(pre_val == MYINFINITY){
                    //     atomicAdd(&globalvisitedcount_d[0], (unsigned long long int)(vertexList[next+1] - vertexList[next]));
                    // }
                    // *changed = true;

                    // uint32_t mask = __activemask();

                    // int leader = __ffs(mask) - 1;
                    // unsigned long long int pos;
                    // if (laneIdx == leader) {
                    //     pos = atomicAdd(changed, (unsigned long long int)__popc(mask));

                    // }
                    label[next] = level + 1;
                    uint64_t mypos = atomicAdd(changed, 1);
                    //pos = __shfl_sync(mask, pos, leader);

                    //unsigned long long int mypos = (pos) + __popc(mask & ((1 << laneIdx) - 1));

                    next_frontier[mypos] = next;

                //}

            }
        }
    }


}

__global__ __launch_bounds__(128,16)
void kernel_frontier_coalesce(unsigned int *label, const unsigned int level, const uint64_t vertex_count,
                                const uint64_t *vertexList, const EdgeT *edgeList, const uint64_t curr_frontier_size, unsigned long long int *changed,
                                const uint32_t *curr_frontier, uint32_t *next_frontier,
                                const uint64_t worker_warps) {
    //const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t warpIdx = tid >> WARP_SHIFT;
    const uint64_t laneIdx = tid & ((1 << WARP_SHIFT) - 1);

    if (warpIdx < worker_warps) {
      for (uint64_t task = warpIdx; task < curr_frontier_size; task += worker_warps) {
        const uint32_t nid = curr_frontier[task];
        const uint64_t start = vertexList[nid];
        const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
        const uint64_t end = vertexList[nid+1];


        for (uint64_t i = shift_start + laneIdx; i < end; i += WARP_SIZE) {
            if (i >= start) {
                const EdgeT next = edgeList[i];

                if(label[next] == MYINFINITY) {
                    uint32_t prev = atomicExch(label+next, level+1);
                    if (prev == MYINFINITY) {


                        //label[next] = level + 1;
                        uint32_t mask = __activemask();
                        uint32_t leader = __ffs(mask) - 1;
                        unsigned long long pos;
                        if (laneIdx == leader)
                            pos = atomicAdd(changed, __popc(mask));
                        pos = __shfl_sync(mask, pos, leader);
                        uint64_t mypos = pos + __popc(mask & ((1 << laneIdx) - 1));

                        //uint64_t mypos = atomicAdd(changed, 1);
                        next_frontier[mypos] = next;
                    }

                }
            }
        }
      }
    }


}

__global__ __launch_bounds__(128,16)
void kernel_frontier_baseline_pc(unsigned int *label, const unsigned int level, const uint64_t vertex_count,
                                const uint64_t *vertexList, array_d_t<uint64_t>* da, const uint64_t curr_frontier_size, unsigned long long int *changed,
                                const uint32_t *curr_frontier, uint32_t *next_frontier) {
    //const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    //const uint64_t warpIdx = tid >> WARP_SHIFT;
    const uint32_t laneIdx = tid &  ((1 << WARP_SHIFT) - 1);

    if (tid < curr_frontier_size) {
        const uint32_t nid = curr_frontier[tid];
        const uint64_t start = vertexList[nid];
        const uint64_t end = vertexList[nid+1];

        for (uint64_t i = start; i < end; i++) {
            const EdgeT next = da->seq_read(i);

            if(label[next] == MYINFINITY) {
                unsigned int prev = atomicExch(label+next, level+1);
                if (prev == MYINFINITY) {
                    //performance code
                    // unsigned int pre_val = atomicCAS(&(label[next]),(unsigned int)MYINFINITY,(unsigned int)(level+1));
                    // if(pre_val == MYINFINITY){
                    //     atomicAdd(&globalvisitedcount_d[0], (unsigned long long int)(vertexList[next+1] - vertexList[next]));
                    // }
                    // *changed = true;

                    uint32_t mask = __activemask();

                    int leader = __ffs(mask) - 1;
                    unsigned long long int pos;
                    if (laneIdx == leader) {
                        pos = atomicAdd(changed, (unsigned long long int)__popc(mask));

                    }
                    label[next] = level + 1;
                    //uint64_t mypos = atomicAdd(changed, 1);
                    pos = __shfl_sync(mask, pos, leader);

                    unsigned long long int mypos = (pos) + __popc(mask & ((1 << laneIdx) - 1));

                    next_frontier[mypos] = next;

                }

            }
        }
    }


}

__global__ __launch_bounds__(128,16)
void kernel_frontier_coalesce_pc(unsigned int *label, const unsigned int level, const uint64_t vertex_count,
                                const uint64_t *vertexList, array_d_t<uint64_t>* da, const uint64_t curr_frontier_size, unsigned long long int *changed,
                                const uint32_t *curr_frontier, uint32_t *next_frontier) {
    //const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t warpIdx = tid >> WARP_SHIFT;
    const uint64_t laneIdx = tid & ((1 << WARP_SHIFT) - 1);

    if (warpIdx < curr_frontier_size) {
        const uint32_t nid = curr_frontier[warpIdx];
        const uint64_t start = vertexList[nid];
        const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
        const uint64_t end = vertexList[nid+1];


        for (uint64_t i = shift_start + laneIdx; i < end; i += WARP_SIZE) {
            if (i >= start) {
                const EdgeT next = da->seq_read(i);

                if(label[next] == MYINFINITY) {
                    uint32_t prev = atomicExch(label+next, level+1);
                    if (prev == MYINFINITY) {


                        //label[next] = level + 1;
                        uint32_t mask = __activemask();
                        uint32_t leader = __ffs(mask) - 1;
                        unsigned long long pos;
                        if (laneIdx == leader)
                            pos = atomicAdd(changed, __popc(mask));
                        pos = __shfl_sync(mask, pos, leader);
                        uint64_t mypos = pos + __popc(mask & ((1 << laneIdx) - 1));

                        //uint64_t mypos = atomicAdd(changed, 1);
                        next_frontier[mypos] = next;
                    }

                }
            }
        }
    }
}


__global__ __launch_bounds__(128,16)
void kernel_frontier_coalesce_ptr_pc(unsigned int *label, const unsigned int level, const uint64_t vertex_count,
                                const uint64_t *vertexList, array_d_t<uint64_t>* da, const uint64_t curr_frontier_size, unsigned long long int *changed,
                                const uint32_t *curr_frontier, uint32_t *next_frontier,
                                LegacyBlockingProfileSummary* profile_summary,
                                LegacyBlockingWarpProfile* profile_records,
                                const uint32_t profile_sample_rate,
                                const uint32_t profile_seed) {
    //const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t warpIdx = tid >> WARP_SHIFT;
    const uint64_t laneIdx = tid & ((1 << WARP_SHIFT) - 1);

    if (warpIdx < curr_frontier_size) {
      const uint32_t nid = curr_frontier[warpIdx];
      const uint64_t start = vertexList[nid];
      const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
      const uint64_t end = vertexList[nid+1];
      const uint64_t sample_phase = profile_sample_rate == 0 ? 0 :
          legacy_profile_mix64(((uint64_t)level << 32) ^ profile_seed) %
              profile_sample_rate;
      const bool sampled = profile_summary != nullptr &&
          profile_records != nullptr && profile_sample_rate != 0 &&
          (warpIdx + sample_phase) % profile_sample_rate == 0;
      LegacyBlockingWarpProfile* warp_profile = nullptr;
      uint64_t total_start = 0;
      uint64_t access_cycles = 0;
      uint64_t compute_cycles = 0;

      if (sampled) {
          warp_profile = profile_records +
              (warpIdx + sample_phase) / profile_sample_rate;
          if (laneIdx == 0) {
              warp_profile->miss_submit_cycles = 0;
              warp_profile->remote_wait_cycles = 0;
              warp_profile->coalesced_wait_cycles = 0;
              warp_profile->first_blocking_edge = UINT64MAX;
              total_start = clock64();
          }
          __syncwarp();
      }
      bam_ptr<uint64_t> ptr(da, warp_profile, end);


        for (uint64_t base = shift_start; base < end; base += WARP_SIZE) {
            const uint64_t i = base + laneIdx;
            uint64_t access_start = 0;
            uint64_t compute_start = 0;
             if (sampled) {
                __syncwarp();
                if (laneIdx == 0) access_start = clock64();
            }
            EdgeT next = 0;
            if (i >= start && i < end) {
                //const EdgeT next = da->seq_read(i);
                /* Neighbor lists are immutable.  Do not use bam_ptr's
                 * mutable subscript here: it marks a newly entered page
                 * DIRTY and turns every later eviction into a remote
                 * writeback. */
                next = ptr.read(i);
            }
            if (sampled) {
                __syncwarp();
                if (laneIdx == 0) {
                    access_cycles += clock64() - access_start;
                    compute_start = clock64();
                }
            }

            if (i >= start && i < end) {
                if(label[next] == MYINFINITY) {
                    uint32_t prev = atomicExch(label+next, level+1);
                    if (prev == MYINFINITY) {
                        //label[next] = level + 1;
                        uint32_t mask = __activemask();
                        uint32_t leader = __ffs(mask) - 1;
                        unsigned long long pos;
                        if (laneIdx == leader)
                            pos = atomicAdd(changed, __popc(mask));
                        pos = __shfl_sync(mask, pos, leader);
                        uint64_t mypos = pos + __popc(mask & ((1 << laneIdx) - 1));

                        //uint64_t mypos = atomicAdd(changed, 1);
                        next_frontier[mypos] = next;
                    }

                }
            }
            if (sampled) {
                __syncwarp();
                if (laneIdx == 0) {
                    compute_cycles += clock64() - compute_start;
                }
            }
        }
        ptr.fini();
        if (sampled) {
            __syncwarp();
            if (laneIdx == 0) {
                const uint64_t total_cycles = clock64() - total_start;
                const uint64_t raw_submit_cycles =
                    warp_profile->miss_submit_cycles;
                const uint64_t raw_remote_cycles =
                    warp_profile->remote_wait_cycles;
                const uint64_t raw_follower_cycles =
                    warp_profile->coalesced_wait_cycles;
                const uint64_t raw_classified_access = raw_submit_cycles +
                    raw_remote_cycles + raw_follower_cycles;
                uint64_t submit_cycles = raw_submit_cycles;
                uint64_t remote_cycles = raw_remote_cycles;
                uint64_t follower_cycles = raw_follower_cycles;
                uint64_t cache_cycles = 0;
                if (raw_classified_access > access_cycles &&
                    raw_classified_access != 0) {
                    /* A warp can touch two pages in one SIMD instruction.
                     * Their owner/follower intervals overlap in wall-clock
                     * time, so scale them back to the measured warp access
                     * interval to preserve an exclusive breakdown. */
                    const double scale =
                        (double)access_cycles / (double)raw_classified_access;
                    submit_cycles = (uint64_t)(raw_submit_cycles * scale);
                    remote_cycles = (uint64_t)(raw_remote_cycles * scale);
                    follower_cycles = access_cycles - submit_cycles -
                        remote_cycles;
                } else {
                    cache_cycles = access_cycles - raw_classified_access;
                }
                const uint64_t classified_total = access_cycles +
                    compute_cycles;
                const uint64_t control_cycles = total_cycles > classified_total ?
                    total_cycles - classified_total : 0;

                atomicAdd(&profile_summary->sampled_warps, 1ULL);
                atomicAdd(&profile_summary->sampled_edges,
                          (unsigned long long)(end - start));
                atomicAdd(&profile_summary->total_cycles,
                          (unsigned long long)total_cycles);
                atomicAdd(&profile_summary->bfs_compute_cycles,
                          (unsigned long long)compute_cycles);
                atomicAdd(&profile_summary->cache_access_cycles,
                          (unsigned long long)cache_cycles);
                atomicAdd(&profile_summary->miss_submit_cycles,
                          (unsigned long long)submit_cycles);
                atomicAdd(&profile_summary->remote_wait_cycles,
                          (unsigned long long)remote_cycles);
                atomicAdd(&profile_summary->coalesced_wait_cycles,
                          (unsigned long long)follower_cycles);
                atomicAdd(&profile_summary->frontier_control_cycles,
                          (unsigned long long)control_cycles);

                if (warp_profile->first_blocking_edge != UINT64MAX) {
                    const uint64_t remaining = end >
                        warp_profile->first_blocking_edge ?
                        end - warp_profile->first_blocking_edge : 0;
                    uint32_t bucket = 0;
                    if (remaining > 1024) bucket = 6;
                    else if (remaining > 256) bucket = 5;
                    else if (remaining > 64) bucket = 4;
                    else if (remaining > 16) bucket = 3;
                    else if (remaining > 4) bucket = 2;
                    else if (remaining > 1) bucket = 1;
                    atomicAdd(&profile_summary->warps_with_blocking_miss,
                              1ULL);
                    atomicAdd(&profile_summary->edges_behind_first_blocking_miss,
                              (unsigned long long)remaining);
                    atomicAdd(&profile_summary->blocked_suffix_histogram[bucket],
                              1ULL);
                }
            }
        }
    }
}

struct BfsFrontierTaskPayload {
    uint32_t vertex;
    uint32_t queue_hint;
    uint32_t cache_slot;
    uint64_t current_edge;
    uint64_t edge_end;
    uint64_t page_edge_end;
    uint64_t logical_page;
};

/*
 * Pointer-control, blocking, single-task continuation, and multi-task
 * continuation modes share frontier assignment and neighbor expansion.
 * POINTER_CONTROL retains bam_ptr edge loads while using this page-aware task
 * executor. BLOCKING calls acquire_page and releases after each scanned page.
 * SYNC uses one tokenized task and polls it in place. ASYNC uses a larger
 * window and can execute another READY task while a page is PENDING.
 */
__global__ __launch_bounds__(kFrontierWindowThreads)
void kernel_frontier_window_pc(unsigned int* label,
                              const unsigned int level,
                              const uint64_t vertex_count,
                              const uint64_t* vertex_list,
                              array_d_t<uint64_t>* edge_array,
                              const uint64_t frontier_size,
                              unsigned long long* next_frontier_size,
                              const uint32_t* current_frontier,
                              uint32_t* next_frontier,
                              const FrontierWindowMode mode,
                              const uint32_t window,
                              const uint64_t worker_warps,
                              AsyncPageCacheStats* stats)
{
    __shared__ AsyncPageCacheTask<BfsFrontierTaskPayload>
        tasks[kFrontierWindowWarpsPerBlock][kMaxAsyncPageCacheWindow];
    __shared__ uint64_t next_task[kFrontierWindowWarpsPerBlock];
    __shared__ int selected_task[kFrontierWindowWarpsPerBlock];
    __shared__ int keep_running[kFrontierWindowWarpsPerBlock];

    const uint32_t local_warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t warp_id =
        static_cast<uint64_t>(blockIdx.x) *
            kFrontierWindowWarpsPerBlock + local_warp;
    const uint32_t effective_window =
        mode == FRONTIER_WINDOW_ASYNC ? window : 1u;
    range_d_t<uint64_t>* range = &edge_array->d_ranges[0];
    bam_ptr<uint64_t> legacy_ptr(edge_array);

    if (warp_id >= worker_warps) {
        return;
    }

    if (lane == 0) {
        next_task[local_warp] = warp_id;
        selected_task[local_warp] = -1;
        keep_running[local_warp] = 1;
        for (uint32_t slot = 0; slot < effective_window; ++slot) {
            reset_async_page_cache_task(&tasks[local_warp][slot]);
        }
    }
    __syncwarp();

    while (keep_running[local_warp] != 0) {
        if (lane == 0) {
            int selected = -1;
            uint32_t pending = 0;
            bool any_active = false;

            for (uint32_t slot = 0; slot < effective_window; ++slot) {
                AsyncPageCacheTask<BfsFrontierTaskPayload>* task =
                    &tasks[local_warp][slot];

                if (task->state == ASYNC_PAGE_CACHE_TASK_EMPTY &&
                    next_task[local_warp] < frontier_size) {
                    const uint64_t frontier_index = next_task[local_warp];
                    const uint32_t vertex =
                        current_frontier[frontier_index];
                    next_task[local_warp] += worker_warps;
                    task->payload.vertex = vertex;
                    task->payload.queue_hint =
                        static_cast<uint32_t>(frontier_index);
                    task->payload.current_edge = vertex_list[vertex];
                    task->payload.edge_end = vertex_list[vertex + 1];
                    task->token = {};
                    task->suspended = 0;
                    task->submission_counted = 0;
                    task->eviction_counted = 0;
                    task->follower_counted = 0;
                    task->state = task->payload.current_edge <
                                          task->payload.edge_end ?
                        ASYNC_PAGE_CACHE_TASK_WAITING :
                        ASYNC_PAGE_CACHE_TASK_EMPTY;
                }

                if (task->state == ASYNC_PAGE_CACHE_TASK_EMPTY) {
                    continue;
                }
                any_active = true;

                if (task->state == ASYNC_PAGE_CACHE_TASK_WAITING) {
                    uint32_t cache_slot = 0;
                    PageCacheReadStatus status;
                    const uint64_t current_edge = task->payload.current_edge;
                    const uint64_t logical_page = range->get_page(current_edge);
                    const uint64_t byte_in_page =
                        range->get_subindex(current_edge);
                    const uint64_t edges_in_page =
                        (range->cache.page_size - byte_in_page) /
                        sizeof(uint64_t);
                    const uint64_t remaining =
                        task->payload.edge_end - current_edge;
                    const uint64_t page_edges =
                        remaining < edges_in_page ? remaining : edges_in_page;

                    task->payload.logical_page = logical_page;
                    task->payload.page_edge_end = current_edge + page_edges;
                    if (mode == FRONTIER_WINDOW_POINTER_CONTROL) {
                        /* No explicit page request: retain legacy bam_ptr
                         * miss behavior while preserving the task executor. */
                        status = PAGE_CACHE_READ_READY;
                    } else if (mode == FRONTIER_WINDOW_BLOCKING) {
                        task->payload.cache_slot = static_cast<uint32_t>(
                            range->acquire_page(logical_page, 1, false, 0,
                                                task->payload.queue_hint));
                        status = PAGE_CACHE_READ_READY;
                    } else if (task->token.pin_held) {
                        status = range->poll_page_read_async(&task->token,
                                                             8, &cache_slot);
                    } else {
                        status = range->try_acquire_page_async(
                            logical_page,
                            task->payload.queue_hint,
                            static_cast<uint32_t>(page_edges),
                            static_cast<uint32_t>(page_edges < 32 ?
                                page_edges : 32),
                            false,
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
                        ++pending;
                    } else {
                        atomicAdd(&stats->errors, 1ULL);
                        page_cache_remote_fail(
                            "frontier-window BFS adjacency read failed",
                            task->token.request.remote_queue,
                            task->token.request.opcode,
                            range->get_backing_page(logical_page) *
                                range->cache.n_blocks_per_page,
                            range->cache.n_blocks_per_page,
                            task->token.cache_slot,
                            task->token.error != 0 ? task->token.error : -EIO);
                    }
                }

                if (task->state == ASYNC_PAGE_CACHE_TASK_READY &&
                    selected < 0) {
                    selected = static_cast<int>(slot);
                }
            }

            atomicMax(&stats->max_pending_per_warp, pending);
            if (pending != 0) {
                atomicAdd(&stats->pending_rounds, 1ULL);
                if (selected >= 0) {
                    atomicAdd(&stats->ready_while_pending, 1ULL);
                }
            }
            selected_task[local_warp] = selected;
            keep_running[local_warp] =
                selected >= 0 || any_active ||
                next_task[local_warp] < frontier_size;
        }
        __syncwarp();

        const int selected = selected_task[local_warp];
        if (selected >= 0) {
            AsyncPageCacheTask<BfsFrontierTaskPayload>* task =
                &tasks[local_warp][selected];
            uint8_t* page = nullptr;
            if (mode != FRONTIER_WINDOW_POINTER_CONTROL) {
                page = reinterpret_cast<uint8_t*>(
                    range->get_cache_page_addr(
                        mode == FRONTIER_WINDOW_BLOCKING ?
                            task->payload.cache_slot : task->token.cache_slot));
            }
            const uint64_t page_first_edge = task->payload.current_edge;
            const uint64_t page_edge_end = task->payload.page_edge_end;
            const uint64_t first_byte = range->get_subindex(page_first_edge);

            for (uint64_t edge_base = page_first_edge;
                 edge_base < page_edge_end;
                 edge_base += 32) {
                const uint64_t edge = edge_base + lane;
                uint64_t neighbor = 0;
                bool discovered = false;
                if (edge < page_edge_end) {
                    if (mode == FRONTIER_WINDOW_POINTER_CONTROL) {
                        neighbor = legacy_ptr[edge];
                    } else {
                        const uint64_t byte_offset = first_byte +
                            (edge - page_first_edge) * sizeof(uint64_t);
                        neighbor = *reinterpret_cast<const uint64_t*>(
                            page + byte_offset);
                    }
                }
                if (edge < page_edge_end && neighbor < vertex_count) {
                    discovered = atomicCAS(label + neighbor,
                                           static_cast<unsigned int>(MYINFINITY),
                                           level + 1) == MYINFINITY;
                }
                const uint32_t discovered_mask =
                    __ballot_sync(0xffffffffu, discovered);
                if (discovered) {
                    const uint32_t leader = __ffs(discovered_mask) - 1;
                    unsigned long long base = 0;
                    if (lane == leader) {
                        base = atomicAdd(next_frontier_size,
                                         static_cast<unsigned long long>(
                                             __popc(discovered_mask)));
                    }
                    base = __shfl_sync(discovered_mask, base, leader);
                    const uint32_t lower_lanes = lane == 0 ? 0u :
                        ((1u << lane) - 1u);
                    next_frontier[base +
                        __popc(discovered_mask & lower_lanes)] =
                        static_cast<uint32_t>(neighbor);
                }
            }
            __syncwarp();

            if (lane == 0) {
                if (mode == FRONTIER_WINDOW_POINTER_CONTROL) {
                    /* bam_ptr owns its implicit cache reference lifecycle. */
                } else if (mode == FRONTIER_WINDOW_BLOCKING) {
                    range->release_page(task->payload.logical_page);
                } else {
                    range->release_page_async(&task->token);
                }
                task->payload.current_edge = task->payload.page_edge_end;
                if (task->payload.current_edge >= task->payload.edge_end) {
                    reset_async_page_cache_task(task);
                } else {
                    task->state = ASYNC_PAGE_CACHE_TASK_WAITING;
                    task->suspended = 0;
                    task->submission_counted = 0;
                    task->eviction_counted = 0;
                    task->follower_counted = 0;
                }
            }
        } else if (keep_running[local_warp] != 0) {
            /* In sync mode window is exactly one, so PENDING can only return
             * here and the warp polls the same task again.  Async mode has
             * already scanned every slot for another READY task. */
            __nanosleep(64);
        }
        __syncwarp();
    }
}



__global__ void kernel_baseline(uint32_t *label, const uint32_t level, const uint64_t vertex_count, 
                        const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed, unsigned long long int *globalvisitedcount_d, unsigned long long int *vertexVisitCount_d
    ) {
    const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;

    // if(tid==0)
    //         printf("Warning: The code is not optimal because of additional counters added for profiling\n");

    if(tid < vertex_count && label[tid] == level) {
        const uint64_t start = vertexList[tid];
        const uint64_t end = vertexList[tid+1];

        for(uint64_t i = start; i < end; i++) {
            const EdgeT next = edgeList[i];
            //performance code
            // atomicAdd(&vertexVisitCount_d[next], 1);

            if(label[next] == MYINFINITY) {
                //performance code
                // unsigned int pre_val = atomicCAS(&(label[next]),(unsigned int)MYINFINITY,(unsigned int)(level+1));
                // if(pre_val == MYINFINITY){
                //     atomicAdd(&globalvisitedcount_d[0], (unsigned long long int)(vertexList[next+1] - vertexList[next]));
                // }
                // *changed = true;

                label[next] = level + 1;
                *changed = true;
            }
        }
    }
}



__global__ __launch_bounds__(128,16)
void kernel_baseline_pc(array_d_t<uint64_t>* da, uint32_t *label, const uint32_t level, const uint64_t vertex_count,
                        const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed, unsigned long long int *globalvisitedcount_d, unsigned long long int *vertexVisitCount_d
    ) {
    const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;

//    array_d_t<uint64_t> d_array = *da;
    // if(tid==0)
    //         printf("Warning: The code is not optimal because of additional counters added for profiling\n");

    if(tid < vertex_count && label[tid] == level) {
        const uint64_t start = vertexList[tid];
        const uint64_t end = vertexList[tid+1];

        for(uint64_t i = start; i < end; i++) {
            //EdgeT next = da->seq_read(i);
            EdgeT next = da->seq_read(i);
//                printf("tid: %llu, idx: %llu next: %llu\n", (unsigned long long) tid, (unsigned long long) i, (unsigned long long) next);
            //performance code
            // atomicAdd(&vertexVisitCount_d[next], 1);

            if(label[next] == MYINFINITY) {
                //performance code
                // unsigned int pre_val = atomicCAS(&(label[next]),(unsigned int)MYINFINITY,(unsigned int)(level+1));
                // if(pre_val == MYINFINITY){
                //     atomicAdd(&globalvisitedcount_d[0], (unsigned long long int)(vertexList[next+1] - vertexList[next]));
                // }
                // *changed = true;

                label[next] = level + 1;
                *changed = true;
            }
        }
    }
}





__global__ void kernel_coalesce(uint32_t *label, const uint32_t level, const uint64_t vertex_count, const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed) {
    const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t warpIdx = tid >> WARP_SHIFT;
    const uint64_t laneIdx = tid & ((1 << WARP_SHIFT) - 1);
    
    if(warpIdx < vertex_count && label[warpIdx] == level) {
        const uint64_t start = vertexList[warpIdx];
        const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
        const uint64_t end = vertexList[warpIdx+1];

        for(uint64_t i = shift_start + laneIdx; i < end; i += WARP_SIZE) {
//        printf("Inside kernel %llu %llu %llu\n", (unsigned long long) i, (unsigned long long)start, (unsigned long long) (end-start));

            if (i >= start) {
                const EdgeT next = edgeList[i];
  //printf("tid: %llu, idx: %llu next: %llu\n", (unsigned long long) tid, (unsigned long long) i, (unsigned long long) next);

                if(label[next] == MYINFINITY) {

                //    if(level ==0)
                //            printf("tid:%llu, level:%llu, next: %llu start:%llu end:%llu\n", tid, (unsigned long long)level, (unsigned long long)next, (unsigned long long)start, (unsigned long long)end);
                    label[next] = level + 1;
                    *changed = true;
                }
            }
        }
    }
}




__global__ __launch_bounds__(128,16)
void kernel_coalesce_pc(array_d_t<uint64_t>* da, uint32_t *label, const uint32_t level, const uint64_t vertex_count, const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed) {
    const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t warpIdx = tid >> WARP_SHIFT;
    const uint64_t laneIdx = tid & ((1 << WARP_SHIFT) - 1);
    //array_d_t<uint64_t> d_array = *da;
    if(warpIdx < vertex_count && label[warpIdx] == level) {
        const uint64_t start = vertexList[warpIdx];
        const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
        const uint64_t end = vertexList[warpIdx+1];

        for(uint64_t i = shift_start + laneIdx; i < end; i += WARP_SIZE) {
            if (i >= start) {
                //const EdgeT next = edgeList[i];
                //EdgeT next = da->seq_read(i);
                EdgeT next = da->seq_read(i);
//                printf("tid: %llu, idx: %llu next: %llu\n", (unsigned long long) tid, (unsigned long long) i, (unsigned long long) next);

                if(label[next] == MYINFINITY) {
                //    if(level ==0)
                //            printf("tid:%llu, level:%llu, next: %llu\n", tid, (unsigned long long)level, (unsigned long long)next);
                    label[next] = level + 1;
                    *changed = true;
                }
            }
        }
    }
}

__global__ __launch_bounds__(128,16)
void kernel_coalesce_ptr_pc(array_d_t<uint64_t>* da, uint32_t *label, const uint32_t level, const uint64_t vertex_count, const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed) {
    const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t warpIdx = tid >> WARP_SHIFT;
    const uint64_t laneIdx = tid & ((1 << WARP_SHIFT) - 1);
    //array_d_t<uint64_t> d_array = *da;
    if(warpIdx < vertex_count && label[warpIdx] == level) {
        bam_ptr<uint64_t> ptr(da);
        const uint64_t start = vertexList[warpIdx];
        const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
        const uint64_t end = vertexList[warpIdx+1];

        for(uint64_t i = shift_start + laneIdx; i < end; i += WARP_SIZE) {
            if (i >= start) {
                //const EdgeT next = edgeList[i];
                //EdgeT next = da->seq_read(i);
                EdgeT next = ptr[i];
//                printf("tid: %llu, idx: %llu next: %llu\n", (unsigned long long) tid, (unsigned long long) i, (unsigned long long) next);

                if(label[next] == MYINFINITY) {
                //    if(level ==0)
                //            printf("tid:%llu, level:%llu, next: %llu\n", tid, (unsigned long long)level, (unsigned long long)next);
                    label[next] = level + 1;
                    *changed = true;
                }
            }
        }
    }
}



__global__ __launch_bounds__(128,16)
void kernel_coalesce_coarse(uint32_t *label, const uint32_t level, const uint64_t vertex_count, const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed, uint64_t coarse) {
    const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t warpIdx = tid >> WARP_SHIFT;
    const uint64_t laneIdx = tid & ((1 << WARP_SHIFT) - 1);
    
    for(uint64_t j = 0; j < coarse; j++){
        uint64_t cwarpIdx = warpIdx * coarse + j;
        if(cwarpIdx < vertex_count && label[cwarpIdx] == level) {
            const uint64_t start = vertexList[cwarpIdx];
            const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
            const uint64_t end = vertexList[cwarpIdx+1];

            for(uint64_t i = shift_start + laneIdx; i < end; i += WARP_SIZE) {
    //        printf("Inside kernel %llu %llu %llu\n", (unsigned long long) i, (unsigned long long)start, (unsigned long long) (end-start));

                if (i >= start) {
                    const EdgeT next = edgeList[i];
    //printf("tid: %llu, idx: %llu next: %llu\n", (unsigned long long) tid, (unsigned long long) i, (unsigned long long) next);

                    if(label[next] == MYINFINITY) {

                    //    if(level ==0)
                    //            printf("tid:%llu, level:%llu, next: %llu start:%llu end:%llu\n", tid, (unsigned long long)level, (unsigned long long)next, (unsigned long long)start, (unsigned long long)end);
                        label[next] = level + 1;
                        *changed = true;
                    }
                }
            }
        }
    }
}




__global__ __launch_bounds__(128,16)
void kernel_coalesce_coarse_ptr_pc(array_d_t<uint64_t>* da, uint32_t *label, const uint32_t level, const uint64_t vertex_count, const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed, uint64_t coarse) {
    const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t warpIdx = tid >> WARP_SHIFT;
    const uint64_t laneIdx = tid & ((1 << WARP_SHIFT) - 1);
    bam_ptr<uint64_t> ptr(da);

    for(uint64_t j = 0; j < coarse; j++){
        uint64_t cwarpIdx = warpIdx * coarse + j;
        if(cwarpIdx < vertex_count && label[cwarpIdx] == level) {
            const uint64_t start = vertexList[cwarpIdx];
            const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
            const uint64_t end = vertexList[cwarpIdx+1];

            for(uint64_t i = shift_start + laneIdx; i < end; i += WARP_SIZE) {
    //        printf("Inside kernel %llu %llu %llu\n", (unsigned long long) i, (unsigned long long)start, (unsigned long long) (end-start));

                if (i >= start) {
                    // const EdgeT next = edgeList[i];
                    EdgeT next = ptr[i];
    //printf("tid: %llu, idx: %llu next: %llu\n", (unsigned long long) tid, (unsigned long long) i, (unsigned long long) next);
                    if(label[next] == MYINFINITY) {
                    //    if(level ==0)
                    //            printf("tid:%llu, level:%llu, next: %llu start:%llu end:%llu\n", tid, (unsigned long long)level, (unsigned long long)next, (unsigned long long)start, (unsigned long long)end);
                        label[next] = level + 1;
                        *changed = true;
                    }
                }
            }
        }
    }
}






__global__ __launch_bounds__(128,16)
void kernel_coalesce_hash(uint32_t *label, const uint32_t level, const uint64_t vertex_count, const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed, uint64_t stride) {
    const uint64_t oldtid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t oldwarpIdx = oldtid >> WARP_SHIFT;
    const uint64_t laneIdx = oldtid & ((1 << WARP_SHIFT) - 1);
    uint64_t STRIDE = stride; 
    
    const uint64_t nep = (vertex_count+(STRIDE))/(STRIDE); 
    uint64_t warpIdx = (oldwarpIdx/nep) + ((oldwarpIdx % nep)*(STRIDE));
    
    if(warpIdx < vertex_count && label[warpIdx] == level) {
        const uint64_t start = vertexList[warpIdx];
        const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
        const uint64_t end = vertexList[warpIdx+1];

        for(uint64_t i = shift_start + laneIdx; i < end; i += WARP_SIZE) {
//        printf("Inside kernel %llu %llu %llu\n", (unsigned long long) i, (unsigned long long)start, (unsigned long long) (end-start));

            if (i >= start) {
                const EdgeT next = edgeList[i];
  //printf("tid: %llu, idx: %llu next: %llu\n", (unsigned long long) tid, (unsigned long long) i, (unsigned long long) next);

                if(label[next] == MYINFINITY) {

                //    if(level ==0)
                //            printf("tid:%llu, level:%llu, next: %llu start:%llu end:%llu\n", tid, (unsigned long long)level, (unsigned long long)next, (unsigned long long)start, (unsigned long long)end);
                    label[next] = level + 1;
                    *changed = true;
                }
            }
        }
    }
}



__global__ __launch_bounds__(128,16)
void kernel_coalesce_hash_ptr_pc(array_d_t<uint64_t>* da, uint32_t *label, const uint32_t level, const uint64_t vertex_count, const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed, uint64_t stride) {
    const uint64_t oldtid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t oldwarpIdx = oldtid >> WARP_SHIFT;
    const uint64_t laneIdx = oldtid & ((1 << WARP_SHIFT) - 1);
    uint64_t STRIDE = stride; 
    const uint64_t nep = (vertex_count+(STRIDE))/(STRIDE); 
    uint64_t warpIdx = (oldwarpIdx/nep) + ((oldwarpIdx % nep)*(STRIDE));

    //array_d_t<uint64_t> d_array = *da;
    if(warpIdx < vertex_count && label[warpIdx] == level) {
        bam_ptr<uint64_t> ptr(da);
        const uint64_t start = vertexList[warpIdx];
        const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
        const uint64_t end = vertexList[warpIdx+1];

        for(uint64_t i = shift_start + laneIdx; i < end; i += WARP_SIZE) {
            if (i >= start) {
                //const EdgeT next = edgeList[i];
                //EdgeT next = da->seq_read(i);
                EdgeT next = ptr[i];
//                printf("tid: %llu, idx: %llu next: %llu\n", (unsigned long long) tid, (unsigned long long) i, (unsigned long long) next);

                if(label[next] == MYINFINITY) {
                //    if(level ==0)
                //            printf("tid:%llu, level:%llu, next: %llu\n", tid, (unsigned long long)level, (unsigned long long)next);
                    label[next] = level + 1;
                    *changed = true;
                }
            }
        }
    }
}




__global__ __launch_bounds__(128,16)
void kernel_coalesce_hash_coarse(uint32_t *label, const uint32_t level, const uint64_t vertex_count, const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed,uint64_t coarse, uint64_t stride) {
    const uint64_t oldtid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t oldwarpIdx = oldtid >> WARP_SHIFT;
    const uint64_t laneIdx = oldtid & ((1 << WARP_SHIFT) - 1);
    uint64_t STRIDE = stride; 
    
    const uint64_t nep = (vertex_count+(STRIDE*coarse))/(STRIDE*coarse); 
    uint64_t cwarpIdx = (oldwarpIdx/nep) + ((oldwarpIdx % nep)*(STRIDE));
    
    for(uint64_t j=0; j<coarse; j++){
        uint64_t warpIdx = cwarpIdx*coarse+j;
        if(warpIdx < vertex_count && label[warpIdx] == level) {
            const uint64_t start = vertexList[warpIdx];
            const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
            const uint64_t end = vertexList[warpIdx+1];

            for(uint64_t i = shift_start + laneIdx; i < end; i += WARP_SIZE) {
    //        printf("Inside kernel %llu %llu %llu\n", (unsigned long long) i, (unsigned long long)start, (unsigned long long) (end-start));

                if (i >= start) {
                    const EdgeT next = edgeList[i];
    //printf("tid: %llu, idx: %llu next: %llu\n", (unsigned long long) tid, (unsigned long long) i, (unsigned long long) next);

                    if(label[next] == MYINFINITY) {

                    //    if(level ==0)
                    //            printf("tid:%llu, level:%llu, next: %llu start:%llu end:%llu\n", tid, (unsigned long long)level, (unsigned long long)next, (unsigned long long)start, (unsigned long long)end);
                        label[next] = level + 1;
                        *changed = true;
                    }
                }
            }
        } 
    }
}




__global__ __launch_bounds__(128,16)
void kernel_coalesce_hash_coarse_ptr_pc(array_d_t<uint64_t>* da, uint32_t *label, const uint32_t level, const uint64_t vertex_count, const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed, uint64_t coarse, uint64_t stride) {
    const uint64_t oldtid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t oldwarpIdx = oldtid >> WARP_SHIFT;
    const uint64_t laneIdx = oldtid & ((1 << WARP_SHIFT) - 1);
    uint64_t STRIDE = stride; 
    bam_ptr<uint64_t> ptr(da);
    
    const uint64_t nep = (vertex_count+(STRIDE*coarse))/(STRIDE*coarse); 
    uint64_t cwarpIdx = (oldwarpIdx/nep) + ((oldwarpIdx % nep)*(STRIDE));
    
    for(uint64_t j=0; j<coarse; j++){
        uint64_t warpIdx = cwarpIdx*coarse+j;
        if(warpIdx < vertex_count && label[warpIdx] == level) {
            const uint64_t start = vertexList[warpIdx];
            const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
            const uint64_t end = vertexList[warpIdx+1];

            for(uint64_t i = shift_start + laneIdx; i < end; i += WARP_SIZE) {
    //        printf("Inside kernel %llu %llu %llu\n", (unsigned long long) i, (unsigned long long)start, (unsigned long long) (end-start));

                if (i >= start) {
                    // const EdgeT next = edgeList[i];
                    EdgeT next = ptr[i];
                    //printf("tid: %llu, idx: %llu next: %llu\n", (unsigned long long) tid, (unsigned long long) i, (unsigned long long) next);

                    if(label[next] == MYINFINITY) {

                    //    if(level ==0)
                    //            printf("tid:%llu, level:%llu, next: %llu start:%llu end:%llu\n", tid, (unsigned long long)level, (unsigned long long)next, (unsigned long long)start, (unsigned long long)end);
                        label[next] = level + 1;
                        *changed = true;
                    }
                }
            }
        } 
    }
}
 



__global__ __launch_bounds__(128,16)
void kernel_coalesce_hash_half(uint32_t *label, const uint32_t level, const uint64_t vertex_count, const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed, uint64_t stride) {
    const uint64_t oldtid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t oldhalfwarpIdx = oldtid >> 4;
    const uint64_t halflaneIdx = oldtid & ((1 << 4) - 1);
    uint64_t STRIDE = stride; 
    
    const uint64_t nep = (vertex_count+(STRIDE))/(STRIDE); 
    uint64_t halfwarpIdx = (oldhalfwarpIdx/nep) + ((oldhalfwarpIdx % nep)*(STRIDE));
    
    if(halfwarpIdx < vertex_count && label[halfwarpIdx] == level) {
        const uint64_t start = vertexList[halfwarpIdx];
        const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
        const uint64_t end = vertexList[halfwarpIdx+1];

        for(uint64_t i = shift_start + halflaneIdx; i < end; i += 16) {
//        printf("Inside kernel %llu %llu %llu\n", (unsigned long long) i, (unsigned long long)start, (unsigned long long) (end-start));

            if (i >= start) {
                const EdgeT next = edgeList[i];
  //printf("tid: %llu, idx: %llu next: %llu\n", (unsigned long long) tid, (unsigned long long) i, (unsigned long long) next);

                if(label[next] == MYINFINITY) {

                //    if(level ==0)
                //            printf("tid:%llu, level:%llu, next: %llu start:%llu end:%llu\n", tid, (unsigned long long)level, (unsigned long long)next, (unsigned long long)start, (unsigned long long)end);
                    label[next] = level + 1;
                    *changed = true;
                }
            }
        }
    }
}



__global__ __launch_bounds__(128,16)
void kernel_coalesce_hash_half_ptr_pc(array_d_t<uint64_t>* da, uint32_t *label, const uint32_t level, const uint64_t vertex_count, const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed, uint64_t stride) {
    const uint64_t oldtid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t oldhalfwarpIdx = oldtid >> 4;
    const uint64_t halflaneIdx = oldtid & ((1 << 4) - 1);
    uint64_t STRIDE = stride; 
    
    const uint64_t nep = (vertex_count+(STRIDE))/(STRIDE); 
    uint64_t halfwarpIdx = (oldhalfwarpIdx/nep) + ((oldhalfwarpIdx % nep)*(STRIDE));
    
    if(halfwarpIdx < vertex_count && label[halfwarpIdx] == level) {
        const uint64_t start = vertexList[halfwarpIdx];
        const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
        const uint64_t end = vertexList[halfwarpIdx+1];
        bam_ptr<uint64_t> ptr(da);

        for(uint64_t i = shift_start + halflaneIdx; i < end; i += 16) {
//        printf("Inside kernel %llu %llu %llu\n", (unsigned long long) i, (unsigned long long)start, (unsigned long long) (end-start));

            if (i >= start) {
                EdgeT next = ptr[i];
  //printf("tid: %llu, idx: %llu next: %llu\n", (unsigned long long) tid, (unsigned long long) i, (unsigned long long) next);

                if(label[next] == MYINFINITY) {

                //    if(level ==0)
                //            printf("tid:%llu, level:%llu, next: %llu start:%llu end:%llu\n", tid, (unsigned long long)level, (unsigned long long)next, (unsigned long long)start, (unsigned long long)end);
                    label[next] = level + 1;
                    *changed = true;
                }
            }
        }
    }
}




__global__ void kernel_coalesce_chunk(uint32_t *label, const uint32_t level, const uint64_t vertex_count, const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed) {
    const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t warpIdx = tid >> WARP_SHIFT;
    const uint64_t laneIdx = tid & ((1 << WARP_SHIFT) - 1);
    const uint64_t chunkIdx = warpIdx * CHUNK_SIZE;
    uint64_t chunk_size = CHUNK_SIZE;

    if((chunkIdx + CHUNK_SIZE) > vertex_count) {
        if ( vertex_count > chunkIdx )
            chunk_size = vertex_count - chunkIdx;
        else
            return;
    }

    for(uint32_t i = chunkIdx; i < chunk_size + chunkIdx; i++) {
        if(label[i] == level) {
            const uint64_t start = vertexList[i];
            const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
            const uint64_t end = vertexList[i+1];

            for(uint64_t j = shift_start + laneIdx; j < end; j += WARP_SIZE) {
                if (j >= start) {
                    const EdgeT next = edgeList[j];
          
                    if(label[next] == MYINFINITY) {
                        label[next] = level + 1;
                        *changed = true;
                    }
                }
            }
        }
    }
}


__global__  __launch_bounds__(1024,2)
void kernel_coalesce_chunk_pc(array_d_t<uint64_t>* da, uint32_t *label, const uint32_t level, const uint64_t vertex_count, const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed) {
    const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t warpIdx = tid >> WARP_SHIFT;
    const uint64_t laneIdx = tid & ((1 << WARP_SHIFT) - 1);
    const uint64_t chunkIdx = warpIdx * CHUNK_SIZE;
    uint64_t chunk_size = CHUNK_SIZE;
    bam_ptr<uint64_t> ptr(da);

    //array_d_t<uint64_t> d_array = *da;
    if((chunkIdx + CHUNK_SIZE) > vertex_count) {
        if ( vertex_count > chunkIdx )
            chunk_size = vertex_count - chunkIdx;
        else
            return;
    }

    for(uint32_t i = chunkIdx; i < chunk_size + chunkIdx; i++) {
        if(label[i] == level) {
            const uint64_t start = vertexList[i];
            const uint64_t shift_start = start & 0xFFFFFFFFFFFFFFF0;
            const uint64_t end = vertexList[i+1];

            for(uint64_t j = shift_start + laneIdx; j < end; j += WARP_SIZE) {
                if (j >= start) {
                    // const EdgeT next = edgeList[j];
                    //EdgeT next = da->seq_read(j);
                    EdgeT next = ptr[j];
                    // printf("tid: %llu, idx: %llu next: %llu\n", (unsigned long long) tid, (unsigned long long) i, (unsigned long long) next);

                    if(label[next] == MYINFINITY) {
                        label[next] = level + 1;
                        *changed = true;
                    }
                }
            }
        }
    }
}



//TODO: change launch parameters. The number of warps to be launched equal to the number of cachelines. Each warp works on a cacheline. 
//TODO: make it templated. 
__global__ __launch_bounds__(128,16)
void kernel_optimized(uint32_t *label, const uint32_t level, const uint64_t vertex_count, const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed, uint64_t* first_vertex, uint64_t num_elems_in_cl, uint64_t n_pages, uint64_t stride){
    //const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t cwarpIdx = tid >> WARP_SHIFT;
    const uint64_t laneIdx = tid & ((1 << WARP_SHIFT) - 1);


    uint64_t nep = (n_pages+stride)/stride; 
    uint64_t warpIdx = (cwarpIdx/nep) + ((cwarpIdx % nep)*stride);

    if(warpIdx < n_pages){
        const uint64_t clstart = warpIdx*num_elems_in_cl; 
        const uint64_t clend   = (warpIdx+1)*num_elems_in_cl; 
        //start vertex
        uint64_t cur_vertexid = first_vertex[warpIdx]; 

        //for the first vertex iterator start is the clstart point while the end is either the clend or the cur_vertexid neighborlist end
        uint64_t start = clstart; 
        uint64_t end   = vertexList[cur_vertexid+1];
        bool stop      = false;

        // uint64_t itr = 0;
        if((cur_vertexid < vertex_count) && (warpIdx < n_pages) ) {
           //printf("warpidx: %llu laneidx:%llu clstart: %llu clend: %llu start: %llu end: %llu cur_vertexid : %llu\n", warpIdx, laneIdx, clstart, clend, start, end, cur_vertexid);
            while(!stop){
            //if (cur_vertexid < vertex_count && curr_visit[cur_vertexid] == true) {
                //check if the fetched end of cur_vertexid is beyond clend. If yes, then trim end to clend and this is the last while loop iteration.
                if(end >= clend){
                    end  = clend;
                    stop = true;
                    //           printf("called end >=clend and end is:%llu\n", end);
                }

                if(label[cur_vertexid] == level){
                   for(uint64_t i = start + laneIdx; i < end; i += WARP_SIZE){
                    //            uint64_t val = (uint64_t)atomicAdd(&(totalcount_d[0]), 1);
                    //            printf("itr:%llu i:%llu laneIdx: %llu starts:%llu end:%llu cur_vertexid: %llu pre_atomicval:%llu\n",itr, i, laneIdx,start,  end, cur_vertexid, val);
                       EdgeT next = edgeList[i];
                       if(label[next] == MYINFINITY) {
                    //    if(level ==0)
                    //            printf("tid:%llu, level:%llu, next: %llu start:%llu end:%llu\n", tid, (unsigned long long)level, (unsigned long long)next, (unsigned long long)start, (unsigned long long)end);
                            label[next] = level + 1;
                            *changed = true;
                        }
                   }
                }
                // itr++; 
                
                //this implies there are more vertices to compute in the cacheline. So repeat the loop.
                if(end < clend){
                    cur_vertexid = cur_vertexid + 1; //go to next elem in the vertexlist
                    for (;(cur_vertexid < vertex_count) && (end == vertexList[cur_vertexid+1]);cur_vertexid++) {}
                    if(cur_vertexid < vertex_count){
                        start        = vertexList[cur_vertexid]; 
                        end          = vertexList[cur_vertexid+1]; 
                    }
                    else {
                        stop = true; 
                    }
                }
            }
        }
    }
}



//TODO: change launch parameters. The number of warps to be launched equal to the number of cachelines. Each warp works on a cacheline. 
//TODO: make it templated. 
__global__ __launch_bounds__(128,16)
void kernel_optimized_ptr_pc(array_d_t<uint64_t>* da, uint32_t *label, const uint32_t level, const uint64_t vertex_count, const uint64_t *vertexList, const EdgeT *edgeList, uint64_t *changed, uint64_t* first_vertex, uint64_t num_elems_in_cl, uint64_t n_pages, uint64_t stride, uint64_t iter){
    //const uint64_t tid = blockDim.x * BLOCK_NUM * blockIdx.y + blockDim.x * blockIdx.x + threadIdx.x;
    const uint64_t tid = blockDim.x * blockIdx.x + threadIdx.x;

    const uint64_t cwarpIdx = tid >> WARP_SHIFT;
    const uint64_t laneIdx = tid & ((1 << WARP_SHIFT) - 1);
    
    uint64_t nep = (n_pages+stride)/stride; 
    uint64_t warpIdx = (cwarpIdx/nep) + ((cwarpIdx % nep)*stride);

    if(warpIdx < n_pages){
         const uint64_t clstart = warpIdx*num_elems_in_cl; 
         const uint64_t clend   = (warpIdx+1)*num_elems_in_cl; 
         //start vertex
         uint64_t cur_vertexid = first_vertex[warpIdx]; 

         //for the first vertex iterator start is the clstart point while the end is either the clend or the cur_vertexid neighborlist end
         uint64_t start = clstart; 
         uint64_t end   = vertexList[cur_vertexid+1];
         bool stop      = false;
         bam_ptr<uint64_t> ptr(da);

         //uint64_t itr = 0;
         if((cur_vertexid < vertex_count) && (warpIdx < n_pages) ) {
            //printf("warpidx: %llu laneidx:%llu clstart: %llu clend: %llu start: %llu end: %llu cur_vertexid : %llu\n", warpIdx, laneIdx, clstart, clend, start, end, cur_vertexid);
             while(!stop){
             //if (cur_vertexid < vertex_count && curr_visit[cur_vertexid] == true) {
                 //check if the fetched end of cur_vertexid is beyond clend. If yes, then trim end to clend and this is the last while loop iteration.
                 if(end >= clend){
                     end  = clend;
                     stop = true;
                     //           printf("called end >=clend and end is:%llu\n", end);
                 }

                 if(label[cur_vertexid] == level){
                    for(uint64_t i = start + laneIdx; i < end; i += WARP_SIZE){
                     //            uint64_t val = (uint64_t)atomicAdd(&(totalcount_d[0]), 1);
                            //printf("itr:%llu i:%llu laneIdx: %llu starts:%llu end:%llu cur_vertexid: %llu pre_atomicval:%llu\n",itr, i, laneIdx,start,  end, cur_vertexid, 0);
                        EdgeT next = ptr[i];
                        //EdgeT next = da->seq_read(i); //[i];
                        if(label[next] == MYINFINITY) {
                     //    if(level ==0)
                     //            printf("tid:%llu, level:%llu, next: %llu start:%llu end:%llu\n", tid, (unsigned long long)level, (unsigned long long)next, (unsigned long long)start, (unsigned long long)end);
                             label[next] = level + 1;
                             *changed = true;
                         }
                    }
                 }
                 //itr++; 
                 
                 //this implies there are more vertices to compute in the cacheline. So repeat the loop.
                 if(end < clend){
                     cur_vertexid = cur_vertexid + 1; //go to next elem in the vertexlist
                     for (;(cur_vertexid < vertex_count) && (end == vertexList[cur_vertexid+1]);cur_vertexid++) {}
                     if(cur_vertexid < vertex_count){
                         start        = vertexList[cur_vertexid]; 
                         end          = vertexList[cur_vertexid+1]; 
                     }
                     else {
                         stop = true; 
                     }
                 }
             }
         }
    }
}



__global__ void throttle_memory(uint32_t *pad) {
    pad[1] = pad[0];
}





int main(int argc, char *argv[]) {
    using namespace std::chrono; 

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
    if (settings.input == nullptr) {
        fprintf(stderr, "Missing required --input graph basename\n");
        return 1;
    }

    cudaDeviceProp properties;
    if (cudaGetDeviceProperties(&properties, settings.cudaDevice) != cudaSuccess)
    {
        fprintf(stderr, "Failed to get CUDA device properties\n");
        return 1;
    }

    std::ifstream file;
    std::string vertex_file, edge_file;
    std::string filename;

    uint64_t changed_h, *changed_d;// no_src = false;
    int num_run = 0;// arg_num = 0;
    int total_run = 1;// arg_num = 0;
    impl_type type;
    mem_type mem;
    uint32_t *pad;
    uint32_t *label_d, level, zero, iter;
    uint64_t *vertexList_h, *vertexList_d;
    EdgeT *edgeList_h = nullptr, *edgeList_d = nullptr;
    uint64_t vertex_count, edge_count, vertex_size, edge_size;
    uint64_t typeT, src;
    uint64_t numblocks, numthreads;
    size_t freebyte, totalbyte;

    float milliseconds;
    double avg_milliseconds;

    uint64_t pc_page_size; 
    uint64_t pc_pages;
   
    try{
         //prepare from settings
         filename = std::string(settings.input); 

         if(settings.src == 0) {
                 total_run = settings.repeat; 
                 src = 0;
         }
         else {
                 total_run = 1;
                 src = settings.src; 
         }

         type = (impl_type) settings.type;
         if (settings.executionMode > FRONTIER_WINDOW_POINTER_CONTROL) {
             throw error("execution_mode must be 0 (legacy), 1 (single-task continuation), 2 (multi-task async), 3 (explicit blocking page), or 4 (page-aware bam_ptr control)");
         }
         if (settings.executionMode != 0) {
             type = FRONTIER_WINDOW_PC;
         } else if (type == FRONTIER_WINDOW_PC) {
             throw error("impl_type=28 requires execution_mode=1 (single-task), 2 (async), 3 (page-blocking), or 4 (page-aware bam_ptr control)");
         }
         mem = (mem_type) settings.memalloc; 

         pc_page_size = settings.pageSize; 
         if (pc_page_size < sizeof(uint64_t) ||
             (pc_page_size & (pc_page_size - 1)) != 0) {
             throw error("page_size must be a power of two and at least 8 bytes");
         }
         if (settings.executionMode == FRONTIER_WINDOW_ASYNC &&
             (settings.asyncPageCacheWindow < 2 ||
              settings.asyncPageCacheWindow > kMaxAsyncPageCacheWindow)) {
             throw error("async_page_cache_window must be between 2 and 32 in async mode");
         }
         if (type == FRONTIER_WINDOW_PC &&
             settings.numThreads != kFrontierWindowThreads) {
             throw error("sync/async frontier window modes require threads=128");
         }
         if (type == FRONTIER_WINDOW_PC &&
             settings.frontierWorkerWarps == 0) {
             throw error("frontier_worker_warps must be greater than zero");
         }
         if (settings.remoteTrid != nullptr && !is_page_cache_impl(type)) {
             throw error("remote_trid requires a page-cache BFS implementation");
         }
         if (type == FRONTIER_WINDOW_PC && mem != BAFS_DIRECT) {
             throw error("sync/async frontier window modes require memalloc=6 (page cache)");
         }

         uint64_t tile_size = 4096;
         if(settings.tsize == 0)
             tile_size = pc_page_size; 
         else
             tile_size = settings.tsize; 

         if (settings.maxPageCacheSize < pc_page_size) {
             throw error("maxPCSize must hold at least one page");
         }
         pc_pages = settings.maxPageCacheSize / pc_page_size +
                    (settings.maxPageCacheSize % pc_page_size != 0);

         numthreads = settings.numThreads;
         
         cuda_err_chk(cudaSetDevice(settings.cudaDevice));
         
         cudaEvent_t start, end;
         cuda_err_chk(cudaEventCreate(&start));
         cuda_err_chk(cudaEventCreate(&end));

         vertex_file = filename + ".col";
         edge_file = filename + ".dst";

         std::cout << filename << std::endl;
         fprintf(stderr, "File %s\n", filename.c_str());
         // Read files
         file.open(vertex_file.c_str(), std::ios::in | std::ios::binary);
         if (!file.is_open()) {
             fprintf(stderr, "Vertex file open failed\n");
             exit(1);
         };

         file.read((char*)(&vertex_count), 8);
         file.read((char*)(&typeT), 8);

        /*        
        vertex_count = 19;
        edge_count = 41; 
        */
         vertex_count--;

         printf("Vertex: %llu, ", vertex_count);
         vertex_size = (vertex_count+1) * sizeof(uint64_t);

         vertexList_h = (uint64_t*)malloc(vertex_size);

         file.read((char*)vertexList_h, vertex_size);
         file.close();

        /*
        uint64_t  edgesample[] ={1,2,0,2,3,4,0,1,3,4,1,2,4,1,2,3,4,6,0,0,1,2,3,4,5,6,7,8,9,10,12,13,14,15,16,17,18,0,1,2,3}; 
        uint64_t  vertsample[] ={0,2,6,10,13,13,13,16,18,19,19,19,19,19,19,19,19,19,37,41} ;

        for(int vi = 0; vi < vertex_count+1; vi++)
            vertexList_h[vi] = vertsample[vi];
        */

         file.open(edge_file.c_str(), std::ios::in | std::ios::binary);
         if (!file.is_open()) {
             fprintf(stderr, "Edge file open failed\n");
             exit(1);
         };

         file.read((char*)(&edge_count), 8);
         file.read((char*)(&typeT), 8);

         printf("Edge: %llu\n", edge_count);
         fflush(stdout);
         if (edge_count > std::numeric_limits<uint64_t>::max() /
                              sizeof(EdgeT)) {
             throw error("edge list size overflows uint64_t");
         }
         const uint64_t edge_payload_size = edge_count * sizeof(EdgeT);
         edge_size = edge_payload_size; // allocation includes page-aligned padding
         if ((edge_size & 0xFFFULL) != 0) {
             edge_size += 4096 - (edge_size & 0xFFFULL);
         }

         edgeList_h = NULL;
         edgeList_d = NULL;

         // Allocate memory for GPU
         cuda_err_chk(cudaMalloc((void**)&vertexList_d, vertex_size));
         cuda_err_chk(cudaMalloc((void**)&label_d, vertex_count * sizeof(uint32_t)));
         cuda_err_chk(cudaMalloc((void**)&changed_d, sizeof(uint64_t)));
     
         std::vector<unsigned long long int> vertexVisitCount_h;
         unsigned long long int* vertexVisitCount_d;
         unsigned long long int globalvisitedcount_h;
         unsigned long long int* globalvisitedcount_d;
     
         vertexVisitCount_h.resize(vertex_count);
         cuda_err_chk(cudaMalloc((void**)&globalvisitedcount_d, sizeof(unsigned long long int)));
         cuda_err_chk(cudaMemset(globalvisitedcount_d, 0, sizeof(unsigned long long int)));
         cuda_err_chk(cudaMalloc((void**)&vertexVisitCount_d, vertex_count*sizeof(unsigned long long int)));
         cuda_err_chk(cudaMemset(vertexVisitCount_d, 0, vertex_count*sizeof(unsigned long long int)));

         switch (mem) {
             case GPUMEM:
                 edgeList_h = (EdgeT*)malloc(edge_size);
                 file.read((char*)edgeList_h, edge_size);
                /*
                for(int ei = 0; ei < edge_count; ei++)
                    edgeList_h[ei] = edgesample[ei];
                */
                 cuda_err_chk(cudaMalloc((void**)&edgeList_d, edge_size));
                 file.close();
                 break;
             case UVM_READONLY:
                 cuda_err_chk(cudaMallocManaged((void**)&edgeList_d, edge_size));
                 file.read((char*)edgeList_d, edge_size);
                 cuda_err_chk(advise_gpu_memory(edgeList_d, edge_size,
                                                cudaMemAdviseSetReadMostly,
                                                settings.cudaDevice));
     
                 cuda_err_chk(cudaMemGetInfo(&freebyte, &totalbyte));
                 if (totalbyte < 16*1024*1024*1024ULL)
                     printf("total memory sizeo of current GPU is %llu byte, no need to throttle\n", totalbyte);
                 else {
                     printf("total memory sizeo of current GPU is %llu byte, throttling %llu byte.\n", totalbyte, totalbyte - 16*1024*1024*1024ULL);
                     cuda_err_chk(cudaMalloc((void**)&pad, totalbyte - 16*1024*1024*1024ULL));
                     throttle_memory<<<1,1>>>(pad);
                 }
                 file.close();
                 break;
             case UVM_DIRECT:
             {
             /*    cuda_err_chk(cudaMallocManaged((void**)&edgeList_d, edge_size));
                 // printf("Address is %p   %p\n", edgeList_d, &edgeList_d[0]); 
                 high_resolution_clock::time_point ft1 = high_resolution_clock::now();
                 file.read((char*)edgeList_d, edge_size);
                 file.close();
                 high_resolution_clock::time_point ft2 = high_resolution_clock::now();
                 duration<double> time_span = duration_cast<duration<double>>(ft2 -ft1);
                 std::cout<< "edge file read time: "<< time_span.count() <<std::endl;
                 cuda_err_chk(cudaMemAdvise(edgeList_d, edge_size, cudaMemAdviseSetAccessedBy, settings.cudaDevice));
                 break;
             */

                 file.close();
                 for (uint64_t i = 0; i < vertex_count + 1; i++) {
                     vertexList_h[i] += 2;
                 }   
                 int fd = open(edge_file.c_str(), O_RDONLY | O_DIRECT);
                 FILE *file_temp = fdopen(fd, "rb");
                 if ((file_temp == NULL) || (fd == -1)) {
                     printf("edge file fd open failed\n");
                     exit(1);
                 }   
                 uint64_t edge_count_4k_aligned = ((edge_count + 2 + 4096 / sizeof(uint64_t)) / (4096 / sizeof(uint64_t))) * (4096 / sizeof(uint64_t));
                 uint64_t edge_size_4k_aligned = edge_count_4k_aligned * sizeof(uint64_t);
                 cuda_err_chk(cudaMallocManaged((void**)&edgeList_d, edge_size_4k_aligned));
                 cuda_err_chk(advise_gpu_memory(edgeList_d,
                                                edge_size_4k_aligned,
                                                cudaMemAdviseSetAccessedBy,
                                                settings.cudaDevice));
                 high_resolution_clock::time_point ft1 = high_resolution_clock::now();
                       
                 if (fread(edgeList_d, sizeof(uint64_t), edge_count_4k_aligned, file_temp) != edge_count + 2) {
                     printf("edge file fread failed\n");
                     exit(1);
                 }   
                 fclose(file_temp);                                                                                                              
                 close(fd);
                 high_resolution_clock::time_point ft2 = high_resolution_clock::now();
                 duration<double> time_span = duration_cast<duration<double>>(ft2 -ft1);
                 std::cout<< "Edge file read time: "<< time_span.count() <<std::endl;
                       
                 file.open(edge_file.c_str(), std::ios::in | std::ios::binary);
                 if (!file.is_open()) {
                     printf("edge file open failed\n");
                     exit(1);
                 }   
                 break;
             }
             case BAFS_DIRECT: 
                 //cuda_err_chk(cudaMemGetInfo(&freebyte, &totalbyte));
                 //if (totalbyte < 16*1024*1024*1024ULL)
                 //    printf("total memory sizeo of current GPU is %llu byte, no need to throttle\n", totalbyte);
                 //else {
                 //    printf("total memory sizeo of current GPU is %llu byte, throttling %llu byte.\n", totalbyte, totalbyte - 16*1024*1024*1024ULL);
                 //    cuda_err_chk(cudaMalloc((void**)&pad, totalbyte - 16*1024*1024*1024ULL));
                 //    throttle_memory<<<1,1>>>(pad);
                 //}
                 break;
              default: 
                 printf("ERROR: Invalid Mem type specified\n");
                 break;
         }

         std::vector<uint64_t> verification_edges;
         if (settings.verify) {
             verification_edges.resize(edge_count);
             std::ifstream verification_file(edge_file,
                                             std::ios::in |
                                             std::ios::binary);
             verification_file.seekg(2 * sizeof(uint64_t), std::ios::beg);
             verification_file.read(
                 reinterpret_cast<char*>(verification_edges.data()),
                 edge_payload_size);
             if (!verification_file) {
                 throw error("failed to read the edge list for CPU verification");
             }
         }
         file.close();
     
     
         printf("Allocation finished\n");
         fflush(stdout);
         uint64_t n_tiles = edge_size / tile_size +
                            (edge_size % tile_size != 0);
         // Initialize values
         cuda_err_chk(cudaMemcpy(vertexList_d, vertexList_h, vertex_size, cudaMemcpyHostToDevice));

         if (mem == GPUMEM){
             cuda_err_chk(cudaMemcpy(edgeList_d, edgeList_h, edge_size, cudaMemcpyHostToDevice));
         }
    

         switch (type) {
             case BASELINE:
             case BASELINE_PC:
                 numblocks = ((vertex_count + numthreads) / numthreads);
                 break;
             case COALESCE:
             case COALESCE_HASH:
             case COALESCE_PC:
             case COALESCE_PTR_PC:
             case COALESCE_HASH_PTR_PC:
                 numblocks = ((vertex_count * WARP_SIZE + numthreads) / numthreads);
                 break;
             case COALESCE_CHUNK:
             case COALESCE_CHUNK_PC:
                 numblocks = ((vertex_count * (WARP_SIZE / CHUNK_SIZE) + numthreads) / numthreads);
                 break;
             case COALESCE_COARSE:
             case COALESCE_HASH_COARSE:
             case COALESCE_COARSE_PTR_PC:
             case COALESCE_HASH_COARSE_PTR_PC:
                   numblocks = ((vertex_count * (WARP_SIZE / settings.coarse) + numthreads) / numthreads);
                   break;
             case COALESCE_HASH_HALF:
             case COALESCE_HASH_HALF_PTR_PC:
                   numblocks = ((vertex_count * (WARP_SIZE / 2) + numthreads) / numthreads);
                   break;

             case FRONTIER_BASELINE:
             case FRONTIER_COALESCE:
             case FRONTIER_BASELINE_PC:
             case FRONTIER_COALESCE_PC:
             case FRONTIER_COALESCE_PTR_PC:
             case FRONTIER_WINDOW_PC:
                 break;
            
             case OPTIMIZED:
             case OPTIMIZED_PC:
                  numblocks = (n_tiles*WARP_SIZE+numthreads)/numthreads;
                  break; 
             default:
                 fprintf(stderr, "Invalid type\n");
                 exit(1);
                 break;
         }
    
         //TODO : FIX THIS. 
         dim3 blockDim(BLOCK_NUM, (numblocks+BLOCK_NUM)/BLOCK_NUM);

         avg_milliseconds = 0.0f;


         if (is_page_cache_impl(type)) {
                printf("page size: %d, pc_entries: %llu tile_size:%llu\n", pc_page_size, pc_pages, tile_size);
                fflush(stdout);
         }

         std::vector<Controller*> ctrls;
#ifdef BAM_ENABLE_NVMF_REMOTE
         std::unique_ptr<PageCacheRemoteService> remote_service;
         PageCacheRemoteServiceOpts remote_opts = {};
#endif
         const auto backend_init_start = high_resolution_clock::now();
         if (mem == BAFS_DIRECT && settings.remoteTrid == nullptr) {
             ctrls.resize(settings.n_ctrls);
             cuda_err_chk(cudaSetDevice(settings.cudaDevice));
             for (size_t i = 0 ; i < settings.n_ctrls; i++)
                 ctrls[i] = new Controller(settings.ssdtype == 0 ? sam_ctrls_paths[i] : intel_ctrls_paths[i], settings.nvmNamespace, settings.cudaDevice, settings.queueDepth, settings.numQueues);
             printf("Controllers Created\n");
         }
         char gdevst[15];
         cuda_err_chk(cudaDeviceGetPCIBusId(gdevst, 15, settings.cudaDevice));
         std::cout << "GPUID: "<< gdevst << std::endl;

         printf("Initialization done.\n");
         fflush(stdout);
         
         page_cache_t* h_pc = nullptr;
         range_t<uint64_t>* h_range = nullptr;
         std::vector<range_t<uint64_t>*> vec_range(1);
         array_t<uint64_t>* h_array = nullptr;
         uint32_t* curr_frontier_d = nullptr;
         uint32_t* next_frontier_d = nullptr;
         AsyncPageCacheStats* async_stats_d = nullptr;
         uint64_t* legacy_unique_page_fills_d = nullptr;
         uint64_t* legacy_repeated_page_fills_d = nullptr;
         uint64_t* legacy_cache_evictions_d = nullptr;
         uint64_t* legacy_pending_polls_d = nullptr;
         uint64_t* legacy_busy_page_wait_events_d = nullptr;
         uint64_t* legacy_dirty_eviction_writebacks_d = nullptr;
         uint32_t* legacy_fill_bitmap_d = nullptr;
         uint64_t legacy_fill_bitmap_words = 0;
         LegacyBlockingProfileSummary* legacy_blocking_profile_d = nullptr;
         LegacyBlockingWarpProfile* legacy_blocking_records_d = nullptr;
         uint64_t legacy_blocking_record_capacity = 0;
         const uint32_t legacy_profile_sample_rate =
             env_u32_or("BAM_LEGACY_PROFILE_SAMPLE_RATE", 0);
         const uint32_t legacy_profile_seed =
             env_u32_or("BAM_LEGACY_PROFILE_SEED", 1);
         const uint32_t legacy_profile_min_samples_per_level =
             env_u32_or("BAM_LEGACY_PROFILE_MIN_SAMPLES_PER_LEVEL", 0);
         
         if (is_page_cache_impl(type)) {
            if (settings.ofileoffset >
                std::numeric_limits<uint64_t>::max() - 2 * sizeof(uint64_t)) {
                throw error("backing file offset overflows uint64_t");
            }
            const uint64_t edge_payload_offset =
                settings.ofileoffset + 2 * sizeof(uint64_t);
            const uint64_t backing_page = edge_payload_offset / pc_page_size;
            const uint64_t page_start_offset =
                edge_payload_offset % pc_page_size;
            const uint64_t graph_pages =
                (page_start_offset + edge_payload_size + pc_page_size - 1) /
                pc_page_size;

#ifdef BAM_ENABLE_NVMF_REMOTE
            if (settings.remoteTrid != nullptr) {
                remote_opts = make_remote_service_opts(
                    settings, static_cast<uint32_t>(pc_page_size));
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
                h_pc = new page_cache_t(pc_page_size,
                                        pc_pages,
                                        settings.cudaDevice,
                                        (uint64_t)64,
                                        remote_cache_config);
            } else
#else
            if (settings.remoteTrid != nullptr) {
                throw error("This BFS binary was built without BAM_ENABLE_NVMF_REMOTE");
            } else
#endif
            {
                if (ctrls.empty()) {
                    throw error("local page-cache BFS requires at least one controller");
                }
                h_pc = new page_cache_t(pc_page_size,
                                        pc_pages,
                                        settings.cudaDevice,
                                        ctrls[0][0],
                                        (uint64_t)64,
                                        ctrls,
                                        settings.remoteWorkerCount);
            }
            if (type != FRONTIER_COALESCE_PTR_PC) {
                h_pc->pdt.legacy_submit_retry_cycles = nullptr;
                h_pc->pdt.legacy_wait_poll_cycles = nullptr;
             } else {
                legacy_fill_bitmap_words = (graph_pages + 31) / 32;
                cuda_err_chk(cudaMalloc(&legacy_unique_page_fills_d,
                                        sizeof(uint64_t)));
                cuda_err_chk(cudaMalloc(&legacy_repeated_page_fills_d,
                                        sizeof(uint64_t)));
                cuda_err_chk(cudaMalloc(&legacy_cache_evictions_d,
                                        sizeof(uint64_t)));
                cuda_err_chk(cudaMalloc(&legacy_pending_polls_d,
                                        sizeof(uint64_t)));
                cuda_err_chk(cudaMalloc(&legacy_busy_page_wait_events_d,
                                        sizeof(uint64_t)));
                cuda_err_chk(cudaMalloc(&legacy_dirty_eviction_writebacks_d,
                                        sizeof(uint64_t)));
                cuda_err_chk(cudaMalloc(&legacy_fill_bitmap_d,
                                        legacy_fill_bitmap_words *
                                            sizeof(uint32_t)));
                h_pc->pdt.legacy_unique_page_fills =
                    reinterpret_cast<decltype(
                        h_pc->pdt.legacy_unique_page_fills)>(
                            legacy_unique_page_fills_d);
                h_pc->pdt.legacy_repeated_page_fills =
                    reinterpret_cast<decltype(
                        h_pc->pdt.legacy_repeated_page_fills)>(
                            legacy_repeated_page_fills_d);
                h_pc->pdt.legacy_cache_evictions =
                    reinterpret_cast<decltype(
                        h_pc->pdt.legacy_cache_evictions)>(
                            legacy_cache_evictions_d);
                h_pc->pdt.legacy_pending_polls =
                    reinterpret_cast<decltype(
                        h_pc->pdt.legacy_pending_polls)>(
                            legacy_pending_polls_d);
                h_pc->pdt.legacy_busy_page_wait_events =
                    reinterpret_cast<decltype(
                        h_pc->pdt.legacy_busy_page_wait_events)>(
                            legacy_busy_page_wait_events_d);
                h_pc->pdt.legacy_dirty_eviction_writebacks =
                    reinterpret_cast<decltype(
                        h_pc->pdt.legacy_dirty_eviction_writebacks)>(
                            legacy_dirty_eviction_writebacks_d);
                h_pc->pdt.legacy_fill_bitmap =
                    reinterpret_cast<decltype(
                        h_pc->pdt.legacy_fill_bitmap)>(legacy_fill_bitmap_d);
                h_pc->pdt.legacy_fill_bitmap_words =
                    legacy_fill_bitmap_words;
                h_pc->sync_device_state();
                if (legacy_profile_sample_rate != 0) {
                    legacy_blocking_record_capacity =
                        (vertex_count + legacy_profile_sample_rate - 1) /
                            legacy_profile_sample_rate + 1;
                    if (legacy_profile_min_samples_per_level != 0) {
                        legacy_blocking_record_capacity = std::max<uint64_t>(
                            legacy_blocking_record_capacity,
                            static_cast<uint64_t>(
                                legacy_profile_min_samples_per_level) + 1);
                    }
                    cuda_err_chk(cudaMalloc(&legacy_blocking_profile_d,
                                            sizeof(LegacyBlockingProfileSummary)));
                    cuda_err_chk(cudaMalloc(&legacy_blocking_records_d,
                                            legacy_blocking_record_capacity *
                                                sizeof(LegacyBlockingWarpProfile)));
                }
             }
            h_range = new range_t<uint64_t>((uint64_t)0,
                                            (uint64_t)edge_count,
                                            backing_page,
                                            graph_pages,
                                            page_start_offset,
                                            (uint64_t)pc_page_size,
                                            h_pc,
                                            settings.cudaDevice);
            vec_range[0] = h_range; 
            h_array = new array_t<uint64_t>(edge_count,
                                            edge_payload_offset,
                                            vec_range,
                                            settings.cudaDevice);
#ifdef BAM_ENABLE_NVMF_REMOTE
            if (remote_service) {
                remote_service->attach_page_cache(h_pc);
                sync_range_cache_view(h_range, h_array);
                remote_service->start();
                if (type == FRONTIER_WINDOW_PC &&
                    !remote_service->gpu_direct_enabled()) {
                    throw error("sync/async frontier window BFS requires BAM_REMOTE_GPU_DIRECT=1");
                }
                const auto& ns_info = remote_service->namespace_info();
                std::cout << "backend=remote mode="
                          << (remote_service->gpu_direct_enabled() ?
                              "gpu_direct" : "bounce")
                          << " workers=" << remote_opts.worker_count
                          << " remote_queue_depth="
                          << remote_opts.remote_queue_depth
                          << " remote_queue_requests="
                          << remote_opts.remote_queue_requests
                          << " ring_depth=" << remote_opts.ring_depth
                          << " max_outstanding="
                          << remote_opts.max_outstanding
                          << " submit_batch=" << remote_opts.submit_batch
                          << " completion_batch="
                          << remote_opts.completion_batch
                          << " nsid=" << ns_info.nsid
                          << " sector_size=" << ns_info.sector_size
                          << std::endl;
            } else
#endif
            {
                std::cout << "backend=local" << std::endl;
            }
            
            printf("Page cache initialized\n");
            fflush(stdout);
         }
         if (is_frontier_impl(type)) {
             cuda_err_chk(cudaMalloc((void**)&curr_frontier_d,  vertex_count * sizeof(uint32_t)));
             cuda_err_chk(cudaMalloc((void**)&next_frontier_d,  vertex_count * sizeof(uint32_t)));
         }
         if (type == FRONTIER_WINDOW_PC) {
             cuda_err_chk(cudaMalloc(&async_stats_d,
                                     sizeof(AsyncPageCacheStats)));
             std::cout << "frontier_window_config: mode="
                       << (settings.executionMode == FRONTIER_WINDOW_POINTER_CONTROL ?
                           "page_aware_ptr" :
                           (settings.executionMode == FRONTIER_WINDOW_BLOCKING ?
                            "page_blocking" :
                            (settings.executionMode == FRONTIER_WINDOW_SYNC ?
                             "single_task" : "async_window")))
                       << " window="
                       << (settings.executionMode == FRONTIER_WINDOW_ASYNC ?
                           settings.asyncPageCacheWindow : 1)
                       << " block_threads=" << numthreads
                       << " configured_worker_warps="
                       << settings.frontierWorkerWarps
                       << std::endl;
         } else if (type == FRONTIER_COALESCE_PTR_PC) {
             std::cout << "frontier_window_config: mode=legacy_bam_ptr"
                       << " block_threads=" << numthreads
                       << " frontier_schedule=one_warp_per_vertex"
                       << std::endl;
         } else if (type == FRONTIER_COALESCE) {
             std::cout << "frontier_window_config: mode=gpu_resident"
                       << " block_threads=" << numthreads
                       << " configured_worker_warps=" << settings.frontierWorkerWarps
                       << std::endl;
         }
         const double backend_init_ms = duration<double, std::milli>(
             high_resolution_clock::now() - backend_init_start).count();
         std::cout << "backend_initialization_ms=" << backend_init_ms
                   << " (excluded_from_traversal_time=1)" << std::endl;
         uint32_t* tmp_front;




        uint64_t *firstVertexList_d;
        unsigned long long  int *winnerList_d; 
        uint64_t num_elems_in_cl = (uint32_t) tile_size / (sizeof(uint64_t));
        //preprocessing for the optimized implementation.


        if((type == OPTIMIZED_PC) || (type == OPTIMIZED)){
            
            printf("n_tiles: %llu num_elems_in_tile:%llu \n", n_tiles, num_elems_in_cl);
            n_tiles = (edge_count+num_elems_in_cl) / num_elems_in_cl;
            printf("n_tiles: %llu num_elems_in_tile:%llu \n", n_tiles, num_elems_in_cl);
            cuda_err_chk(cudaMalloc((void**)&winnerList_d,   (n_tiles)* sizeof(unsigned long long int)));
            cuda_err_chk(cudaMemset(winnerList_d, UINT64MAX, (n_tiles)* sizeof(unsigned long long int)));
            //printf("UNIT64MAX is: %llu\n", UINT64MAX);
            //uint64_t nblocks = (n_tiles+numthreads)/numthreads;
            //dim3 verifyBlockDim(nblocks); 
            //kernel_verify<<<verifyBlockDim,numthreads>>>(n_tiles,winnerList_d, UINT64MAX, 1);

            // cuda_err_chk(cudaDeviceSynchronize());
            //num_elems_in_cl  = 6;
            printf("Allocating %f MB for FirstVertexList with n_tiles: %llu numelemspercl: %llu\n", ((double)n_tiles*sizeof(uint64_t)/(1024*1024)), n_tiles, num_elems_in_cl);
            cuda_err_chk(cudaMalloc((void**)&firstVertexList_d, n_tiles * sizeof(uint64_t)));

            uint64_t nblocks_step1 = (vertex_count+1+numthreads)/numthreads; 
            uint64_t nblocks_step2 = (n_tiles+numthreads)/numthreads; 
            printf("Launching step1 in generation of FirstVertexList: numblocks: %llu numthreads: %llu\n", nblocks_step1, numthreads);
            dim3 step1blockdim(nblocks_step1);
            dim3 step2blockdim(nblocks_step2);
            kernel_first_vertex_step1<<<step1blockdim,numthreads>>>(vertex_count+1, vertexList_d, num_elems_in_cl, winnerList_d);
            //uint64_t *winnerList_h; 
            //uint64_t copysize = (n_tiles) * sizeof(unsigned long long int);
            //winnerList_h = (uint64_t*)malloc(copysize);
            //cuda_err_chk(cudaMemcpy((void**)winnerList_h, (void**)winnerList_d, copysize, cudaMemcpyDeviceToHost));
            //printf("winnerlist values: \n");
            //for(uint64_t i=0; i< n_tiles; i++){
            //      printf("i: %llu, winner: %llu\n",i, winnerList_h[i]);
            //}
            //printf("\n");
            kernel_first_vertex_step2<<<step2blockdim,numthreads>>>(n_tiles, vertexList_d, winnerList_d, num_elems_in_cl, firstVertexList_d);
            
            //uint64_t *firstVertexList_h; 
            //uint64_t copysize2 = n_tiles * sizeof(unsigned long long int);
            //firstVertexList_h = (uint64_t*) malloc(copysize2); 
            //cuda_err_chk(cudaMemcpy((void**)firstVertexList_h, (void**)firstVertexList_d, copysize2, cudaMemcpyDeviceToHost));
            //printf("Firstvertex values\n");
            //for(uint64_t i=0; i< n_tiles; i++){
            //    printf("%llu\n", firstVertexList_h[i]);
            //}
            uint64_t nblocks = (n_tiles+numthreads)/numthreads;
            //dim3 verifyBlockDim(nblocks); 
            //kernel_verify<<<verifyBlockDim,numthreads>>>(n_tiles, (unsigned long long int*) firstVertexList_d, UINT64MAX, 2);
            
            cuda_err_chk(cudaDeviceSynchronize());
            cuda_err_chk(cudaFree(winnerList_d));
            //free(winnerList_h);
        }

 
#ifdef BAM_ENABLE_NVMF_REMOTE
         std::vector<uint64_t> remote_submitted_before;
         std::vector<uint64_t> remote_completed_before;
         std::vector<uint64_t> remote_submitted_after;
         std::vector<uint64_t> remote_completed_after;
         PageCacheRemoteDebugCounters remote_debug_before = {};
         PageCacheRemoteDebugCounters remote_debug_after = {};
#endif

         // Set root
         for (int i = 0; i < total_run; i++) {
             if (src >= vertex_count) {
                 throw error("BFS source vertex is outside the graph");
             }
             zero = 0;
             cuda_err_chk(cudaMemset(label_d, 0xFF, vertex_count * sizeof(uint32_t)));
             cuda_err_chk(cudaMemcpy(&label_d[src], &zero, sizeof(uint32_t), cudaMemcpyHostToDevice));
             if (is_frontier_impl(type)) {
                 cuda_err_chk(cudaMemcpy(curr_frontier_d, &src, sizeof(uint32_t), cudaMemcpyHostToDevice));
             }

             level = 0;
             iter = 0;

             if (is_page_cache_impl(type)) {
                 h_array->reset_stats();
             }
             if (async_stats_d != nullptr) {
                 cuda_err_chk(cudaMemset(async_stats_d,
                                         0,
                                         sizeof(AsyncPageCacheStats)));
             }
             if (type == FRONTIER_COALESCE_PTR_PC) {
                 cuda_err_chk(cudaMemset(h_pc->pdt.legacy_submit_retry_cycles,
                                         0, sizeof(uint64_t)));
                 cuda_err_chk(cudaMemset(h_pc->pdt.legacy_wait_poll_cycles,
                                         0, sizeof(uint64_t)));
                 cuda_err_chk(cudaMemset(legacy_unique_page_fills_d, 0,
                                         sizeof(uint64_t)));
                 cuda_err_chk(cudaMemset(legacy_repeated_page_fills_d, 0,
                                         sizeof(uint64_t)));
                 cuda_err_chk(cudaMemset(legacy_cache_evictions_d, 0,
                                         sizeof(uint64_t)));
                 cuda_err_chk(cudaMemset(legacy_pending_polls_d, 0,
                                         sizeof(uint64_t)));
                 cuda_err_chk(cudaMemset(legacy_busy_page_wait_events_d, 0,
                                         sizeof(uint64_t)));
                 cuda_err_chk(cudaMemset(legacy_dirty_eviction_writebacks_d, 0,
                                         sizeof(uint64_t)));
                 cuda_err_chk(cudaMemset(legacy_fill_bitmap_d, 0,
                                         legacy_fill_bitmap_words *
                                             sizeof(uint32_t)));
                 if (legacy_blocking_profile_d != nullptr) {
                     cuda_err_chk(cudaMemset(
                         legacy_blocking_profile_d, 0,
                         sizeof(LegacyBlockingProfileSummary)));
                 }
             }
             cuda_err_chk(cudaDeviceSynchronize());
#ifdef BAM_ENABLE_NVMF_REMOTE
             if (remote_service) {
                 remote_service->snapshot_counts(&remote_submitted_before,
                                                  &remote_completed_before);
                 remote_debug_before =
                     h_pc->snapshot_remote_debug_counters();
             }
#endif

             cuda_err_chk(cudaEventRecord(start, 0));
   // printf("*****baseaddr: %p\n", h_pc->pdt.base_addr);
   //          fflush(stdout);

             // Run BFS
             changed_h = 1;
             LegacyBlockingProfileSummary legacy_level_profile_previous = {};

             //printf("Hash Stride: %llu Coarse: %llu\n", (settings.stride), settings.coarse);
             
             do {
                 uint64_t active = changed_h;
                 uint32_t level_profile_sample_rate =
                     legacy_profile_sample_rate;
                 if (legacy_profile_sample_rate != 0 &&
                     legacy_profile_min_samples_per_level != 0) {
                     level_profile_sample_rate = static_cast<uint32_t>(
                         (active + legacy_profile_min_samples_per_level - 1) /
                         legacy_profile_min_samples_per_level);
                     if (level_profile_sample_rate == 0) {
                         level_profile_sample_rate = 1;
                     }
                 }
                 if (type == FRONTIER_COALESCE_PTR_PC) {
                     std::cout << "BFS Level Profile:"
                               << " level=" << level
                               << " frontier_size=" << active
                               << " sample_rate=" << level_profile_sample_rate
                               << std::endl;
                 }
                 changed_h = 0;
                 cuda_err_chk(cudaMemcpy(changed_d, &changed_h, sizeof(uint64_t), cudaMemcpyHostToDevice));
                 auto start = std::chrono::system_clock::now();
                 switch (type) {
                     case BASELINE:
                         kernel_baseline<<<blockDim, numthreads>>>(label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d, globalvisitedcount_d, vertexVisitCount_d);
                         break;
                     case COALESCE:
                         kernel_coalesce<<<blockDim, numthreads>>>(label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d);
                         break;
                     case COALESCE_HASH:
                         //TODO: fix the stride 
                         kernel_coalesce_hash<<<blockDim, numthreads>>>(label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d, settings.stride);
                         break;
                     case COALESCE_CHUNK:
                         kernel_coalesce_chunk<<<blockDim, numthreads>>>(label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d);
                         break;
                     case BASELINE_PC:
                         //printf("Calling Page cache enabled baseline kernel\n");
                         kernel_baseline_pc<<<blockDim, numthreads>>>(h_array->d_array_ptr, label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d, globalvisitedcount_d, vertexVisitCount_d);
                         break;
                     case COALESCE_PC:
                         //printf("Calling Page cache enabled coalesce kernel\n");
                         kernel_coalesce_pc<<<blockDim, numthreads>>>(h_array->d_array_ptr, label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d);
                         break;
                     case COALESCE_PTR_PC:
                         //printf("Calling Page cache enabled coalesce kernel\n");
                         kernel_coalesce_ptr_pc<<<blockDim, numthreads>>>(h_array->d_array_ptr, label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d);
                         break;
                     case COALESCE_HASH_PTR_PC:
                         {
                            //  //TODO: fix the stride
                            //  //printf("Calling transposed kernel\n");
                            //  uint64_t stride = settings.stride; 
                            //  if(iter == 6){
                            //      printf("changing stride\n");
                            //      fflush(stdout);
                            //      stride = 768; 
                            //  }
                             kernel_coalesce_hash_ptr_pc<<<blockDim, numthreads>>>(h_array->d_array_ptr, label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d, settings.stride);
                             break;
                         }
                    case COALESCE_CHUNK_PC:
                         //printf("Calling Page cache enabled coalesce chunk kernel\n");
                         kernel_coalesce_chunk_pc<<<blockDim, numthreads>>>(h_array->d_array_ptr, label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d);
                         break;

                    case COALESCE_COARSE:
                         {
                             kernel_coalesce_coarse<<<blockDim, numthreads>>>(label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d, settings.coarse);
                             break;
                         }
                    case COALESCE_HASH_COARSE:
                         {
                            kernel_coalesce_hash_coarse<<<blockDim, numthreads>>>(label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d, settings.coarse, settings.stride);
                             break;
                         }
                    case COALESCE_COARSE_PTR_PC:
                         {
                             kernel_coalesce_coarse_ptr_pc<<<blockDim, numthreads>>>(h_array->d_array_ptr, label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d, settings.coarse);
                             break;
                         }
                    case COALESCE_HASH_COARSE_PTR_PC:
                         {
                             kernel_coalesce_hash_coarse_ptr_pc<<<blockDim, numthreads>>>(h_array->d_array_ptr, label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d, settings.coarse, settings.stride);
                             break;
                         }
                    case COALESCE_HASH_HALF:
                         {
                             kernel_coalesce_hash_half<<<blockDim, numthreads>>>(label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d, settings.stride);
                             break;
                         }
                    case COALESCE_HASH_HALF_PTR_PC:
                         {
                             kernel_coalesce_hash_half_ptr_pc<<<blockDim, numthreads>>>(h_array->d_array_ptr, label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d, settings.stride);
                             break;
                         }
                     case FRONTIER_BASELINE:
                          // kernel_frontier_baseline(uint32_t *label, const uint32_t level, const uint64_t vertex_count,
                          //       const uint64_t *vertexList, const EdgeT *edgeList, const uint64_t curr_frontier_size, unsigned long long *changed,
                          //                          const uint32_t *curr_frontier, uint32_t *next_frontier)
                         numblocks = ((active + numthreads) / numthreads);
                         assert(numblocks <= 0xFFFFFFFF);
                         kernel_frontier_baseline<<<numblocks, numthreads>>>((unsigned int*)label_d, (unsigned int) level, vertex_count, vertexList_d, edgeList_d, active,(unsigned long long int*)changed_d, curr_frontier_d, next_frontier_d);
                         tmp_front = curr_frontier_d;
                         curr_frontier_d = next_frontier_d;
                         next_frontier_d = tmp_front;
                         break;
                     case FRONTIER_COALESCE:
                         // kernel_frontier_baseline(uint32_t *label, const uint32_t level, const uint64_t vertex_count,
                         //       const uint64_t *vertexList, const EdgeT *edgeList, const uint64_t curr_frontier_size, unsigned long long *changed,
                         //                          const uint32_t *curr_frontier, uint32_t *next_frontier)
                     {
                         const uint64_t worker_warps = std::min(
                             active, static_cast<uint64_t>(settings.frontierWorkerWarps));
                         numblocks = (worker_warps + kFrontierWindowWarpsPerBlock - 1) /
                                     kFrontierWindowWarpsPerBlock;
                         assert(numblocks <= 0xFFFFFFFF);
                         //printf("numblocks: %llu\n", numblocks);
                         kernel_frontier_coalesce<<<numblocks, numthreads>>>((unsigned int*)label_d, (unsigned int) level, vertex_count, vertexList_d, edgeList_d, active,(unsigned long long int*)changed_d, curr_frontier_d, next_frontier_d, worker_warps);
                         tmp_front = curr_frontier_d;
                         curr_frontier_d = next_frontier_d;
                         next_frontier_d = tmp_front;
                         break;
                     }
                     case FRONTIER_BASELINE_PC:
                          // kernel_frontier_baseline(uint32_t *label, const uint32_t level, const uint64_t vertex_count,
                          //       const uint64_t *vertexList, const EdgeT *edgeList, const uint64_t curr_frontier_size, unsigned long long *changed,
                          //                          const uint32_t *curr_frontier, uint32_t *next_frontier)
                         numblocks = ((active + numthreads) / numthreads);
                         assert(numblocks <= 0xFFFFFFFF);
                         kernel_frontier_baseline_pc<<<numblocks, numthreads>>>((unsigned int*)label_d, (unsigned int) level, vertex_count, vertexList_d, h_array->d_array_ptr, active,(unsigned long long int*)changed_d, curr_frontier_d, next_frontier_d);
                         tmp_front = curr_frontier_d;
                         curr_frontier_d = next_frontier_d;
                         next_frontier_d = tmp_front;
                         break;
                     case FRONTIER_COALESCE_PC:
                         // kernel_frontier_baseline(uint32_t *label, const uint32_t level, const uint64_t vertex_count,
                         //       const uint64_t *vertexList, const EdgeT *edgeList, const uint64_t curr_frontier_size, unsigned long long *changed,
                         //                          const uint32_t *curr_frontier, uint32_t *next_frontier)
                         numblocks = ((active * WARP_SIZE + numthreads) / numthreads);
                         assert(numblocks <= 0xFFFFFFFF);
                         //printf("numblocks: %llu\t", numblocks);
                         kernel_frontier_coalesce_pc<<<numblocks, numthreads>>>((unsigned int*)label_d, (unsigned int) level, vertex_count, vertexList_d, h_array->d_array_ptr, active,(unsigned long long int*)changed_d, curr_frontier_d, next_frontier_d);
                         tmp_front = curr_frontier_d;
                         curr_frontier_d = next_frontier_d;
                         next_frontier_d = tmp_front;
                         break;
                 case FRONTIER_COALESCE_PTR_PC:
                 {
                         numblocks = ((active * WARP_SIZE + numthreads) / numthreads);
                         assert(numblocks <= 0xFFFFFFFF);
                         //printf("numblocks: %llu\t", numblocks);
                         kernel_frontier_coalesce_ptr_pc<<<numblocks, numthreads>>>(
                             (unsigned int*)label_d, (unsigned int)level,
                             vertex_count, vertexList_d, h_array->d_array_ptr,
                             active, (unsigned long long int*)changed_d,
                             curr_frontier_d, next_frontier_d,
                             legacy_blocking_profile_d,
                             legacy_blocking_records_d,
                             level_profile_sample_rate,
                             legacy_profile_seed);
                         tmp_front = curr_frontier_d;
                         curr_frontier_d = next_frontier_d;
                         next_frontier_d = tmp_front;
                         break;
                     }
                     case FRONTIER_WINDOW_PC:
                     {
                         const FrontierWindowMode window_mode =
                             static_cast<FrontierWindowMode>(
                                 settings.executionMode);
                         const uint32_t window =
                             window_mode == FRONTIER_WINDOW_ASYNC ?
                             settings.asyncPageCacheWindow : 1u;
                         const uint64_t worker_warps = std::min(
                             active,
                             static_cast<uint64_t>(
                                 settings.frontierWorkerWarps));
                         numblocks =
                             (worker_warps +
                              kFrontierWindowWarpsPerBlock - 1) /
                             kFrontierWindowWarpsPerBlock;
                         assert(numblocks <= 0xFFFFFFFF);
                         kernel_frontier_window_pc<<<numblocks, numthreads>>>(
                             label_d,
                             level,
                             vertex_count,
                             vertexList_d,
                             h_array->d_array_ptr,
                             active,
                             reinterpret_cast<unsigned long long*>(changed_d),
                             curr_frontier_d,
                             next_frontier_d,
                             window_mode,
                             window,
                             worker_warps,
                             async_stats_d);
                         tmp_front = curr_frontier_d;
                         curr_frontier_d = next_frontier_d;
                         next_frontier_d = tmp_front;
                         break;
                     }
                     case OPTIMIZED: 
                            kernel_optimized<<<numblocks, numthreads>>>(label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d,firstVertexList_d, num_elems_in_cl, n_tiles,settings.stride);
                            break;
                     case OPTIMIZED_PC: 
                           kernel_optimized_ptr_pc<<<numblocks, numthreads>>>(h_array->d_array_ptr, label_d, level, vertex_count, vertexList_d, edgeList_d, changed_d,firstVertexList_d, num_elems_in_cl, n_tiles, settings.stride, iter);
                           break;
                     default:
                         fprintf(stderr, "Invalid type\n");
                         exit(1);
                         break;
                 }

                 iter++;
                 level++;

                 cuda_err_chk(cudaMemcpy(&changed_h, changed_d, sizeof(uint64_t), cudaMemcpyDeviceToHost));
                 if (legacy_blocking_profile_d != nullptr) {
                     LegacyBlockingProfileSummary current = {};
                     cuda_err_chk(cudaMemcpy(&current,
                                             legacy_blocking_profile_d,
                                             sizeof(current),
                                             cudaMemcpyDeviceToHost));
#define LEVEL_DELTA(field) (current.field - legacy_level_profile_previous.field)
                     std::cout << "BFS Level Metrics:"
                               << " level=" << (level - 1)
                               << " frontier_size=" << active
                               << " sampled_warps=" << LEVEL_DELTA(sampled_warps)
                               << " sampled_edges=" << LEVEL_DELTA(sampled_edges)
                               << " blocked_warps=" << LEVEL_DELTA(warps_with_blocking_miss)
                               << " blocked_suffix_edges=" << LEVEL_DELTA(edges_behind_first_blocking_miss)
                               << " total_cycles=" << LEVEL_DELTA(total_cycles)
                               << " compute_cycles=" << LEVEL_DELTA(bfs_compute_cycles)
                               << " cache_access_cycles=" << LEVEL_DELTA(cache_access_cycles)
                               << " miss_submit_cycles=" << LEVEL_DELTA(miss_submit_cycles)
                               << " remote_wait_cycles=" << LEVEL_DELTA(remote_wait_cycles)
                               << " coalesced_wait_cycles=" << LEVEL_DELTA(coalesced_wait_cycles)
                               << " control_cycles=" << LEVEL_DELTA(frontier_control_cycles)
                               << std::endl;
#undef LEVEL_DELTA
                     legacy_level_profile_previous = current;
                 }
                 //auto end = std::chrono::system_clock::now();
                 //if(mem == BAFS_DIRECT) {
                 //     h_array->print_reset_stats();

                 // }
                 //auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
                 //std::cout << "Iter "<< iter << " Time: " << elapsed.count() << " ms" << std::endl;

                 //break;
             } while(changed_h);

             cuda_err_chk(cudaEventRecord(end, 0));
             cuda_err_chk(cudaEventSynchronize(end));
             cuda_err_chk(cudaEventElapsedTime(&milliseconds, start, end));
             std::vector<uint32_t> gpu_labels(vertex_count);
             cuda_err_chk(cudaMemcpy(gpu_labels.data(), label_d,
                                     vertex_count * sizeof(uint32_t),
                                     cudaMemcpyDeviceToHost));
             uint64_t traversed_edges = 0;
             uint64_t reached_vertices = 0;
             for (uint64_t vertex = 0; vertex < vertex_count; ++vertex) {
                 if (gpu_labels[vertex] != MYINFINITY) {
                     ++reached_vertices;
                     traversed_edges += vertexList_h[vertex + 1] -
                                        vertexList_h[vertex];
                 }
             }
             const double traversal_seconds = milliseconds / 1000.0;
             const double teps = traversal_seconds == 0.0 ? 0.0 :
                 static_cast<double>(traversed_edges) / traversal_seconds;
             RangeStats range_stats = {};
             double cache_hit_ratio = 0.0;
             if (is_page_cache_impl(type)) {
                 range_stats = h_array->snapshot_stats();
                 if (range_stats.logical_accesses != 0) {
                     cache_hit_ratio =
                         static_cast<double>(range_stats.hit_accesses) /
                         static_cast<double>(range_stats.logical_accesses);
                 }
             }
             AsyncPageCacheStats async_stats = {};
             if (async_stats_d != nullptr) {
                 cuda_err_chk(cudaMemcpy(&async_stats, async_stats_d,
                                         sizeof(async_stats),
                                         cudaMemcpyDeviceToHost));
             }
             uint64_t legacy_submit_retry_cycles = 0;
             uint64_t legacy_wait_poll_cycles = 0;
             uint64_t legacy_unique_page_fills = 0;
             uint64_t legacy_repeated_page_fills = 0;
             uint64_t legacy_cache_evictions = 0;
             uint64_t legacy_pending_polls = 0;
             uint64_t legacy_busy_page_wait_events = 0;
             uint64_t legacy_dirty_eviction_writebacks = 0;
             LegacyBlockingProfileSummary legacy_blocking_profile = {};
             if (type == FRONTIER_COALESCE_PTR_PC) {
                 cuda_err_chk(cudaMemcpy(&legacy_submit_retry_cycles,
                                         h_pc->pdt.legacy_submit_retry_cycles,
                                         sizeof(uint64_t), cudaMemcpyDeviceToHost));
                 cuda_err_chk(cudaMemcpy(&legacy_wait_poll_cycles,
                                         h_pc->pdt.legacy_wait_poll_cycles,
                                         sizeof(uint64_t), cudaMemcpyDeviceToHost));
                 cuda_err_chk(cudaMemcpy(&legacy_unique_page_fills,
                                         legacy_unique_page_fills_d,
                                         sizeof(uint64_t), cudaMemcpyDeviceToHost));
                 cuda_err_chk(cudaMemcpy(&legacy_repeated_page_fills,
                                         legacy_repeated_page_fills_d,
                                         sizeof(uint64_t), cudaMemcpyDeviceToHost));
                 cuda_err_chk(cudaMemcpy(&legacy_cache_evictions,
                                         legacy_cache_evictions_d,
                                         sizeof(uint64_t), cudaMemcpyDeviceToHost));
                 cuda_err_chk(cudaMemcpy(&legacy_pending_polls,
                                         legacy_pending_polls_d,
                                         sizeof(uint64_t), cudaMemcpyDeviceToHost));
                 cuda_err_chk(cudaMemcpy(&legacy_busy_page_wait_events,
                                         legacy_busy_page_wait_events_d,
                                         sizeof(uint64_t), cudaMemcpyDeviceToHost));
                 cuda_err_chk(cudaMemcpy(&legacy_dirty_eviction_writebacks,
                                         legacy_dirty_eviction_writebacks_d,
                                         sizeof(uint64_t), cudaMemcpyDeviceToHost));
                 if (legacy_blocking_profile_d != nullptr) {
                     cuda_err_chk(cudaMemcpy(
                         &legacy_blocking_profile,
                         legacy_blocking_profile_d,
                         sizeof(legacy_blocking_profile),
                         cudaMemcpyDeviceToHost));
                 }
             }

             if (settings.verify) {
                 std::vector<uint64_t> host_offsets(
                     vertexList_h, vertexList_h + vertex_count + 1);
                 if (mem == UVM_DIRECT) {
                     for (uint64_t& offset : host_offsets) {
                         offset -= 2;
                     }
                 }
                 const std::vector<uint32_t> cpu_labels =
                     cpu_bfs_labels(host_offsets, verification_edges,
                                    static_cast<uint32_t>(src));
                 const bool verification_passed = cpu_labels == gpu_labels;
                 std::cout << "correctness="
                           << (verification_passed ? "PASS" : "FAIL")
                           << std::endl;
                 if (!verification_passed) {
                     throw error("GPU BFS labels do not match CPU BFS labels");
                 }
             }

#ifdef BAM_ENABLE_NVMF_REMOTE
             uint64_t remote_request_issues = 0;
             uint64_t remote_read_issues = 0;
             uint64_t remote_write_issues = 0;
             uint64_t remote_other_issues = 0;
             uint64_t remote_completed_payload_bytes = 0;
             uint64_t remote_try_finish_pending = 0;
             uint64_t remote_retry_eagain = 0;
             uint64_t remote_submit_lock_eagain = 0;
             uint64_t remote_request_ring_full_eagain = 0;
             uint64_t remote_completion_status_eagain = 0;
             uint64_t remote_worker_completed_min = 0;
             uint64_t remote_worker_completed_max = 0;
             if (remote_service) {
                 remote_service->snapshot_counts(&remote_submitted_after,
                                                  &remote_completed_after);
                 remote_debug_after =
                     h_pc->snapshot_remote_debug_counters();
                 remote_request_issues = remote_debug_after.issue_count -
                                         remote_debug_before.issue_count;
                 remote_read_issues = remote_debug_after.read_issue_count -
                                      remote_debug_before.read_issue_count;
                 remote_write_issues = remote_debug_after.write_issue_count -
                                       remote_debug_before.write_issue_count;
                 remote_other_issues = remote_debug_after.other_issue_count -
                                       remote_debug_before.other_issue_count;
                 uint64_t completed_operations = 0;
                 for (size_t worker = 0;
                      worker < remote_completed_after.size(); ++worker) {
                     completed_operations += remote_completed_after[worker] -
                                             remote_completed_before[worker];
                 }
                 remote_completed_payload_bytes = completed_operations * pc_page_size;
                 remote_try_finish_pending =
                     remote_debug_after.try_finish_pending_count -
                     remote_debug_before.try_finish_pending_count;
                 remote_retry_eagain = remote_debug_after.retry_eagain_count -
                     remote_debug_before.retry_eagain_count;
                 remote_submit_lock_eagain =
                     remote_debug_after.submit_lock_eagain_count -
                     remote_debug_before.submit_lock_eagain_count;
                 remote_request_ring_full_eagain =
                     remote_debug_after.request_ring_full_eagain_count -
                     remote_debug_before.request_ring_full_eagain_count;
                 remote_completion_status_eagain =
                     remote_debug_after.completion_status_eagain_count -
                     remote_debug_before.completion_status_eagain_count;
                 if (!remote_completed_after.empty()) {
                     bool have_worker = false;
                     for (size_t worker = 0;
                          worker < remote_completed_after.size(); ++worker) {
                         const uint64_t completed =
                             remote_completed_after[worker] -
                             remote_completed_before[worker];
                         if (!have_worker || completed < remote_worker_completed_min) {
                             remote_worker_completed_min = completed;
                         }
                         if (!have_worker || completed > remote_worker_completed_max) {
                             remote_worker_completed_max = completed;
                         }
                         have_worker = true;
                     }
                 }
             }
#else
             const uint64_t remote_request_issues = 0;
             const uint64_t remote_read_issues = 0;
             const uint64_t remote_write_issues = 0;
             const uint64_t remote_other_issues = 0;
             const uint64_t remote_completed_payload_bytes = 0;
             const uint64_t remote_try_finish_pending = 0;
             const uint64_t remote_retry_eagain = 0;
             const uint64_t remote_submit_lock_eagain = 0;
             const uint64_t remote_request_ring_full_eagain = 0;
             const uint64_t remote_completion_status_eagain = 0;
             const uint64_t remote_worker_completed_min = 0;
             const uint64_t remote_worker_completed_max = 0;
#endif
             std::cout << "BFS Metrics:"
                       << " frontier_mode="
                       << (type == FRONTIER_WINDOW_PC ?
                           (settings.executionMode == FRONTIER_WINDOW_POINTER_CONTROL ?
                               "page_aware_ptr" :
                               (settings.executionMode == FRONTIER_WINDOW_BLOCKING ?
                                "page_blocking" :
                                (settings.executionMode == FRONTIER_WINDOW_SYNC ?
                                 "single_task" : "async_window"))) :
                           (type == FRONTIER_COALESCE_PTR_PC ?
                               "legacy_bam_ptr" : "other"))
                       << " frontier_window="
                       << (type == FRONTIER_WINDOW_PC ?
                           (settings.executionMode == FRONTIER_WINDOW_ASYNC ?
                               settings.asyncPageCacheWindow : 1) : 0)
                       << " configured_worker_warps="
                       << (type == FRONTIER_WINDOW_PC ?
                           settings.frontierWorkerWarps : 0)
                       << " traversal_time_ms=" << milliseconds
                       << " teps=" << teps
                       << " traversed_edges=" << traversed_edges
                       << " reached_vertices=" << reached_vertices
                       << " levels=" << iter
                       << " remote_request_issues=" << remote_request_issues
                       << " remote_read_issues=" << remote_read_issues
                       << " remote_write_issues=" << remote_write_issues
                       << " remote_other_issues=" << remote_other_issues
                       /* Compatibility alias used by existing end-to-end
                        * summarizers.  Unlike the former total issue count,
                        * this now contains READ commands only. */
                       << " remote_page_reads=" << remote_read_issues
                       << " remote_completed_payload_bytes="
                       << remote_completed_payload_bytes
                       << " remote_try_finish_pending="
                       << remote_try_finish_pending
                       << " remote_retry_eagain=" << remote_retry_eagain
                       << " remote_submit_lock_eagain="
                       << remote_submit_lock_eagain
                       << " remote_request_ring_full_eagain="
                       << remote_request_ring_full_eagain
                       << " remote_completion_status_eagain="
                       << remote_completion_status_eagain
                       << " remote_worker_completed_min="
                       << remote_worker_completed_min
                       << " remote_worker_completed_max="
                       << remote_worker_completed_max
                       << " cache_logical_accesses="
                       << range_stats.logical_accesses
                       << " cache_hits=" << range_stats.hit_accesses
                       << " cache_misses=" << range_stats.miss_accesses
                       << " cache_fill_reads=" << range_stats.cache_fill_reads
                       << " cache_hit_ratio=" << cache_hit_ratio
                       << " async_submitted=" << async_stats.submitted
                       << " eviction_writebacks="
                       << async_stats.eviction_writebacks
                       << " suspend_count=" << async_stats.suspended
                       << " resume_count=" << async_stats.resumed
                       << " retry_count=" << async_stats.retries
                       << " duplicate_miss_joined="
                       << async_stats.duplicate_miss_joined
                       << " pending_rounds="
                       << async_stats.pending_rounds
                       << " ready_while_pending="
                       << async_stats.ready_while_pending
                       << " max_pending_per_warp="
                       << async_stats.max_pending_per_warp
                       << " async_errors=" << async_stats.errors
                       << " legacy_wait_poll_cycles="
                       << legacy_wait_poll_cycles
                       << " legacy_submit_retry_cycles="
                       << legacy_submit_retry_cycles
                       << " legacy_unique_page_fills="
                       << legacy_unique_page_fills
                       << " legacy_repeated_page_fills="
                       << legacy_repeated_page_fills
                       << " legacy_cache_evictions="
                       << legacy_cache_evictions
                       << " legacy_pending_polls="
                       << legacy_pending_polls
                       << " legacy_busy_page_wait_events="
                       << legacy_busy_page_wait_events
                       << " legacy_dirty_eviction_writebacks="
                       << legacy_dirty_eviction_writebacks
                       << " legacy_profile_sample_rate="
                       << legacy_profile_sample_rate
                       << " legacy_profile_min_samples_per_level="
                       << legacy_profile_min_samples_per_level
                       << " legacy_profile_seed="
                       << legacy_profile_seed
                       << " legacy_profile_sampled_warps="
                       << legacy_blocking_profile.sampled_warps
                       << " legacy_profile_sampled_edges="
                       << legacy_blocking_profile.sampled_edges
                       << " legacy_profile_blocked_warps="
                       << legacy_blocking_profile.warps_with_blocking_miss
                       << " legacy_profile_blocked_suffix_edges="
                       << legacy_blocking_profile.edges_behind_first_blocking_miss
                       << " legacy_profile_total_cycles="
                       << legacy_blocking_profile.total_cycles
                       << " legacy_profile_compute_cycles="
                       << legacy_blocking_profile.bfs_compute_cycles
                       << " legacy_profile_cache_hit_access_cycles="
                       << legacy_blocking_profile.cache_access_cycles
                       << " legacy_profile_miss_submit_cycles="
                       << legacy_blocking_profile.miss_submit_cycles
                       << " legacy_profile_remote_wait_cycles="
                       << legacy_blocking_profile.remote_wait_cycles
                       << " legacy_profile_coalesced_wait_cycles="
                       << legacy_blocking_profile.coalesced_wait_cycles
                       << " legacy_profile_control_cycles="
                       << legacy_blocking_profile.frontier_control_cycles
                       << " legacy_profile_suffix_1="
                       << legacy_blocking_profile.blocked_suffix_histogram[0]
                       << " legacy_profile_suffix_2_4="
                       << legacy_blocking_profile.blocked_suffix_histogram[1]
                       << " legacy_profile_suffix_5_16="
                       << legacy_blocking_profile.blocked_suffix_histogram[2]
                       << " legacy_profile_suffix_17_64="
                       << legacy_blocking_profile.blocked_suffix_histogram[3]
                       << " legacy_profile_suffix_65_256="
                       << legacy_blocking_profile.blocked_suffix_histogram[4]
                       << " legacy_profile_suffix_257_1024="
                       << legacy_blocking_profile.blocked_suffix_histogram[5]
                       << " legacy_profile_suffix_gt_1024="
                       << legacy_blocking_profile.blocked_suffix_histogram[6]
                       << std::endl;
             if(iter > 1){
                 printf("run %*d: ", 3, i);
                 printf("src %*u, ", 10, src);
                 printf("iteration %*u, ", 3, iter);
                 printf("time %*f ms\n", 12, milliseconds);
                 fflush(stdout);
                 avg_milliseconds += (double)milliseconds;
				 num_run++; 
			 }
			 else {
                 avg_milliseconds += 0;
			 }
            
             if(settings.src == 0)
                   src += vertex_count / total_run;
             printf("\nBFS-%d Graph:%s \t Impl: %d \t SSD: %d \t CL: %d \t Cache: %llu \t Stride: %llu \t Coarse: %d \t AvgTime %f ms\n", i, filename.c_str(), type, settings.n_ctrls, settings.pageSize, settings.maxPageCacheSize, settings.stride, settings.coarse, milliseconds);
         }
         
#ifdef BAM_ENABLE_NVMF_REMOTE
         if (remote_service) {
             remote_service->stop();
             if (remote_service->service_error() != 0) {
                 throw error(string("Remote BFS service failed: ") +
                             std::to_string(remote_service->service_error()));
             }
         }
#endif
         free(vertexList_h);
         if (is_page_cache_impl(type)) {
            delete h_array;
            delete h_range;
            delete h_pc;
         }
         if (async_stats_d != nullptr)
             cuda_err_chk(cudaFree(async_stats_d));
         if (legacy_unique_page_fills_d != nullptr)
             cuda_err_chk(cudaFree(legacy_unique_page_fills_d));
         if (legacy_repeated_page_fills_d != nullptr)
             cuda_err_chk(cudaFree(legacy_repeated_page_fills_d));
         if (legacy_cache_evictions_d != nullptr)
             cuda_err_chk(cudaFree(legacy_cache_evictions_d));
         if (legacy_pending_polls_d != nullptr)
             cuda_err_chk(cudaFree(legacy_pending_polls_d));
         if (legacy_busy_page_wait_events_d != nullptr)
             cuda_err_chk(cudaFree(legacy_busy_page_wait_events_d));
         if (legacy_dirty_eviction_writebacks_d != nullptr)
             cuda_err_chk(cudaFree(legacy_dirty_eviction_writebacks_d));
         if (legacy_fill_bitmap_d != nullptr)
             cuda_err_chk(cudaFree(legacy_fill_bitmap_d));
         if (legacy_blocking_profile_d != nullptr)
             cuda_err_chk(cudaFree(legacy_blocking_profile_d));
         if (legacy_blocking_records_d != nullptr)
             cuda_err_chk(cudaFree(legacy_blocking_records_d));
         if (curr_frontier_d != nullptr)
             cuda_err_chk(cudaFree(curr_frontier_d));
         if (next_frontier_d != nullptr)
             cuda_err_chk(cudaFree(next_frontier_d));
         if (edgeList_h)
             free(edgeList_h);
         cuda_err_chk(cudaFree(vertexList_d));
         cuda_err_chk(cudaFree(label_d));
         cuda_err_chk(cudaFree(changed_d));

         cuda_err_chk(cudaFree(globalvisitedcount_d));
         cuda_err_chk(cudaFree(vertexVisitCount_d));
         vertexVisitCount_h.clear();

         if (edgeList_d)
             cuda_err_chk(cudaFree(edgeList_d));
         
         for (Controller* controller : ctrls)
             delete controller;
    }
    catch (const error& e){
        fprintf(stderr, "Unexpected error: %s\n", e.what());
        return 1;
    }
    return 0;
}
