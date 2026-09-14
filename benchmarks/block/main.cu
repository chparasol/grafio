#include <cuda.h>
#include <algorithm>
#include <nvm_ctrl.h>
#include <nvm_types.h>
#include <nvm_queue.h>
#include <nvm_util.h>
#include <nvm_admin.h>
#include <nvm_error.h>
#include <nvm_cmd.h>
#include <string>
#include <stdexcept>
#include <memory>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cerrno>
#include <chrono>
#include <thread>
#include <map>
#include <numeric>
#include <random>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <ctrl.h>
#include <buffer.h>
#include "settings.h"
#include <event.h>
#include <queue.h>
#include <nvm_parallel_queue.h>
#include <nvm_io.h>
#include <page_cache.h>
#ifdef BAM_ENABLE_NVMF_REMOTE
#include <page_cache_remote_service.h>
#include <page_cache_remote_backend.h>
#endif
#include <util.h>
#include <iostream>
#include <fstream>
#include <byteswap.h>
#ifdef __DIS_CLUSTER__
#include <sisci_api.h>
#endif

using error = std::runtime_error;
using std::string;

static string
trid_field(const char* trid, const char* field)
{
    if (trid == nullptr || field == nullptr) {
        return {};
    }

    const string text(trid);
    const string prefix_colon = string(field) + ":";
    const string prefix_equal = string(field) + "=";
    size_t begin = text.find(prefix_colon);
    size_t prefix_size = prefix_colon.size();
    if (begin == string::npos) {
        begin = text.find(prefix_equal);
        prefix_size = prefix_equal.size();
    }
    if (begin == string::npos || (begin != 0 && text[begin - 1] != ' ')) {
        return {};
    }
    begin += prefix_size;
    const size_t end = text.find(' ', begin);
    return text.substr(begin, end == string::npos ? string::npos : end - begin);
}

__forceinline__ __device__ uint64_t
globaltimer_ns()
{
    uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
    return value;
}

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

static uint32_t
remote_async_depth_from_env()
{
    const char* value = std::getenv("BAM_REMOTE_ASYNC_DEPTH");
    char* end = nullptr;
    unsigned long parsed;

    if (value == nullptr || *value == '\0') {
        // Preserve the historic default: async is enabled only when the
        // environment variable is explicitly set to a non-zero depth.
        return 0;
    }

    errno = 0;
    parsed = std::strtoul(value, &end, 0);
    if (errno != 0 || end == value || end == nullptr || *end != '\0' ||
        parsed > UINT32_MAX) {
        throw error("BAM_REMOTE_ASYNC_DEPTH must be 0, 1, 2, 4, 8, 16, or 32");
    }

    if (parsed != 0 && parsed != 1 && parsed != 2 && parsed != 4 &&
        parsed != 8 && parsed != 16 && parsed != 32) {
        throw error("BAM_REMOTE_ASYNC_DEPTH must be 0, 1, 2, 4, 8, 16, or 32");
    }

    return static_cast<uint32_t>(parsed);
}

static uint64_t
remote_async_window_from_env()
{
    const char* value = std::getenv("BAM_REMOTE_ASYNC_WINDOW");
    char* end = nullptr;
    unsigned long long parsed;

    if (value == nullptr || *value == '\0') {
        return 0;
    }

    errno = 0;
    parsed = std::strtoull(value, &end, 0);
    if (errno != 0 || end == value || end == nullptr || *end != '\0') {
        throw error(
            "BAM_REMOTE_ASYNC_WINDOW must be zero (automatic) or a positive request count");
    }

    return static_cast<uint64_t>(parsed);
}

static uint64_t
remote_async_threads_from_env()
{
    const char* value = std::getenv("BAM_REMOTE_ASYNC_THREADS");
    char* end = nullptr;
    unsigned long long parsed;

    if (value == nullptr || *value == '\0') {
        return 0;
    }

    errno = 0;
    parsed = std::strtoull(value, &end, 0);
    if (errno != 0 || end == value || end == nullptr || *end != '\0') {
        throw error(
            "BAM_REMOTE_ASYNC_THREADS must be zero (automatic) or a positive thread count");
    }

    return static_cast<uint64_t>(parsed);
}

//uint32_t n_ctrls = 1;
const char* const sam_ctrls_paths[] = {"/dev/libnvm0", "/dev/libnvm1", "/dev/libnvm2", "/dev/libnvm3", "/dev/libnvm4", "/dev/libnvm5", "/dev/libnvm6", "/dev/libnvm7", "/dev/libnvm8", "/dev/libnvm9"};
const char* const intel_ctrls_paths[] = {"/dev/libnvm0", "/dev/libnvm1", "/dev/libnvm2", "/dev/libnvm3", "/dev/libnvm4", "/dev/libnvm5", "/dev/libnvm6", "/dev/libnvm7", "/dev/libnvm8", "/dev/libnvm9"};
//const char* const ctrls_paths[] = {"/dev/libnvm0", "/dev/libnvm1", "/dev/libnvm2", "/dev/libnvm3", "/dev/libnvm4", "/dev/libnvm5", "/dev/libnvm6", "/dev/libnvm7", "/dev/libnvm8", "/dev/libnvm9", "/dev/libnvm10", "/dev/libnvm11", "/dev/libnvm12", "/dev/libnvm13", "/dev/libnvm14", "/dev/libnvm15", "/dev/libnvm16", "/dev/libnvm17", "/dev/libnvm18", "/dev/libnvm19", "/dev/libnvm20", "/dev/libnvm21", "/dev/libnvm22", "/dev/libnvm23", "/dev/libnvm24","/dev/libnvm25", "/dev/libnvm26", "/dev/libnvm27", "/dev/libnvm28", "/dev/libnvm29", "/dev/libnvm30", "/dev/libnvm31"};

#ifdef BAM_ENABLE_NVMF_REMOTE
static PageCacheRemoteServiceOpts
make_remote_service_opts(const Settings& settings,
                         const uint32_t remote_worker_count,
                         const uint32_t page_size)
{
    PageCacheRemoteServiceOpts opts = {};
    constexpr uint32_t default_max_outstanding = 32;
    constexpr uint32_t default_ring_depth = 1024;
    constexpr uint32_t default_submit_batch = 32;
    constexpr uint32_t default_completion_batch = 32;
    constexpr uint32_t default_bounce_buffer_count = 128;

    opts.name = "nvm_block_bench_remote";
    opts.trid = settings.remoteTrid;
    opts.requested_nsid = settings.remoteNsid;
    opts.cuda_device = settings.cudaDevice;
    opts.shm_id = settings.spdkShmId;
    opts.mem_size_mb = static_cast<int>(settings.spdkMemSizeMb);
    opts.hugepage_single_segments = settings.spdkHugepageSingleSegments;
    opts.worker_count = remote_worker_count;
    opts.remote_queue_depth = settings.remoteQueueDepth;
    opts.remote_queue_requests = settings.remoteQueueRequests;
    opts.max_outstanding =
        env_u32_or("BAM_REMOTE_MAX_OUTSTANDING", default_max_outstanding);
    opts.ring_depth =
        env_u32_or("BAM_REMOTE_RING_DEPTH", default_ring_depth);
    opts.submit_batch =
        env_u32_or("BAM_REMOTE_SUBMIT_BATCH", default_submit_batch);
    opts.completion_batch =
        env_u32_or("BAM_REMOTE_COMPLETION_BATCH", default_completion_batch);
    opts.bounce_buffer_count =
        env_u32_or("BAM_REMOTE_BOUNCE_BUFFERS", default_bounce_buffer_count);
    opts.bounce_copy_timeout_ms = env_u32_or("BAM_REMOTE_BOUNCE_COPY_TIMEOUT_MS", 30000);
    opts.page_size = page_size;
    opts.enable_gpu_direct = env_flag_enabled("BAM_REMOTE_GPU_DIRECT");

    return opts;
}
#endif


#define SIZE (8*4096)

__global__
void print_cache_kernel(page_cache_d_t* pc) {
    uint64_t tid = threadIdx.x + blockIdx.x * blockDim.x;

    if (tid == 0) {
        hexdump(pc->base_addr, SIZE);
    }
}

__global__
void new_kernel(ulonglong4* dst, ulonglong4* src, size_t num) {
    warp_memcpy<ulonglong4>(dst, src, num);

}
/*
__device__ void read_data(page_cache_t* pc, QueuePair* qp, const uint64_t starting_lba, const uint64_t n_blocks, const unsigned long long pc_entry) {
    //uint64_t starting_lba = starting_byte >> qp->block_size_log;
    //uint64_t rem_bytes = starting_byte & qp->block_size_minus_1;
    //uint64_t end_lba = CEIL((starting_byte+num_bytes), qp->block_size);

    //uint16_t n_blocks = CEIL(num_bytes, qp->block_size, qp->block_size_log);



    nvm_cmd_t cmd;
    uint16_t cid = get_cid(&(qp->sq));
    //printf("cid: %u\n", (unsigned int) cid);


    nvm_cmd_header(&cmd, cid, NVM_IO_READ, qp->nvmNamespace);
    uint64_t prp1 = pc->prp1[pc_entry];
    uint64_t prp2 = 0;
    if (pc->prps)
        prp2 = pc->prp2[pc_entry];
    //printf("tid: %llu\tstart_lba: %llu\tn_blocks: %llu\tprp1: %p\n", (unsigned long long) threadIdx.x, (unsigned long long) starting_lba, (unsigned long long) n_blocks, (void*) prp1);
    nvm_cmd_data_ptr(&cmd, prp1, prp2);
    nvm_cmd_rw_blks(&cmd, starting_lba, n_blocks);
    uint16_t sq_pos = sq_enqueue(&qp->sq, &cmd);

    uint32_t cq_pos = cq_poll(&qp->cq, cid);
    sq_dequeue(&qp->sq, sq_pos);
    cq_dequeue(&qp->cq, cq_pos);


    put_cid(&qp->sq, cid);


}

*/
/*
 * L40S (sm_89) cannot satisfy a 32-CTA-per-SM launch bound for this
 * 64-thread kernel.  A valid 16-CTA target keeps register pressure bounded
 * and preserves occupancy instead of letting ptxas ignore the constraint.
 */
__global__ __launch_bounds__(64,16)
void sequential_local_access_kernel(Controller** ctrls, page_cache_d_t* pc, uint32_t req_size,
                                    uint64_t active_threads, uint64_t target_ops,
                                    unsigned long long* req_count, uint32_t num_ctrls,
                                    uint32_t access_type, uint8_t* access_type_assignment) {
    //printf("in threads\n");
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t laneid = lane_id();
    uint32_t bid = blockIdx.x;
    uint32_t smid = get_smid();

    uint32_t ctrl;
    uint32_t queue;
    if (laneid == 0) {
        ctrl = pc->ctrl_counter->fetch_add(1, simt::memory_order_relaxed) % (pc->n_ctrls);
        //queue = ctrls[ctrl]->queue_counter.fetch_add(1, simt::memory_order_relaxed) %  (ctrls[ctrl]->n_qps);
        queue = smid % (ctrls[ctrl]->n_qps);
    }
    ctrl =  __shfl_sync(0xFFFFFFFF, ctrl, 0);
    queue =  __shfl_sync(0xFFFFFFFF, queue, 0);



    if (tid < active_threads) {
        QueuePair* qp = (ctrls[ctrl]->d_qps) + queue;
        uint32_t sector_size = page_cache_uses_remote_ring(pc) ?
                               pc->remote_sector_size :
                               qp->block_size;
        uint64_t n_blocks = req_size / sector_size;
        uint8_t opcode;
        for (uint64_t request_id = tid;
             request_id < target_ops;
             request_id += active_threads) {
            uint64_t start_block = (request_id * (uint64_t)req_size) / sector_size;
            if (access_type == MIXED) {
                opcode = access_type_assignment[request_id];
                submit_page_access(pc, qp, queue, start_block, n_blocks, tid, opcode);
            }
            else if (access_type == READ) {
                submit_page_read(pc, qp, queue, start_block, n_blocks, tid);

            }
            else {
                submit_page_write(pc, qp, queue, start_block, n_blocks, tid);
            }
            atomicAdd(req_count, 1ULL);
        }
        //submit_page_read(pc, (ctrls[ctrl]->d_qps)+(queue), queue, start_block, n_blocks, tid);
        //submit_page_read(pc, (ctrls[ctrl]->d_qps)+(queue), queue, start_block, n_blocks, tid);
        //submit_page_read(pc, (ctrls[ctrl]->d_qps)+(queue), queue, start_block, n_blocks, tid);
        //__syncthreads();
        //read_data(pc, (ctrls[ctrl].d_qps)+(queue),start_block*2, n_blocks, tid);
        //printf("tid: %llu finished\n", (unsigned long long) tid);

    }

}

__global__ //__launch_bounds__(64,32)
void random_local_access_kernel(Controller** ctrls, page_cache_d_t* pc, uint32_t req_size,
                                uint64_t active_threads, uint64_t target_ops,
                                unsigned long long* req_count, uint32_t num_ctrls,
                                uint64_t* assignment, uint32_t access_type,
                                uint8_t* access_type_assignment) {
    //printf("in threads\n");
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t laneid = lane_id();
    uint32_t bid = blockIdx.x;
    uint32_t smid = get_smid();

    uint32_t ctrl;
    uint32_t queue;
    if (laneid == 0) {
	//ctrl = smid % (pc->n_ctrls);
        ctrl = pc->ctrl_counter->fetch_add(1, simt::memory_order_relaxed) % (pc->n_ctrls);
        queue = ctrls[ctrl]->queue_counter.fetch_add(1, simt::memory_order_relaxed) %  (ctrls[ctrl]->n_qps);
        //queue = smid % (ctrls[ctrl]->n_qps);
    }
    ctrl =  __shfl_sync(0xFFFFFFFF, ctrl, 0);
    queue =  __shfl_sync(0xFFFFFFFF, queue, 0);


    if (tid < active_threads) {
        QueuePair* qp = (ctrls[ctrl]->d_qps) + queue;
        uint32_t sector_size = page_cache_uses_remote_ring(pc) ?
                               pc->remote_sector_size :
                               qp->block_size;
        uint64_t n_blocks = req_size / sector_size;
        uint8_t opcode;
        for (uint64_t request_id = tid;
             request_id < target_ops;
             request_id += active_threads) {
            uint64_t start_block =
                (assignment[request_id] * (uint64_t)req_size) / sector_size;
            if (access_type == MIXED) {
                opcode = access_type_assignment[request_id];
                submit_page_access(pc, qp, queue, start_block, n_blocks, tid, opcode);
            }
            else if (access_type == READ) {
                submit_page_read(pc, qp, queue, start_block, n_blocks, tid);

            }
            else {
                submit_page_write(pc, qp, queue, start_block, n_blocks, tid);
            }
            atomicAdd(req_count, 1ULL);
        }
        //submit_page_read(pc, (ctrls[ctrl]->d_qps)+(queue), queue, start_block, n_blocks, tid);
        //submit_page_read(pc, (ctrls[ctrl]->d_qps)+(queue), queue, start_block, n_blocks, tid);
        //submit_page_read(pc, (ctrls[ctrl]->d_qps)+(queue), queue, start_block, n_blocks, tid);
        //__syncthreads();
        //read_data(pc, (ctrls[ctrl].d_qps)+(queue),start_block*2, n_blocks, tid);
        //printf("tid: %llu finished\n", (unsigned long long) tid);

    }

}

__forceinline__
__device__
void submit_remote_block_access(page_cache_d_t* pc,
                                const uint64_t starting_lba,
                                const uint64_t n_blocks,
                                const unsigned long long pc_entry,
                                const uint8_t access_type,
                                const uint8_t assigned_access_type) {
    uint8_t opcode;

    if (access_type == MIXED) {
        opcode = assigned_access_type == NVM_IO_WRITE ?
            BAM_NVMF_OP_WRITE :
            BAM_NVMF_OP_READ;
    } else {
        opcode = access_type == WRITE ? BAM_NVMF_OP_WRITE : BAM_NVMF_OP_READ;
    }

    submit_page_remote_sync(pc,
                            0,
                            opcode,
                            starting_lba,
                            n_blocks,
                            pc_entry);
}

__global__ __launch_bounds__(64,16)
void sequential_remote_access_kernel(page_cache_d_t* pc,
                                     uint32_t req_size,
                                     uint64_t active_threads,
                                     uint64_t target_ops,
                                     unsigned long long* req_count,
                                     uint64_t* latency_ns,
                                     uint32_t access_type,
                                     uint8_t* access_type_assignment) {
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= active_threads) {
        return;
    }

    const uint32_t sector_size = pc->remote_sector_size;
    const uint64_t n_blocks = req_size / sector_size;
    for (uint64_t request_id = tid;
         request_id < target_ops;
         request_id += active_threads) {
        const uint64_t starting_lba =
            (request_id * static_cast<uint64_t>(req_size)) / sector_size;
        const uint8_t assigned_access_type =
            access_type == MIXED ? access_type_assignment[request_id] : access_type;
        const uint64_t request_start_ns = globaltimer_ns();
        submit_remote_block_access(pc,
                                   starting_lba,
                                   n_blocks,
                                   tid,
                                   access_type,
                                   assigned_access_type);
        latency_ns[request_id] = globaltimer_ns() - request_start_ns;
        atomicAdd(req_count, 1ULL);
    }
}

__global__ __launch_bounds__(64,16)
void random_remote_access_kernel(page_cache_d_t* pc,
                                 uint32_t req_size,
                                 uint64_t active_threads,
                                 uint64_t target_ops,
                                 unsigned long long* req_count,
                                 uint64_t* latency_ns,
                                 const uint64_t* assignment,
                                 uint32_t access_type,
                                 uint8_t* access_type_assignment) {
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= active_threads) {
        return;
    }

    const uint32_t sector_size = pc->remote_sector_size;
    const uint64_t n_blocks = req_size / sector_size;
    for (uint64_t request_id = tid;
         request_id < target_ops;
         request_id += active_threads) {
        const uint64_t starting_lba =
            (assignment[request_id] * static_cast<uint64_t>(req_size)) / sector_size;
        const uint8_t assigned_access_type =
            access_type == MIXED ? access_type_assignment[request_id] : access_type;
        const uint64_t request_start_ns = globaltimer_ns();
        submit_remote_block_access(pc,
                                   starting_lba,
                                   n_blocks,
                                   tid,
                                   access_type,
                                   assigned_access_type);
        latency_ns[request_id] = globaltimer_ns() - request_start_ns;
        atomicAdd(req_count, 1ULL);
    }
}

struct RemoteAsyncPending {
    PageCacheRemoteRequest request;
    uint64_t context_id;
    uint64_t generation;
    uint64_t request_id;
    uint64_t starting_lba;
    unsigned long long pc_entry;
    uint8_t opcode;
    uint64_t start_ns;
    bool active;
};

template <uint32_t AsyncDepth>
__global__ __launch_bounds__(64,16)
void gpu_direct_async_kernel(page_cache_d_t* pc,
                             uint32_t req_size,
                             uint64_t active_threads,
                             uint64_t async_window,
                             uint64_t target_ops,
                             const uint64_t* assignment,
                             uint8_t opcode,
                             bool warp_batch_submit,
                             unsigned long long* submitted_count,
                             unsigned long long* completed_count,
                             unsigned long long* pending_time_ns,
                             unsigned long long* observation_time_ns,
                             unsigned long long* ready_while_pending_issues,
                             uint64_t* latency_ns) {
    static_assert(AsyncDepth == 1 || AsyncDepth == 2 || AsyncDepth == 4 ||
                      AsyncDepth == 8 || AsyncDepth == 16 || AsyncDepth == 32,
                  "supported remote async depths are 1, 2, 4, 8, 16, and 32");
    constexpr uint32_t progress_budget = 8;
    constexpr uint32_t min_empty_progress_sleep_cycles = 64;
    constexpr uint32_t max_empty_progress_backoff = 4;
    constexpr uint16_t bounce_flags =
        BAM_NVMF_CPL_F_BOUNCE_READ_READY |
        BAM_NVMF_CPL_F_BOUNCE_WRITE_READY;
    constexpr uint16_t error_flags =
        BAM_NVMF_CPL_F_NVME_ERROR |
        BAM_NVMF_CPL_F_TRANSPORT_ERROR |
        BAM_NVMF_CPL_F_BUFFER_ERROR;

    const uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= active_threads) {
        return;
    }

    const uint32_t sector_size = pc->remote_sector_size;
    const uint64_t n_blocks = req_size / sector_size;
    RemoteAsyncPending pending[AsyncDepth] = {};
    uint32_t owned_slot_count = 0;
    for (uint64_t context_id = tid;
         context_id < async_window && owned_slot_count < AsyncDepth;
         context_id += active_threads) {
        pending[owned_slot_count].context_id = context_id;
        pending[owned_slot_count].pc_entry =
            static_cast<unsigned long long>(context_id);
        owned_slot_count++;
    }

    if (owned_slot_count == 0) {
        return;
    }

    const unsigned int warp_mask = __activemask();
    uint64_t next_request_id = tid;
    uint32_t pending_count = 0;
    uint32_t empty_progress_backoff = 0;
    unsigned long long local_pending_time_ns = 0;
    unsigned long long local_observation_time_ns = 0;
    unsigned long long local_ready_while_pending_issues = 0;
    uint64_t last_observation_ns = globaltimer_ns();

    while (__any_sync(warp_mask,
                      next_request_id < target_ops || pending_count != 0)) {
        const uint64_t observation_ns = globaltimer_ns();
        const uint64_t observation_delta_ns = observation_ns - last_observation_ns;
        local_pending_time_ns += static_cast<unsigned long long>(pending_count) * observation_delta_ns;
        local_observation_time_ns += observation_delta_ns;
        last_observation_ns = observation_ns;
        /* Every live lane visits every compile-time slot so the issue helper
         * can form queue-local warp batches even when ownership and completion
         * timing differ between lanes. */
        for (uint32_t slot = 0; slot < AsyncDepth; ++slot) {
            const bool submit_request =
                slot < owned_slot_count &&
                !pending[slot].active &&
                next_request_id < target_ops;
            const uint64_t request_id = submit_request ? next_request_id : 0;
            const uint64_t dataset_page = submit_request ?
                (assignment == nullptr ? request_id : assignment[request_id]) :
                0;
            const uint64_t starting_lba = submit_request ?
                (dataset_page * static_cast<uint64_t>(req_size)) / sector_size :
                0;
            const uint64_t context_id = submit_request ?
                pending[slot].context_id :
                0;
            const unsigned long long pc_entry = submit_request ?
                pending[slot].pc_entry :
                0;
            const uint64_t request_start_ns = submit_request ? globaltimer_ns() : 0;
            int rc = 0;
            if (warp_batch_submit) {
                rc = page_cache_remote_issue_request_direct_warp_batch(
                    pc,
                    submit_request,
                    opcode,
                    starting_lba,
                    n_blocks,
                    pc_entry,
                    context_id,
                    &pending[slot].request);
            } else if (submit_request) {
                rc = page_cache_remote_issue_request_direct(
                    pc,
                    0,
                    opcode,
                    starting_lba,
                    n_blocks,
                    pc_entry,
                    context_id,
                    &pending[slot].request);
            }
            if (!submit_request) {
                continue;
            }
            if (rc != 0) {
                page_cache_remote_fail("async warp-batch request submission failed",
                                       0,
                                       opcode,
                                       starting_lba,
                                       n_blocks,
                                       pc_entry,
                                       rc);
                return;
            }

            pending[slot].generation =
                pending[slot].request.completion_generation;
            pending[slot].request_id = request_id;
            pending[slot].starting_lba = starting_lba;
            pending[slot].opcode = opcode;
            pending[slot].start_ns = request_start_ns;
            pending[slot].active = true;
            if (pending_count != 0) {
                local_ready_while_pending_issues++;
            }
            pending_count++;
            atomicAdd(submitted_count, 1ULL);
            next_request_id += active_threads;
        }

        bool completed_any = false;
        for (uint32_t slot = 0; slot < owned_slot_count; ++slot) {
            if (!pending[slot].active) {
                continue;
            }

            GpuCompletionDesc completion = {};
            bool done = false;
            int rc = page_cache_remote_try_finish_request(pc,
                                                          0,
                                                          &pending[slot].request,
                                                          &completion,
                                                          &done);
            if (rc != 0) {
                page_cache_remote_fail("async completion status_code != 0",
                                       0,
                                       pending[slot].opcode,
                                       pending[slot].starting_lba,
                                       n_blocks,
                                       pending[slot].pc_entry,
                                       rc);
                return;
            }
            if (!done) {
                continue;
            }

            if ((completion.flags & BAM_NVMF_CPL_F_DONE) == 0 ||
                (completion.flags & (bounce_flags | error_flags)) != 0 ||
                completion.bytes_done != req_size) {
                page_cache_remote_fail("async gpu-direct I/O received invalid completion",
                                       0,
                                       pending[slot].opcode,
                                       pending[slot].starting_lba,
                                       n_blocks,
                                       pending[slot].pc_entry,
                                       -EIO);
                return;
            }

            pending[slot].active = false;
            pending_count--;
            completed_any = true;
            latency_ns[pending[slot].request_id] =
                globaltimer_ns() - pending[slot].start_ns;
            atomicAdd(completed_count, 1ULL);
        }

        if (completed_any) {
            empty_progress_backoff = 0;
        }

        if (!completed_any && pending_count != 0) {
            bool progressed_any = false;

            for (uint32_t slot = 0; slot < owned_slot_count; ++slot) {
                if (!pending[slot].active) {
                    continue;
                }

                const uint32_t remote_queue = pending[slot].request.remote_queue;
                const int service_rc = page_cache_remote_queue_error(pc, remote_queue);
                if (service_rc != 0) {
                    page_cache_remote_fail("remote service stopped during async poll",
                                           remote_queue,
                                           pending[slot].opcode,
                                           pending[slot].starting_lba,
                                           n_blocks,
                                           pending[slot].pc_entry,
                                           service_rc);
                    return;
                }

                bool queue_already_progressed = false;
                for (uint32_t previous = 0; previous < slot; ++previous) {
                    queue_already_progressed =
                        pending[previous].active &&
                        pending[previous].request.remote_queue == remote_queue;
                    if (queue_already_progressed) {
                        break;
                    }
                }
                if (!queue_already_progressed) {
                    const uint64_t poller_tag =
                        page_cache_remote_progress_poller_tag(pc, remote_queue);
                    progressed_any =
                        page_cache_remote_progress_completion_queue_with_transient_owner(
                            pc,
                            remote_queue,
                            progress_budget,
                            poller_tag) ||
                        progressed_any;
                }
            }

            if (progressed_any) {
                empty_progress_backoff = 0;
            } else {
                const uint32_t sleep_cycles =
                    min_empty_progress_sleep_cycles << empty_progress_backoff;
                if (empty_progress_backoff < max_empty_progress_backoff) {
                    empty_progress_backoff++;
                }
                __nanosleep(page_cache_remote_poll_sleep_cycles(pc, sleep_cycles));
            }
        }
    }
    const uint64_t final_observation_ns = globaltimer_ns();
    const uint64_t final_observation_delta_ns = final_observation_ns - last_observation_ns;
    local_pending_time_ns += static_cast<unsigned long long>(pending_count) * final_observation_delta_ns;
    local_observation_time_ns += final_observation_delta_ns;
    atomicAdd(pending_time_ns, local_pending_time_ns);
    atomicAdd(observation_time_ns, local_observation_time_ns);
    atomicAdd(ready_while_pending_issues, local_ready_while_pending_issues);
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

        const char* input_f;
        const uint32_t remote_async_depth = remote_async_depth_from_env();
        // Depth one is intentionally the same asynchronous kernel and API
        // path as deeper runs; it only permits one pending request per GPU
        // execution context.  Zero remains the explicit legacy-sync mode.
        const bool remote_async_enabled = remote_async_depth != 0;
        const uint64_t requested_remote_async_window =
            remote_async_window_from_env();
        const uint64_t requested_remote_async_threads =
            remote_async_threads_from_env();
        const char* warp_batch_submit_env =
            std::getenv("BAM_REMOTE_WARP_BATCH_SUBMIT");
        const bool remote_warp_batch_submit =
            warp_batch_submit_env == nullptr ?
                true :
                env_flag_enabled("BAM_REMOTE_WARP_BATCH_SUBMIT");
        const char* mpsc_request_ring_env =
            std::getenv("BAM_REMOTE_MPSC_REQUEST_RING");
        const bool remote_mpsc_request_ring =
            mpsc_request_ring_env == nullptr ?
                true :
                env_flag_enabled("BAM_REMOTE_MPSC_REQUEST_RING");

        input_f = settings.input;

        void* map_in;
        int fd_in;
        struct stat sb_in;

        if (input_f != nullptr) {
            if((fd_in = open(input_f, O_RDWR)) == -1){
                fprintf(stderr, "Input file cannot be opened\n");
                return 1;
            }

            fstat(fd_in, &sb_in);

            map_in = mmap(NULL, sb_in.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_in, 0);

            if((map_in == (void*)-1)){
                fprintf(stderr,"Input file map failed %d\n",map_in);
                return 1;
            }

            close(fd_in);
        }
        //Controller ctrl(settings.controllerPath, settings.nvmNamespace, settings.cudaDevice);
        
        cuda_err_chk(cudaSetDevice(settings.cudaDevice));
        const bool remote_debug_verbose = env_flag_enabled("BAM_REMOTE_DEBUG_VERBOSE");
        std::vector<Controller*> ctrls;
        std::unique_ptr<page_cache_t> h_pc;
        const uint32_t remote_worker_count = settings.remoteWorkerCount;
        if (settings.remoteTrid != nullptr && remote_worker_count == 0) {
            throw error("remote_workers must be non-zero");
        }

#ifdef BAM_ENABLE_NVMF_REMOTE
        std::unique_ptr<PageCacheRemoteService> remote_service;
        std::vector<uint64_t> worker_submitted_before;
        std::vector<uint64_t> worker_completed_before;
        std::vector<uint64_t> worker_submitted_after;
        std::vector<uint64_t> worker_completed_after;
        PageCacheRemoteDebugCounters remote_debug_before = {};
        PageCacheRemoteDebugCounters remote_debug_after = {};
        PageCacheRemoteBridgeDebugCounters bridge_debug_before = {};
        PageCacheRemoteBridgeDebugCounters bridge_debug_after = {};
#endif

        //auto dma = createDma(ctrl.ctrl, NVM_PAGE_ALIGN(64*1024*10, 1UL << 16), settings.cudaDevice, settings.adapter, settings.segmentId);

        //std::cout << dma.get()->vaddr << std::endl;
        //QueuePair h_qp(ctrl, settings, 1);
        //std::cout << "in main: " << std::hex << h_qp.sq.cid << "raw: " << h_qp.sq.cid<< std::endl;
        //std::memset(&h_qp, 0, sizeof(QueuePair));
        //prepareQueuePair(h_qp, ctrl, settings, 1);
        //const uint32_t ps, const uint64_t np, const uint64_t c_ps, const Settings& settings, const Controller& ctrl)
        //
        /*
        Controller** d_ctrls;
        cuda_err_chk(cudaMalloc(&d_ctrls, n_ctrls*sizeof(Controller*)));
        for (size_t i = 0; i < n_ctrls; i++)
            cuda_err_chk(cudaMemcpy(d_ctrls+i, &(ctrls[i]->d_ctrl), sizeof(Controller*), cudaMemcpyHostToDevice));
        */
        uint64_t b_size = settings.blkSize;//64;
        uint64_t g_size = (settings.numThreads + b_size - 1)/b_size;//80*16;
        uint64_t active_threads = settings.numThreads;
        uint64_t configured_remote_async_window = 0;

        if (remote_async_enabled && settings.remoteTrid == nullptr) {
            throw error("BAM_REMOTE_ASYNC_DEPTH=1, 2, 4, 8, 16, or 32 requires the remote backend");
        }
        if (remote_async_enabled &&
            settings.accessType != READ &&
            settings.accessType != WRITE) {
            throw error(
                "BAM_REMOTE_ASYNC_DEPTH=1, 2, 4, 8, 16, or 32 supports read or write access; "
                "mixed access remains unsupported");
        }

        uint64_t page_size = settings.pageSize;
        uint64_t n_pages = settings.numPages;
        if (settings.totalBytes == 0) {
            throw error("total_bytes is required");
        }
        if (settings.totalBytes % page_size != 0) {
            throw error("total_bytes must be an exact multiple of page_size");
        }
        uint64_t target_ops = settings.totalBytes / page_size;
        if (target_ops == 0) {
            throw error("target request count must be non-zero");
        }
        if (target_ops > settings.datasetPages) {
            throw error("target request count exceeds dataset_pages; increase --dataset_pages or reduce --total_bytes");
        }
        if (target_ops > std::numeric_limits<uint64_t>::max() / page_size) {
            throw error("target request bytes overflow uint64_t");
        }
        if (target_ops > std::numeric_limits<size_t>::max() / sizeof(uint64_t)) {
            throw error("target request count is too large for host request metadata");
        }
        if (settings.remoteTrid != nullptr && settings.accessType == WRITE &&
            !settings.allowDestructiveWrite) {
            throw error(
                "remote write requires --allow_destructive_write=true and a dedicated block namespace");
        }
        const string configured_remote_nqn =
            trid_field(settings.remoteTrid, "subnqn");
        if (settings.remoteTrid != nullptr && settings.expectedRemoteNqn != nullptr &&
            configured_remote_nqn != settings.expectedRemoteNqn) {
            throw error(
                "remote TRID subnqn does not match --expected_remote_nqn: configured='" +
                configured_remote_nqn + "' expected='" + settings.expectedRemoteNqn + "'");
        }
        if (settings.remoteTrid != nullptr && settings.forbiddenRemoteNqn != nullptr &&
            configured_remote_nqn == settings.forbiddenRemoteNqn) {
            throw error(
                "remote TRID subnqn matches --forbidden_remote_nqn; refusing access to the graph namespace");
        }
        uint64_t total_cache_size = (page_size * n_pages);
        //uint64_t n_pages = total_cache_size/page_size;
        //
        if (!remote_async_enabled && n_pages < active_threads) {
            std::cerr << "Please provide enough pages. Number of pages must be greater than or equal to the number of threads!\n";
            exit(1);
        }


#ifdef BAM_ENABLE_NVMF_REMOTE
        if (settings.remoteTrid != nullptr) {
            PageCacheRemoteServiceOpts remote_opts =
                make_remote_service_opts(settings, remote_worker_count, static_cast<uint32_t>(page_size));

            remote_service.reset(new PageCacheRemoteService());
            remote_service->initialize(remote_opts);
            const auto& ns_info = remote_service->namespace_info();
            if (ns_info.num_sectors >
                std::numeric_limits<uint64_t>::max() / ns_info.sector_size) {
                throw error("remote namespace byte capacity overflows uint64_t");
            }
            const uint64_t namespace_bytes =
                ns_info.num_sectors * static_cast<uint64_t>(ns_info.sector_size);
            if (settings.remoteNsid != 0 && ns_info.nsid != settings.remoteNsid) {
                throw error(
                    "connected namespace NSID does not match --remote_nsid: connected=" +
                    std::to_string(ns_info.nsid) + " expected=" +
                    std::to_string(settings.remoteNsid));
            }
            if (page_size % ns_info.sector_size != 0) {
                throw error("page_size must be an exact multiple of remote sector_size");
            }
            if (settings.random) {
                if (settings.datasetPages >
                    std::numeric_limits<uint64_t>::max() / page_size) {
                    throw error("dataset_bytes overflows uint64_t");
                }
                const uint64_t dataset_bytes =
                    settings.datasetPages * page_size;
                if (dataset_bytes > namespace_bytes) {
                    throw error(
                        "random dataset_bytes (" +
                        std::to_string(dataset_bytes) +
                        ") exceeds remote namespace_bytes (" +
                        std::to_string(namespace_bytes) + ")");
                }
            } else if (settings.totalBytes > namespace_bytes) {
                throw error(
                    "sequential total_bytes (" +
                    std::to_string(settings.totalBytes) +
                    ") exceeds remote namespace_bytes (" +
                    std::to_string(namespace_bytes) + ")");
            }
            RemotePageCacheConfig remote_cache_config = {
                ns_info.sector_size,
                remote_opts.worker_count,
                remote_opts.max_outstanding,
                ns_info.nsid,
                1,
                ns_info.num_sectors
            };
            h_pc.reset(new page_cache_t(page_size,
                                        n_pages,
                                        settings.cudaDevice,
                                        (uint64_t)64,
                                        remote_cache_config));
            remote_service->attach_page_cache(h_pc.get());
            remote_service->start();

            const bool gpu_direct_enabled = remote_service->gpu_direct_enabled();
            if (remote_async_enabled && !gpu_direct_enabled) {
                throw error(
                    "BAM_REMOTE_ASYNC_DEPTH=1, 2, 4, 8, 16, or 32 currently supports gpu-direct only");
            }
            if (remote_async_enabled) {
                const uint64_t async_depth = remote_async_depth;
                const uint64_t bridge_capacity =
                    static_cast<uint64_t>(remote_opts.worker_count) *
                    remote_opts.max_outstanding;
                const uint64_t request_ring_capacity =
                    static_cast<uint64_t>(remote_opts.worker_count) *
                    (remote_mpsc_request_ring ?
                         remote_opts.ring_depth :
                         (remote_opts.ring_depth - 1));
                const uint64_t completion_slot_capacity =
                    static_cast<uint64_t>(remote_opts.worker_count) *
                    h_pc->pdt.remote_completion_slot_count;
                const uint64_t direct_completion_slot_capacity =
                    h_pc->pdt.remote_direct_completion_slot_count;
                const bool explicit_async_window =
                    requested_remote_async_window != 0;
                const uint64_t configured_async_window =
                    explicit_async_window ?
                        requested_remote_async_window :
                        bridge_capacity;

                if (configured_async_window < async_depth) {
                    throw error(
                        string("BAM_REMOTE_ASYNC_WINDOW must be at least async depth ") +
                        std::to_string(async_depth));
                }
                if (configured_async_window > n_pages) {
                    throw error(
                        "BAM_REMOTE_ASYNC_WINDOW exceeds the allocated page-cache entries");
                }
                if (configured_async_window > request_ring_capacity) {
                    throw error(
                        "BAM_REMOTE_ASYNC_WINDOW exceeds aggregate request-ring capacity");
                }
                if (configured_async_window > completion_slot_capacity) {
                    throw error(
                        "BAM_REMOTE_ASYNC_WINDOW exceeds aggregate completion-slot capacity");
                }
                if (configured_async_window > direct_completion_slot_capacity) {
                    throw error(
                        "BAM_REMOTE_ASYNC_WINDOW exceeds direct completion-slot capacity");
                }

                const uint64_t minimum_async_threads =
                    configured_async_window / async_depth +
                    (configured_async_window % async_depth != 0 ? 1 : 0);
                const uint64_t maximum_async_threads =
                    std::min<uint64_t>(configured_async_window,
                                       settings.numThreads);
                if (minimum_async_threads > maximum_async_threads) {
                    throw error(
                        "BAM_REMOTE_ASYNC_WINDOW requires more GPU threads than --threads");
                }

                constexpr uint64_t preferred_async_threads = 256;
                const uint64_t automatic_async_threads =
                    std::clamp<uint64_t>(preferred_async_threads,
                                         minimum_async_threads,
                                         maximum_async_threads);
                const bool explicit_async_threads =
                    requested_remote_async_threads != 0;
                const uint64_t configured_async_threads =
                    explicit_async_threads ?
                        requested_remote_async_threads :
                        automatic_async_threads;
                if (configured_async_threads < minimum_async_threads ||
                    configured_async_threads > maximum_async_threads) {
                    throw error(
                        string("BAM_REMOTE_ASYNC_THREADS must be in [") +
                        std::to_string(minimum_async_threads) + ", " +
                        std::to_string(maximum_async_threads) + "] for the configured "
                        "window, depth, and --threads");
                }

                configured_remote_async_window = configured_async_window;
                active_threads = std::min<uint64_t>(configured_async_threads,
                                                    target_ops);
                if (active_threads == 0) {
                    throw error(
                        "remote async mode has no safe active threads; "
                        "provide at least async-depth cache pages and sufficient "
                        "remote capacity");
                }
                g_size = (active_threads + b_size - 1) / b_size;

                std::cout << "remote async mode depth=" << async_depth
                          << " operation="
                          << (settings.accessType == WRITE ? "write" : "read")
                          << " completion_mode=direct_slot"
                          << " completion_drain_mode=opportunistic"
                          << " generation_source=user_tag"
                          << " submit_mode="
                          << (remote_mpsc_request_ring ?
                                  "mpsc_sequence" :
                                  (remote_warp_batch_submit ?
                                       "warp_batch" :
                                       "per_request_lock"))
                          << " requested_threads=" << settings.numThreads
                          << " effective_threads=" << active_threads
                          << " configured_async_threads="
                          << configured_async_threads
                          << " async_threads_source="
                          << (explicit_async_threads ? "BAM_REMOTE_ASYNC_THREADS" :
                                                       "clamp(preferred,min,max)")
                          << " preferred_async_threads="
                          << preferred_async_threads
                          << " minimum_async_threads=" << minimum_async_threads
                          << " maximum_async_threads=" << maximum_async_threads
                          << " contexts_per_thread_min="
                          << (configured_async_window / configured_async_threads)
                          << " contexts_per_thread_max="
                          << (configured_async_window / configured_async_threads +
                              (configured_async_window % configured_async_threads != 0 ? 1 : 0))
                          << " async_window=" << configured_async_window
                          << " configured_async_window=" << configured_async_window
                          << " async_window_source="
                          << (explicit_async_window ? "BAM_REMOTE_ASYNC_WINDOW" :
                                                      "bridge_capacity")
                          << " required_entries=" << configured_async_window
                          << " allocated_entries=" << n_pages
                          << " bridge_capacity=" << bridge_capacity
                          << " request_ring_capacity=" << request_ring_capacity
                          << " completion_slot_capacity=" << completion_slot_capacity
                          << " direct_completion_slot_capacity="
                          << direct_completion_slot_capacity
                          << " completion_slots_per_worker="
                          << h_pc->pdt.remote_completion_slot_count
                          << std::endl;
            }
            std::cout << "remote block backend enabled"
                      << " mode=" << (gpu_direct_enabled ? "gpu_direct" : "bounce")
                      << " execution_path=" << (remote_async_enabled ? "grafio_async" : "legacy_sync")
                      << " mpsc_request_ring=" << (remote_mpsc_request_ring ? 1 : 0)
                      << " warp_batch_submit=" << (remote_warp_batch_submit ? 1 : 0)
                      << " local_controllers=0"
                      << " workers=" << remote_opts.worker_count
                      << " remote_queue_depth=" << remote_opts.remote_queue_depth
                      << " remote_queue_requests=" << remote_opts.remote_queue_requests
                      << " ring_depth=" << remote_opts.ring_depth
                      << " max_outstanding=" << remote_opts.max_outstanding
                      << " submit_batch=" << remote_opts.submit_batch
                      << " completion_batch=" << remote_opts.completion_batch;
            if (!gpu_direct_enabled) {
                std::cout << " bounce_buffers=" << remote_opts.bounce_buffer_count
                          << " bounce_copy_timeout_ms=" << remote_opts.bounce_copy_timeout_ms;
            }
            std::cout
                      << " subnqn=" << configured_remote_nqn
                      << " nsid=" << ns_info.nsid
                      << " sector_size=" << ns_info.sector_size
                      << " num_sectors=" << ns_info.num_sectors
                      << " namespace_bytes=" << namespace_bytes
                      << std::endl;
            const uint64_t accessed_bytes = settings.random ?
                settings.datasetPages * page_size : settings.totalBytes;
            std::cout << "remote namespace guard"
                      << " expected_subnqn="
                      << (settings.expectedRemoteNqn == nullptr ? "unset" : settings.expectedRemoteNqn)
                      << " forbidden_subnqn="
                      << (settings.forbiddenRemoteNqn == nullptr ? "unset" : settings.forbiddenRemoteNqn)
                      << " destructive_write_allowed="
                      << (settings.allowDestructiveWrite ? 1 : 0)
                      << " operation=" << (settings.accessType == WRITE ? "write" : "read")
                      << " byte_range=[0," << accessed_bytes << ")"
                      << " lba_range=[0," << (accessed_bytes / ns_info.sector_size) << ")"
                      << std::endl;
        } else
#else
        if (settings.remoteTrid != nullptr) {
            throw error("This benchmark binary was built without BAM_ENABLE_NVMF_REMOTE");
        }
#endif
        {
            ctrls.resize(settings.n_ctrls);
            for (size_t i = 0; i < settings.n_ctrls; i++) {
                ctrls[i] = new Controller(
                    settings.ssdtype == 0 ? sam_ctrls_paths[i] : intel_ctrls_paths[i],
                    settings.nvmNamespace,
                    settings.cudaDevice,
                    settings.queueDepth,
                    settings.numQueues);
            }
            h_pc.reset(new page_cache_t(page_size,
                                        n_pages,
                                        settings.cudaDevice,
                                        ctrls[0][0],
                                        (uint64_t)64,
                                        ctrls,
                                        remote_worker_count));
        }
        std::cout << "finished creating cache\n";

        //QueuePair* d_qp;
        page_cache_d_t* d_pc = (page_cache_d_t*) (h_pc->d_pc_ptr);
        #define TYPE uint64_t
        uint64_t dataset_pages = settings.datasetPages;
        //uint64_t t_size = dataset_pages * sizeof(TYPE);

        // range_t<uint64_t> h_range((uint64_t)0, (uint64_t)n_elems, (uint64_t)0, (uint64_t)(t_size/page_size), (uint64_t)0, (uint64_t)page_size, &h_pc, settings.cudaDevice);
        // range_t<uint64_t>* d_range = (range_t<uint64_t>*) h_range.d_range_ptr;

        // std::vector<range_t<uint64_t>*> vr(1);
        // vr[0] = & h_range;
        // //(const uint64_t num_elems, const uint64_t disk_start_offset, const std::vector<range_t<T>*>& ranges, Settings& settings)
        // array_t<uint64_t> a(n_elems, 0, vr, settings.cudaDevice);


        //std::cout << "finished creating range\n";




        unsigned long long* d_req_count;
        cuda_err_chk(cudaMalloc(&d_req_count, sizeof(unsigned long long)));
        cuda_err_chk(cudaMemset(d_req_count, 0, sizeof(unsigned long long)));
        unsigned long long* d_submitted_count = nullptr;
        unsigned long long* d_async_pending_time_ns = nullptr;
        unsigned long long* d_async_observation_time_ns = nullptr;
        unsigned long long* d_async_ready_while_pending_issues = nullptr;
        if (remote_async_enabled) {
            cuda_err_chk(cudaMalloc(&d_submitted_count, sizeof(unsigned long long)));
            cuda_err_chk(cudaMemset(d_submitted_count, 0, sizeof(unsigned long long)));
            cuda_err_chk(cudaMalloc(&d_async_pending_time_ns, sizeof(unsigned long long)));
            cuda_err_chk(cudaMalloc(&d_async_observation_time_ns, sizeof(unsigned long long)));
            cuda_err_chk(cudaMalloc(&d_async_ready_while_pending_issues, sizeof(unsigned long long)));
            cuda_err_chk(cudaMemset(d_async_pending_time_ns, 0, sizeof(unsigned long long)));
            cuda_err_chk(cudaMemset(d_async_observation_time_ns, 0, sizeof(unsigned long long)));
            cuda_err_chk(cudaMemset(d_async_ready_while_pending_issues, 0, sizeof(unsigned long long)));
        }
        uint64_t* d_latency_ns = nullptr;
        if (settings.remoteTrid != nullptr) {
            cuda_err_chk(cudaMalloc(&d_latency_ns, target_ops * sizeof(uint64_t)));
            cuda_err_chk(cudaMemset(d_latency_ns, 0, target_ops * sizeof(uint64_t)));
        }

        char st[15];
        cuda_err_chk(cudaDeviceGetPCIBusId(st, 15, settings.cudaDevice));
        std::cout << st << std::endl;
        uint64_t* assignment;
        uint64_t* d_assignment = nullptr;
        if (settings.random) {
            if (dataset_pages > std::numeric_limits<size_t>::max() / sizeof(uint64_t)) {
                throw error("dataset_pages is too large for the random permutation");
            }
            std::vector<uint64_t> permutation(static_cast<size_t>(dataset_pages));
            std::iota(permutation.begin(), permutation.end(), uint64_t{0});
            std::mt19937_64 generator(settings.randomSeed);
            std::shuffle(permutation.begin(), permutation.end(), generator);
            assignment = (uint64_t*) malloc(target_ops*sizeof(uint64_t));
            if (assignment == nullptr) {
                throw error("failed to allocate random request assignments");
            }
            std::copy_n(permutation.begin(), static_cast<size_t>(target_ops), assignment);
            std::cout << "random assignment"
                      << " algorithm=mt19937_64_fisher_yates"
                      << " seed=" << settings.randomSeed
                      << " dataset_pages=" << dataset_pages
                      << " target_ops=" << target_ops
                      << " unique=1" << std::endl;


            cuda_err_chk(cudaMalloc(&d_assignment, target_ops*sizeof(uint64_t)));
            cuda_err_chk(cudaMemcpy(d_assignment, assignment, target_ops*sizeof(uint64_t), cudaMemcpyHostToDevice));
        }
#ifdef BAM_ENABLE_NVMF_REMOTE
        if (remote_service) {
            remote_service->snapshot_counts(&worker_submitted_before, &worker_completed_before);
            remote_debug_before = h_pc->snapshot_remote_debug_counters();
            bridge_debug_before = remote_service->snapshot_bridge_debug_counters();
        }
#endif
        Event before;

        uint8_t* access_assignment;
        uint8_t* d_access_assignment = NULL;
        if (settings.accessType == 2) {
            access_assignment = (uint8_t*) malloc(target_ops*sizeof(uint8_t));
            if (access_assignment == nullptr) {
                throw error("failed to allocate mixed-access assignments");
            }
            for (uint64_t i = 0; i < target_ops; i++)
                access_assignment[i] = (((rand() % 100) + 1) <= settings.ratio) ? NVM_IO_READ : NVM_IO_WRITE;

            cuda_err_chk(cudaMalloc(&d_access_assignment, target_ops*sizeof(uint8_t)));
            cuda_err_chk(cudaMemcpy(d_access_assignment, access_assignment, target_ops*sizeof(uint8_t), cudaMemcpyHostToDevice));
        }
        std::cout << "workload active_threads=" << active_threads
                  << " target_ops=" << target_ops
                  << " target_bytes=" << (target_ops * page_size)
                  << " page_size=" << page_size << std::endl;
        std::cout << "atlaunch kernel\n";
#ifdef BAM_ENABLE_NVMF_REMOTE
        if (remote_service) {
            const uint8_t remote_async_opcode =
                settings.accessType == WRITE ?
                    BAM_NVMF_OP_WRITE :
                    BAM_NVMF_OP_READ;
            if (remote_async_depth == 1) {
                gpu_direct_async_kernel<1><<<g_size, b_size>>>(
                    d_pc,
                    page_size,
                    active_threads,
                    configured_remote_async_window,
                    target_ops,
                    settings.random ? d_assignment : nullptr,
                    remote_async_opcode,
                    remote_warp_batch_submit,
                    d_submitted_count,
                    d_req_count,
                    d_async_pending_time_ns,
                    d_async_observation_time_ns,
                    d_async_ready_while_pending_issues,
                    d_latency_ns);
            } else if (remote_async_depth == 2) {
                gpu_direct_async_kernel<2><<<g_size, b_size>>>(
                    d_pc,
                    page_size,
                    active_threads,
                    configured_remote_async_window,
                    target_ops,
                    settings.random ? d_assignment : nullptr,
                    remote_async_opcode,
                    remote_warp_batch_submit,
                    d_submitted_count,
                    d_req_count,
                    d_async_pending_time_ns,
                    d_async_observation_time_ns,
                    d_async_ready_while_pending_issues,
                    d_latency_ns);
            } else if (remote_async_depth == 4) {
                gpu_direct_async_kernel<4><<<g_size, b_size>>>(
                    d_pc,
                    page_size,
                    active_threads,
                    configured_remote_async_window,
                    target_ops,
                    settings.random ? d_assignment : nullptr,
                    remote_async_opcode,
                    remote_warp_batch_submit,
                    d_submitted_count,
                    d_req_count,
                    d_async_pending_time_ns,
                    d_async_observation_time_ns,
                    d_async_ready_while_pending_issues,
                    d_latency_ns);
            } else if (remote_async_depth == 8) {
                gpu_direct_async_kernel<8><<<g_size, b_size>>>(
                    d_pc,
                    page_size,
                    active_threads,
                    configured_remote_async_window,
                    target_ops,
                    settings.random ? d_assignment : nullptr,
                    remote_async_opcode,
                    remote_warp_batch_submit,
                    d_submitted_count,
                    d_req_count,
                    d_async_pending_time_ns,
                    d_async_observation_time_ns,
                    d_async_ready_while_pending_issues,
                    d_latency_ns);
            } else if (remote_async_depth == 16) {
                gpu_direct_async_kernel<16><<<g_size, b_size>>>(
                    d_pc,
                    page_size,
                    active_threads,
                    configured_remote_async_window,
                    target_ops,
                    settings.random ? d_assignment : nullptr,
                    remote_async_opcode,
                    remote_warp_batch_submit,
                    d_submitted_count,
                    d_req_count,
                    d_async_pending_time_ns,
                    d_async_observation_time_ns,
                    d_async_ready_while_pending_issues,
                    d_latency_ns);
            } else if (remote_async_depth == 32) {
                gpu_direct_async_kernel<32><<<g_size, b_size>>>(
                    d_pc,
                    page_size,
                    active_threads,
                    configured_remote_async_window,
                    target_ops,
                    settings.random ? d_assignment : nullptr,
                    remote_async_opcode,
                    remote_warp_batch_submit,
                    d_submitted_count,
                    d_req_count,
                    d_async_pending_time_ns,
                    d_async_observation_time_ns,
                    d_async_ready_while_pending_issues,
                    d_latency_ns);
            } else if (settings.random) {
                random_remote_access_kernel<<<g_size, b_size>>>(
                    d_pc,
                    page_size,
                    active_threads,
                    target_ops,
                    d_req_count,
                    d_latency_ns,
                    d_assignment,
                    settings.accessType,
                    d_access_assignment);
            } else {
                sequential_remote_access_kernel<<<g_size, b_size>>>(
                    d_pc,
                    page_size,
                    active_threads,
                    target_ops,
                    d_req_count,
                    d_latency_ns,
                    settings.accessType,
                    d_access_assignment);
            }
        } else
#endif
        {
            if (settings.random) {
                random_local_access_kernel<<<g_size, b_size>>>(
                    h_pc->pdt.d_ctrls,
                    d_pc,
                    page_size,
                    active_threads,
                    target_ops,
                    d_req_count,
                    settings.n_ctrls,
                    d_assignment,
                    settings.accessType,
                    d_access_assignment);
            } else {
                sequential_local_access_kernel<<<g_size, b_size>>>(
                    h_pc->pdt.d_ctrls,
                    d_pc,
                    page_size,
                    active_threads,
                    target_ops,
                    d_req_count,
                    settings.n_ctrls,
                    settings.accessType,
                    d_access_assignment);
            }
        }
        Event after;

        //print_cache_kernel<<<1,1>>>(d_pc);
        //new_kernel<<<1,1>>>();
        //uint8_t* ret_array = (uint8_t*) malloc(n_pages*page_size);

        //cuda_err_chk(cudaMemcpy(ret_array, h_pc.base_addr,page_size*n_pages, cudaMemcpyDeviceToHost));
        cudaError_t kernel_status;
#ifdef BAM_ENABLE_NVMF_REMOTE
        int observed_remote_error = 0;
#endif
        for (;;) {
            kernel_status = cudaEventQuery(after.event);
            if (kernel_status != cudaErrorNotReady) {
                break;
            }
#ifdef BAM_ENABLE_NVMF_REMOTE
            if (remote_service) {
                observed_remote_error = remote_service->service_error();
                if (observed_remote_error != 0) {
                    remote_service->request_abort(observed_remote_error);
                }
            }
#endif
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

#ifdef BAM_ENABLE_NVMF_REMOTE
        if (remote_service && observed_remote_error == 0) {
            observed_remote_error = remote_service->service_error();
        }
        if (remote_service && observed_remote_error != 0) {
            remote_service->request_abort(observed_remote_error);
            remote_service->stop();
            throw error(string("Remote block bridge service failed: ") +
                        std::to_string(observed_remote_error));
        }
#endif
        if (kernel_status != cudaSuccess) {
#ifdef BAM_ENABLE_NVMF_REMOTE
            if (remote_service) {
                remote_service->request_abort(-EIO);
                remote_service->stop();
                observed_remote_error = remote_service->service_error();
                if (observed_remote_error != 0) {
                    throw error(string("Remote block bridge service failed: ") +
                                std::to_string(observed_remote_error));
                }
            }
#endif
            throw error(string("Block benchmark kernel failed: ") +
                        cudaGetErrorString(kernel_status));
        }
        if (input_f != nullptr) {
            cuda_err_chk(cudaMemcpy(map_in, h_pc->pdt.base_addr,  std::min((uint64_t)sb_in.st_size, total_cache_size), cudaMemcpyDeviceToHost));
            munmap(map_in, sb_in.st_size);
        }

        unsigned long long completed_ios = 0;
        cuda_err_chk(cudaMemcpy(&completed_ios, d_req_count,
                                sizeof(completed_ios), cudaMemcpyDeviceToHost));
        unsigned long long submitted_ios = 0;
        if (remote_async_enabled) {
            cuda_err_chk(cudaMemcpy(&submitted_ios, d_submitted_count,
                                    sizeof(submitted_ios), cudaMemcpyDeviceToHost));
            std::cout << "remote async GPU counts"
                      << " target=" << target_ops
                      << " submitted=" << submitted_ios
                      << " completed=" << completed_ios
                      << std::endl;
            if (submitted_ios != target_ops) {
                throw error(string("submitted I/O count mismatch: expected ") +
                            std::to_string(target_ops) + " but submitted " +
                            std::to_string(submitted_ios));
            }
            unsigned long long pending_time_ns = 0;
            unsigned long long observation_time_ns = 0;
            unsigned long long ready_while_pending_issues = 0;
            cuda_err_chk(cudaMemcpy(&pending_time_ns, d_async_pending_time_ns,
                                    sizeof(pending_time_ns), cudaMemcpyDeviceToHost));
            cuda_err_chk(cudaMemcpy(&observation_time_ns, d_async_observation_time_ns,
                                    sizeof(observation_time_ns), cudaMemcpyDeviceToHost));
            cuda_err_chk(cudaMemcpy(&ready_while_pending_issues,
                                    d_async_ready_while_pending_issues,
                                    sizeof(ready_while_pending_issues), cudaMemcpyDeviceToHost));
            const double average_outstanding = observation_time_ns == 0 ? 0.0 :
                static_cast<double>(pending_time_ns) /
                    static_cast<double>(observation_time_ns) * active_threads;
            const double ready_while_pending_fraction = submitted_ios == 0 ? 0.0 :
                static_cast<double>(ready_while_pending_issues) /
                    static_cast<double>(submitted_ios);
            std::cout << std::setprecision(12) << "remote async overlap"
                      << " average_outstanding=" << average_outstanding
                      << " average_outstanding_timer=globaltimer_thread_weighted"
                      << " ready_while_pending_issues=" << ready_while_pending_issues
                      << " ready_while_pending_fraction=" << ready_while_pending_fraction
                      << " configured_window=" << configured_remote_async_window
                      << std::endl;
        }
        if (completed_ios != target_ops) {
            throw error(string("completed I/O count mismatch: expected ") +
                        std::to_string(target_ops) + " but completed " +
                        std::to_string(completed_ios));
        }

        std::vector<uint64_t> latency_samples_ns;
        if (d_latency_ns != nullptr) {
            latency_samples_ns.resize(static_cast<size_t>(target_ops));
            cuda_err_chk(cudaMemcpy(latency_samples_ns.data(), d_latency_ns,
                                    target_ops * sizeof(uint64_t),
                                    cudaMemcpyDeviceToHost));
            const auto missing_sample = std::find(latency_samples_ns.begin(),
                                                  latency_samples_ns.end(),
                                                  uint64_t{0});
            if (missing_sample != latency_samples_ns.end()) {
                throw error("latency sample is zero or missing");
            }
            if (settings.latencyOutput != nullptr) {
                std::ofstream latency_file(settings.latencyOutput,
                                           std::ios::out | std::ios::trunc);
                if (!latency_file) {
                    throw error(string("failed to open latency_output: ") +
                                settings.latencyOutput);
                }
                latency_file << "latency_ns\n";
                for (const uint64_t sample : latency_samples_ns) {
                    latency_file << sample << '\n';
                }
                if (!latency_file) {
                    throw error(string("failed to write latency_output: ") +
                                settings.latencyOutput);
                }
            }
            long double latency_sum_ns = 0.0L;
            for (const uint64_t sample : latency_samples_ns) {
                latency_sum_ns += static_cast<long double>(sample);
            }
            std::sort(latency_samples_ns.begin(), latency_samples_ns.end());
            const auto nearest_rank = [&latency_samples_ns](uint64_t percentile) {
                const uint64_t count = latency_samples_ns.size();
                uint64_t rank = (percentile * count + 99) / 100;
                rank = std::max<uint64_t>(rank, 1);
                return latency_samples_ns[static_cast<size_t>(rank - 1)];
            };
            const double average_us = static_cast<double>(
                latency_sum_ns / static_cast<long double>(target_ops) / 1000.0L);
            std::cout << std::setprecision(12) << "request latency"
                      << " timer=globaltimer_ns"
                      << " samples=" << target_ops
                      << " average_us=" << average_us
                      << " p50_us=" << (nearest_rank(50) / 1000.0)
                      << " p95_us=" << (nearest_rank(95) / 1000.0)
                      << " p99_us=" << (nearest_rank(99) / 1000.0)
                      << " max_us=" << (latency_samples_ns.back() / 1000.0)
                      << " output="
                      << (settings.latencyOutput == nullptr ? "unset" : settings.latencyOutput)
                      << std::endl;
        }

        double elapsed = after - before;
        uint64_t physical_completed_ios = completed_ios;
        h_pc->print_reset_stats();
#ifdef BAM_ENABLE_NVMF_REMOTE
        if (remote_service) {
            uint32_t active_workers = 0;
            uint64_t cpu_submitted_delta = 0;
            uint64_t cpu_completed_delta = 0;
            uint64_t slot_alloc_eagain_delta;
            uint64_t bounce_buffer_eagain_delta;
            uint64_t transport_submit_eagain_delta;
            uint64_t completion_ring_full_delta;
            uint64_t submit_batch_delta;
            uint64_t submit_batch_request_delta;

            const auto counter_deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(1);
            do {
                remote_service->snapshot_counts(&worker_submitted_after,
                                                &worker_completed_after);
                cpu_submitted_delta = 0;
                cpu_completed_delta = 0;
                for (size_t worker = 0; worker < worker_submitted_after.size(); ++worker) {
                    cpu_submitted_delta +=
                        worker_submitted_after[worker] - worker_submitted_before[worker];
                    cpu_completed_delta +=
                        worker_completed_after[worker] - worker_completed_before[worker];
                }
                if (cpu_submitted_delta == target_ops &&
                    cpu_completed_delta == target_ops) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            } while (std::chrono::steady_clock::now() < counter_deadline);
            remote_debug_after = h_pc->snapshot_remote_debug_counters();
            bridge_debug_after = remote_service->snapshot_bridge_debug_counters();

            for (size_t worker = 0; worker < worker_submitted_after.size(); ++worker) {
                uint64_t submitted_delta = worker_submitted_after[worker] - worker_submitted_before[worker];
                uint64_t completed_delta = worker_completed_after[worker] - worker_completed_before[worker];
                if (submitted_delta != 0 || completed_delta != 0) {
                    active_workers++;
                }
            }

            const uint64_t gpu_issue_delta =
                remote_debug_after.issue_count - remote_debug_before.issue_count;
            submit_batch_delta =
                remote_debug_after.submit_batch_count -
                remote_debug_before.submit_batch_count;
            submit_batch_request_delta =
                remote_debug_after.submit_batch_request_count -
                remote_debug_before.submit_batch_request_count;
            std::cout << "remote I/O counts"
                      << " target=" << target_ops
                      << " gpu_submitted=" << gpu_issue_delta
                      << " gpu_completed=" << completed_ios
                      << " cpu_submitted=" << cpu_submitted_delta
                      << " cpu_completed=" << cpu_completed_delta
                      << std::endl;
            if (gpu_issue_delta != target_ops ||
                cpu_submitted_delta != target_ops ||
                cpu_completed_delta != target_ops ||
                (remote_async_enabled && gpu_issue_delta != submitted_ios)) {
                throw error(
                    "remote count mismatch: GPU and CPU/SPDK business I/O "
                    "counts must all equal target_ops");
            }
            physical_completed_ios = cpu_completed_delta;
            if (remote_async_enabled && !remote_mpsc_request_ring &&
                remote_warp_batch_submit &&
                (submit_batch_delta == 0 ||
                 submit_batch_request_delta != target_ops)) {
                throw error(
                    "remote warp-batch count mismatch: committed batch requests "
                    "must equal target_ops");
            }
            std::cout << "remote active_workers=" << active_workers
                      << "/" << remote_service->worker_count() << std::endl;
            std::cout << "remote debug issue_delta="
                      << (remote_debug_after.issue_count - remote_debug_before.issue_count)
                      << " try_finish_pending_delta="
                      << (remote_debug_after.try_finish_pending_count - remote_debug_before.try_finish_pending_count)
                      << " retry_eagain_delta="
                      << (remote_debug_after.retry_eagain_count - remote_debug_before.retry_eagain_count)
                      << " submit_lock_eagain_delta="
                      << (remote_debug_after.submit_lock_eagain_count - remote_debug_before.submit_lock_eagain_count)
                      << " submit_batch_delta=" << submit_batch_delta
                      << " submit_batch_request_delta="
                      << submit_batch_request_delta
                      << " submit_batch_avg="
                      << (submit_batch_delta != 0 ?
                              static_cast<double>(submit_batch_request_delta) /
                                  static_cast<double>(submit_batch_delta) :
                              0.0)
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
                std::cout << "remote bridge_debug slot_alloc_eagain_delta="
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
        const uint64_t physical_completed_bytes = physical_completed_ios * page_size;
        const double elapsed_seconds = elapsed / 1000000.0;
        const double physical_iops =
            static_cast<double>(physical_completed_ios) / elapsed_seconds;
        const double physical_bandwidth =
            static_cast<double>(physical_completed_bytes) / elapsed_seconds /
            static_cast<double>(1024ULL * 1024ULL * 1024ULL);
        std::cout << std::dec << "Elapsed Time: " << elapsed
                  << "\tExpected Ops: " << target_ops
                  << "\tCompleted Ops: " << physical_completed_ios
                  << "\tData Size (bytes): " << physical_completed_bytes << std::endl;
        std::cout << std::dec << "Ops/sec: " << physical_iops
                  << "\tEffective Bandwidth(GiB/s): " << physical_bandwidth << std::endl;
        std::cout << std::setprecision(12) << "physical metrics"
                  << " metric_scope=end_to_end_logical"
                  << " elapsed_seconds=" << elapsed_seconds
                  << " completed_ios=" << physical_completed_ios
                  << " completed_bytes=" << physical_completed_bytes
                  << " iops=" << physical_iops
                  << " bandwidth_gib_s=" << physical_bandwidth
                  << std::endl;
        //std::cout << std::dec << ctrls[0]->ns.lba_data_size << std::endl;

        //std::ofstream ofile("../data", std::ios::binary | std::ios::trunc);
        //ofile.write((char*)ret_array, data);
        //ofile.close();

        for (size_t i = 0; i < ctrls.size(); i++)
            delete ctrls[i];
#ifdef BAM_ENABLE_NVMF_REMOTE
        if (remote_service) {
            remote_service->stop();
            if (remote_service->service_error() != 0) {
                throw error(string("Remote block bridge service failed: ") +
                            std::to_string(remote_service->service_error()));
            }
        }
#endif
        //hexdump(ret_array, n_pages*page_size);
/*
        cudaFree(d_qp);
        cudaFree(d_pc);
        cudaFree(d_req_count);
        free(ret_array);
*/

        //std::cout << "END\n";

        //std::cout << RAND_MAX << std::endl;

    }
    catch (const error& e) {
        fprintf(stderr, "Unexpected error: %s\n", e.what());
        return 1;
    }



}
