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
#include <memory>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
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
#ifdef BAM_ENABLE_NVMF_REMOTE
#include <page_cache_remote_service.h>
#include <page_cache_remote_backend.h>
#endif
#include <util.h>
#include <iostream>
#include <fstream>
#include <limits>
#include <random>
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



//uint32_t n_ctrls = 1;
const char* const sam_ctrls_paths[] = {"/dev/libnvm0", "/dev/libnvm1", "/dev/libnvm4", "/dev/libnvm9", "/dev/libnvm2", "/dev/libnvm3", "/dev/libnvm5", "/dev/libnvm6", "/dev/libnvm7", "/dev/libnvm8"};
const char* const intel_ctrls_paths[] = {"/dev/libnvm0", "/dev/libnvm1", "/dev/libnvm2", "/dev/libnvm3", "/dev/libnvm4", "/dev/libnvm5", "/dev/libnvm6", "/dev/libnvm7", "/dev/libnvm8", "/dev/libnvm9"};

#ifdef BAM_ENABLE_NVMF_REMOTE
static PageCacheRemoteServiceOpts
make_remote_service_opts(const Settings& settings,
                         const uint32_t remote_worker_count,
                         const uint32_t page_size)
{
    PageCacheRemoteServiceOpts opts = {};

    opts.name = "nvm_array_bench_remote";
    opts.trid = settings.remoteTrid;
    opts.requested_nsid = settings.remoteNsid;
    opts.cuda_device = settings.cudaDevice;
    opts.shm_id = settings.spdkShmId;
    opts.mem_size_mb = static_cast<int>(settings.spdkMemSizeMb);
    opts.hugepage_single_segments = settings.spdkHugepageSingleSegments;
    opts.worker_count = remote_worker_count;
    opts.bridge_queue_depth = static_cast<uint32_t>(settings.queueDepth);
    opts.max_outstanding = static_cast<uint32_t>(settings.maxOutstanding);
    opts.ring_depth = static_cast<uint32_t>(settings.ringDepth);
    opts.submit_batch = static_cast<uint32_t>(settings.submitBatch);
    opts.completion_batch = static_cast<uint32_t>(settings.completionBatch);
    opts.bounce_buffer_count = static_cast<uint32_t>(settings.bounceBuffers);
    opts.page_size = page_size;
    opts.enable_gpu_direct = env_flag_enabled("BAM_REMOTE_GPU_DIRECT");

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


__global__
void sequential_access_kernel(array_d_t<uint64_t>* dr,
                              uint64_t n_threads,
                              uint64_t n_elems,
                              unsigned long long* checksums,
                              uint64_t total_ops) {

    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_threads) {
        unsigned long long local_checksum = 0;
        for (uint64_t op = tid; op < total_ops; op += n_threads) {
            const uint64_t index = op % n_elems;
            local_checksum += (*dr)[index];
        }
        checksums[tid] = local_checksum;
    }

}

__global__
void random_access_kernel(array_d_t<uint64_t>* dr,
                          uint64_t n_threads,
                          unsigned long long* checksums,
                          const uint64_t* assignment,
                          uint64_t total_ops) {

    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_threads) {
        unsigned long long local_checksum = 0;
        for (uint64_t op = tid; op < total_ops; op += n_threads) {
            local_checksum += (*dr)[assignment[op]];
        }
        checksums[tid] = local_checksum;
    }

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
        //Controller ctrl(settings.controllerPath, settings.nvmNamespace, settings.cudaDevice);
        
        cuda_err_chk(cudaSetDevice(settings.cudaDevice));
        const bool remote_debug_verbose = env_flag_enabled("BAM_REMOTE_DEBUG_VERBOSE");
        std::vector<Controller*> ctrls(settings.n_ctrls);
        uint32_t remote_worker_count = settings.remoteWorkerCount;
        for (size_t i = 0 ; i < settings.n_ctrls; i++)
            ctrls[i] = new Controller(settings.ssdtype == 0 ? sam_ctrls_paths[i] : intel_ctrls_paths[i], settings.nvmNamespace, settings.cudaDevice, settings.queueDepth, settings.numQueues);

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
        uint64_t n_threads = settings.numThreads;


        uint64_t page_size = settings.pageSize;
        uint64_t n_pages = settings.cacheBytes / page_size;

        page_cache_t h_pc(page_size,
                          n_pages,
                          settings.cudaDevice,
                          ctrls[0][0],
                          (uint64_t)64,
                          ctrls,
                          remote_worker_count);
        std::cout << "finished creating cache\n";

        //QueuePair* d_qp;
        page_cache_t* d_pc = (page_cache_t*) (h_pc.d_pc_ptr);
        #define TYPE uint64_t
        uint64_t n_elems = settings.datasetBytes / sizeof(TYPE);
        uint64_t t_size = settings.datasetBytes;

        range_t<uint64_t> h_range((uint64_t)0, (uint64_t)n_elems, (uint64_t)0, (uint64_t)(t_size/page_size), (uint64_t)0, (uint64_t)page_size, &h_pc, settings.cudaDevice);
        range_t<uint64_t>* d_range = (range_t<uint64_t>*) h_range.d_range_ptr;

        std::vector<range_t<uint64_t>*> vr(1);
        vr[0] = & h_range;
        //(const uint64_t num_elems, const uint64_t disk_start_offset, const std::vector<range_t<T>*>& ranges, Settings& settings)
        array_t<uint64_t> a(n_elems, 0, vr, settings.cudaDevice);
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

#ifdef BAM_ENABLE_NVMF_REMOTE
        if (settings.remoteTrid != nullptr) {
            PageCacheRemoteServiceOpts remote_opts =
                make_remote_service_opts(settings, remote_worker_count, static_cast<uint32_t>(page_size));

            remote_service.reset(new PageCacheRemoteService());
            remote_service->initialize(remote_opts);
            remote_service->attach_page_cache(&h_pc);
            sync_range_cache_view(&h_range, &a);
            remote_service->start();

            const auto& ns_info = remote_service->namespace_info();
            std::cout << "remote array backend enabled"
                      << " mode=" << (remote_service->gpu_direct_enabled() ? "gpu_direct" : "bounce")
                      << " workers=" << remote_opts.worker_count
                      << " nsid=" << ns_info.nsid
                      << " sector_size=" << ns_info.sector_size
                      << " num_sectors=" << ns_info.num_sectors
                      << std::endl;
        }
#else
        if (settings.remoteTrid != nullptr) {
            throw error("This benchmark binary was built without BAM_ENABLE_NVMF_REMOTE");
        }
#endif


        std::cout << "finished creating range\n";

        const uint64_t total_ops = settings.totalOps;
        if (total_ops > std::numeric_limits<uint64_t>::max() / sizeof(uint64_t)) {
            throw error("logical data size exceeds uint64_t");
        }

        if (n_threads > std::numeric_limits<size_t>::max() / sizeof(unsigned long long)) {
            throw error("checksum allocation is too large");
        }
        const size_t checksum_bytes = static_cast<size_t>(n_threads) * sizeof(unsigned long long);
        unsigned long long* d_checksums;
        cuda_err_chk(cudaMalloc(&d_checksums, checksum_bytes));
        cuda_err_chk(cudaMemset(d_checksums, 0, checksum_bytes));
        std::cout << "atlaunch kernel\n";
        char st[15];
        cuda_err_chk(cudaDeviceGetPCIBusId(st, 15, settings.cudaDevice));
        std::cout << st << std::endl;
        uint64_t* d_assignment = nullptr;
        if (settings.random) {
            if (total_ops > std::numeric_limits<size_t>::max() / sizeof(uint64_t)) {
                throw error("random assignment allocation is too large");
            }
            std::vector<uint64_t> assignment(total_ops);
            std::mt19937_64 random_engine(0);
            std::uniform_int_distribution<uint64_t> element_distribution(0, n_elems - 1);
            for (uint64_t i = 0; i < total_ops; i++) {
                assignment[i] = element_distribution(random_engine);
            }

            const size_t assignment_bytes = static_cast<size_t>(total_ops) * sizeof(uint64_t);
            cuda_err_chk(cudaMalloc(&d_assignment, assignment_bytes));
            cuda_err_chk(cudaMemcpy(d_assignment,
                                    assignment.data(),
                                    assignment_bytes,
                                    cudaMemcpyHostToDevice));
        }
#ifdef BAM_ENABLE_NVMF_REMOTE
        if (remote_service) {
            remote_service->snapshot_counts(&worker_submitted_before, &worker_completed_before);
            remote_debug_before = h_pc.snapshot_remote_debug_counters();
            bridge_debug_before = remote_service->snapshot_bridge_debug_counters();
        }
#endif
        Event before;
        if (settings.random)
            random_access_kernel<<<g_size, b_size>>>(a.d_array_ptr, n_threads, d_checksums, d_assignment, total_ops);
        else
            sequential_access_kernel<<<g_size, b_size>>>(a.d_array_ptr, n_threads, n_elems, d_checksums, total_ops);
        Event after;
        //new_kernel<<<1,1>>>();
        //uint8_t* ret_array = (uint8_t*) malloc(n_pages*page_size);

        //cuda_err_chk(cudaMemcpy(ret_array, h_pc.base_addr,page_size*n_pages, cudaMemcpyDeviceToHost));
        cuda_err_chk(cudaDeviceSynchronize());


        double elapsed = after - before;
        uint64_t ios = total_ops;
        uint64_t data = ios*sizeof(uint64_t);
        double elapsed_seconds = elapsed / 1000000.0;
        double iops = static_cast<double>(ios) / elapsed_seconds;
        double bandwidth = static_cast<double>(data) / elapsed_seconds /
                           (1024ULL * 1024ULL * 1024ULL);
        a.print_reset_stats();
        std::cout << std::dec << "Elapsed Time: " << elapsed << "\tNumber of Read Ops: "<< ios << "\tData Size (bytes): " << data << std::endl;
        std::cout << std::dec << "Read Ops/sec: " << iops << "\tEffective Bandwidth(GiB/s): " << bandwidth << std::endl;
        std::cout << "Array Logical Metrics:" << std::endl
                  << "  Element Read Ops: " << ios << std::endl
                  << "  Logical Data Size (bytes): " << data << std::endl
                  << "  Element Read Ops/sec: " << iops << std::endl
                  << "  Logical Bandwidth(GiB/s): " << bandwidth << std::endl;
#ifdef BAM_ENABLE_NVMF_REMOTE
        if (remote_service) {
            uint32_t active_workers = 0;
            uint64_t slot_alloc_eagain_delta;
            uint64_t bounce_buffer_eagain_delta;
            uint64_t transport_submit_eagain_delta;
            uint64_t completion_ring_full_delta;

            remote_service->snapshot_counts(&worker_submitted_after, &worker_completed_after);
            remote_debug_after = h_pc.snapshot_remote_debug_counters();
            bridge_debug_after = remote_service->snapshot_bridge_debug_counters();

            const uint64_t remote_page_reads_submitted =
                remote_debug_after.issue_count - remote_debug_before.issue_count;
            uint64_t submitted_data_delta = 0;
            uint64_t completed_data_delta = 0;

            if (worker_submitted_after.size() != worker_submitted_before.size() ||
                worker_completed_after.size() != worker_completed_before.size() ||
                worker_submitted_after.size() != worker_completed_after.size()) {
                throw error("remote worker counter vector size mismatch");
            }
            for (size_t worker = 0; worker < worker_submitted_after.size(); ++worker) {
                uint64_t submitted_delta = worker_submitted_after[worker] - worker_submitted_before[worker];
                uint64_t completed_delta = worker_completed_after[worker] - worker_completed_before[worker];
                submitted_data_delta += submitted_delta;
                completed_data_delta += completed_delta;
                if (submitted_delta != 0 || completed_delta != 0) {
                    active_workers++;
                }
            }

            if (completed_data_delta >
                std::numeric_limits<uint64_t>::max() / page_size) {
                throw error("remote payload byte count exceeds uint64_t");
            }
            const uint64_t remote_payload_bytes = completed_data_delta * page_size;
            const double remote_page_read_completion_rate =
                static_cast<double>(completed_data_delta) / elapsed_seconds;
            const double remote_submit_rate =
                static_cast<double>(submitted_data_delta) / elapsed_seconds;
            const double remote_bandwidth =
                static_cast<double>(remote_payload_bytes) / elapsed_seconds /
                (1024ULL * 1024ULL * 1024ULL);
            const bool remote_iteration_complete =
                submitted_data_delta == completed_data_delta;
            const double cache_miss_ratio =
                ios != 0 ? static_cast<double>(remote_page_reads_submitted) /
                               static_cast<double>(ios) : 0.0;
            const double read_amplification =
                data != 0 ? static_cast<double>(remote_payload_bytes) /
                                static_cast<double>(data) : 0.0;

            std::cout << "remote active_workers=" << active_workers
                      << "/" << remote_service->worker_count() << std::endl;
            std::cout << "Array Remote Metrics:" << std::endl
                      << "  Remote Page Reads Submitted: " << remote_page_reads_submitted << std::endl
                      << "  Remote Transport Reads Submitted: " << submitted_data_delta << std::endl
                      << "  Remote Page Reads Completed: " << completed_data_delta << std::endl
                      << "  Remote Payload Bytes: " << remote_payload_bytes << std::endl
                      << "  Remote Page Read Completion Rate (ops/s): "
                      << remote_page_read_completion_rate << std::endl
                      << "  Submit Rate (ops/s): " << remote_submit_rate << std::endl
                      << "  Remote Bandwidth(GiB/s): " << remote_bandwidth << std::endl
                      << "  Remote Completion Status: "
                      << (remote_iteration_complete ? "COMPLETE" : "INCOMPLETE") << std::endl
                      << "  Cache Miss Ratio: " << cache_miss_ratio << std::endl
                      << "  Read Amplification: " << read_amplification << std::endl;
            if (!remote_iteration_complete) {
                std::cerr << "WARNING: remote array iteration is incomplete: "
                          << "transport submitted=" << submitted_data_delta
                          << " completed=" << completed_data_delta << std::endl;
            }
            std::cout << "remote debug issue_delta="
                      << remote_page_reads_submitted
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

        if (d_assignment != nullptr) {
            cuda_err_chk(cudaFree(d_assignment));
        }
        cuda_err_chk(cudaFree(d_checksums));

        //std::cout << std::dec << ctrls[0]->ns.lba_data_size << std::endl;

        //std::ofstream ofile("../data", std::ios::binary | std::ios::trunc);
        //ofile.write((char*)ret_array, data);
        //ofile.close();

        for (size_t i = 0 ; i < settings.n_ctrls; i++)
            delete ctrls[i];
#ifdef BAM_ENABLE_NVMF_REMOTE
        if (remote_service) {
            remote_service->stop();
            if (remote_service->service_error() != 0) {
                throw error(string("Remote array bridge service failed: ") +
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
