#ifndef BAM_PAGE_CACHE_REMOTE_SERVICE_H
#define BAM_PAGE_CACHE_REMOTE_SERVICE_H

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "nvmf_bridge.h"

class PageCacheRemoteRingSet;
struct page_cache_t;
struct GpuDirectBackend;

struct PageCacheRemoteServiceOpts {
    const char* name = "page_cache_remote_service";
    const char* trid = nullptr;
    uint32_t requested_nsid = 0;
    int cuda_device = 0;
    int shm_id = -1;
    int mem_size_mb = 0;
    bool hugepage_single_segments = false;
    uint32_t ring_depth = 64;
    uint32_t worker_count = 1;
    uint32_t remote_queue_depth = 256;
    uint32_t remote_queue_requests = 512;
    uint32_t max_outstanding = 16;
    uint32_t submit_batch = 16;
    uint32_t completion_batch = 16;
    uint32_t bounce_buffer_count = 4;
    uint32_t bounce_copy_timeout_ms = 30000;
    uint32_t page_size = 4096;
    uint32_t page_cache_buffer_id = 100;
    bool enable_gpu_direct = false;
    /* Cache-only protocol: the requesting GPU thread copies mapped bounce data. */
    bool enable_cooperative_gpu_bounce = false;
};

struct PageCacheRemoteBridgeDebugCounters {
    uint64_t slot_alloc_eagain_count = 0;
    uint64_t request_ring_empty_count = 0;
    uint64_t bounce_buffer_eagain_count = 0;
    uint64_t transport_submit_eagain_count = 0;
    uint64_t completion_ring_full_count = 0;
};

class PageCacheRemoteService {
public:
    PageCacheRemoteService();
    ~PageCacheRemoteService();

    PageCacheRemoteService(const PageCacheRemoteService&) = delete;
    PageCacheRemoteService& operator=(const PageCacheRemoteService&) = delete;

    void initialize(const PageCacheRemoteServiceOpts& opts);
    void start();
    void stop();
    void request_abort(int error_code);
    int service_once(uint32_t* submitted = nullptr, uint32_t* completed = nullptr);

    bool initialized() const { return initialized_; }
    bool running() const { return running_.load(); }
    int service_error() const { return service_error_.load(); }
    const struct spdk_initiator_namespace_info& namespace_info() const { return ns_info_; }
    BufferRegistry* buffers() const { return buffers_; }
    const PageCacheRemoteRingSet& rings() const { return *rings_; }
    PageCacheRemoteRingSet& rings() { return *rings_; }
    uint32_t page_cache_buffer_id() const { return opts_.page_cache_buffer_id; }
    uint32_t worker_count() const { return static_cast<uint32_t>(bridges_.size()); }
    bool gpu_direct_enabled() const { return opts_.enable_gpu_direct; }
    void attach_page_cache(page_cache_t* page_cache);
    void snapshot_counts(std::vector<uint64_t>* submitted, std::vector<uint64_t>* completed) const;
    PageCacheRemoteBridgeDebugCounters snapshot_bridge_debug_counters() const;

private:
    void destroy();
    void worker_loop(uint32_t worker_index);

    PageCacheRemoteServiceOpts opts_ = {};
    SpdkInitiatorContext* initiator_ = nullptr;
    BufferRegistry* buffers_ = nullptr;
    GpuDirectBackend* direct_backend_ = nullptr;
    std::unique_ptr<PageCacheRemoteRingSet> rings_;
    struct spdk_initiator_namespace_info ns_info_ = {};
    std::vector<BridgeQueuePair*> bridges_;
    std::vector<void*> bounce_contexts_;
    std::vector<cudaStream_t> bounce_streams_;
    GpuBounceCopyJob* cooperative_bounce_jobs_ = nullptr;
    uint32_t cooperative_bounce_job_count_ = 0;
    std::mutex bounce_cuda_api_mutex_;
    std::vector<std::thread> workers_;
    std::vector<int> worker_cpus_;
    int main_cpu_ = -1;
    std::unique_ptr<std::atomic<uint64_t>[]> submitted_counts_;
    std::unique_ptr<std::atomic<uint64_t>[]> completed_counts_;
    std::atomic<bool> stop_requested_ = {false};
    std::atomic<bool> running_ = {false};
    std::atomic<int> service_error_ = {0};
    std::atomic<uint32_t> active_worker_count_ = {0};
    bool initialized_ = false;
};

#endif
