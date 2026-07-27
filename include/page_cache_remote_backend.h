#ifndef BAM_PAGE_CACHE_REMOTE_BACKEND_H
#define BAM_PAGE_CACHE_REMOTE_BACKEND_H

#include <vector>
#include <cstring>

#include "buffer.h"
#include "gpu_ioring.h"

struct PageCacheRemoteRingStorage {
    MappedBuffer request_descs;
    MappedBuffer completion_descs;
    MappedBuffer bounce_ack_descs;
    MappedBuffer request_state;
    MappedBuffer completion_state;
    MappedBuffer bounce_ack_state;
};

class PageCacheRemoteRingSet {
public:
    PageCacheRemoteRingSet(uint32_t cudaDevice, uint32_t queue_count, uint32_t ring_depth)
        : cuda_device_(cudaDevice)
        , queue_count_(queue_count)
        , ring_depth_(ring_depth)
        , storages_(queue_count)
        , host_request_rings_(queue_count)
        , host_completion_rings_(queue_count)
        , host_bounce_ack_rings_(queue_count)
        , device_request_rings_(queue_count)
        , device_completion_rings_(queue_count)
        , device_bounce_ack_rings_(queue_count) {
        if (queue_count_ == 0 || ring_depth_ < 2) {
            throw error("PageCacheRemoteRingSet: invalid queue_count or ring_depth");
        }

        cuda_err_chk(cudaSetDevice(cuda_device_));

        queue_status_ = createMappedHostBuffer(queue_count_ * sizeof(GpuRemoteQueueStatus));
        std::memset(queue_status_.host_ptr, 0, queue_count_ * sizeof(GpuRemoteQueueStatus));

        for (uint32_t i = 0; i < queue_count_; ++i) {
            GpuRingView host_request = {};
            GpuRingView host_completion = {};
            GpuRingView device_request = {};
            GpuRingView device_completion = {};
            GpuRingView host_bounce_ack = {};
            GpuRingView device_bounce_ack = {};

            storages_[i].request_descs = createMappedHostBuffer(ring_depth_ * sizeof(GpuIoDesc));
            storages_[i].completion_descs = createMappedHostBuffer(ring_depth_ * sizeof(GpuCompletionDesc));
            storages_[i].bounce_ack_descs = createMappedHostBuffer(ring_depth_ * sizeof(GpuIoDesc));
            storages_[i].request_state = createMappedHostBuffer(sizeof(GpuRingState));
            storages_[i].completion_state = createMappedHostBuffer(sizeof(GpuRingState));
            storages_[i].bounce_ack_state = createMappedHostBuffer(sizeof(GpuRingState));

            if (gpu_request_ring_init(&host_request,
                                      (GpuIoDesc*)storages_[i].request_descs.host_ptr,
                                      (GpuRingState*)storages_[i].request_state.host_ptr,
                                      ring_depth_) != 0) {
                throw error("PageCacheRemoteRingSet: gpu_request_ring_init failed");
            }

            if (gpu_completion_ring_init(&host_completion,
                                         (GpuCompletionDesc*)storages_[i].completion_descs.host_ptr,
                                         (GpuRingState*)storages_[i].completion_state.host_ptr,
                                         ring_depth_) != 0) {
                throw error("PageCacheRemoteRingSet: gpu_completion_ring_init failed");
            }

            if (gpu_request_ring_init(&host_bounce_ack,
                                      (GpuIoDesc*)storages_[i].bounce_ack_descs.host_ptr,
                                      (GpuRingState*)storages_[i].bounce_ack_state.host_ptr,
                                      ring_depth_) != 0) {
                throw error("PageCacheRemoteRingSet: bounce ack ring init failed");
            }

            device_request.descs = storages_[i].request_descs.device_ptr;
            device_request.state = (GpuRingState*)storages_[i].request_state.device_ptr;
            device_request.depth = ring_depth_;
            device_request.desc_size = sizeof(GpuIoDesc);

            device_completion.descs = storages_[i].completion_descs.device_ptr;
            device_completion.state = (GpuRingState*)storages_[i].completion_state.device_ptr;
            device_completion.depth = ring_depth_;
            device_completion.desc_size = sizeof(GpuCompletionDesc);

            device_bounce_ack.descs = storages_[i].bounce_ack_descs.device_ptr;
            device_bounce_ack.state = (GpuRingState*)storages_[i].bounce_ack_state.device_ptr;
            device_bounce_ack.depth = ring_depth_;
            device_bounce_ack.desc_size = sizeof(GpuIoDesc);

            host_request_rings_[i] = host_request;
            host_completion_rings_[i] = host_completion;
            host_bounce_ack_rings_[i] = host_bounce_ack;
            device_request_rings_[i] = device_request;
            device_completion_rings_[i] = device_completion;
            device_bounce_ack_rings_[i] = device_bounce_ack;
        }

        request_rings_buf_ = createBuffer(queue_count_ * sizeof(GpuRingView), cuda_device_);
        completion_rings_buf_ = createBuffer(queue_count_ * sizeof(GpuRingView), cuda_device_);
        bounce_ack_rings_buf_ = createBuffer(queue_count_ * sizeof(GpuRingView), cuda_device_);
        d_request_rings_ = (GpuRingView*)request_rings_buf_.get();
        d_completion_rings_ = (GpuRingView*)completion_rings_buf_.get();
        d_bounce_ack_rings_ = (GpuRingView*)bounce_ack_rings_buf_.get();

        sync_device_views();
    }

    void sync_device_views() {
        cuda_err_chk(cudaMemcpy(d_request_rings_,
                                host_request_device_views(),
                                queue_count_ * sizeof(GpuRingView),
                                cudaMemcpyHostToDevice));
        cuda_err_chk(cudaMemcpy(d_completion_rings_,
                                host_completion_device_views(),
                                queue_count_ * sizeof(GpuRingView),
                                cudaMemcpyHostToDevice));
        cuda_err_chk(cudaMemcpy(d_bounce_ack_rings_,
                                device_bounce_ack_rings_.data(),
                                queue_count_ * sizeof(GpuRingView),
                                cudaMemcpyHostToDevice));
    }

    uint32_t queue_count() const { return queue_count_; }
    uint32_t ring_depth() const { return ring_depth_; }

    const GpuRingView* host_request_rings() const { return host_request_rings_.data(); }
    const GpuRingView* host_completion_rings() const { return host_completion_rings_.data(); }
    const GpuRingView* host_bounce_ack_rings() const { return host_bounce_ack_rings_.data(); }

    GpuRingView* device_request_rings() const { return d_request_rings_; }
    GpuRingView* device_completion_rings() const { return d_completion_rings_; }
    GpuRingView* device_bounce_ack_rings() const { return d_bounce_ack_rings_; }
    GpuRemoteQueueStatus* device_queue_status() const {
        return static_cast<GpuRemoteQueueStatus*>(queue_status_.device_ptr);
    }

    void set_queue_status(uint32_t queue, uint32_t state, int error_code) {
        if (queue >= queue_count_) {
            return;
        }
        GpuRemoteQueueStatus* statuses =
            static_cast<GpuRemoteQueueStatus*>(queue_status_.host_ptr);
        __atomic_store_n(&statuses[queue].service_error, error_code, __ATOMIC_RELEASE);
        __atomic_store_n(&statuses[queue].state, state, __ATOMIC_RELEASE);
    }

    void set_all_queue_status(uint32_t state, int error_code) {
        for (uint32_t queue = 0; queue < queue_count_; ++queue) {
            set_queue_status(queue, state, error_code);
        }
    }

    const GpuRingView* host_request_device_views() const { return device_request_rings_.data(); }
    const GpuRingView* host_completion_device_views() const { return device_completion_rings_.data(); }

private:
    uint32_t cuda_device_;
    uint32_t queue_count_;
    uint32_t ring_depth_;
    std::vector<PageCacheRemoteRingStorage> storages_;
    std::vector<GpuRingView> host_request_rings_;
    std::vector<GpuRingView> host_completion_rings_;
    std::vector<GpuRingView> host_bounce_ack_rings_;
    std::vector<GpuRingView> device_request_rings_;
    std::vector<GpuRingView> device_completion_rings_;
    std::vector<GpuRingView> device_bounce_ack_rings_;
    MappedBuffer queue_status_;
    BufferPtr request_rings_buf_;
    BufferPtr completion_rings_buf_;
    BufferPtr bounce_ack_rings_buf_;
    GpuRingView* d_request_rings_ = nullptr;
    GpuRingView* d_completion_rings_ = nullptr;
    GpuRingView* d_bounce_ack_rings_ = nullptr;
};

#endif
