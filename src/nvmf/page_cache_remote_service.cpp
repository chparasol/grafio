#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "page_cache_remote_service.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <ifaddrs.h>
#include <net/if.h>
#include <pthread.h>
#include <sched.h>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

#include <cuda_runtime.h>

#include "page_cache.h"
#include "page_cache_remote_backend.h"
#include "nvmf_gpu_direct.h"

using error = std::runtime_error;

namespace {

struct CpuTopology {
    int cpu;
    int package;
    int core;
    int numa;
};

int read_int_file(const std::string& path, int fallback)
{
    std::ifstream input(path);
    int value = fallback;
    return input >> value ? value : fallback;
}

int cpu_numa_node(int cpu)
{
    std::string cpu_path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
    for (int node = 0; node < 1024; ++node) {
        std::string node_path = cpu_path + "/node" + std::to_string(node);
        if (access(node_path.c_str(), F_OK) == 0) {
            return node;
        }
    }
    return -1;
}

int interface_numa_node_for_target(const char* target)
{
    sockaddr_storage remote = {};
    socklen_t remote_len = 0;
    int family = AF_UNSPEC;

    if (target == nullptr || target[0] == '\0') {
        return -1;
    }
    sockaddr_in* remote4 = reinterpret_cast<sockaddr_in*>(&remote);
    sockaddr_in6* remote6 = reinterpret_cast<sockaddr_in6*>(&remote);
    if (inet_pton(AF_INET, target, &remote4->sin_addr) == 1) {
        family = AF_INET;
        remote4->sin_family = AF_INET;
        remote4->sin_port = htons(9);
        remote_len = sizeof(*remote4);
    } else if (inet_pton(AF_INET6, target, &remote6->sin6_addr) == 1) {
        family = AF_INET6;
        remote6->sin6_family = AF_INET6;
        remote6->sin6_port = htons(9);
        remote_len = sizeof(*remote6);
    } else {
        return -1;
    }

    int fd = socket(family, SOCK_DGRAM, 0);
    if (fd < 0 || connect(fd, reinterpret_cast<sockaddr*>(&remote), remote_len) != 0) {
        if (fd >= 0) close(fd);
        return -1;
    }

    sockaddr_storage local = {};
    socklen_t local_len = sizeof(local);
    if (getsockname(fd, reinterpret_cast<sockaddr*>(&local), &local_len) != 0) {
        close(fd);
        return -1;
    }
    close(fd);

    ifaddrs* interfaces = nullptr;
    if (getifaddrs(&interfaces) != 0) {
        return -1;
    }

    std::string interface_name;
    for (ifaddrs* it = interfaces; it != nullptr; it = it->ifa_next) {
        if (it->ifa_addr == nullptr || it->ifa_addr->sa_family != family) continue;
        bool matches = family == AF_INET
            ? reinterpret_cast<sockaddr_in*>(it->ifa_addr)->sin_addr.s_addr ==
                  reinterpret_cast<sockaddr_in*>(&local)->sin_addr.s_addr
            : std::memcmp(&reinterpret_cast<sockaddr_in6*>(it->ifa_addr)->sin6_addr,
                          &reinterpret_cast<sockaddr_in6*>(&local)->sin6_addr,
                          sizeof(in6_addr)) == 0;
        if (matches) {
            interface_name = it->ifa_name;
            break;
        }
    }
    freeifaddrs(interfaces);
    if (interface_name.empty()) return -1;

    return read_int_file("/sys/class/net/" + interface_name + "/device/numa_node", -1);
}

std::vector<CpuTopology> allowed_cpu_topology()
{
    cpu_set_t allowed;
    std::vector<CpuTopology> cpus;
    CPU_ZERO(&allowed);
    if (pthread_getaffinity_np(pthread_self(), sizeof(allowed), &allowed) != 0) {
        return cpus;
    }

    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        cpus.push_back({cpu,
                        read_int_file(base + "physical_package_id", 0),
                        read_int_file(base + "core_id", cpu),
                        cpu_numa_node(cpu)});
    }
    return cpus;
}

void configure_thread_affinity(uint32_t worker_count,
                               int preferred_numa,
                               std::vector<int>* worker_cpus,
                               int* main_cpu)
{
    std::vector<CpuTopology> cpus = allowed_cpu_topology();
    std::set<std::pair<int, int>> seen_cores;
    std::vector<CpuTopology> physical_cores;

    std::stable_sort(cpus.begin(), cpus.end(), [preferred_numa](const CpuTopology& a,
                                                                const CpuTopology& b) {
        bool a_preferred = preferred_numa >= 0 && a.numa == preferred_numa;
        bool b_preferred = preferred_numa >= 0 && b.numa == preferred_numa;
        return a_preferred != b_preferred ? a_preferred : a.cpu < b.cpu;
    });
    for (const CpuTopology& cpu : cpus) {
        if (seen_cores.insert({cpu.package, cpu.core}).second) {
            physical_cores.push_back(cpu);
        }
    }

    if (physical_cores.size() < static_cast<size_t>(worker_count) + 1) {
        throw error("PageCacheRemoteService: worker affinity requires one physical core per worker plus one main core");
    }

    worker_cpus->clear();
    for (uint32_t i = 0; i < worker_count; ++i) {
        worker_cpus->push_back(physical_cores[i].cpu);
    }
    *main_cpu = physical_cores[worker_count].cpu;

    cpu_set_t main_set;
    CPU_ZERO(&main_set);
    CPU_SET(*main_cpu, &main_set);
    int rc = pthread_setaffinity_np(pthread_self(), sizeof(main_set), &main_set);
    if (rc != 0) {
        throw error("PageCacheRemoteService: failed to reserve main CPU: " +
                    std::string(std::strerror(rc)));
    }

    std::fprintf(stderr, "remote affinity: main_cpu=%d preferred_numa=%d workers=", *main_cpu,
                 preferred_numa);
    for (size_t i = 0; i < worker_cpus->size(); ++i) {
        std::fprintf(stderr, "%s%d", i == 0 ? "" : ",", (*worker_cpus)[i]);
    }
    std::fprintf(stderr, "\n");
}

void pin_worker_thread(uint32_t worker_index, int cpu)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    if (rc != 0) {
        throw error("PageCacheRemoteService: failed to pin worker " +
                    std::to_string(worker_index) + " to CPU " + std::to_string(cpu) + ": " +
                    std::strerror(rc));
    }
}

struct CudaBounceContext {
    int device;
    cudaStream_t stream;
    std::mutex* api_mutex;
    bool cooperative_gpu_copy;
};

int cuda_register_host_buffer(void* ctx, void* host_ptr, uint64_t size)
{
    CudaBounceContext* copy_ctx = static_cast<CudaBounceContext*>(ctx);

    if (copy_ctx == nullptr || host_ptr == nullptr || size == 0) {
        return -EINVAL;
    }
    std::lock_guard<std::mutex> lock(*copy_ctx->api_mutex);
    if (cudaSetDevice(copy_ctx->device) != cudaSuccess) {
        return -EIO;
    }
    unsigned int flags = copy_ctx->cooperative_gpu_copy ?
        cudaHostRegisterMapped : cudaHostRegisterDefault;
    if (cudaHostRegister(host_ptr, static_cast<size_t>(size), flags) != cudaSuccess) {
        return -EIO;
    }
    return 0;
}

int cuda_get_host_device_pointer(void* ctx, void* host_ptr, uint64_t* device_addr)
{
    CudaBounceContext* copy_ctx = static_cast<CudaBounceContext*>(ctx);
    void* device_ptr = nullptr;

    if (copy_ctx == nullptr || host_ptr == nullptr || device_addr == nullptr) {
        return -EINVAL;
    }
    std::lock_guard<std::mutex> lock(*copy_ctx->api_mutex);
    if (cudaSetDevice(copy_ctx->device) != cudaSuccess ||
        cudaHostGetDevicePointer(&device_ptr, host_ptr, 0) != cudaSuccess) {
        return -EIO;
    }
    *device_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(device_ptr));
    return 0;
}

int cuda_unregister_host_buffer(void* ctx, void* host_ptr)
{
    CudaBounceContext* copy_ctx = static_cast<CudaBounceContext*>(ctx);

    if (copy_ctx == nullptr || host_ptr == nullptr) {
        return -EINVAL;
    }
    std::lock_guard<std::mutex> lock(*copy_ctx->api_mutex);
    if (cudaSetDevice(copy_ctx->device) != cudaSuccess) {
        return -EIO;
    }
    return cudaHostUnregister(host_ptr) == cudaSuccess ? 0 : -EIO;
}

int cuda_create_copy_handle(void* ctx, void** copy_handle)
{
    CudaBounceContext* copy_ctx = static_cast<CudaBounceContext*>(ctx);
    cudaEvent_t event = nullptr;

    if (copy_ctx == nullptr || copy_handle == nullptr) {
        return -EINVAL;
    }
    std::lock_guard<std::mutex> lock(*copy_ctx->api_mutex);
    if (cudaSetDevice(copy_ctx->device) != cudaSuccess) {
        return -EIO;
    }
    if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
        return -EIO;
    }
    *copy_handle = static_cast<void*>(event);
    return 0;
}

void cuda_destroy_copy_handle(void* ctx, void* copy_handle)
{
    CudaBounceContext* copy_ctx = static_cast<CudaBounceContext*>(ctx);

    if (copy_ctx == nullptr || copy_handle == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(*copy_ctx->api_mutex);
    if (cudaSetDevice(copy_ctx->device) != cudaSuccess) {
        return;
    }
    cudaEventDestroy(static_cast<cudaEvent_t>(copy_handle));
}

int cuda_enqueue_device_to_host(void* ctx, void* copy_handle,
                                void* host_dst, const void* device_src, uint64_t size)
{
    CudaBounceContext* copy_ctx = static_cast<CudaBounceContext*>(ctx);

    if (copy_ctx == nullptr || copy_handle == nullptr) {
        return -EINVAL;
    }
    std::lock_guard<std::mutex> lock(*copy_ctx->api_mutex);
    if (cudaSetDevice(copy_ctx->device) != cudaSuccess) {
        return -EIO;
    }

    if (cudaMemcpyAsync(host_dst,
                        device_src,
                        static_cast<size_t>(size),
                        cudaMemcpyDeviceToHost,
                        copy_ctx->stream) != cudaSuccess) {
        return -EIO;
    }
    if (cudaEventRecord(static_cast<cudaEvent_t>(copy_handle), copy_ctx->stream) != cudaSuccess) {
        return -EIO;
    }
    return 0;
}

int cuda_enqueue_host_to_device(void* ctx, void* copy_handle,
                                void* device_dst, const void* host_src, uint64_t size)
{
    CudaBounceContext* copy_ctx = static_cast<CudaBounceContext*>(ctx);

    if (copy_ctx == nullptr || copy_handle == nullptr) {
        return -EINVAL;
    }
    std::lock_guard<std::mutex> lock(*copy_ctx->api_mutex);

    if (cudaSetDevice(copy_ctx->device) != cudaSuccess) {
        return -EIO;
    }

    if (cudaMemcpyAsync(device_dst,
                        host_src,
                        static_cast<size_t>(size),
                        cudaMemcpyHostToDevice,
                        copy_ctx->stream) != cudaSuccess) {
        return -EIO;
    }
    if (cudaEventRecord(static_cast<cudaEvent_t>(copy_handle), copy_ctx->stream) != cudaSuccess) {
        return -EIO;
    }
    return 0;
}

int cuda_query_copy(void* ctx, void* copy_handle)
{
    CudaBounceContext* copy_ctx = static_cast<CudaBounceContext*>(ctx);
    cudaError_t status;

    if (copy_ctx == nullptr || copy_handle == nullptr) {
        return -EINVAL;
    }
    std::lock_guard<std::mutex> lock(*copy_ctx->api_mutex);
    if (cudaSetDevice(copy_ctx->device) != cudaSuccess) {
        return -EIO;
    }
    status = cudaEventQuery(static_cast<cudaEvent_t>(copy_handle));
    if (status == cudaSuccess) {
        return 0;
    }
    if (status == cudaErrorNotReady) {
        return -EAGAIN;
    }
    return -EIO;
}

}  // namespace

PageCacheRemoteService::PageCacheRemoteService() = default;

PageCacheRemoteService::~PageCacheRemoteService()
{
    destroy();
}

void PageCacheRemoteService::snapshot_counts(std::vector<uint64_t>* submitted,
                                             std::vector<uint64_t>* completed) const
{
    if (submitted != nullptr) {
        submitted->assign(bridges_.size(), 0);
        for (size_t i = 0; i < bridges_.size(); ++i) {
            (*submitted)[i] = submitted_counts_[i].load(std::memory_order_relaxed);
        }
    }

    if (completed != nullptr) {
        completed->assign(bridges_.size(), 0);
        for (size_t i = 0; i < bridges_.size(); ++i) {
            (*completed)[i] = completed_counts_[i].load(std::memory_order_relaxed);
        }
    }
}

PageCacheRemoteBridgeDebugCounters PageCacheRemoteService::snapshot_bridge_debug_counters() const
{
    PageCacheRemoteBridgeDebugCounters totals = {};

    for (BridgeQueuePair* bridge : bridges_) {
        BridgeQueuePairDebugCounters counters = {};
        if (bridge_queue_pair_snapshot_debug_counters(bridge, &counters) != 0) {
            continue;
        }

        totals.slot_alloc_eagain_count += counters.slot_alloc_eagain_count;
        totals.request_ring_empty_count += counters.request_ring_empty_count;
        totals.bounce_buffer_eagain_count += counters.bounce_buffer_eagain_count;
        totals.transport_submit_eagain_count += counters.transport_submit_eagain_count;
        totals.completion_ring_full_count += counters.completion_ring_full_count;
    }

    return totals;
}

void PageCacheRemoteService::attach_page_cache(page_cache_t* page_cache)
{
    BufferRegion region = {};
    int rc;

    if (!initialized_) {
        throw error("PageCacheRemoteService::attach_page_cache: service not initialized");
    }

    if (page_cache == nullptr) {
        throw error("PageCacheRemoteService::attach_page_cache: page_cache is null");
    }

    if (opts_.enable_cooperative_gpu_bounce && cooperative_bounce_jobs_ == nullptr) {
        uint64_t requested_jobs = static_cast<uint64_t>(opts_.worker_count) *
                                  static_cast<uint64_t>(opts_.max_outstanding);
        requested_jobs = std::max<uint64_t>(64, requested_jobs);
        requested_jobs = (requested_jobs + 7) & ~uint64_t{7};
        if (requested_jobs > UINT32_MAX) {
            throw error("PageCacheRemoteService::attach_page_cache: too many bounce jobs");
        }
        cooperative_bounce_job_count_ = static_cast<uint32_t>(requested_jobs);
        cuda_err_chk(cudaSetDevice(opts_.cuda_device));
        cuda_err_chk(cudaMalloc(&cooperative_bounce_jobs_,
                                cooperative_bounce_job_count_ * sizeof(GpuBounceCopyJob)));
        cuda_err_chk(cudaMemset(cooperative_bounce_jobs_, 0,
                                cooperative_bounce_job_count_ * sizeof(GpuBounceCopyJob)));
    }

    region.buffer_id = page_cache_buffer_id();
    region.kind = opts_.enable_gpu_direct ? BAM_NVMF_BUFFER_GPU_DIRECT : BAM_NVMF_BUFFER_GPU_BOUNCE;
    region.host_addr = nullptr;
    region.device_addr = static_cast<uint64_t>(
        reinterpret_cast<uintptr_t>(page_cache->remote_backing_buffer_device_addr()));
    region.ioaddr = 0;
    region.length = page_cache->remote_backing_buffer_bytes();

    if (opts_.enable_gpu_direct) {
        rc = buffer_registry_register_gpu_direct_memory(buffers_, &region);
    } else {
        rc = buffer_registry_register_gpu_memory(buffers_, &region);
    }
    if (rc != 0) {
        throw error("PageCacheRemoteService::attach_page_cache: buffer registration failed");
    }

    page_cache->attach_remote_ring_backend(rings_->device_request_rings(),
                                           rings_->device_completion_rings(),
                                           rings_->device_bounce_ack_rings(),
                                           cooperative_bounce_jobs_,
                                           cooperative_bounce_job_count_,
                                           rings_->queue_count(),
                                           ns_info_.sector_size,
                                           page_cache_buffer_id(),
                                           opts_.enable_gpu_direct ? 0 :
                                               (opts_.enable_cooperative_gpu_bounce ?
                                                    PAGE_CACHE_REMOTE_F_COOPERATIVE_BOUNCE :
                                                    PAGE_CACHE_REMOTE_F_BOUNCE_COPY),
                                           rings_->device_queue_status(),
                                           ns_info_.nsid,
                                           ns_info_.num_sectors);
}

void PageCacheRemoteService::initialize(const PageCacheRemoteServiceOpts& opts)
{
    struct spdk_initiator_opts initiator_opts = {};
    spdk_nvme_transport_id trid = {};
    int rc = 0;

    if (initialized_) {
        throw error("PageCacheRemoteService::initialize: already initialized");
    }

    if (opts.trid == nullptr || opts.trid[0] == '\0') {
        throw error("PageCacheRemoteService::initialize: trid is required");
    }

    if (opts.page_size == 0) {
        throw error("PageCacheRemoteService::initialize: page_size must be non-zero");
    }
    if (!opts.enable_gpu_direct) {
        throw error("PageCacheRemoteService::initialize: remote mode requires GPU Direct");
    }
    if (opts.enable_gpu_direct && opts.enable_cooperative_gpu_bounce) {
        throw error("PageCacheRemoteService::initialize: cooperative bounce and GPU Direct are exclusive");
    }
    if (opts.enable_cooperative_gpu_bounce) {
        int can_map_host_memory = 0;
        cuda_err_chk(cudaDeviceGetAttribute(&can_map_host_memory,
                                            cudaDevAttrCanMapHostMemory,
                                            opts.cuda_device));
        if (can_map_host_memory == 0) {
            throw error("PageCacheRemoteService::initialize: GPU cannot map host bounce memory");
        }
    }

    if (opts.worker_count == 0) {
        throw error("PageCacheRemoteService::initialize: worker_count must be non-zero");
    }

    if (opts.max_outstanding == 0) {
        throw error("PageCacheRemoteService::initialize: max_outstanding must be non-zero");
    }

    if (opts.remote_queue_depth == 0) {
        throw error("PageCacheRemoteService::initialize: remote_queue_depth must be non-zero");
    }

    if (opts.remote_queue_requests < opts.remote_queue_depth) {
        throw error("PageCacheRemoteService::initialize: remote_queue_requests must be at least remote_queue_depth");
    }

    if (opts.max_outstanding > opts.remote_queue_depth) {
        throw error("PageCacheRemoteService::initialize: max_outstanding must not exceed remote_queue_depth");
    }

    if (opts.ring_depth <= opts.max_outstanding) {
        throw error("PageCacheRemoteService::initialize: ring_depth must exceed max_outstanding");
    }

    if (spdk_nvme_transport_id_parse(&trid, opts.trid) != 0) {
        throw error("PageCacheRemoteService::initialize: failed to parse trid");
    }

    opts_ = opts;

    int preferred_numa = interface_numa_node_for_target(trid.traddr);
    const char* numa_override = std::getenv("BAM_REMOTE_NUMA_NODE");
    if (numa_override != nullptr && numa_override[0] != '\0') {
        char* end = nullptr;
        long value = std::strtol(numa_override, &end, 10);
        if (*end != '\0' || value < -1 || value > 1023) {
            throw error("PageCacheRemoteService: invalid BAM_REMOTE_NUMA_NODE");
        }
        preferred_numa = static_cast<int>(value);
    }
    configure_thread_affinity(opts_.worker_count, preferred_numa, &worker_cpus_, &main_cpu_);

    cuda_err_chk(cudaSetDevice(opts_.cuda_device));
    cuda_err_chk(cudaFree(0));

    initiator_opts.name = opts_.name;
    initiator_opts.shm_id = opts_.shm_id;
    initiator_opts.mem_size_mb = opts_.mem_size_mb;
    initiator_opts.hugepage_single_segments = opts_.hugepage_single_segments;

    rc = spdk_initiator_context_create(&initiator_, &initiator_opts);
    if (rc != 0) {
        destroy();
        throw error("PageCacheRemoteService::initialize: spdk_initiator_context_create failed");
    }

    rc = spdk_initiator_context_connect(initiator_, &trid);
    if (rc != 0) {
        destroy();
        throw error("PageCacheRemoteService::initialize: spdk_initiator_context_connect failed");
    }

    rc = spdk_initiator_context_select_namespace(initiator_, opts_.requested_nsid);
    if (rc != 0) {
        destroy();
        throw error("PageCacheRemoteService::initialize: no active namespace");
    }

    rc = spdk_initiator_context_get_namespace_info(initiator_, &ns_info_);
    if (rc != 0) {
        destroy();
        throw error("PageCacheRemoteService::initialize: namespace info unavailable");
    }

    if (ns_info_.sector_size == 0) {
        destroy();
        throw error("PageCacheRemoteService::initialize: namespace sector_size is zero");
    }

    if (opts_.page_size % ns_info_.sector_size != 0) {
        destroy();
        throw error("PageCacheRemoteService::initialize: page_size must align to sector_size");
    }

    if (opts_.page_size / ns_info_.sector_size > UINT32_MAX) {
        destroy();
        throw error("PageCacheRemoteService::initialize: blocks per request exceed uint32_t");
    }

    rc = buffer_registry_create(&buffers_);
    if (rc != 0) {
        destroy();
        throw error("PageCacheRemoteService::initialize: buffer_registry_create failed");
    }

    if (opts_.enable_gpu_direct) {
        rc = gpu_direct_backend_create(&direct_backend_);
        if (rc != 0) {
            destroy();
            throw error(std::string("PageCacheRemoteService::initialize: gpu_direct_backend_create failed rc=") +
                        std::to_string(rc));
        }
    }

    rings_.reset(new PageCacheRemoteRingSet(opts_.cuda_device, opts_.worker_count, opts_.ring_depth));

    bridges_.reserve(opts_.worker_count);
    if (!opts_.enable_gpu_direct) {
        bounce_contexts_.reserve(opts_.worker_count);
        bounce_streams_.reserve(opts_.worker_count);
    }
    submitted_counts_.reset(new std::atomic<uint64_t>[opts_.worker_count]);
    completed_counts_.reset(new std::atomic<uint64_t>[opts_.worker_count]);
    for (uint32_t i = 0; i < opts_.worker_count; ++i) {
        submitted_counts_[i].store(0, std::memory_order_relaxed);
        completed_counts_[i].store(0, std::memory_order_relaxed);
    }

    for (uint32_t i = 0; i < opts_.worker_count; ++i) {
        BridgeQueuePair* bridge = nullptr;
        BridgeQueuePairOpts bridge_opts = {};
        BridgeBounceOps bounce_ops = {};
        BridgeDirectOps direct_ops = {};
        CudaBounceContext* bounce_ctx = nullptr;
        cudaStream_t bounce_stream = nullptr;

        if (!opts_.enable_gpu_direct) {
            if (!opts_.enable_cooperative_gpu_bounce) {
                cuda_err_chk(cudaStreamCreateWithFlags(&bounce_stream, cudaStreamNonBlocking));
                bounce_streams_.push_back(bounce_stream);
            }

            bounce_ctx = new CudaBounceContext();
            bounce_ctx->device = opts_.cuda_device;
            bounce_ctx->stream = bounce_stream;
            bounce_ctx->api_mutex = &bounce_cuda_api_mutex_;
            bounce_ctx->cooperative_gpu_copy = opts_.enable_cooperative_gpu_bounce;
            bounce_contexts_.push_back(bounce_ctx);

            bounce_ops.create_copy_handle = cuda_create_copy_handle;
            bounce_ops.destroy_copy_handle = cuda_destroy_copy_handle;
            bounce_ops.enqueue_device_to_host = cuda_enqueue_device_to_host;
            bounce_ops.enqueue_host_to_device = cuda_enqueue_host_to_device;
            bounce_ops.query_copy = cuda_query_copy;
            bounce_ops.register_host_buffer = cuda_register_host_buffer;
            bounce_ops.unregister_host_buffer = cuda_unregister_host_buffer;
            bounce_ops.get_device_pointer = cuda_get_host_device_pointer;
            bounce_ops.ctx = bounce_ctx;
        } else {
            rc = gpu_direct_backend_get_bridge_ops(direct_backend_, &direct_ops);
            if (rc != 0) {
                destroy();
                throw error("PageCacheRemoteService::initialize: gpu_direct_backend_get_bridge_ops failed");
            }
        }

        bridge_opts.worker_id = i;
        bridge_opts.remote_queue_depth = opts_.remote_queue_depth;
        bridge_opts.remote_queue_requests = opts_.remote_queue_requests;
        bridge_opts.max_outstanding = opts_.max_outstanding;
        bridge_opts.submit_batch = opts_.submit_batch;
        bridge_opts.completion_batch = opts_.completion_batch;
        bridge_opts.bounce_buffer_count = opts_.enable_gpu_direct ? 0 : opts_.bounce_buffer_count;
        bridge_opts.bounce_buffer_bytes = opts_.page_size;
        bridge_opts.bounce_copy_timeout_ms =
            opts_.enable_gpu_direct ? 0 : opts_.bounce_copy_timeout_ms;
        bridge_opts.fixed_nsid = ns_info_.nsid;
        bridge_opts.flags = 0;
        bridge_opts.cooperative_gpu_copy = opts_.enable_cooperative_gpu_bounce ? 1 : 0;
        bridge_opts.bounce_ops = bounce_ops;
        bridge_opts.direct_ops = direct_ops;

        rc = bridge_queue_pair_create(&bridge, initiator_, buffers_, &bridge_opts);
        if (rc != 0) {
            destroy();
            throw error("PageCacheRemoteService::initialize: bridge_queue_pair_create failed");
        }

        rc = bridge_queue_pair_attach_rings(bridge,
                                            &rings_->host_request_rings()[i],
                                            &rings_->host_completion_rings()[i]);
        if (rc != 0) {
            bridge_queue_pair_destroy(bridge);
            destroy();
            throw error("PageCacheRemoteService::initialize: bridge_queue_pair_attach_rings failed");
        }

        rc = bridge_queue_pair_attach_bounce_ack_ring(
            bridge, &rings_->host_bounce_ack_rings()[i]);
        if (rc != 0) {
            bridge_queue_pair_destroy(bridge);
            destroy();
            throw error("PageCacheRemoteService::initialize: bounce ack ring attach failed");
        }

        bridges_.push_back(bridge);
    }

    initialized_ = true;
}

void PageCacheRemoteService::worker_loop(uint32_t worker_index)
{
    try {
        pin_worker_thread(worker_index, worker_cpus_.at(worker_index));
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "%s\n", ex.what());
        rings_->set_queue_status(worker_index, BAM_NVMF_REMOTE_QUEUE_FAILED, -EINVAL);
        int expected = 0;
        service_error_.compare_exchange_strong(expected, -EINVAL);
        active_worker_count_.fetch_sub(1);
        running_.store(false);
        return;
    }

    while (!stop_requested_.load()) {
        uint32_t submitted = 0;
        uint32_t completed = 0;
        int rc = bridge_queue_pair_service(bridges_[worker_index],
                                           opts_.submit_batch,
                                           opts_.completion_batch,
                                           &submitted,
                                           &completed);
        if (rc != 0) {
            BridgeQueuePairState qpair_state = {};
            uint32_t published_total = 0;
            int fail_rc;

            bridge_queue_pair_snapshot_state(bridges_[worker_index], &qpair_state);
            std::fprintf(stderr,
                         "remote worker failure worker_index=%u rc=%d "
                         "qpair_id=%u qpair_connected=%u qpair_failure_reason=%d "
                         "qpair_outstanding=%u outstanding_count=%u\n",
                         worker_index,
                         rc,
                         static_cast<unsigned int>(qpair_state.qpair_id),
                         static_cast<unsigned int>(qpair_state.qpair_connected),
                         qpair_state.qpair_failure_reason,
                         qpair_state.qpair_outstanding_count,
                         qpair_state.outstanding_count);

            rings_->set_queue_status(worker_index,
                                     BAM_NVMF_REMOTE_QUEUE_DRAINING,
                                     rc);
            do {
                uint32_t published = 0;
                fail_rc = bridge_queue_pair_fail_outstanding(
                    bridges_[worker_index], rc, &published);
                published_total += published;
                if (fail_rc == -EAGAIN && !stop_requested_.load()) {
                    std::this_thread::yield();
                }
            } while (fail_rc == -EAGAIN && !stop_requested_.load());

            if (fail_rc != 0 && fail_rc != -EAGAIN) {
                std::fprintf(stderr,
                             "remote worker error completion failure "
                             "worker_index=%u rc=%d publish_rc=%d "
                             "published=%u outstanding_count=%u\n",
                             worker_index,
                             rc,
                             fail_rc,
                             published_total,
                             bridge_queue_pair_outstanding(bridges_[worker_index]));
            }

            rings_->set_queue_status(worker_index,
                                     BAM_NVMF_REMOTE_QUEUE_FAILED,
                                     rc);
            int expected = 0;
            service_error_.compare_exchange_strong(expected, rc);
            break;
        }

        submitted_counts_[worker_index].fetch_add(submitted, std::memory_order_relaxed);
        completed_counts_[worker_index].fetch_add(completed, std::memory_order_relaxed);

        if (bridge_queue_pair_outstanding(bridges_[worker_index]) == 0) {
            std::this_thread::yield();
        }
    }

    active_worker_count_.fetch_sub(1);
    /* A service with a missing worker is no longer fully operational. */
    running_.store(false);
}

void PageCacheRemoteService::start()
{
    if (!initialized_) {
        throw error("PageCacheRemoteService::start: service not initialized");
    }

    if (running_.load()) {
        return;
    }

    if (!workers_.empty()) {
        throw error("PageCacheRemoteService::start: stop must join previous workers before restart");
    }

    stop_requested_.store(false);
    service_error_.store(0);
    active_worker_count_.store(static_cast<uint32_t>(bridges_.size()));
    rings_->set_all_queue_status(BAM_NVMF_REMOTE_QUEUE_RUNNING, 0);
    running_.store(true);
    workers_.reserve(bridges_.size());
    for (uint32_t i = 0; i < bridges_.size(); ++i) {
        workers_.emplace_back([this, i]() { worker_loop(i); });
    }
}

void PageCacheRemoteService::request_abort(int error_code)
{
    if (error_code == 0) {
        error_code = -ECANCELED;
    }
    if (rings_ != nullptr) {
        rings_->set_all_queue_status(BAM_NVMF_REMOTE_QUEUE_FAILED, error_code);
    }
}

void PageCacheRemoteService::stop()
{
    request_abort(-ECANCELED);
    stop_requested_.store(true);

    for (std::thread& worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    workers_.clear();

    active_worker_count_.store(0);
    running_.store(false);
    if (rings_ != nullptr) {
        rings_->set_all_queue_status(BAM_NVMF_REMOTE_QUEUE_STOPPED, -ECANCELED);
    }
}

int PageCacheRemoteService::service_once(uint32_t* submitted, uint32_t* completed)
{
    uint32_t submit_count = 0;
    uint32_t complete_count = 0;

    if (!initialized_) {
        return -EINVAL;
    }

    for (BridgeQueuePair* bridge : bridges_) {
        uint32_t local_submitted = 0;
        uint32_t local_completed = 0;
        int rc = bridge_queue_pair_service(bridge,
                                           opts_.submit_batch,
                                           opts_.completion_batch,
                                           &local_submitted,
                                           &local_completed);
        if (rc != 0) {
            return rc;
        }
        submit_count += local_submitted;
        complete_count += local_completed;
    }

    if (submitted != nullptr) {
        *submitted = submit_count;
    }
    if (completed != nullptr) {
        *completed = complete_count;
    }

    return 0;
}

void PageCacheRemoteService::destroy()
{
    stop();

    for (BridgeQueuePair* bridge : bridges_) {
        bridge_queue_pair_destroy(bridge);
    }
    bridges_.clear();

    buffer_registry_destroy(buffers_);
    buffers_ = nullptr;

    gpu_direct_backend_destroy(direct_backend_);
    direct_backend_ = nullptr;

    spdk_initiator_context_destroy(initiator_);
    initiator_ = nullptr;

    rings_.reset();

    if (cooperative_bounce_jobs_ != nullptr) {
        cudaFree(cooperative_bounce_jobs_);
        cooperative_bounce_jobs_ = nullptr;
    }
    cooperative_bounce_job_count_ = 0;

    for (cudaStream_t stream : bounce_streams_) {
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
        }
    }
    bounce_streams_.clear();

    for (void* bounce_ctx : bounce_contexts_) {
        delete static_cast<CudaBounceContext*>(bounce_ctx);
    }
    bounce_contexts_.clear();
    submitted_counts_.reset();
    completed_counts_.reset();

    initialized_ = false;
}
