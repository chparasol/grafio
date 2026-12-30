#ifndef BAM_ASYNC_PAGE_CACHE_WINDOW_H
#define BAM_ASYNC_PAGE_CACHE_WINDOW_H

#include <cstdint>

#include <page_cache.h>

/* Shared continuation-window primitives for page-cache workloads. */
static constexpr uint32_t kMaxAsyncPageCacheWindow = 32;

enum class TaskState : uint8_t {
    Empty = 0,
    Waiting = 1,
    Ready = 2,
};

struct AsyncStats {
    unsigned long long submitted_reads;
    unsigned long long eviction_writebacks;
    unsigned long long suspend_count;
    unsigned long long resume_count;
    unsigned long long retry_count;
    unsigned long long duplicate_miss_joined;
    unsigned long long pending_rounds;
    unsigned long long ready_while_pending;
    unsigned long long error_count;
    unsigned int max_pending_per_warp;
};

template<typename Payload>
struct AsyncTask {
    PageRequest page_request;
    Payload data;
    TaskState state;
    uint8_t suspended;
    uint8_t submission_counted;
    uint8_t eviction_counted;
    uint8_t follower_counted;
};

template<typename Payload>
__forceinline__ __device__ void
reset_async_page_cache_task(AsyncTask<Payload>* task)
{
    *task = {};
    task->state = TaskState::Empty;
}

#endif
