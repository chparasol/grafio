#ifndef BAM_ASYNC_PAGE_CACHE_WINDOW_H
#define BAM_ASYNC_PAGE_CACHE_WINDOW_H

#include <cstdint>

#include <page_cache.h>

/* Shared continuation-window primitives for page-cache workloads. */
static constexpr uint32_t kMaxAsyncPageCacheWindow = 32;

enum AsyncPageCacheTaskState : uint8_t {
    ASYNC_PAGE_CACHE_TASK_EMPTY = 0,
    ASYNC_PAGE_CACHE_TASK_WAITING = 1,
    ASYNC_PAGE_CACHE_TASK_READY = 2,
};

struct AsyncPageCacheStats {
    unsigned long long submitted;
    unsigned long long eviction_writebacks;
    unsigned long long suspended;
    unsigned long long resumed;
    unsigned long long retries;
    unsigned long long duplicate_miss_joined;
    unsigned long long pending_rounds;
    unsigned long long ready_while_pending;
    unsigned long long errors;
    unsigned int max_pending_per_warp;
};

template<typename Payload>
struct AsyncPageCacheTask {
    PageCacheReadToken token;
    Payload payload;
    AsyncPageCacheTaskState state;
    uint8_t suspended;
    uint8_t submission_counted;
    uint8_t eviction_counted;
    uint8_t follower_counted;
};

template<typename Payload>
__forceinline__ __device__ void
reset_async_page_cache_task(AsyncPageCacheTask<Payload>* task)
{
    *task = {};
    task->state = ASYNC_PAGE_CACHE_TASK_EMPTY;
}

#endif
