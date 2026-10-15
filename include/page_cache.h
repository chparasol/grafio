#ifndef __PAGE_CACHE_H__
#define __PAGE_CACHE_H__

#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif


#include "util.h"
#include "host_util.h"
#include "page_cache_stats.h"
#include "gpu_ioring.h"
#include "nvm_types.h"
#include "nvm_util.h"
#include "buffer.h"
#include "ctrl.h"
#include <algorithm>
#include <iostream>
#include "nvm_parallel_queue.h"
#include "nvm_cmd.h"

#define FREE 2
// enum locality {HIGH_SPATIAL, LOW_SPATIAL, MEDIUM_SPATIAL};
// template <typname T>
// stryct array_t {
//   range_t<T>* ranges;
//   uint32_t n_ranges;

//   void add_range(start_idx, end_idx, locality l )
//   {
//   ranges.push_back(new range(star))
//   }
// }

// enum page_state {USE = 1U, USE_DIRTY = ((1U << 31) | 1), VALID_DIRTY = (1U << 31),
//     VALID = 0U, INVALID = (UINT_MAX & 0x7fffffff),
//     BUSY = ((UINT_MAX & 0x7fffffff)-1)};

enum data_dist_t {REPLICATE = 0, STRIPE = 1};

// #define USE (1ULL)
// #define VALID_DIRTY (1ULL << 31)
// #define USE_DIRTY (VALID_DIRTY | USE)
// #define VALID (0ULL)
// #define INVALID (0xffffffffULL)
// #define BUSY ((0xffffffffULL)-1)

#define ALL_CTRLS 0xffffffffffffffff

//broken
#define VALID_DIRTY (1ULL << 31)
#define USE_DIRTY (VALID_DIRTY | USE)

#define INVALID 0x00000000U
#define VALID   0x80000000U
#define BUSY    0x40000000U
#define DIRTY   0x20000000U
#define CNT_SHIFT (29ULL)
#define CNT_MASK 0x1fffffffU
#define VALID_MASK 0x7
#define BUSY_MASK 0xb
#define DISABLE_BUSY_ENABLE_VALID 0xc0000000U
#define DISABLE_BUSY_MASK 0xbfffffffU
#define NV_NB 0x00U
#define NV_B 0x01U
#define V_NB 0x02U
#define V_B 0x03U


struct page_cache_t;

struct page_cache_d_t;

/* Optional, sampled profiling context for the legacy blocking bam_ptr path.
 * A context is private to one sampled BFS warp.  The fields are updated only
 * on page transitions (not on every edge) and are therefore deliberately
 * separate from the always-on page-cache statistics. */
struct LegacyBlockingWarpProfile {
    unsigned long long miss_submit_cycles;
    unsigned long long remote_wait_cycles;
    unsigned long long coalesced_wait_cycles;
    unsigned long long first_blocking_edge;
};

enum page_cache_io_backend_t {
    PAGE_CACHE_IO_BACKEND_LOCAL_NVME = 0,
    PAGE_CACHE_IO_BACKEND_REMOTE_RING = 1
};

__device__ void read_data(page_cache_d_t* pc, QueuePair* qp, const uint64_t starting_lba, const uint64_t n_blocks, const unsigned long long pc_entry);
__device__ void write_data(page_cache_d_t* pc, QueuePair* qp, const uint64_t starting_lba, const uint64_t n_blocks, const unsigned long long pc_entry);
__device__ void access_data(page_cache_d_t* pc, QueuePair* qp, const uint64_t starting_lba, const uint64_t n_blocks, const unsigned long long pc_entry, const uint8_t opcode);

//typedef padded_struct_pc* page_states_t;


template <typename T>
struct range_t;

template<typename T>
struct array_d_t;

template <typename T>
struct range_d_t;

/*struct data_page_t {
  simt::atomic<uint64_t, simt::thread_scope_device>  state; //state
  //
  uint32_t offset;

  };
*/
typedef struct __align__(32) {
    simt::atomic<uint32_t, simt::thread_scope_device>  state; //state
                                                              //
    uint32_t offset;
    //uint8_t pad[32-4-4];

} __attribute__((aligned (32))) data_page_t;

typedef data_page_t* pages_t;

template<typename T>
struct returned_cache_page_t {
    T* addr;
    uint32_t size;
    uint32_t offset;

    T operator[](size_t i) const {
        if (i < size)
            return addr[i];
        else
            return 0;
    }

    T& operator[](size_t i) {
        if (i < size)
            return addr[i];
        else
            return addr[0];
    }
};
#define THREAD_ 0
#define SHARED_ 1
#define GLOBAL_ 2

//#ifdef __CUDACC__
#define TID ( (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)))
//#else
//#define TID 0
//#endif

//#ifdef __CUDACC__
#define BLKSIZE ( (blockDim.x * blockDim.y * blockDim.z) )
//#else
//#define BLKSIZE 1
//#endif

#ifdef __CUDACC__
#define SYNC (loc != THREAD_ ? __syncthreads() : (void)0)
#else
#define SYNC (void)0
#endif




#define INVALID_ 0x00000000
#define VALID_ 0x80000000
#define BUSY_ 0x40000000
#define CNT_MASK_ 0x3fffffff
#define INVALID_MASK_ 0x7fffffff
#define DISABLE_BUSY_MASK_ 0xbfffffff

template<simt::thread_scope _scope = simt::thread_scope_device>
struct tlb_entry {
    uint64_t global_id;
    simt::atomic<uint32_t, _scope> state;
    data_page_t* page = nullptr;

    __forceinline__
    __host__ __device__
    tlb_entry() { init(); }

    __forceinline__
    __host__ __device__
    void init() {
        global_id = 0;
        state.store(0, simt::memory_order_relaxed);
        page = nullptr;
    }

    __forceinline__
    __device__
    void release(const uint32_t count) {
//		    if (global_id == 515920192)
//			printf("--(2)st: %llx\tcount: %llu\n", (unsigned long long) state.load(simt::memory_order_relaxed), (unsigned long long) count);

        state.fetch_sub(count, simt::memory_order_release); }

    __forceinline__
    __device__
    void release() { if (page != nullptr)  {
//		    if (global_id == 515920192)
//			printf("--(1)st: %llx\tcount: %llu\n", (unsigned long long) state.load(simt::memory_order_relaxed), (unsigned long long) 1);

            page->state.fetch_sub(1, simt::memory_order_release); }}



};




template<typename T, size_t n = 32, simt::thread_scope _scope = simt::thread_scope_device, size_t loc = GLOBAL_>
struct tlb {
    tlb_entry<_scope> entries[n];
    array_d_t<T>* array = nullptr;

    __forceinline__
    __host__ __device__
    tlb() {}
/*
  __forceinline__
  __device__
  tlb(array_d_t<T>* a) { init(a); }
*/
    __forceinline__
    __device__
    void init(array_d_t<T>* a) {
        //SYNC;
//	__syncthreads();
        if (n) {
            size_t tid = TID;
            if (tid == 0)
                array = a;
            for (; tid < n; tid+=BLKSIZE)
                entries[tid].init();
        }

//	__syncthreads();
//        SYNC;

    }

    __forceinline__
    __device__
    void fini() {
        //      SYNC;
//	__syncthreads();

        if (n) {
            size_t tid = TID;
            for (; tid < n; tid+=BLKSIZE)
                entries[tid].release();
        }
//	__syncthreads();

//        SYNC;
    }

    __forceinline__
    __device__
    ~tlb() {  }

    __forceinline__
    __device__
    T* acquire(const size_t i, const size_t gid, size_t& start, size_t& end, range_d_t<T>* range, const size_t page_) {

        //size_t gid = array->get_page_gid(i);
        uint32_t lane = lane_id();
        size_t ent = gid % n;
        tlb_entry<_scope>* entry = entries + ent;
        uint32_t mask = __activemask();
        uint32_t eq_mask = __match_any_sync(mask, gid);
        eq_mask &= __match_any_sync(mask, (uint64_t)this);
        uint32_t master = __ffs(eq_mask) - 1;
        uint32_t count = __popc(eq_mask);
        uint64_t base_master, base;
        if (lane == master) {
            uint64_t c = 0;
            bool cont = false;
            uint32_t st;
            do {

                //lock;
                do {
                    st = entry->state.fetch_or(VALID_, simt::memory_order_acquire);
                    if ((st & VALID_) == 0)
                        break;
                    __nanosleep(100);
                } while (true);

                if ((entry->page != nullptr) && (gid == entry->global_id)) {
//		    if (gid == 515920192)
//			printf("++(1)st: %llx\tst&Val: %llx\tcount: %llu\n", (unsigned long long) st, (unsigned long long) (st & VALID_), (unsigned long long) count);

                    st += count;

                    base_master = (uint64_t) range->get_cache_page_addr(entry->page->offset);

                    entry->state.store(st, simt::memory_order_release);
                    break;
                }
                else if(((entry->page == nullptr)) || (((st & 0x3fffffff) == 0))) {
//		    if (gid == 515920192)
//			printf("++(2)st: %llx\tst&Val: %llx\tVal: %llx\tcount: %llu\n", (unsigned long long) st, (unsigned long long) (st & VALID_), (unsigned long long) VALID_, (unsigned long long) count);
//
                    if (entry->page != nullptr)
                        entry->page->state.fetch_sub(1, simt::memory_order_release);
                    data_page_t* page = nullptr;// = (data_page_t*)0xffffffffffffffff;
                    base_master = (uint64_t) array->acquire_page_(i, page, start, end, range, page_);
                    if (((uint64_t) page == 0xffffffffffffffff) || (page == nullptr))
                        printf("failure\n");
                    entry->page = page;
                    entry->global_id = gid;
                    st += count;
                    entry->state.store(st, simt::memory_order_release);
                    break;

                }
                else {
                    if (++c % 100000 == 0)
                        printf("c: %llu\ttid: %llu\twanted_gid: %llu\tgot_gid: %llu\tst: %llx\tst&0x7: %llx\n", (unsigned long long) c, (unsigned long long) (TID), (unsigned long long) gid, (unsigned long long) entry->global_id, (unsigned long long) st, (unsigned long long) (st & 0x7fffffff));
                    entry->state.store(st, simt::memory_order_relaxed);
                    __nanosleep(100);

                }

            } while(true);


        }

        base_master = __shfl_sync(eq_mask,  base_master, master);

        return (T*) base_master;

    }

    __forceinline__
    __device__
    void release(const size_t gid) {
        //size_t gid = array->get_page_gid(i);
        uint32_t lane = lane_id();
        uint32_t mask = __activemask();
        uint32_t eq_mask = __match_any_sync(mask, gid);
        eq_mask &= __match_any_sync(mask, (uint64_t)this);
        uint32_t master = __ffs(eq_mask) - 1;
        uint32_t count = __popc(eq_mask);

        size_t ent = gid % n;
        tlb_entry<_scope>* entry = entries + ent;
        if (lane == master)
            entry->release(count);
        __syncwarp(eq_mask);

    }

};

template<typename T, size_t n = 32, simt::thread_scope _scope = simt::thread_scope_device, size_t loc = GLOBAL_>
struct bam_ptr_tlb {
    tlb<T,n,_scope,loc>* tlb_ = nullptr;
    array_d_t<T>* array = nullptr;
    range_d_t<T>* range;
    size_t page;
    size_t start = 0;
    size_t end = 0;
    size_t gid = 0;
    //int64_t range_id = -1;
    T* addr = nullptr;

    __forceinline__
    __host__ __device__
    bam_ptr_tlb(array_d_t<T>* a, tlb<T,n,_scope,loc>* t) { init(a, t); }

    __forceinline__
    __device__
    ~bam_ptr_tlb() { fini(); }

    __forceinline__
    __host__ __device__
    void init(array_d_t<T>* a, tlb<T,n,_scope,loc>* t) { array = a; tlb_ = t; }

    __forceinline__
    __device__
    void fini(void) {
        if (addr) {

            tlb_->release(gid);
            addr = nullptr;
        }

    }

    __forceinline__
    __device__
    void update_page(const size_t i) {
        ////printf("++++acquire: i: %llu\tpage: %llu\tstart: %llu\tend: %llu\trange: %llu\n",
//            (unsigned long long) i, (unsigned long long) page, (unsigned long long) start, (unsigned long long) end, (unsigned long long) range_id);
        fini(); //destructor
        array->get_page_gid(i, range, page, gid);
        addr = (T*) tlb_->acquire(i, gid, start, end, range, page);
//        //printf("----acquire: i: %llu\tpage: %llu\tstart: %llu\tend: %llu\trange: %llu\n",
//            (unsigned long long) i, (unsigned long long) page, (unsigned long long) start, (unsigned long long) end, (unsigned long long) range_id);
    }

    __forceinline__
    __device__
    T operator[](const size_t i) const {
        if ((i < start) || (i >= end)) {
            update_page(i);
        }
        return addr[i-start];
    }

    __forceinline__
    __device__
    T& operator[](const size_t i) {
        if ((i < start) || (i >= end)) {
            update_page(i);
            range->mark_page_dirty(page);
        }
        return addr[i-start];
    }
};


template<typename T>
struct bam_ptr {
    data_page_t* page = nullptr;
    array_d_t<T>* array = nullptr;
    size_t start = 0;
    size_t end = 0;
    int64_t range_id = -1;
    T* addr = nullptr;
    LegacyBlockingWarpProfile* blocking_profile = nullptr;
    uint64_t profile_edge_end = 0;

    __forceinline__
    __host__ __device__
    bam_ptr(array_d_t<T>* a) { init(a); }

    __forceinline__
    __host__ __device__
    bam_ptr(array_d_t<T>* a, LegacyBlockingWarpProfile* profile,
            uint64_t edge_end) {
        init(a);
        blocking_profile = profile;
        profile_edge_end = edge_end;
    }

    __forceinline__
    __host__ __device__
    ~bam_ptr() { fini(); }

    __forceinline__
    __host__ __device__
    void init(array_d_t<T>* a) { array = a; }

    __forceinline__
    __host__ __device__
    void fini(void) {
        if (page) {
            array->release_page(page, range_id, start);
            page = nullptr;
        }

    }

    __forceinline__
    __host__ __device__
    T* update_page(const size_t i) {
        ////printf("++++acquire: i: %llu\tpage: %llu\tstart: %llu\tend: %llu\trange: %llu\n",
//            (unsigned long long) i, (unsigned long long) page, (unsigned long long) start, (unsigned long long) end, (unsigned long long) range_id);
        fini(); //destructor
        addr = (T*) array->acquire_page(i, page, start, end, range_id,
                                        blocking_profile, i,
                                        profile_edge_end);
//        //printf("----acquire: i: %llu\tpage: %llu\tstart: %llu\tend: %llu\trange: %llu\n",
//            (unsigned long long) i, (unsigned long long) page, (unsigned long long) start, (unsigned long long) end, (unsigned long long) range_id);
        return addr;
    }

    __forceinline__
    __host__ __device__
    T read(const size_t i) {
        if ((i < start) || (i >= end)) {
            update_page(i);
        }
        return addr[i-start];
    }

    __forceinline__
    __host__ __device__
    T operator[](const size_t i) const {
        if ((i < start) || (i >= end)) {
           T* tmpaddr =  update_page(i);
        }
        return addr[i-start];
    }
    
    __host__ __device__
    T* memref(size_t i) {
        T* ret_; 
        if ((i < start) || (i >= end)) {
           ret_ =  update_page(i);
        }
        return ret_;
    }


    __forceinline__
    __host__ __device__
    T& operator[](const size_t i) {
        if ((i < start) || (i >= end)) {
            update_page(i);
            page->state.fetch_or(DIRTY, simt::memory_order_relaxed);
        }
        return addr[i-start];
    }
};

typedef struct __align__(32) {
    simt::atomic<uint32_t, simt::thread_scope_device>  page_take_lock; //state
    //
    uint64_t page_translation;
    uint8_t pad[32-8];

} __attribute__((aligned (32))) cache_page_t;
/*
  struct cache_page_t {
  simt::atomic<uint32_t, simt::thread_scope_device>  page_take_lock;
  uint32_t  page_translation;
  uint8_t   range_id;
  };
*/
struct page_cache_d_t {
    uint8_t* base_addr;
    uint64_t page_size;
    uint64_t page_size_minus_1;
    uint64_t page_size_log;
    uint64_t n_pages;
    uint64_t n_pages_minus_1;
    cache_page_t* cache_pages;
    //uint32_t* page_translation;         //len = num of pages in cache
    //padded_struct_pc* page_translation;         //len = num of pages in cache
    //padded_struct_pc* page_take_lock;      //len = num of pages in cache
    padded_struct_pc* page_ticket;
    uint64_t* prp1;                  //len = num of pages in cache
    uint64_t* prp2;                  //len = num of pages in cache if page_size = ctrl.page_size *2
    //uint64_t* prp_list;              //len = num of pages in cache if page_size > ctrl.page_size *2
    uint64_t    ctrl_page_size;
    uint64_t  range_cap;
    //uint64_t  range_count;
    pages_t*   ranges;
    pages_t*   h_ranges;
    uint64_t n_ranges;
    uint64_t n_ranges_bits;
    uint64_t n_ranges_mask;
    uint64_t n_cachelines_for_states;

    uint64_t* ranges_page_starts;
    data_dist_t* ranges_dists;
    simt::atomic<uint64_t, simt::thread_scope_device>* ctrl_counter;

    simt::atomic<uint64_t, simt::thread_scope_device>* q_head;
    simt::atomic<uint64_t, simt::thread_scope_device>* q_tail;
    simt::atomic<uint64_t, simt::thread_scope_device>* q_lock;
    simt::atomic<uint64_t, simt::thread_scope_device>* extra_reads;

    Controller** d_ctrls;
    uint64_t n_ctrls;
    bool prps;
    uint32_t io_backend;
    uint32_t remote_namespace_id;
    uint32_t remote_namespace_count;
    uint32_t remote_configured_queue_pair_count;
    uint64_t remote_namespace_num_sectors;
    uint32_t remote_buffer_id;
    uint32_t remote_queue_pair_count;
    uint32_t remote_flags;
    uint32_t local_sector_size;
    uint32_t remote_sector_size;
    GpuRingView* remote_request_rings;
    GpuRingView* remote_completion_rings;
    GpuRingView* remote_bounce_ack_rings;
    GpuBounceCopyJob* remote_bounce_jobs;
    uint32_t remote_bounce_job_count;
    uint32_t* remote_bounce_worker_blocks_done;
    GpuRemoteQueueStatus* remote_queue_status;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_tag_counter;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_queue_locks;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_completion_locks;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_completion_slot_tags;
    GpuCompletionDesc* remote_completion_slots;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_direct_completion_generations;
    GpuCompletionDesc* remote_direct_completion_slots;
    uint64_t remote_direct_completion_slot_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_issue_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_read_issue_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_write_issue_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_other_issue_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_issue_count_per_queue;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_try_finish_pending_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_retry_eagain_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_submit_lock_eagain_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_submit_lock_eagain_count_per_queue;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_submit_batch_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_submit_batch_request_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_request_ring_full_eagain_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_completion_status_eagain_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_mailbox_hit_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_mailbox_fallback_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_progress_call_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_progress_pop_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_progress_empty_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_progress_lock_busy_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_progress_gate_skip_count;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_progress_quiet_until;
    simt::atomic<uint64_t, simt::thread_scope_device>* remote_progress_owner_tags;
    /* BaM-NoF motivation profiling. These counters are disabled when null. */
    simt::atomic<uint64_t, simt::thread_scope_device>* legacy_submit_retry_cycles;
    simt::atomic<uint64_t, simt::thread_scope_device>* legacy_wait_poll_cycles;
    simt::atomic<uint64_t, simt::thread_scope_device>* legacy_unique_page_fills;
    simt::atomic<uint64_t, simt::thread_scope_device>* legacy_repeated_page_fills;
    simt::atomic<uint64_t, simt::thread_scope_device>* legacy_cache_evictions;
    simt::atomic<uint64_t, simt::thread_scope_device>* legacy_pending_polls;
    simt::atomic<uint64_t, simt::thread_scope_device>* legacy_busy_page_wait_events;
    simt::atomic<uint64_t, simt::thread_scope_device>* legacy_dirty_eviction_writebacks;
    simt::atomic<uint32_t, simt::thread_scope_device>* legacy_fill_bitmap;
    uint64_t legacy_fill_bitmap_words;
    uint32_t remote_queue_lock_capacity;
    uint32_t remote_completion_slot_count;
    uint64_t remote_progress_watchdog_cycles;

    uint64_t n_blocks_per_page;

    __forceinline__
    __device__
    cache_page_t* get_cache_page(const uint32_t page) const;

    __forceinline__
    __device__
    uint32_t find_slot(uint64_t address, uint64_t range_id, const uint32_t queue_);

    __forceinline__
    __device__
    int try_find_slot_async(uint64_t address,
                            uint64_t range_id,
                            uint32_t* page_out,
                            uint64_t* victim_range_out,
                            uint64_t* victim_page_out,
                            bool* victim_dirty_out,
                            bool* slot_lock_held_out);


};

struct PageCacheRemoteRequest {
    uint32_t remote_queue;
    uint8_t opcode;
    bool direct_completion;
    uint64_t starting_lba;
    uint64_t n_blocks;
    unsigned long long pc_entry;
    uint64_t user_tag;
    uint64_t completion_context;
    uint64_t completion_generation;
};

enum PageCacheReadStatus : uint32_t {
    PAGE_CACHE_READ_READY = 0,
    PAGE_CACHE_READ_PENDING = 1,
    PAGE_CACHE_READ_RETRY = 2,
    PAGE_CACHE_READ_ERROR = 3,
};

enum PageCacheReadPhase : uint32_t {
    PAGE_CACHE_READ_PHASE_NONE = 0,
    PAGE_CACHE_READ_PHASE_NEEDS_SUBMIT = 1,
    PAGE_CACHE_READ_PHASE_IN_FLIGHT = 2,
    PAGE_CACHE_READ_PHASE_FOLLOWER = 3,
    PAGE_CACHE_READ_PHASE_READY = 4,
    PAGE_CACHE_READ_PHASE_ERROR = 5,
    PAGE_CACHE_READ_PHASE_EVICT_NEEDS_SUBMIT = 6,
    PAGE_CACHE_READ_PHASE_EVICT_IN_FLIGHT = 7,
};

/*
 * A cache-access token describes one suspended read or write operation.  The
 * application still owns the continuation (request id, loop position and
 * intermediate values) that says where computation resumes after READY.
 */
struct PageCacheReadToken {
    PageCacheRemoteRequest request;
    uint64_t logical_page;
    uint64_t range_id;
    uint32_t cache_slot;
    uint32_t queue_hint;
    uint32_t phase;
    int32_t error;
    uint64_t victim_page;
    uint64_t victim_range;
    bool pin_held;
    bool owner;
    bool write;
    bool cache_slot_lock_held;
    bool victim_writeback_done;
    bool logical_access_counted;
    bool logical_miss_counted;
};

struct PageCacheRemoteDebugCounters {
    uint64_t issue_count;
    uint64_t read_issue_count;
    uint64_t write_issue_count;
    uint64_t other_issue_count;
    uint64_t try_finish_pending_count;
    uint64_t retry_eagain_count;
    uint64_t submit_lock_eagain_count;
    uint64_t submit_batch_count;
    uint64_t submit_batch_request_count;
    uint64_t request_ring_full_eagain_count;
    uint64_t completion_status_eagain_count;
    uint64_t mailbox_hit_count;
    uint64_t mailbox_fallback_count;
    uint64_t progress_call_count;
    uint64_t progress_pop_count;
    uint64_t progress_empty_count;
    uint64_t progress_lock_busy_count;
    uint64_t progress_gate_skip_count;
};

struct RemotePageCacheConfig {
    uint32_t sector_size;
    uint32_t queue_count;
    uint32_t max_outstanding;
    uint32_t namespace_id;
    uint32_t namespace_count;
    uint64_t namespace_num_sectors;
};

/* Bounce completion polling must leave progress windows for concurrent H2D. */
static constexpr uint32_t PAGE_CACHE_REMOTE_F_BOUNCE_COPY = 1u << 0;
static constexpr uint32_t PAGE_CACHE_REMOTE_F_COOPERATIVE_BOUNCE = 1u << 1;

__forceinline__
__device__
uint32_t page_cache_remote_poll_sleep_cycles(const page_cache_d_t* pc,
                                             uint32_t cycles) {
    if (pc != nullptr && (pc->remote_flags & PAGE_CACHE_REMOTE_F_BOUNCE_COPY) != 0) {
        uint64_t scaled = (uint64_t)cycles << 10;
        if (scaled < 32768u) {
            scaled = 32768u;
        }
        if (scaled > 1048576u) {
            scaled = 1048576u;
        }
        return (uint32_t)scaled;
    }
    return cycles;
}

__forceinline__
__device__
bool page_cache_uses_remote_ring(const page_cache_d_t* pc) {
    return pc->io_backend == PAGE_CACHE_IO_BACKEND_REMOTE_RING;
}

__forceinline__
__device__
uint64_t page_cache_backing_target_count(const page_cache_d_t* pc) {
    return page_cache_uses_remote_ring(pc) ? pc->remote_namespace_count : pc->n_ctrls;
}

__forceinline__
__device__
void page_cache_remote_debug_inc(simt::atomic<uint64_t, simt::thread_scope_device>* counter) {
    if (counter != nullptr) {
        counter->fetch_add(1, simt::memory_order_relaxed);
    }
}

/* Count submitted remote commands by opcode.  The total remains for
 * compatibility, but consumers must use the typed counters when interpreting
 * read traffic versus eviction/writeback traffic. */
__forceinline__
__device__
void page_cache_remote_debug_record_issue(page_cache_d_t* pc,
                                          const uint8_t opcode) {
    page_cache_remote_debug_inc(pc->remote_issue_count);
    if (opcode == BAM_NVMF_OP_READ) {
        page_cache_remote_debug_inc(pc->remote_read_issue_count);
    } else if (opcode == BAM_NVMF_OP_WRITE) {
        page_cache_remote_debug_inc(pc->remote_write_issue_count);
    } else {
        page_cache_remote_debug_inc(pc->remote_other_issue_count);
    }
}

__forceinline__
__device__
void page_cache_remote_debug_add(
    simt::atomic<uint64_t, simt::thread_scope_device>* counter,
    const uint64_t value) {
    if (counter != nullptr) {
        counter->fetch_add(value, simt::memory_order_relaxed);
    }
}

__forceinline__
__device__
bool page_cache_remote_progress_completion_queue(page_cache_d_t* pc,
                                                 const uint32_t remote_queue,
                                                 const uint32_t budget,
                                                 const uint64_t owner_tag);

__forceinline__
__device__
uint64_t page_cache_mix64(uint64_t value);

__forceinline__
__device__
void page_cache_remote_set_progress_quiet_until(page_cache_d_t* pc,
                                                const uint32_t remote_queue,
                                                const uint64_t target_clock) {
    if (pc == nullptr ||
        pc->remote_progress_quiet_until == nullptr ||
        remote_queue >= pc->remote_queue_pair_count) {
        return;
    }

    uint64_t current = pc->remote_progress_quiet_until[remote_queue].load(simt::memory_order_relaxed);
    if (target_clock > current) {
        pc->remote_progress_quiet_until[remote_queue].store(target_clock, simt::memory_order_relaxed);
    }
}

__forceinline__
__device__
bool page_cache_remote_try_acquire_progress_owner(page_cache_d_t* pc,
                                                  const uint32_t remote_queue,
                                                  const uint64_t owner_tag) {
    uint64_t expected = 0;
    uint64_t current;

    if (pc == nullptr ||
        pc->remote_progress_owner_tags == nullptr ||
        remote_queue >= pc->remote_queue_pair_count ||
        owner_tag == 0) {
        return true;
    }

    current = pc->remote_progress_owner_tags[remote_queue].load(simt::memory_order_relaxed);
    if (current == owner_tag) {
        return true;
    }

    if (current != 0) {
        return false;
    }

    return pc->remote_progress_owner_tags[remote_queue].compare_exchange_weak(
        expected,
        owner_tag,
        simt::memory_order_acquire,
        simt::memory_order_relaxed);
}

__forceinline__
__device__
uint64_t page_cache_remote_load_progress_owner_tag(const page_cache_d_t* pc,
                                                   const uint32_t remote_queue) {
    if (pc == nullptr ||
        pc->remote_progress_owner_tags == nullptr ||
        remote_queue >= pc->remote_queue_pair_count) {
        return 0;
    }

    return pc->remote_progress_owner_tags[remote_queue].load(simt::memory_order_relaxed);
}

__forceinline__
__device__
void page_cache_remote_release_progress_owner(page_cache_d_t* pc,
                                              const uint32_t remote_queue,
                                              const uint64_t owner_tag) {
    uint64_t current;

    if (pc == nullptr ||
        pc->remote_progress_owner_tags == nullptr ||
        remote_queue >= pc->remote_queue_pair_count ||
        owner_tag == 0) {
        return;
    }

    current = pc->remote_progress_owner_tags[remote_queue].load(simt::memory_order_relaxed);
    if (current == owner_tag) {
        pc->remote_progress_owner_tags[remote_queue].store(0, simt::memory_order_release);
    }
}

__forceinline__
__device__
uint64_t page_cache_remote_progress_thread_tag() {
#if defined(__CUDA_ARCH__)
    uint64_t block_linear =
        ((uint64_t)blockIdx.z * (uint64_t)gridDim.y + (uint64_t)blockIdx.y) * (uint64_t)gridDim.x +
        (uint64_t)blockIdx.x;
    return block_linear * (uint64_t)BLKSIZE + (uint64_t)TID + 1ULL;
#else
    return 1ULL;
#endif
}

__forceinline__
__device__
uint64_t page_cache_remote_progress_poller_tag(const page_cache_d_t* pc,
                                               const uint32_t remote_queue) {
    uint64_t tag = page_cache_remote_progress_thread_tag();

    (void)pc;
    tag ^= ((uint64_t)remote_queue + 1ULL) * 0x9e3779b97f4a7c15ULL;
    tag = page_cache_mix64(tag);
    if (tag == 0) {
        tag = (uint64_t)remote_queue + 1ULL;
    }
    return tag;
}

__forceinline__
__device__
bool page_cache_remote_progress_completion_queue_with_transient_owner(page_cache_d_t* pc,
                                                                     const uint32_t remote_queue,
                                                                     const uint32_t budget,
                                                                     const uint64_t owner_tag) {
    bool progressed;

    if (!page_cache_remote_try_acquire_progress_owner(pc, remote_queue, owner_tag)) {
        return false;
    }

    progressed = page_cache_remote_progress_completion_queue(pc,
                                                             remote_queue,
                                                             budget,
                                                             owner_tag);
    page_cache_remote_release_progress_owner(pc, remote_queue, owner_tag);
    return progressed;
}

__forceinline__
__device__
uint32_t page_cache_remote_queue(const page_cache_d_t* pc, const uint32_t queue_index) {
    return queue_index % pc->remote_queue_pair_count;
}

__forceinline__
__device__
uint32_t page_cache_remote_retry_queue(const page_cache_d_t* pc,
                                       const uint64_t hash_key,
                                       const uint32_t retry_index) {
    uint32_t queue_count;
    uint64_t mixed;

    if (pc == nullptr || pc->remote_queue_pair_count == 0) {
        return 0;
    }

    queue_count = pc->remote_queue_pair_count;
    if (queue_count == 1) {
        return 0;
    }

    mixed = page_cache_mix64(hash_key ^ ((uint64_t)retry_index * 0x9e3779b97f4a7c15ULL));
    return (uint32_t)(mixed % queue_count);
}

__forceinline__
__device__
uint32_t page_cache_remote_queue_state(const page_cache_d_t* pc,
                                       const uint32_t remote_queue) {
    if (pc == nullptr || pc->remote_queue_status == nullptr) {
        /* Preserve compatibility with callers that provide rings directly. */
        return BAM_NVMF_REMOTE_QUEUE_RUNNING;
    }

    volatile const GpuRemoteQueueStatus* status =
        &pc->remote_queue_status[remote_queue];
    return status->state;
}

__forceinline__
__device__
int page_cache_remote_queue_error(const page_cache_d_t* pc,
                                  const uint32_t remote_queue) {
    uint32_t state = page_cache_remote_queue_state(pc, remote_queue);

    if (state == BAM_NVMF_REMOTE_QUEUE_RUNNING ||
        state == BAM_NVMF_REMOTE_QUEUE_DRAINING) {
        return 0;
    }

    volatile const GpuRemoteQueueStatus* status =
        &pc->remote_queue_status[remote_queue];
    int rc = status->service_error;
    return rc != 0 ? rc : -ESHUTDOWN;
}

__forceinline__
__device__
uint64_t page_cache_mix64(uint64_t value) {
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdULL;
    value ^= value >> 33;
    value *= 0xc4ceb9fe1a85ec53ULL;
    value ^= value >> 33;
    return value;
}

__forceinline__
__device__
uint32_t page_cache_select_backing_target(page_cache_d_t* pc) {
    if (page_cache_uses_remote_ring(pc)) {
        /* The current remote service binds every QPair to one namespace. */
        return 0;
    }

    return (uint32_t)(pc->ctrl_counter->fetch_add(1, simt::memory_order_relaxed) %
                      pc->n_ctrls);
}

__forceinline__
__device__
uint32_t page_cache_select_queue(const page_cache_d_t* pc,
                                 const uint32_t ctrl_index,
                                 const uint64_t hash_key) {
    uint32_t n_qps = page_cache_uses_remote_ring(pc) ?
        pc->remote_queue_pair_count : pc->d_ctrls[ctrl_index]->n_qps;
    uint64_t mixed;

    if (n_qps <= 1) {
        return 0;
    }

    mixed = hash_key;
    mixed ^= ((uint64_t)get_smid() << 32);
    mixed ^= (uint64_t)warp_id();
    mixed = page_cache_mix64(mixed);
    return (uint32_t)(mixed % n_qps);
}

__forceinline__
__device__
uint64_t page_cache_remote_byte_size(const page_cache_d_t* pc, const uint64_t n_blocks) {
    return n_blocks * pc->remote_sector_size;
}

__forceinline__
__device__
void page_cache_remote_fail(const char* reason,
                            const uint32_t queue_index,
                            const uint8_t opcode,
                            const uint64_t starting_lba,
                            const uint64_t n_blocks,
                            const unsigned long long pc_entry,
                            const int status_code);

__forceinline__
__device__
bool page_cache_remote_progress_completion_queue(page_cache_d_t* pc,
                                                 const uint32_t remote_queue,
                                                 const uint32_t budget,
                                                 const uint64_t owner_tag);

__forceinline__
__device__
uint32_t page_cache_remote_completion_slot_index(const page_cache_d_t* pc,
                                                 const uint32_t remote_queue,
                                                 const uint32_t slot_index) {
    return (remote_queue * pc->remote_completion_slot_count) + slot_index;
}

__forceinline__
__device__
bool page_cache_remote_take_lock(simt::atomic<uint64_t, simt::thread_scope_device>* lock) {
    uint64_t lock_value = lock->fetch_or(1, simt::memory_order_acquire);
    return lock_value == 0;
}

__forceinline__
__device__
void page_cache_remote_release_lock(simt::atomic<uint64_t, simt::thread_scope_device>* lock) {
    lock->store(0, simt::memory_order_release);
}

__forceinline__
__device__
uint32_t page_cache_remote_secondary_completion_slot_start(const page_cache_d_t* pc,
                                                           const uint64_t user_tag) {
    return (uint32_t)(page_cache_mix64(user_tag ^ 0x9e3779b97f4a7c15ULL) %
                      pc->remote_completion_slot_count);
}

__forceinline__
__device__
bool page_cache_remote_try_read_completion_slot_window(const page_cache_d_t* pc,
                                                       const uint32_t remote_queue,
                                                       const uint64_t user_tag,
                                                       const uint32_t start_slot,
                                                       const uint32_t probe_count,
                                                       GpuCompletionDesc* completion) {
    uint32_t limit = probe_count < pc->remote_completion_slot_count ?
        probe_count : pc->remote_completion_slot_count;

    for (uint32_t i = 0; i < limit; ++i) {
        uint32_t slot = (start_slot + i) % pc->remote_completion_slot_count;
        uint32_t slot_index = page_cache_remote_completion_slot_index(pc, remote_queue, slot);
        uint64_t slot_tag = pc->remote_completion_slot_tags[slot_index].load(simt::memory_order_acquire);

        if (slot_tag != user_tag) {
            continue;
        }

        __threadfence_system();
        *completion = pc->remote_completion_slots[slot_index];
        pc->remote_completion_slot_tags[slot_index].store(0, simt::memory_order_release);
        return true;
    }

    return false;
}

__forceinline__
__device__
bool page_cache_remote_try_read_completion_slot(const page_cache_d_t* pc,
                                                const uint32_t remote_queue,
                                                const uint64_t user_tag,
                                                GpuCompletionDesc* completion) {
    uint32_t start_slot = (uint32_t)(page_cache_mix64(user_tag) % pc->remote_completion_slot_count);
    uint32_t secondary_slot = page_cache_remote_secondary_completion_slot_start(pc, user_tag);
    constexpr uint32_t kMailboxProbeWindow = 16;

    if (page_cache_remote_try_read_completion_slot_window(pc,
                                                          remote_queue,
                                                          user_tag,
                                                          start_slot,
                                                          kMailboxProbeWindow,
                                                          completion)) {
        page_cache_remote_debug_inc(pc->remote_mailbox_hit_count);
        return true;
    }

    if (kMailboxProbeWindow < pc->remote_completion_slot_count &&
        secondary_slot != start_slot &&
        page_cache_remote_try_read_completion_slot_window(pc,
                                                          remote_queue,
                                                          user_tag,
                                                          secondary_slot,
                                                          kMailboxProbeWindow,
                                                          completion)) {
        page_cache_remote_debug_inc(pc->remote_mailbox_fallback_count);
        return true;
    }

    if (kMailboxProbeWindow < pc->remote_completion_slot_count) {
        bool hit = page_cache_remote_try_read_completion_slot_window(pc,
                                                                     remote_queue,
                                                                     user_tag,
                                                                     start_slot,
                                                                     pc->remote_completion_slot_count,
                                                                     completion);
        if (hit) {
            page_cache_remote_debug_inc(pc->remote_mailbox_fallback_count);
        }
        return hit;
    }

    return false;
}

__forceinline__
__device__
bool page_cache_remote_try_read_direct_completion(const page_cache_d_t* pc,
                                                  const uint64_t completion_context,
                                                  const uint64_t completion_generation,
                                                  GpuCompletionDesc* completion) {
    if (pc == nullptr || completion == nullptr || completion_generation == 0 ||
        pc->remote_direct_completion_generations == nullptr ||
        pc->remote_direct_completion_slots == nullptr ||
        completion_context >= pc->remote_direct_completion_slot_count) {
        return false;
    }

    uint64_t published_generation =
        pc->remote_direct_completion_generations[completion_context].load(
            simt::memory_order_acquire);
    if (published_generation != completion_generation) {
        return false;
    }

    __threadfence_system();
    *completion = pc->remote_direct_completion_slots[completion_context];
    pc->remote_direct_completion_generations[completion_context].store(
        0, simt::memory_order_release);
    return true;
}

__forceinline__
__device__
int page_cache_remote_store_direct_completion(const page_cache_d_t* pc,
                                              const GpuCompletionDesc* completion) {
    constexpr uint64_t kDirectCompletionReserved = ~0ULL;

    if (pc == nullptr || completion == nullptr ||
        pc->remote_direct_completion_generations == nullptr ||
        pc->remote_direct_completion_slots == nullptr ||
        (completion->flags & BAM_NVMF_CPL_F_DIRECT_COMPLETION) == 0 ||
        completion->user_tag == 0 ||
        completion->reserved0 >= pc->remote_direct_completion_slot_count) {
        return -EINVAL;
    }

    const uint64_t completion_context = completion->reserved0;
    uint64_t expected = 0;
    for (;;) {
        if (pc->remote_direct_completion_generations[completion_context]
                .compare_exchange_weak(expected,
                                       kDirectCompletionReserved,
                                       simt::memory_order_acquire,
                                       simt::memory_order_relaxed)) {
            break;
        }
        if (expected != 0) {
            return -EBUSY;
        }
        expected = 0;
    }

    pc->remote_direct_completion_slots[completion_context] = *completion;
    __threadfence_system();
    pc->remote_direct_completion_generations[completion_context].store(
        completion->user_tag, simt::memory_order_release);
    return 0;
}

__forceinline__
__device__
int page_cache_remote_store_completion_slot_window(const page_cache_d_t* pc,
                                                   const uint32_t remote_queue,
                                                   const GpuCompletionDesc* completion,
                                                   const uint32_t start_slot,
                                                   const uint32_t probe_count) {
    uint32_t limit = probe_count < pc->remote_completion_slot_count ?
        probe_count : pc->remote_completion_slot_count;

    for (uint32_t i = 0; i < limit; ++i) {
        uint32_t slot = (start_slot + i) % pc->remote_completion_slot_count;
        uint32_t slot_index = page_cache_remote_completion_slot_index(pc, remote_queue, slot);
        uint64_t slot_tag = pc->remote_completion_slot_tags[slot_index].load(simt::memory_order_acquire);

        if (slot_tag != 0) {
            continue;
        }

        uint64_t expected = 0;
        constexpr uint64_t kCompletionSlotReserved = ~0ULL;
        if (!pc->remote_completion_slot_tags[slot_index].compare_exchange_weak(
                expected,
                kCompletionSlotReserved,
                simt::memory_order_acquire,
                simt::memory_order_relaxed)) {
            continue;
        }

        pc->remote_completion_slots[slot_index] = *completion;
        __threadfence_system();
        pc->remote_completion_slot_tags[slot_index].store(completion->user_tag, simt::memory_order_release);
        return 0;
    }

    return -ENOSPC;
}

__forceinline__
__device__
int page_cache_remote_store_completion_slot(const page_cache_d_t* pc,
                                            const uint32_t remote_queue,
                                            const GpuCompletionDesc* completion) {
    uint32_t start_slot = (uint32_t)(page_cache_mix64(completion->user_tag) % pc->remote_completion_slot_count);
    uint32_t secondary_slot =
        page_cache_remote_secondary_completion_slot_start(pc, completion->user_tag);
    constexpr uint32_t kMailboxProbeWindow = 16;
    int rc = page_cache_remote_store_completion_slot_window(pc,
                                                            remote_queue,
                                                            completion,
                                                            start_slot,
                                                            kMailboxProbeWindow);
    if (rc == 0) {
        return 0;
    }

    if (kMailboxProbeWindow < pc->remote_completion_slot_count &&
        secondary_slot != start_slot) {
        rc = page_cache_remote_store_completion_slot_window(pc,
                                                            remote_queue,
                                                            completion,
                                                            secondary_slot,
                                                            kMailboxProbeWindow);
        if (rc == 0) {
            return 0;
        }
    }

    if (kMailboxProbeWindow < pc->remote_completion_slot_count) {
        return page_cache_remote_store_completion_slot_window(pc,
                                                              remote_queue,
                                                              completion,
                                                              start_slot,
                                                              pc->remote_completion_slot_count);
    }

    return rc;
}

__forceinline__
__device__
void page_cache_remote_store_completion_slot_blocking(page_cache_d_t* pc,
                                                      const uint32_t remote_queue,
                                                      const uint32_t queue_index,
                                                      const uint8_t opcode,
                                                      const uint64_t starting_lba,
                                                      const uint64_t n_blocks,
                                                      const unsigned long long pc_entry,
                                                      const GpuCompletionDesc* completion,
                                                      const uint64_t owner_tag) {
    int rc;
    bool owner_released = false;
#if defined(__CUDA_ARCH__)
    uint64_t watchdog_last_clock = clock64();
    uint32_t watchdog_last_consumer =
        pc->remote_completion_rings[remote_queue].state->consumer_index;
#endif

    for (;;) {
        rc = page_cache_remote_store_completion_slot(pc, remote_queue, completion);
        if (rc == 0) {
            return;
        }

        if (rc != -ENOSPC) {
            page_cache_remote_fail("page_cache_remote_store_completion_slot failed",
                                   queue_index, opcode, starting_lba, n_blocks, pc_entry, rc);
            return;
        }

        /*
         * A full mailbox can only be relieved by request threads.  Never wait
         * for those followers while still advertising this thread as their
         * progress owner: that is the owner/mailbox circular wait which used
         * to wedge every remote queue once all mailboxes filled.
         */
        if (!owner_released && owner_tag != 0) {
            page_cache_remote_release_progress_owner(pc, remote_queue, owner_tag);
            owner_released = true;
        }

        rc = page_cache_remote_queue_error(pc, remote_queue);
        if (rc != 0) {
            page_cache_remote_fail("remote service stopped while storing completion",
                                   queue_index, opcode, starting_lba, n_blocks, pc_entry, rc);
            return;
        }

        if (page_cache_remote_queue_state(pc, remote_queue) ==
            BAM_NVMF_REMOTE_QUEUE_DRAINING) {
            volatile const GpuRemoteQueueStatus* status =
                &pc->remote_queue_status[remote_queue];
            rc = status->service_error != 0 ? status->service_error : -EIO;
            page_cache_remote_fail("remote service draining while storing completion",
                                   queue_index, opcode, starting_lba, n_blocks, pc_entry, rc);
            return;
        }

#if defined(__CUDA_ARCH__)
        if (pc->remote_progress_watchdog_cycles != 0) {
            uint64_t now = clock64();
            uint32_t consumer =
                pc->remote_completion_rings[remote_queue].state->consumer_index;

            if (consumer != watchdog_last_consumer) {
                watchdog_last_consumer = consumer;
                watchdog_last_clock = now;
            } else if (now - watchdog_last_clock >= pc->remote_progress_watchdog_cycles) {
                uint32_t occupied = 0;
                uint32_t producer =
                    pc->remote_completion_rings[remote_queue].state->producer_index;
                uint64_t progress_pop_count = pc->remote_progress_pop_count != nullptr ?
                    pc->remote_progress_pop_count->load(simt::memory_order_relaxed) : 0;
                uint64_t current_owner =
                    page_cache_remote_load_progress_owner_tag(pc, remote_queue);

                for (uint32_t slot = 0; slot < pc->remote_completion_slot_count; ++slot) {
                    uint32_t slot_index =
                        page_cache_remote_completion_slot_index(pc, remote_queue, slot);
                    if (pc->remote_completion_slot_tags[slot_index].load(
                            simt::memory_order_relaxed) != 0) {
                        occupied++;
                    }
                }

                printf("Remote completion watchdog: queue=%u ring_producer=%u "
                       "ring_consumer=%u mailbox_occupied=%u mailbox_slots=%u "
                       "owner=%llu progress_pop_count=%llu\n",
                       (unsigned int)remote_queue,
                       (unsigned int)producer,
                       (unsigned int)consumer,
                       (unsigned int)occupied,
                       (unsigned int)pc->remote_completion_slot_count,
                       (unsigned long long)current_owner,
                       (unsigned long long)progress_pop_count);
                page_cache_remote_fail("completion mailbox made no progress",
                                       queue_index,
                                       opcode,
                                       starting_lba,
                                       n_blocks,
                                       pc_entry,
                                       -ETIMEDOUT);
                return;
            }
        }

        __nanosleep(64);
#elif defined(__CUDACC__)
        __nanosleep(64);
#endif
    }
}

__forceinline__
__device__
void page_cache_remote_route_completion(page_cache_d_t* pc,
                                        const uint32_t remote_queue,
                                        const uint32_t queue_index,
                                        const uint8_t opcode,
                                        const uint64_t starting_lba,
                                        const uint64_t n_blocks,
                                        const unsigned long long pc_entry,
                                        const GpuCompletionDesc* completion,
                                        const uint64_t owner_tag) {
    if ((completion->flags & BAM_NVMF_CPL_F_DIRECT_COMPLETION) != 0) {
        int rc = page_cache_remote_store_direct_completion(pc, completion);
        if (rc != 0) {
            page_cache_remote_fail("direct completion publication failed",
                                   queue_index,
                                   opcode,
                                   starting_lba,
                                   n_blocks,
                                   pc_entry,
                                   rc);
        }
        return;
    }

    page_cache_remote_store_completion_slot_blocking(pc,
                                                     remote_queue,
                                                     queue_index,
                                                     opcode,
                                                     starting_lba,
                                                     n_blocks,
                                                     pc_entry,
                                                     completion,
                                                     owner_tag);
}

__forceinline__
__device__
bool page_cache_remote_progress_completion_queue(page_cache_d_t* pc,
                                                 const uint32_t remote_queue,
                                                 const uint32_t budget,
                                                 const uint64_t owner_tag) {
    GpuRingView* completion_ring;
    simt::atomic<uint64_t, simt::thread_scope_device>* completion_lock;
    bool popped_any = false;

    if (pc == nullptr ||
        !page_cache_uses_remote_ring(pc) ||
        pc->remote_completion_rings == nullptr ||
        pc->remote_completion_locks == nullptr ||
        pc->remote_completion_slot_tags == nullptr ||
        pc->remote_completion_slots == nullptr ||
        remote_queue >= pc->remote_queue_pair_count ||
        budget == 0) {
        return false;
    }

#if defined(__CUDA_ARCH__)
    if (pc->remote_progress_quiet_until != nullptr) {
        uint64_t now = clock64();
        uint64_t quiet_until =
            pc->remote_progress_quiet_until[remote_queue].load(simt::memory_order_relaxed);
        if (now < quiet_until) {
            page_cache_remote_debug_inc(pc->remote_progress_gate_skip_count);
            return false;
        }
    }
#endif

    completion_ring = &pc->remote_completion_rings[remote_queue];
    completion_lock = &pc->remote_completion_locks[remote_queue];
    page_cache_remote_debug_inc(pc->remote_progress_call_count);

    if (!page_cache_remote_take_lock(completion_lock)) {
        page_cache_remote_debug_inc(pc->remote_progress_lock_busy_count);
#if defined(__CUDA_ARCH__)
        page_cache_remote_set_progress_quiet_until(pc, remote_queue, clock64() + 4096);
#endif
        return false;
    }

    for (uint32_t drain_index = 0; drain_index < budget; ++drain_index) {
        GpuCompletionDesc popped = {};
        int rc = gpu_completion_ring_try_pop_device(completion_ring, &popped);

        if (rc == -EAGAIN) {
            page_cache_remote_debug_inc(pc->remote_progress_empty_count);
#if defined(__CUDA_ARCH__)
            if (!popped_any) {
                page_cache_remote_set_progress_quiet_until(pc, remote_queue, clock64() + 2048);
            }
#endif
            page_cache_remote_release_lock(completion_lock);
            return popped_any;
        }

        if (rc != 0) {
            page_cache_remote_release_lock(completion_lock);
            page_cache_remote_fail("opportunistic completion poll failed",
                                   remote_queue, BAM_NVMF_OP_INVALID, 0, 0, 0, rc);
            return true;
        }

        page_cache_remote_debug_inc(pc->remote_progress_pop_count);
        popped_any = true;
        page_cache_remote_route_completion(pc,
                                           remote_queue,
                                           remote_queue,
                                           BAM_NVMF_OP_INVALID,
                                           0,
                                           0,
                                           0,
                                           &popped,
                                           owner_tag);
        page_cache_remote_release_lock(completion_lock);

        /* A full mailbox makes the store relinquish ownership. */
        if (owner_tag != 0 &&
            page_cache_remote_load_progress_owner_tag(pc, remote_queue) != owner_tag) {
            return true;
        }

        if (drain_index + 1 >= budget) {
            return true;
        }

        if (!page_cache_remote_take_lock(completion_lock)) {
            page_cache_remote_debug_inc(pc->remote_progress_lock_busy_count);
#if defined(__CUDA_ARCH__)
            page_cache_remote_set_progress_quiet_until(pc, remote_queue, clock64() + 4096);
#endif
            return true;
        }
    }

    page_cache_remote_release_lock(completion_lock);
    return popped_any;
}

__forceinline__
__device__
void page_cache_remote_wait_completion(page_cache_d_t* pc,
                                       const uint32_t remote_queue,
                                       const uint32_t queue_index,
                                       const uint8_t opcode,
                                       const uint64_t starting_lba,
                                       const uint64_t n_blocks,
                                       const unsigned long long pc_entry,
                                       const uint64_t user_tag,
                                       GpuCompletionDesc* completion) {
    GpuRingView* completion_ring = &pc->remote_completion_rings[remote_queue];
    simt::atomic<uint64_t, simt::thread_scope_device>* completion_lock =
        &pc->remote_completion_locks[remote_queue];
    constexpr uint32_t kCompletionDrainBatch = 4;

    for (;;) {
        int rc = 0;

        if (page_cache_remote_try_read_completion_slot(pc, remote_queue, user_tag, completion)) {
            return;
        }

        rc = page_cache_remote_queue_error(pc, remote_queue);
        if (rc != 0) {
            completion->user_tag = user_tag;
            completion->status_code = rc;
            completion->nvme_status = 0;
            completion->flags = BAM_NVMF_CPL_F_DONE | BAM_NVMF_CPL_F_TRANSPORT_ERROR;
            completion->bytes_done = 0;
            completion->result_dw0 = 0;
            completion->reserved0 = 0;
            return;
        }

        if (!page_cache_remote_take_lock(completion_lock)) {
#if defined(__CUDACC__)
            __nanosleep(64);
#endif
            continue;
        }

        if (page_cache_remote_try_read_completion_slot(pc, remote_queue, user_tag, completion)) {
            page_cache_remote_release_lock(completion_lock);
            return;
        }

        bool saw_empty = false;
        for (uint32_t drain_index = 0; drain_index < kCompletionDrainBatch; ++drain_index) {
            GpuCompletionDesc popped = {};

            rc = gpu_completion_ring_try_pop_device(completion_ring, &popped);
            if (rc == -EAGAIN) {
                saw_empty = true;
                break;
            }

            if (rc != 0) {
                page_cache_remote_release_lock(completion_lock);
                page_cache_remote_fail("gpu_completion_ring_try_pop_device failed",
                                       queue_index, opcode, starting_lba, n_blocks, pc_entry, rc);
                return;
            }

            if (popped.user_tag == user_tag) {
                *completion = popped;
                page_cache_remote_release_lock(completion_lock);
                return;
            }

            page_cache_remote_route_completion(pc,
                                               remote_queue,
                                               queue_index,
                                               opcode,
                                               starting_lba,
                                               n_blocks,
                                               pc_entry,
                                               &popped,
                                               0);
            page_cache_remote_release_lock(completion_lock);
            if (page_cache_remote_try_read_completion_slot(pc, remote_queue, user_tag, completion)) {
                return;
            }
            goto next_wait_iteration;
        }

        page_cache_remote_release_lock(completion_lock);

        if (saw_empty) {
#if defined(__CUDACC__)
            __nanosleep(64);
#endif
            continue;
        }

next_wait_iteration:
        continue;
    }
}

__forceinline__
__device__
void page_cache_remote_fail(const char* reason,
                            const uint32_t queue_index,
                            const uint8_t opcode,
                            const uint64_t starting_lba,
                            const uint64_t n_blocks,
                            const unsigned long long pc_entry,
                            const int status_code) {
    printf("Remote ring backend failure: %s (queue=%u opcode=%u lba=%llu blocks=%llu entry=%llu status=%d)\n",
           reason,
           (unsigned int) queue_index,
           (unsigned int) opcode,
           (unsigned long long) starting_lba,
           (unsigned long long) n_blocks,
           (unsigned long long) pc_entry,
           status_code);
#if defined(__CUDA_ARCH__)
    __trap();
#endif
}

__forceinline__
__device__
int page_cache_remote_issue_request_impl(page_cache_d_t* pc,
                                         const uint32_t queue_index,
                                         const uint8_t opcode,
                                         const uint64_t starting_lba,
                                         const uint64_t n_blocks,
                                         const unsigned long long pc_entry,
                                         const bool direct_completion,
                                         const uint64_t completion_context,
                                         const bool retry_on_eagain,
                                         PageCacheRemoteRequest* request_state) {
    uint32_t retry_index = 0;
    uint32_t lock_retry_count = 0;
    int rc;

    if (request_state == nullptr) {
        return -EINVAL;
    }

    if (pc == nullptr ||
        pc->remote_request_rings == nullptr ||
        pc->remote_queue_locks == nullptr ||
        pc->remote_tag_counter == nullptr ||
        pc->remote_queue_pair_count == 0) {
        return -EINVAL;
    }

    if (direct_completion) {
        if (pc->remote_direct_completion_generations == nullptr ||
            pc->remote_direct_completion_slots == nullptr) {
            return -EINVAL;
        }
        if (completion_context >= pc->remote_direct_completion_slot_count) {
            return -ERANGE;
        }
        if (pc->remote_direct_completion_generations[completion_context].load(
                simt::memory_order_acquire) != 0) {
            return -EBUSY;
        }
    }

    for (;;) {
        GpuIoDesc request = {};
        uint32_t remote_queue;
        GpuRingView* request_ring;
        simt::atomic<uint64_t, simt::thread_scope_device>* request_lock;

        remote_queue =
            page_cache_remote_retry_queue(pc,
                                          starting_lba ^ (uint64_t)pc_entry ^
                                          page_cache_remote_progress_thread_tag(),
                                          retry_index);
        {
            uint32_t candidate = remote_queue;
            uint32_t selected = pc->remote_queue_pair_count;
            int first_error = 0;
            bool saw_draining = false;

            for (uint32_t offset = 0; offset < pc->remote_queue_pair_count; ++offset) {
                uint32_t probe = (candidate + offset) % pc->remote_queue_pair_count;
                uint32_t state = page_cache_remote_queue_state(pc, probe);
                if (state == BAM_NVMF_REMOTE_QUEUE_RUNNING) {
                    selected = probe;
                    break;
                }
                if (state == BAM_NVMF_REMOTE_QUEUE_DRAINING) {
                    saw_draining = true;
                } else if (first_error == 0) {
                    first_error = page_cache_remote_queue_error(pc, probe);
                }
            }

            if (selected == pc->remote_queue_pair_count) {
                if (!saw_draining) {
                    return first_error != 0 ? first_error : -ESHUTDOWN;
                }
                if (!retry_on_eagain) {
                    return -EAGAIN;
                }
                retry_index++;
#if defined(__CUDACC__)
                __nanosleep(page_cache_remote_poll_sleep_cycles(pc, 64));
#endif
                continue;
            }
            remote_queue = selected;
        }
        request_ring = &pc->remote_request_rings[remote_queue];
        request_lock = &pc->remote_queue_locks[remote_queue];

        if ((request_ring->flags & BAM_GPU_RING_F_MPSC_SEQUENCE) != 0) {
            if (page_cache_remote_queue_state(pc, remote_queue) !=
                BAM_NVMF_REMOTE_QUEUE_RUNNING) {
                if (!retry_on_eagain) {
                    return -EAGAIN;
                }
                retry_index++;
                continue;
            }

            request_state->remote_queue = remote_queue;
            request_state->opcode = opcode;
            request_state->starting_lba = starting_lba;
            request_state->n_blocks = n_blocks;
            request_state->pc_entry = pc_entry;
            request_state->user_tag =
                pc->remote_tag_counter->fetch_add(
                    1, simt::memory_order_relaxed) + 1;
            request_state->direct_completion = direct_completion;
            request_state->completion_context =
                direct_completion ? completion_context : 0;
            request_state->completion_generation =
                direct_completion ? request_state->user_tag : 0;

            request.opcode = opcode;
            request.flags = BAM_NVMF_DESC_F_USE_GPU_BUFFER |
                (direct_completion ? BAM_NVMF_DESC_F_DIRECT_COMPLETION : 0);
            request.nsid = 0;
            request.slba = starting_lba;
            request.nlb = (uint32_t)n_blocks;
            request.buffer_id = pc->remote_buffer_id;
            request.buffer_offset = ((uint64_t)pc_entry) * pc->page_size;
            request.byte_size = page_cache_remote_byte_size(pc, n_blocks);
            request.user_tag = request_state->user_tag;
            request.queue_hint = remote_queue;
            request.metadata0 = direct_completion ? completion_context : 0;

            rc = gpu_request_ring_try_push_mpsc_device(request_ring, &request);
            if (rc == -EAGAIN) {
                page_cache_remote_debug_inc(pc->remote_retry_eagain_count);
                page_cache_remote_debug_inc(
                    pc->remote_request_ring_full_eagain_count);
                if (!retry_on_eagain) {
                    return rc;
                }
                retry_index++;
#if defined(__CUDACC__)
                page_cache_remote_progress_completion_queue_with_transient_owner(
                    pc,
                    remote_queue,
                    2,
                    page_cache_remote_progress_thread_tag());
                __nanosleep(page_cache_remote_poll_sleep_cycles(pc, 64));
#endif
                continue;
            }

            if (rc == 0) {
                page_cache_remote_debug_record_issue(pc, opcode);
                page_cache_remote_debug_inc(
                    &pc->remote_issue_count_per_queue[remote_queue]);
            }
            return rc;
        }

        if (!page_cache_remote_take_lock(request_lock)) {
            page_cache_remote_debug_inc(pc->remote_retry_eagain_count);
            page_cache_remote_debug_inc(pc->remote_submit_lock_eagain_count);
            page_cache_remote_debug_inc(&pc->remote_submit_lock_eagain_count_per_queue[remote_queue]);
            if (!retry_on_eagain) {
                return -EAGAIN;
            }
            lock_retry_count++;
#if defined(__CUDACC__)
            if ((lock_retry_count & 0x3F) == 0) {
                page_cache_remote_progress_completion_queue_with_transient_owner(
                    pc,
                    remote_queue,
                    2,
                    page_cache_remote_progress_thread_tag());
            }
            __nanosleep(page_cache_remote_poll_sleep_cycles(pc, 16));
#endif
            continue;
        }
        lock_retry_count = 0;

        if (page_cache_remote_queue_state(pc, remote_queue) !=
            BAM_NVMF_REMOTE_QUEUE_RUNNING) {
            page_cache_remote_release_lock(request_lock);
            if (!retry_on_eagain) {
                return -EAGAIN;
            }
            retry_index++;
            continue;
        }

        request_state->remote_queue = remote_queue;
        request_state->opcode = opcode;
        request_state->starting_lba = starting_lba;
        request_state->n_blocks = n_blocks;
        request_state->pc_entry = pc_entry;
        request_state->user_tag = pc->remote_tag_counter->fetch_add(1, simt::memory_order_relaxed) + 1;
        request_state->direct_completion = direct_completion;
        request_state->completion_context = direct_completion ? completion_context : 0;
        request_state->completion_generation = direct_completion ? request_state->user_tag : 0;

        request.opcode = opcode;
        request.flags = BAM_NVMF_DESC_F_USE_GPU_BUFFER |
            (direct_completion ? BAM_NVMF_DESC_F_DIRECT_COMPLETION : 0);
        request.nsid = 0;
        request.slba = starting_lba;
        request.nlb = (uint32_t)n_blocks;
        request.buffer_id = pc->remote_buffer_id;
        request.buffer_offset = ((uint64_t)pc_entry) * pc->page_size;
        request.byte_size = page_cache_remote_byte_size(pc, n_blocks);
        request.user_tag = request_state->user_tag;
        request.queue_hint = remote_queue;
        request.metadata0 = direct_completion ? completion_context : 0;

        rc = gpu_request_ring_try_push_device(request_ring, &request);
        page_cache_remote_release_lock(request_lock);
        if (rc == -EAGAIN) {
            page_cache_remote_debug_inc(pc->remote_retry_eagain_count);
            page_cache_remote_debug_inc(pc->remote_request_ring_full_eagain_count);
            if (!retry_on_eagain) {
                return rc;
            }
            retry_index++;
#if defined(__CUDACC__)
            page_cache_remote_progress_completion_queue_with_transient_owner(
                pc,
                remote_queue,
                2,
                page_cache_remote_progress_thread_tag());
            __nanosleep(page_cache_remote_poll_sleep_cycles(pc, 64));
#endif
            continue;
        }

        if (rc == 0) {
            page_cache_remote_debug_record_issue(pc, opcode);
            page_cache_remote_debug_inc(&pc->remote_issue_count_per_queue[remote_queue]);
        }
        return rc;
    }
}

__forceinline__
__device__
int page_cache_remote_issue_request(page_cache_d_t* pc,
                                    const uint32_t queue_index,
                                    const uint8_t opcode,
                                    const uint64_t starting_lba,
                                    const uint64_t n_blocks,
                                    const unsigned long long pc_entry,
                                    PageCacheRemoteRequest* request_state) {
    return page_cache_remote_issue_request_impl(pc,
                                                queue_index,
                                                opcode,
                                                starting_lba,
                                                n_blocks,
                                                pc_entry,
                                                false,
                                                0,
                                                true,
                                                request_state);
}

__forceinline__
__device__
int page_cache_remote_issue_request_direct(page_cache_d_t* pc,
                                           const uint32_t queue_index,
                                           const uint8_t opcode,
                                           const uint64_t starting_lba,
                                           const uint64_t n_blocks,
                                           const unsigned long long pc_entry,
                                           const uint64_t completion_context,
                                           PageCacheRemoteRequest* request_state) {
    return page_cache_remote_issue_request_impl(pc,
                                                queue_index,
                                                opcode,
                                                starting_lba,
                                                n_blocks,
                                                pc_entry,
                                                true,
                                                completion_context,
                                                true,
                                                request_state);
}

__forceinline__
__device__
int page_cache_remote_try_issue_request_direct(page_cache_d_t* pc,
                                               const uint32_t queue_index,
                                               const uint8_t opcode,
                                               const uint64_t starting_lba,
                                               const uint64_t n_blocks,
                                               const unsigned long long pc_entry,
                                               const uint64_t completion_context,
                                               PageCacheRemoteRequest* request_state) {
    return page_cache_remote_issue_request_impl(pc,
                                                queue_index,
                                                opcode,
                                                starting_lba,
                                                n_blocks,
                                                pc_entry,
                                                true,
                                                completion_context,
                                                false,
                                                request_state);
}

/* All active lanes in the calling warp must execute this function.  Lanes
 * with submit_request=false only participate in warp convergence.  Requests
 * selecting the same remote queue are committed as one locked ring batch. */
__forceinline__
__device__
int page_cache_remote_issue_request_direct_warp_batch(
    page_cache_d_t* pc,
    const bool submit_request,
    const uint8_t opcode,
    const uint64_t starting_lba,
    const uint64_t n_blocks,
    const unsigned long long pc_entry,
    const uint64_t completion_context,
    PageCacheRemoteRequest* request_state) {
    const unsigned int warp_mask = __activemask();
    const uint32_t lane = threadIdx.x & 31u;
    bool lane_pending = submit_request;
    int lane_rc = 0;
    uint32_t retry_index = 0;
    uint32_t lock_retry_count = 0;
    GpuIoDesc request = {};

    if (lane_pending && request_state == nullptr) {
        lane_rc = -EINVAL;
        lane_pending = false;
    }
    if (lane_pending &&
        (pc == nullptr ||
         pc->remote_request_rings == nullptr ||
         pc->remote_queue_locks == nullptr ||
         pc->remote_tag_counter == nullptr ||
         pc->remote_queue_pair_count == 0 ||
         pc->remote_direct_completion_generations == nullptr ||
         pc->remote_direct_completion_slots == nullptr)) {
        lane_rc = -EINVAL;
        lane_pending = false;
    }
    if (lane_pending &&
        completion_context >= pc->remote_direct_completion_slot_count) {
        lane_rc = -ERANGE;
        lane_pending = false;
    }
    if (lane_pending &&
        pc->remote_direct_completion_generations[completion_context].load(
            simt::memory_order_acquire) != 0) {
        lane_rc = -EBUSY;
        lane_pending = false;
    }

    /* Sequence-based request rings need no warp-level queue lock or batched
     * producer-index publication.  Each submitting lane reserves its own slot
     * atomically; non-submitting lanes can return immediately. */
    if (pc != nullptr && pc->remote_request_rings != nullptr &&
        pc->remote_queue_pair_count != 0 &&
        (pc->remote_request_rings[0].flags &
         BAM_GPU_RING_F_MPSC_SEQUENCE) != 0) {
        if (!lane_pending) {
            return lane_rc;
        }
        return page_cache_remote_issue_request_impl(pc,
                                                    0,
                                                    opcode,
                                                    starting_lba,
                                                    n_blocks,
                                                    pc_entry,
                                                    true,
                                                    completion_context,
                                                    true,
                                                    request_state);
    }

    const unsigned int allocation_mask =
        __ballot_sync(warp_mask, lane_pending);
    if (allocation_mask != 0) {
        const uint32_t allocation_leader =
            (uint32_t)(__ffs((int)allocation_mask) - 1);
        const uint32_t lower_lanes =
            lane == 0 ? 0u : allocation_mask & ((1u << lane) - 1u);
        const uint32_t lane_rank = (uint32_t)__popc(lower_lanes);
        uint64_t tag_base = 0;

        if (lane == allocation_leader) {
            tag_base = pc->remote_tag_counter->fetch_add(
                (uint64_t)__popc(allocation_mask),
                simt::memory_order_relaxed);
        }
        tag_base = __shfl_sync(warp_mask, tag_base, allocation_leader);

        if (lane_pending) {
            request_state->opcode = opcode;
            request_state->starting_lba = starting_lba;
            request_state->n_blocks = n_blocks;
            request_state->pc_entry = pc_entry;
            request_state->user_tag = tag_base + lane_rank + 1;
            request_state->direct_completion = true;
            request_state->completion_context = completion_context;
            request_state->completion_generation = request_state->user_tag;

            request.opcode = opcode;
            request.flags = BAM_NVMF_DESC_F_USE_GPU_BUFFER |
                BAM_NVMF_DESC_F_DIRECT_COMPLETION;
            request.nsid = 0;
            request.slba = starting_lba;
            request.nlb = (uint32_t)n_blocks;
            request.buffer_id = pc->remote_buffer_id;
            request.buffer_offset = ((uint64_t)pc_entry) * pc->page_size;
            request.byte_size = page_cache_remote_byte_size(pc, n_blocks);
            request.user_tag = request_state->user_tag;
            request.metadata0 = completion_context;
        }
    }

    while (__any_sync(warp_mask, lane_pending)) {
        unsigned int pending_mask = __ballot_sync(warp_mask, lane_pending);
        uint32_t remote_queue = 0;

        if (lane_pending) {
            remote_queue = page_cache_remote_retry_queue(
                pc,
                starting_lba ^ (uint64_t)pc_entry ^
                    page_cache_remote_progress_thread_tag(),
                retry_index);

            const uint32_t candidate = remote_queue;
            uint32_t selected = pc->remote_queue_pair_count;
            int first_error = 0;
            bool saw_draining = false;

            for (uint32_t offset = 0;
                 offset < pc->remote_queue_pair_count;
                 ++offset) {
                const uint32_t probe =
                    (candidate + offset) % pc->remote_queue_pair_count;
                const uint32_t state = page_cache_remote_queue_state(pc, probe);
                if (state == BAM_NVMF_REMOTE_QUEUE_RUNNING) {
                    selected = probe;
                    break;
                }
                if (state == BAM_NVMF_REMOTE_QUEUE_DRAINING) {
                    saw_draining = true;
                } else if (first_error == 0) {
                    first_error = page_cache_remote_queue_error(pc, probe);
                }
            }

            if (selected == pc->remote_queue_pair_count) {
                if (!saw_draining) {
                    lane_rc = first_error != 0 ? first_error : -ESHUTDOWN;
                    lane_pending = false;
                } else {
                    retry_index++;
                    __nanosleep(page_cache_remote_poll_sleep_cycles(pc, 64));
                }
            } else {
                remote_queue = selected;
            }
        }

        pending_mask = __ballot_sync(warp_mask, lane_pending);
        if (lane_pending) {
            const unsigned int queue_lane_mask =
                __match_any_sync(pending_mask, remote_queue);
            const uint32_t queue_leader =
                (uint32_t)(__ffs((int)queue_lane_mask) - 1);
            GpuRingView* request_ring = &pc->remote_request_rings[remote_queue];
            simt::atomic<uint64_t, simt::thread_scope_device>* request_lock =
                &pc->remote_queue_locks[remote_queue];
            int lock_acquired = 0;

            if (lane == queue_leader) {
                lock_acquired = page_cache_remote_take_lock(request_lock) ? 1 : 0;
                if (lock_acquired == 0) {
                    page_cache_remote_debug_inc(pc->remote_retry_eagain_count);
                    page_cache_remote_debug_inc(pc->remote_submit_lock_eagain_count);
                    page_cache_remote_debug_inc(
                        &pc->remote_submit_lock_eagain_count_per_queue[remote_queue]);
                }
            }
            lock_acquired =
                __shfl_sync(queue_lane_mask, lock_acquired, queue_leader);

            if (lock_acquired == 0) {
                lock_retry_count++;
                if (lane == queue_leader &&
                    (lock_retry_count & 0x3F) == 0) {
                    page_cache_remote_progress_completion_queue_with_transient_owner(
                        pc,
                        remote_queue,
                        2,
                        page_cache_remote_progress_thread_tag());
                }
                __nanosleep(page_cache_remote_poll_sleep_cycles(pc, 16));
            } else {
                int queue_running = 0;
                int push_rc;

                if (lane == queue_leader) {
                    queue_running =
                        page_cache_remote_queue_state(pc, remote_queue) ==
                        BAM_NVMF_REMOTE_QUEUE_RUNNING;
                }
                queue_running =
                    __shfl_sync(queue_lane_mask, queue_running, queue_leader);

                if (queue_running == 0) {
                    if (lane == queue_leader) {
                        page_cache_remote_release_lock(request_lock);
                    }
                    retry_index++;
                } else {
                    request.queue_hint = remote_queue;
                    push_rc = gpu_request_ring_try_push_warp_batch_device(
                        request_ring,
                        &request,
                        queue_lane_mask);
                    if (lane == queue_leader) {
                        page_cache_remote_release_lock(request_lock);
                    }

                    if (push_rc == -EAGAIN) {
                        if (lane == queue_leader) {
                            page_cache_remote_debug_inc(pc->remote_retry_eagain_count);
                            page_cache_remote_debug_inc(
                                pc->remote_request_ring_full_eagain_count);
                        }
                        retry_index++;
                        if (lane == queue_leader) {
                            page_cache_remote_progress_completion_queue_with_transient_owner(
                                pc,
                                remote_queue,
                                2,
                                page_cache_remote_progress_thread_tag());
                        }
                        __nanosleep(page_cache_remote_poll_sleep_cycles(pc, 64));
                    } else if (push_rc != 0) {
                        lane_rc = push_rc;
                        lane_pending = false;
                    } else {
                        request_state->remote_queue = remote_queue;
                        if (lane == queue_leader) {
                            page_cache_remote_debug_inc(
                                pc->remote_submit_batch_count);
                            page_cache_remote_debug_add(
                                pc->remote_submit_batch_request_count,
                                (uint64_t)__popc(queue_lane_mask));
                        }
                        page_cache_remote_debug_record_issue(pc, opcode);
                        page_cache_remote_debug_inc(
                            &pc->remote_issue_count_per_queue[remote_queue]);
                        lane_pending = false;
                        lock_retry_count = 0;
                    }
                }
            }
        }

        __syncwarp(warp_mask);
    }

    return lane_rc;
}

__forceinline__
__device__
int page_cache_remote_try_finish_request(page_cache_d_t* pc,
                                         const uint32_t queue_index,
                                         const PageCacheRemoteRequest* request_state,
                                         GpuCompletionDesc* completion,
                                         bool* done) {
    if (request_state == nullptr || completion == nullptr || done == nullptr) {
        return -EINVAL;
    }

    *done = false;

    const bool completion_ready = request_state->direct_completion ?
        page_cache_remote_try_read_direct_completion(
            pc,
            request_state->completion_context,
            request_state->completion_generation,
            completion) :
        page_cache_remote_try_read_completion_slot(pc,
                                                   request_state->remote_queue,
                                                   request_state->user_tag,
                                                   completion);
    if (!completion_ready) {
        page_cache_remote_debug_inc(pc->remote_try_finish_pending_count);
        return 0;
    }

    *done = true;

    if (completion->user_tag != request_state->user_tag) {
        return -EIO;
    }
    if (request_state->direct_completion &&
        (((completion->flags & BAM_NVMF_CPL_F_DIRECT_COMPLETION) == 0) ||
         completion->reserved0 != request_state->completion_context)) {
        return -EIO;
    }

    const uint16_t terminal_or_bounce =
        BAM_NVMF_CPL_F_DONE |
        BAM_NVMF_CPL_F_BOUNCE_READ_READY |
        BAM_NVMF_CPL_F_BOUNCE_WRITE_READY;
    if ((completion->flags & terminal_or_bounce) == 0) {
        return -EIO;
    }

    return completion->status_code;
}

__forceinline__
__device__
int page_cache_remote_push_bounce_ack(page_cache_d_t* pc,
                                      const PageCacheRemoteRequest* request_state,
                                      const GpuCompletionDesc* completion,
                                      const uint8_t opcode) {
    if (pc == nullptr || request_state == nullptr || completion == nullptr ||
        pc->remote_bounce_ack_rings == nullptr ||
        request_state->remote_queue >= pc->remote_queue_pair_count) {
        return -EINVAL;
    }

    GpuIoDesc ack = {};
    ack.opcode = opcode;
    ack.user_tag = request_state->user_tag;
    ack.queue_hint = request_state->remote_queue;
    ack.metadata0 = completion->bounce_token;

    GpuRingView* ack_ring = &pc->remote_bounce_ack_rings[request_state->remote_queue];
    simt::atomic<uint64_t, simt::thread_scope_device>* request_lock =
        &pc->remote_queue_locks[request_state->remote_queue];
    for (;;) {
        if (!page_cache_remote_take_lock(request_lock)) {
#if defined(__CUDACC__)
            __nanosleep(64);
#endif
            continue;
        }
        int rc = gpu_request_ring_try_push_device(ack_ring, &ack);
        page_cache_remote_release_lock(request_lock);
        if (rc == -EAGAIN) {
#if defined(__CUDACC__)
            __nanosleep(128);
#endif
            continue;
        }
        return rc;
    }
}

/* One benchmark/flush CTA is reserved for this service in cooperative bounce
 * mode.  Each warp claims one device-resident job, then all 32 lanes copy a
 * disjoint set of 16-byte vectors.  A 4 KiB page therefore becomes 256
 * coalesced vector operations instead of 1024 serialized 4-byte PCIe
 * transactions from the request owner lane. */
__forceinline__
__device__
void page_cache_remote_bounce_copy_service(page_cache_d_t* pc,
                                           const uint32_t worker_block_count) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t warp_count = (blockDim.x + 31u) >> 5;

    for (;;) {
        GpuBounceCopyJob* claimed = nullptr;

        if (lane == 0) {
            for (uint32_t index = warp;
                 index < pc->remote_bounce_job_count;
                 index += warp_count) {
                GpuBounceCopyJob* candidate = &pc->remote_bounce_jobs[index];
                if (atomicCAS(&candidate->state,
                              BAM_GPU_BOUNCE_JOB_READY,
                              BAM_GPU_BOUNCE_JOB_COPYING) ==
                    BAM_GPU_BOUNCE_JOB_READY) {
                    claimed = candidate;
                    break;
                }
            }
        }

        const unsigned long long claimed_addr = __shfl_sync(
            0xffffffffu,
            reinterpret_cast<unsigned long long>(claimed),
            0);
        claimed = reinterpret_cast<GpuBounceCopyJob*>(claimed_addr);

        if (claimed != nullptr) {
            const uint32_t vector_count = claimed->bytes / sizeof(uint4);
            const uint4* src = reinterpret_cast<const uint4*>(claimed->src_addr);
            uint4* dst = reinterpret_cast<uint4*>(claimed->dst_addr);
            for (uint32_t vector = lane;
                 vector < vector_count;
                 vector += 32u) {
                const uint4 value = src[vector];
                dst[vector] = value;
            }
            __syncwarp();
            if (lane == 0) {
                /* Covers both GPU cache writes and mapped-host bounce writes
                 * before the request owner publishes its ACK/COMMIT. */
                __threadfence_system();
                atomicExch(&claimed->state, BAM_GPU_BOUNCE_JOB_DONE);
            }
            continue;
        }

        unsigned int service_done = 0;
        if (lane == 0) {
            service_done =
                atomicAdd(pc->remote_bounce_worker_blocks_done, 0u) >=
                    worker_block_count;
        }
        if (__shfl_sync(0xffffffffu, service_done, 0) != 0) {
            return;
        }
        __nanosleep(128);
    }
}

__forceinline__
__device__
int page_cache_remote_handle_bounce_phase(page_cache_d_t* pc,
                                          const PageCacheRemoteRequest* request_state,
                                          const GpuCompletionDesc* completion,
                                          bool* request_complete) {
    if (request_complete == nullptr) {
        return -EINVAL;
    }
    *request_complete = false;

    const bool read_ready =
        (completion->flags & BAM_NVMF_CPL_F_BOUNCE_READ_READY) != 0;
    const bool write_ready =
        (completion->flags & BAM_NVMF_CPL_F_BOUNCE_WRITE_READY) != 0;
    if (!read_ready && !write_ready) {
        *request_complete = true;
        return completion->status_code;
    }
    if ((pc->remote_flags & PAGE_CACHE_REMOTE_F_COOPERATIVE_BOUNCE) == 0 ||
        completion->status_code != 0 || completion->bounce_device_addr == 0 ||
        completion->bounce_token == 0 || completion->bytes_done == 0 ||
        completion->bytes_done > pc->page_size) {
        return completion->status_code != 0 ? completion->status_code : -EIO;
    }

    if (pc->remote_bounce_jobs == nullptr || pc->remote_bounce_job_count == 0 ||
        (completion->bytes_done % sizeof(uint4)) != 0) {
        return -EINVAL;
    }

    uint8_t* gpu_page = pc->base_addr + request_state->pc_entry * pc->page_size;
    uint64_t copy_src = read_ready ? completion->bounce_device_addr :
                                      reinterpret_cast<uint64_t>(gpu_page);
    uint64_t copy_dst = read_ready ? reinterpret_cast<uint64_t>(gpu_page) :
                                      completion->bounce_device_addr;
    GpuBounceCopyJob* copy_job = nullptr;

    for (uint32_t probe = 0;; ++probe) {
        uint32_t index = static_cast<uint32_t>(
            (request_state->user_tag + probe) % pc->remote_bounce_job_count);
        GpuBounceCopyJob* candidate = &pc->remote_bounce_jobs[index];
        if (atomicCAS(&candidate->state,
                      BAM_GPU_BOUNCE_JOB_FREE,
                      BAM_GPU_BOUNCE_JOB_FILLING) == BAM_GPU_BOUNCE_JOB_FREE) {
            copy_job = candidate;
            break;
        }
#if defined(__CUDACC__)
        if ((probe & 0x3fu) == 0) {
            __nanosleep(128);
        }
#endif
    }

    copy_job->src_addr = copy_src;
    copy_job->dst_addr = copy_dst;
    copy_job->user_tag = request_state->user_tag;
    copy_job->bytes = completion->bytes_done;
    __threadfence();
    atomicExch(&copy_job->state, BAM_GPU_BOUNCE_JOB_READY);

    while (atomicAdd(&copy_job->state, 0u) != BAM_GPU_BOUNCE_JOB_DONE) {
#if defined(__CUDACC__)
        __nanosleep(128);
#endif
    }
    __threadfence_system();
    if (copy_job->user_tag != request_state->user_tag) {
        return -ESTALE;
    }
    atomicExch(&copy_job->state, BAM_GPU_BOUNCE_JOB_FREE);

    if (read_ready) {
        int rc = page_cache_remote_push_bounce_ack(
            pc, request_state, completion, BAM_NVMF_OP_BOUNCE_READ_RELEASE);
        if (rc == 0) {
            *request_complete = true;
        }
        return rc;
    }

    return page_cache_remote_push_bounce_ack(
        pc, request_state, completion, BAM_NVMF_OP_BOUNCE_WRITE_COMMIT);
}

__forceinline__
__device__
int page_cache_remote_finish_request(page_cache_d_t* pc,
                                     const uint32_t queue_index,
                                     const PageCacheRemoteRequest* request_state) {
    GpuCompletionDesc completion = {};
    bool done = false;
    uint32_t progress_retry_delay = 0;
    uint32_t progress_lock_busy_backoff = 0;
    uint32_t follower_probe_delay = 0;
    uint32_t follower_probe_backoff = 0;
    int rc;

    if (request_state == nullptr) {
        return -EINVAL;
    }

    const uint64_t poller_tag = page_cache_remote_progress_poller_tag(
        pc,
        request_state->remote_queue);

    for (;;) {
        /* Followers must consume their mailbox before backing off for an owner. */
        rc = page_cache_remote_try_finish_request(pc,
                                                  queue_index,
                                                  request_state,
                                                  &completion,
                                                  &done);
        if (rc == 0 && done) {
            bool request_complete = false;
            rc = page_cache_remote_handle_bounce_phase(pc,
                                                       request_state,
                                                       &completion,
                                                       &request_complete);
            if (rc != 0 || request_complete) {
                page_cache_remote_release_progress_owner(pc,
                                                         request_state->remote_queue,
                                                         poller_tag);
                return rc;
            }
            done = false;
            continue;
        }

        int service_rc = page_cache_remote_queue_error(
            pc, request_state->remote_queue);
        if (service_rc != 0) {
            page_cache_remote_release_progress_owner(pc,
                                                     request_state->remote_queue,
                                                     poller_tag);
            return service_rc;
        }

        uint64_t current_owner_tag = page_cache_remote_load_progress_owner_tag(
            pc,
            request_state->remote_queue);
        bool owner_present = current_owner_tag != 0 && current_owner_tag != poller_tag;
        bool is_progress_owner = !owner_present &&
                                 page_cache_remote_try_acquire_progress_owner(
                                     pc,
                                     request_state->remote_queue,
                                     poller_tag);

#if defined(__CUDACC__)
        if (!is_progress_owner && owner_present && follower_probe_delay == 0) {
            follower_probe_delay = (uint32_t)(4u << follower_probe_backoff);
        }
        if (!is_progress_owner && follower_probe_delay != 0) {
            follower_probe_delay--;
            __nanosleep(page_cache_remote_poll_sleep_cycles(
                pc, (uint32_t)(128u << follower_probe_backoff)));
            continue;
        }
#endif

        if (rc == 0 && !done) {
            int service_rc = page_cache_remote_queue_error(
                pc, request_state->remote_queue);
            if (service_rc != 0) {
                page_cache_remote_release_progress_owner(pc,
                                                         request_state->remote_queue,
                                                         poller_tag);
                return service_rc;
            }
        }

        if (rc == 0 && !done) {
#if defined(__CUDACC__)
            if (is_progress_owner && progress_retry_delay == 0) {
                follower_probe_delay = 0;
                follower_probe_backoff = 0;
                bool progressed = page_cache_remote_progress_completion_queue(pc,
                                                                              request_state->remote_queue,
                                                                              8,
                                                                              poller_tag);
                if (progressed) {
                    progress_lock_busy_backoff = 0;
                } else {
                    if (progress_lock_busy_backoff < 4) {
                        progress_lock_busy_backoff++;
                    }
                    progress_retry_delay = (uint32_t)(1u << progress_lock_busy_backoff);
                }
            } else if (is_progress_owner) {
                if (progress_retry_delay != 0) {
                    progress_retry_delay--;
                }
            } else {
                if (follower_probe_backoff < 5) {
                    follower_probe_backoff++;
                }
                follower_probe_delay = (uint32_t)(4u << follower_probe_backoff);
            }

            if (is_progress_owner) {
                __nanosleep((uint32_t)(64u << progress_lock_busy_backoff));
            } else {
                __nanosleep((uint32_t)(128u << follower_probe_backoff));
            }
#endif
            continue;
        }

        if (rc == -EAGAIN) {
            page_cache_remote_debug_inc(pc->remote_retry_eagain_count);
            page_cache_remote_debug_inc(pc->remote_completion_status_eagain_count);
#if defined(__CUDACC__)
            if (is_progress_owner && progress_retry_delay == 0) {
                follower_probe_delay = 0;
                follower_probe_backoff = 0;
                bool progressed = page_cache_remote_progress_completion_queue(pc,
                                                                              request_state->remote_queue,
                                                                              4,
                                                                              poller_tag);
                if (progressed) {
                    progress_lock_busy_backoff = 0;
                } else {
                    if (progress_lock_busy_backoff < 4) {
                        progress_lock_busy_backoff++;
                    }
                    progress_retry_delay = (uint32_t)(1u << progress_lock_busy_backoff);
                }
            } else if (is_progress_owner) {
                if (progress_retry_delay != 0) {
                    progress_retry_delay--;
                }
            } else {
                if (follower_probe_backoff < 5) {
                    follower_probe_backoff++;
                }
                follower_probe_delay = (uint32_t)(4u << follower_probe_backoff);
            }

            if (is_progress_owner) {
                __nanosleep((uint32_t)(64u << progress_lock_busy_backoff));
            } else {
                __nanosleep((uint32_t)(128u << follower_probe_backoff));
            }
#endif
            continue;
        }

        page_cache_remote_release_progress_owner(pc,
                                                 request_state->remote_queue,
                                                 poller_tag);
        return rc;
    }
}

__forceinline__
__device__
int page_cache_remote_issue_and_try_finish(page_cache_d_t* pc,
                                           const uint32_t queue_index,
                                           const uint8_t opcode,
                                           const uint64_t starting_lba,
                                           const uint64_t n_blocks,
                                           const unsigned long long pc_entry,
                                           const uint32_t profile_weight = 1,
                                           LegacyBlockingWarpProfile* profile = nullptr) {
    PageCacheRemoteRequest request_state = {};
    GpuCompletionDesc completion = {};
    bool done = false;
    uint32_t pending_backoff = 0;
    uint32_t eagain_backoff = 0;
    uint32_t progress_retry_delay = 0;
    uint32_t progress_lock_busy_backoff = 0;
    uint32_t follower_probe_delay = 0;
    uint32_t follower_probe_backoff = 0;
    const uint64_t submit_start = clock64();
    int rc = page_cache_remote_issue_request(pc,
                                             queue_index,
                                             opcode,
                                             starting_lba,
                                             n_blocks,
                                             pc_entry,
                                             &request_state);
    if (pc->legacy_submit_retry_cycles != nullptr) {
        pc->legacy_submit_retry_cycles->fetch_add(
            (clock64() - submit_start) * profile_weight,
            simt::memory_order_relaxed);
    }
    if (profile != nullptr) {
        atomicAdd(&profile->miss_submit_cycles,
                  (unsigned long long)(clock64() - submit_start));
    }
    if (rc != 0) {
        return rc;
    }

    const uint64_t wait_start = clock64();

    const uint64_t poller_tag = page_cache_remote_progress_poller_tag(
        pc,
        request_state.remote_queue);

    for (;;) {
        /* Followers must consume their mailbox before backing off for an owner. */
        rc = page_cache_remote_try_finish_request(pc,
                                                  queue_index,
                                                  &request_state,
                                                  &completion,
                                                  &done);
        if (rc == 0 && done) {
            bool request_complete = false;
            rc = page_cache_remote_handle_bounce_phase(pc,
                                                       &request_state,
                                                       &completion,
                                                       &request_complete);
            if (rc != 0 || request_complete) {
                if (profile != nullptr) {
                    atomicAdd(&profile->remote_wait_cycles,
                              (unsigned long long)(clock64() - wait_start));
                }
                if (pc->legacy_wait_poll_cycles != nullptr) {
                    pc->legacy_wait_poll_cycles->fetch_add(
                        (clock64() - wait_start) * profile_weight,
                        simt::memory_order_relaxed);
                }
                page_cache_remote_release_progress_owner(pc,
                                                         request_state.remote_queue,
                                                         poller_tag);
                return rc;
            }
            done = false;
            continue;
        }

        int service_rc = page_cache_remote_queue_error(
            pc, request_state.remote_queue);
        if (service_rc != 0) {
            if (profile != nullptr) {
                atomicAdd(&profile->remote_wait_cycles,
                          (unsigned long long)(clock64() - wait_start));
            }
            if (pc->legacy_wait_poll_cycles != nullptr) {
                pc->legacy_wait_poll_cycles->fetch_add(
                    (clock64() - wait_start) * profile_weight,
                    simt::memory_order_relaxed);
            }
            page_cache_remote_release_progress_owner(pc,
                                                     request_state.remote_queue,
                                                     poller_tag);
            return service_rc;
        }

        uint64_t current_owner_tag = page_cache_remote_load_progress_owner_tag(
            pc,
            request_state.remote_queue);
        bool owner_present = current_owner_tag != 0 && current_owner_tag != poller_tag;
        bool is_progress_owner = !owner_present &&
                                 page_cache_remote_try_acquire_progress_owner(
                                     pc,
                                     request_state.remote_queue,
                                     poller_tag);

#if defined(__CUDACC__)
        if (!is_progress_owner && owner_present && follower_probe_delay == 0) {
            follower_probe_delay = (uint32_t)(4u << follower_probe_backoff);
        }
        if (!is_progress_owner && follower_probe_delay != 0) {
            follower_probe_delay--;
            __nanosleep(page_cache_remote_poll_sleep_cycles(
                pc, (uint32_t)(128u << follower_probe_backoff)));
            continue;
        }
#endif

        if (rc == 0 && !done) {
            int service_rc = page_cache_remote_queue_error(
                pc, request_state.remote_queue);
            if (service_rc != 0) {
                if (profile != nullptr) {
                    atomicAdd(&profile->remote_wait_cycles,
                              (unsigned long long)(clock64() - wait_start));
                }
                if (pc->legacy_wait_poll_cycles != nullptr) {
                    pc->legacy_wait_poll_cycles->fetch_add(
                        (clock64() - wait_start) * profile_weight,
                        simt::memory_order_relaxed);
                }
                page_cache_remote_release_progress_owner(pc,
                                                         request_state.remote_queue,
                                                         poller_tag);
                return service_rc;
            }
        }

        if (rc == 0) {
            if (pending_backoff < 4) {
                pending_backoff++;
            }
            eagain_backoff = 0;
        } else if (rc == -EAGAIN) {
            if (eagain_backoff < 4) {
                eagain_backoff++;
            }
            pending_backoff = 0;
        }

#if defined(__CUDACC__)
        uint32_t progress_budget;
        uint32_t sleep_cycles;

        if (rc == -EAGAIN) {
            progress_budget = (uint32_t)(2u + eagain_backoff);
            sleep_cycles = (uint32_t)(128u << eagain_backoff);
        } else {
            progress_budget = (uint32_t)(2u + pending_backoff);
            sleep_cycles = (uint32_t)(64u << pending_backoff);
        }

        if (progress_budget > 8) {
            progress_budget = 8;
        }
        if (sleep_cycles > 1024) {
            sleep_cycles = 1024;
        }
        if (is_progress_owner && progress_retry_delay == 0) {
            follower_probe_delay = 0;
            follower_probe_backoff = 0;
            bool progressed = page_cache_remote_progress_completion_queue(pc,
                                                                          request_state.remote_queue,
                                                                          progress_budget < 8 ? 8 : progress_budget,
                                                                          poller_tag);
            if (progressed) {
                progress_lock_busy_backoff = 0;
            } else {
                if (progress_lock_busy_backoff < 4) {
                    progress_lock_busy_backoff++;
                }
                progress_retry_delay = (uint32_t)(1u << progress_lock_busy_backoff);
            }
        } else if (is_progress_owner) {
            if (progress_retry_delay != 0) {
                progress_retry_delay--;
            }
        } else {
            if (follower_probe_backoff < 5) {
                follower_probe_backoff++;
            }
            follower_probe_delay = (uint32_t)(4u << follower_probe_backoff);
        }

        if (is_progress_owner) {
            sleep_cycles <<= progress_lock_busy_backoff;
            if (sleep_cycles > 1024) {
                sleep_cycles = 1024;
            }
            if (sleep_cycles < 64) {
                sleep_cycles = 64;
            }
            __nanosleep(page_cache_remote_poll_sleep_cycles(pc, sleep_cycles));
        } else {
            __nanosleep(page_cache_remote_poll_sleep_cycles(
                pc, (uint32_t)(128u << follower_probe_backoff)));
        }
#endif

        if (rc != 0 && rc != -EAGAIN) {
            if (profile != nullptr) {
                atomicAdd(&profile->remote_wait_cycles,
                          (unsigned long long)(clock64() - wait_start));
            }
            if (pc->legacy_wait_poll_cycles != nullptr) {
                pc->legacy_wait_poll_cycles->fetch_add(
                    (clock64() - wait_start) * profile_weight,
                    simt::memory_order_relaxed);
            }
            page_cache_remote_release_progress_owner(pc,
                                                     request_state.remote_queue,
                                                     poller_tag);
            return rc;
        }
    }
}

__forceinline__
__device__
void submit_page_remote_sync(page_cache_d_t* pc,
                             const uint32_t queue_index,
                             const uint8_t opcode,
                             const uint64_t starting_lba,
                             const uint64_t n_blocks,
                             const unsigned long long pc_entry) {
    PageCacheRemoteRequest request_state = {};
    int rc;

    if (pc->remote_request_rings == nullptr ||
        pc->remote_completion_rings == nullptr ||
        pc->remote_queue_locks == nullptr ||
        pc->remote_completion_locks == nullptr ||
        pc->remote_completion_slot_tags == nullptr ||
        pc->remote_completion_slots == nullptr ||
        pc->remote_tag_counter == nullptr ||
        pc->remote_queue_pair_count == 0 ||
        pc->remote_completion_slot_count == 0 ||
        pc->remote_buffer_id == 0) {
        page_cache_remote_fail("remote backend not configured",
                               queue_index, opcode, starting_lba, n_blocks, pc_entry, -EINVAL);
        return;
    }

    for (;;) {
        rc = page_cache_remote_issue_request(pc,
                                             queue_index,
                                             opcode,
                                             starting_lba,
                                             n_blocks,
                                             pc_entry,
                                             &request_state);
        if (rc != 0) {
            page_cache_remote_fail("page_cache_remote_issue_request failed",
                                   queue_index, opcode, starting_lba, n_blocks, pc_entry, rc);
            return;
        }

        rc = page_cache_remote_finish_request(pc, queue_index, &request_state);
        if (rc != 0) {
            page_cache_remote_fail("completion status_code != 0",
                                   queue_index, opcode, starting_lba, n_blocks, pc_entry, rc);
            return;
        }

        return;
    }
}

inline __device__ void submit_page_read(page_cache_d_t* pc,
                                        QueuePair* qp,
                                        const uint32_t queue_index,
                                        const uint64_t starting_lba,
                                        const uint64_t n_blocks,
                                        const unsigned long long pc_entry) {
    if (page_cache_uses_remote_ring(pc)) {
        submit_page_remote_sync(pc, queue_index, BAM_NVMF_OP_READ, starting_lba, n_blocks, pc_entry);
        return;
    }

    read_data(pc, qp, starting_lba, n_blocks, pc_entry);
}

inline __device__ void submit_page_write(page_cache_d_t* pc,
                                         QueuePair* qp,
                                         const uint32_t queue_index,
                                         const uint64_t starting_lba,
                                         const uint64_t n_blocks,
                                         const unsigned long long pc_entry) {
    if (page_cache_uses_remote_ring(pc)) {
        submit_page_remote_sync(pc, queue_index, BAM_NVMF_OP_WRITE, starting_lba, n_blocks, pc_entry);
        return;
    }

    write_data(pc, qp, starting_lba, n_blocks, pc_entry);
}

inline __device__ void submit_page_access(page_cache_d_t* pc,
                                          QueuePair* qp,
                                          const uint32_t queue_index,
                                          const uint64_t starting_lba,
                                          const uint64_t n_blocks,
                                          const unsigned long long pc_entry,
                                          const uint8_t opcode) {
    if (page_cache_uses_remote_ring(pc)) {
        uint8_t nvmf_op = (opcode == NVM_IO_WRITE) ? BAM_NVMF_OP_WRITE : BAM_NVMF_OP_READ;
        submit_page_remote_sync(pc, queue_index, nvmf_op, starting_lba, n_blocks, pc_entry);
        return;
    }

    access_data(pc, qp, starting_lba, n_blocks, pc_entry, opcode);
}


__device__ void read_data(page_cache_d_t* pc, QueuePair* qp, const uint64_t starting_lba, const uint64_t n_blocks, const unsigned long long pc_entry);
__device__ void write_data(page_cache_d_t* pc, QueuePair* qp, const uint64_t starting_lba, const uint64_t n_blocks, const unsigned long long pc_entry);

__forceinline__
__device__
uint64_t get_backing_page_(const uint64_t page_start, const size_t page_offset, const uint64_t n_ctrls, const data_dist_t dist) {
    uint64_t page = page_start;
    if (dist == STRIPE) {
        page += page_offset / (n_ctrls == 0 ? 1 : n_ctrls);
    }
    else if (dist == REPLICATE) {
        page += page_offset;
    }

    return page;
}
__forceinline__
__device__
uint64_t get_backing_ctrl_(const size_t page_offset, const uint64_t n_ctrls, const data_dist_t dist) {
    uint64_t ctrl;

    if (dist == STRIPE) {
        ctrl = page_offset % (n_ctrls == 0 ? 1 : n_ctrls);
    }
    else if (dist == REPLICATE) {
        ctrl = ALL_CTRLS;
    }
    return ctrl;

}

__forceinline__
__device__
int page_cache_write_back_page(page_cache_d_t* pc,
                               const uint64_t range_id,
                               const uint64_t page_address,
                               const uint64_t cache_page,
                               const uint32_t queue_hint) {
    const uint64_t target_count = page_cache_backing_target_count(pc);
    const uint64_t backing_page = get_backing_page_(pc->ranges_page_starts[range_id],
                                                     page_address,
                                                     target_count,
                                                     pc->ranges_dists[range_id]);

    if (page_cache_uses_remote_ring(pc)) {
        const uint32_t remote_queue = page_cache_remote_queue(pc, queue_hint);
        return page_cache_remote_issue_and_try_finish(pc,
                                                       remote_queue,
                                                       BAM_NVMF_OP_WRITE,
                                                       backing_page * pc->n_blocks_per_page,
                                                       pc->n_blocks_per_page,
                                                       cache_page);
    }

    uint64_t ctrl = get_backing_ctrl_(page_address,
                                      target_count,
                                      pc->ranges_dists[range_id]);
    if (ctrl == ALL_CTRLS) {
        for (ctrl = 0; ctrl < pc->n_ctrls; ++ctrl) {
            Controller* c = pc->d_ctrls[ctrl];
            const uint32_t queue = queue_hint % c->n_qps;
            submit_page_write(pc,
                              (c->d_qps) + queue,
                              queue,
                              backing_page * pc->n_blocks_per_page,
                              pc->n_blocks_per_page,
                              cache_page);
        }
        return 0;
    }

    Controller* c = pc->d_ctrls[ctrl];
    const uint32_t queue = queue_hint % c->n_qps;
    submit_page_write(pc,
                      (c->d_qps) + queue,
                      queue,
                      backing_page * pc->n_blocks_per_page,
                      pc->n_blocks_per_page,
                      cache_page);
    return 0;
}

__forceinline__
__device__
void page_cache_flush_one(page_cache_d_t* pc, const uint64_t page) {
    if (page >= pc->n_pages) {
        return;
    }
    if (pc->cache_pages[page].page_take_lock.load(simt::memory_order_relaxed) == FREE) {
        return;
    }
        uint64_t previous_global_address = pc->cache_pages[page].page_translation;
        //uint8_t previous_range = this->cache_pages[page].range_id;
        uint64_t previous_range = previous_global_address & pc->n_ranges_mask;
        uint64_t previous_address = previous_global_address >> pc->n_ranges_bits;
        //uint32_t new_state = BUSY;

        uint32_t expected_state = pc->ranges[previous_range][previous_address].state.load(simt::memory_order_relaxed);

        uint32_t d = expected_state & DIRTY;
        if (d) {
            int rc = page_cache_write_back_page(pc,
                                                previous_range,
                                                previous_address,
                                                page,
                                                get_smid());
            if (rc != 0) {
                const uint64_t backing_page = get_backing_page_(
                    pc->ranges_page_starts[previous_range],
                    previous_address,
                    page_cache_backing_target_count(pc),
                    pc->ranges_dists[previous_range]);
                page_cache_remote_fail("flush write failed",
                                       get_smid(),
                                       BAM_NVMF_OP_WRITE,
                                       backing_page * pc->n_blocks_per_page,
                                       pc->n_blocks_per_page,
                                       page,
                                       rc);
                return;
            }
            pc->ranges[previous_range][previous_address].state.fetch_and(~DIRTY);
        }
}

static __global__
void __flush(page_cache_d_t* pc, const bool cooperative_bounce) {
    if (cooperative_bounce && blockIdx.x == 0) {
        page_cache_remote_bounce_copy_service(pc, gridDim.x - 1);
        return;
    }

    const uint64_t worker_block = blockIdx.x - (cooperative_bounce ? 1u : 0u);
    const uint64_t page = threadIdx.x + worker_block * blockDim.x;
    page_cache_flush_one(pc, page);

    if (cooperative_bounce) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            atomicAdd(pc->remote_bounce_worker_blocks_done, 1u);
        }
    }
}

struct page_cache_t {


    //void* d_pc;

    //BufferPtr prp2_list_buf;
    page_cache_d_t pdt;
    //void* d_pc;
    //BufferPtr prp2_list_buf;
    //bool prps;
    pages_t*   h_ranges;
    uint64_t* h_ranges_page_starts;
    uint64_t* h_ranges_page_counts;
    data_dist_t* h_ranges_dists;
    page_cache_d_t* d_pc_ptr;

    DmaPtr pages_dma;
    DmaPtr prp_list_dma;
    BufferPtr remote_pages_buf;
    BufferPtr prp1_buf;
    BufferPtr prp2_buf;
    BufferPtr cache_pages_buf;
    //BufferPtr page_translation_buf;
    //BufferPtr page_take_lock_buf;
    BufferPtr ranges_buf;
    BufferPtr pc_buff;
    BufferPtr d_ctrls_buff;
    BufferPtr ranges_page_starts_buf;
    BufferPtr ranges_dists_buf;

    BufferPtr page_ticket_buf;
    BufferPtr ctrl_counter_buf;
    BufferPtr q_head_buf;
    BufferPtr q_tail_buf;
    BufferPtr q_lock_buf;
    BufferPtr extra_reads_buf;
    BufferPtr remote_tag_counter_buf;
    BufferPtr remote_queue_locks_buf;
    BufferPtr remote_completion_locks_buf;
    BufferPtr remote_completion_slot_tags_buf;
    BufferPtr remote_completion_slots_buf;
    BufferPtr remote_direct_completion_generations_buf;
    BufferPtr remote_direct_completion_slots_buf;
    BufferPtr remote_issue_count_buf;
    BufferPtr remote_read_issue_count_buf;
    BufferPtr remote_write_issue_count_buf;
    BufferPtr remote_other_issue_count_buf;
    BufferPtr remote_issue_count_per_queue_buf;
    BufferPtr remote_try_finish_pending_count_buf;
    BufferPtr remote_retry_eagain_count_buf;
    BufferPtr remote_submit_lock_eagain_count_buf;
    BufferPtr remote_submit_lock_eagain_count_per_queue_buf;
    BufferPtr remote_submit_batch_count_buf;
    BufferPtr remote_submit_batch_request_count_buf;
    BufferPtr remote_request_ring_full_eagain_count_buf;
    BufferPtr remote_completion_status_eagain_count_buf;
    BufferPtr remote_mailbox_hit_count_buf;
    BufferPtr remote_mailbox_fallback_count_buf;
    BufferPtr remote_progress_call_count_buf;
    BufferPtr remote_progress_pop_count_buf;
    BufferPtr remote_progress_empty_count_buf;
    BufferPtr remote_progress_lock_busy_count_buf;
    BufferPtr remote_progress_gate_skip_count_buf;
    BufferPtr remote_progress_quiet_until_buf;
    BufferPtr remote_progress_owner_tags_buf;
    BufferPtr legacy_submit_retry_cycles_buf;
    BufferPtr legacy_wait_poll_cycles_buf;
    BufferPtr remote_bounce_worker_blocks_done_buf;

    void sync_device_state() {
        cuda_err_chk(cudaMemcpy(d_pc_ptr, &pdt, sizeof(page_cache_d_t), cudaMemcpyHostToDevice));
    }

    void reset_remote_debug_counters() {
        if (pdt.remote_issue_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_issue_count, 0, sizeof(*pdt.remote_issue_count)));
        }
        if (pdt.remote_read_issue_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_read_issue_count, 0,
                                    sizeof(*pdt.remote_read_issue_count)));
        }
        if (pdt.remote_write_issue_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_write_issue_count, 0,
                                    sizeof(*pdt.remote_write_issue_count)));
        }
        if (pdt.remote_other_issue_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_other_issue_count, 0,
                                    sizeof(*pdt.remote_other_issue_count)));
        }
        if (pdt.legacy_submit_retry_cycles != nullptr) {
            cuda_err_chk(cudaMemset(pdt.legacy_submit_retry_cycles, 0,
                                    sizeof(*pdt.legacy_submit_retry_cycles)));
        }
        if (pdt.legacy_wait_poll_cycles != nullptr) {
            cuda_err_chk(cudaMemset(pdt.legacy_wait_poll_cycles, 0,
                                    sizeof(*pdt.legacy_wait_poll_cycles)));
        }
        if (pdt.remote_issue_count_per_queue != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_issue_count_per_queue, 0,
                                    pdt.remote_queue_lock_capacity *
                                        sizeof(simt::atomic<uint64_t, simt::thread_scope_device>)));
        }
        if (pdt.remote_try_finish_pending_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_try_finish_pending_count, 0,
                                    sizeof(*pdt.remote_try_finish_pending_count)));
        }
        if (pdt.remote_retry_eagain_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_retry_eagain_count, 0, sizeof(*pdt.remote_retry_eagain_count)));
        }
        if (pdt.remote_submit_lock_eagain_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_submit_lock_eagain_count, 0,
                                    sizeof(*pdt.remote_submit_lock_eagain_count)));
        }
        if (pdt.remote_submit_lock_eagain_count_per_queue != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_submit_lock_eagain_count_per_queue, 0,
                                    pdt.remote_queue_lock_capacity *
                                        sizeof(simt::atomic<uint64_t, simt::thread_scope_device>)));
        }
        if (pdt.remote_submit_batch_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_submit_batch_count, 0,
                                    sizeof(*pdt.remote_submit_batch_count)));
        }
        if (pdt.remote_submit_batch_request_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_submit_batch_request_count, 0,
                                    sizeof(*pdt.remote_submit_batch_request_count)));
        }
        if (pdt.remote_request_ring_full_eagain_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_request_ring_full_eagain_count, 0,
                                    sizeof(*pdt.remote_request_ring_full_eagain_count)));
        }
        if (pdt.remote_completion_status_eagain_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_completion_status_eagain_count, 0,
                                    sizeof(*pdt.remote_completion_status_eagain_count)));
        }
        if (pdt.remote_mailbox_hit_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_mailbox_hit_count, 0, sizeof(*pdt.remote_mailbox_hit_count)));
        }
        if (pdt.remote_mailbox_fallback_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_mailbox_fallback_count, 0,
                                    sizeof(*pdt.remote_mailbox_fallback_count)));
        }
        if (pdt.remote_progress_call_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_progress_call_count, 0,
                                    sizeof(*pdt.remote_progress_call_count)));
        }
        if (pdt.remote_progress_pop_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_progress_pop_count, 0,
                                    sizeof(*pdt.remote_progress_pop_count)));
        }
        if (pdt.remote_progress_empty_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_progress_empty_count, 0,
                                    sizeof(*pdt.remote_progress_empty_count)));
        }
        if (pdt.remote_progress_lock_busy_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_progress_lock_busy_count, 0,
                                    sizeof(*pdt.remote_progress_lock_busy_count)));
        }
        if (pdt.remote_progress_gate_skip_count != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_progress_gate_skip_count, 0,
                                    sizeof(*pdt.remote_progress_gate_skip_count)));
        }
        if (pdt.remote_progress_quiet_until != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_progress_quiet_until, 0,
                                    pdt.remote_queue_lock_capacity *
                                        sizeof(simt::atomic<uint64_t, simt::thread_scope_device>)));
        }
        if (pdt.remote_progress_owner_tags != nullptr) {
            cuda_err_chk(cudaMemset(pdt.remote_progress_owner_tags, 0,
                                    pdt.remote_queue_lock_capacity *
                                        sizeof(simt::atomic<uint64_t, simt::thread_scope_device>)));
        }
    }

    PageCacheRemoteDebugCounters snapshot_remote_debug_counters(bool reset = false) {
        PageCacheRemoteDebugCounters counters = {};

        if (pdt.remote_issue_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.issue_count, pdt.remote_issue_count,
                                    sizeof(counters.issue_count), cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_read_issue_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.read_issue_count,
                                    pdt.remote_read_issue_count,
                                    sizeof(counters.read_issue_count),
                                    cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_write_issue_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.write_issue_count,
                                    pdt.remote_write_issue_count,
                                    sizeof(counters.write_issue_count),
                                    cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_other_issue_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.other_issue_count,
                                    pdt.remote_other_issue_count,
                                    sizeof(counters.other_issue_count),
                                    cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_try_finish_pending_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.try_finish_pending_count, pdt.remote_try_finish_pending_count,
                                    sizeof(counters.try_finish_pending_count), cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_retry_eagain_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.retry_eagain_count, pdt.remote_retry_eagain_count,
                                    sizeof(counters.retry_eagain_count), cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_submit_lock_eagain_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.submit_lock_eagain_count,
                                    pdt.remote_submit_lock_eagain_count,
                                    sizeof(counters.submit_lock_eagain_count),
                                    cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_submit_batch_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.submit_batch_count,
                                    pdt.remote_submit_batch_count,
                                    sizeof(counters.submit_batch_count),
                                    cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_submit_batch_request_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.submit_batch_request_count,
                                    pdt.remote_submit_batch_request_count,
                                    sizeof(counters.submit_batch_request_count),
                                    cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_request_ring_full_eagain_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.request_ring_full_eagain_count,
                                    pdt.remote_request_ring_full_eagain_count,
                                    sizeof(counters.request_ring_full_eagain_count),
                                    cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_completion_status_eagain_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.completion_status_eagain_count,
                                    pdt.remote_completion_status_eagain_count,
                                    sizeof(counters.completion_status_eagain_count),
                                    cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_mailbox_hit_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.mailbox_hit_count, pdt.remote_mailbox_hit_count,
                                    sizeof(counters.mailbox_hit_count), cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_mailbox_fallback_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.mailbox_fallback_count, pdt.remote_mailbox_fallback_count,
                                    sizeof(counters.mailbox_fallback_count), cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_progress_call_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.progress_call_count, pdt.remote_progress_call_count,
                                    sizeof(counters.progress_call_count), cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_progress_pop_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.progress_pop_count, pdt.remote_progress_pop_count,
                                    sizeof(counters.progress_pop_count), cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_progress_empty_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.progress_empty_count, pdt.remote_progress_empty_count,
                                    sizeof(counters.progress_empty_count), cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_progress_lock_busy_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.progress_lock_busy_count, pdt.remote_progress_lock_busy_count,
                                    sizeof(counters.progress_lock_busy_count), cudaMemcpyDeviceToHost));
        }
        if (pdt.remote_progress_gate_skip_count != nullptr) {
            cuda_err_chk(cudaMemcpy(&counters.progress_gate_skip_count, pdt.remote_progress_gate_skip_count,
                                    sizeof(counters.progress_gate_skip_count), cudaMemcpyDeviceToHost));
        }

        if (reset) {
            reset_remote_debug_counters();
        }

        return counters;
    }

    void snapshot_remote_queue_debug_counters(std::vector<uint64_t>* issue_counts,
                                              std::vector<uint64_t>* submit_lock_eagain_counts) {
        size_t queue_count = pdt.remote_queue_pair_count != 0 ? pdt.remote_queue_pair_count : 0;

        if (issue_counts != nullptr) {
            issue_counts->assign(queue_count, 0);
            if (queue_count != 0 && pdt.remote_issue_count_per_queue != nullptr) {
                cuda_err_chk(cudaMemcpy(issue_counts->data(),
                                        pdt.remote_issue_count_per_queue,
                                        queue_count * sizeof(uint64_t),
                                        cudaMemcpyDeviceToHost));
            }
        }

        if (submit_lock_eagain_counts != nullptr) {
            submit_lock_eagain_counts->assign(queue_count, 0);
            if (queue_count != 0 && pdt.remote_submit_lock_eagain_count_per_queue != nullptr) {
                cuda_err_chk(cudaMemcpy(submit_lock_eagain_counts->data(),
                                        pdt.remote_submit_lock_eagain_count_per_queue,
                                        queue_count * sizeof(uint64_t),
                                        cudaMemcpyDeviceToHost));
            }
        }
    }

    void use_local_backend() {
        if (pdt.local_sector_size == 0 || pdt.d_ctrls == nullptr || pdt.n_ctrls == 0) {
            throw error("page_cache_t: remote-only cache cannot use the local backend");
        }
        pdt.io_backend = PAGE_CACHE_IO_BACKEND_LOCAL_NVME;
        pdt.remote_namespace_id = 0;
        pdt.remote_namespace_count = 0;
        pdt.remote_configured_queue_pair_count = 0;
        pdt.remote_namespace_num_sectors = 0;
        pdt.remote_buffer_id = 0;
        pdt.remote_queue_pair_count = 0;
        pdt.remote_flags = 0;
        pdt.remote_sector_size = 0;
        pdt.n_blocks_per_page = pdt.page_size / pdt.local_sector_size;
        pdt.remote_request_rings = nullptr;
          pdt.remote_completion_rings = nullptr;
          pdt.remote_bounce_ack_rings = nullptr;
          pdt.remote_bounce_jobs = nullptr;
          pdt.remote_bounce_job_count = 0;
          pdt.remote_queue_status = nullptr;
          pdt.remote_queue_locks = nullptr;
          pdt.remote_completion_locks = nullptr;
          pdt.remote_completion_slot_tags = nullptr;
          pdt.remote_completion_slots = nullptr;
          pdt.remote_direct_completion_generations = nullptr;
          pdt.remote_direct_completion_slots = nullptr;
          pdt.remote_direct_completion_slot_count = 0;
          pdt.remote_issue_count = nullptr;
          pdt.remote_read_issue_count = nullptr;
          pdt.remote_write_issue_count = nullptr;
          pdt.remote_other_issue_count = nullptr;
          pdt.remote_issue_count_per_queue = nullptr;
          pdt.remote_try_finish_pending_count = nullptr;
          pdt.remote_retry_eagain_count = nullptr;
          pdt.remote_submit_lock_eagain_count = nullptr;
          pdt.remote_submit_lock_eagain_count_per_queue = nullptr;
          pdt.remote_submit_batch_count = nullptr;
          pdt.remote_submit_batch_request_count = nullptr;
          pdt.remote_request_ring_full_eagain_count = nullptr;
          pdt.remote_completion_status_eagain_count = nullptr;
          pdt.remote_mailbox_hit_count = nullptr;
          pdt.remote_mailbox_fallback_count = nullptr;
          pdt.remote_progress_call_count = nullptr;
          pdt.remote_progress_pop_count = nullptr;
          pdt.remote_progress_empty_count = nullptr;
          pdt.remote_progress_lock_busy_count = nullptr;
          pdt.remote_progress_gate_skip_count = nullptr;
          pdt.remote_progress_quiet_until = nullptr;
          pdt.remote_progress_owner_tags = nullptr;
          pdt.remote_queue_lock_capacity = 0;
          pdt.remote_completion_slot_count = 0;
          sync_device_state();
      }

    void attach_remote_ring_backend(GpuRingView* d_request_rings,
                                    GpuRingView* d_completion_rings,
                                    GpuRingView* d_bounce_ack_rings,
                                    GpuBounceCopyJob* d_bounce_jobs,
                                    uint32_t bounce_job_count,
                                    uint32_t queue_pair_count,
                                    uint32_t sector_size,
                                    uint32_t buffer_id,
                                    uint32_t flags = 0,
                                    GpuRemoteQueueStatus* d_queue_status = nullptr,
                                    uint32_t namespace_id = 0,
                                    uint64_t namespace_num_sectors = 0) {
        const uint32_t supported_flags =
            PAGE_CACHE_REMOTE_F_BOUNCE_COPY | PAGE_CACHE_REMOTE_F_COOPERATIVE_BOUNCE;
        if (sector_size == 0) {
            throw error("page_cache_t: remote sector_size must be non-zero");
        }
        if (pdt.page_size % sector_size != 0) {
            throw error("page_cache_t: page_size must align to remote sector_size");
        }
        if (queue_pair_count == 0 || d_request_rings == nullptr ||
            d_completion_rings == nullptr) {
            throw error("page_cache_t: remote request/completion rings and queues are required");
        }
        if (buffer_id == 0) {
            throw error("page_cache_t: remote buffer_id must be non-zero");
        }
        if ((flags & ~supported_flags) != 0 ||
            ((flags & PAGE_CACHE_REMOTE_F_BOUNCE_COPY) != 0 &&
             (flags & PAGE_CACHE_REMOTE_F_COOPERATIVE_BOUNCE) != 0)) {
            throw error("page_cache_t: invalid remote backend flags");
        }
        if ((flags & supported_flags) != 0 && d_bounce_ack_rings == nullptr) {
            throw error("page_cache_t: bounce backend requires acknowledgement rings");
        }
        if (pdt.remote_configured_queue_pair_count != 0 &&
            queue_pair_count != pdt.remote_configured_queue_pair_count) {
            throw error("page_cache_t: attached remote queue count does not match configuration");
        }
        if (pdt.remote_sector_size != 0 && sector_size != pdt.remote_sector_size) {
            throw error("page_cache_t: attached remote sector size does not match configuration");
        }
        if (namespace_id == 0) {
            namespace_id = pdt.remote_namespace_id;
        }
        if (namespace_num_sectors == 0) {
            namespace_num_sectors = pdt.remote_namespace_num_sectors;
        }
        if (namespace_id == 0 || namespace_num_sectors == 0) {
            throw error("page_cache_t: attached remote namespace metadata is incomplete");
        }
        if (pdt.remote_namespace_id != 0 && namespace_id != pdt.remote_namespace_id) {
            throw error("page_cache_t: attached remote namespace id does not match configuration");
        }
        if (pdt.remote_namespace_num_sectors != 0 &&
            namespace_num_sectors != pdt.remote_namespace_num_sectors) {
            throw error("page_cache_t: attached remote namespace capacity does not match configuration");
        }
        const uint64_t namespace_pages = namespace_num_sectors /
            (pdt.page_size / sector_size);
        for (uint64_t range_id = 0; range_id < pdt.n_ranges; ++range_id) {
            if (h_ranges_page_starts[range_id] >
                std::numeric_limits<uint64_t>::max() - h_ranges_page_counts[range_id] ||
                h_ranges_page_starts[range_id] + h_ranges_page_counts[range_id] >
                    namespace_pages) {
                throw error("page_cache_t: existing range exceeds attached remote namespace capacity");
            }
        }
        pdt.io_backend = PAGE_CACHE_IO_BACKEND_REMOTE_RING;
        pdt.remote_namespace_id = namespace_id;
        pdt.remote_namespace_count = 1;
        pdt.remote_configured_queue_pair_count = queue_pair_count;
        pdt.remote_namespace_num_sectors = namespace_num_sectors;
        pdt.remote_buffer_id = buffer_id;
        pdt.remote_queue_pair_count = queue_pair_count;
        pdt.remote_flags = flags;
        pdt.remote_sector_size = sector_size;
        pdt.n_blocks_per_page = pdt.page_size / sector_size;
        pdt.remote_request_rings = d_request_rings;
        pdt.remote_completion_rings = d_completion_rings;
        pdt.remote_bounce_ack_rings = d_bounce_ack_rings;
        pdt.remote_bounce_jobs = d_bounce_jobs;
        pdt.remote_bounce_job_count = bounce_job_count;
        if ((flags & PAGE_CACHE_REMOTE_F_COOPERATIVE_BOUNCE) != 0 &&
            (d_bounce_jobs == nullptr || bounce_job_count == 0 ||
             pdt.remote_bounce_worker_blocks_done == nullptr)) {
            throw error("page_cache_t: cooperative bounce resources are missing");
        }
        pdt.remote_queue_status = d_queue_status;
        if (queue_pair_count > pdt.remote_queue_lock_capacity) {
            throw error("page_cache_t: remote queue_pair_count exceeds remote_queue_lock_capacity");
        }
        pdt.remote_queue_locks = (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_queue_locks_buf.get();
        cuda_err_chk(cudaMemset(pdt.remote_queue_locks, 0,
                                queue_pair_count * sizeof(simt::atomic<uint64_t, simt::thread_scope_device>)));
        pdt.remote_completion_locks =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_completion_locks_buf.get();
        cuda_err_chk(cudaMemset(pdt.remote_completion_locks, 0,
                                queue_pair_count * sizeof(simt::atomic<uint64_t, simt::thread_scope_device>)));
        const uint64_t direct_completion_slot_count =
            static_cast<uint64_t>(queue_pair_count) * pdt.remote_completion_slot_count;
        if (direct_completion_slot_count > pdt.remote_direct_completion_slot_count) {
            throw error("page_cache_t: direct completion capacity is too small");
        }
        cuda_err_chk(cudaMemset(pdt.remote_direct_completion_generations,
                                0,
                                direct_completion_slot_count *
                                    sizeof(simt::atomic<uint64_t, simt::thread_scope_device>)));
          cuda_err_chk(cudaMemset(pdt.remote_completion_slot_tags, 0,
                                  queue_pair_count * pdt.remote_completion_slot_count *
                                      sizeof(simt::atomic<uint64_t, simt::thread_scope_device>)));
          reset_remote_debug_counters();
          sync_device_state();
      }

    void* remote_backing_buffer_device_addr() const {
        return pdt.base_addr;
    }

    uint64_t remote_backing_buffer_bytes() const {
        return pdt.page_size * pdt.n_pages;
    }

    bool cooperative_bounce_enabled() const {
        return (pdt.remote_flags & PAGE_CACHE_REMOTE_F_COOPERATIVE_BOUNCE) != 0;
    }

    void prepare_cooperative_bounce_kernel(cudaStream_t stream = 0) {
        if (!cooperative_bounce_enabled()) {
            return;
        }
        cuda_err_chk(cudaMemsetAsync(pdt.remote_bounce_jobs,
                                    0,
                                    pdt.remote_bounce_job_count * sizeof(GpuBounceCopyJob),
                                    stream));
        cuda_err_chk(cudaMemsetAsync(pdt.remote_bounce_worker_blocks_done,
                                    0,
                                    sizeof(*pdt.remote_bounce_worker_blocks_done),
                                    stream));
    }

    void print_reset_stats(void) {
        uint64_t v = 0;
        cuda_err_chk(cudaMemcpy(&v, pdt.extra_reads, sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaMemcpyDeviceToHost));

        cuda_err_chk(cudaMemset(pdt.extra_reads, 0, sizeof(simt::atomic<uint64_t, simt::thread_scope_device>)));

//        printf("Cache Extra Reads: %llu\n", v);
    }

    void flush_cache(cudaStream_t stream = 0) {
        size_t threads = 64;
        size_t n_blocks = (pdt.n_pages + threads - 1) / threads;
        const bool cooperative_bounce = cooperative_bounce_enabled();

        if (cooperative_bounce) {
            cuda_err_chk(cudaMemsetAsync(pdt.remote_bounce_worker_blocks_done,
                                        0,
                                        sizeof(*pdt.remote_bounce_worker_blocks_done),
                                        stream));
        }
        __flush<<<n_blocks + (cooperative_bounce ? 1 : 0), threads, 0, stream>>>(
            d_pc_ptr, cooperative_bounce);


    }

    template <typename T>
    void add_range(range_t<T>* range) {
        if (range == nullptr) {
            throw error("page_cache_t: range must be non-null");
        }
        if (range->rdt.dist != REPLICATE && range->rdt.dist != STRIPE) {
            throw error("page_cache_t: range has an invalid data distribution");
        }
        if (pdt.io_backend == PAGE_CACHE_IO_BACKEND_REMOTE_RING) {
            if (pdt.remote_namespace_count != 1 ||
                pdt.remote_namespace_num_sectors == 0 ||
                pdt.n_blocks_per_page == 0) {
                throw error("page_cache_t: remote namespace geometry is invalid");
            }
            if (range->rdt.page_start >
                std::numeric_limits<uint64_t>::max() - range->rdt.page_count) {
                throw error("page_cache_t: remote range page interval overflows uint64_t");
            }
            const uint64_t range_end_page =
                range->rdt.page_start + range->rdt.page_count;
            if (range_end_page >
                pdt.remote_namespace_num_sectors / pdt.n_blocks_per_page) {
                throw error("page_cache_t: remote range exceeds namespace capacity");
            }
        }
        if (pdt.n_ranges >= pdt.range_cap) {
            throw error("page_cache_t: range capacity exceeded");
        }
        range->rdt.range_id  = pdt.n_ranges++;
        h_ranges[range->rdt.range_id] = range->rdt.pages;
        h_ranges_page_starts[range->rdt.range_id] = range->rdt.page_start;
        h_ranges_page_counts[range->rdt.range_id] = range->rdt.page_count;
        h_ranges_dists[range->rdt.range_id] = range->rdt.dist;
        cuda_err_chk(cudaMemcpy(pdt.ranges_page_starts, h_ranges_page_starts, pdt.n_ranges * sizeof(uint64_t), cudaMemcpyHostToDevice));
        cuda_err_chk(cudaMemcpy(pdt.ranges, h_ranges, pdt.n_ranges* sizeof(pages_t), cudaMemcpyHostToDevice));
        cuda_err_chk(cudaMemcpy(pdt.ranges_dists, h_ranges_dists, pdt.n_ranges* sizeof(data_dist_t), cudaMemcpyHostToDevice));
        sync_device_state();

    }

    page_cache_t(const uint64_t ps,
                 const uint64_t np,
                 const uint32_t cudaDevice,
                 const Controller& ctrl,
                 const uint64_t max_range,
                 const std::vector<Controller*>& ctrls,
                 const uint32_t remote_queue_capacity_hint = 0)
        : page_cache_t(ps,
                       np,
                       cudaDevice,
                       &ctrl,
                       max_range,
                       ctrls,
                       remote_queue_capacity_hint,
                       static_cast<uint32_t>(ctrl.queue_depth),
                       0,
                       0,
                       0,
                       0) {}

    page_cache_t(const uint64_t ps,
                 const uint64_t np,
                 const uint32_t cudaDevice,
                 const uint64_t max_range,
                 const RemotePageCacheConfig& remote)
        : page_cache_t(ps,
                       np,
                       cudaDevice,
                       nullptr,
                       max_range,
                       std::vector<Controller*>(),
                       remote.queue_count,
                       remote.max_outstanding,
                       remote.sector_size,
                       remote.namespace_id,
                       remote.namespace_count,
                       remote.namespace_num_sectors) {}

    page_cache_t(const uint64_t ps,
                 const uint64_t np,
                 const uint32_t cudaDevice,
                 const Controller* ctrl,
                 const uint64_t max_range,
                 const std::vector<Controller*>& ctrls,
                 const uint32_t remote_queue_capacity_hint,
                 const uint32_t completion_depth_hint,
                 const uint32_t remote_sector_size,
                 const uint32_t remote_namespace_id,
                 const uint32_t remote_namespace_count,
                 const uint64_t remote_namespace_num_sectors) {
        pdt = {};
        const bool has_local_controller = ctrl != nullptr;
        if (ps == 0 || np == 0) {
            throw error("page_cache_t: page size and page count must be non-zero");
        }
        if (has_local_controller && ctrls.empty()) {
            throw error("page_cache_t: local backend requires at least one controller");
        }
        if (!has_local_controller &&
            (remote_queue_capacity_hint == 0 ||
             completion_depth_hint == 0 ||
             remote_sector_size == 0 ||
             remote_namespace_id == 0 ||
             remote_namespace_count == 0 ||
             remote_namespace_num_sectors == 0)) {
            throw error("page_cache_t: remote-only configuration is incomplete");
        }
        if (!has_local_controller && remote_namespace_count != 1) {
            throw error("page_cache_t: the remote service currently supports exactly one namespace");
        }
        if (!has_local_controller && ps % remote_sector_size != 0) {
            throw error("page_cache_t: page_size must align to remote sector_size");
        }
        if (np > std::numeric_limits<uint64_t>::max() / ps) {
            throw error("page_cache_t: cache size overflows uint64_t");
        }

        int device_clock_rate_khz = 0;
        uint32_t local_queue_capacity = has_local_controller ?
            static_cast<uint32_t>(ctrl->n_qps) *
                static_cast<uint32_t>(std::max<size_t>(1, ctrls.size())) :
            1;
        uint32_t remote_queue_lock_capacity = std::max<uint32_t>(
            std::max<uint32_t>(1, local_queue_capacity),
            remote_queue_capacity_hint);
        uint32_t remote_completion_slot_count =
            std::max<uint32_t>(512, std::max<uint32_t>(1, completion_depth_hint) * 8);
        uint64_t remote_direct_completion_slot_count = std::max<uint64_t>(
            np,
            static_cast<uint64_t>(remote_queue_lock_capacity) *
                remote_completion_slot_count);

        cuda_err_chk(cudaDeviceGetAttribute(&device_clock_rate_khz,
                                            cudaDevAttrClockRate,
                                            cudaDevice));
        /* clockRate is kHz; fail a wedged completion store after five seconds. */
        pdt.remote_progress_watchdog_cycles =
            (uint64_t)std::max(1, device_clock_rate_khz) * 1000ULL * 5ULL;

        ctrl_counter_buf = createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        q_head_buf = createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        q_tail_buf = createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        q_lock_buf = createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        extra_reads_buf = createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_tag_counter_buf = createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_queue_locks_buf = createBuffer(remote_queue_lock_capacity * sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_completion_locks_buf =
            createBuffer(remote_queue_lock_capacity * sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        pdt.remote_completion_slot_count = remote_completion_slot_count;
        remote_completion_slot_tags_buf =
            createBuffer(remote_queue_lock_capacity * pdt.remote_completion_slot_count *
                             sizeof(simt::atomic<uint64_t, simt::thread_scope_device>),
                         cudaDevice);
        remote_completion_slots_buf =
            createBuffer(remote_queue_lock_capacity * pdt.remote_completion_slot_count *
                             sizeof(GpuCompletionDesc),
                         cudaDevice);
        remote_direct_completion_generations_buf =
            createBuffer(remote_direct_completion_slot_count *
                             sizeof(simt::atomic<uint64_t, simt::thread_scope_device>),
                         cudaDevice);
        remote_direct_completion_slots_buf =
            createBuffer(remote_direct_completion_slot_count * sizeof(GpuCompletionDesc),
                         cudaDevice);
        remote_issue_count_buf = createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_read_issue_count_buf = createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_write_issue_count_buf = createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_other_issue_count_buf = createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_issue_count_per_queue_buf =
            createBuffer(remote_queue_lock_capacity * sizeof(simt::atomic<uint64_t, simt::thread_scope_device>),
                         cudaDevice);
        remote_try_finish_pending_count_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_retry_eagain_count_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_submit_lock_eagain_count_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_submit_lock_eagain_count_per_queue_buf =
            createBuffer(remote_queue_lock_capacity * sizeof(simt::atomic<uint64_t, simt::thread_scope_device>),
                         cudaDevice);
        remote_submit_batch_count_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_submit_batch_request_count_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_request_ring_full_eagain_count_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_completion_status_eagain_count_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_mailbox_hit_count_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_mailbox_fallback_count_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_progress_call_count_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_progress_pop_count_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_progress_empty_count_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_progress_lock_busy_count_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_progress_gate_skip_count_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_progress_quiet_until_buf =
            createBuffer(remote_queue_lock_capacity * sizeof(simt::atomic<uint64_t, simt::thread_scope_device>),
                         cudaDevice);
        remote_progress_owner_tags_buf =
            createBuffer(remote_queue_lock_capacity * sizeof(simt::atomic<uint64_t, simt::thread_scope_device>),
                         cudaDevice);
        legacy_submit_retry_cycles_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        legacy_wait_poll_cycles_buf =
            createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
        remote_bounce_worker_blocks_done_buf = createBuffer(sizeof(uint32_t), cudaDevice);
        pdt.ctrl_counter = (simt::atomic<uint64_t, simt::thread_scope_device>*)ctrl_counter_buf.get();
        pdt.page_size = ps;
        pdt.q_head = (simt::atomic<uint64_t, simt::thread_scope_device>*)q_head_buf.get();
        pdt.q_tail = (simt::atomic<uint64_t, simt::thread_scope_device>*)q_tail_buf.get();
        pdt.q_lock = (simt::atomic<uint64_t, simt::thread_scope_device>*)q_lock_buf.get();
        pdt.extra_reads = (simt::atomic<uint64_t, simt::thread_scope_device>*)extra_reads_buf.get();
        pdt.remote_tag_counter = (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_tag_counter_buf.get();
        pdt.remote_queue_locks = nullptr;
        pdt.remote_completion_locks = (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_completion_locks_buf.get();
        pdt.remote_completion_slot_tags =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_completion_slot_tags_buf.get();
        pdt.remote_completion_slots = (GpuCompletionDesc*)remote_completion_slots_buf.get();
        pdt.remote_direct_completion_generations =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)
                remote_direct_completion_generations_buf.get();
        pdt.remote_direct_completion_slots =
            (GpuCompletionDesc*)remote_direct_completion_slots_buf.get();
        pdt.remote_direct_completion_slot_count = remote_direct_completion_slot_count;
        pdt.remote_issue_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_issue_count_buf.get();
        pdt.remote_read_issue_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_read_issue_count_buf.get();
        pdt.remote_write_issue_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_write_issue_count_buf.get();
        pdt.remote_other_issue_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_other_issue_count_buf.get();
        pdt.remote_issue_count_per_queue =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_issue_count_per_queue_buf.get();
        pdt.remote_try_finish_pending_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_try_finish_pending_count_buf.get();
        pdt.remote_retry_eagain_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_retry_eagain_count_buf.get();
        pdt.remote_submit_lock_eagain_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_submit_lock_eagain_count_buf.get();
        pdt.remote_submit_lock_eagain_count_per_queue =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_submit_lock_eagain_count_per_queue_buf.get();
        pdt.remote_submit_batch_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_submit_batch_count_buf.get();
        pdt.remote_submit_batch_request_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)
                remote_submit_batch_request_count_buf.get();
        pdt.remote_request_ring_full_eagain_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_request_ring_full_eagain_count_buf.get();
        pdt.remote_completion_status_eagain_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_completion_status_eagain_count_buf.get();
        pdt.remote_mailbox_hit_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_mailbox_hit_count_buf.get();
        pdt.remote_mailbox_fallback_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_mailbox_fallback_count_buf.get();
        pdt.remote_progress_call_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_progress_call_count_buf.get();
        pdt.remote_progress_pop_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_progress_pop_count_buf.get();
        pdt.remote_progress_empty_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_progress_empty_count_buf.get();
        pdt.remote_progress_lock_busy_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_progress_lock_busy_count_buf.get();
        pdt.remote_progress_gate_skip_count =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_progress_gate_skip_count_buf.get();
        pdt.legacy_submit_retry_cycles =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)legacy_submit_retry_cycles_buf.get();
        pdt.legacy_wait_poll_cycles =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)legacy_wait_poll_cycles_buf.get();
        pdt.remote_progress_quiet_until =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_progress_quiet_until_buf.get();
        pdt.remote_progress_owner_tags =
            (simt::atomic<uint64_t, simt::thread_scope_device>*)remote_progress_owner_tags_buf.get();
        pdt.remote_bounce_worker_blocks_done =
            (uint32_t*)remote_bounce_worker_blocks_done_buf.get();
        pdt.remote_queue_lock_capacity = remote_queue_lock_capacity;
        pdt.page_size_minus_1 = ps - 1;
        pdt.n_pages = np;
        pdt.ctrl_page_size = has_local_controller ? ctrl->ctrl->page_size : ps;
        pdt.n_pages_minus_1 = np - 1;
        pdt.n_ctrls = ctrls.size();
        pdt.io_backend = has_local_controller ?
            PAGE_CACHE_IO_BACKEND_LOCAL_NVME :
            PAGE_CACHE_IO_BACKEND_REMOTE_RING;
        pdt.remote_namespace_id = has_local_controller ? 0 : remote_namespace_id;
        pdt.remote_namespace_count = has_local_controller ? 0 : remote_namespace_count;
        pdt.remote_configured_queue_pair_count = has_local_controller ?
            0 : remote_queue_capacity_hint;
        pdt.remote_namespace_num_sectors = has_local_controller ?
            0 : remote_namespace_num_sectors;
        pdt.remote_buffer_id = 0;
        pdt.remote_queue_pair_count = 0;
        pdt.remote_flags = 0;
        pdt.local_sector_size = has_local_controller ? ctrl->blk_size : 0;
        pdt.remote_sector_size = has_local_controller ? 0 : remote_sector_size;
        pdt.remote_request_rings = nullptr;
        pdt.remote_completion_rings = nullptr;
        pdt.remote_bounce_ack_rings = nullptr;
        pdt.remote_bounce_jobs = nullptr;
        pdt.remote_bounce_job_count = 0;
        pdt.remote_queue_status = nullptr;
        cuda_err_chk(cudaMemset(pdt.ctrl_counter, 0, sizeof(*pdt.ctrl_counter)));
        cuda_err_chk(cudaMemset(pdt.q_head, 0, sizeof(*pdt.q_head)));
        cuda_err_chk(cudaMemset(pdt.q_tail, 0, sizeof(*pdt.q_tail)));
        cuda_err_chk(cudaMemset(pdt.q_lock, 0, sizeof(*pdt.q_lock)));
        cuda_err_chk(cudaMemset(pdt.extra_reads, 0, sizeof(*pdt.extra_reads)));
        cuda_err_chk(cudaMemset(pdt.remote_tag_counter, 0, sizeof(*pdt.remote_tag_counter)));
        cuda_err_chk(cudaMemset(pdt.remote_direct_completion_generations,
                                0,
                                pdt.remote_direct_completion_slot_count *
                                    sizeof(*pdt.remote_direct_completion_generations)));
        cuda_err_chk(cudaMemset(pdt.remote_bounce_worker_blocks_done,
                                0,
                                sizeof(*pdt.remote_bounce_worker_blocks_done)));
        if (has_local_controller) {
            d_ctrls_buff = createBuffer(pdt.n_ctrls * sizeof(Controller*), cudaDevice);
            pdt.d_ctrls = (Controller**) d_ctrls_buff.get();
        } else {
            pdt.d_ctrls = nullptr;
        }
        pdt.n_blocks_per_page = ps / (has_local_controller ?
                                      pdt.local_sector_size :
                                      pdt.remote_sector_size);
        pdt.n_cachelines_for_states = np/STATES_PER_CACHELINE;
        if (has_local_controller) {
            for (size_t k = 0; k < pdt.n_ctrls; k++) {
                cuda_err_chk(cudaMemcpy(pdt.d_ctrls+k,
                                        &(ctrls[k]->d_ctrl_ptr),
                                        sizeof(Controller*),
                                        cudaMemcpyHostToDevice));
            }
        }
        //n_ctrls = ctrls.size();
        //d_ctrls_buff = createBuffer(n_ctrls * sizeof(Controller*), cudaDevice);
        //d_ctrls = (Controller**) d_ctrls_buff.get();
        //for (size_t k = 0; k < n_ctrls; k++)
        //    cuda_err_chk(cudaMemcpy(d_ctrls+k, &(ctrls[k]->d_ctrl_ptr), sizeof(Controller*), cudaMemcpyHostToDevice));

        pdt.range_cap = max_range;
        pdt.n_ranges = 0;
        pdt.n_ranges_bits = (max_range == 1) ? 1 : std::log2(max_range);
        pdt.n_ranges_mask = max_range-1;
        pdt.page_size_log = std::log2(ps);
        ranges_buf = createBuffer(max_range * sizeof(pages_t), cudaDevice);
        pdt.ranges = (pages_t*)ranges_buf.get();
        h_ranges = new pages_t[max_range];

        h_ranges_page_starts = new uint64_t[max_range];
        std::memset(h_ranges_page_starts, 0, max_range * sizeof(uint64_t));
        h_ranges_page_counts = new uint64_t[max_range];
        std::memset(h_ranges_page_counts, 0, max_range * sizeof(uint64_t));

        //pages_translation_buf = createBuffer(np * sizeof(uint32_t), cudaDevice);
        //pdt.page_translation = (uint32_t*)page_translation_buf.get();
        //page_translation_buf = createBuffer(np * sizeof(padded_struct_pc), cudaDevice);
        //page_translation = (padded_struct_pc*)page_translation_buf.get();

        //page_take_lock_buf = createBuffer(np * sizeof(padded_struct_pc), cudaDevice);
        //pdt.page_take_lock =  (padded_struct_pc*)page_take_lock_buf.get();

        cache_pages_buf = createBuffer(np * sizeof(cache_page_t), cudaDevice);
        pdt.cache_pages = (cache_page_t*)cache_pages_buf.get();

        ranges_page_starts_buf = createBuffer(max_range * sizeof(uint64_t), cudaDevice);
        pdt.ranges_page_starts = (uint64_t*) ranges_page_starts_buf.get();

        page_ticket_buf = createBuffer(1 * sizeof(padded_struct_pc), cudaDevice);
        pdt.page_ticket =  (padded_struct_pc*)page_ticket_buf.get();
        cuda_err_chk(cudaMemset(pdt.page_ticket, 0, sizeof(padded_struct_pc)));
        //std::vector<padded_struct_pc> tps(np, FREE);
        cache_page_t* tps = new cache_page_t[np];
        for (size_t i = 0; i < np; i++)
            tps[i].page_take_lock = FREE;
        cuda_err_chk(cudaMemcpy(pdt.cache_pages, tps, np*sizeof(cache_page_t), cudaMemcpyHostToDevice));
        delete tps;

        ranges_dists_buf = createBuffer(max_range * sizeof(data_dist_t), cudaDevice);
        pdt.ranges_dists = (data_dist_t*)ranges_dists_buf.get();
        h_ranges_dists = new data_dist_t[max_range];

        uint64_t cache_size = ps*np;
        if (!has_local_controller) {
            remote_pages_buf = createBuffer(cache_size, cudaDevice);
            pdt.base_addr = static_cast<uint8_t*>(remote_pages_buf.get());
            pdt.prp1 = nullptr;
            pdt.prp2 = nullptr;
            pdt.prps = false;
        } else {
        this->pages_dma = createDma(ctrl->ctrl, NVM_PAGE_ALIGN(cache_size, 1UL << 16), cudaDevice);
        pdt.base_addr = (uint8_t*) this->pages_dma.get()->vaddr;
        const uint32_t uints_per_page = ctrl->ctrl->page_size / sizeof(uint64_t);
        if ((pdt.page_size > (ctrl->ctrl->page_size * uints_per_page)) || (np == 0) || (pdt.page_size < ctrl->ns.lba_data_size))
            throw error(string("page_cache_t: Can't have such page size or number of pages"));
        if (ps <= this->pages_dma.get()->page_size) {
            uint64_t how_many_in_one = ctrl->ctrl->page_size/ps;
            this->prp1_buf = createBuffer(np * sizeof(uint64_t), cudaDevice);
            pdt.prp1 = (uint64_t*) this->prp1_buf.get();
            uint64_t* temp = new uint64_t[how_many_in_one *  this->pages_dma.get()->n_ioaddrs];
            std::memset(temp, 0, how_many_in_one *  this->pages_dma.get()->n_ioaddrs);

            for (size_t i = 0; (i < this->pages_dma.get()->n_ioaddrs) ; i++) {
                for (size_t j = 0; (j < how_many_in_one); j++) {
                    temp[i*how_many_in_one + j] = ((uint64_t)this->pages_dma.get()->ioaddrs[i]) + j*ps;
                    //std::cout << std::dec << "\ti: " << i << "\tj: " << j << "\tindex: "<< (i*how_many_in_one + j) << "\t" << std::hex << (((uint64_t)this->pages_dma.get()->ioaddrs[i]) + j*ps) << std::dec << std::endl;
                }
            }
            cuda_err_chk(cudaMemcpy(pdt.prp1, temp, np * sizeof(uint64_t), cudaMemcpyHostToDevice));
            delete temp;
            //std::cout << "HERE1\n";
            //free(temp);
            //std::cout << "HERE2\n";
            pdt.prps = false;
        }

        else if ((ps > this->pages_dma.get()->page_size) && (ps <= (this->pages_dma.get()->page_size * 2))) {
            this->prp1_buf = createBuffer(np * sizeof(uint64_t), cudaDevice);
            pdt.prp1 = (uint64_t*) this->prp1_buf.get();
            this->prp2_buf = createBuffer(np * sizeof(uint64_t), cudaDevice);
            pdt.prp2 = (uint64_t*) this->prp2_buf.get();
            //uint64_t* temp1 = (uint64_t*) malloc(np * sizeof(uint64_t));
            uint64_t* temp1 = new uint64_t[np * sizeof(uint64_t)];
            std::memset(temp1, 0, np * sizeof(uint64_t));
            //uint64_t* temp2 = (uint64_t*) malloc(np * sizeof(uint64_t));
            uint64_t* temp2 = new uint64_t[np * sizeof(uint64_t)];
            std::memset(temp2, 0, np * sizeof(uint64_t));
            for (size_t i = 0; i < np; i++) {
                temp1[i] = ((uint64_t)this->pages_dma.get()->ioaddrs[i*2]);
                temp2[i] = ((uint64_t)this->pages_dma.get()->ioaddrs[i*2+1]);
            }
            cuda_err_chk(cudaMemcpy(pdt.prp1, temp1, np * sizeof(uint64_t), cudaMemcpyHostToDevice));
            cuda_err_chk(cudaMemcpy(pdt.prp2, temp2, np * sizeof(uint64_t), cudaMemcpyHostToDevice));

            delete temp1;
            delete temp2;
            pdt.prps = true;
        }
        else {
            this->prp1_buf = createBuffer(np * sizeof(uint64_t), cudaDevice);
            pdt.prp1 = (uint64_t*) this->prp1_buf.get();
            uint32_t prp_list_size =  ctrl->ctrl->page_size  * np;
            this->prp_list_dma = createDma(ctrl->ctrl, NVM_PAGE_ALIGN(prp_list_size, 1UL << 16), cudaDevice);
            this->prp2_buf = createBuffer(np * sizeof(uint64_t), cudaDevice);
            pdt.prp2 = (uint64_t*) this->prp2_buf.get();
            uint64_t* temp1 = new uint64_t[np * sizeof(uint64_t)];
            uint64_t* temp2 = new uint64_t[np * sizeof(uint64_t)];
            uint64_t* temp3 = new uint64_t[prp_list_size];
            std::memset(temp1, 0, np * sizeof(uint64_t));
            std::memset(temp2, 0, np * sizeof(uint64_t));
            std::memset(temp3, 0, prp_list_size);
            uint32_t how_many_in_one = ps /  ctrl->ctrl->page_size ;
            for (size_t i = 0; i < np; i++) {
                temp1[i] = ((uint64_t) this->pages_dma.get()->ioaddrs[i*how_many_in_one]);
                temp2[i] = ((uint64_t) this->prp_list_dma.get()->ioaddrs[i]);
                for(size_t j = 0; j < (how_many_in_one-1); j++) {
                    temp3[i*uints_per_page + j] = ((uint64_t) this->pages_dma.get()->ioaddrs[i*how_many_in_one + j + 1]);
                }
            }
            /*
              for (size_t i = 0; i < this->pages_dma.get()->n_ioaddrs; i+=how_many_in_one) {
              temp1[i/how_many_in_one] = ((uint64_t)this->pages_dma.get()->ioaddrs[i]);
              temp2[i/how_many_in_one] = ((uint64_t)this->prp_list_dma.get()->ioaddrs[i]);
              for (size_t j = 0; j < (how_many_in_one-1); j++) {

              temp3[(i/how_many_in_one)*uints_per_page + j] = ((uint64_t)this->pages_dma.get()->ioaddrs[i+1+j]);
              }
              }
            */

            cuda_err_chk(cudaMemcpy(pdt.prp1, temp1, np * sizeof(uint64_t), cudaMemcpyHostToDevice));
            cuda_err_chk(cudaMemcpy(pdt.prp2, temp2, np * sizeof(uint64_t), cudaMemcpyHostToDevice));
            cuda_err_chk(cudaMemcpy(this->prp_list_dma.get()->vaddr, temp3, prp_list_size, cudaMemcpyHostToDevice));

            delete temp1;
            delete temp2;
            delete temp3;
            pdt.prps = true;
        }
        }


        pc_buff = createBuffer(sizeof(page_cache_d_t), cudaDevice);
        d_pc_ptr = (page_cache_d_t*)pc_buff.get();
        sync_device_state();

    }

    ~page_cache_t() {
        delete[] h_ranges;
        delete[] h_ranges_page_starts;
        delete[] h_ranges_page_counts;
        delete[] h_ranges_dists;
    }





};



template <typename T>
struct range_d_t {
    uint64_t index_start;
    uint64_t count;
    uint64_t range_id;
    uint64_t page_start_offset;
    uint64_t page_size;
    uint64_t page_start;
    uint64_t page_count;
    size_t n_elems_per_page;
    data_dist_t dist;
    uint8_t* src;

    simt::atomic<uint64_t, simt::thread_scope_device> access_cnt;
    simt::atomic<uint64_t, simt::thread_scope_device> miss_cnt;
    simt::atomic<uint64_t, simt::thread_scope_device> hit_cnt;
    simt::atomic<uint64_t, simt::thread_scope_device> read_io_cnt;


    pages_t pages;
    //padded_struct_pc* page_addresses;
    //uint32_t* page_addresses;
    //padded_struct_pc* page_vals;  //len = num of pages for data
    //void* self_ptr;
    page_cache_d_t cache;
    //range_d_t(range_t<T>* rt);
    __forceinline__
    __device__
    uint64_t get_backing_page(const size_t i) const;
    __forceinline__
    __device__
    uint64_t get_backing_ctrl(const size_t i) const;
    __forceinline__
    __device__
    uint64_t get_sector_size() const;
    __forceinline__
    __device__
    uint64_t get_page(const size_t i) const;
    __forceinline__
    __device__
    uint64_t get_subindex(const size_t i) const;
    __forceinline__
    __device__
    uint64_t get_global_address(const size_t page) const;
    __forceinline__
    __device__
    void release_page(const size_t pg) const;
    __forceinline__
    __device__
    void release_page(const size_t pg, const uint32_t count) const;
    __forceinline__
    __device__
    uint64_t acquire_page(const size_t pg, const uint32_t count,
                          const bool write, const uint32_t ctrl,
                          const uint32_t queue,
                          LegacyBlockingWarpProfile* profile = nullptr,
                          const uint64_t edge_index = 0,
                          const uint64_t edge_end = 0) ;
    __forceinline__
    __device__
    PageCacheReadStatus try_acquire_page_read_async(const size_t pg,
                                                    const uint32_t queue,
                                                    const uint32_t logical_access_count,
                                                    const uint32_t miss_access_count,
                                                    PageCacheReadToken* token,
                                                    uint32_t* page_out);
    __forceinline__
    __device__
    PageCacheReadStatus try_acquire_page_async(const size_t pg,
                                               const uint32_t queue,
                                               const uint32_t logical_access_count,
                                               const uint32_t miss_access_count,
                                               const bool write,
                                               PageCacheReadToken* token,
                                               uint32_t* page_out);
    __forceinline__
    __device__
    PageCacheReadStatus poll_page_read_async(PageCacheReadToken* token,
                                             const uint32_t progress_budget,
                                             uint32_t* page_out);
    __forceinline__
    __device__
    void release_page_read_async(PageCacheReadToken* token) const;
    __forceinline__
    __device__
    void release_page_async(PageCacheReadToken* token) const;
    __forceinline__
    __device__
    void write_done(const size_t pg, const uint32_t count) const;
    __forceinline__
    __device__
    T operator[](const size_t i) ;
    __forceinline__
    __device__
    void operator()(const size_t i, const T val);
    __forceinline__
    __device__
    cache_page_t* get_cache_page(const size_t pg) const;
    __forceinline__
    __device__
    uint64_t get_cache_page_addr(const uint32_t page_trans) const;
    __forceinline__
    __device__
    void mark_page_dirty(const size_t index);
};

template <typename T>
struct range_t {
    range_d_t<T> rdt;

    range_d_t<T>* d_range_ptr;
    page_cache_d_t* cache;
    page_cache_t* host_cache;

    BufferPtr pages_buff;
    //BufferPtr page_addresses_buff;

    BufferPtr range_buff;



    range_t(uint64_t is, uint64_t count, uint64_t ps, uint64_t pc, uint64_t pso, uint64_t p_size, page_cache_t* c_h, uint32_t cudaDevice, data_dist_t dist = REPLICATE);
    void sync_cache_view();



};

template <typename T>
range_t<T>::range_t(uint64_t is, uint64_t count, uint64_t ps, uint64_t pc, uint64_t pso, uint64_t p_size, page_cache_t* c_h, uint32_t cudaDevice, data_dist_t dist) {
    rdt.access_cnt = 0;
    rdt.miss_cnt = 0;
    rdt.hit_cnt = 0;
    rdt.read_io_cnt = 0;
    rdt.index_start = is;
    rdt.count = count;
    //range_id = (c_h->range_count)++;
    rdt.page_start = ps;
    rdt.page_count = pc;
    rdt.page_size = c_h->pdt.page_size;
    rdt.page_start_offset = pso;
    rdt.dist = dist;
    size_t s = pc;//(rdt.page_end-rdt.page_start);//*page_size / c_h->page_size;
    rdt.n_elems_per_page = rdt.page_size / sizeof(T);
    cache = (page_cache_d_t*) c_h->d_pc_ptr;
    host_cache = c_h;
    pages_buff = createBuffer(s * sizeof(data_page_t), cudaDevice);
    rdt.pages = (pages_t) pages_buff.get();
    //std::vector<padded_struct_pc> ts(s, INVALID);
    data_page_t* ts = new data_page_t[s];
    for (size_t i = 0; i < s; i++) {
        ts[i].state = INVALID;
    }
    ////printf("S value: %llu\n", (unsigned long long)s);
    cuda_err_chk(cudaMemcpy(rdt.pages//_states
                            , ts, s * sizeof(data_page_t), cudaMemcpyHostToDevice));
    delete ts;

    //page_addresses_buff = createBuffer(s * sizeof(uint32_t), cudaDevice);
    //rdt.page_addresses = (uint32_t*) page_addresses_buff.get();
    //page_addresses_buff = createBuffer(s * sizeof(padded_struct_pc), cudaDevice);
    //page_addresses = (padded_struct_pc*) page_addresses_buff.get();

    range_buff = createBuffer(sizeof(range_d_t<T>), cudaDevice);
    d_range_ptr = (range_d_t<T>*)range_buff.get();
    //rdt.range_id  = c_h->pdt.n_ranges++;


    cuda_err_chk(cudaMemcpy(d_range_ptr, &rdt, sizeof(range_d_t<T>), cudaMemcpyHostToDevice));

    c_h->add_range(this);

    rdt.cache = c_h->pdt;
    cuda_err_chk(cudaMemcpy(d_range_ptr, &rdt, sizeof(range_d_t<T>), cudaMemcpyHostToDevice));

}

template <typename T>
void range_t<T>::sync_cache_view() {
    rdt.cache = host_cache->pdt;
    cuda_err_chk(cudaMemcpy(d_range_ptr, &rdt, sizeof(range_d_t<T>), cudaMemcpyHostToDevice));
}




template <typename T>
__forceinline__
__device__
uint64_t range_d_t<T>::get_backing_page(const size_t page_offset) const {
    return get_backing_page_(page_start,
                             page_offset,
                             page_cache_backing_target_count(&cache),
                             dist);
}




template <typename T>
__forceinline__
__device__
uint64_t range_d_t<T>::get_backing_ctrl(const size_t page_offset) const {
    return get_backing_ctrl_(page_offset,
                             page_cache_backing_target_count(&cache),
                             dist);
}

template <typename T>
__forceinline__
__device__
uint64_t range_d_t<T>::get_sector_size() const {
    return page_size;
}


template <typename T>
__forceinline__
__device__
uint64_t range_d_t<T>::get_page(const size_t i) const {
    uint64_t index = ((i - index_start) * sizeof(T) + page_start_offset) >> (cache.page_size_log);
    return index;
}
template <typename T>
__forceinline__
__device__
uint64_t range_d_t<T>::get_subindex(const size_t i) const {
    uint64_t index = ((i - index_start) * sizeof(T) + page_start_offset) & (cache.page_size_minus_1);
    return index;
}
template <typename T>
__forceinline__
__device__
uint64_t range_d_t<T>::get_global_address(const size_t page) const {
    return ((page << cache.n_ranges_bits) | range_id);
}
template <typename T>
__forceinline__
__device__
void range_d_t<T>::release_page(const size_t pg) const {
    uint64_t index = pg;
    pages[index].state.fetch_sub(1, simt::memory_order_release);
}

template <typename T>
__forceinline__
__device__
void range_d_t<T>::release_page(const size_t pg, const uint32_t count) const {
    uint64_t index = pg;
    pages[index].state.fetch_sub(count, simt::memory_order_release);
}

template <typename T>
__forceinline__
__device__
cache_page_t* range_d_t<T>::get_cache_page(const size_t pg) const {
    uint32_t page_trans = pages[pg].offset;
    return cache.get_cache_page(page_trans);
}

template <typename T>
__forceinline__
__device__
uint64_t range_d_t<T>::get_cache_page_addr(const uint32_t page_trans) const {
    return ((uint64_t)((cache.base_addr+(page_trans * cache.page_size))));
}

template <typename T>
__forceinline__
__device__
void range_d_t<T>::mark_page_dirty(const size_t index) {
    pages[index].state.fetch_or(DIRTY, simt::memory_order_relaxed);
}

template <typename T>
__forceinline__
__device__
PageCacheReadStatus range_d_t<T>::poll_page_read_async(
    PageCacheReadToken* token,
    const uint32_t progress_budget,
    uint32_t* page_out) {
    if (token == nullptr || page_out == nullptr ||
        token->logical_page >= page_count || token->range_id != range_id ||
        !token->pin_held) {
        return PAGE_CACHE_READ_ERROR;
    }

    const uint64_t page_index = token->logical_page;

    if (token->phase == PAGE_CACHE_READ_PHASE_EVICT_NEEDS_SUBMIT) {
        if (!page_cache_uses_remote_ring(&cache) ||
            (cache.remote_flags & PAGE_CACHE_REMOTE_F_COOPERATIVE_BOUNCE) != 0 ||
            token->victim_range >= cache.n_ranges) {
            token->error = -ENOTSUP;
            token->phase = PAGE_CACHE_READ_PHASE_ERROR;
            if (token->victim_range < cache.n_ranges) {
                cache.ranges[token->victim_range][token->victim_page].state.fetch_and(
                    DISABLE_BUSY_MASK, simt::memory_order_release);
            }
            if (token->cache_slot_lock_held) {
                cache.cache_pages[token->cache_slot].page_take_lock.store(
                    UNLOCKED, simt::memory_order_release);
                token->cache_slot_lock_held = false;
            }
            pages[page_index].state.fetch_and(
                DISABLE_BUSY_MASK, simt::memory_order_release);
            return PAGE_CACHE_READ_ERROR;
        }

        const uint64_t backing_page = get_backing_page_(
            cache.ranges_page_starts[token->victim_range],
            token->victim_page,
            page_cache_backing_target_count(&cache),
            cache.ranges_dists[token->victim_range]);
        const int issue_rc = page_cache_remote_try_issue_request_direct(
            &cache,
            page_cache_remote_queue(&cache, token->queue_hint),
            BAM_NVMF_OP_WRITE,
            backing_page * cache.n_blocks_per_page,
            cache.n_blocks_per_page,
            token->cache_slot,
            token->cache_slot,
            &token->request);

        if (issue_rc == -EAGAIN || issue_rc == -EBUSY) {
            return PAGE_CACHE_READ_RETRY;
        }
        if (issue_rc != 0) {
            token->error = issue_rc;
            token->phase = PAGE_CACHE_READ_PHASE_ERROR;
            cache.ranges[token->victim_range][token->victim_page].state.fetch_and(
                DISABLE_BUSY_MASK, simt::memory_order_release);
            if (token->cache_slot_lock_held) {
                cache.cache_pages[token->cache_slot].page_take_lock.store(
                    UNLOCKED, simt::memory_order_release);
                token->cache_slot_lock_held = false;
            }
            pages[page_index].state.fetch_and(
                DISABLE_BUSY_MASK, simt::memory_order_release);
            return PAGE_CACHE_READ_ERROR;
        }

        token->phase = PAGE_CACHE_READ_PHASE_EVICT_IN_FLIGHT;
        return PAGE_CACHE_READ_PENDING;
    }

    if (token->phase == PAGE_CACHE_READ_PHASE_EVICT_IN_FLIGHT) {
        GpuCompletionDesc completion = {};
        bool done = false;

        page_cache_remote_progress_completion_queue_with_transient_owner(
            &cache,
            token->request.remote_queue,
            progress_budget == 0 ? 1 : progress_budget,
            page_cache_remote_progress_thread_tag());

        const int finish_rc = page_cache_remote_try_finish_request(
            &cache,
            token->request.remote_queue,
            &token->request,
            &completion,
            &done);
        if (!done && finish_rc == 0) {
            return PAGE_CACHE_READ_PENDING;
        }
        if (finish_rc != 0 || !done ||
            (completion.flags & BAM_NVMF_CPL_F_DONE) == 0 ||
            completion.bytes_done != cache.page_size) {
            token->error = finish_rc != 0 ? finish_rc : -EIO;
            token->phase = PAGE_CACHE_READ_PHASE_ERROR;
            cache.ranges[token->victim_range][token->victim_page].state.fetch_and(
                DISABLE_BUSY_MASK, simt::memory_order_release);
            if (token->cache_slot_lock_held) {
                cache.cache_pages[token->cache_slot].page_take_lock.store(
                    UNLOCKED, simt::memory_order_release);
                token->cache_slot_lock_held = false;
            }
            pages[page_index].state.fetch_and(
                DISABLE_BUSY_MASK, simt::memory_order_release);
            return PAGE_CACHE_READ_ERROR;
        }

        /* The victim remains BUSY and its physical slot remains locked until
         * its writeback completion is visible.  Only then may the slot be
         * repurposed for the new page fill. */
        cache.ranges[token->victim_range][token->victim_page].state.fetch_and(
            CNT_MASK, simt::memory_order_release);
        cache.cache_pages[token->cache_slot].page_translation =
            (page_index << cache.n_ranges_bits) | range_id;
        token->victim_writeback_done = true;
        token->request = {};
        token->phase = PAGE_CACHE_READ_PHASE_NEEDS_SUBMIT;
        return PAGE_CACHE_READ_RETRY;
    }

    if (token->phase == PAGE_CACHE_READ_PHASE_NEEDS_SUBMIT) {
        if (!page_cache_uses_remote_ring(&cache) ||
            (cache.remote_flags & PAGE_CACHE_REMOTE_F_COOPERATIVE_BOUNCE) != 0) {
            token->error = -ENOTSUP;
            token->phase = PAGE_CACHE_READ_PHASE_ERROR;
            if (token->cache_slot_lock_held) {
                cache.cache_pages[token->cache_slot].page_take_lock.store(
                    UNLOCKED, simt::memory_order_release);
                token->cache_slot_lock_held = false;
            }
            pages[page_index].state.fetch_and(
                DISABLE_BUSY_MASK, simt::memory_order_release);
            return PAGE_CACHE_READ_ERROR;
        }

        const uint64_t backing_page = get_backing_page(page_index);
        const int issue_rc = page_cache_remote_try_issue_request_direct(
            &cache,
            page_cache_remote_queue(&cache, token->queue_hint),
            BAM_NVMF_OP_READ,
            backing_page * cache.n_blocks_per_page,
            cache.n_blocks_per_page,
            token->cache_slot,
            token->cache_slot,
            &token->request);

        if (issue_rc == -EAGAIN || issue_rc == -EBUSY) {
            return PAGE_CACHE_READ_RETRY;
        }
        if (issue_rc != 0) {
            token->error = issue_rc;
            token->phase = PAGE_CACHE_READ_PHASE_ERROR;
            if (token->cache_slot_lock_held) {
                cache.cache_pages[token->cache_slot].page_take_lock.store(
                    UNLOCKED, simt::memory_order_release);
                token->cache_slot_lock_held = false;
            }
            pages[page_index].state.fetch_and(
                DISABLE_BUSY_MASK, simt::memory_order_release);
            return PAGE_CACHE_READ_ERROR;
        }

        read_io_cnt.fetch_add(1, simt::memory_order_relaxed);
        token->phase = PAGE_CACHE_READ_PHASE_IN_FLIGHT;
        return PAGE_CACHE_READ_PENDING;
    }

    if (token->phase == PAGE_CACHE_READ_PHASE_IN_FLIGHT) {
        GpuCompletionDesc completion = {};
        bool done = false;

        page_cache_remote_progress_completion_queue_with_transient_owner(
            &cache,
            token->request.remote_queue,
            progress_budget == 0 ? 1 : progress_budget,
            page_cache_remote_progress_thread_tag());

        int finish_rc = page_cache_remote_try_finish_request(
            &cache,
            token->request.remote_queue,
            &token->request,
            &completion,
            &done);
        if (!done && finish_rc == 0) {
            return PAGE_CACHE_READ_PENDING;
        }
        if (finish_rc != 0 || !done ||
            (completion.flags & BAM_NVMF_CPL_F_DONE) == 0 ||
            completion.bytes_done != cache.page_size) {
            token->error = finish_rc != 0 ? finish_rc : -EIO;
            token->phase = PAGE_CACHE_READ_PHASE_ERROR;
            if (token->cache_slot_lock_held) {
                cache.cache_pages[token->cache_slot].page_take_lock.store(
                    UNLOCKED, simt::memory_order_release);
                token->cache_slot_lock_held = false;
            }
            pages[page_index].state.fetch_and(
                DISABLE_BUSY_MASK, simt::memory_order_release);
            return PAGE_CACHE_READ_ERROR;
        }

        /* Completion is the data-visibility boundary.  VALID must be the last
         * publication observed by followers of this logical page. */
        __threadfence_system();
        pages[page_index].offset = token->cache_slot;
        if (token->cache_slot_lock_held) {
            cache.cache_pages[token->cache_slot].page_take_lock.store(
                UNLOCKED, simt::memory_order_release);
            token->cache_slot_lock_held = false;
        }
        pages[page_index].state.fetch_xor(
            DISABLE_BUSY_ENABLE_VALID, simt::memory_order_release);
        token->phase = PAGE_CACHE_READ_PHASE_READY;
        *page_out = token->cache_slot;
        return PAGE_CACHE_READ_READY;
    }

    if (token->phase == PAGE_CACHE_READ_PHASE_FOLLOWER) {
        const uint32_t state = pages[page_index].state.load(
            simt::memory_order_acquire);
        const uint32_t page_state =
            (state >> (CNT_SHIFT + 1)) & 0x03;

        if (page_state == V_NB) {
            token->cache_slot = pages[page_index].offset;
            token->phase = PAGE_CACHE_READ_PHASE_READY;
            *page_out = token->cache_slot;
            return PAGE_CACHE_READ_READY;
        }
        if (page_state == NV_B || page_state == V_B) {
            return PAGE_CACHE_READ_PENDING;
        }

        /* The owner failed before publishing the page.  Drop this follower's
         * pin so the scheduler can start a fresh miss attempt. */
        pages[page_index].state.fetch_sub(1, simt::memory_order_release);
        token->pin_held = false;
        token->owner = false;
        token->phase = PAGE_CACHE_READ_PHASE_NONE;
        return PAGE_CACHE_READ_RETRY;
    }

    if (token->phase == PAGE_CACHE_READ_PHASE_READY) {
        *page_out = token->cache_slot;
        return PAGE_CACHE_READ_READY;
    }

    return PAGE_CACHE_READ_ERROR;
}

template <typename T>
__forceinline__
__device__
PageCacheReadStatus range_d_t<T>::try_acquire_page_async(
    const size_t pg,
    const uint32_t queue,
    const uint32_t logical_access_count,
    const uint32_t miss_access_count,
    const bool write,
    PageCacheReadToken* token,
    uint32_t* page_out) {
    if (token == nullptr || page_out == nullptr || pg >= page_count ||
        logical_access_count == 0 ||
        miss_access_count > logical_access_count) {
        return PAGE_CACHE_READ_ERROR;
    }

    if (token->pin_held) {
        return poll_page_read_async(token, 8, page_out);
    }

    token->logical_page = pg;
    token->range_id = range_id;
    token->queue_hint = queue;
    token->cache_slot = 0;
    token->error = 0;
    token->owner = false;
    token->write = write;
    token->cache_slot_lock_held = false;
    token->victim_writeback_done = false;
    token->victim_range = 0;
    token->victim_page = 0;
    token->phase = PAGE_CACHE_READ_PHASE_NONE;
    token->request = {};

    if (!token->logical_access_counted) {
        access_cnt.fetch_add(logical_access_count, simt::memory_order_relaxed);
        token->logical_access_counted = true;
    }

    const uint32_t observed = pages[pg].state.fetch_add(
        1, simt::memory_order_acquire);
    token->pin_held = true;
    const uint32_t observed_page_state =
        (observed >> (CNT_SHIFT + 1)) & 0x03;

    if (observed_page_state == V_NB) {
        hit_cnt.fetch_add(logical_access_count, simt::memory_order_relaxed);
        token->cache_slot = pages[pg].offset;
        token->phase = PAGE_CACHE_READ_PHASE_READY;
        *page_out = token->cache_slot;
        return PAGE_CACHE_READ_READY;
    }

    if (observed_page_state == NV_NB) {
        const uint32_t before_busy = pages[pg].state.fetch_or(
            BUSY, simt::memory_order_acquire);
        const uint32_t before_busy_page_state =
            (before_busy >> (CNT_SHIFT + 1)) & 0x03;

        if ((before_busy & BUSY) == 0 && before_busy_page_state == NV_NB) {
            if (!token->logical_miss_counted) {
                miss_cnt.fetch_add(
                    miss_access_count, simt::memory_order_relaxed);
                hit_cnt.fetch_add(
                    logical_access_count - miss_access_count,
                    simt::memory_order_relaxed);
                token->logical_miss_counted = true;
            }
            uint32_t cache_slot = 0;
            uint64_t victim_range = 0;
            uint64_t victim_page = 0;
            bool victim_dirty = false;
            bool slot_lock_held = false;
            const int slot_rc = cache.try_find_slot_async(
                pg,
                range_id,
                &cache_slot,
                &victim_range,
                &victim_page,
                &victim_dirty,
                &slot_lock_held);
            if (slot_rc != 0) {
                pages[pg].state.fetch_and(
                    DISABLE_BUSY_MASK, simt::memory_order_release);
                pages[pg].state.fetch_sub(1, simt::memory_order_release);
                token->pin_held = false;
                token->phase = PAGE_CACHE_READ_PHASE_NONE;
                return slot_rc == -EAGAIN ? PAGE_CACHE_READ_RETRY :
                                            PAGE_CACHE_READ_ERROR;
            }

            token->owner = true;
            token->cache_slot = cache_slot;
            token->victim_range = victim_range;
            token->victim_page = victim_page;
            token->cache_slot_lock_held = slot_lock_held;
            token->phase = victim_dirty ?
                PAGE_CACHE_READ_PHASE_EVICT_NEEDS_SUBMIT :
                PAGE_CACHE_READ_PHASE_NEEDS_SUBMIT;
            pages[pg].offset = cache_slot;
            return poll_page_read_async(token, 8, page_out);
        }

        if ((before_busy & BUSY) == 0) {
            pages[pg].state.fetch_and(
                DISABLE_BUSY_MASK, simt::memory_order_release);
        }
    }

    if (!token->logical_miss_counted) {
        /* A BUSY page already has an owner.  The blocking implementation
         * accounts followers as hits once that owner's fill completes. */
        hit_cnt.fetch_add(logical_access_count, simt::memory_order_relaxed);
        token->logical_miss_counted = true;
    }

    token->phase = PAGE_CACHE_READ_PHASE_FOLLOWER;
    return poll_page_read_async(token, 8, page_out);
}

template <typename T>
__forceinline__
__device__
PageCacheReadStatus range_d_t<T>::try_acquire_page_read_async(
    const size_t pg,
    const uint32_t queue,
    const uint32_t logical_access_count,
    const uint32_t miss_access_count,
    PageCacheReadToken* token,
    uint32_t* page_out) {
    return try_acquire_page_async(pg,
                                  queue,
                                  logical_access_count,
                                  miss_access_count,
                                  false,
                                  token,
                                  page_out);
}

template <typename T>
__forceinline__
__device__
void range_d_t<T>::release_page_read_async(PageCacheReadToken* token) const {
    release_page_async(token);
}

template <typename T>
__forceinline__
__device__
void range_d_t<T>::release_page_async(PageCacheReadToken* token) const {
    if (token == nullptr) {
        return;
    }
    if (token->pin_held && token->logical_page < page_count) {
        if (token->write) {
            /* All writers have finished touching the pinned cache page before
             * publishing DIRTY and making the pin evictable. */
            __threadfence();
            pages[token->logical_page].state.fetch_or(
                DIRTY, simt::memory_order_release);
        }
        pages[token->logical_page].state.fetch_sub(
            1, simt::memory_order_release);
    }
    *token = {};
}


template <typename T>
__forceinline__
__device__
uint64_t range_d_t<T>::acquire_page(
    const size_t pg, const uint32_t count, const bool write,
    const uint32_t ctrl_, const uint32_t queue,
    LegacyBlockingWarpProfile* profile, const uint64_t edge_index,
    const uint64_t edge_end) {
    uint64_t index = pg;
    //uint32_t global_address = (index << cache.n_ranges_bits) | range_id;
    //access_cnt.fetch_add(count, simt::memory_order_relaxed);
    access_cnt.fetch_add(count, simt::memory_order_relaxed);
    bool fail = true;
    unsigned int ns = 8;
    //bool miss = false;
    //T ret;
    uint64_t read_state,st,st_new;
    uint64_t legacy_follower_wait_start = 0;
    uint64_t legacy_owner_submit_start = 0;
    uint64_t legacy_local_pending_polls = 0;
    read_state = pages[index].state.fetch_add(count, simt::memory_order_acquire);
    do {
        st = (read_state >> (CNT_SHIFT+1)) & 0x03;

        switch (st) {
            //invalid
        case NV_NB:
            if (legacy_follower_wait_start != 0 && profile != nullptr) {
                atomicAdd(&profile->coalesced_wait_cycles,
                          (unsigned long long)(clock64() -
                              legacy_follower_wait_start));
            }
            if (legacy_follower_wait_start != 0 &&
                cache.legacy_wait_poll_cycles != nullptr) {
                cache.legacy_wait_poll_cycles->fetch_add(
                    clock64() - legacy_follower_wait_start,
                    simt::memory_order_relaxed);
                legacy_follower_wait_start = 0;
            }
            if (legacy_local_pending_polls != 0 &&
                cache.legacy_pending_polls != nullptr) {
                cache.legacy_pending_polls->fetch_add(
                    legacy_local_pending_polls,
                    simt::memory_order_relaxed);
                legacy_local_pending_polls = 0;
            }
            st_new = pages[index].state.fetch_or(BUSY, simt::memory_order_acquire);
            if ((st_new & BUSY) == 0) {
                uint64_t st_new_st = (st_new >> (CNT_SHIFT+1)) & 0x03;
                if (st_new_st == NV_NB) { 
                    if (profile != nullptr) {
                        atomicMin(&profile->first_blocking_edge,
                                  (unsigned long long)edge_index);
                        legacy_owner_submit_start = clock64();
                    }
                    uint32_t page_trans = cache.find_slot(index, range_id, queue);
                    //fill in
                    //uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
                    //uint32_t sm_id = get_smid();
                    //uint32_t ctrl = (tid/32) % (cache.n_ctrls);
                    //uint32_t ctrl = sm_id % (cache.n_ctrls);
                    //uint32_t ctrl = cache.ctrl_counter->fetch_add(1, simt::memory_order_relaxed) % (cache.n_ctrls);
                    uint64_t b_page = get_backing_page(index);
                    read_io_cnt.fetch_add(1, simt::memory_order_relaxed);
                    if (cache.legacy_fill_bitmap != nullptr &&
                        cache.legacy_fill_bitmap_words != 0) {
                        const uint64_t word = index >> 5;
                        if (word < cache.legacy_fill_bitmap_words) {
                            const uint32_t mask = 1u << (index & 31u);
                            const uint32_t old =
                                cache.legacy_fill_bitmap[word].fetch_or(
                                    mask, simt::memory_order_relaxed);
                            if ((old & mask) == 0) {
                                cache.legacy_unique_page_fills->fetch_add(
                                    1, simt::memory_order_relaxed);
                            } else {
                                cache.legacy_repeated_page_fills->fetch_add(
                                    1, simt::memory_order_relaxed);
                            }
                        }
                    }
                    if (page_cache_uses_remote_ring(&cache)) {
                        uint32_t remote_queue = page_cache_remote_queue(&cache, queue);
                        if (profile != nullptr) {
                            atomicAdd(&profile->miss_submit_cycles,
                                      (unsigned long long)(clock64() -
                                          legacy_owner_submit_start));
                        }
                        int rc = page_cache_remote_issue_and_try_finish(&cache,
                                                                        remote_queue,
                                                                        BAM_NVMF_OP_READ,
                                                                        ((b_page) * cache.n_blocks_per_page),
                                                                        cache.n_blocks_per_page,
                                                                        page_trans,
                                                                        1,
                                                                        profile);
                        if (rc != 0) {
                            page_cache_remote_fail("owner miss read failed",
                                                   remote_queue,
                                                   BAM_NVMF_OP_READ,
                                                   ((b_page) * cache.n_blocks_per_page),
                                                   cache.n_blocks_per_page,
                                                   page_trans,
                                                   rc);
                            return 0;
                        }
                    } else {
                        uint64_t ctrl = get_backing_ctrl(index);
                        if (ctrl == ALL_CTRLS) {
                            ctrl = page_cache_select_backing_target(&cache);
                        }
                        Controller* c = cache.d_ctrls[ctrl];
                        c->access_counter.fetch_add(1, simt::memory_order_relaxed);
                        submit_page_read(&cache,
                                         (c->d_qps)+queue,
                                         queue,
                                         ((b_page)*cache.n_blocks_per_page),
                                         cache.n_blocks_per_page,
                                         page_trans);
                    }
                    //page_addresses[index].store(page_trans, simt::memory_order_release);
                    pages[index].offset = page_trans;
                    // while (cache.page_translation[global_page].load(simt::memory_order_acquire) != page_trans)
                    //     __nanosleep(100);
                    //miss_cnt.fetch_add(count, simt::memory_order_relaxed);
                    miss_cnt.fetch_add(count, simt::memory_order_relaxed);
                    //new_state = VALID;
                    if (write)
                        pages[index].state.fetch_or(DIRTY, simt::memory_order_relaxed);
                    //new_state |= DIRTY;
                    //pages[index].state.fetch_or(new_state, simt::memory_order_relaxed);
                    pages[index].state.fetch_xor(DISABLE_BUSY_ENABLE_VALID, simt::memory_order_release);
                    return page_trans;
    
                    fail = false;
                } else {
                    // Another thread beat us to load the page in cache, clear the BUSY bit and retry.
                    pages[index].state.fetch_and(DISABLE_BUSY_MASK, simt::memory_order_release);
                    printf("Race loading page\n");
                }
            }

            break;
            //valid
        case V_NB:
            if (legacy_follower_wait_start != 0 && profile != nullptr) {
                atomicAdd(&profile->coalesced_wait_cycles,
                          (unsigned long long)(clock64() -
                              legacy_follower_wait_start));
            }
            if (legacy_follower_wait_start != 0 &&
                cache.legacy_wait_poll_cycles != nullptr) {
                cache.legacy_wait_poll_cycles->fetch_add(
                    clock64() - legacy_follower_wait_start,
                    simt::memory_order_relaxed);
            }
            if (legacy_local_pending_polls != 0 &&
                cache.legacy_pending_polls != nullptr) {
                cache.legacy_pending_polls->fetch_add(
                    legacy_local_pending_polls,
                    simt::memory_order_relaxed);
            }
            if (write && ((read_state & DIRTY) == 0))
                pages[index].state.fetch_or(DIRTY, simt::memory_order_relaxed);
            //uint32_t page_trans = pages[index].offset.load(simt::memory_order_acquire);
            uint32_t page_trans = pages[index].offset;
            // while (cache.page_translation[global_page].load(simt::memory_order_acquire) != page_trans)
            //     __nanosleep(100);
            //hit_cnt.fetch_add(count, simt::memory_order_relaxed);
            hit_cnt.fetch_add(count, simt::memory_order_relaxed);
            return page_trans;

            //pages[index].fetch_sub(1, simt::memory_order_release);
            fail = false;

            break;
        case NV_B:
        case V_B:
            ++legacy_local_pending_polls;
            if (legacy_follower_wait_start == 0) {
                legacy_follower_wait_start = clock64();
                if (cache.legacy_busy_page_wait_events != nullptr) {
                    cache.legacy_busy_page_wait_events->fetch_add(
                        1, simt::memory_order_relaxed);
                }
                if (profile != nullptr) {
                    atomicMin(&profile->first_blocking_edge,
                              (unsigned long long)edge_index);
                }
            }
        default:
            break;



         
        }
        if (fail) {
            if (page_cache_uses_remote_ring(&cache)) {
                page_cache_remote_progress_completion_queue_with_transient_owner(
                    &cache,
                    page_cache_remote_queue(&cache, queue),
                    2,
                    page_cache_remote_progress_thread_tag());
            }
            //if ((++j % 1000000) == 0)
            //    printf("failed to acquire_page: j: %llu\tcnt_shift+1: %llu\tpage: %llu\tread_state: %llx\tst: %llx\tst_new: %llx\n", (unsigned long long)j, (unsigned long long) (CNT_SHIFT+1), (unsigned long long) index, (unsigned long long)read_state, (unsigned long long)st, (unsigned long long)st_new);
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
            __nanosleep(page_cache_remote_poll_sleep_cycles(&cache, ns));
            if (ns < 256) {
                ns *= 2;
            }
#endif
            read_state = pages[index].state.load(simt::memory_order_acquire);
        }

    } while (fail);
    return 0;
}




template<typename T>
struct array_d_t {
    uint64_t n_elems;
    uint64_t start_offset;
    uint64_t n_ranges;
    uint8_t *src;

    range_d_t<T>* d_ranges;

    __forceinline__
    __device__
    void get_page_gid(const uint64_t i, range_d_t<T>*& r_, size_t& pg, size_t& gid) const {
        int64_t r = find_range(i);
        r_ = d_ranges+r;

        if (r != -1) {
            r_ = d_ranges+r;
            pg = r_->get_page(i);
            gid = r_->get_global_address(pg);
        }
        else {
            r_ = nullptr;
            printf("here\n");
        }
    }
    __forceinline__
    __device__
    void memcpy(const uint64_t i, const uint64_t count, T* dest) {
        uint32_t lane = lane_id();
        int64_t r = find_range(i);
        auto r_ = d_ranges+r;
        uint64_t page = 0;
        uint64_t gaddr = 0;

        uint32_t ctrl;
        uint32_t queue;

        if (r != -1) {
            page = r_->get_page(i);
            gaddr = r_->get_global_address(page);
#ifndef __CUDACC__
            uint32_t mask = 1;
#else
            uint32_t mask = 0xffffffff;
#endif
            uint32_t leader = 0;
            if (lane == leader) {
                page_cache_d_t* pc = &(r_->cache);
                ctrl = page_cache_select_backing_target(pc);
                queue = page_cache_select_queue(pc, ctrl, gaddr);
            }
            ctrl = __shfl_sync(mask, ctrl, leader);
            queue = __shfl_sync(mask, queue, leader);

            //uint64_t p_s = r_->page_size;

            uint32_t active_cnt = 32;
            uint32_t eq_mask = mask;
            int master = 0;
            uint64_t base_master;
            uint64_t base;
            //bool memcpyflag_master;
            //bool memcpyflag;
            uint32_t count = 1;
            if (master == lane) {
                //std::pair<uint64_t, bool> base_memcpyflag;
                base = r_->acquire_page(page, count, false, ctrl, queue);
                base_master = base;
//                //printf("++tid: %llu\tbase: %p  page:%llu\n", (unsigned long long) threadIdx.x, base_master, (unsigned long long) page);
            }
            base_master = __shfl_sync(eq_mask,  base_master, master);

            //if (threadIdx.x == 63) {
            ////printf("--tid: %llu\tpage: %llu\tsubindex: %llu\tbase_master: %llu\teq_mask: %x\tmaster: %llu\n", (unsigned long long) threadIdx.x, (unsigned long long) page, (unsigned long long) subindex, (unsigned long long) base_master, (unsigned) eq_mask, (unsigned long long) master);
            //}
            //
            ulonglong4* src_ = (ulonglong4*) r_->get_cache_page_addr(base_master);
            ulonglong4* dst_ = (ulonglong4*) dest;
            warp_memcpy<ulonglong4>(dst_, src_, 512/32);

            __syncwarp(eq_mask);
            if (master == lane)
                r_->release_page(page, count);
            __syncwarp(mask);

        }

    }
    __forceinline__
    __device__
    int64_t find_range(const size_t i) const {
        int64_t range = -1;
        int64_t k = 0;
        for (; k < n_ranges; k++) {
            if ((d_ranges[k].index_start <= i) && (d_ranges[k].count > i)) {
                range = k;
                break;
            }

        }
        return range;
    }
    __forceinline__
    __device__
    void coalesce_page(const uint32_t lane, const uint32_t mask, const int64_t r, const uint64_t page, const uint64_t gaddr, const bool write,
                       uint32_t& eq_mask, int& master, uint32_t& count,
                       uint64_t& base_master,
                       LegacyBlockingWarpProfile* profile = nullptr,
                       const uint64_t edge_index = 0,
                       const uint64_t edge_end = 0) const {
        uint32_t ctrl;
        uint32_t queue;
        uint32_t leader = __ffs(mask) - 1;
        auto r_ = d_ranges+r;
        if (lane == leader) {
            page_cache_d_t* pc = &(r_->cache);
            ctrl = 0;//pc->ctrl_counter->fetch_add(1, simt::memory_order_relaxed) % (pc->n_ctrls);
            queue = page_cache_select_queue(pc, 0, gaddr);
        }

        ctrl = 0; //__shfl_sync(mask, ctrl, leader);
        queue = __shfl_sync(mask, queue, leader);


        uint32_t active_cnt = __popc(mask);
        eq_mask = __match_any_sync(mask, gaddr);
        eq_mask &= __match_any_sync(mask, (uint64_t)this);
        master = __ffs(eq_mask) - 1;

        uint32_t dirty = __any_sync(eq_mask, write);

        uint64_t base;
        //bool memcpyflag_master;
        //bool memcpyflag;
        count = __popc(eq_mask);
        if (master == lane) {
            //std::pair<uint64_t, bool> base_memcpyflag;
            base = r_->acquire_page(page, count, dirty, ctrl, queue,
                                    profile, edge_index, edge_end);
            base_master = base;
//                //printf("++tid: %llu\tbase: %p  page:%llu\n", (unsigned long long) threadIdx.x, base_master, (unsigned long long) page);
        }
        base_master = __shfl_sync(eq_mask,  base_master, master);
    }

    __forceinline__
    __device__
    returned_cache_page_t<T> get_raw(const size_t i) const {
        returned_cache_page_t<T> ret;
        uint32_t lane = lane_id();
        int64_t r = find_range(i);
        auto r_ = d_ranges+r;


        if (r != -1) {
#ifndef __CUDACC__
            uint32_t mask = 1;
#else
            uint32_t mask = __activemask();
#endif
            uint32_t eq_mask;
            int master;
            uint64_t base_master;
            uint32_t count;
            uint64_t page = r_->get_page(i);
            uint64_t subindex = r_->get_subindex(i);
            uint64_t gaddr = r_->get_global_address(page);

            coalesce_page(lane, mask, r, page, gaddr, false, eq_mask, master, count, base_master);



            ret.addr = (T*) r_->get_cache_page_addr(base_master);
            ret.size = r_->get_sector_size()/sizeof(T);
            ret.offset = subindex/sizeof(T);
            //ret.page = page;
            __syncwarp(mask);


        }
        return ret;
    }
    __forceinline__
    __device__
    void release_raw(const size_t i) const {
        uint32_t lane = lane_id();
        int64_t r = find_range(i);
        auto r_ = d_ranges+r;


        if (r != -1) {
#ifndef __CUDACC__
            uint32_t mask = 1;
#else
            uint32_t mask = __activemask();
#endif
            uint32_t eq_mask;
            int master;
            uint64_t base_master;
            uint32_t count;
            uint64_t page = r_->get_page(i);
            uint64_t subindex = r_->get_subindex(i);
            uint64_t gaddr = r_->get_global_address(page);

            uint32_t active_cnt = __popc(mask);
            eq_mask = __match_any_sync(mask, gaddr);
            eq_mask &= __match_any_sync(mask, (uint64_t)this);
            master = __ffs(eq_mask) - 1;
            count = __popc(eq_mask);
            if (master == lane)
                r_->release_page(page, count);
            __syncwarp(mask);



        }
    }

    __forceinline__
    __device__
    void* acquire_page_(const size_t i, data_page_t*& page_, size_t& start, size_t& end, range_d_t<T>* r_, const size_t page) const {
        //uint32_t lane = lane_id();



        void* ret = nullptr;
        page_ = nullptr;
        if (r_) {
            //uint64_t page = r_->get_page(i);
            uint64_t subindex = r_->get_subindex(i);
            uint64_t gaddr = r_->get_global_address(page);
            page_cache_d_t* pc = &(r_->cache);
            uint32_t ctrl = 0;//pc->ctrl_counter->fetch_add(1, simt::memory_order_relaxed) % (pc->n_ctrls);
            uint32_t queue = page_cache_select_queue(pc, ctrl, gaddr);
            uint64_t base_master = r_->acquire_page(page, 1, false, ctrl, queue);
            //coalesce_page(lane, mask, r, page, gaddr, false, eq_mask, master, count, base_master);

            page_ = &r_->pages[page];


            /* A range may begin in the middle of its first backing page.
             * In BFS this is the 16-byte .dst header.  bam_ptr indexes are
             * logical edge indexes, so translate the physical cache-page
             * origin back into that logical coordinate system. */
            const uint64_t header_elems = r_->page_start_offset / sizeof(T);
            const uint64_t base = r_->get_cache_page_addr(base_master);
            if (page == 0) {
                ret = (void*)(base + r_->page_start_offset);
                start = r_->index_start;
                end = start + r_->n_elems_per_page - header_elems;
            } else {
                ret = (void*)base;
                start = r_->index_start + page * r_->n_elems_per_page - header_elems;
                end = start + r_->n_elems_per_page;
            }
            //ret.page = page;

        }
        return ret;
    }
    __forceinline__
    __device__
    void* acquire_page(const size_t i, data_page_t*& page_, size_t& start,
                       size_t& end, int64_t& r,
                       LegacyBlockingWarpProfile* profile = nullptr,
                       const uint64_t edge_index = 0,
                       const uint64_t edge_end = 0) const {
        uint32_t lane = lane_id();
        r = find_range(i);
        auto r_ = d_ranges+r;

        void* ret = nullptr;
        page_ = nullptr;
        if (r != -1) {
#ifndef __CUDACC__
            uint32_t mask = 1;
#else
            uint32_t mask = __activemask();
#endif
            uint32_t eq_mask;
            int master;
            uint64_t base_master;
            uint32_t count;
            uint64_t page = r_->get_page(i);
            uint64_t subindex = r_->get_subindex(i);
            uint64_t gaddr = r_->get_global_address(page);

            coalesce_page(lane, mask, r, page, gaddr, false, eq_mask, master,
                          count, base_master, profile, edge_index, edge_end);
            page_ = &r_->pages[page];


            /* See acquire_page_ above: account for a non-page-aligned
             * backing-file payload (the .dst header is 16 bytes). */
            const uint64_t header_elems = r_->page_start_offset / sizeof(T);
            const uint64_t base = r_->get_cache_page_addr(base_master);
            if (page == 0) {
                ret = (void*)(base + r_->page_start_offset);
                start = r_->index_start;
                end = start + r_->n_elems_per_page - header_elems;
            } else {
                ret = (void*)base;
                start = r_->index_start + page * r_->n_elems_per_page - header_elems;
                end = start + r_->n_elems_per_page;
            }
            //ret.page = page;
            __syncwarp(mask);
        }
        return ret;
    }

    __forceinline__
    __device__
    void release_page(data_page_t* page_, const int64_t r, const size_t i) const {
        uint32_t lane = lane_id();
        auto r_ = d_ranges+r;

        if (r != -1) {
#ifndef __CUDACC__
            uint32_t mask = 1;
#else
            uint32_t mask = __activemask();
#endif
            uint32_t eq_mask;
            int master;
            uint32_t count;
            uint64_t page = r_->get_page(i);
            uint64_t gaddr = r_->get_global_address(page);

            uint32_t active_cnt = __popc(mask);
            eq_mask = __match_any_sync(mask, gaddr);
            eq_mask &= __match_any_sync(mask, (uint64_t)this);
            master = __ffs(eq_mask) - 1;
            count = __popc(eq_mask);
            if (master == lane)
                r_->release_page(page, count);
            __syncwarp(mask);



        }
    }

    __forceinline__
    __device__
    T seq_read(const size_t i) const {
        uint32_t lane = lane_id();
        int64_t r = find_range(i);
        auto r_ = d_ranges+r;
        T ret;

        if (r != -1) {
#ifndef __CUDACC__
            uint32_t mask = 1;
#else
            uint32_t mask = __activemask();
#endif
            uint32_t eq_mask;
            int master;
            uint64_t base_master;
            uint32_t count;
            uint64_t page = r_->get_page(i);
            uint64_t subindex = r_->get_subindex(i);
            uint64_t gaddr = r_->get_global_address(page);

            coalesce_page(lane, mask, r, page, gaddr, false, eq_mask, master, count, base_master);

            //if (threadIdx.x == 63) {
            ////printf("--tid: %llu\tpage: %llu\tsubindex: %llu\tbase_master: %llu\teq_mask: %x\tmaster: %llu\n", (unsigned long long) threadIdx.x, (unsigned long long) page, (unsigned long long) subindex, (unsigned long long) base_master, (unsigned) eq_mask, (unsigned long long) master);
            //}
            ret = ((T*)(r_->get_cache_page_addr(base_master)+subindex))[0];
            __syncwarp(eq_mask);
            if (master == lane)
                r_->release_page(page, count);
            __syncwarp(mask);

        }
        return ret;
    }
    __forceinline__
    __device__
    void seq_write(const size_t i, const T val) const {
        uint32_t lane = lane_id();
        int64_t r = find_range(i);
        auto r_ = d_ranges+r;


        if (r != -1) {
#ifndef __CUDACC__
            uint32_t mask = 1;
#else
            uint32_t mask = __activemask();
#endif
            uint32_t eq_mask;
            int master;
            uint64_t base_master;
            uint32_t count;
            uint64_t page = r_->get_page(i);
            uint64_t subindex = r_->get_subindex(i);
            uint64_t gaddr = r_->get_global_address(page);

            coalesce_page(lane, mask, r, page, gaddr, true, eq_mask, master, count, base_master);

            //if (threadIdx.x == 63) {
            ////printf("--tid: %llu\tpage: %llu\tsubindex: %llu\tbase_master: %llu\teq_mask: %x\tmaster: %llu\n", (unsigned long long) threadIdx.x, (unsigned long long) page, (unsigned long long) subindex, (unsigned long long) base_master, (unsigned) eq_mask, (unsigned long long) master);
            //}
            ((T*)(r_->get_cache_page_addr(base_master)+subindex))[0] = val;
            __syncwarp(eq_mask);
            if (master == lane)
                r_->release_page(page, count);
            __syncwarp(mask);

        }
    }
    __forceinline__
    __device__
    T operator[](size_t i) const {
        return seq_read(i);
        // size_t k = 0;
        // bool found = false;
        // for (; k < n_ranges; k++) {
        //     if ((d_ranges[k].index_start <= i) && (d_ranges[k].index_end > i)) {
        //         found = true;
        //         break;
        //     }

        // }
        // if (found)
        //     return (((d_ranges[k]))[i-d_ranges[k].index_start]);
    }
    __forceinline__
    __device__
    void operator()(size_t i, T val) const {
        seq_write(i, val);
        // size_t k = 0;
        // bool found = false;
        // uint32_t mask = __activemask();
        // for (; k < n_ranges; k++) {
        //     if ((d_ranges[k].index_start <= i) && (d_ranges[k].index_end > i)) {
        //         found = true;
        //         break;
        //     }
        // }
        // __syncwarp(mask);
        // if (found)
        //     ((d_ranges[k]))(i-d_ranges[k].index_start, val);
    }


    __forceinline__
    __device__
    T AtomicAdd(const size_t i, const T val) const {
        //uint64_t tid = threadIdx.x + blockIdx.x * blockDim.x;
        uint32_t lane = lane_id();
        int64_t r = find_range(i);
        auto r_ = d_ranges+r;
        uint64_t page = 0;
        uint64_t gaddr = 0;

        T old_val = 0;

        uint32_t ctrl;
        uint32_t queue;

        if (r != -1) {
            page = r_->get_page(i);
            gaddr = r_->get_global_address(page);
#ifndef __CUDACC__
            uint32_t mask = 1;
#else
            uint32_t mask = __activemask();
#endif
            uint32_t leader = __ffs(mask) - 1;
            if (lane == leader) {
                page_cache_d_t* pc = &(r_->cache);
                ctrl = page_cache_select_backing_target(pc);
                queue = page_cache_select_queue(pc, ctrl, gaddr);
            }
            ctrl = __shfl_sync(mask, ctrl, leader);
            queue = __shfl_sync(mask, queue, leader);

            uint64_t subindex = r_->get_subindex(i);
            //uint64_t p_s = r_->page_size;

            uint32_t active_cnt = __popc(mask);
            uint32_t eq_mask = __match_any_sync(mask, gaddr);
            eq_mask &= __match_any_sync(mask, (uint64_t)this);
            int master = __ffs(eq_mask) - 1;
            uint64_t base_master;
            uint64_t base;
            //bool memcpyflag_master;
            //bool memcpyflag;
            uint32_t count = __popc(eq_mask);
            if (master == lane) {
                base = r_->acquire_page(page, count, true, ctrl, queue);
                base_master = base;
                //    //printf("++tid: %llu\tbase: %llu  memcpyflag_master:%llu\n", (unsigned long long) threadIdx.x, (unsigned long long) base_master, (unsigned long long) memcpyflag_master);
            }
            base_master = __shfl_sync(eq_mask,  base_master, master);

            //if (threadIdx.x == 63) {
            ////printf("--tid: %llu\tpage: %llu\tsubindex: %llu\tbase_master: %llu\teq_mask: %x\tmaster: %llu\n", (unsigned long long) threadIdx.x, (unsigned long long) page, (unsigned long long) subindex, (unsigned long long) base_master, (unsigned) eq_mask, (unsigned long long) master);
            //}
            // ((T*)(base_master+subindex))[0] = val;
            old_val = atomicAdd((T*)(r_->get_cache_page_addr(base_master)+subindex), val);
            // //printf("AtomicAdd: tid: %llu\tpage: %llu\tsubindex: %llu\tval: %llu\told_val: %llu\tbase_master: %llx\n",
            //        (unsigned long long) tid, (unsigned long long) page, (unsigned long long) subindex, (unsigned long long) val,
            //     (unsigned long long) old_val, (unsigned long long) base_master);
            __syncwarp(eq_mask);
            if (master == lane)
                r_->release_page(page, count);
            __syncwarp(mask);
        }

        return old_val;
    }




};

template<typename T>
static __global__
void reset_range_stats_kernel(range_d_t<T>* ranges, uint64_t n_ranges)
{
    const uint64_t index =
        static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (index >= n_ranges) {
        return;
    }

    ranges[index].access_cnt.store(0, simt::memory_order_relaxed);
    ranges[index].hit_cnt.store(0, simt::memory_order_relaxed);
    ranges[index].miss_cnt.store(0, simt::memory_order_relaxed);
    ranges[index].read_io_cnt.store(0, simt::memory_order_relaxed);
}

template<typename T>
struct array_t {
    array_d_t<T> adt;

    //range_t<T>** d_ranges;
    array_d_t<T>* d_array_ptr;



    BufferPtr d_array_buff;
    BufferPtr d_ranges_buff;
    BufferPtr d_d_ranges_buff;

    RangeStats snapshot_stats() const {
        std::vector<range_d_t<T>> ranges(adt.n_ranges);

        if (adt.n_ranges != 0) {
            cuda_err_chk(cudaMemcpy(ranges.data(),
                                    adt.d_ranges,
                                    adt.n_ranges * sizeof(range_d_t<T>),
                                    cudaMemcpyDeviceToHost));
        }

        RangeStats total = {};
        for (size_t i = 0; i < adt.n_ranges; ++i) {
            total.logical_accesses +=
                ranges[i].access_cnt.load(simt::memory_order_relaxed);
            total.hit_accesses +=
                ranges[i].hit_cnt.load(simt::memory_order_relaxed);
            total.miss_accesses +=
                ranges[i].miss_cnt.load(simt::memory_order_relaxed);
            total.cache_fill_reads +=
                ranges[i].read_io_cnt.load(simt::memory_order_relaxed);
        }

        return total;
    }

    void reset_stats(cudaStream_t stream = 0) {
        if (adt.n_ranges == 0) {
            return;
        }

        constexpr uint32_t threads = 128;
        const uint32_t blocks = static_cast<uint32_t>(
            (adt.n_ranges + threads - 1) / threads);
        reset_range_stats_kernel<<<blocks, threads, 0, stream>>>(
            adt.d_ranges, adt.n_ranges);
        cuda_err_chk(cudaGetLastError());
    }

    // Compatibility for benchmarks that have not migrated to snapshot_stats().
    void print_reset_stats(void) {
        reset_stats();
        cuda_err_chk(cudaStreamSynchronize(0));
    }

    array_t(const uint64_t num_elems, const uint64_t disk_start_offset, const std::vector<range_t<T>*>& ranges, uint32_t cudaDevice) {
        adt.n_elems = num_elems;
        adt.start_offset = disk_start_offset;

        adt.n_ranges = ranges.size();
        d_array_buff = createBuffer(sizeof(array_d_t<T>), cudaDevice);
        d_array_ptr = (array_d_t<T>*) d_array_buff.get();

        //d_ranges_buff = createBuffer(n_ranges * sizeof(range_t<T>*), cudaDevice);
        d_d_ranges_buff = createBuffer(adt.n_ranges * sizeof(range_d_t<T>), cudaDevice);
        adt.d_ranges = (range_d_t<T>*)d_d_ranges_buff.get();
        //d_ranges = (range_t<T>**) d_ranges_buff.get();
        for (size_t k = 0; k < adt.n_ranges; k++) {
            //cuda_err_chk(cudaMemcpy(d_ranges+k, &(ranges[k]->d_range_ptr), sizeof(range_t<T>*), cudaMemcpyHostToDevice));
            cuda_err_chk(cudaMemcpy(adt.d_ranges+k, (ranges[k]->d_range_ptr), sizeof(range_d_t<T>), cudaMemcpyDeviceToDevice));
        }

        cuda_err_chk(cudaMemcpy(d_array_ptr, &adt, sizeof(array_d_t<T>), cudaMemcpyHostToDevice));
    }

};

__forceinline__
__device__
cache_page_t* page_cache_d_t::get_cache_page(const uint32_t page) const {
    return &this->cache_pages[page];
}



__forceinline__
__device__
int page_cache_d_t::try_find_slot_async(uint64_t address,
                                        uint64_t range_id,
                                        uint32_t* page_out,
                                        uint64_t* victim_range_out,
                                        uint64_t* victim_page_out,
                                        bool* victim_dirty_out,
                                        bool* slot_lock_held_out) {
    if (page_out == nullptr || victim_range_out == nullptr ||
        victim_page_out == nullptr || victim_dirty_out == nullptr ||
        slot_lock_held_out == nullptr || n_pages == 0 ||
        range_id >= n_ranges) {
        return -EINVAL;
    }

    *victim_range_out = 0;
    *victim_page_out = 0;
    *victim_dirty_out = false;
    *slot_lock_held_out = false;

    const uint64_t global_address =
        (address << n_ranges_bits) | range_id;

    /* A bounded full pass is deliberate: async callers must regain control
     * instead of spinning until a victim becomes available. */
    for (uint64_t attempt = 0; attempt < n_pages; ++attempt) {
        const uint32_t page =
            (uint32_t)(page_ticket->fetch_add(
                1, simt::memory_order_relaxed) % n_pages);
        uint32_t lock_state = cache_pages[page].page_take_lock.load(
            simt::memory_order_relaxed);

        if (lock_state == FREE) {
            if (!cache_pages[page].page_take_lock.compare_exchange_weak(
                    lock_state,
                    LOCKED,
                    simt::memory_order_acquire,
                    simt::memory_order_relaxed)) {
                continue;
            }

            cache_pages[page].page_translation = global_address;
            cache_pages[page].page_take_lock.store(
                UNLOCKED, simt::memory_order_release);
            *page_out = page;
            return 0;
        }

        if (lock_state != UNLOCKED ||
            !cache_pages[page].page_take_lock.compare_exchange_weak(
                lock_state,
                LOCKED,
                simt::memory_order_acquire,
                simt::memory_order_relaxed)) {
            continue;
        }

        const uint64_t previous_global_address =
            cache_pages[page].page_translation;
        const uint64_t previous_range =
            previous_global_address & n_ranges_mask;
        const uint64_t previous_address =
            previous_global_address >> n_ranges_bits;
        bool claimed = false;

        if (previous_range < n_ranges) {
            uint32_t previous_state =
                ranges[previous_range][previous_address].state.load(
                    simt::memory_order_acquire);

            if ((previous_state & (CNT_MASK | BUSY)) == 0) {
                const uint32_t observed =
                    ranges[previous_range][previous_address].state.fetch_or(
                        BUSY, simt::memory_order_acquire);
                if ((observed & (CNT_MASK | BUSY)) == 0) {
                    claimed = true;
                } else if ((observed & BUSY) == 0) {
                    ranges[previous_range][previous_address].state.fetch_and(
                        DISABLE_BUSY_MASK, simt::memory_order_release);
                }
            }
        }

        if (claimed) {
            const uint32_t victim_state =
                ranges[previous_range][previous_address].state.load(
                    simt::memory_order_acquire);
            const bool victim_dirty = (victim_state & DIRTY) != 0;

            *victim_range_out = previous_range;
            *victim_page_out = previous_address;
            *victim_dirty_out = victim_dirty;
            *slot_lock_held_out = victim_dirty;

            if (!victim_dirty) {
                ranges[previous_range][previous_address].state.fetch_and(
                    CNT_MASK, simt::memory_order_release);
                cache_pages[page].page_translation = global_address;
                cache_pages[page].page_take_lock.store(
                    UNLOCKED, simt::memory_order_release);
            }
            *page_out = page;
            return 0;
        }

        cache_pages[page].page_take_lock.store(
            UNLOCKED, simt::memory_order_release);
    }

    return -EAGAIN;
}

__forceinline__
__device__
uint32_t page_cache_d_t::find_slot(uint64_t address, uint64_t range_id, const uint32_t queue_) {
    bool fail = true;
    uint64_t count = 0;
    uint64_t global_address =(uint64_t) ((address << n_ranges_bits) | range_id); //not elegant. but hack
    uint32_t page = 0;
    unsigned int ns = 8;
	uint64_t j = 0;
    uint64_t expected_state = VALID;
    uint64_t new_expected_state = 0;

    do {

//	if (++count %100000 == 0)
//		printf("here\tc: %llu\n", (unsigned long long) count);

        //if (count < this->n_pages)
        page = page_ticket->fetch_add(1, simt::memory_order_relaxed)  % (this->n_pages);
        //page = page_ticket->fetch_add(1, simt::memory_order_relaxed);
        //if (page < (n_cachelines_for_states*STATES_PER_CACHELINE)) {
        //    page = (page/n_cachelines_for_states) + ((page%n_cachelines_for_states)*STATES_PER_CACHELINE);
        //}
        //uint64_t unlocked = UNLOCKED;

        // uint64_t tid = blockDim.x * blockIdx.x + threadIdx.x;
        ////printf("tid: %llu page: %llu\n", tid, page);

        bool lock = false;
        uint32_t v = this->cache_pages[page].page_take_lock.load(simt::memory_order_relaxed);
        //this->page_take_lock[page].compare_exchange_strong(unlocked, LOCKED, simt::memory_order_acquire, simt::memory_order_relaxed);
        //not assigned to anyone yet
        if ( v == FREE ) {
            lock = this->cache_pages[page].page_take_lock.compare_exchange_weak(v, LOCKED, simt::memory_order_acquire, simt::memory_order_relaxed);
            if ( lock ) {
                this->cache_pages[page].page_translation = global_address;
                //this->cache_pages[page].range_id = range_id;
                //this->page_translation[page].store(global_address, simt::memory_order_release);
                this->cache_pages[page].page_take_lock.store(UNLOCKED, simt::memory_order_release);
                fail = false;
            }
        }
        //assigned to someone and was able to take lock
        else if ( v == UNLOCKED ) {

            lock = this->cache_pages[page].page_take_lock.compare_exchange_weak(v, LOCKED, simt::memory_order_acquire, simt::memory_order_relaxed);
            if (lock) {
                //uint32_t previous_address = this->cache_pages[page].page_translation;
                uint64_t previous_global_address = this->cache_pages[page].page_translation;
                //uint8_t previous_range = this->cache_pages[page].range_id;
                uint64_t previous_range = previous_global_address & n_ranges_mask;
                uint64_t previous_address = previous_global_address >> n_ranges_bits;
                //uint32_t new_state = BUSY;
                //if ((previous_range >= range_cap) || (previous_address >= n_pages))
                //    //printf("prev_ga: %llu\tprev_range: %llu\tprev_add: %llu\trange_cap: %llu\tn_pages: %llu\n", (unsigned long long) previous_global_address, (unsigned long long) previous_range, (unsigned long long) previous_address,
                //           (unsigned long long) range_cap, (unsigned long long) n_pages);
                expected_state = this->ranges[previous_range][previous_address].state.load(simt::memory_order_relaxed);

                uint32_t cnt = expected_state & CNT_MASK;
                uint32_t b = expected_state & BUSY;
                if ((cnt == 0) && (b == 0) ) {
                    new_expected_state = this->ranges[previous_range][previous_address].state.fetch_or(BUSY, simt::memory_order_acquire);
                    if (((new_expected_state & BUSY ) == 0) ) {
                        //while ((new_expected_state & CNT_MASK ) != 0) new_expected_state = this->ranges[previous_range][previous_address].state.load(simt::memory_order_acquire);
                        if (((new_expected_state & CNT_MASK ) == 0) ) {
                            if ((new_expected_state & DIRTY)) {
                                if (legacy_dirty_eviction_writebacks != nullptr) {
                                    legacy_dirty_eviction_writebacks->fetch_add(
                                        1, simt::memory_order_relaxed);
                                }
                                int rc = page_cache_write_back_page(this,
                                                                    previous_range,
                                                                    previous_address,
                                                                    page,
                                                                    queue_);
                                if (rc != 0) {
                                    const uint64_t backing_page = get_backing_page_(
                                        ranges_page_starts[previous_range],
                                        previous_address,
                                        page_cache_backing_target_count(this),
                                        ranges_dists[previous_range]);
                                    page_cache_remote_fail("evict write failed",
                                                           queue_,
                                                           BAM_NVMF_OP_WRITE,
                                                           backing_page * this->n_blocks_per_page,
                                                           this->n_blocks_per_page,
                                                           page,
                                                           rc);
                                    return 0;
                                }
                            }

                            fail = false;
                            if (legacy_cache_evictions != nullptr) {
                                legacy_cache_evictions->fetch_add(
                                    1, simt::memory_order_relaxed);
                            }
                            this->ranges[previous_range][previous_address].state.fetch_and(CNT_MASK, simt::memory_order_release);
                        }
                        else { 
                            this->ranges[previous_range][previous_address].state.fetch_and(DISABLE_BUSY_MASK, simt::memory_order_release);
//if ((j % 1000000) == 0) {
//                printf("failed to find slot j: %llu\taddr: %llx\tpage: %llx\texpected_state: %llx\tnew_expected_date: %llx\n", (unsigned long long) j, (unsigned long long) address, (unsigned long long)page, (unsigned long long) expected_state, (unsigned long long) new_expected_state);
//}
                        }
                    }
                }

                //this->ranges[previous_range][previous_address].compare_exchange_strong(expected_state, new_state, simt::memory_order_acquire, simt::memory_order_relaxed);

                if (!fail) {
                    //this->cache_pages[page].page_translation = address;
                    //this->cache_pages[page].range_id = range_id;
//                    this->page_translation[page] = global_address;
                    this->cache_pages[page].page_translation = global_address;
                }
                //this->page_translation[page].store(global_address, simt::memory_order_release);
                this->cache_pages[page].page_take_lock.store(UNLOCKED, simt::memory_order_release);
            }


        }

        count++;
/*if (fail) {
  if ((++j % 1000000) == 0) {
  printf("failed to find slot j: %llu\n", (unsigned long long) j);
  }
        }*/
        if (fail) {
            if (page_cache_uses_remote_ring(this)) {
                page_cache_remote_progress_completion_queue_with_transient_owner(
                    this,
                    page_cache_remote_queue(this, queue_),
                    2,
                    page_cache_remote_progress_thread_tag());
            }
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
//             __nanosleep(ns);
//             if (ns < 256) {
//                 ns *= 2;
//             }
#endif
            //   if ((j % 10000000) == 0) {
            //     printf("failed to find slot j: %llu\taddr: %llx\tpage: %llx\texpected_state: %llx\tnew_expected_date: %llx\n", (unsigned long long) j, (unsigned long long) address, (unsigned long long)page, (unsigned long long) expected_state, (unsigned long long) new_expected_state);
//            }
//	   expected_state = 0;
//	   new_expected_state = 0;


        }

    } while(fail);
    return page;

}


inline __device__ void poll_async(QueuePair* qp, uint16_t cid, uint16_t sq_pos) {
    uint32_t cq_pos = cq_poll(&qp->cq, cid);
    //sq_dequeue(&qp->sq, sq_pos);

    cq_dequeue(&qp->cq, cq_pos, &qp->sq);



    put_cid(&qp->sq, cid);
}

inline __device__ void access_data_async(page_cache_d_t* pc, QueuePair* qp, const uint64_t starting_lba, const uint64_t n_blocks, const unsigned long long pc_entry, const uint8_t opcode, uint16_t * cid, uint16_t* sq_pos) {
    nvm_cmd_t cmd;
    *cid = get_cid(&(qp->sq));
    ////printf("cid: %u\n", (unsigned int) cid);


    nvm_cmd_header(&cmd, *cid, opcode, qp->nvmNamespace);
    uint64_t prp1 = pc->prp1[pc_entry];
    uint64_t prp2 = 0;
    if (pc->prps)
        prp2 = pc->prp2[pc_entry];
    ////printf("tid: %llu\tstart_lba: %llu\tn_blocks: %llu\tprp1: %p\n", (unsigned long long) (threadIdx.x+blockIdx.x*blockDim.x), (unsigned long long) starting_lba, (unsigned long long) n_blocks, (void*) prp1);
    nvm_cmd_data_ptr(&cmd, prp1, prp2);
    nvm_cmd_rw_blks(&cmd, starting_lba, n_blocks);
    *sq_pos = sq_enqueue(&qp->sq, &cmd);



}

inline __device__ void enqueue_second(page_cache_d_t* pc, QueuePair* qp, const uint64_t starting_lba, nvm_cmd_t* cmd, const uint16_t cid, const uint64_t pc_pos, const uint64_t pc_prev_head) {
    nvm_cmd_rw_blks(cmd, starting_lba, 1);
    unsigned int ns = 8;
    do {
        //check if new head past pc_pos
        //cur_pc_head == new head
        //prev_pc_head == old head
        //pc_pos == position i wanna move the head past
        uint64_t cur_pc_head = pc->q_head->load(simt::memory_order_relaxed);
        //sec == true when cur_pc_head past pc_pos
        bool sec = ((cur_pc_head < pc_prev_head) && (pc_prev_head <= pc_pos)) ||
            ((pc_prev_head <= pc_pos) && (pc_pos < cur_pc_head)) ||
            ((pc_pos < cur_pc_head) && (cur_pc_head < pc_prev_head));

        if (sec) break;

        //if not
        uint64_t qlv = pc->q_lock->load(simt::memory_order_relaxed);
        //got lock
        if (qlv == 0) {
            qlv = pc->q_lock->fetch_or(1, simt::memory_order_acquire);
            if (qlv == 0) {
                uint64_t cur_pc_tail;// = pc->q_tail.load(simt::memory_order_acquire);

                uint16_t sq_pos = sq_enqueue(&qp->sq, cmd, pc->q_tail, &cur_pc_tail);
                uint32_t head, head_;
                uint32_t cq_pos = cq_poll(&qp->cq, cid, &head, &head_);

                pc->q_head->store(cur_pc_tail, simt::memory_order_release);
                pc->q_lock->store(0, simt::memory_order_release);
                pc->extra_reads->fetch_add(1, simt::memory_order_relaxed);
                cq_dequeue(&qp->cq, cq_pos, &qp->sq, head, head_);



                break;
            }
        }
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
         __nanosleep(ns);
         if (ns < 256) {
             ns *= 2;
         }
#endif
    } while(true);

}

inline __device__ void read_data(page_cache_d_t* pc, QueuePair* qp, const uint64_t starting_lba, const uint64_t n_blocks, const unsigned long long pc_entry) {
    //uint64_t starting_lba = starting_byte >> qp->block_size_log;
    //uint64_t rem_bytes = starting_byte & qp->block_size_minus_1;
    //uint64_t end_lba = CEIL((starting_byte+num_bytes), qp->block_size);

    //uint16_t n_blocks = CEIL(num_bytes, qp->block_size, qp->block_size_log);



    nvm_cmd_t cmd;
    uint16_t cid = get_cid(&(qp->sq));
    ////printf("cid: %u\n", (unsigned int) cid);


    nvm_cmd_header(&cmd, cid, NVM_IO_READ, qp->nvmNamespace);
    uint64_t prp1 = pc->prp1[pc_entry];
    uint64_t prp2 = 0;
    if (pc->prps)
        prp2 = pc->prp2[pc_entry];
    ////printf("tid: %llu\tstart_lba: %llu\tn_blocks: %llu\tprp1: %p\n", (unsigned long long) (threadIdx.x+blockIdx.x*blockDim.x), (unsigned long long) starting_lba, (unsigned long long) n_blocks, (void*) prp1);
    nvm_cmd_data_ptr(&cmd, prp1, prp2);
    nvm_cmd_rw_blks(&cmd, starting_lba, n_blocks);
    uint16_t sq_pos = sq_enqueue(&qp->sq, &cmd);
    uint32_t head, head_;
    uint64_t pc_pos;
    uint64_t pc_prev_head;

    uint32_t cq_pos = cq_poll(&qp->cq, cid, &head, &head_);

    qp->cq.tail.fetch_add(1, simt::memory_order_acq_rel);
    pc_prev_head = pc->q_head->load(simt::memory_order_relaxed);
    pc_pos = pc->q_tail->fetch_add(1, simt::memory_order_acq_rel);

    cq_dequeue(&qp->cq, cq_pos, &qp->sq, head, head_);
    //sq_dequeue(&qp->sq, sq_pos);


    //enqueue_second(page_cache_d_t* pc, QueuePair* qp, const uint64_t starting_lba, nvm_cmd_t* cmd, const uint16_t cid, const uint64_t pc_pos, const uint64_t pc_prev_head)
    enqueue_second(pc, qp, starting_lba, &cmd, cid, pc_pos, pc_prev_head);



    put_cid(&qp->sq, cid);


}


inline __device__ void write_data(page_cache_d_t* pc, QueuePair* qp, const uint64_t starting_lba, const uint64_t n_blocks, const unsigned long long pc_entry) {
    //uint64_t starting_lba = starting_byte >> qp->block_size_log;
    //uint64_t rem_bytes = starting_byte & qp->block_size_minus_1;
    //uint64_t end_lba = CEIL((starting_byte+num_bytes), qp->block_size);

    //uint16_t n_blocks = CEIL(num_bytes, qp->block_size, qp->block_size_log);



    nvm_cmd_t cmd;
    uint16_t cid = get_cid(&(qp->sq));
    ////printf("cid: %u\n", (unsigned int) cid);


    nvm_cmd_header(&cmd, cid, NVM_IO_WRITE, qp->nvmNamespace);
    uint64_t prp1 = pc->prp1[pc_entry];
    uint64_t prp2 = 0;
    if (pc->prps)
        prp2 = pc->prp2[pc_entry];
    ////printf("tid: %llu\tstart_lba: %llu\tn_blocks: %llu\tprp1: %p\n", (unsigned long long) (threadIdx.x+blockIdx.x*blockDim.x), (unsigned long long) starting_lba, (unsigned long long) n_blocks, (void*) prp1);
    nvm_cmd_data_ptr(&cmd, prp1, prp2);
    nvm_cmd_rw_blks(&cmd, starting_lba, n_blocks);
    uint16_t sq_pos = sq_enqueue(&qp->sq, &cmd);
    uint32_t head, head_;
    uint64_t pc_pos;
    uint64_t pc_prev_head;

    uint32_t cq_pos = cq_poll(&qp->cq, cid, &head, &head_);
    qp->cq.tail.fetch_add(1, simt::memory_order_acq_rel);
    pc_prev_head = pc->q_head->load(simt::memory_order_relaxed);
    pc_pos = pc->q_tail->fetch_add(1, simt::memory_order_acq_rel);
    cq_dequeue(&qp->cq, cq_pos, &qp->sq, head, head_);
    //sq_dequeue(&qp->sq, sq_pos);




    put_cid(&qp->sq, cid);

}

inline __device__ void access_data(page_cache_d_t* pc, QueuePair* qp, const uint64_t starting_lba, const uint64_t n_blocks, const unsigned long long pc_entry, const uint8_t opcode) {
    //uint64_t starting_lba = starting_byte >> qp->block_size_log;
    //uint64_t rem_bytes = starting_byte & qp->block_size_minus_1;
    //uint64_t end_lba = CEIL((starting_byte+num_bytes), qp->block_size);

    //uint16_t n_blocks = CEIL(num_bytes, qp->block_size, qp->block_size_log);



    nvm_cmd_t cmd;
    uint16_t cid = get_cid(&(qp->sq));
    ////printf("cid: %u\n", (unsigned int) cid);


    nvm_cmd_header(&cmd, cid, opcode, qp->nvmNamespace);
    uint64_t prp1 = pc->prp1[pc_entry];
    uint64_t prp2 = 0;
    if (pc->prps)
        prp2 = pc->prp2[pc_entry];
    ////printf("tid: %llu\tstart_lba: %llu\tn_blocks: %llu\tprp1: %p\n", (unsigned long long) (threadIdx.x+blockIdx.x*blockDim.x), (unsigned long long) starting_lba, (unsigned long long) n_blocks, (void*) prp1);
    nvm_cmd_data_ptr(&cmd, prp1, prp2);
    nvm_cmd_rw_blks(&cmd, starting_lba, n_blocks);
    uint16_t sq_pos = sq_enqueue(&qp->sq, &cmd);

    uint32_t cq_pos = cq_poll(&qp->cq, cid);
    cq_dequeue(&qp->cq, cq_pos, &qp->sq);
    //sq_dequeue(&qp->sq, sq_pos);




    put_cid(&qp->sq, cid);


}



//#ifndef __CUDACC__
//#undef __device__
//#undef __host__
//#undef __forceinline__
//#endif


#endif // __PAGE_CACHE_H__
