#ifndef BAM_PAGE_CACHE_STATS_H
#define BAM_PAGE_CACHE_STATS_H

#include <cstdint>

struct RangeStats {
    uint64_t logical_accesses = 0;
    uint64_t hit_accesses = 0;
    uint64_t miss_accesses = 0;
    uint64_t cache_fill_reads = 0;

    RangeStats& operator+=(const RangeStats& other)
    {
        logical_accesses += other.logical_accesses;
        hit_accesses += other.hit_accesses;
        miss_accesses += other.miss_accesses;
        cache_fill_reads += other.cache_fill_reads;
        return *this;
    }
};

#endif
