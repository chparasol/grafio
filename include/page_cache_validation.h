#pragma once

#include <cstdint>
#include <limits>

namespace grafio {
namespace page_cache_validation {

constexpr bool is_power_of_two(uint64_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

constexpr bool multiplication_fits_uint64(uint64_t left, uint64_t right) {
    return left == 0 || right <= std::numeric_limits<uint64_t>::max() / left;
}

} // namespace page_cache_validation
} // namespace grafio
