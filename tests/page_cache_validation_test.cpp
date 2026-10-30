#include "page_cache_validation.h"

#include <cstdint>
#include <iostream>
#include <limits>

namespace {

bool expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        return false;
    }
    return true;
}

} // namespace

int main() {
    using grafio::page_cache_validation::is_power_of_two;
    using grafio::page_cache_validation::multiplication_fits_uint64;

    bool passed = true;
    passed &= expect(!is_power_of_two(0), "zero is not a power of two");
    passed &= expect(is_power_of_two(1), "one is a power of two");
    passed &= expect(is_power_of_two(4096), "4 KiB is a power of two");
    passed &= expect(!is_power_of_two(6144), "6 KiB is not a power of two");
    passed &= expect(!is_power_of_two(3), "three is not a power of two");

    passed &= expect(multiplication_fits_uint64(4096, 1024),
                     "ordinary cache sizes fit in uint64_t");
    passed &= expect(multiplication_fits_uint64(0, std::numeric_limits<uint64_t>::max()),
                     "zero-size multiplication fits");
    passed &= expect(!multiplication_fits_uint64(std::numeric_limits<uint64_t>::max(), 2),
                     "overflowing cache size is rejected");
    passed &= expect(multiplication_fits_uint64(std::numeric_limits<uint64_t>::max(), 1),
                     "maximum value times one fits");

    return passed ? 0 : 1;
}
