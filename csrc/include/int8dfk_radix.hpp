#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

namespace int8dfk {
namespace radix {
constexpr int kBase = 256;
constexpr int kDigitMin = -128;
constexpr int kDigitMax = 127;
constexpr int kMaxDigits = 7;

constexpr int64_t sum_weights(int k) {
    int64_t sum = 0;
    for (int i = 0; i < k; ++i) sum = sum * kBase + 1;
    return sum;
}
constexpr int64_t q_limit(int k) { return kDigitMax * sum_weights(k); }
constexpr int64_t kSevenDigitLimit = q_limit(kMaxDigits);
static_assert(kSevenDigitLimit > 0 &&
                  kSevenDigitLimit < std::numeric_limits<int64_t>::max(),
              "seven BASE-256 digits must fit int64");

#if defined(__CUDACC__)
#define INT8DFK_RADIX_HD __host__ __device__
#else
#define INT8DFK_RADIX_HD
#endif

// Every caller supplies a numerator known to be divisible by 256.  Shift only
// a non-negative magnitude so the result does not depend on the implementation
// defined signed-right-shift rule for negative values in a host/CUDA compiler.
INT8DFK_RADIX_HD inline int64_t exact_base256_quotient(int64_t numerator) {
#if defined(__CUDA_ARCH__)
    // Device BASE-256 extraction guarantees exact divisibility, so CUDA's
    // arithmetic signed shift is the quotient directly.  Keeping the
    // magnitude-based portability shim here made nvcc emit five extra pairs
    // of 32/64-bit shifts in every production five-byte encoder.
    return numerator >> 8;
#else
    if (numerator >= 0) return numerator >> 8;
    const uint64_t magnitude = static_cast<uint64_t>(-(numerator + 1)) + 1u;
    return -static_cast<int64_t>(magnitude >> 8);
#endif
}

#undef INT8DFK_RADIX_HD

constexpr int64_t prefix_abs_bound(int planes) {
    int64_t leading = kDigitMax;
    int64_t following = 0;
    for (int i = 1; i < planes; ++i) {
        leading *= kBase;
        following = following * kBase + -kDigitMin;
    }
    // The most-negative canonical prefix is [-127, -128, ..., -128].
    return leading + following;
}
constexpr int64_t kFourPlanePrefixBound = prefix_abs_bound(4);
static_assert(kFourPlanePrefixBound < std::numeric_limits<int32_t>::max(),
              "canonical four-plane BASE-256 prefix must fit int32");

inline double msb_scale(double magnitude, int k) {
    if (k < 1 || k > kMaxDigits || !std::isfinite(magnitude) || magnitude < 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double protected_magnitude = std::fmax(magnitude, 1e-300);
    const int64_t limit = q_limit(k);
    double unit = protected_magnitude / double(limit);
    for (int attempt = 0; attempt < 16; ++attempt) {
        if (std::llrint(protected_magnitude / unit) <= limit) {
            return std::ldexp(unit, 8 * (k - 1));
        }
        unit = std::nextafter(unit, std::numeric_limits<double>::infinity());
    }
    return std::numeric_limits<double>::quiet_NaN();
}

inline bool balanced_digits(int64_t q, int k, int8_t* out_msb_first) {
    if (k < 1 || k > kMaxDigits || !out_msb_first) return false;
    if (q < -q_limit(k) || q > q_limit(k)) return false;
    for (int out = k - 1; out >= 0; --out) {
        const int low = static_cast<int>(q & 0xff);
        const int digit = low >= 128 ? low - kBase : low;
        out_msb_first[out] = static_cast<int8_t>(digit);
        q = exact_base256_quotient(q - digit);
    }
    return q == 0 && out_msb_first[0] != kDigitMin;
}
}  // namespace radix
}  // namespace int8dfk
