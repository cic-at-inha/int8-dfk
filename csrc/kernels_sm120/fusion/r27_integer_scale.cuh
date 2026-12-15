// Integer implementation of binary64 scale arithmetic, round to nearest/even.
// Binary64 input/output values are metadata bit patterns, never FP operands.
#pragma once
#include <cstdint>

#if defined(__CUDACC__)
#define R27_HD __host__ __device__ __forceinline__
#else
#define R27_HD inline
#endif

namespace r27 {
using U = unsigned long long;
constexpr U sign_bit = 1ULL << 63;
constexpr U fraction = (1ULL << 52) - 1;
constexpr U infinity = 0x7ff0000000000000ULL;
constexpr U quiet_nan = 0x7ff8000000000000ULL;
struct Normal { U m; int e; };

R27_HD U bits(double value) {
#ifdef __CUDA_ARCH__
  return static_cast<U>(__double_as_longlong(value));
#else
  U result; __builtin_memcpy(&result, &value, sizeof(result)); return result;
#endif
}
R27_HD double metadata(U value) {
#ifdef __CUDA_ARCH__
  return __longlong_as_double(static_cast<long long>(value));
#else
  double result; __builtin_memcpy(&result, &value, sizeof(result)); return result;
#endif
}
R27_HD int length(U value) {
#ifdef __CUDA_ARCH__
  return value ? 64 - __clzll(static_cast<long long>(value)) : 0;
#else
  return value ? 64 - __builtin_clzll(value) : 0;
#endif
}
// Also keep address calculations integer-only in the generated SASS. A CUDA
// div.u32 can otherwise lower to I2F/MUFU.RCP/F2I even though its PTX is integer.
R27_HD unsigned index_div(unsigned numerator, unsigned denominator) {
  if (!denominator) return 0xffffffffU;
  if (numerator < denominator) return 0;
  if (!(denominator & (denominator - 1)))
    return numerator >> (length(denominator) - 1);
  const int shift = length(numerator) - length(denominator);
  unsigned divisor = denominator << shift, quotient = 0;
#ifdef __CUDACC__
#pragma unroll 1
#endif
  for (int bit = shift; bit >= 0; --bit) {
    if (numerator >= divisor) { numerator -= divisor; quotient |= 1U << bit; }
    divisor >>= 1;
  }
  return quotient;
}
R27_HD U high(U a, U b) {
#ifdef __CUDA_ARCH__
  return __umul64hi(a, b);
#else
  return static_cast<U>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}
// Caller excludes zero, infinity and NaN. Subnormals are normalized exactly.
R27_HD Normal unpack(U raw) {
  const int field = static_cast<int>((raw >> 52) & 2047);
  const U m = raw & fraction;
  if (field) return {m | (1ULL << 52), field - 1023};
  const int shift = 53 - length(m);
  return {m << shift, -1022 - shift};
}

// Exact magnitude = (q + rem / denominator) * 2^(e-52), 2^52<=q<2^53.
// The quotient is deliberately not rounded before handling gradual underflow.
R27_HD U pack(U q, int e, U rem, U denominator, U sign) {
  if (e < -1022) {
    const int shift = -1022 - e;
    if (shift > 53) return sign;
    const U discarded = q & ((1ULL << shift) - 1);
    const U half = 1ULL << (shift - 1);
    U mantissa = q >> shift;
    mantissa += discarded > half ||
                (discarded == half && (rem || (mantissa & 1)));
    // Rounding the largest subnormal can produce the smallest normal.
    return sign | mantissa;
  }
  q += 2 * rem > denominator ||
       (2 * rem == denominator && (q & 1));
  if (q == (1ULL << 53)) { q >>= 1; ++e; }
  if (e > 1023) return sign | infinity;
  return sign | (static_cast<U>(e + 1023) << 52) | (q & fraction);
}

R27_HD U multiply(U a, U b) {
  const U sign = (a ^ b) & sign_bit;
  const U aa = a & ~sign_bit, bb = b & ~sign_bit;
  if (aa >= infinity || bb >= infinity) {
    if (aa > infinity || bb > infinity || !aa || !bb) return quiet_nan;
    return sign | infinity;
  }
  if (!aa || !bb) return sign;
  const Normal x = unpack(aa), y = unpack(bb);
  const U lo = x.m * y.m, hi = high(x.m, y.m);
  const int carry = static_cast<int>(hi >> 41);
  const int shift = 52 + carry;
  const U q = (hi << (64 - shift)) | (lo >> shift);
  const U rem = lo & ((1ULL << shift) - 1);
  return pack(q, x.e + y.e + carry, rem, 1ULL << shift, sign);
}

// Restoring division in base 16: 13 quotient nibbles, all intermediates <2^57.
// Avoid C++ '/' here: CUDA's generic integer divide may use an FP reciprocal.
R27_HD U divide(U a, U b) {
  const U sign = (a ^ b) & sign_bit;
  const U aa = a & ~sign_bit, bb = b & ~sign_bit;
  if (aa > infinity || bb > infinity || (aa == infinity && bb == infinity) || (!aa && !bb))
    return quiet_nan;
  if (aa == infinity || !bb) return sign | infinity;
  if (!aa || bb == infinity) return sign;
  const Normal x = unpack(aa), y = unpack(bb);
  U numerator = x.m;
  int e = x.e - y.e;
  if (numerator < y.m) { numerator <<= 1; --e; }
  U q, rem;
  if (y.m == (1ULL << 52)) {
    q = numerator; rem = 0;
  } else if (numerator == y.m) {
    q = 1ULL << 52; rem = 0;
  } else {
    q = 1; rem = numerator - y.m;
    const U d8 = y.m << 3, d4 = y.m << 2, d2 = y.m << 1;
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (int nibble = 0; nibble < 13; ++nibble) {
      rem <<= 4;
      unsigned digit = 0;
      if (rem >= d8) { rem -= d8; digit |= 8; }
      if (rem >= d4) { rem -= d4; digit |= 4; }
      if (rem >= d2) { rem -= d2; digit |= 2; }
      if (rem >= y.m) { rem -= y.m; digit |= 1; }
      q = (q << 4) | digit;
    }
  }
  return pack(q, e, rem, y.m, sign);
}

R27_HD U from_i64(long long value) {
  if (!value) return 0;
  const U sign = value < 0 ? sign_bit : 0;
  const U u = value < 0 ? 0ULL - static_cast<U>(value) : static_cast<U>(value);
  const int n = length(u);
  if (n <= 53) return pack(u << (53 - n), n - 1, 0, 1, sign);
  const int shift = n - 53;
  return pack(u >> shift, n - 1, u & ((1ULL << shift) - 1), 1ULL << shift, sign);
}
R27_HD long long to_i64(U raw) {
  const U magnitude = raw & ~sign_bit;
  if (!magnitude) return 0;
  if (magnitude >= infinity) return static_cast<long long>(sign_bit);
  const Normal x = unpack(magnitude);
  if (x.e < -1) return 0;
  if (x.e > 63) return static_cast<long long>(sign_bit);
  U q;
  const int shift = 52 - x.e;
  if (shift <= 0) q = x.m << (-shift);
  else {
    q = x.m >> shift;
    const U rem = x.m & ((1ULL << shift) - 1), half = 1ULL << (shift - 1);
    q += rem > half || (rem == half && (q & 1));
  }
  if (q > sign_bit || (q == sign_bit && !(raw & sign_bit)))
    return static_cast<long long>(sign_bit);
  return static_cast<long long>((raw & sign_bit) ? 0ULL - q : q);
}

// Preserve the production operation order, including each RNE rounding.
R27_HD U row_scale(U a_scale, U output_base, U weight, bool defer_weight) {
  return divide(defer_weight ? multiply(weight, a_scale) : a_scale, output_base);
}
R27_HD long long requant(long long value, U row, U column) {
  return to_i64(multiply(multiply(from_i64(value), row), column));
}

// Normal intermediates are the production case. Keep significands/exponents
// in registers across the two ordered multiplies instead of packing twice.
R27_HD Normal multiply_normal(Normal a, Normal b) {
  const U lo = a.m * b.m, hi = high(a.m, b.m);
  const int carry = static_cast<int>(hi >> 41), shift = 52 + carry;
  U m = (hi << (64 - shift)) | (lo >> shift);
  const U rem = lo & ((1ULL << shift) - 1), half = 1ULL << (shift - 1);
  m += rem > half || (rem == half && (m & 1));
  int e = a.e + b.e + carry;
  if (m == (1ULL << 53)) { m >>= 1; ++e; }
  return {m, e};
}
R27_HD long long requant_exact(long long value, U row, U column) {
  const unsigned re = static_cast<unsigned>((row >> 52) & 2047);
  const unsigned ce = static_cast<unsigned>((column >> 52) & 2047);
  if (!value || ((row | column) & sign_bit) || !re || re == 2047 || !ce || ce == 2047)
    return requant(value, row, column);
  const Normal v = unpack(from_i64(value) & ~sign_bit), r = unpack(row), c = unpack(column);
  const int first = v.e + r.e, total = first + c.e;
  if (first < -1022 || first > 1021 || total < -1022 || total > 59)
    return requant(value, row, column);
  const Normal result = multiply_normal(multiply_normal(v, r), c);
  const int shift = 52 - result.e;
  U q;
  if (shift > 63) q = 0;
  else if (shift <= 0) q = result.m << (-shift);
  else {
    q = result.m >> shift;
    const U rem = result.m & ((1ULL << shift) - 1), half = 1ULL << (shift - 1);
    q += rem > half || (rem == half && (q & 1));
  }
  return static_cast<long long>(value < 0 ? 0ULL - q : q);
}
}  // namespace r27

#undef R27_HD
