// R35: lean fixed-point requantization for the OURS G1 epilogue (SM120).
//
// Production contract (unchanged from r24-r34): q = round(R * s_row * s_col)
// with |R| < 2^61 and positive-normal binary64 scales.  With m11 = (frac|2^52)<<11
// in [2^63, 2^64) and e the unbiased exponent,
//   s_row * s_col = (m_r11 * m_c11) * 2^(e_r + e_c - 126)
//   q = R * M * 2^(e_r + e_c - 62),  M = high64(m_r11 * m_c11) in [2^62, 2^64)
//     = h / 2^s,  h = floor(R * M / 2^64),  s = -2 - e_r - e_c   (s in [2, 63])
// The fast path uses the three-limb upper product (r31::hi3, lower bound,
// error <= 2 units) for both the coefficient and the scaled accumulator, a sign
// mask instead of |R|/negation, and no per-output branch.  |q - exact| <= 1.
// Invalid (padded) rows/columns carry m11 = 0 and a valid exponent, so their
// result is exactly 0 without a select.  Anything outside the domain (zero,
// subnormal, inf/NaN scales, s out of range) is handled per thread by the
// slow path (r33::ordered, bit-exact legacy rounding).
#pragma once
#include "r31_integer.cuh"
#include "r33_integer.cuh"
#ifdef __CUDACC__
#define R35_HD __host__ __device__ __forceinline__
#else
#define R35_HD inline
#endif
namespace r35 {
using U = unsigned long long;
struct Scale { U m11; int e; unsigned ok; };
R35_HD Scale decode(U u) {
  const unsigned field = static_cast<unsigned>(u >> 52) & 2047u;
  Scale s;
  s.ok = ((u >> 63) == 0ULL) & (field != 0u) & (field != 2047u);
  s.m11 = (u << 11) | (1ULL << 63);
  s.e = static_cast<int>(field) - 1023;
  return s;
}
R35_HD Scale decode(double v) { return decode(r27::bits(v)); }
// Lower bound of floor(R * M / 2^64) for signed R and unsigned M, error <= 2 units
// beyond the dropped fraction: hi3(u, M) - (R < 0 ? M : 0) in two's complement.
R35_HD long long shigh(long long R, U M) {
  const U h = r31::hi3(static_cast<U>(R), M);
  const U mask = static_cast<U>(R >> 63);
  return static_cast<long long>(h - (M & mask));
}
// Exact floor(R * M / 2^64) (four partial products).
R35_HD long long shigh_exact(long long R, U M) {
  const U u = static_cast<U>(R);
#ifdef __CUDA_ARCH__
  const U h = __umul64hi(u, M);
#else
  const U h = static_cast<U>((static_cast<unsigned __int128>(u) * M) >> 64);
#endif
  const U mask = static_cast<U>(R >> 63);
  return static_cast<long long>(h - (M & mask));
}
// Round h / 2^s, s in [2, 63].  Round 0: half-up (floor(h/2^s + 1/2)).
// Round 1: ties-to-even on h (the low bits of h act as the fraction).
template <int Round> R35_HD long long round_shift(long long h, int s) {
  if (Round == 0) return (h + (1LL << (s - 1))) >> s;
  const long long q = h >> s;
  const U rem = static_cast<U>(h) & ((1ULL << s) - 1ULL), half = 1ULL << (s - 1);
  return q + ((rem > half) | ((rem == half) & static_cast<U>(q & 1)));
}
template <int Round, int ExactHigh>
R35_HD long long requant(long long R, U m_row11, U m_col11, int s) {
#ifdef __CUDA_ARCH__
  const U M = ExactHigh ? __umul64hi(m_row11, m_col11) : r31::hi3(m_row11, m_col11);
#else
  const U M = ExactHigh ? static_cast<U>((static_cast<unsigned __int128>(m_row11) * m_col11) >> 64)
                        : r31::hi3(m_row11, m_col11);
#endif
  const long long h = ExactHigh ? shigh_exact(R, M) : shigh(R, M);
  return round_shift<Round>(h, s);
}
}  // namespace r35
#undef R35_HD
