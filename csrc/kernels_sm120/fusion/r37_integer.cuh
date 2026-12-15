// R37: full-domain lean requantization.  Variant A (r35::requant, hi3 products) needs
// s = -2-e_r-e_c in [2,63] for |q-exact|<=1.  Variant B below uses the exact 128-bit
// product and a 128-bit shift, valid for s in [-40,63], so the per-thread fast domain
// covers every positive-normal scale pair seen in practice; the legacy ordered path is
// left only for zero/subnormal/inf/NaN scales.
#pragma once
#include "r35_integer.cuh"
#ifdef __CUDACC__
#define R37_HD __host__ __device__ __forceinline__
#else
#define R37_HD inline
#endif
namespace r37 {
using U = unsigned long long;
// Exact 128-bit product of signed R and unsigned M: hi = floor(R*M/2^64), lo = low 64 bits.
R37_HD void product128(long long R, U M, long long& hi, U& lo) {
  lo = static_cast<U>(R) * M;
  hi = r35::shigh_exact(R, M);
}
// q = round(P / 2^(64+s)) for the 128-bit P = hi:lo and s in [-40, 63].
// Round 0: half-up (floor(x + 1/2)).  Round 1: ties-to-even with the full sticky.
template <int Round> R37_HD long long round128(long long hi, U lo, int s) {
  if (s >= 1) {
    const long long q = hi >> s;
    const U rem = static_cast<U>(hi) & ((1ULL << s) - 1ULL), half = 1ULL << (s - 1);
    if (Round == 0) return q + (rem >= half ? 1 : 0);
    return q + (((rem > half) | ((rem == half) & ((lo != 0ULL) | static_cast<U>(q & 1)))) ? 1 : 0);
  }
  const int t = 64 + s;                           // 24..64: shift of the 128-bit value
  const U hi_part = t == 64 ? 0ULL : (static_cast<U>(hi) << (64 - t));
  const U lo_part = t == 64 ? 0ULL : (lo >> t);
  const long long q = t == 64 ? hi : static_cast<long long>(hi_part | lo_part);
  const U bit = (lo >> (t - 1)) & 1ULL;
  if (Round == 0) return q + static_cast<long long>(bit);
  const U below = lo & ((1ULL << (t - 1)) - 1ULL);
  return q + static_cast<long long>(bit & ((below != 0ULL) | static_cast<U>(q & 1)));
}
template <int Round> R37_HD long long requant(long long R, U m_row11, U m_col11, int s) {
  const U M = r31::hi3(m_row11, m_col11);
  long long hi; U lo;
  product128(R, M, hi, lo);
  return round128<Round>(hi, lo, s);
}
}  // namespace r37
#undef R37_HD
