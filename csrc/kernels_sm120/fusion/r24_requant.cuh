// r24: integer requantization helpers for the OURS SM120 G1 epilogue.
//
// The production epilogue computes, per output,
//     q = __double2ll_rn(((double)R * row_scale) * b_scale)
// with four FP64 instructions (I2F.F64.S64, DMUL, DMUL, F2I.S64.F64).  The
// helpers below produce q with integer instructions only.  They are shared by
// the kernel (src/ours_r24_req) and the unit test
// (tests/research_r24_requant_check.cu), so the tested code is the shipped code.
//
// Domain (production): |R| <= 2^60 (kp <= 16384; kp <= 4096 gives 2^58).
// All shifts of signed values are arithmetic (floor division).
#pragma once
#include <cstdint>

namespace r24 {

// Round-to-nearest-even of x / 2^s for 0 <= s <= 61, |x| <= 2^60.
// x = f*2^s + r (0 <= r < 2^s); b = f & 1;
// q = (2x + 2^s - 1 + b) >> (s+1) = f + [r > 2^(s-1) or (r == 2^(s-1) and b)].
// s = 0 returns x.  Callers clamp s >= 62 to 61 (the result is then 0, the only
// tie |x| = 2^60 rounds to the even 0).  No overflow: |2x| + 2^61 <= 2^62.
__host__ __device__ __forceinline__ long long rne_shift(long long x, int s) {
  const long long b = (x >> s) & 1;
  return (2 * x + ((1LL << s) - 1) + b) >> (s + 1);
}

// Bit length of |x| (0 for x == 0).  Uses x ^ (x >> 63), which equals |x| - 1
// for negative x; the difference only matters at |x| = 2^k, where rounding to
// 53 bits is exact anyway.
__host__ __device__ __forceinline__ int bitlen_abs(long long x) {
  const unsigned long long m = static_cast<unsigned long long>(x ^ (x >> 63));
#ifdef __CUDA_ARCH__
  return 64 - __clzll(static_cast<long long>(m));
#else
  return m ? 64 - __builtin_clzll(m) : 0;
#endif
}

// RNE(fl53(x) / 2^s): what the FP64 path returns when row_scale * b_scale is
// exactly 2^-s (both powers of two, products exact).  fl53 is the I2F
// round-to-nearest-even to 53 significant bits; p = max(0, bitlen|x| - 53),
// w = floor(2^(p-1)), h = 2^(s-1).  Double rounding rounds up iff
//   f even: r > h + w;   f odd: r >= h - w,
// which is (x + h - 1 - w + b*(2w+1)) >> s.  Requires 10 <= s <= 61 (so
// s >= p + 2 for p <= 8).  With p = 0 this is plain RNE.
__host__ __device__ __forceinline__ long long rne_shift_i2f53(long long x, int s) {
  const int p = bitlen_abs(x) - 53;
  const long long w = p > 0 ? (1LL << p) >> 1 : 0;
  const long long b = (x >> s) & 1;
  const long long h = 1LL << (s - 1);
  return (x + h - 1 - w + b * (2 * w + 1)) >> s;
}

// Unbiased exponent and 53-bit significand of a positive normal double.
struct Decomposed {
  unsigned long long m;  // in [2^52, 2^53)
  int e;                 // value = m * 2^(e - 52)
};
__host__ __device__ __forceinline__ unsigned long long bits_of(double v) {
#ifdef __CUDA_ARCH__
  return static_cast<unsigned long long>(__double_as_longlong(v));
#else
  unsigned long long u;
  __builtin_memcpy(&u, &v, sizeof u);
  return u;
#endif
}
__host__ __device__ __forceinline__ int exponent_of(double v) {
  return static_cast<int>((bits_of(v) >> 52) & 0x7ff) - 1023;
}
__host__ __device__ __forceinline__ bool is_positive_normal(double v) {
  const unsigned long long u = bits_of(v);
  const unsigned e = static_cast<unsigned>((u >> 52) & 0x7ff);
  return (u >> 63) == 0 && e != 0 && e != 0x7ff;
}
__host__ __device__ __forceinline__ bool is_power_of_two(double v) {
  return is_positive_normal(v) && (bits_of(v) & 0x000fffffffffffffULL) == 0;
}
__host__ __device__ __forceinline__ Decomposed decompose(double v) {
  const unsigned long long u = bits_of(v);
  return Decomposed{(u & 0x000fffffffffffffULL) | 0x0010000000000000ULL,
                    static_cast<int>((u >> 52) & 0x7ff) - 1023};
}

__host__ __device__ __forceinline__ unsigned long long umulhi(unsigned long long a,
                                                              unsigned long long b) {
#ifdef __CUDA_ARCH__
  return __umul64hi(a, b);
#else
  return static_cast<unsigned long long>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

// fx: correctly rounded RNE(x * rs * bs) for positive normal rs = mr*2^(er-52),
// bs = mc*2^(ec-52), with
//   (mr<<11)*(mc<<11) = M*2^64 + Lo   (M in [2^62, 2^64), Lo = delta*2^64),
//   E = 62 - (er + ec)  so that |x*rs*bs| = u*(M + Lo/2^64) / 2^E, u = |x|.
// Fast path (66 <= E <= 127, g = E - 65 in [1, 62]):
//   Ph = umulhi(u, M);  the true F = u*M + u*Lo/2^64 lies in [Ph*2^64, (Ph+2)*2^64),
//   so with W = Ph mod 2^(g+1) the result is floor (W <= 2^g - 2) or floor + 1
//   (W >= 2^g + 1): qa = ((Ph >> g) + 1) >> 1.  W in {2^g - 1, 2^g} is ambiguous
//   and takes the exact 192-bit path below (inline, rarely executed).
struct FxRow {
  unsigned long long m11;  // mr << 11
  int e;                   // unbiased exponent of rs
};
__host__ __device__ __forceinline__ FxRow fx_prepare(double v) {
  const Decomposed d = decompose(v);
  return FxRow{d.m << 11, d.e};
}

// Exact RNE(u*(M*2^64 + Lo) / 2^(E+64)) for 66 <= E <= 127, u < 2^62.
__host__ __device__ __forceinline__ unsigned long long fx_exact_abs(
    unsigned long long u, unsigned long long M, unsigned long long Lo, int E) {
  // B = u*M, A = u*Lo (128-bit each); T = B*2^64 + A (192-bit: t2:t1:t0).
  const unsigned long long b1 = umulhi(u, M), b0 = u * M;
  const unsigned long long a1 = umulhi(u, Lo), a0 = u * Lo;
  const unsigned long long t0 = a0;
  const unsigned long long t1 = b0 + a1;
  const unsigned long long t2 = b1 + (t1 < b0 ? 1ULL : 0ULL);
  // Shift right by E + 64 = 128 + sh, sh = E - 64 in [2, 63].
  const int sh = E - 64;
  const unsigned long long qa = t2 >> sh;
  const unsigned long long rem = t2 & ((1ULL << sh) - 1);
  const unsigned long long half = 1ULL << (sh - 1);
  const bool below_nonzero = (t1 | t0) != 0;
  const bool up = rem > half || (rem == half && (below_nonzero || (qa & 1)));
  return qa + (up ? 1ULL : 0ULL);
}

__host__ __device__ __forceinline__ long long fx_requant(long long x, const FxRow& row,
                                                         const FxRow& col) {
  const unsigned long long M = umulhi(row.m11, col.m11);
  const int E = 62 - (row.e + col.e);
  const unsigned long long u = static_cast<unsigned long long>(x < 0 ? -x : x);
  const unsigned long long ph = umulhi(u, M);
  const int g = E - 65;
  const unsigned long long W = ph & ((2ULL << g) - 1);
  const unsigned long long hg = 1ULL << g;
  unsigned long long qa;
  if (W + 1 == hg || W == hg) {
    qa = fx_exact_abs(u, M, row.m11 * col.m11, E);
  } else {
    qa = ((ph >> g) + 1) >> 1;
  }
  return x < 0 ? -static_cast<long long>(qa) : static_cast<long long>(qa);
}

// Exact-path-only variant (used when a tile violates the fast-path range);
// still requires 66 <= E <= 127.
__host__ __device__ __forceinline__ long long fx_requant_exact(long long x, const FxRow& row,
                                                               const FxRow& col) {
  const unsigned long long M = umulhi(row.m11, col.m11);
  const int E = 62 - (row.e + col.e);
  const unsigned long long u = static_cast<unsigned long long>(x < 0 ? -x : x);
  const unsigned long long qa = fx_exact_abs(u, M, row.m11 * col.m11, E);
  return x < 0 ? -static_cast<long long>(qa) : static_cast<long long>(qa);
}

// Fast-path range for a pair of exponents: 66 <= 62 - (er + ec) <= 127.
__host__ __device__ __forceinline__ bool fx_in_range(int er, int ec) {
  const int E = 62 - (er + ec);
  return E >= 66 && E <= 127;
}

// Staged-epilogue geometry of the 64x32 tile, 128 threads (4 warps, wm = warp&1,
// wn = warp>>1).  C fragment of thread tid: row 32mm + 16wm + lane/4 + 8v1,
// column 16nn + 8wn + 2(lane%4) + v0, index v0 + 2v1 + 4mm + 8nn.
__host__ __device__ __forceinline__ int frag_row(int tid, int v1, int mm) {
  const int lane = tid & 31, wm = (tid >> 5) & 1;
  return 32 * mm + 16 * wm + (lane >> 2) + 8 * v1;
}
__host__ __device__ __forceinline__ int frag_col(int tid, int v0, int nn) {
  const int lane = tid & 31, wn = tid >> 6;
  return 16 * nn + 8 * wn + 2 * (lane & 3) + v0;
}
// Equals int8dfk_exp::stage_offset(frag_row(tid,v1,mm), frag_col(tid,0,nn)):
// the row term's swizzle bit ((row>>2)&1) does not depend on v1/mm, and the
// column word index is (cbase>>2) | (nn<<2), so the xor only flips nn.
__host__ __device__ __forceinline__ int stage_pair_offset(int tid, int v1, int mm, int nn) {
  const int lane = tid & 31, wm = (tid >> 5) & 1, wn = tid >> 6;
  const int rbase = 16 * wm + (lane >> 2);
  const int cbase = 8 * wn + 2 * (lane & 3);
  const int swbit = (rbase >> 2) & 1;
  return rbase * 32 + cbase + 256 * v1 + 1024 * mm + 16 * (nn ^ swbit);
}
__host__ __device__ __forceinline__ int reference_stage_offset(int row, int column) {
  return row * 32 + (((column >> 2) ^ (((row >> 2) & 1) << 2)) << 2) + (column & 3);
}

// The four-instruction FP64 reference (production arithmetic order).
__host__ __device__ __forceinline__ long long fp64_requant(long long x, double rs, double bs) {
#ifdef __CUDA_ARCH__
  return __double2ll_rn((static_cast<double>(x) * rs) * bs);
#else
  return static_cast<long long>(__builtin_nearbyint((static_cast<double>(x) * rs) * bs));
#endif
}

}  // namespace r24
