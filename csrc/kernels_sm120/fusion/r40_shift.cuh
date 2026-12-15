// R40: power-of-two-scale requantization for the OURS G1 epilogue (SM120), and the
// matching exponent-add scaling for the non-fusion FP64 boundary (fairness twin).
//
// The r39 quantizer (research_r39/sm100_p2.cu) rounds every BASE-256 digit scale and
// the G1 output base up to a power of two.  The cached G1 row scale
// (2^-32 a_scale / output_base, prepared exactly by r28) and the C_occ column scale
// are then 2^e_r and 2^e_c, and the production epilogue
//     q = rne(fl53(R) * 2^e_r * 2^e_c),   |R| < 2^61,
// needs no product: with s = -(e_r + e_c) it is a rounding shift of the radix
// accumulator R by s bits, and an exact left shift when s <= 0 (R is then coarser
// than the output digit; this happens for a minority of real tiles).
//
// One branch-free sequence per output on x = s - 1 = xr + xc,
// xr = -e_r - 1 = 1022 - field(row), xc = -e_c = 1023 - field(col):
//   t = (R << clamp(-x, 0, 63)) >> clamp(x, 0, 63)   = floor(R * 2^-x)
//   Mode 1  half-up        q = (t + 1) >> 1           = floor(R * 2^-s + 1/2)
//   Mode 2  ties-to-even   q = q1 - (tie & q1 & 1),  tie: t odd and no set bit of R below 2^x
//   Mode 3  fp64-exact     Mode 2 applied to fl53(R) (the I2F rounding of the FP64 path):
//                          bit-identical to rne(fl53(R) * 2^-s) for power-of-two scales
//   Mode 4  fp64-light     I2F, exponent subtraction, F2I (2 FP64 instructions instead of 4):
//                          bit-identical to the FP64 epilogue by construction
// A row or column outside the tile gets the part kOut (so x >= 3072 is clamped to 63):
// t = R >> 63 is 0 or -1 and modes 1-3 return exactly 0 for any 64-bit R; mode 4
// clamps s to 200 so |R| 2^-200 rounds to 0.
// Callers must check that every valid row/column scale is a positive-normal power of
// two (pow2_normal) and use the bit-exact legacy path otherwise.
#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define R40_HD __host__ __device__ __forceinline__
#else
#define R40_HD inline
#endif
namespace r40 {
using U = unsigned long long;
constexpr int kOut = 4096;
R40_HD U bits(double v) {
#ifdef __CUDA_ARCH__
  return static_cast<U>(__double_as_longlong(v));
#else
  U u; __builtin_memcpy(&u, &v, sizeof u); return u;
#endif
}
R40_HD double from_bits(U u) {
#ifdef __CUDA_ARCH__
  return __longlong_as_double(static_cast<long long>(u));
#else
  double v; __builtin_memcpy(&v, &u, sizeof v); return v;
#endif
}
R40_HD int field(U b) { return static_cast<int>((b >> 52) & 2047u); }
R40_HD bool pow2_normal(U b) {
  const int f = field(b);
  return (b >> 63) == 0ULL && f != 0 && f != 2047 && (b & 0x000FFFFFFFFFFFFFULL) == 0ULL;
}
R40_HD int row_part(U b) { return 1022 - field(b); }   // -e_r - 1
R40_HD int col_part(U b) { return 1023 - field(b); }   // -e_c
R40_HD int clamp063(int v) { return v < 0 ? 0 : (v > 63 ? 63 : v); }
R40_HD int bitlen(U a) {
#ifdef __CUDA_ARCH__
  return 64 - __clzll(static_cast<long long>(a));
#else
  return a ? 64 - __builtin_clzll(a) : 0;
#endif
}
// fl53(R) as an integer: R rounded to 53 significant bits, ties to even (exactly the
// value of the I2F.F64.S64 result).  |R| < 2^62.
R40_HD long long round53(long long R) {
  const U a = static_cast<U>(R ^ (R >> 63));          // |R| - [R < 0]: same bit length except at -2^k (exact anyway)
  int p = bitlen(a) - 53;
  p = p < 0 ? 0 : p;                                    // 0..9
  const long long b = (R >> p) & 1;
  // rne(R / 2^p); unsigned so that an out-of-domain |R| >= 2^62 (invalid outputs only) wraps
  const U num = 2ULL * static_cast<U>(R) + ((1ULL << p) - 1ULL) + static_cast<U>(b);
  const long long r = static_cast<long long>(num) >> (p + 1);
  return static_cast<long long>(static_cast<U>(r) << p);
}
template <int Mode> R40_HD long long requant(long long R, int x) {
  static_assert(Mode >= 1 && Mode <= 4, "r40 mode");
  if constexpr (Mode == 4) {
    int s = x + 1;
    s = s < -60 ? -60 : (s > 200 ? 200 : s);
    const double d = static_cast<double>(R);                       // I2F.F64.S64 = fl53(R)
    const U shifted = bits(d) - (static_cast<U>(static_cast<long long>(s)) << 52);
    const double v = R == 0 ? 0.0 : from_bits(shifted);            // exact d * 2^-s
#ifdef __CUDA_ARCH__
    return __double2ll_rn(v);                                      // F2I.S64.F64 (RNE)
#else
    return static_cast<long long>(__builtin_nearbyint(v));         // host: default RNE mode
#endif
  } else {
    if (Mode == 3) R = round53(R);
    const int r = clamp063(x), l = clamp063(-x);
    const long long t = static_cast<long long>(static_cast<U>(R) << l) >> r;
    long long q = (t + 1) >> 1;
    if (Mode >= 2) {
      const U low = static_cast<U>(R) & ((1ULL << r) - 1ULL);
      const long long tie = (t & 1) & static_cast<long long>(low == 0ULL);
      q -= tie & q & 1;
    }
    return q;
  }
}
template <bool B> struct Tag { static constexpr bool value = B; };
// Non-fusion FP64-boundary twin, TRIDIR fast loop: the caller has checked twin_ok for every valid output of
// the thread (both scales positive-normal powers of two and e_r + e_c in [-1022, 961]), so
// d * 2^(e_r + e_c) is a normal binary64 for every 1 <= |R| < 2^62 and needs no fallback.
R40_HD bool twin_ok(U rb, U cb) {
  const int add = field(rb) + field(cb) - 2046;
  return pow2_normal(rb) && pow2_normal(cb) && add >= -1022 && add <= 961;
}
R40_HD double twin_fast(long long R, double d, U rb, U cb) {
  const int add = field(rb) + field(cb) - 2046;
  return R == 0 ? 0.0 : from_bits(bits(d) + (static_cast<U>(static_cast<long long>(add)) << 52));
}
// Non-fusion FP64-boundary twin: the stored FP64 boundary value d * rs * bs (d = fl53(R)) with the two
// DMULs replaced by an exponent addition.  Exact (bit-identical) whenever rs and bs are
// positive-normal powers of two and the result is normal; anything else multiplies.
R40_HD double scale_pow2(long long R, double d, double rs, double bs) {
  const U rb = bits(rs), cb = bits(bs), db = bits(d);
  if (pow2_normal(rb) && pow2_normal(cb)) {
    if (R == 0) return 0.0;                         // d = +0 and rs, bs > 0: the product is +0
    const int add = field(rb) + field(cb) - 2046;   // e_r + e_c
    const int f = field(db) + add;
    if (f >= 1 && f <= 2046) return from_bits(db + (static_cast<U>(static_cast<long long>(add)) << 52));
  }
  return d * rs * bs;
}
}  // namespace r40
#undef R40_HD
