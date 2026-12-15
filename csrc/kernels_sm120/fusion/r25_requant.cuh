// R25: FP64-free per-output requantization. Positive normal scale metadata;
// |R| <= 2^60 and |q| < 2^62. Scale preparation in the caller is separate.
#pragma once
#include <cstdint>
#include <cmath>

namespace r25 {
using U = unsigned long long;
struct Sig { U m; int e; };  // value = m * 2^(e-52), 53 significant bits

__host__ __device__ __forceinline__ U bits(double x) {
  U u;
#ifdef __CUDA_ARCH__
  u = static_cast<U>(__double_as_longlong(x));
#else
  __builtin_memcpy(&u, &x, 8);
#endif
  return u;
}
__host__ __device__ __forceinline__ int length(U x) {
#ifdef __CUDA_ARCH__
  return x ? 64 - __clzll(static_cast<long long>(x)) : 0;
#else
  return x ? 64 - __builtin_clzll(x) : 0;
#endif
}
__host__ __device__ __forceinline__ U high(U a, U b) {
#ifdef __CUDA_ARCH__
  return __umul64hi(a, b);
#else
  return static_cast<U>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}
__host__ __device__ __forceinline__ U round_shift(U v, int s) {
  if (s <= 0) return v << (-s);
  if (s > 63) return 0;
  const U q = v >> s, r = v & ((1ULL << s) - 1), h = 1ULL << (s - 1);
  return q + (r > h || (r == h && (q & 1)));
}
__host__ __device__ __forceinline__ Sig scale(double x) {
  const U u = bits(x);
  if ((u & 0x7fffffffffffffffULL) == 0) return {0, 0};
  return {(u & 0xfffffffffffffULL) | (1ULL << 52), int((u >> 52) & 2047) - 1023};
}
__host__ __device__ __forceinline__ Sig from_unsigned(U x) {
  const int n = length(x);
  U m = n > 53 ? round_shift(x, n - 53) : x << (53 - n);
  int e = n - 1;
  if (m == (1ULL << 53)) { m >>= 1; ++e; }
  return {m, e};
}
// Emulate a correctly rounded, normal FP64 multiply using a 106-bit product.
__host__ __device__ __forceinline__ Sig multiply(Sig a, Sig b) {
  const U lo = a.m * b.m, hi = high(a.m, b.m);
  const int carry = int(hi >> 41);  // product bit 105
  const int s = 52 + carry;
  U m = (hi << (64 - s)) | (lo >> s);
  const U r = lo & ((1ULL << s) - 1), h = 1ULL << (s - 1);
  m += r > h || (r == h && (m & 1));
  int e = a.e + b.e + carry;
  if (m == (1ULL << 53)) { m >>= 1; ++e; }
  return {m, e};
}
// Emulates int64->FP64 RN, two ordered FP64 multiplies, FP64->int64 RN.
// No floating arithmetic or conversion is used. Zero scales are supported.
__host__ __device__ __forceinline__ long long soft(long long x, Sig a, Sig b) {
  if (!x || !a.m || !b.m) return 0;
  const U u = static_cast<U>(x < 0 ? -x : x);
  Sig v = multiply(multiply(from_unsigned(u), a), b);
  const U q = round_shift(v.m, 52 - v.e);
  return x < 0 ? -static_cast<long long>(q) : static_cast<long long>(q);
}

#ifdef __CUDACC__
struct FF { float h, l; };
__device__ __forceinline__ FF ff_scale(double x) {
  // Decompose with integer operations, avoiding FP64 subtraction even in
  // metadata preparation. The selected exponent range stays normal in FP32.
  if ((bits(x) & 0x7fffffffffffffffULL) == 0) return {0.f, 0.f};
  const Sig d = scale(x);
  const float hi = __ull2float_rn(d.m);
  const long long rem = static_cast<long long>(d.m) - __float2ll_rn(hi);
  return {scalbnf(hi, d.e - 52), scalbnf(__ll2float_rn(rem), d.e - 52)};
}
__device__ __forceinline__ FF ff_int(long long x) {
  const float h = __ll2float_rn(x);
  return {h, __ll2float_rn(x - __float2ll_rn(h))};
}
__device__ __forceinline__ FF ff_mul(FF a, FF b) {
  const float h = __fmul_rn(a.h, b.h);
  const float l = __fadd_rn(__fmaf_rn(a.h, b.h, -h),
                           __fadd_rn(__fmul_rn(a.h, b.l), __fmul_rn(a.l, b.h)));
  const float s = __fadd_rn(h, l);
  return {s, __fadd_rn(__fsub_rn(h, s), l)};
}
__device__ __forceinline__ long long ff_round(FF x) {
  const long long hi = __float2ll_rn(x.h), lo = __float2ll_rn(x.l);
  long long q = hi + lo;
  const float r = __fadd_rn(__fsub_rn(x.h, __ll2float_rn(hi)),
                           __fsub_rn(x.l, __ll2float_rn(lo)));
  if (r > .5f || (r == .5f && (q & 1))) ++q;
  if (r < -.5f || (r == -.5f && (q & 1))) --q;
  return q;
}
__device__ __forceinline__ long long compensated(long long x, FF a, FF b) {
  return ff_round(ff_mul(ff_mul(ff_int(x), a), b));
}
__device__ __forceinline__ long long single(long long x, FF a, FF b) {
  return __float2ll_rn(__fmul_rn(__fmul_rn(__ll2float_rn(x), a.h), b.h));
}
#endif
}  // namespace r25
