#pragma once
#include <cuda_runtime.h>
#include <cstdint>

#ifndef EXP_INT_RNE
#define EXP_INT_RNE 0
#endif
#ifndef EXP_SMEM_EPI
#define EXP_SMEM_EPI 0
#endif
#ifndef EXP_TILE_NFAST
#define EXP_TILE_NFAST 0
#endif

namespace int8dfk_exp {
// Round-to-nearest-even double -> int64.  With EXP_INT_RNE the conversion is
// done with integer instructions: on SM120 F2I.S64.F64 issues on the
// 2-per-clock FP64 unit, which the G1 epilogue already loads with I2F and two
// DMULs per element.  Bit-identical to __double2ll_rn for |x| < 2^52 (the
// five-digit code domain is below 2^40); larger magnitudes, inf and NaN keep
// the hardware conversion, so every input maps exactly as before.
__device__ __forceinline__ long long rne_ll(double x) {
#if EXP_INT_RNE == 2
  // x + 1.5*2^52 lies in [2^52, 2^53) for |x| < 2^51, where the FP64 add
  // rounds to an integer (nearest even) and the integer is the low 52 bits.
  const unsigned long long xb =
      static_cast<unsigned long long>(__double_as_longlong(x));
  if (((xb >> 52) & 0x7ffu) >= 1074u) return __double2ll_rn(x);
  const double y = x + 6755399441055744.0;
  return __double_as_longlong(y) - 0x4338000000000000LL;
#elif EXP_INT_RNE
  const unsigned long long bits =
      static_cast<unsigned long long>(__double_as_longlong(x));
  int shift = 1075 - static_cast<int>((bits >> 52) & 0x7ffu);
  if (shift <= 0) return __double2ll_rn(x);
  shift = shift < 63 ? shift : 63;
  const unsigned long long mantissa =
      (bits & 0x000fffffffffffffull) | 0x0010000000000000ull;
  const unsigned long long lsb = (mantissa >> shift) & 1ull;
  const unsigned long long magnitude =
      (mantissa + ((1ull << (shift - 1)) - 1ull) + lsb) >> shift;
  const long long sign = static_cast<long long>(bits) >> 63;
  return (static_cast<long long>(magnitude) ^ sign) - sign;
#else
  return __double2ll_rn(x);
#endif
}

// Byte offset of (row, column) inside one 64x32 staged digit plane.  The
// 4-byte word index is xored by 4 on alternate 4-row groups so that both the
// MMA-fragment writes (8 rows x 2 words) and the row-major reads (4 rows x 8
// words, or 16-byte vectors) touch 32 distinct banks.
__device__ __forceinline__ int stage_offset(int row, int column) {
  return row * 32 + (((column >> 2) ^ (((row >> 2) & 1) << 2)) << 2) +
         (column & 3);
}
}  // namespace int8dfk_exp

#ifndef EXP_SMEM_CALL
#define EXP_SMEM_CALL 0
#endif
#ifndef EXP_SKIP_DEAD
#define EXP_SKIP_DEAD 0
#endif
#ifndef EXP_ZSTATS
#define EXP_ZSTATS 0
#endif
#ifndef EXP_STORE_CS
#define EXP_STORE_CS 0
#endif
namespace int8dfk_exp {
#if EXP_ZSTATS
__device__ unsigned long long g_zstats[16];
#endif
// Staged-epilogue global stores; EXP_STORE_CS marks them evict-first (.cs).
__device__ __forceinline__ void st16(int8_t* p, int4 v) {
#if EXP_STORE_CS
  __stcs(reinterpret_cast<int4*>(p), v);
#else
  *reinterpret_cast<int4*>(p) = v;
#endif
}
__device__ __forceinline__ void st8(int8_t* p, uint2 v) {
#if EXP_STORE_CS
  __stcs(reinterpret_cast<uint2*>(p), v);
#else
  *reinterpret_cast<uint2*>(p) = v;
#endif
}
__device__ __forceinline__ void st4(int8_t* p, uint32_t v) {
#if EXP_STORE_CS
  __stcs(reinterpret_cast<unsigned int*>(p), v);
#else
  *reinterpret_cast<uint32_t*>(p) = v;
#endif
}
}  // namespace int8dfk_exp

#ifndef EXP_IDX_HOIST
#define EXP_IDX_HOIST 0
#endif
#ifndef EXP_LDSM
#define EXP_LDSM 0
#endif
#ifndef EXP_LDSM_PREFETCH
#define EXP_LDSM_PREFETCH 0
#endif
#ifndef EXP_LDSM_MINB3
#define EXP_LDSM_MINB3 0
#endif
#ifndef EXP_LDSM_SCHED
#define EXP_LDSM_SCHED 0
#endif
#ifndef EXP_LDSM_BORDER
#define EXP_LDSM_BORDER 0
#endif
#ifndef EXP_LDSM_AFAST
#define EXP_LDSM_AFAST 0
#endif
#ifndef EXP_EPI_ILP
#define EXP_EPI_ILP 0
#endif
#ifndef EXP_INT_I2F
#define EXP_INT_I2F 0
#endif
namespace int8dfk_exp {
// int64 -> double with round-to-nearest-even, bit-identical to I2F.F64.S64.
// With EXP_INT_I2F the IEEE-754 word is assembled on the integer pipes
// (the FP64 unit issues 2 per clock on SM120 and the epilogue already loads
// it with the two DMULs and the final conversion).  Exact below 2^53; above
// it the eleven dropped bits are rounded to nearest even like the hardware.
__device__ __forceinline__ double ll2d(long long v) {
#if EXP_INT_I2F
  if (v == 0) return 0.0;
  const unsigned long long sign =
      static_cast<unsigned long long>(v) & 0x8000000000000000ull;
  const unsigned long long mag = static_cast<unsigned long long>(v < 0 ? -v : v);
  const int lz = __clzll(static_cast<long long>(mag));
  const unsigned long long shifted = mag << lz;          // leading one at bit 63
  const unsigned long long dropped = shifted & 0x7ffull;
  const unsigned long long lsb = (shifted >> 11) & 1ull;
  const unsigned long long rounded = (shifted >> 11) + (dropped + lsb > 0x400ull ? 1ull : 0ull);
  const unsigned long long bits = sign |
      ((static_cast<unsigned long long>(1086 - lz) << 52) + rounded - (1ull << 52));
  return __longlong_as_double(static_cast<long long>(bits));
#else
  return static_cast<double>(v);
#endif
}
}  // namespace int8dfk_exp
#ifndef EXP_PAIR_STORE
#define EXP_PAIR_STORE 0
#endif
#ifndef EXP_PADDING_ONLY
#define EXP_PADDING_ONLY 0
#endif

#ifndef EXP_BIAS_SPLIT
#define EXP_BIAS_SPLIT 0
#endif
#ifndef EXP_SMART_PADDING
#define EXP_SMART_PADDING 0
#endif

namespace int8dfk_exp {
// The recurrence q <- (q - signed_byte(q))/256 is equivalent to
// byte_d(q + 0x80*(1+256+...+256^(d-1))). Unsigned arithmetic makes
// wrapping defined; each selected byte equals the original signed digit.
template<int D>
__device__ __forceinline__ uint8_t independent_digit(long long q) {
  constexpr uint32_t bias=static_cast<uint32_t>(0x80808080ULL >> ((4-D)*8));
  if constexpr(D<4)
    return static_cast<uint8_t>((static_cast<uint32_t>(q)+bias)>>(8*D));
  else
    return static_cast<uint8_t>((static_cast<uint64_t>(q)+bias)>>32);
}

__device__ __forceinline__ void single5(int8_t* codes, int64_t plane,
                                      int64_t offset, long long q) {
#if EXP_BIAS_SPLIT
  codes[0 * plane + offset]=static_cast<int8_t>(independent_digit<0>(q));
  codes[1 * plane + offset]=static_cast<int8_t>(independent_digit<1>(q));
  codes[2 * plane + offset]=static_cast<int8_t>(independent_digit<2>(q));
  codes[3 * plane + offset]=static_cast<int8_t>(independent_digit<3>(q));
  codes[4 * plane + offset]=static_cast<int8_t>(independent_digit<4>(q));
#else
#pragma unroll
  for (int d = 0; d < 5; ++d) {
    const int v = static_cast<int>(((q + 128) & 255) - 128);
    codes[d * plane + offset] = static_cast<int8_t>(v);
    q = (q - v) >> 8;
  }
#endif
}

// Keep the original signed-base-256 recurrence and rounding. Only combine
// stores when both independently valid outputs have adjacent, aligned bytes.
__device__ __forceinline__ void pair5(int8_t* codes, int64_t plane,
                                    int64_t a, long long qa,
                                    int64_t b, long long qb) {
  const bool paired = b == a + 1 && (a & 1) == 0 && (plane & 1) == 0;
#if EXP_BIAS_SPLIT
  {
    const uint8_t va=independent_digit<0>(qa);
    const uint8_t vb=independent_digit<0>(qb);
    if(paired)
      *reinterpret_cast<uint16_t*>(codes+0*plane+a)=static_cast<uint16_t>(va)|(static_cast<uint16_t>(vb)<<8);
    else { codes[0*plane+a]=static_cast<int8_t>(va); codes[0*plane+b]=static_cast<int8_t>(vb); }
  }
  {
    const uint8_t va=independent_digit<1>(qa);
    const uint8_t vb=independent_digit<1>(qb);
    if(paired)
      *reinterpret_cast<uint16_t*>(codes+1*plane+a)=static_cast<uint16_t>(va)|(static_cast<uint16_t>(vb)<<8);
    else { codes[1*plane+a]=static_cast<int8_t>(va); codes[1*plane+b]=static_cast<int8_t>(vb); }
  }
  {
    const uint8_t va=independent_digit<2>(qa);
    const uint8_t vb=independent_digit<2>(qb);
    if(paired)
      *reinterpret_cast<uint16_t*>(codes+2*plane+a)=static_cast<uint16_t>(va)|(static_cast<uint16_t>(vb)<<8);
    else { codes[2*plane+a]=static_cast<int8_t>(va); codes[2*plane+b]=static_cast<int8_t>(vb); }
  }
  {
    const uint8_t va=independent_digit<3>(qa);
    const uint8_t vb=independent_digit<3>(qb);
    if(paired)
      *reinterpret_cast<uint16_t*>(codes+3*plane+a)=static_cast<uint16_t>(va)|(static_cast<uint16_t>(vb)<<8);
    else { codes[3*plane+a]=static_cast<int8_t>(va); codes[3*plane+b]=static_cast<int8_t>(vb); }
  }
  {
    const uint8_t va=independent_digit<4>(qa);
    const uint8_t vb=independent_digit<4>(qb);
    if(paired)
      *reinterpret_cast<uint16_t*>(codes+4*plane+a)=static_cast<uint16_t>(va)|(static_cast<uint16_t>(vb)<<8);
    else { codes[4*plane+a]=static_cast<int8_t>(va); codes[4*plane+b]=static_cast<int8_t>(vb); }
  }
#else
#pragma unroll
  for (int d = 0; d < 5; ++d) {
    const int va = static_cast<int>(((qa + 128) & 255) - 128);
    const int vb = static_cast<int>(((qb + 128) & 255) - 128);
    if (paired) {
      const uint16_t word = static_cast<uint8_t>(va) |
                           (static_cast<uint16_t>(static_cast<uint8_t>(vb)) << 8);
      *reinterpret_cast<uint16_t*>(codes + d * plane + a) = word;
    } else {
      codes[d * plane + a] = static_cast<int8_t>(va);
      codes[d * plane + b] = static_cast<int8_t>(vb);
    }
    qa = (qa - va) >> 8;
    qb = (qb - vb) >> 8;
  }
#endif
}

// Zero every invalid byte on every invocation: no dependence on allocator
// reuse or a preceding shape, and no setup caching of data-dependent values.
__global__ void clear_g1_padding(int8_t* codes, int kind, int extent, int naop,
                                int nocc, int output_kp, int segments, int first_mu) {
  const int padded = (nocc + 3) & ~3;
  const int64_t plane = static_cast<int64_t>(naop) * output_kp;
  for (int mu = (EXP_SMART_PADDING ? first_mu : 0) + blockIdx.x; mu < naop; mu += gridDim.x) {
    const int limit = kind == 0 ? (mu < extent ? segments : 0)
        : (mu < extent ? (extent - mu + naop - 1) / naop : 0);
    const int live_end = limit * padded;
    const int64_t row = static_cast<int64_t>(mu) * output_kp;
#if EXP_SMART_PADDING
    if ((live_end & 15) == 0 && (output_kp & 15) == 0) {
      for (int p=live_end/16+threadIdx.x;p<output_kp/16;p+=blockDim.x) {
#pragma unroll
        for(int d=0;d<5;++d)
          reinterpret_cast<int4*>(codes+d*plane+row)[p]=make_int4(0,0,0,0);
      }
    } else
#endif
    for (int p = live_end + threadIdx.x; p < output_kp; p += blockDim.x) {
#pragma unroll
      for (int d = 0; d < 5; ++d) codes[d * plane + row + p] = 0;
    }
    if (padded != nocc) {
      for (int s = threadIdx.x; s < limit; s += blockDim.x) {
        for (int c = nocc; c < padded; ++c) {
#pragma unroll
          for (int d = 0; d < 5; ++d)
            codes[d * plane + row + s * padded + c] = 0;
        }
      }
    }
  }
}

inline cudaError_t clear(int8_t* codes, int kind, int extent, int naop,
                         int nocc, int output_kp, int segments,
                         cudaStream_t stream) {
#if EXP_PADDING_ONLY
  const int padded = (nocc + 3) & ~3;
  const int max_segments = kind == 0 ? segments : (extent + naop - 1) / naop;
  if (static_cast<int64_t>(max_segments) * padded > output_kp)
    return static_cast<cudaError_t>(-8);
  int first_mu=0;
#if EXP_SMART_PADDING
  if(kind==0 && padded==nocc && static_cast<int64_t>(segments)*padded==output_kp)
    first_mu=extent;
  if(first_mu==naop)return cudaSuccess;
#endif
  const int rows=naop-first_mu;
  clear_g1_padding<<<rows < 65535 ? rows : 65535, 256, 0, stream>>>(
      codes, kind, extent, naop, nocc, output_kp, segments, first_mu);
  return cudaGetLastError();
#else
  return cudaMemsetAsync(codes, 0, static_cast<size_t>(5LL * naop * output_kp), stream);
#endif
}

// ---- r49: minimal padding clear (TRIDIR layout: element (mu, s, c) at mu * output_kp + s * padded + c) ----
// Valid bytes: mu < nao, s < segments, c < nocc.  With liveness masks the consumer reads a 64 x 64 cell of a
// plane only when one of its valid bytes is non-zero, so only the invalid bytes of cells that contain a valid
// byte are zeroed: rows [nao, row_end) x [0, col_end), columns [live_end, col_end) of rows < nao and the
// nocc..padded column padding.
struct R49Pad {
  int8_t* codes;
  long long plane;
  int nao, nocc, padded, output_kp, segments, row_end, col_end, blocks;
};
inline R49Pad r49_make_pad(int8_t* codes, int nao, int naop, int nocc, int output_kp, int segments) {
  R49Pad p{};
  p.codes = codes;
  p.plane = static_cast<long long>(naop) * output_kp;
  p.nao = nao; p.nocc = nocc; p.padded = (nocc + 3) & ~3; p.output_kp = output_kp; p.segments = segments;
  const long long live_end = static_cast<long long>(segments) * p.padded;
  const long long row_end = (static_cast<long long>(nao) + 63) / 64 * 64;
  const long long col_end = (live_end + 63) / 64 * 64;
  p.row_end = static_cast<int>(row_end < naop ? row_end : naop);
  p.col_end = static_cast<int>(col_end < output_kp ? col_end : output_kp);
  const long long units = static_cast<long long>(p.row_end - nao) * (p.col_end / 16);
  const long long rows = (live_end < p.col_end || p.padded != nocc) ? nao : 0;
  const long long work = units > rows ? units : rows;
  const long long blocks = (work + 255) / 256;
  p.blocks = static_cast<int>(blocks < 4096 ? blocks : 4096);
  return p;
}
// One block of the padding part of a 256-thread kernel; `block` counts from 0 within p.blocks.
// Requires 16-byte alignment of codes, plane and output_kp (checked by the caller).
__device__ __forceinline__ void r49_pad_block(const R49Pad& p, unsigned block) {
  const long long first = static_cast<long long>(block) * blockDim.x + threadIdx.x;
  const long long step = static_cast<long long>(p.blocks) * blockDim.x;
  const int units = p.col_end >> 4;
  const long long total = static_cast<long long>(p.row_end - p.nao) * units;
  for (long long i = first; i < total; i += step) {
    const int row = static_cast<int>(i / units);
    const int unit = static_cast<int>(i - static_cast<long long>(row) * units);
    int8_t* const at = p.codes + static_cast<long long>(p.nao + row) * p.output_kp + 16LL * unit;
#pragma unroll
    for (int d = 0; d < 5; ++d) *reinterpret_cast<int4*>(at + d * p.plane) = make_int4(0, 0, 0, 0);
  }
  const int live_end = p.segments * p.padded;
  if (live_end < p.col_end || p.padded != p.nocc) {
    for (long long mu = first; mu < p.nao; mu += step) {
      int8_t* const row = p.codes + mu * p.output_kp;
      for (int q = live_end; q < p.col_end; ++q) {
#pragma unroll
        for (int d = 0; d < 5; ++d) row[d * p.plane + q] = 0;
      }
      if (p.padded != p.nocc) {
        for (int s = 0; s < p.segments; ++s)
          for (int c = p.nocc; c < p.padded; ++c) {
#pragma unroll
            for (int d = 0; d < 5; ++d) row[d * p.plane + s * p.padded + c] = 0;
          }
      }
    }
  }
}
// R49_POISON=1 (verification only): every invalid byte of the planes becomes 0x55 before the launch; the minimal
// clear then zeroes its region and K must not change.
__global__ void r49_poison_device(int8_t* codes, int nao, int naop, int nocc, int output_kp, int segments) {
  const int padded = (nocc + 3) & ~3;
  const long long plane = static_cast<long long>(naop) * output_kp;
  for (int mu = blockIdx.x; mu < naop; mu += gridDim.x) {
    const int limit = mu < nao ? segments : 0;
    int8_t* const row = codes + static_cast<long long>(mu) * output_kp;
    for (int q = limit * padded + threadIdx.x; q < output_kp; q += blockDim.x) {
#pragma unroll
      for (int d = 0; d < 5; ++d) row[d * plane + q] = 0x55;
    }
    if (padded != nocc)
      for (int s = threadIdx.x; s < limit; s += blockDim.x)
        for (int c = nocc; c < padded; ++c) {
#pragma unroll
          for (int d = 0; d < 5; ++d) row[d * plane + s * padded + c] = 0x55;
        }
  }
}
inline cudaError_t r49_poison(int8_t* codes, int nao, int naop, int nocc, int output_kp, int segments,
                              cudaStream_t stream) {
  r49_poison_device<<<naop < 65535 ? naop : 65535, 256, 0, stream>>>(codes, nao, naop, nocc, output_kp, segments);
  return cudaGetLastError();
}
}  // namespace int8dfk_exp
