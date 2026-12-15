// Exact interval guards for the smaller exponents seen in real molecules.
#pragma once
#include "r29_integer.cuh"
#ifdef __CUDACC__
#define R30_HD __host__ __device__ __forceinline__
#define R30_COLD __host__ __device__ __noinline__
#else
#define R30_HD inline
#define R30_COLD inline
#endif
namespace r30 {
using U=r29::U;
using Scale=r29::Scale;
// Same u<2^61 production bound. Use the actual error pad for every g>=1,
// rather than excluding g<13 using the worst possible pad.
R30_HD long long wide(long long value,const Scale& row,const Scale& col) {
  if((row.flags&col.flags&2)&&(!value||((row.flags|col.flags)&4)))return 0;
  const int g=-3-row.e-col.e;
  if((row.flags&8)&&(col.flags&1)&&g>=1&&g<=62) {
    const U u=value<0?0ULL-static_cast<U>(value):static_cast<U>(value);
    const U ph=r27::high(u,r27::high(row.m11,col.m11));
    const U half=1ULL<<g,W=ph&((2ULL<<g)-1),pad=(ph>>50)+6;
    // Original R28 guard: W+pad<half || W>half+pad-2.
    if(pad<half&&W-half+pad>2*pad-2) {
      const U q=((ph>>g)+1)>>1;
      return static_cast<long long>(value<0?0ULL-q:q);
    }
    return r29::cold_exact(value,row.raw,col.raw);
  }
  return r29::cold_guarded(value,row.raw,col.raw);
}
R30_COLD long long cold_wide(long long value,U row,U col) {
  return wide(value,r29::scale_bound(row),r29::scale_bound(col));
}
// For g<=31 only the low 32 ph bits determine distance to a half-integer.
// The period mask at g=31 intentionally wraps to UINT32_MAX.
R30_HD long long narrow(long long value,const Scale& row,const Scale& col) {
  if((row.flags&col.flags&2)&&(!value||((row.flags|col.flags)&4)))return 0;
  const int g=-3-row.e-col.e;
  if((row.flags&8)&&(col.flags&1)&&g>=1&&g<=31) {
    const U u=value<0?0ULL-static_cast<U>(value):static_cast<U>(value);
    const U ph=r27::high(u,r27::high(row.m11,col.m11));
    const unsigned half=1U<<g,W=static_cast<unsigned>(ph)&((2U<<g)-1U);
    // Exact real T is in [ph,ph+2). The three normal binary64
    // roundings give |T_ref-T| < T*2^-51 < (ph+2)*2^-51.
    // Therefore B=(ph>>51)+2 bounds that error, including the carry
    // when (ph mod 2^51)+2 crosses 2^51. The interval pad is B+2.
    const unsigned pad=static_cast<unsigned>(ph>>51)+4U;
    if(pad<half&&W-half+pad>2U*pad-2U) {
      const U q=((ph>>g)+1)>>1;
      return static_cast<long long>(value<0?0ULL-q:q);
    }
    return r29::cold_exact(value,row.raw,col.raw);
  }
  return cold_wide(value,row.raw,col.raw);
}
} // namespace r30
#undef R30_HD
#undef R30_COLD
