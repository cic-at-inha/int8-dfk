// R31: three-limb-product upper multiply with a certified interval.
#pragma once
#include "r30_integer.cuh"
#ifdef __CUDACC__
#define R31_HD __host__ __device__ __forceinline__
#else
#define R31_HD inline
#endif
namespace r31 {
using U=r28::U;
using Scale=r28::Scale;
R31_HD unsigned hi32(unsigned a,unsigned b) {
#ifdef __CUDA_ARCH__
  return __umulhi(a,b);
#else
  return static_cast<unsigned>((static_cast<U>(a)*b)>>32);
#endif
}
// For any unsigned a,b, 0 <= high64(a*b)-hi3(a,b) <= 2.
// The omitted carry is floor((lo(ah*bl)+lo(al*bh)+hi(al*bl))/2^32).
// All remaining additions fit: this is a lower bound on high64(a*b).
R31_HD U hi3(U a,U b) {
  const unsigned ah=static_cast<unsigned>(a>>32),al=static_cast<unsigned>(a);
  const unsigned bh=static_cast<unsigned>(b>>32),bl=static_cast<unsigned>(b);
  return static_cast<U>(ah)*bh+hi32(al,bh)+hi32(ah,bl);
}
// Production contract: |value| < 2^61, positive-normal eligible scales.
// If M=hi3(mr,mc) and ph=hi3(u,M), exact real T is in [ph,ph+4):
// each hi3 loses <3 units including the fractional part, u/2^64 < 1/8.
// Three original normal binary64 rounding steps add less than T*2^-51.
// B=(ph>>51)+2 encloses this error; pad=B+4 encloses both errors.
R31_HD long long exact3(long long value,const Scale& row,const Scale& col) {
  const int g=-3-row.e-col.e;
  if((row.flags&8)&&(col.flags&1)&&g>=1&&g<=31) {
    const U u=value<0?0ULL-static_cast<U>(value):static_cast<U>(value);
    const U ph=hi3(u,hi3(row.m11,col.m11));
    const unsigned half=1U<<g,W=static_cast<unsigned>(ph)&((2U<<g)-1U);
    const unsigned pad=static_cast<unsigned>(ph>>51)+6U;
    // Strictly avoid both endpoints of the symmetric error interval.
    if(pad<half&&W-half+pad>2U*pad) {
      const U q=((ph>>g)+1)>>1;
      return static_cast<long long>(value<0?0ULL-q:q);
    }
    return r29::cold_exact(value,row.raw,col.raw);
  }
  return r30::cold_wide(value,row.raw,col.raw);
}
R31_HD long long fast3(long long value,const Scale& row,const Scale& col) {
  const int g=-3-row.e-col.e;
  if((row.flags&8)&&(col.flags&1)&&g>=1&&g<=62) {
    const U u=value<0?0ULL-static_cast<U>(value):static_cast<U>(value);
    const U ph=hi3(u,hi3(row.m11,col.m11));
    const U q=((ph>>g)+1)>>1;
    return static_cast<long long>(value<0?0ULL-q:q);
  }
  return r28::cold_requant(value,row.raw,col.raw);
}
}
#undef R31_HD
