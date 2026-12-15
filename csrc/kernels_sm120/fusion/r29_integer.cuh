// R29: exploit the proved G1 |R|<2^61 range, and screen integer coefficient32.
#pragma once
#include "r28_integer.cuh"
#ifdef __CUDACC__
#define R29_HD __host__ __device__ __forceinline__
#define R29_COLD __host__ __device__ __noinline__
#else
#define R29_HD inline
#define R29_COLD inline
#endif
namespace r29 {
using U=unsigned long long;
using U32=unsigned;
using Scale=r28::Scale;
struct Scale32 {U raw;U32 m;int e;unsigned flags;};
R29_COLD long long cold_exact(long long value,U row,U col) {
  return r28::exact(value,r28::scale(row),r28::scale(col));
}
R29_COLD long long cold_guarded(long long value,U row,U col) {
  return r28::guarded(value,r28::scale(row),r28::scale(col));
}

R29_HD Scale scale_bound(U raw) {
  Scale result=r28::scale(raw);
  if((result.flags&1)&&result.e>=-1021&&result.e<=959)result.flags|=8;
  return result;
}
// G1's accepted kp<=16384 and raw INT8 fold imply |R|<=1.162e18<2^61.
// That bounds ph<2^61 and B=(ph>>50)+4<=2051. With g>=13, half>B+2.
// The normal-intermediate test is row-invariant and prepared once per scale.
R29_HD long long bounded(long long value,const Scale& row,const Scale& col) {
  if((row.flags&col.flags&2)&&(!value||((row.flags|col.flags)&4)))return 0;
  const int g=-3-row.e-col.e;
  if((row.flags&8)&&(col.flags&1)&&g>=13&&g<=62) {
    const U u=value<0?0ULL-static_cast<U>(value):static_cast<U>(value);
    const U ph=r27::high(u,r27::high(row.m11,col.m11));
    const U half=1ULL<<g,W=ph&((2ULL<<g)-1),pad=(ph>>50)+6;
    // One unsigned interval test: underflow selects the lower safe interval.
    if(W-half+pad>2*pad) {
      const U q=((ph>>g)+1)>>1;
      return static_cast<long long>(value<0?0ULL-q:q);
    }
    return cold_exact(value,row.raw,col.raw);
  }
  return cold_guarded(value,row.raw,col.raw);
}

R29_HD Scale32 scale32(U raw) {
  const Scale full=r28::scale(raw);
  U m=full.m11>>32;
  const U32 rem=static_cast<U32>(full.m11);
  m+=rem>0x80000000U||(rem==0x80000000U&&(m&1));
  int e=full.e;
  if(m==(1ULL<<32)){m>>=1;++e;}
  const unsigned safe=((full.flags&1)&&full.e>=-1021&&full.e<=959)?8U:0U;
  return {raw,static_cast<U32>(m),e,full.flags|safe};
}
R29_HD U high32_product(U u,U32 m) {
#ifdef __CUDA_ARCH__
  const U32 low_hi=__umulhi(static_cast<U32>(u),m);
#else
  const U32 low_hi=static_cast<U32>((static_cast<U>(static_cast<U32>(u))*m)>>32);
#endif
  return static_cast<U>(static_cast<U32>(u>>32))*m+low_hi;
}
R29_HD U32 rounded_coefficient(U product,bool nearest) {
  U32 hi=static_cast<U32>(product>>32),lo=static_cast<U32>(product);
  if(nearest)hi+=lo>0x80000000U||(lo==0x80000000U&&(hi&1));
  return hi;
}
// Approximate row/column mantissas with 32 integer bits, round the product's
// 32-bit coefficient, then use two 32x32 products for the contraction scale.
// This is a numerical candidate, never labeled bit-exact or timing-only.
R29_HD long long m32(long long value,const Scale32& row,const Scale32& col,bool nearest=true) {
  const unsigned both=row.flags&col.flags;
  if((both&2)&&(!value||((row.flags|col.flags)&4)))return 0;
  const int E=62-row.e-col.e;
  if((row.flags&8)&&(col.flags&1)&&E>=66&&E<=127) {
    const U u=value<0?0ULL-static_cast<U>(value):static_cast<U>(value);
    const U32 M=rounded_coefficient(static_cast<U>(row.m)*col.m,nearest);
    const U ph=high32_product(u,M);
    const U q=((ph>>(E-65))+1)>>1;
    return static_cast<long long>(value<0?0ULL-q:q);
  }
  return r28::cold_requant(value,row.raw,col.raw);
}
// Preserve the original 53-bit scale mantissas, reduce only their composed
// coefficient to 32 bits. This has a smaller error budget than scale32.
R29_HD long long c32(long long value,const Scale& row,const Scale& col) {
  const unsigned both=row.flags&col.flags;
  if((both&2)&&(!value||((row.flags|col.flags)&4)))return 0;
  const int E=62-row.e-col.e;
  if((row.flags&8)&&(col.flags&1)&&E>=66&&E<=127) {
    const U u=value<0?0ULL-static_cast<U>(value):static_cast<U>(value);
    const U product=r27::high(row.m11,col.m11);
    U M=product>>32;
    const U32 lo=static_cast<U32>(product);
    M+=lo>0x80000000U||(lo==0x80000000U&&(M&1));
    // Rounding a coefficient just below 2^64 can produce 2^32 here.
    // Keep that carry: high32(u * 2^32) is u, not a wrapped zero.
    const U ph=M==(1ULL<<32)?u:high32_product(u,static_cast<U32>(M));
    const U q=((ph>>(E-65))+1)>>1;
    return static_cast<long long>(value<0?0ULL-q:q);
  }
  return r28::cold_requant(value,row.raw,col.raw);
}
} // namespace r29
#undef R29_HD
#undef R29_COLD
