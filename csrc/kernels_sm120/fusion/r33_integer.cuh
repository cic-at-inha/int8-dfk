#pragma once
#include "r31_integer.cuh"
#ifdef __CUDACC__
#define R33_HD __host__ __device__ __forceinline__
#define R33_COLD __host__ __device__ __noinline__
#else
#define R33_HD inline
#define R33_COLD inline
#endif
namespace r33 {
using U=r28::U;
using Scale=r28::Scale;
// The production contraction is |R|<2^61. A zero column is safe only
// when the first product cannot overflow; finite metadata alone is not enough.
R33_HD bool zero(long long value,const Scale& row,const Scale& col) {
  return (!value&&(row.flags&col.flags&2)) ||
    ((row.flags&4)&&(col.flags&2)) || ((row.flags&8)&&(col.flags&4));
}
R33_HD bool eligible(const Scale& row,const Scale& col,int g) {
  return (row.flags&8)&&(col.flags&1)&&g>=1&&g<=62;
}
R33_COLD long long ordered(long long value,U row_raw,U col_raw) {
  const auto row=r29::scale_bound(row_raw),col=r29::scale_bound(col_raw);
  if(zero(value,row,col))return 0;
  const int g=-3-row.e-col.e;
  if(eligible(row,col,g)) {
    const U u=value<0?0ULL-static_cast<U>(value):static_cast<U>(value);
    const auto v=r28::integer_normal(u);
    const auto product=r27::multiply_normal(r27::multiply_normal(v,{row.m11>>11,row.e}),{col.m11>>11,col.e});
    const U q=r28::round_normal(product);
    return static_cast<long long>(value<0?0ULL-q:q);
  }
  return r27::requant(value,row_raw,col_raw);
}
struct Probe {long long q;bool pending;};
R33_HD Probe probe(long long value,const Scale& row,const Scale& col) {
  if(zero(value,row,col))return {0,false};
  const int g=-3-row.e-col.e;
  if((row.flags&8)&&(col.flags&1)&&g>=1&&g<=31) {
    const U u=value<0?0ULL-static_cast<U>(value):static_cast<U>(value);
    const U h=r27::high(u,r27::high(row.m11,col.m11));
    const unsigned half=1U<<g,W=static_cast<unsigned>(h)&((2U<<g)-1U);
    const unsigned pad=static_cast<unsigned>(h>>51)+4U;
    if(pad<half&&W-half+pad>2U*pad-2U) {
      const U q=((h>>g)+1)>>1;
      return {static_cast<long long>(value<0?0ULL-q:q),false};
    }
  }
  return {0,true};
}
R33_HD long long exact(long long value,const Scale& row,const Scale& col) {
  const Probe p=probe(value,row,col);
  return p.pending?ordered(value,row.raw,col.raw):p.q;
}
// Pure zero-path ablation. This deliberately retains legacy half-up behavior.
R33_HD long long zero_fast(long long value,const Scale& row,const Scale& col) {
  return zero(value,row,col)?0:r31::fast3(value,row,col);
}
// Exact ties-to-even for the fixed-point product u*M / 2^(64+shift).
// shift=2..63. Keep all low product bits as sticky, including at exact ties.
R33_HD U rne_product(U u,U m,int shift) {
  const U h=r27::high(u,m),lo=u*m;
  const U q=h>>shift,rem=h&((1ULL<<shift)-1),half=1ULL<<(shift-1);
  return q+(rem>half||(rem==half&&(lo||(q&1))));
}
template<bool CheapCoefficient> R33_HD long long rne64(long long value,const Scale& row,const Scale& col) {
  if(zero(value,row,col))return 0;
  const int g=-3-row.e-col.e;
  if(eligible(row,col,g)) {
    const U u=value<0?0ULL-static_cast<U>(value):static_cast<U>(value);
    const U m=CheapCoefficient?r31::hi3(row.m11,col.m11):r27::high(row.m11,col.m11);
    const U q=rne_product(u,m,g+1);
    return static_cast<long long>(value<0?0ULL-q:q);
  }
  return ordered(value,row.raw,col.raw);
}
R33_HD U coefficient32(const Scale& row,const Scale& col) {
  const U h=r27::high(row.m11,col.m11),top=h>>32;
  const unsigned low=static_cast<unsigned>(h);
  // Preserve the 2^32 carry when rounding the composed coefficient.
  return top+(low>0x80000000U||(low==0x80000000U&&((row.m11*col.m11)||(top&1))));
}
R33_HD long long rne32(long long value,const Scale& row,const Scale& col) {
  if(zero(value,row,col))return 0;
  const int g=-3-row.e-col.e;
  if(eligible(row,col,g)) {
    const U u=value<0?0ULL-static_cast<U>(value):static_cast<U>(value),m=coefficient32(row,col);
    const U h=m==(1ULL<<32)?u:r29::high32_product(u,static_cast<unsigned>(m));
    const unsigned low=static_cast<unsigned>(u)*static_cast<unsigned>(m);
    const int shift=g+1;
    const U q=h>>shift,rem=h&((1ULL<<shift)-1),half=1ULL<<(shift-1);
    const U result=q+(rem>half||(rem==half&&(low||(q&1))));
    return static_cast<long long>(value<0?0ULL-result:result);
  }
  return ordered(value,row.raw,col.raw);
}
R33_HD long long signed_rne(long long value,const Scale& row,const Scale& col) {
  if(zero(value,row,col))return 0;
  const int g=-3-row.e-col.e;
  if(eligible(row,col,g)) {
    const U m=r27::high(row.m11,col.m11)>>1,lo=static_cast<U>(value)*m;
#ifdef __CUDA_ARCH__
    const long long h=__mul64hi(value,static_cast<long long>(m));
#else
    const long long h=static_cast<long long>((static_cast<__int128>(value)*m)>>64);
#endif
    const long long q=h>>g;
    const U rem=static_cast<U>(h)&((1ULL<<g)-1),half=1ULL<<(g-1);
    return q+(rem>half||(rem==half&&(lo||(q&1))));
  }
  return ordered(value,row.raw,col.raw);
}
struct Request {long long value;U row,col;int offset;};
template<int Capacity> struct Queue {unsigned count;Request requests[Capacity];};
#ifdef __CUDACC__
// All 32 lanes must call enqueue at every producer position, including
// invalid/padded outputs. Ballot and shuffle use a converged full warp.
template<int Capacity> __device__ __forceinline__ long long enqueue(
    Queue<Capacity>& queue,bool pending,long long q,long long value,U row,U col,int offset) {
  const unsigned mask=__ballot_sync(0xffffffffU,pending);
  if(mask) {
    const unsigned lane=threadIdx.x&31U,leader=__ffs(mask)-1;
    unsigned base=0;
    if(lane==leader)base=atomicAdd(&queue.count,static_cast<unsigned>(__popc(mask)));
    base=__shfl_sync(0xffffffffU,base,leader);
    if(pending) {
      const unsigned index=base+__popc(mask&((1U<<lane)-1));
      if(index<Capacity)queue.requests[index]={value,row,col,offset};
      else q=ordered(value,row,col); // Bounded storage, exact overflow path.
    }
  }
  return q;
}
__device__ __forceinline__ void store_one(unsigned char* stage,int offset,long long q) {
  const U biased=static_cast<U>(q)+0x8080808080ULL;
#pragma unroll
  for(int digit=0;digit<5;++digit)stage[offset+digit*2048]=static_cast<unsigned char>((biased>>(8*digit))^0x80U);
}
// Caller barriers order producer stores before corrections and corrections
// before copy-out. All requested offsets are unique.
template<int Capacity> __device__ __forceinline__ void drain(Queue<Capacity>& queue,unsigned char* stage) {
  const unsigned n=queue.count<Capacity?queue.count:Capacity;
  for(unsigned i=threadIdx.x;i<n;i+=128U) {
    const Request r=queue.requests[i];
    store_one(stage,r.offset,ordered(r.value,r.row,r.col));
  }
}
#endif
}
#undef R33_HD
#undef R33_COLD
