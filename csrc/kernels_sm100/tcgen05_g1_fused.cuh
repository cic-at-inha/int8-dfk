#ifndef TCGEN05_G1_FUSED_CUH_
#define TCGEN05_G1_FUSED_CUH_


#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <stdexcept>

#include <cutlass/arch/barrier.h>
#include <cutlass/cluster_launch.hpp>

#include <cute/tensor.hpp>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/numeric/integral_constant.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

using namespace cute;

#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)


#ifndef G1_KDIG
#define G1_KDIG 4
#endif
#ifndef G1_CUT
#define G1_CUT 3
#endif
#ifndef G1_MASTER64
#define G1_MASTER64 0
#endif
#ifndef G1_NSL
#define G1_NSL 3
#endif


#ifndef G1_SKIP_B0
#define G1_SKIP_B0 0
#endif
static constexpr int K_DIG = G1_KDIG;
static constexpr int CUT   = G1_CUT;
static constexpr int N_T   = CUT + 1;
static constexpr int SKIP_B0 = G1_SKIP_B0;
static constexpr unsigned AMASK_ALL = (1u << K_DIG) - 1u;
static constexpr unsigned AMASK_USE =
    SKIP_B0 ? (AMASK_ALL & ~(1u << CUT)) : AMASK_ALL;
static constexpr int TMEM_COL_STRIDE = (N_T <= 4) ? 128 : 80;


#ifndef G1_TMEM_COLS
#define G1_TMEM_COLS TmemAllocator::Sm100TmemCapacityColumns
#endif


#ifndef G1_WS3_MINBLK
#define G1_WS3_MINBLK 1
#endif
#ifndef G1_WS3_GRID_OCC
#define G1_WS3_GRID_OCC 1
#endif


__device__ __forceinline__ void g1_cp_async16(void* smem_dst, const void* gmem_src) {
  unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem_src));
}
#if defined(G1_OCC_PROBE)


#define G1_OCC_NSM 256
__device__ int g1_occ_live[G1_OCC_NSM];
__device__ int g1_occ_max[G1_OCC_NSM];
__device__ __forceinline__ unsigned g1_smid() {
  unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s & (G1_OCC_NSM - 1);
}
extern "C" __attribute__((visibility("default")))
int g1_occ_read(int* out_max, int n) {
  if (n > G1_OCC_NSM) n = G1_OCC_NSM;
  return cudaMemcpyFromSymbol(out_max, g1_occ_max, n * sizeof(int)) == cudaSuccess ? 0 : -1;
}
extern "C" __attribute__((visibility("default")))
int g1_occ_reset() {
  static const int zeros[G1_OCC_NSM] = {};
  if (cudaMemcpyToSymbol(g1_occ_live, zeros, sizeof(zeros)) != cudaSuccess) return -1;
  return cudaMemcpyToSymbol(g1_occ_max, zeros, sizeof(zeros)) == cudaSuccess ? 0 : -2;
}
#endif
#if G1_MASTER64
using MasterT = double;
using ScaleT  = double;
#else
using MasterT = float;
using ScaleT  = float;
#endif

template <class TypeAB, class ASmemLayout, class BSmemLayout, int NST = 2>
struct G1Shared
{
  alignas(128) cute::ArrayEngine<TypeAB, NST * cute::cosize_v<ASmemLayout>> A;
  alignas(128) cute::ArrayEngine<TypeAB, K_DIG * cute::cosize_v<BSmemLayout>> B;
  alignas(16) cute::uint64_t mma_barrier[2];
  alignas(16) cute::uint64_t tma_barrier[2];
  alignas(16) cute::uint32_t tmem_base_ptr;

  CUTE_DEVICE constexpr auto tensor_sA(int st)
  { return make_tensor(make_smem_ptr(A.begin() + st * cute::cosize_v<ASmemLayout>), ASmemLayout{}); }
  CUTE_DEVICE constexpr auto tensor_sB(int p)
  { return make_tensor(make_smem_ptr(B.begin() + p * cute::cosize_v<BSmemLayout>), BSmemLayout{}); }
};


struct ScatterOut {
  void* Mflat;
  int n_i_real, nao, naux, nocc;
};


static constexpr int N_G2SL = G1_NSL;
struct CodesOut {
  int8_t* codes;
  ScaleT const* base;
  int64_t plane;          // naop * Kp128
  int Kp128, nocc, nao, n_i_real;
  int direct;
  int nao_real = 0;

};


// nao_real=nao). μ-major(-DG1_MU_MAJOR, per-μ ELL): ig = μ·naux_pad + l


#if defined(G1_MU_MAJOR)
#define G1_EPI_ROWMAP(codes, ig, mu, l, ok)                                    \
  int mu = (ig) / (codes).nao;                                                 \
  int l = (ig) - mu * (codes).nao;                                             \
  bool ok = !((codes).nao_real > 0 && l >= (codes).nao_real)
#else
#define G1_EPI_ROWMAP(codes, ig, mu, l, ok)                                    \
  int l = (ig) / (codes).nao;                                                  \
  int mu = (ig) - l * (codes).nao;                                             \
  bool ok = !((codes).nao_real > 0 && mu >= (codes).nao_real)
#endif


template <class TDrM, class TDcM>
CUTE_DEVICE void codes_epi_staged(TDrM const& tDrM, TDcM const& tDgcM,
                                  ScaleT const* __restrict__ sa,
                                  ScaleT const* __restrict__ sb,
                                  CodesOut const& codes, int row0, int col0, int jwidth,
                                  int8_t* __restrict__ stg,
                                  int64_t* __restrict__ rowbase_s)
{
  constexpr int NJP_STG = 128;
  const int ncol = (codes.nocc + 3) & ~3;

  for (int r = threadIdx.x; r < 128; r += blockDim.x) rowbase_s[r] = -1;
  {
    int p0 = codes.nocc - col0;
    int p1 = ncol - col0;
    if (p0 < 0) p0 = 0;
    if (p1 > jwidth) p1 = jwidth;
    int pad = p1 - p0;
    if (pad > 0) {
      for (int e = threadIdx.x; e < 128 * N_G2SL * pad; e += blockDim.x) {
        int q = e / pad, b_ = e - q * pad;
        int r_ = q / N_G2SL, s_ = q - r_ * N_G2SL;
        stg[(int64_t)r_ * (N_G2SL * NJP_STG) + s_ * NJP_STG + p0 + b_] = 0;
      }
    }
  }
  __syncthreads();


  int last_ig = -1;
  bool row_ok = false;
  ScaleT sa_row = 0, invb = 0;
  int r_loc = 0;
  CUTE_UNROLL
  for (int i = 0; i < size(tDrM); ++i) {
    auto c = tDgcM(i);
    int ig = get<0>(c), jg = get<1>(c);
    if (ig != last_ig) {
      last_ig = ig;
      row_ok = (ig < codes.n_i_real);
      r_loc = ig - row0;
      if (row_ok) {
        G1_EPI_ROWMAP(codes, ig, mu, l, okr);
        if (!okr) {
          row_ok = false;
        } else {
          rowbase_s[r_loc] = (int64_t)mu * codes.Kp128 + (int64_t)l * ncol;
          sa_row = sa[ig];
          invb = ScaleT(1) / codes.base[mu];
        }
      }
    }
    if (row_ok && jg < codes.nocc) {
      MasterT m = tDrM(i) * sa_row * sb[jg];
      int8_t* p = stg + (int64_t)r_loc * (N_G2SL * NJP_STG) + (jg - col0);
#if G1_MASTER64
      long long qi = __double2ll_rn((double)m * (double)invb);   // N≤5: |qi|<2^40 exact
#else
      int qi = __float2int_rn(m * invb);                          // N≤3: |qi|<2^24
#endif
      CUTE_UNROLL
      for (int s = 0; s < N_G2SL; ++s) {
        int d = (int)(((qi + 128) & 255) - 128);
        p[s * NJP_STG] = (int8_t)d;
        qi = (qi - d) >> 8;
      }
    }
  }
  __syncthreads();


  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int n_warps = blockDim.x / 32;
  int jmax = ncol - col0;
  if (jmax > jwidth) jmax = jwidth;
  if (jmax <= 0) return;
  int jmax4 = jmax >> 2;
  for (int r = warp; r < 128; r += n_warps) {
    int64_t rb = rowbase_s[r];
    if (rb < 0) continue;
    int8_t const* src = stg + (int64_t)r * (N_G2SL * NJP_STG);
    CUTE_UNROLL
    for (int s = 0; s < N_G2SL; ++s) {
      uchar4* dst4 = reinterpret_cast<uchar4*>(codes.codes + s * codes.plane + rb + col0);
      const uchar4* src4 = reinterpret_cast<const uchar4*>(src + s * NJP_STG);
      for (int j = lane; j < jmax4; j += 32)
        dst4[j] = src4[j];
    }
  }
}


template <class TDrM, class TDcM>
CUTE_DEVICE void codes_epi_packed(TDrM const& tDrM, TDcM const& tDgcM,
                                  ScaleT const* __restrict__ sa,
                                  ScaleT const* __restrict__ sb,
                                  CodesOut const& codes)
{
  const int ncol = (codes.nocc + 3) & ~3;
  int last_ig = -1;
  bool row_ok = false;
  ScaleT sa_row = 0, invb = 0;
  int64_t row_off = 0, col_base = 0;
  static_assert(size(TDrM{}) % 4 == 0, "4x fragment expected");
  int wide_until = 0;
  CUTE_UNROLL
  for (int i0 = 0; i0 < size(tDrM); i0 += 4) {
#if defined(G1_EPI_WIDE)
    if (i0 < wide_until) continue;
#endif
    auto c0 = tDgcM(i0);
    int ig = get<0>(c0), jg0 = get<1>(c0);

    bool grp = ((jg0 & 3) == 0);
    CUTE_UNROLL
    for (int t = 1; t < 4; ++t) {
      auto ct = tDgcM(i0 + t);
      grp = grp && (get<0>(ct) == ig) && (get<1>(ct) == jg0 + t);
    }
    if (!grp) {


      CUTE_UNROLL
      for (int t = 0; t < 4; ++t) {
        auto ct = tDgcM(i0 + t);
        int igt = get<0>(ct), jgt = get<1>(ct);
        if (igt >= codes.n_i_real || jgt >= codes.nocc) continue;
        G1_EPI_ROWMAP(codes, igt, mu, l, okr);
        if (!okr) continue;
        MasterT m = tDrM(i0 + t) * sa[igt] * sb[jgt];
        ScaleT ib = ScaleT(1) / codes.base[mu];
#if G1_MASTER64
        long long qi = __double2ll_rn((double)m * (double)ib);
#else
        int qi = __float2int_rn(m * ib);
#endif
        int64_t off = (int64_t)mu * codes.Kp128 + (int64_t)l * ncol + jgt;
        CUTE_UNROLL
        for (int s = 0; s < N_G2SL; ++s) {
          int d = (int)(((qi + 128) & 255) - 128);
          codes.codes[s * codes.plane + off] = (int8_t)d;
          qi = (qi - d) >> 8;
        }
      }
      continue;
    }
    if (ig != last_ig) {
      last_ig = ig;
      row_ok = (ig < codes.n_i_real);
      if (row_ok) {
        G1_EPI_ROWMAP(codes, ig, mu, l, okr);
        if (!okr) {
          row_ok = false;
        } else {
          row_off = (int64_t)mu * codes.Kp128;
          col_base = (int64_t)l * ncol;
          sa_row = sa[ig];
          invb = ScaleT(1) / codes.base[mu];
        }
      }
    }
    if (!row_ok) continue;
#if defined(G1_EPI_WIDE)
    // ncol is padded to four, not sixteen.  For nocc such as 24, odd l rows
    // therefore start eight bytes off a 16-byte boundary even when jg0 is
    // 16-aligned.  Use the wide store only when its actual global address is
    // aligned; the uchar4 path below remains valid for every four-byte row.
    if (((row_off + col_base + jg0) & 15) == 0 &&
            (jg0 & 15) == 0 && jg0 + 15 < ncol &&
            i0 + 15 < size(tDrM)) {
      bool w16 = true;
      CUTE_UNROLL
      for (int t = 4; t < 16; ++t) {
        auto ct = tDgcM(i0 + t);
        w16 = w16 && (get<0>(ct) == ig) && (get<1>(ct) == jg0 + t);
      }
      if (w16) {
#if G1_MASTER64
        long long q16[16];
#else
        int q16[16];
#endif
        CUTE_UNROLL
        for (int t = 0; t < 16; ++t) {
          if (jg0 + t < codes.nocc) {
            MasterT m = tDrM(i0 + t) * sa_row * sb[jg0 + t];
#if G1_MASTER64
            q16[t] = __double2ll_rn((double)m * (double)invb);
#else
            q16[t] = __float2int_rn(m * invb);
#endif
          } else q16[t] = 0;
        }
        int64_t off16 = (row_off + col_base + jg0);
        CUTE_UNROLL
        for (int s = 0; s < N_G2SL; ++s) {
          unsigned char b[16];
          CUTE_UNROLL
          for (int t = 0; t < 16; ++t) {
            int d = (int)(((q16[t] + 128) & 255) - 128);
            b[t] = (unsigned char)(int8_t)d;
            q16[t] = (q16[t] - d) >> 8;
          }
#if defined(G1_EPI_NOSTORE)
          if (off16 == 0)
            *reinterpret_cast<uint4*>(codes.codes + s * codes.plane + off16) =
                *reinterpret_cast<const uint4*>(b);
#else
          *reinterpret_cast<uint4*>(codes.codes + s * codes.plane + off16) =
              *reinterpret_cast<const uint4*>(b);
#endif
        }
        wide_until = i0 + 16;
        continue;
      }
    }
#endif
    if (jg0 + 3 < ncol) {

#if G1_MASTER64
      long long q[4];
#else
      int q[4];
#endif
      CUTE_UNROLL
      for (int t = 0; t < 4; ++t) {
        int jg = jg0 + t;
        if (jg < codes.nocc) {
          MasterT m = tDrM(i0 + t) * sa_row * sb[jg];
#if G1_MASTER64
          q[t] = __double2ll_rn((double)m * (double)invb);
#else
          q[t] = __float2int_rn(m * invb);
#endif
        } else {
          q[t] = 0;
        }
      }
      int64_t off4 = (row_off + col_base + jg0) >> 2;
      CUTE_UNROLL
      for (int s = 0; s < N_G2SL; ++s) {
        uchar4 v;
        v.x = (unsigned char)(int8_t)(int)(((q[0] + 128) & 255) - 128);
        v.y = (unsigned char)(int8_t)(int)(((q[1] + 128) & 255) - 128);
        v.z = (unsigned char)(int8_t)(int)(((q[2] + 128) & 255) - 128);
        v.w = (unsigned char)(int8_t)(int)(((q[3] + 128) & 255) - 128);
#if defined(G1_EPI_NOSTORE)
        if (off4 == 0) reinterpret_cast<uchar4*>(codes.codes + s * codes.plane)[0] = v;
#elif defined(G1_EPI_CS)         /* M2: write-once-read-once → streaming(evict-first) 32b store */
        __stcs(reinterpret_cast<unsigned int*>(codes.codes + s * codes.plane) + off4,
               *reinterpret_cast<const unsigned int*>(&v));
#else
        reinterpret_cast<uchar4*>(codes.codes + s * codes.plane)[off4] = v;
#endif
        CUTE_UNROLL
        for (int t = 0; t < 4; ++t) {
          int d = (int)(((q[t] + 128) & 255) - 128);
          q[t] = (q[t] - d) >> 8;
        }
      }
    } else {

      CUTE_UNROLL
      for (int t = 0; t < 4; ++t) {
        auto ct = tDgcM(i0 + t);
        int igt = get<0>(ct), jgt = get<1>(ct);
        if (igt != ig || igt >= codes.n_i_real || jgt >= codes.nocc) continue;
        MasterT m = tDrM(i0 + t) * sa_row * sb[jgt];
#if G1_MASTER64
        long long qi = __double2ll_rn((double)m * (double)invb);
#else
        int qi = __float2int_rn(m * invb);
#endif
        int64_t off = row_off + col_base + jgt;
        CUTE_UNROLL
        for (int s = 0; s < N_G2SL; ++s) {
          int d = (int)(((qi + 128) & 255) - 128);
          codes.codes[s * codes.plane + off] = (int8_t)d;
          qi = (qi - d) >> 8;
        }
      }
    }
  }
}


struct GammaOut {
  double* gamma;            // nullptr = off
  const double* U;          // (nao, nocc) fp64
  double sign;              // +1(p) / −1(m)
};

template <class TDrM, class TDcM>
CUTE_DEVICE void gamma_epi_fragment(TDrM const& tDrM, TDcM const& tDgcM,
                                    ScaleT const* __restrict__ sa,
                                    ScaleT const* __restrict__ sb,
                                    CodesOut const& codes, GammaOut const& g)
{
  int last_ig = -1, cur_l = -1;
  bool row_ok = false;
  ScaleT sa_row = 0;
  const double* u_row = nullptr;
  double acc = 0.0;
  CUTE_UNROLL
  for (int i = 0; i < size(tDrM); ++i) {
    auto c = tDgcM(i);
    int ig = get<0>(c), jg = get<1>(c);
    if (ig != last_ig) {
      last_ig = ig;
      row_ok = (ig < codes.n_i_real);
      if (row_ok) {
        G1_EPI_ROWMAP(codes, ig, mu, l, okr);
        if (!okr) {
          row_ok = false;
        } else {
          if (l != cur_l) {
            if (cur_l >= 0) atomicAdd(&g.gamma[cur_l], g.sign * acc);
            cur_l = l; acc = 0.0;
          }
          sa_row = sa[ig];
          u_row = g.U + (int64_t)mu * codes.nocc;
        }
      }
    }
    if (row_ok && jg < codes.nocc) {
      MasterT m = tDrM(i) * sa_row * sb[jg];
      acc += (double)m * u_row[jg];
    }
  }
  if (cur_l >= 0) atomicAdd(&g.gamma[cur_l], g.sign * acc);
}

// Non-fusion epilogue dump diagnostic (G1_WS3_EPI_DUMP): raw int32 for diagonal t


template <class TDrAcc, class TDcM>
CUTE_DEVICE void diag_dump_store(TDrAcc const& tDrAcc, TDcM const& tDgcM,
                                 CodesOut const& codes, int t)
{
  int32_t* __restrict__ D = reinterpret_cast<int32_t*>(codes.codes);
  if (D == nullptr) return;
  const int ncol = (codes.nocc + 3) & ~3;
  int last_ig = -1;
  bool row_ok = false;
  int64_t row_off = 0, col_base = 0;
  CUTE_UNROLL
  for (int i = 0; i < size(tDrAcc); ++i) {
    auto c = tDgcM(i);
    int ig = get<0>(c), jg = get<1>(c);
    if (ig != last_ig) {
      last_ig = ig;
      row_ok = (ig < codes.n_i_real);
      if (row_ok) {
        G1_EPI_ROWMAP(codes, ig, mu, l, okr);
        if (!okr) {
          row_ok = false;
        } else {
          row_off = (int64_t)mu * codes.Kp128;
          col_base = (int64_t)l * ncol;
        }
      }
    }
    if (row_ok && jg < codes.nocc)
      D[(int64_t)t * codes.plane + row_off + col_base + jg] = tDrAcc(i);
  }
}


template <class TDrM, class TDcM>
CUTE_DEVICE void codes_epi_direct(TDrM const& tDrM, TDcM const& tDgcM,
                                  ScaleT const* __restrict__ sa,
                                  ScaleT const* __restrict__ sb,
                                  CodesOut const& codes)
{
  int alu_sink = 0;
  int last_ig = -1;
  bool row_ok = false;
  ScaleT sa_row = 0, invb = 0;
  int64_t row_off = 0, col_base = 0;
  const int ncol = (codes.nocc + 3) & ~3;
  CUTE_UNROLL
  for (int i = 0; i < size(tDrM); ++i) {
    auto c = tDgcM(i);
    int ig = get<0>(c), jg = get<1>(c);
    if (ig != last_ig) {
      last_ig = ig;
      row_ok = (ig < codes.n_i_real);
      if (row_ok) {
        G1_EPI_ROWMAP(codes, ig, mu, l, okr);
        if (!okr) {
          row_ok = false;
        } else {
          row_off = (int64_t)mu * codes.Kp128;
          col_base = (int64_t)l * ncol;
          sa_row = sa[ig];
          invb = ScaleT(1) / codes.base[mu];
        }
      }
    }
    if (row_ok && jg < codes.nocc) {
      MasterT m = tDrM(i) * sa_row * sb[jg];
#if defined(G1_EPI_DUMMY) && G1_EPI_DUMMY > 0

      {
        MasterT dacc = m;
        CUTE_UNROLL
        for (int dd = 0; dd < G1_EPI_DUMMY; ++dd)
          dacc = dacc * MasterT(1.0000001) + MasterT(0.5);
        alu_sink ^= (int)dacc;
      }
#endif
#if G1_MASTER64
      long long qi = __double2ll_rn((double)m * (double)invb);
#else
      int qi = __float2int_rn(m * invb);
#endif
      int64_t off = (codes.direct == 2)
                        ? (int64_t)ig * codes.Kp128 + jg
                        : row_off + col_base + jg;
      CUTE_UNROLL
      for (int s = 0; s < N_G2SL; ++s) {
        int d = (int)(((qi + 128) & 255) - 128);
        if (codes.direct == 3) {
          alu_sink ^= d;
        } else {
          codes.codes[s * codes.plane + off] = (int8_t)d;
        }
        qi = (qi - d) >> 8;
      }
    }
  }
  (void)0;
  if (codes.direct == 3 && threadIdx.x == 0) {
    codes.codes[blockIdx.x % 128] = (int8_t)alu_sink;
  }
#if defined(G1_EPI_DUMMY) && G1_EPI_DUMMY > 0

  if (alu_sink == 0x5ee7f00d && threadIdx.x >= 4096) {
    codes.codes[0] = (int8_t)alu_sink;
  }
#endif
}

template <int NST, class SharedStorage,
          class ATensor, class BTensor, class MTensor, class CoordTensor,
          class MmaTiler_MNK, class TiledMMA, class TmaAtomA, class TmaAtomB>
__global__ static void
g1_fused_device(ATensor mA_tma,          // (n_i, Kp, K_DIG) TMA coord tensor
                BTensor mB_tma,          // (NJP, Kp, K_DIG) TMA coord tensor
                MTensor mM,              // (n_i, NJP) fp32
                CoordTensor mcM,
                MmaTiler_MNK mma_tiler,
                TiledMMA tiled_mma,
                CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
                CUTE_GRID_CONSTANT TmaAtomB const tma_atom_B,
                ScaleT const* __restrict__ sa,
                ScaleT const* __restrict__ sb,
                ScaleT const* __restrict__ w,
                ScatterOut scatter,
                CodesOut codes)
{
  extern __shared__ char shared_memory[];
  SharedStorage& ss = *reinterpret_cast<SharedStorage*>(shared_memory);

  ThrMMA cta_mma = tiled_mma.get_slice(Int<0>{});

  auto bM = size<0>(mma_tiler);
  auto bN = size<1>(mma_tiler);
  auto bK = size<2>(mma_tiler);


  Tensor gA = local_tile(mA_tma, make_shape(bM, bK), make_coord(blockIdx.x, Int<0>{}, _)); // (bM,bK,K_DIG)
  Tensor gB = local_tile(mB_tma, make_shape(bN, bK), make_coord(Int<0>{}, Int<0>{}, _));   // (bN,bK,K_DIG)
  Tensor gM  = local_tile(mM,  select<0,1>(mma_tiler), make_coord(blockIdx.x, Int<0>{}));  // (bM,bN)
  Tensor gcM = local_tile(mcM, select<0,1>(mma_tiler), make_coord(blockIdx.x, Int<0>{}));

  Tensor tCgA = cta_mma.partition_A(gA);      // (MmaA, NumM, NumK, K_DIG)
  Tensor tCgB = cta_mma.partition_B(gB);      // (MmaB, NumN, NumK, K_DIG)
  Tensor tCgM  = cta_mma.partition_C(gM);
  Tensor tCgcM = cta_mma.partition_C(gcM);

  Tensor tCtAcc = cta_mma.make_fragment_C(tCgM);

  uint32_t elect_one_thr = cute::elect_one_sync();
  uint32_t elect_one_warp = (threadIdx.x / 32 == 0);

  using TmemAllocator = cute::TMEM::Allocator1Sm;
  TmemAllocator tmem_allocator{};
  if (elect_one_warp) {
    tmem_allocator.allocate(G1_TMEM_COLS, &ss.tmem_base_ptr);
  }
  __syncthreads();
  uint32_t tmem_base = ss.tmem_base_ptr;

  if (elect_one_warp && elect_one_thr) {
    cute::initialize_barrier(ss.mma_barrier[0], 1);
    cute::initialize_barrier(ss.mma_barrier[1], 1);
    cute::initialize_barrier(ss.tma_barrier[0], 1);
    cute::initialize_barrier(ss.tma_barrier[1], 1);
  }
  int mma_phase[2] = {0, 0}, tma_phase[2] = {0, 0};
  bool mma_pend[2] = {false, false};
  __syncthreads();


  {
    Tensor tCsB0 = ss.tensor_sB(0);
    auto [tBgB, tBsB0] = tma_partition(tma_atom_B, Int<0>{}, Layout<_1>{},
                                       group_modes<0,3>(tCsB0), group_modes<0,3>(tCgB));
    int tx_b = K_DIG * size(tBsB0) * int(sizeof(int8_t));
    if (elect_one_warp && elect_one_thr) {
      cute::set_barrier_transaction_bytes(ss.tma_barrier[0], tx_b);
      for (int p = 0; p < K_DIG; ++p) {
        Tensor tCsB_p = ss.tensor_sB(p);
        Tensor tBsB_p = make_tensor(tCsB_p.data(), layout(tBsB0));
        copy(tma_atom_B.with(ss.tma_barrier[0]), tBgB(_, p), tBsB_p);
      }
    }
    cute::wait_barrier(ss.tma_barrier[0], tma_phase[0]);
    tma_phase[0] ^= 1;
  }


  Tensor tCsA_st0 = ss.tensor_sA(0);
  auto [tAgA, tAsA0] = tma_partition(tma_atom_A, Int<0>{}, Layout<_1>{},
                                     group_modes<0,3>(tCsA_st0), group_modes<0,3>(tCgA));
  int tx_a = size(tAsA0) * int(sizeof(int8_t));

  auto issue_tma_a = [&](int s, int st) {
    if (elect_one_warp && elect_one_thr) {
      cute::set_barrier_transaction_bytes(ss.tma_barrier[st], tx_a);
      Tensor tAsA_st = make_tensor(ss.tensor_sA(st).data(), layout(tAsA0));
      copy(tma_atom_A.with(ss.tma_barrier[st]), tAgA(_, s), tAsA_st);
    }
  };

  issue_tma_a(0, 0);
  for (int s = 0; s < K_DIG; ++s) {
    int st = s % NST;
    cute::wait_barrier(ss.tma_barrier[st], tma_phase[st]);
    tma_phase[st] ^= 1;

    if (elect_one_warp) {
      Tensor tCrA_st = cta_mma.make_fragment_A(ss.tensor_sA(st));
      int n_u = (CUT - s + 1 < K_DIG) ? CUT - s + 1 : K_DIG;
#if defined(SKIP_MMA)
      n_u = 0;
#endif
      for (int u = 0; u < n_u; ++u) {
        int t = s + u;
        Tensor tCsB_u = ss.tensor_sB(u);
        Tensor tCrB = cta_mma.make_fragment_B(tCsB_u);
        tCtAcc.data() = tmem_base + t * TMEM_COL_STRIDE;
        tiled_mma.accumulate_ = (s == 0) ? UMMA::ScaleOut::Zero : UMMA::ScaleOut::One;
        for (int kb = 0; kb < size<2>(tCrA_st); ++kb) {
          gemm(tiled_mma, tCrA_st(_,_,kb), tCrB(_,_,kb), tCtAcc);
          tiled_mma.accumulate_ = UMMA::ScaleOut::One;
        }
      }
      cutlass::arch::umma_arrive(&ss.mma_barrier[st]);
    }
    mma_pend[st] = true;

    if (s + 1 < K_DIG) {
      int st2 = (s + 1) % NST;
      if (mma_pend[st2]) {
        cute::wait_barrier(ss.mma_barrier[st2], mma_phase[st2]);
        mma_phase[st2] ^= 1;
        mma_pend[st2] = false;
      }
      issue_tma_a(s + 1, st2);
    }
  }
  CUTE_UNROLL
  for (int st = 0; st < 2; ++st) {
    if (mma_pend[st]) {
      cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
      mma_phase[st] ^= 1;
      mma_pend[st] = false;
    }
  }

#if defined(SKIP_EPI)
  __syncthreads();
  if (elect_one_warp) {
    tmem_allocator.release_allocation_lock();
    tmem_allocator.free(tmem_base, G1_TMEM_COLS);
  }
  return;
#endif


  tCtAcc.data() = tmem_base;
  TiledCopy tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b4x{}, tCtAcc);
  ThrCopy   thr_t2r   = tiled_t2r.get_slice(threadIdx.x);

  Tensor tDgM  = thr_t2r.partition_D(tCgM);
  Tensor tDgcM = thr_t2r.partition_D(tCgcM);
  Tensor tDrAcc = make_tensor<int32_t>(shape(tDgM));
  Tensor tDrM   = make_tensor<MasterT>(shape(tDgM));

  CUTE_UNROLL
  for (int i = 0; i < size(tDrM); ++i) tDrM(i) = MasterT(0);

  for (int t = 0; t < N_T; ++t) {
    tCtAcc.data() = tmem_base + t * TMEM_COL_STRIDE;
    Tensor tDtAcc_t = thr_t2r.partition_S(tCtAcc);
    copy(tiled_t2r, tDtAcc_t, tDrAcc);
    MasterT wt = w[t];
    CUTE_UNROLL
    for (int i = 0; i < size(tDrM); ++i)
      tDrM(i) += wt * static_cast<MasterT>(tDrAcc(i));
  }

  if (codes.codes != nullptr) {

    int8_t* stg = reinterpret_cast<int8_t*>(ss.A.begin());
    int64_t* rowbase_s = reinterpret_cast<int64_t*>(stg + 128 * N_G2SL * 128);
    if (codes.direct == 4) {
      codes_epi_packed(tDrM, tDgcM, sa, sb, codes);
    } else if (codes.direct >= 1) {
      codes_epi_direct(tDrM, tDgcM, sa, sb, codes);
    } else {
      codes_epi_staged(tDrM, tDgcM, sa, sb, codes, (int)(blockIdx.x * 128),
                       0, (int)size<1>(mma_tiler), stg, rowbase_s);
    }
  } else if (scatter.Mflat == nullptr) {
    Tensor tDrMf = make_tensor<float>(shape(tDgM));
    CUTE_UNROLL
    for (int i = 0; i < size(tDrM); ++i) {
      auto c = tDgcM(i);
      tDrMf(i) = float(tDrM(i) * sa[get<0>(c)] * sb[get<1>(c)]);
    }
    copy(tDrMf, tDgM);
  } else {


    int64_t row_len = (int64_t)scatter.naux * scatter.nocc;
    int last_ig = -1;
    int64_t row_base = 0;
    ScaleT sa_row = 0;
    bool row_ok = false;
    CUTE_UNROLL
    for (int i = 0; i < size(tDrM); ++i) {
      auto c = tDgcM(i);
      int ig = get<0>(c), jg = get<1>(c);
      if (ig != last_ig) {
        last_ig = ig;
        row_ok = (ig < scatter.n_i_real);
        if (row_ok) {
          int l = ig / scatter.nao;
          int mu = ig - l * scatter.nao;
          row_base = (int64_t)mu * row_len + (int64_t)l * scatter.nocc;
          sa_row = sa[ig];
        }
      }
      if (row_ok && jg < scatter.nocc) {
        ((MasterT*)scatter.Mflat)[row_base + jg] = (MasterT)(tDrM(i) * sa_row * sb[jg]);
      }
    }
  }

  __syncthreads();
  if (elect_one_warp) {
    tmem_allocator.release_allocation_lock();
    tmem_allocator.free(tmem_base, G1_TMEM_COLS);
  }
}

// ╔══════════════════════════════════════════════════════════════════════════╗


// ╚══════════════════════════════════════════════════════════════════════════╝
template <class TypeAB, class ASmemLayout, class BSmemLayout, int NST = 2>
struct G1KcShared
{
  alignas(128) cute::ArrayEngine<TypeAB, NST * K_DIG * cute::cosize_v<ASmemLayout>> A;
  alignas(128) cute::ArrayEngine<TypeAB, NST * K_DIG * cute::cosize_v<BSmemLayout>> B;
  alignas(16) cute::uint64_t mma_barrier[NST];
  alignas(16) cute::uint64_t tma_barrier[NST];
  alignas(16) cute::uint64_t acc_full[2];
  alignas(16) cute::uint64_t acc_empty[2];
  alignas(4) unsigned char t_valid[2];
  alignas(16) cute::uint32_t tmem_base_ptr;

  CUTE_DEVICE constexpr auto tensor_sA(int st, int p)
  { return make_tensor(make_smem_ptr(A.begin() + (st * K_DIG + p) * cute::cosize_v<ASmemLayout>),
                       ASmemLayout{}); }
  CUTE_DEVICE constexpr auto tensor_sB(int st, int p)
  { return make_tensor(make_smem_ptr(B.begin() + (st * K_DIG + p) * cute::cosize_v<BSmemLayout>),
                       BSmemLayout{}); }
};

template <int NJP_MMA, int NST, int BKC, class SharedStorage,
          class ASmem3, class BSmem3,
          class ATensor, class BTensor, class MTensor, class CoordTensor,
          class TiledMMA, class TmaAtomA, class TmaAtomB,
          class SwAtomA = void, bool UNPACK = false>
__global__ static void
g1_kc_device(ATensor mA_tma,
             BTensor mB_tma,          // (NJP_TOT, Kp, K_DIG)
             MTensor mM,
             CoordTensor mcM,
             TiledMMA tiled_mma,
             CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
             CUTE_GRID_CONSTANT TmaAtomB const tma_atom_B,
             ScaleT const* __restrict__ sa,
             ScaleT const* __restrict__ sb,
             ScaleT const* __restrict__ w,
             ScatterOut scatter,
             CodesOut codes,
             int n_kc, int rbmajor, int n_jt,
             const int* __restrict__ kc_off, const int* __restrict__ kc_list,
             int n_mb,


             const int8_t* __restrict__ codes_coo,   // (K_DIG, naux, nnz) L=rb/n_mb plane
             const int16_t* __restrict__ coo_loc,    // (nnz,) row_local*BKC+col_local
             const int* __restrict__ tile_ptr,
             int64_t coo_nnz,
             int coo_naux)                            // plane stride = coo_naux*coo_nnz
{
  extern __shared__ char shared_memory[];
  SharedStorage& ss = *reinterpret_cast<SharedStorage*>(shared_memory);


  int rb = rbmajor ? blockIdx.x : (int)(blockIdx.x / (unsigned)n_jt);
  int jt = rbmajor ? blockIdx.y : (int)(blockIdx.x % (unsigned)n_jt);
  ThrMMA cta_mma = tiled_mma.get_slice(Int<0>{});


  Tensor gA = local_tile(mA_tma, make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}),
                         make_coord(rb, _, 0));                       // (128,BKC,K_DIG,nkc)


  auto coordB = [&] {
#if defined(G1_ELL_NOMB)
    if constexpr (cute::rank_v<BTensor> == 4) return make_coord(jt, _, 0, 0);
#elif defined(G1_MU_MAJOR)
    if constexpr (cute::rank_v<BTensor> == 4)
      return make_coord(jt, _, 0, rb / ((int)(gridDim.x / (unsigned)n_jt) / n_mb));
#else
    if constexpr (cute::rank_v<BTensor> == 4) return make_coord(jt, _, 0, rb % n_mb);
#endif
    else return make_coord(jt, _, 0);
  }();
  Tensor gB = local_tile(mB_tma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}),
                         coordB);                                     // (NJP,BKC,K_DIG,nkc)
  Tensor gM  = local_tile(mM,  make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
  Tensor gcM = local_tile(mcM, make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(rb, jt));

  Tensor tCgA = cta_mma.partition_A(gA);       // (MmaA, nM, nK, K_DIG, nkc)
  Tensor tCgB = cta_mma.partition_B(gB);
  Tensor tCgM  = cta_mma.partition_C(gM);
  Tensor tCgcM = cta_mma.partition_C(gcM);
  Tensor tCtAcc = cta_mma.make_fragment_C(tCgM);

  Tensor tCsA3 = make_tensor(ss.tensor_sA(0, 0).data(), ASmem3{});
  Tensor tCsB3 = make_tensor(ss.tensor_sB(0, 0).data(), BSmem3{});
  auto [tAgA, tAsA0] = tma_partition(tma_atom_A, Int<0>{}, Layout<_1>{},
                                     group_modes<0,4>(tCsA3), group_modes<0,4>(tCgA));
  auto [tBgB, tBsB0] = tma_partition(tma_atom_B, Int<0>{}, Layout<_1>{},
                                     group_modes<0,4>(tCsB3), group_modes<0,4>(tCgB));
  int tx_bytes = (size(tAsA0) + size(tBsB0)) * int(sizeof(int8_t));

  uint32_t elect_one_thr = cute::elect_one_sync();
  uint32_t elect_one_warp = (threadIdx.x / 32 == 0);

  using TmemAllocator = cute::TMEM::Allocator1Sm;
  TmemAllocator tmem_allocator{};
  if (elect_one_warp) {
    tmem_allocator.allocate(G1_TMEM_COLS, &ss.tmem_base_ptr);
  }
  __syncthreads();
  uint32_t tmem_base = ss.tmem_base_ptr;

  if (elect_one_warp && elect_one_thr) {
    CUTE_UNROLL
    for (int st = 0; st < NST; ++st) {
      cute::initialize_barrier(ss.mma_barrier[st], 1);
      cute::initialize_barrier(ss.tma_barrier[st], 1);
    }
  }
  int mma_phase[NST] = {}, tma_phase[NST] = {};
  bool mma_pend[NST] = {};
  __syncthreads();

  bool t_init[N_T];
  CUTE_UNROLL
  for (int t = 0; t < N_T; ++t) t_init[t] = false;

  auto issue_tma = [&](int kc, int st) {
    if (elect_one_warp && elect_one_thr) {
      cute::set_barrier_transaction_bytes(ss.tma_barrier[st], tx_bytes);
      Tensor tAsA_st = make_tensor(ss.tensor_sA(st, 0).data(), layout(tAsA0));
      Tensor tBsB_st = make_tensor(ss.tensor_sB(st, 0).data(), layout(tBsB0));
      copy(tma_atom_A.with(ss.tma_barrier[st]), tAgA(_, kc), tAsA_st);
      copy(tma_atom_B.with(ss.tma_barrier[st]), tBgB(_, kc), tBsB_st);
    }
  };


  auto do_mma = [&](int st) {
    if (elect_one_warp) {
#if !defined(G1_DIAG_NOMMA)
      CUTE_UNROLL
      for (int s = 0; s < K_DIG; ++s) {
        Tensor tCrA = cta_mma.make_fragment_A(ss.tensor_sA(st, s));
        int n_u = (CUT - s + 1 < K_DIG) ? CUT - s + 1 : K_DIG;
        for (int u = 0; u < n_u; ++u) {
          int t = s + u;
          Tensor tCrB = cta_mma.make_fragment_B(ss.tensor_sB(st, u));
          tCtAcc.data() = tmem_base + t * NJP_MMA;
          tiled_mma.accumulate_ = t_init[t] ? UMMA::ScaleOut::One : UMMA::ScaleOut::Zero;
          t_init[t] = true;
          for (int kk = 0; kk < size<2>(tCrA); ++kk) {
            gemm(tiled_mma, tCrA(_,_,kk), tCrB(_,_,kk), tCtAcc);
            tiled_mma.accumulate_ = UMMA::ScaleOut::One;
          }
        }
      }
#endif  /* G1_DIAG_NOMMA */
      cutlass::arch::umma_arrive(&ss.mma_barrier[st]);
    }
    mma_pend[st] = true;
  };


  constexpr int PF_D = (NST >= 2) ? NST - 1 : 1;
  if constexpr (!UNPACK) {


    int kbase = 0, nkc_eff = n_kc;
    if (kc_off != nullptr) { kbase = kc_off[rb]; nkc_eff = kc_off[rb + 1] - kbase; }
    auto kc_of = [&](int i) { return kc_list ? (int)kc_list[kbase + i] : i; };
    for (int j = 0; j < PF_D && j < nkc_eff; ++j)
      issue_tma(kc_of(j), j % NST);
    for (int it = 0; it < nkc_eff; ++it) {
      int st = it % NST;
      cute::wait_barrier(ss.tma_barrier[st], tma_phase[st]);
      tma_phase[st] ^= 1;
      do_mma(st);
      int nx = it + PF_D;
      if (nx < nkc_eff) {
        int st2 = nx % NST;
        if (mma_pend[st2]) {
          cute::wait_barrier(ss.mma_barrier[st2], mma_phase[st2]);
          mma_phase[st2] ^= 1;
          mma_pend[st2] = false;
        }
        issue_tma(kc_of(nx), st2);
      }
    }
  } else {

    // rb = L*n_mb + mb. tile t = mb*n_kc + it. HBM read = pair(nnz), SMEM=union dense, recompose 0.
    int L = rb / n_mb;
    int mb = rb - L * n_mb;
    int64_t plane_stride = (int64_t)coo_naux * coo_nnz;
    const int8_t* codesL = codes_coo + (int64_t)L * coo_nnz;
    auto issue_B = [&](int kc, int st) {
      if (elect_one_warp && elect_one_thr) {
        cute::set_barrier_transaction_bytes(ss.tma_barrier[st],
            (int)size(tBsB0) * (int)sizeof(int8_t));
        Tensor tBsB_st = make_tensor(ss.tensor_sB(st, 0).data(), layout(tBsB0));
        copy(tma_atom_B.with(ss.tma_barrier[st]), tBgB(_, kc), tBsB_st);
      }
    };
    auto sw2d = cute::tile_to_shape(SwAtomA{}, make_shape(Int<128>{}, Int<BKC>{}));
    auto scatter_A = [&](int it, int st) {               // codes_coo pair → SMEM union tile scatter
      int t = mb * n_kc + it;
      int lo = tile_ptr[t], hi = tile_ptr[t + 1];
      CUTE_UNROLL
      for (int p = 0; p < K_DIG; ++p) {
        Tensor sA = make_tensor(ss.tensor_sA(st, p).data(), sw2d);
        for (int i = (int)threadIdx.x; i < 128 * BKC; i += (int)blockDim.x)
          sA(i / BKC, i % BKC) = int8_t(0);
      }
      __syncthreads();
      CUTE_UNROLL
      for (int p = 0; p < K_DIG; ++p) {
        Tensor sA = make_tensor(ss.tensor_sA(st, p).data(), sw2d);
        const int8_t* src = codesL + (int64_t)p * plane_stride;
        for (int i = lo + (int)threadIdx.x; i < hi; i += (int)blockDim.x) {
          int lc = coo_loc[i];
          sA(lc / BKC, lc % BKC) = src[i];
        }
      }
    };

    for (int j = 0; j < PF_D && j < n_kc; ++j) issue_B(j, j % NST);
    for (int it = 0; it < n_kc; ++it) {
      int st = it % NST;
      if (mma_pend[st]) {
        cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
        mma_phase[st] ^= 1; mma_pend[st] = false;
      }
      scatter_A(it, st);
      __syncthreads();
      cute::wait_barrier(ss.tma_barrier[st], tma_phase[st]);   // B ready
      tma_phase[st] ^= 1;
      do_mma(st);
      int nx = it + PF_D;
      if (nx < n_kc) {
        int st2 = nx % NST;
        if (mma_pend[st2]) {
          cute::wait_barrier(ss.mma_barrier[st2], mma_phase[st2]);
          mma_phase[st2] ^= 1; mma_pend[st2] = false;
        }
        issue_B(nx, st2);
      }
    }
  }
  CUTE_UNROLL
  for (int st = 0; st < NST; ++st) {
    if (mma_pend[st]) {
      cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
      mma_phase[st] ^= 1;
      mma_pend[st] = false;
    }
  }


#if !defined(G1_DIAG_NOEPI)
  tCtAcc.data() = tmem_base;
  TiledCopy tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b4x{}, tCtAcc);
  ThrCopy   thr_t2r   = tiled_t2r.get_slice(threadIdx.x);

  Tensor tDgM  = thr_t2r.partition_D(tCgM);
  Tensor tDgcM = thr_t2r.partition_D(tCgcM);
  Tensor tDrAcc = make_tensor<int32_t>(shape(tDgM));
  Tensor tDrM   = make_tensor<MasterT>(shape(tDgM));

  CUTE_UNROLL
  for (int i = 0; i < size(tDrM); ++i) tDrM(i) = MasterT(0);

  for (int t = 0; t < N_T; ++t) {
    tCtAcc.data() = tmem_base + t * NJP_MMA;
    Tensor tDtAcc_t = thr_t2r.partition_S(tCtAcc);
    copy(tiled_t2r, tDtAcc_t, tDrAcc);
    MasterT wt = w[t];
    CUTE_UNROLL
    for (int i = 0; i < size(tDrM); ++i)
      tDrM(i) += wt * static_cast<MasterT>(tDrAcc(i));
  }

  if (codes.codes != nullptr) {

    int8_t* stg = reinterpret_cast<int8_t*>(ss.A.begin());
    int64_t* rowbase_s = reinterpret_cast<int64_t*>(stg + 128 * N_G2SL * 128);
    if (codes.direct == 4) {
      codes_epi_packed(tDrM, tDgcM, sa, sb, codes);
    } else if (codes.direct >= 1) {
      codes_epi_direct(tDrM, tDgcM, sa, sb, codes);
    } else {
      codes_epi_staged(tDrM, tDgcM, sa, sb, codes, rb * 128,
                       jt * NJP_MMA, NJP_MMA, stg, rowbase_s);
    }
  } else if (scatter.Mflat != nullptr) {
    int64_t row_len = (int64_t)scatter.naux * scatter.nocc;
    int last_ig = -1;
    int64_t row_base = 0;
    ScaleT sa_row = 0;
    bool row_ok = false;
    CUTE_UNROLL
    for (int i = 0; i < size(tDrM); ++i) {
      auto c = tDgcM(i);
      int ig = get<0>(c), jg = get<1>(c);
      if (ig != last_ig) {
        last_ig = ig;
        row_ok = (ig < scatter.n_i_real);
        if (row_ok) {
          int l = ig / scatter.nao;
          int mu = ig - l * scatter.nao;
          row_base = (int64_t)mu * row_len + (int64_t)l * scatter.nocc;
          sa_row = sa[ig];
        }
      }
      if (row_ok && jg < scatter.nocc) {
        ((MasterT*)scatter.Mflat)[row_base + jg] = (MasterT)(tDrM(i) * sa_row * sb[jg]);
      }
    }
  }
#endif  /* G1_DIAG_NOEPI */

  __syncthreads();
  if (elect_one_warp) {
    tmem_allocator.release_allocation_lock();
    tmem_allocator.free(tmem_base, G1_TMEM_COLS);
  }
}

// ╔══════════════════════════════════════════════════════════════════════════╗


// ╚══════════════════════════════════════════════════════════════════════════╝
template <class TypeAB, class ASmemLayout, class BSmemLayout, int NSA, int NSB>
struct G1KcAtsShared
{
  alignas(128) cute::ArrayEngine<TypeAB, NSA * K_DIG * cute::cosize_v<ASmemLayout>> A;
  alignas(128) cute::ArrayEngine<TypeAB, NSB * K_DIG * cute::cosize_v<BSmemLayout>> B;
  alignas(16) cute::uint64_t tma_a_bar[NSA];
  alignas(16) cute::uint64_t tma_b_bar[NSB];
  alignas(16) cute::uint64_t mma_bar[4];
  alignas(16) cute::uint32_t tmem_base_ptr;
  CUTE_DEVICE constexpr auto tensor_sA(int st, int p)
  { return make_tensor(make_smem_ptr(A.begin() + (st * K_DIG + p) * cute::cosize_v<ASmemLayout>),
                       ASmemLayout{}); }
  CUTE_DEVICE constexpr auto tensor_sB(int st, int p)
  { return make_tensor(make_smem_ptr(B.begin() + (st * K_DIG + p) * cute::cosize_v<BSmemLayout>),
                       BSmemLayout{}); }
};

template <int NJP_MMA, int BKC, int NSA, int NSB, class SharedStorage,
          class ASmem3, class BSmem3,
          class ATensor, class BTensor, class MTensor, class CoordTensor,
          class TiledTS, class TmaAtomA, class TmaAtomB>
__global__ static void
g1_kc_ats_device(ATensor mA_tma, BTensor mB_tma, MTensor mM, CoordTensor mcM,
                 TiledTS tiled_ts,
                 CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
                 CUTE_GRID_CONSTANT TmaAtomB const tma_atom_B,
                 ScaleT const* __restrict__ sa, ScaleT const* __restrict__ sb,
                 ScaleT const* __restrict__ w,
                 ScatterOut scatter, CodesOut codes, int n_kc)
{
  extern __shared__ char shared_memory[];
  SharedStorage& ss = *reinterpret_cast<SharedStorage*>(shared_memory);
  constexpr int ACC_COLS = N_T * NJP_MMA;
  constexpr int A_CPP = BKC / 4;
  static_assert(ACC_COLS + 2 * K_DIG * A_CPP <= 512, "TMEM columns exceed 512; unsupported ATS shape");

  int jt = blockIdx.x, rb = blockIdx.y;
  ThrMMA cta = tiled_ts.get_slice(Int<0>{});

  Tensor gA = local_tile(mA_tma, make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}),
                         make_coord(rb, _, 0));
  Tensor gB = local_tile(mB_tma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}),
                         make_coord(jt, _, 0));
  Tensor gM  = local_tile(mM,  make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
  Tensor gcM = local_tile(mcM, make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(rb, jt));

  Tensor tCgA = cta.partition_A(gA);
  Tensor tCgB = cta.partition_B(gB);
  Tensor tCgM  = cta.partition_C(gM);
  Tensor tCgcM = cta.partition_C(gcM);
  Tensor tCtAcc = cta.make_fragment_C(tCgM);

  Tensor tCsA3 = make_tensor(ss.tensor_sA(0, 0).data(), ASmem3{});
  Tensor tCsB3 = make_tensor(ss.tensor_sB(0, 0).data(), BSmem3{});
  auto [tAgA, tAsA0] = tma_partition(tma_atom_A, Int<0>{}, Layout<_1>{},
                                     group_modes<0,4>(tCsA3), group_modes<0,4>(tCgA));
  auto [tBgB, tBsB0] = tma_partition(tma_atom_B, Int<0>{}, Layout<_1>{},
                                     group_modes<0,4>(tCsB3), group_modes<0,4>(tCgB));
  int txA = size(tAsA0), txB = size(tBsB0);


  auto tAtA = make_tensor<typename TiledTS::FrgTypeA>(
      partition_shape_A(tiled_ts, make_shape(Int<128>{}, Int<BKC>{})));
  using UtccpOp = SM100::TMEM::UTCCP::SM100_UTCCP_128dp256bit_1cta;
  auto utccp = make_utccp_copy(UtccpOp{}, tAtA);
  auto thr_utccp = utccp.get_slice(0);

  uint32_t e1t = cute::elect_one_sync();
  uint32_t e1w = (threadIdx.x / 32 == 0);

  using TmemAllocator = cute::TMEM::Allocator1Sm;
  TmemAllocator tmem_allocator{};
  if (e1w) tmem_allocator.allocate(TmemAllocator::Sm100TmemCapacityColumns, &ss.tmem_base_ptr);
  __syncthreads();
  uint32_t tmem_base = ss.tmem_base_ptr;

  if (e1w && e1t) {
    CUTE_UNROLL
    for (int i = 0; i < NSA; ++i) cute::initialize_barrier(ss.tma_a_bar[i], 1);
    CUTE_UNROLL
    for (int i = 0; i < NSB; ++i) cute::initialize_barrier(ss.tma_b_bar[i], 1);
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) cute::initialize_barrier(ss.mma_bar[i], 1);
  }
  __syncthreads();

  auto issue_a = [&](int kc) {
    if (e1w && e1t) {
      int s = kc % NSA;
      cute::set_barrier_transaction_bytes(ss.tma_a_bar[s], txA);
      Tensor dst = make_tensor(ss.tensor_sA(s, 0).data(), layout(tAsA0));
      copy(tma_atom_A.with(ss.tma_a_bar[s]), tAgA(_, kc), dst);
    }
  };
  auto issue_b = [&](int kc) {
    if (e1w && e1t) {
      int s = kc % NSB;
      cute::set_barrier_transaction_bytes(ss.tma_b_bar[s], txB);
      Tensor dst = make_tensor(ss.tensor_sB(s, 0).data(), layout(tBsB0));
      copy(tma_atom_B.with(ss.tma_b_bar[s]), tBgB(_, kc), dst);
    }
  };
  auto wait_mma_done = [&](int m) {
    if (m >= 0) cute::wait_barrier(ss.mma_bar[m & 3], (m >> 2) & 1);
  };

  bool t_init[N_T];
  CUTE_UNROLL
  for (int t = 0; t < N_T; ++t) t_init[t] = false;

  for (int j = 0; j < NSA - 1 && j < n_kc; ++j) issue_a(j);
  for (int j = 0; j < NSB - 1 && j < n_kc; ++j) issue_b(j);

  for (int kc = 0; kc < n_kc; ++kc) {
    cute::wait_barrier(ss.tma_a_bar[kc % NSA], (kc / NSA) & 1);
    wait_mma_done(kc - 2);
    if (e1w && e1t) {
      CUTE_UNROLL
      for (int p = 0; p < K_DIG; ++p) {
        tAtA.data() = tmem_base + ACC_COLS + ((kc % 2) * K_DIG + p) * A_CPP;
        auto src_ = thr_utccp.partition_S(ss.tensor_sA(kc % NSA, p));
        auto src = get_utccp_smem_desc_tensor<UtccpOp>(src_);
        auto dst = thr_utccp.partition_D(tAtA);
        copy(utccp, src, dst);
      }
    }
    cute::wait_barrier(ss.tma_b_bar[kc % NSB], (kc / NSB) & 1);

    if (e1w) {
      CUTE_UNROLL
      for (int s = 0; s < K_DIG; ++s) {
        tAtA.data() = tmem_base + ACC_COLS + ((kc % 2) * K_DIG + s) * A_CPP;
        int n_u = (CUT - s + 1 < K_DIG) ? CUT - s + 1 : K_DIG;
        for (int u = 0; u < n_u; ++u) {
          int t = s + u;
          Tensor tCrB = cta.make_fragment_B(ss.tensor_sB(kc % NSB, u));
          tCtAcc.data() = tmem_base + t * NJP_MMA;
          tiled_ts.accumulate_ = t_init[t] ? UMMA::ScaleOut::One : UMMA::ScaleOut::Zero;
          t_init[t] = true;
          for (int kk = 0; kk < size<2>(tAtA); ++kk) {
            gemm(tiled_ts, tAtA(_,_,kk), tCrB(_,_,kk), tCtAcc);
            tiled_ts.accumulate_ = UMMA::ScaleOut::One;
          }
        }
      }
      cutlass::arch::umma_arrive(&ss.mma_bar[kc & 3]);
    }

    int nxA = kc + NSA - 1;
    if (nxA < n_kc) { wait_mma_done(nxA - NSA); issue_a(nxA); }   // = mma(kc-1) ⊇ cp(kc-1)
    int nxB = kc + NSB - 1;
    if (nxB < n_kc) { wait_mma_done(nxB - NSB); issue_b(nxB); }
  }
  wait_mma_done(n_kc - 1);


  tCtAcc.data() = tmem_base;
  TiledCopy tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b4x{}, tCtAcc);
  ThrCopy   thr_t2r   = tiled_t2r.get_slice(threadIdx.x);
  Tensor tDgM  = thr_t2r.partition_D(tCgM);
  Tensor tDgcM = thr_t2r.partition_D(tCgcM);
  Tensor tDrAcc = make_tensor<int32_t>(shape(tDgM));
  Tensor tDrM   = make_tensor<MasterT>(shape(tDgM));
  CUTE_UNROLL
  for (int i = 0; i < size(tDrM); ++i) tDrM(i) = MasterT(0);
  for (int t = 0; t < N_T; ++t) {
    tCtAcc.data() = tmem_base + t * NJP_MMA;
    Tensor tDtAcc_t = thr_t2r.partition_S(tCtAcc);
    copy(tiled_t2r, tDtAcc_t, tDrAcc);
    MasterT wt = w[t];
    CUTE_UNROLL
    for (int i = 0; i < size(tDrM); ++i)
      tDrM(i) += wt * static_cast<MasterT>(tDrAcc(i));
  }
  if (codes.codes != nullptr) {
    int8_t* stg = reinterpret_cast<int8_t*>(ss.A.begin());
    int64_t* rowbase_s = reinterpret_cast<int64_t*>(stg + 128 * N_G2SL * 128);
    if (codes.direct == 4) {
      codes_epi_packed(tDrM, tDgcM, sa, sb, codes);
    } else if (codes.direct >= 1) {
      codes_epi_direct(tDrM, tDgcM, sa, sb, codes);
    } else {
      codes_epi_staged(tDrM, tDgcM, sa, sb, codes, rb * 128,
                       jt * NJP_MMA, NJP_MMA, stg, rowbase_s);
    }
  } else if (scatter.Mflat != nullptr) {
    int64_t row_len = (int64_t)scatter.naux * scatter.nocc;
    int last_ig = -1;
    int64_t row_base = 0;
    ScaleT sa_row = 0;
    bool row_ok = false;
    CUTE_UNROLL
    for (int i = 0; i < size(tDrM); ++i) {
      auto c = tDgcM(i);
      int ig = get<0>(c), jg = get<1>(c);
      if (ig != last_ig) {
        last_ig = ig;
        row_ok = (ig < scatter.n_i_real);
        if (row_ok) {
          int l = ig / scatter.nao;
          int mu = ig - l * scatter.nao;
          row_base = (int64_t)mu * row_len + (int64_t)l * scatter.nocc;
          sa_row = sa[ig];
        }
      }
      if (row_ok && jg < scatter.nocc) {
        ((MasterT*)scatter.Mflat)[row_base + jg] = (MasterT)(tDrM(i) * sa_row * sb[jg]);
      }
    }
  }
  __syncthreads();
  if (e1w) {
    tmem_allocator.release_allocation_lock();
    tmem_allocator.free(tmem_base, G1_TMEM_COLS);
  }
}

template <int KP, int NJP_TOT, int NJP_MMA, int NSA = 3, int NSB = 5, int BKC = 64>
static int g1_kc_ats_run(cudaStream_t stream, const int8_t* A_codes, const int8_t* B_codes,
                         const ScaleT* sa, const ScaleT* sb, const ScaleT* w,
                         int n_i_pad, int n_i_real, int nao, int naux, int nocc,
                         ScatterOut sc, CodesOut co)
{
  using TypeAB = int8_t;
  static_assert(KP % BKC == 0, "BKC must divide KP");
  TiledMMA tiled_ts = make_tiled_mma(
      SM100_MMA_S8_TS<int8_t, int8_t, int32_t, 128, NJP_MMA, UMMA::Major::K, UMMA::Major::K>{});

  Tensor mA = make_tensor(make_gmem_ptr(A_codes),
      make_layout(make_shape(n_i_pad, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, (int64_t)n_i_pad * KP)));
  Tensor mB = make_tensor(make_gmem_ptr(B_codes),
      make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{})));
  Tensor mM = make_tensor(make_gmem_ptr((float*)nullptr),
      make_layout(make_shape(n_i_pad, Int<NJP_TOT>{}), make_stride(Int<NJP_TOT>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));

  auto mma_shape_A = partition_shape_A(tiled_ts, make_shape(Int<128>{}, Int<BKC>{}));
  auto mma_shape_B = partition_shape_B(tiled_ts, make_shape(Int<NJP_MMA>{}, Int<BKC>{}));
  using SwAtom = cute::conditional_t<(BKC % 128 == 0),
                                     UMMA::Layout_K_SW128_Atom<TypeAB>,
                                     UMMA::Layout_K_SW64_Atom<TypeAB>>;
  auto sA_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_A);
  auto sB_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_B);
  auto sA_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<K_DIG>{}));
  auto sB_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_B, Int<K_DIG>{}));

  static auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                                         make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                                         make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static const int8_t* ck_a = A_codes;
  static const int8_t* ck_b = B_codes;
  static int ck_n = n_i_pad;
  if (ck_a != A_codes || ck_b != B_codes || ck_n != n_i_pad) {
    tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                               make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                               make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    ck_a = A_codes; ck_b = B_codes; ck_n = n_i_pad;
  }
  using AtomA = decltype(tma_atom_A);
  using AtomB = decltype(tma_atom_B);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));

  using SMEM = G1KcAtsShared<TypeAB, decltype(sA_layout), decltype(sB_layout), NSA, NSB>;
  int smemBytes = sizeof(SMEM);
  int n_kc = KP / BKC;

  dim3 dimBlock(128), dimCluster(1, 1, 1);
  dim3 dimGrid((unsigned)(NJP_TOT / NJP_MMA), (unsigned)(n_i_pad / 128));

  auto* kernel_ptr = &g1_kc_ats_device<NJP_MMA, BKC, NSA, NSB, SMEM,
                                       decltype(sA_layout3), decltype(sB_layout3),
                                       decltype(mA_tma), decltype(mB_tma),
                                       decltype(mM), decltype(mcM), decltype(tiled_ts),
                                       AtomA, AtomB>;
  if (cudaFuncSetAttribute((void const*)kernel_ptr,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes)
      != cudaSuccess)
    return -4;
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  auto st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kernel_ptr, mA_tma, mB_tma, mM, mcM, tiled_ts,
      tma_atom_A, tma_atom_B, sa, sb, w, sc, co, n_kc);
  return st == cutlass::Status::kSuccess ? 0 : -1;
}


template <int KP, int NJP_TOT, int NJP_MMA, int NST = 2, int BKC = 128>
static int g1_kc_run(cudaStream_t stream, const int8_t* A_codes, const int8_t* B_codes,
                     const ScaleT* sa, const ScaleT* sb, const ScaleT* w,
                     int n_i_pad, int n_i_real, int nao, int naux, int nocc,
                     ScatterOut sc, CodesOut co,
                     const int* kc_off = nullptr, const int* kc_list = nullptr)
{
  using TypeAB = int8_t;
  static_assert(KP % BKC == 0, "BKC must divide KP");
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, NJP_MMA, UMMA::Major::K, UMMA::Major::K>{});

  Tensor mA = make_tensor(make_gmem_ptr(A_codes),
      make_layout(make_shape(n_i_pad, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, (int64_t)n_i_pad * KP)));
  Tensor mB = make_tensor(make_gmem_ptr(B_codes),
      make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{})));
  Tensor mM = make_tensor(make_gmem_ptr((float*)nullptr),
      make_layout(make_shape(n_i_pad, Int<NJP_TOT>{}), make_stride(Int<NJP_TOT>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));

  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(Int<128>{}, Int<BKC>{}));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}));

  using SwAtom = cute::conditional_t<(BKC % 128 == 0),
                                     UMMA::Layout_K_SW128_Atom<TypeAB>,
                                     UMMA::Layout_K_SW64_Atom<TypeAB>>;
  auto sA_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_A);
  auto sB_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_B);


  auto sA_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<K_DIG>{}));
  auto sB_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_B, Int<K_DIG>{}));

  static auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                                         make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                                         make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static const int8_t* ck_a = A_codes;
  static const int8_t* ck_b = B_codes;
  static int ck_n = n_i_pad;
  if (ck_a != A_codes || ck_b != B_codes || ck_n != n_i_pad) {
    tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                               make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                               make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    ck_a = A_codes; ck_b = B_codes; ck_n = n_i_pad;
  }
  using AtomA = decltype(tma_atom_A);
  using AtomB = decltype(tma_atom_B);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));

  using SMEM = G1KcShared<TypeAB, decltype(sA_layout), decltype(sB_layout), NST>;
  int smemBytes = sizeof(SMEM);
  int n_kc = KP / BKC;

  dim3 dimBlock(128), dimCluster(1, 1, 1);


#if defined(INT8DFK_NATIVE_AOT)
  constexpr int rbmajor = 0;
#else
  const char* rbm_env = getenv("G1_RBMAJOR");
  int rbmajor = (rbm_env && rbm_env[0] == '1') ? 1 : 0;
#endif
  constexpr int N_JT_C = NJP_TOT / NJP_MMA;
  dim3 dimGrid = rbmajor
      ? dim3((unsigned)(n_i_pad / 128), (unsigned)N_JT_C)
      : dim3((unsigned)(N_JT_C * (n_i_pad / 128)), 1);

  auto* kernel_ptr = &g1_kc_device<NJP_MMA, NST, BKC, SMEM,
                                   decltype(sA_layout3), decltype(sB_layout3),
                                   decltype(mA_tma), decltype(mB_tma),
                                   decltype(mM), decltype(mcM), decltype(tiled_mma),
                                   AtomA, AtomB>;
  if (cudaFuncSetAttribute((void const*)kernel_ptr,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes)
      != cudaSuccess)
    return -4;
#if !defined(INT8DFK_NATIVE_AOT)
  if (getenv("G1_OCC_PRINT")) {
    int _nb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&_nb, (void const*)kernel_ptr, 128, smemBytes);
    cudaFuncAttributes _at{};
    cudaFuncGetAttributes(&_at, (void const*)kernel_ptr);

    char _sw[128]; int _p = 0;
    for (int _s = smemBytes; _s >= 16384; _s -= 16384) {
      int _n2 = 0;
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&_n2, (void const*)kernel_ptr, 128, _s);
      _p += snprintf(_sw + _p, sizeof(_sw) - _p, "%dK:%d ", _s / 1024, _n2);
      if (_p > 110) break;
    }
    fprintf(stderr, "[G1_OCC] NJP_MMA=%d NST=%d dyn_smem=%dB stat=%zuB regs=%d occ=%d TMEM=%d/512 clus=%dx%dx%d/%d | sweep %s\n",
            (int)NJP_MMA, (int)NST, smemBytes, _at.sharedSizeBytes,
            _at.numRegs, _nb, (int)(K_DIG * NJP_MMA),
            _at.requiredClusterWidth, _at.requiredClusterHeight, _at.requiredClusterDepth,
            _at.clusterDimMustBeSet, _sw);
    fflush(stderr);
  }
#endif
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  auto st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kernel_ptr, mA_tma, mB_tma, mM, mcM, tiled_mma,
      tma_atom_A, tma_atom_B, sa, sb, w, sc, co, n_kc, rbmajor, N_JT_C,
      kc_off, kc_list, 0,
      (const int8_t*)nullptr, (const int16_t*)nullptr, (const int*)nullptr,
      (int64_t)0, 0);
  return st == cutlass::Status::kSuccess ? 0 : -1;
}


template <int KP, int NJP_TOT, int NJP_MMA, int NST = 2, int BKC = 64>
static int g1_kc_ell_run(cudaStream_t stream, const int8_t* A_codes, const int8_t* B_ell,
                         const ScaleT* sa, const ScaleT* sb, const ScaleT* w,
                         int n_i_pad, int n_i_real, int naop_r, int naux, int nocc,
                         int n_mb, ScatterOut sc, CodesOut co,
                         const int* kc_off)
{
  using TypeAB = int8_t;
  static_assert(KP % BKC == 0, "BKC must divide KP");
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, NJP_MMA, UMMA::Major::K, UMMA::Major::K>{});

  Tensor mA = make_tensor(make_gmem_ptr(A_codes),
      make_layout(make_shape(n_i_pad, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, (int64_t)n_i_pad * KP)));

  Tensor mB = make_tensor(make_gmem_ptr(B_ell),
      make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}, n_mb),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{},
                              (int64_t)K_DIG * NJP_TOT * KP)));
  Tensor mM = make_tensor(make_gmem_ptr((float*)nullptr),
      make_layout(make_shape(n_i_pad, Int<NJP_TOT>{}), make_stride(Int<NJP_TOT>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));

  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(Int<128>{}, Int<BKC>{}));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}));
  using SwAtom = cute::conditional_t<(BKC % 128 == 0),
                                     UMMA::Layout_K_SW128_Atom<TypeAB>,
                                     UMMA::Layout_K_SW64_Atom<TypeAB>>;
  auto sA_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_A);
  auto sB_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_B);
  auto sA_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<K_DIG>{}));
  auto sB_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_B, Int<K_DIG>{}));

  static auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                                         make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                                         make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static const int8_t* ck_a = A_codes;
  static const int8_t* ck_b = B_ell;
  static int ck_n = n_i_pad, ck_m = 0;
  if (ck_a != A_codes || ck_b != B_ell || ck_n != n_i_pad || ck_m != n_mb) {
    tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                               make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                               make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    ck_a = A_codes; ck_b = B_ell; ck_n = n_i_pad; ck_m = n_mb;
  }
  using AtomA = decltype(tma_atom_A);
  using AtomB = decltype(tma_atom_B);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));

  using SMEM = G1KcShared<TypeAB, decltype(sA_layout), decltype(sB_layout), NST>;
  int smemBytes = sizeof(SMEM);
  int n_kc = KP / BKC;

  dim3 dimBlock(128), dimCluster(1, 1, 1);
  constexpr int N_JT_C = NJP_TOT / NJP_MMA;
  dim3 dimGrid((unsigned)(N_JT_C * (n_i_pad / 128)), 1);

  auto* kernel_ptr = &g1_kc_device<NJP_MMA, NST, BKC, SMEM,
                                   decltype(sA_layout3), decltype(sB_layout3),
                                   decltype(mA_tma), decltype(mB_tma),
                                   decltype(mM), decltype(mcM), decltype(tiled_mma),
                                   AtomA, AtomB>;
  if (cudaFuncSetAttribute((void const*)kernel_ptr,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes)
      != cudaSuccess)
    return -4;
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  auto st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kernel_ptr, mA_tma, mB_tma, mM, mcM, tiled_mma,
      tma_atom_A, tma_atom_B, sa, sb, w, sc, co, n_kc, /*rbmajor=*/0, N_JT_C,
      kc_off, (const int*)nullptr, n_mb,
      (const int8_t*)nullptr, (const int16_t*)nullptr, (const int*)nullptr,
      (int64_t)0, 0);
  return st == cutlass::Status::kSuccess ? 0 : -1;
}


// codes_coo (K_DIG, naux, nnz) L=rb/n_mb, coo_loc (nnz,) row*BKC+col, tile_ptr (n_mb*n_kc+1,).

template <int KP, int NJP_TOT, int NJP_MMA, int NST = 3, int BKC = 64>
static int g1_kc_unpack_run(cudaStream_t stream,
                            const int8_t* codes_coo, const int16_t* coo_loc,
                            const int* tile_ptr, int64_t coo_nnz, int coo_naux,
                            const int8_t* B_ell,
                            const ScaleT* sa, const ScaleT* sb, const ScaleT* w,
                            int n_i_pad, int n_i_real, int naop_r, int naux, int nocc,
                            int n_mb, ScatterOut sc, CodesOut co)
{
  using TypeAB = int8_t;
  static_assert(KP % BKC == 0, "BKC must divide KP");
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, NJP_MMA, UMMA::Major::K, UMMA::Major::K>{});
  Tensor mA = make_tensor(make_gmem_ptr(codes_coo),
      make_layout(make_shape(n_i_pad, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, (int64_t)n_i_pad * KP)));
  Tensor mB = make_tensor(make_gmem_ptr(B_ell),
      make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}, n_mb),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{},
                              (int64_t)K_DIG * NJP_TOT * KP)));
  Tensor mM = make_tensor(make_gmem_ptr((float*)nullptr),
      make_layout(make_shape(n_i_pad, Int<NJP_TOT>{}), make_stride(Int<NJP_TOT>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));

  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(Int<128>{}, Int<BKC>{}));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}));
  using SwAtom = cute::conditional_t<(BKC % 128 == 0),
                                     UMMA::Layout_K_SW128_Atom<TypeAB>,
                                     UMMA::Layout_K_SW64_Atom<TypeAB>>;
  auto sA_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_A);
  auto sB_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_B);
  auto sA_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<K_DIG>{}));
  auto sB_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_B, Int<K_DIG>{}));

  static auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                                         make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                                         make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static const int8_t* ck_b = B_ell;
  static int ck_n = n_i_pad, ck_m = 0;
  if (ck_b != B_ell || ck_n != n_i_pad || ck_m != n_mb) {
    tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                               make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                               make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    ck_b = B_ell; ck_n = n_i_pad; ck_m = n_mb;
  }
  using AtomA = decltype(tma_atom_A);
  using AtomB = decltype(tma_atom_B);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));

  using SMEM = G1KcShared<TypeAB, decltype(sA_layout), decltype(sB_layout), NST>;
  int smemBytes = sizeof(SMEM);
  int n_kc = KP / BKC;

  dim3 dimBlock(128), dimCluster(1, 1, 1);
  constexpr int N_JT_C = NJP_TOT / NJP_MMA;
  dim3 dimGrid((unsigned)(N_JT_C * (n_i_pad / 128)), 1);

  auto* kernel_ptr = &g1_kc_device<NJP_MMA, NST, BKC, SMEM,
                                   decltype(sA_layout3), decltype(sB_layout3),
                                   decltype(mA_tma), decltype(mB_tma),
                                   decltype(mM), decltype(mcM), decltype(tiled_mma),
                                   AtomA, AtomB, SwAtom, /*UNPACK=*/true>;
  if (cudaFuncSetAttribute((void const*)kernel_ptr,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes)
      != cudaSuccess)
    return -4;
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  auto st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kernel_ptr, mA_tma, mB_tma, mM, mcM, tiled_mma,
      tma_atom_A, tma_atom_B, sa, sb, w, sc, co, n_kc, /*rbmajor=*/0, N_JT_C,
      /*kc_off=*/(const int*)nullptr, (const int*)nullptr, n_mb,
      codes_coo, coo_loc, tile_ptr, coo_nnz, coo_naux,
      (const int8_t*)nullptr, (const int*)nullptr, (int64_t)0, 0, 0, 0, 0,
      (const int8_t*)nullptr, 0, 0, (const int*)nullptr,
      (const int8_t*)nullptr, CUtensorMap{});
  return st == cutlass::Status::kSuccess ? 0 : -1;
}

// ╔══════════════════════════════════════════════════════════════════════════╗


// ╚══════════════════════════════════════════════════════════════════════════╝
static int g1_sm_count() {
#if defined(INT8DFK_NATIVE_AOT)
  // Native contexts may launch concurrently on independent streams.  Avoid a
  // process-global lazy cache (and its first-call data race); this query is a
  // setup-scale host operation and is not on the device hot path.
  int n = 0;
  int dev = 0; cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  return n;
#else
  static int n = 0;
  if (!n) {
    int dev = 0; cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  }
  return n;
#endif
}

template <int NJP_MMA, int NST, int BKC, class SharedStorage,
          class ASmem3, class BSmem3,
          class ATensor, class BTensor, class MTensor, class CoordTensor,
          class TiledMMA, class TmaAtomA, class TmaAtomB>
__global__ static void
g1_kc_persist_device(ATensor mA_tma, BTensor mB_tma, MTensor mM, CoordTensor mcM,
                     TiledMMA tiled_mma,
                     CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
                     CUTE_GRID_CONSTANT TmaAtomB const tma_atom_B,
                     ScaleT const* __restrict__ sa,
                     ScaleT const* __restrict__ sb,
                     ScaleT const* __restrict__ w,
                     ScatterOut scatter, CodesOut codes,
                     int n_kc, int n_jt, int n_tiles,
                     const int* __restrict__ kc_off, const int* __restrict__ kc_list)
{
  extern __shared__ char shared_memory[];
  SharedStorage& ss = *reinterpret_cast<SharedStorage*>(shared_memory);
  ThrMMA cta_mma = tiled_mma.get_slice(Int<0>{});

  Tensor tCsA3 = make_tensor(ss.tensor_sA(0, 0).data(), ASmem3{});
  Tensor tCsB3 = make_tensor(ss.tensor_sB(0, 0).data(), BSmem3{});

  uint32_t elect_one_thr = cute::elect_one_sync();
  uint32_t elect_one_warp = (threadIdx.x / 32 == 0);

  using TmemAllocator = cute::TMEM::Allocator1Sm;
  TmemAllocator tmem_allocator{};
  if (elect_one_warp) tmem_allocator.allocate(G1_TMEM_COLS, &ss.tmem_base_ptr);
  __syncthreads();
  uint32_t tmem_base = ss.tmem_base_ptr;

  if (elect_one_warp && elect_one_thr) {
    CUTE_UNROLL
    for (int st = 0; st < NST; ++st) {
      cute::initialize_barrier(ss.mma_barrier[st], 1);
      cute::initialize_barrier(ss.tma_barrier[st], 1);
    }
  }
  int mma_phase[NST] = {}, tma_phase[NST] = {};
  bool mma_pend[NST] = {};
  __syncthreads();


  Tensor gM0 = local_tile(mM, make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(0, 0));
  Tensor tCgM0 = cta_mma.partition_C(gM0);
  Tensor tCtAcc = cta_mma.make_fragment_C(tCgM0);

  bool t_init[N_T];

  auto nkc_of_tile = [&](int tile) {
    int rb = tile / n_jt;
    return kc_off ? (kc_off[rb + 1] - kc_off[rb]) : n_kc;
  };


  auto issue_for = [&](int tile, int ikc, int st) {
    if (elect_one_warp && elect_one_thr) {
      int rb = tile / n_jt, jt = tile - (tile / n_jt) * n_jt;
      Tensor gA = local_tile(mA_tma, make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}),
                             make_coord(rb, _, 0));
      Tensor gB = local_tile(mB_tma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}),
                             make_coord(jt, _, 0));
      Tensor tCgA = cta_mma.partition_A(gA);
      Tensor tCgB = cta_mma.partition_B(gB);
      auto [tAgA, tAsA0] = tma_partition(tma_atom_A, Int<0>{}, Layout<_1>{},
                                         group_modes<0,4>(tCsA3), group_modes<0,4>(tCgA));
      auto [tBgB, tBsB0] = tma_partition(tma_atom_B, Int<0>{}, Layout<_1>{},
                                         group_modes<0,4>(tCsB3), group_modes<0,4>(tCgB));
      int txb = (size(tAsA0) + size(tBsB0)) * int(sizeof(int8_t));
      cute::set_barrier_transaction_bytes(ss.tma_barrier[st], txb);
      Tensor tAsA_st = make_tensor(ss.tensor_sA(st, 0).data(), layout(tAsA0));
      Tensor tBsB_st = make_tensor(ss.tensor_sB(st, 0).data(), layout(tBsB0));
      int kc = kc_list ? (int)kc_list[kc_off[rb] + ikc] : ikc;
      copy(tma_atom_A.with(ss.tma_barrier[st]), tAgA(_, kc), tAsA_st);
      copy(tma_atom_B.with(ss.tma_barrier[st]), tBgB(_, kc), tBsB_st);
    }
  };

  auto do_mma = [&](int st) {
    if (elect_one_warp) {
      CUTE_UNROLL
      for (int s = 0; s < K_DIG; ++s) {
        Tensor tCrA = cta_mma.make_fragment_A(ss.tensor_sA(st, s));
        int n_u = (CUT - s + 1 < K_DIG) ? CUT - s + 1 : K_DIG;
        for (int u = 0; u < n_u; ++u) {
          int t = s + u;
          Tensor tCrB = cta_mma.make_fragment_B(ss.tensor_sB(st, u));
          tCtAcc.data() = tmem_base + t * NJP_MMA;
          tiled_mma.accumulate_ = t_init[t] ? UMMA::ScaleOut::One : UMMA::ScaleOut::Zero;
          t_init[t] = true;
          for (int kk = 0; kk < size<2>(tCrA); ++kk) {
            gemm(tiled_mma, tCrA(_,_,kk), tCrB(_,_,kk), tCtAcc);
            tiled_mma.accumulate_ = UMMA::ScaleOut::One;
          }
        }
      }
      cutlass::arch::umma_arrive(&ss.mma_barrier[st]);
    }
    mma_pend[st] = true;
  };


  int i_tile = blockIdx.x, i_kc = 0;
  int i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
  auto issue_skip_empty = [&]() {
    while (i_tile < n_tiles && i_kc >= i_nkc) {
      i_tile += gridDim.x; i_kc = 0;
      i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
    }
  };
  issue_skip_empty();
  int64_t q_issued = 0, q_consumed = 0;
  constexpr int PF_D = (NST >= 2) ? NST - 1 : 1;
  auto try_issue = [&]() {
    if (i_tile >= n_tiles || q_issued >= q_consumed + PF_D) return;
    int st = (int)(q_issued % NST);
    if (mma_pend[st]) {
      cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
      mma_phase[st] ^= 1; mma_pend[st] = false;
    }
    issue_for(i_tile, i_kc, st);
    ++q_issued; ++i_kc;
    issue_skip_empty();
  };
  for (int j = 0; j < PF_D; ++j) try_issue();


  for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
    int nkc_eff = nkc_of_tile(tile);
    if (nkc_eff <= 0) continue;
    CUTE_UNROLL
    for (int t = 0; t < N_T; ++t) t_init[t] = false;
    for (int it = 0; it < nkc_eff; ++it) {
      int st = (int)(q_consumed % NST);
      cute::wait_barrier(ss.tma_barrier[st], tma_phase[st]);
      tma_phase[st] ^= 1;
      do_mma(st);
      ++q_consumed;
      try_issue();
    }
    CUTE_UNROLL
    for (int st = 0; st < NST; ++st) {
      if (mma_pend[st]) {
        cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
        mma_phase[st] ^= 1; mma_pend[st] = false;
      }
    }
    for (int j = 0; j < PF_D; ++j) try_issue();

    {
      int rb = tile / n_jt, jt = tile - (tile / n_jt) * n_jt;
      Tensor gM  = local_tile(mM,  make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
      Tensor gcM = local_tile(mcM, make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
      Tensor tCgM  = cta_mma.partition_C(gM);
      Tensor tCgcM = cta_mma.partition_C(gcM);
      tCtAcc.data() = tmem_base;
      TiledCopy tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b4x{}, tCtAcc);
      ThrCopy   thr_t2r   = tiled_t2r.get_slice(threadIdx.x);
      Tensor tDgM  = thr_t2r.partition_D(tCgM);
      Tensor tDgcM = thr_t2r.partition_D(tCgcM);
      Tensor tDrAcc = make_tensor<int32_t>(shape(tDgM));
      Tensor tDrM   = make_tensor<MasterT>(shape(tDgM));
      CUTE_UNROLL
      for (int i = 0; i < size(tDrM); ++i) tDrM(i) = MasterT(0);
      for (int t = 0; t < N_T; ++t) {
        tCtAcc.data() = tmem_base + t * NJP_MMA;
        Tensor tDtAcc_t = thr_t2r.partition_S(tCtAcc);
        copy(tiled_t2r, tDtAcc_t, tDrAcc);
        MasterT wt = w[t];
        CUTE_UNROLL
        for (int i = 0; i < size(tDrM); ++i)
          tDrM(i) += wt * static_cast<MasterT>(tDrAcc(i));
      }
      if (codes.codes != nullptr) {
        if (codes.direct == 4)      codes_epi_packed(tDrM, tDgcM, sa, sb, codes);
        else if (codes.direct >= 1) codes_epi_direct(tDrM, tDgcM, sa, sb, codes);
      }
    }
    __syncthreads();
  }
  __syncthreads();
  if (elect_one_warp) {
    tmem_allocator.release_allocation_lock();
    tmem_allocator.free(tmem_base, G1_TMEM_COLS);
  }
}


template <int KP, int NJP_TOT, int NJP_MMA, int NST = 2, int BKC = 128>
static int g1_kc_persist_run(cudaStream_t stream, const int8_t* A_codes, const int8_t* B_codes,
                             const ScaleT* sa, const ScaleT* sb, const ScaleT* w,
                             int n_i_pad, int n_i_real, int nao, int naux, int nocc,
                             ScatterOut sc, CodesOut co,
                             const int* kc_off = nullptr, const int* kc_list = nullptr)
{
  using TypeAB = int8_t;
  static_assert(KP % BKC == 0, "BKC must divide KP");
  if (co.codes != nullptr && co.direct == 0) return -7;
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, NJP_MMA, UMMA::Major::K, UMMA::Major::K>{});

  Tensor mA = make_tensor(make_gmem_ptr(A_codes),
      make_layout(make_shape(n_i_pad, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, (int64_t)n_i_pad * KP)));
  Tensor mB = make_tensor(make_gmem_ptr(B_codes),
      make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{})));
  Tensor mM = make_tensor(make_gmem_ptr((float*)nullptr),
      make_layout(make_shape(n_i_pad, Int<NJP_TOT>{}), make_stride(Int<NJP_TOT>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));

  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(Int<128>{}, Int<BKC>{}));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}));
  using SwAtom = cute::conditional_t<(BKC % 128 == 0),
                                     UMMA::Layout_K_SW128_Atom<TypeAB>,
                                     UMMA::Layout_K_SW64_Atom<TypeAB>>;
  auto sA_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_A);
  auto sB_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_B);
  auto sA_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<K_DIG>{}));
  auto sB_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_B, Int<K_DIG>{}));

  static auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                                         make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                                         make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static const int8_t* ck_a = A_codes;
  static const int8_t* ck_b = B_codes;
  static int ck_n = n_i_pad;
  if (ck_a != A_codes || ck_b != B_codes || ck_n != n_i_pad) {
    tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                               make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                               make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    ck_a = A_codes; ck_b = B_codes; ck_n = n_i_pad;
  }
  using AtomA = decltype(tma_atom_A);
  using AtomB = decltype(tma_atom_B);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));

  using SMEM = G1KcShared<TypeAB, decltype(sA_layout), decltype(sB_layout), NST>;
  int smemBytes = sizeof(SMEM);
  int n_kc = KP / BKC;

  constexpr int N_JT_C = NJP_TOT / NJP_MMA;
  int n_tiles = N_JT_C * (n_i_pad / 128);
  int n_ctas = g1_sm_count();
  if (n_ctas > n_tiles) n_ctas = n_tiles;
  dim3 dimBlock(128), dimCluster(1, 1, 1);
  dim3 dimGrid((unsigned)n_ctas, 1);

  auto* kernel_ptr = &g1_kc_persist_device<NJP_MMA, NST, BKC, SMEM,
                                           decltype(sA_layout3), decltype(sB_layout3),
                                           decltype(mA_tma), decltype(mB_tma),
                                           decltype(mM), decltype(mcM), decltype(tiled_mma),
                                           AtomA, AtomB>;
  if (cudaFuncSetAttribute((void const*)kernel_ptr,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes)
      != cudaSuccess)
    return -4;
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  auto st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kernel_ptr, mA_tma, mB_tma, mM, mcM, tiled_mma,
      tma_atom_A, tma_atom_B, sa, sb, w, sc, co, n_kc, N_JT_C, n_tiles,
      kc_off, kc_list);
  return st == cutlass::Status::kSuccess ? 0 : -1;
}

// ╔══════════════════════════════════════════════════════════════════════════╗


// ╚══════════════════════════════════════════════════════════════════════════╝
template <int NJP_MMA, int NST, int BKC, class SharedStorage,
          class ASmem3, class BSmem3,
          class ATensor, class BTensor, class MTensor, class CoordTensor,
          class TiledMMA, class TmaAtomA, class TmaAtomB>
__global__ static void
g1_kc_persist2_device(ATensor mA_tma, BTensor mB_tma, MTensor mM, CoordTensor mcM,
                      TiledMMA tiled_mma,
                      CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
                      CUTE_GRID_CONSTANT TmaAtomB const tma_atom_B,
                      ScaleT const* __restrict__ sa,
                      ScaleT const* __restrict__ sb,
                      ScaleT const* __restrict__ w,
                      ScatterOut scatter, CodesOut codes,
                      int n_kc, int n_jt, int n_tiles,
                      const int* __restrict__ kc_off, const int* __restrict__ kc_list)
{
  extern __shared__ char shared_memory[];
  SharedStorage& ss = *reinterpret_cast<SharedStorage*>(shared_memory);
  ThrMMA cta_mma = tiled_mma.get_slice(Int<0>{});
  Tensor tCsA3 = make_tensor(ss.tensor_sA(0, 0).data(), ASmem3{});
  Tensor tCsB3 = make_tensor(ss.tensor_sB(0, 0).data(), BSmem3{});
  uint32_t elect_one_thr = cute::elect_one_sync();
  uint32_t elect_one_warp = (threadIdx.x / 32 == 0);

  using TmemAllocator = cute::TMEM::Allocator1Sm;
  TmemAllocator tmem_allocator{};
  if (elect_one_warp) tmem_allocator.allocate(G1_TMEM_COLS, &ss.tmem_base_ptr);
  __syncthreads();
  uint32_t tmem_base = ss.tmem_base_ptr;
  constexpr int BUF_COLS = N_T * NJP_MMA;

  if (elect_one_warp && elect_one_thr) {
    CUTE_UNROLL
    for (int st = 0; st < NST; ++st) {
      cute::initialize_barrier(ss.mma_barrier[st], 1);
      cute::initialize_barrier(ss.tma_barrier[st], 1);
    }
  }
  int mma_phase[NST] = {}, tma_phase[NST] = {};
  bool mma_pend[NST] = {};
  __syncthreads();

  Tensor gM0 = local_tile(mM, make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(0, 0));
  Tensor tCgM0 = cta_mma.partition_C(gM0);
  Tensor tCtAcc = cta_mma.make_fragment_C(tCgM0);
  bool t_init[2][N_T];

  auto nkc_of_tile = [&](int tile) {
    int rb = tile / n_jt;
    return kc_off ? (kc_off[rb + 1] - kc_off[rb]) : n_kc;
  };

  auto issue_for = [&](int tile, int ikc, int st) {
    if (elect_one_warp && elect_one_thr) {
      int rb = tile / n_jt, jt = tile - (tile / n_jt) * n_jt;
      Tensor gA = local_tile(mA_tma, make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}),
                             make_coord(rb, _, 0));
      Tensor gB = local_tile(mB_tma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}),
                             make_coord(jt, _, 0));
      Tensor tCgA = cta_mma.partition_A(gA);
      Tensor tCgB = cta_mma.partition_B(gB);
      auto [tAgA, tAsA0] = tma_partition(tma_atom_A, Int<0>{}, Layout<_1>{},
                                         group_modes<0,4>(tCsA3), group_modes<0,4>(tCgA));
      auto [tBgB, tBsB0] = tma_partition(tma_atom_B, Int<0>{}, Layout<_1>{},
                                         group_modes<0,4>(tCsB3), group_modes<0,4>(tCgB));
      int txb = (size(tAsA0) + size(tBsB0)) * int(sizeof(int8_t));
      cute::set_barrier_transaction_bytes(ss.tma_barrier[st], txb);
      Tensor tAsA_st = make_tensor(ss.tensor_sA(st, 0).data(), layout(tAsA0));
      Tensor tBsB_st = make_tensor(ss.tensor_sB(st, 0).data(), layout(tBsB0));
      int kc = kc_list ? (int)kc_list[kc_off[rb] + ikc] : ikc;
      copy(tma_atom_A.with(ss.tma_barrier[st]), tAgA(_, kc), tAsA_st);
      copy(tma_atom_B.with(ss.tma_barrier[st]), tBgB(_, kc), tBsB_st);
    }
  };

  auto do_mma = [&](int st, int buf) {
    if (elect_one_warp) {
      uint32_t tb = tmem_base + buf * BUF_COLS;
      CUTE_UNROLL
      for (int s = 0; s < K_DIG; ++s) {
        Tensor tCrA = cta_mma.make_fragment_A(ss.tensor_sA(st, s));
        int n_u = (CUT - s + 1 < K_DIG) ? CUT - s + 1 : K_DIG;
        for (int u = 0; u < n_u; ++u) {
          int t = s + u;
          Tensor tCrB = cta_mma.make_fragment_B(ss.tensor_sB(st, u));
          tCtAcc.data() = tb + t * NJP_MMA;
          tiled_mma.accumulate_ = t_init[buf][t] ? UMMA::ScaleOut::One : UMMA::ScaleOut::Zero;
          t_init[buf][t] = true;
          for (int kk = 0; kk < size<2>(tCrA); ++kk) {
            gemm(tiled_mma, tCrA(_,_,kk), tCrB(_,_,kk), tCtAcc);
            tiled_mma.accumulate_ = UMMA::ScaleOut::One;
          }
        }
      }
      cutlass::arch::umma_arrive(&ss.mma_barrier[st]);
    }
    mma_pend[st] = true;
  };


  int i_tile = blockIdx.x, i_kc = 0;
  int i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
  auto issue_skip_empty = [&]() {
    while (i_tile < n_tiles && i_kc >= i_nkc) {
      i_tile += gridDim.x; i_kc = 0;
      i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
    }
  };
  issue_skip_empty();
  int64_t q_issued = 0, q_consumed = 0;
  constexpr int PF_D = (NST >= 2) ? NST - 1 : 1;
  auto try_issue = [&]() {
    if (i_tile >= n_tiles || q_issued >= q_consumed + PF_D) return;
    int st = (int)(q_issued % NST);
    if (mma_pend[st]) {
      cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
      mma_phase[st] ^= 1; mma_pend[st] = false;
    }
    issue_for(i_tile, i_kc, st);
    ++q_issued; ++i_kc;
    issue_skip_empty();
  };
  for (int j = 0; j < PF_D; ++j) try_issue();


  auto mma_tile = [&](int tile, int buf) {
    CUTE_UNROLL
    for (int t = 0; t < N_T; ++t) t_init[buf][t] = false;
    int nkc_eff = nkc_of_tile(tile);
    for (int it = 0; it < nkc_eff; ++it) {
      int st = (int)(q_consumed % NST);
      cute::wait_barrier(ss.tma_barrier[st], tma_phase[st]);
      tma_phase[st] ^= 1;
      do_mma(st, buf);
      ++q_consumed;
      try_issue();
    }
  };
  auto drain_all = [&]() {
    CUTE_UNROLL
    for (int st = 0; st < NST; ++st) {
      if (mma_pend[st]) {
        cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
        mma_phase[st] ^= 1; mma_pend[st] = false;
      }
    }
  };
  auto epi_tile = [&](int tile, int buf) {
    int rb = tile / n_jt, jt = tile - (tile / n_jt) * n_jt;
    Tensor gM  = local_tile(mM,  make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
    Tensor gcM = local_tile(mcM, make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
    Tensor tCgM  = cta_mma.partition_C(gM);
    Tensor tCgcM = cta_mma.partition_C(gcM);
    uint32_t tb = tmem_base + buf * BUF_COLS;

    Tensor tAccE = cta_mma.make_fragment_C(tCgM0);
    tAccE.data() = tb;
    TiledCopy tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b4x{}, tAccE);
    ThrCopy   thr_t2r   = tiled_t2r.get_slice(threadIdx.x);
    Tensor tDgM  = thr_t2r.partition_D(tCgM);
    Tensor tDgcM = thr_t2r.partition_D(tCgcM);
    Tensor tDrAcc = make_tensor<int32_t>(shape(tDgM));
    Tensor tDrM   = make_tensor<MasterT>(shape(tDgM));
    CUTE_UNROLL
    for (int i = 0; i < size(tDrM); ++i) tDrM(i) = MasterT(0);
    for (int t = 0; t < N_T; ++t) {
      tAccE.data() = tb + t * NJP_MMA;
      Tensor tDtAcc_t = thr_t2r.partition_S(tAccE);
      copy(tiled_t2r, tDtAcc_t, tDrAcc);
      MasterT wt = w[t];
      CUTE_UNROLL
      for (int i = 0; i < size(tDrM); ++i)
        tDrM(i) += wt * static_cast<MasterT>(tDrAcc(i));
    }
    if (codes.codes != nullptr) {
      if (codes.direct == 4)      codes_epi_packed(tDrM, tDgcM, sa, sb, codes);
      else if (codes.direct >= 1) codes_epi_direct(tDrM, tDgcM, sa, sb, codes);
    }
  };


  auto epi_overlap = [&](int tile, int buf, int nxt, int nbuf) {
    int rb = tile / n_jt, jt = tile - (tile / n_jt) * n_jt;
    Tensor gM  = local_tile(mM,  make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
    Tensor gcM = local_tile(mcM, make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
    Tensor tCgM  = cta_mma.partition_C(gM);
    Tensor tCgcM = cta_mma.partition_C(gcM);
    uint32_t tb = tmem_base + buf * BUF_COLS;
    Tensor tAccE = cta_mma.make_fragment_C(tCgM0);
    tAccE.data() = tb;
    TiledCopy tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b4x{}, tAccE);
    ThrCopy   thr_t2r   = tiled_t2r.get_slice(threadIdx.x);
    Tensor tDgcM = thr_t2r.partition_D(tCgcM);
    Tensor tDrAcc = make_tensor<int32_t>(shape(thr_t2r.partition_D(tCgM)));
    Tensor tDrM   = make_tensor<MasterT>(shape(thr_t2r.partition_D(tCgM)));
    CUTE_UNROLL
    for (int i = 0; i < size(tDrM); ++i) tDrM(i) = MasterT(0);

    for (int t = 0; t < N_T; ++t) {
      tAccE.data() = tb + t * NJP_MMA;
      Tensor tDtAcc_t = thr_t2r.partition_S(tAccE);
      copy(tiled_t2r, tDtAcc_t, tDrAcc);
      MasterT wt = w[t];
      CUTE_UNROLL
      for (int i = 0; i < size(tDrM); ++i)
        tDrM(i) += wt * static_cast<MasterT>(tDrAcc(i));
    }

    if (nxt >= 0) mma_tile(nxt, nbuf);

    if (codes.codes != nullptr) {
      if (codes.direct == 4)      codes_epi_packed(tDrM, tDgcM, sa, sb, codes);
      else if (codes.direct >= 1) codes_epi_direct(tDrM, tDgcM, sa, sb, codes);
    }
  };

#if defined(G1_P2_SEQ)
  for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
    if (nkc_of_tile(tile) <= 0) continue;
    int buf = tile & 1;
    mma_tile(tile, buf);
    drain_all();
    for (int j = 0; j < PF_D; ++j) try_issue();
    epi_tile(tile, buf);
    __syncthreads();
  }
#else


  int cur = blockIdx.x;
  while (cur < n_tiles && nkc_of_tile(cur) <= 0) cur += gridDim.x;
  if (cur < n_tiles) mma_tile(cur, cur & 1);
  while (cur < n_tiles) {
    drain_all();
    int nxt = cur + gridDim.x;
    while (nxt < n_tiles && nkc_of_tile(nxt) <= 0) nxt += gridDim.x;
    for (int j = 0; j < PF_D; ++j) try_issue();
    epi_overlap(cur, cur & 1, (nxt < n_tiles ? nxt : -1), nxt & 1);
    __syncthreads();
    cur = nxt;
  }
#endif
  __syncthreads();
  if (elect_one_warp) {
    tmem_allocator.release_allocation_lock();
    tmem_allocator.free(tmem_base, G1_TMEM_COLS);
  }
}


template <int KP, int NJP_TOT, int NJP_MMA, int NST = 2, int BKC = 128>
static int g1_kc_persist2_run(cudaStream_t stream, const int8_t* A_codes, const int8_t* B_codes,
                              const ScaleT* sa, const ScaleT* sb, const ScaleT* w,
                              int n_i_pad, int n_i_real, int nao, int naux, int nocc,
                              ScatterOut sc, CodesOut co,
                              const int* kc_off = nullptr, const int* kc_list = nullptr)
{
  using TypeAB = int8_t;
  static_assert(KP % BKC == 0, "BKC must divide KP");
  static_assert(N_T * NJP_MMA * 2 <= 512, "persist2 TMEM double-buffer requires N_T * NJP * 2 <= 512");
  if (co.codes != nullptr && co.direct == 0) return -7;
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, NJP_MMA, UMMA::Major::K, UMMA::Major::K>{});
  Tensor mA = make_tensor(make_gmem_ptr(A_codes),
      make_layout(make_shape(n_i_pad, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, (int64_t)n_i_pad * KP)));
  Tensor mB = make_tensor(make_gmem_ptr(B_codes),
      make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{})));
  Tensor mM = make_tensor(make_gmem_ptr((float*)nullptr),
      make_layout(make_shape(n_i_pad, Int<NJP_TOT>{}), make_stride(Int<NJP_TOT>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));
  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(Int<128>{}, Int<BKC>{}));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}));
  using SwAtom = cute::conditional_t<(BKC % 128 == 0),
                                     UMMA::Layout_K_SW128_Atom<TypeAB>,
                                     UMMA::Layout_K_SW64_Atom<TypeAB>>;
  auto sA_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_A);
  auto sB_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_B);
  auto sA_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<K_DIG>{}));
  auto sB_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_B, Int<K_DIG>{}));
  static auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                                         make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                                         make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static const int8_t* ck_a = A_codes;
  static const int8_t* ck_b = B_codes;
  static int ck_n = n_i_pad;
  if (ck_a != A_codes || ck_b != B_codes || ck_n != n_i_pad) {
    tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                               make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                               make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    ck_a = A_codes; ck_b = B_codes; ck_n = n_i_pad;
  }
  using AtomA = decltype(tma_atom_A);
  using AtomB = decltype(tma_atom_B);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));
  using SMEM = G1KcShared<TypeAB, decltype(sA_layout), decltype(sB_layout), NST>;
  int smemBytes = sizeof(SMEM);
  int n_kc = KP / BKC;
  constexpr int N_JT_C = NJP_TOT / NJP_MMA;
  int n_tiles = N_JT_C * (n_i_pad / 128);
  int n_ctas = g1_sm_count();
  if (n_ctas > n_tiles) n_ctas = n_tiles;
  dim3 dimBlock(128), dimCluster(1, 1, 1);
  dim3 dimGrid((unsigned)n_ctas, 1);
  auto* kernel_ptr = &g1_kc_persist2_device<NJP_MMA, NST, BKC, SMEM,
                                            decltype(sA_layout3), decltype(sB_layout3),
                                            decltype(mA_tma), decltype(mB_tma),
                                            decltype(mM), decltype(mcM), decltype(tiled_mma),
                                            AtomA, AtomB>;
  if (cudaFuncSetAttribute((void const*)kernel_ptr,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes)
      != cudaSuccess)
    return -4;
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  auto st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kernel_ptr, mA_tma, mB_tma, mM, mcM, tiled_mma,
      tma_atom_A, tma_atom_B, sa, sb, w, sc, co, n_kc, N_JT_C, n_tiles,
      kc_off, kc_list);
  return st == cutlass::Status::kSuccess ? 0 : -1;
}


template <int NJP_MMA, int NST, int BKC, class SharedStorage,
          class ASmem3, class BSmem3,
          class ATensor, class BTensor, class MTensor, class CoordTensor,
          class TiledMMA, class TmaAtomA, class TmaAtomB>
__global__ static void __launch_bounds__(256, 1)
g1_kc_ws_device(ATensor mA_tma, BTensor mB_tma, MTensor mM, CoordTensor mcM,
                TiledMMA tiled_mma,
                CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
                CUTE_GRID_CONSTANT TmaAtomB const tma_atom_B,
                ScaleT const* __restrict__ sa,
                ScaleT const* __restrict__ sb,
                ScaleT const* __restrict__ w,
                ScatterOut scatter, CodesOut codes,
                int n_kc, int n_jt, int n_tiles,
                const int* __restrict__ kc_off, const int* __restrict__ kc_list)
{
  extern __shared__ char shared_memory[];
  SharedStorage& ss = *reinterpret_cast<SharedStorage*>(shared_memory);
  ThrMMA cta_mma = tiled_mma.get_slice(Int<0>{});
  Tensor tCsA3 = make_tensor(ss.tensor_sA(0, 0).data(), ASmem3{});
  Tensor tCsB3 = make_tensor(ss.tensor_sB(0, 0).data(), BSmem3{});
  int wg = threadIdx.x / 128;                 // 0=producer(warp0-3), 1=consumer(warp4-7)
  bool prod_lead = (threadIdx.x == 0);

  using TmemAllocator = cute::TMEM::Allocator1Sm;
  TmemAllocator tmem_allocator{};
  if (threadIdx.x < 32) tmem_allocator.allocate(G1_TMEM_COLS, &ss.tmem_base_ptr);  // producer warp0
  __syncthreads();
  uint32_t tmem_base = ss.tmem_base_ptr;
  constexpr int BUF_COLS = N_T * NJP_MMA;

  if (prod_lead) {
    CUTE_UNROLL
    for (int st = 0; st < NST; ++st) {
      cute::initialize_barrier(ss.mma_barrier[st], 1);
      cute::initialize_barrier(ss.tma_barrier[st], 1);
    }
    cute::initialize_barrier(ss.acc_full[0], 1);    // producer 1 arrive
    cute::initialize_barrier(ss.acc_full[1], 1);
    cute::initialize_barrier(ss.acc_empty[0], 128); // consumer 128 arrive
    cute::initialize_barrier(ss.acc_empty[1], 128);
  }
  __syncthreads();

  Tensor gM0 = local_tile(mM, make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(0, 0));
  Tensor tCgM0 = cta_mma.partition_C(gM0);

  auto nkc_of_tile = [&](int tile) {
    int rb = tile / n_jt;
    return kc_off ? (kc_off[rb + 1] - kc_off[rb]) : n_kc;
  };

  if (wg == 0) {
    // ═══════════════ PRODUCER (tid 0-127): TMA + MMA ═══════════════
    Tensor tCtAcc = cta_mma.make_fragment_C(tCgM0);
    bool t_init[2][N_T];
    int mma_phase[NST] = {}, tma_phase[NST] = {};
    bool mma_pend[NST] = {};

    auto issue_for = [&](int tile, int ikc, int st) {
      if (prod_lead) {
        int rb = tile / n_jt, jt = tile - (tile / n_jt) * n_jt;
        Tensor gA = local_tile(mA_tma, make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}),
                               make_coord(rb, _, 0));
        Tensor gB = local_tile(mB_tma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}),
                               make_coord(jt, _, 0));
        Tensor tCgA = cta_mma.partition_A(gA);
        Tensor tCgB = cta_mma.partition_B(gB);
        auto [tAgA, tAsA0] = tma_partition(tma_atom_A, Int<0>{}, Layout<_1>{},
                                           group_modes<0,4>(tCsA3), group_modes<0,4>(tCgA));
        auto [tBgB, tBsB0] = tma_partition(tma_atom_B, Int<0>{}, Layout<_1>{},
                                           group_modes<0,4>(tCsB3), group_modes<0,4>(tCgB));
        int txb = (size(tAsA0) + size(tBsB0)) * int(sizeof(int8_t));
        cute::set_barrier_transaction_bytes(ss.tma_barrier[st], txb);
        Tensor tAsA_st = make_tensor(ss.tensor_sA(st, 0).data(), layout(tAsA0));
        Tensor tBsB_st = make_tensor(ss.tensor_sB(st, 0).data(), layout(tBsB0));
        int kc = kc_list ? (int)kc_list[kc_off[rb] + ikc] : ikc;
        copy(tma_atom_A.with(ss.tma_barrier[st]), tAgA(_, kc), tAsA_st);
        copy(tma_atom_B.with(ss.tma_barrier[st]), tBgB(_, kc), tBsB_st);
      }
    };
    auto do_mma = [&](int st, int buf) {
      if (threadIdx.x < 32) {
        uint32_t tb = tmem_base + buf * BUF_COLS;
        CUTE_UNROLL
        for (int s = 0; s < K_DIG; ++s) {
          Tensor tCrA = cta_mma.make_fragment_A(ss.tensor_sA(st, s));
          int n_u = (CUT - s + 1 < K_DIG) ? CUT - s + 1 : K_DIG;
          for (int u = 0; u < n_u; ++u) {
            int t = s + u;
            Tensor tCrB = cta_mma.make_fragment_B(ss.tensor_sB(st, u));
            tCtAcc.data() = tb + t * NJP_MMA;
            tiled_mma.accumulate_ = t_init[buf][t] ? UMMA::ScaleOut::One : UMMA::ScaleOut::Zero;
            t_init[buf][t] = true;
            for (int kk = 0; kk < size<2>(tCrA); ++kk) {
              gemm(tiled_mma, tCrA(_,_,kk), tCrB(_,_,kk), tCtAcc);
              tiled_mma.accumulate_ = UMMA::ScaleOut::One;
            }
          }
        }
        cutlass::arch::umma_arrive(&ss.mma_barrier[st]);
      }
      mma_pend[st] = true;
    };

    int i_tile = blockIdx.x, i_kc = 0;
    int i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
    auto issue_skip_empty = [&]() {
      while (i_tile < n_tiles && i_kc >= i_nkc) {
        i_tile += gridDim.x; i_kc = 0;
        i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
      }
    };
    issue_skip_empty();
    int64_t q_issued = 0, q_consumed = 0;
    constexpr int PF_D = (NST >= 2) ? NST - 1 : 1;
    auto try_issue = [&]() {
      if (i_tile >= n_tiles || q_issued >= q_consumed + PF_D) return;
      int st = (int)(q_issued % NST);
      if (mma_pend[st]) {
        cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
        mma_phase[st] ^= 1; mma_pend[st] = false;
      }
      issue_for(i_tile, i_kc, st);
      ++q_issued; ++i_kc;
      issue_skip_empty();
    };
    for (int j = 0; j < PF_D; ++j) try_issue();

    auto mma_tile = [&](int tile, int buf) {
      CUTE_UNROLL
      for (int t = 0; t < N_T; ++t) t_init[buf][t] = false;
      int nkc_eff = nkc_of_tile(tile);
      for (int it = 0; it < nkc_eff; ++it) {
        int st = (int)(q_consumed % NST);
        cute::wait_barrier(ss.tma_barrier[st], tma_phase[st]);
        tma_phase[st] ^= 1;
        do_mma(st, buf);
        ++q_consumed;
        try_issue();
      }
    };
    auto drain_all = [&]() {
      CUTE_UNROLL
      for (int st = 0; st < NST; ++st) {
        if (mma_pend[st]) {
          cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
          mma_phase[st] ^= 1; mma_pend[st] = false;
        }
      }
    };

    int acc_empty_phase[2] = {};
    bool first_use[2] = {true, true};
    int last_of[2] = {-1, -1};
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
      if (nkc_of_tile(tile) <= 0) continue;
      int buf = (tile / gridDim.x) & 1;
      if (!first_use[buf]) {
        cute::wait_barrier(ss.acc_empty[buf], acc_empty_phase[buf]);
        acc_empty_phase[buf] ^= 1;
      }
      first_use[buf] = false;
      mma_tile(tile, buf);
      drain_all();
      if (prod_lead) cute::arrive_barrier(ss.acc_full[buf]);
      last_of[buf] = tile;
    }

    for (int b = 0; b < 2; ++b) {
      if (last_of[b] >= 0) {
        cute::wait_barrier(ss.acc_empty[b], acc_empty_phase[b]);
        acc_empty_phase[b] ^= 1;
      }
    }
    if (threadIdx.x < 32) {
      tmem_allocator.release_allocation_lock();
      tmem_allocator.free(tmem_base, G1_TMEM_COLS);
    }
  } else {
    // ═══════════════ CONSUMER (tid 128-255): epilogue ═══════════════
    Tensor tAccE = cta_mma.make_fragment_C(tCgM0);
    tAccE.data() = tmem_base;
    TiledCopy tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b4x{}, tAccE);
    ThrCopy   thr_t2r   = tiled_t2r.get_slice(threadIdx.x - 128);
    int acc_full_phase[2] = {};
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
      if (nkc_of_tile(tile) <= 0) continue;
      int buf = (tile / gridDim.x) & 1;
      cute::wait_barrier(ss.acc_full[buf], acc_full_phase[buf]);
      acc_full_phase[buf] ^= 1;
      int rb = tile / n_jt, jt = tile - (tile / n_jt) * n_jt;
      Tensor gM  = local_tile(mM,  make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
      Tensor gcM = local_tile(mcM, make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
      Tensor tCgM  = cta_mma.partition_C(gM);
      Tensor tCgcM = cta_mma.partition_C(gcM);
      uint32_t tb = tmem_base + buf * BUF_COLS;
      Tensor tDgcM = thr_t2r.partition_D(tCgcM);
      Tensor tDrAcc = make_tensor<int32_t>(shape(thr_t2r.partition_D(tCgM)));
      Tensor tDrM   = make_tensor<MasterT>(shape(thr_t2r.partition_D(tCgM)));
      CUTE_UNROLL
      for (int i = 0; i < size(tDrM); ++i) tDrM(i) = MasterT(0);
      for (int t = 0; t < N_T; ++t) {
        tAccE.data() = tb + t * NJP_MMA;
        Tensor tDtAcc_t = thr_t2r.partition_S(tAccE);
        copy(tiled_t2r, tDtAcc_t, tDrAcc);
        MasterT wt = w[t];
        CUTE_UNROLL
        for (int i = 0; i < size(tDrM); ++i)
          tDrM(i) += wt * static_cast<MasterT>(tDrAcc(i));
      }
      cutlass::arch::fence_view_async_tmem_load();
      cute::arrive_barrier(ss.acc_empty[buf]);
      if (codes.codes != nullptr) {
        if (codes.direct == 4)      codes_epi_packed(tDrM, tDgcM, sa, sb, codes);
        else if (codes.direct >= 1) codes_epi_direct(tDrM, tDgcM, sa, sb, codes);
      }
    }
  }
}


template <int KP, int NJP_TOT, int NJP_MMA, int NST = 2, int BKC = 128>
static int g1_kc_ws_run(cudaStream_t stream, const int8_t* A_codes, const int8_t* B_codes,
                        const ScaleT* sa, const ScaleT* sb, const ScaleT* w,
                        int n_i_pad, int n_i_real, int nao, int naux, int nocc,
                        ScatterOut sc, CodesOut co,
                        const int* kc_off = nullptr, const int* kc_list = nullptr)
{
  using TypeAB = int8_t;
  static_assert(KP % BKC == 0, "BKC must divide KP");
  static_assert(N_T * NJP_MMA * 2 <= 512, "ws TMEM double-buffer requires N_T * NJP * 2 <= 512");
  if (co.codes != nullptr && co.direct == 0) return -7;
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, NJP_MMA, UMMA::Major::K, UMMA::Major::K>{});
  Tensor mA = make_tensor(make_gmem_ptr(A_codes),
      make_layout(make_shape(n_i_pad, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, (int64_t)n_i_pad * KP)));
  Tensor mB = make_tensor(make_gmem_ptr(B_codes),
      make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{})));
  Tensor mM = make_tensor(make_gmem_ptr((float*)nullptr),
      make_layout(make_shape(n_i_pad, Int<NJP_TOT>{}), make_stride(Int<NJP_TOT>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));
  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(Int<128>{}, Int<BKC>{}));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}));
  using SwAtom = cute::conditional_t<(BKC % 128 == 0),
                                     UMMA::Layout_K_SW128_Atom<TypeAB>,
                                     UMMA::Layout_K_SW64_Atom<TypeAB>>;
  auto sA_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_A);
  auto sB_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_B);
  auto sA_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<K_DIG>{}));
  auto sB_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_B, Int<K_DIG>{}));
  static auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                                         make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                                         make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static const int8_t* ck_a = A_codes;
  static const int8_t* ck_b = B_codes;
  static int ck_n = n_i_pad;
  if (ck_a != A_codes || ck_b != B_codes || ck_n != n_i_pad) {
    tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                               make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                               make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    ck_a = A_codes; ck_b = B_codes; ck_n = n_i_pad;
  }
  using AtomA = decltype(tma_atom_A);
  using AtomB = decltype(tma_atom_B);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));
  using SMEM = G1KcShared<TypeAB, decltype(sA_layout), decltype(sB_layout), NST>;
  int smemBytes = sizeof(SMEM);
  int n_kc = KP / BKC;
  constexpr int N_JT_C = NJP_TOT / NJP_MMA;
  int n_tiles = N_JT_C * (n_i_pad / 128);
  int n_ctas = g1_sm_count();
  if (n_ctas > n_tiles) n_ctas = n_tiles;
  dim3 dimBlock(256), dimCluster(1, 1, 1);
  dim3 dimGrid((unsigned)n_ctas, 1);
  auto* kernel_ptr = &g1_kc_ws_device<NJP_MMA, NST, BKC, SMEM,
                                       decltype(sA_layout3), decltype(sB_layout3),
                                       decltype(mA_tma), decltype(mB_tma),
                                       decltype(mM), decltype(mcM), decltype(tiled_mma),
                                       AtomA, AtomB>;
  if (cudaFuncSetAttribute((void const*)kernel_ptr,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes)
      != cudaSuccess)
    return -4;
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  auto st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kernel_ptr, mA_tma, mB_tma, mM, mcM, tiled_mma,
      tma_atom_A, tma_atom_B, sa, sb, w, sc, co, n_kc, N_JT_C, n_tiles,
      kc_off, kc_list);
  return st == cutlass::Status::kSuccess ? 0 : -1;
}


template <int NJP_MMA, int NST, int BKC, class SharedStorage,
          class ASmem3, class BSmem3, class ASmem1,
          class ATensor, class BTensor, class ATensor1,
          class MTensor, class CoordTensor,
          class TiledMMA, class TmaAtomA, class TmaAtomB, class TmaAtomA1,
          bool UNPACK = false,


          bool TRIDIR = false,


          bool BDIR = false,


          bool BG4 = false>
__global__ static void __launch_bounds__(256, G1_WS3_MINBLK)
g1_kc_ws3_device(ATensor mA_tma, BTensor mB_tma, ATensor1 mA_tma1,
                 MTensor mM, CoordTensor mcM,
                 TiledMMA tiled_mma,
                 CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
                 CUTE_GRID_CONSTANT TmaAtomB const tma_atom_B,
                 CUTE_GRID_CONSTANT TmaAtomA1 const tma_atom_A1,
                 ScaleT const* __restrict__ sa,
                 ScaleT const* __restrict__ sb,
                 ScaleT const* __restrict__ w,
                 ScatterOut scatter, CodesOut codes,
                 int n_kc, int n_jt, int n_tiles,
                 const int* __restrict__ kc_off, const int* __restrict__ kc_list,
                 const unsigned char* __restrict__ adig_mask,
                 int n_mb,

                 const int8_t* __restrict__ codes_coo,
                 const int16_t* __restrict__ coo_loc,
                 const int* __restrict__ tile_ptr,
                 int64_t coo_nnz, int coo_naux,

                 const int8_t* __restrict__ tri,     // (K_DIG, npair, lstride) pair-major
                 const int* __restrict__ gpid,
                 int64_t tri_npair, int tri_lstride, int tri_l0, int tri_lvalid,
                 int tri_kp,

                 const int8_t* __restrict__ bcT,   // (K_DIG, Kp_nu, NJP_TOT) ν-major
                 int bc_kpnu, int bc_njp_tot,


                 const int* __restrict__ bgpad, const int8_t* __restrict__ bcmask,

                 CUTE_GRID_CONSTANT CUtensorMap const bcT_map)
{
  extern __shared__ char shared_memory[];
  SharedStorage& ss = *reinterpret_cast<SharedStorage*>(shared_memory);
  ThrMMA cta_mma = tiled_mma.get_slice(Int<0>{});
  Tensor tCsA3 = make_tensor(ss.tensor_sA(0, 0).data(), ASmem3{});
  Tensor tCsB3 = make_tensor(ss.tensor_sB(0, 0).data(), BSmem3{});
  Tensor tCsA1 = make_tensor(ss.tensor_sA(0, 0).data(), ASmem1{});
  int warp = threadIdx.x / 32;

  using TmemAllocator = cute::TMEM::Allocator1Sm;
  TmemAllocator tmem_allocator{};
  if (threadIdx.x < 32) tmem_allocator.allocate(G1_TMEM_COLS, &ss.tmem_base_ptr);
#if G1_WS3_GRID_OCC >= 2


  if (threadIdx.x < 32) tmem_allocator.release_allocation_lock();
#endif
#if defined(G1_OCC_PROBE)


  if (threadIdx.x == 0) {
    unsigned sm = g1_smid();
    int live = atomicAdd(&g1_occ_live[sm], 1) + 1;
    atomicMax(&g1_occ_max[sm], live);
  }
#endif
  __syncthreads();
  uint32_t tmem_base = ss.tmem_base_ptr;
  constexpr int BUF_COLS = N_T * NJP_MMA;


#if defined(G1_SBUF)
  constexpr bool DBUF = false;
  static_assert(N_T * NJP_MMA <= 256, "G1_SBUF single-buffer requires N_T * NJP_MMA <= 256 (256-column alloc)");
#else
  constexpr bool DBUF = (N_T * NJP_MMA * 2 <= 512);
#endif


  static_assert((DBUF ? 2 : 1) * BUF_COLS <= G1_TMEM_COLS,
                "ws3 TMEM: (DBUF?2:1)·N_T·NJP ≤ G1_TMEM_COLS");

  if (threadIdx.x == 0) {
    CUTE_UNROLL
    for (int st = 0; st < NST; ++st) {
      cute::initialize_barrier(ss.mma_barrier[st], 1);


      constexpr int G1_GTHR_N = TRIDIR ? (BDIR ? 96 : 64) : 0;
      constexpr int TMA_ARR = TRIDIR ? (G1_GTHR_N + (BDIR ? 0 : 1))
                                     : (UNPACK ? 3 : 1);
      cute::initialize_barrier(ss.tma_barrier[st], TMA_ARR);
    }
    cute::initialize_barrier(ss.acc_full[0], 1);
    cute::initialize_barrier(ss.acc_full[1], 1);
    cute::initialize_barrier(ss.acc_empty[0], 128);
    cute::initialize_barrier(ss.acc_empty[1], 128);
  }
  __syncthreads();


  Tensor gM0 = local_tile(mM, make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(0, 0));
  Tensor tCgM0 = cta_mma.partition_C(gM0);

  auto nkc_of_tile = [&](int tile) {
    int rb = tile / n_jt;
    return kc_off ? (kc_off[rb + 1] - kc_off[rb]) : n_kc;
  };

  if (!BDIR && warp == 0) {

    int mma_phase[NST] = {};
    bool mma_pend[NST] = {};
    int i_tile = blockIdx.x, i_kc = 0;
    int i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
    auto skip_empty = [&]() {
      while (i_tile < n_tiles && i_kc >= i_nkc) {
        i_tile += gridDim.x; i_kc = 0;
        i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
      }
    };
    skip_empty();
    int64_t q = 0;
    while (i_tile < n_tiles) {
      int st = (int)(q % NST);
      if (mma_pend[st]) {
        cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
        mma_phase[st] ^= 1; mma_pend[st] = false;
      }
      if (threadIdx.x == 0) {
        int rb = i_tile / n_jt, jt = i_tile - (i_tile / n_jt) * n_jt;


        auto coordB = [&] {
#if defined(G1_ELL_NOMB)
          if constexpr (cute::rank_v<BTensor> == 4) return make_coord(jt, _, 0, 0);
#elif defined(G1_MU_MAJOR)
          if constexpr (cute::rank_v<BTensor> == 4)
            return make_coord(jt, _, 0, rb / ((n_tiles / n_jt) / n_mb));
#else
          if constexpr (cute::rank_v<BTensor> == 4) return make_coord(jt, _, 0, rb % n_mb);
#endif
          else return make_coord(jt, _, 0);
        }();
        Tensor gB = local_tile(mB_tma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}),
                               coordB);
        Tensor tCgB = cta_mma.partition_B(gB);
        auto [tBgB, tBsB0] = tma_partition(tma_atom_B, Int<0>{}, Layout<_1>{},
                                           group_modes<0,4>(tCsB3), group_modes<0,4>(tCgB));
        Tensor tBsB_st = make_tensor(ss.tensor_sB(st, 0).data(), layout(tBsB0));
        int kc = kc_list ? (int)kc_list[kc_off[rb] + i_kc] : i_kc;
        constexpr unsigned FULLM = AMASK_ALL;

        unsigned mb_i = (adig_mask ? (adig_mask[(int64_t)rb * n_kc + kc] & FULLM) : FULLM)
                        & AMASK_USE;
        if constexpr (UNPACK || TRIDIR) {

          cute::set_barrier_transaction_bytes(ss.tma_barrier[st],
              (int)size(tBsB0) * (int)sizeof(int8_t));
        } else if (mb_i == FULLM) {

          Tensor gA = local_tile(mA_tma, make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}),
                                 make_coord(rb, _, 0));
          Tensor tCgA = cta_mma.partition_A(gA);
          auto [tAgA, tAsA0] = tma_partition(tma_atom_A, Int<0>{}, Layout<_1>{},
                                             group_modes<0,4>(tCsA3), group_modes<0,4>(tCgA));
          int txb = (size(tAsA0) + size(tBsB0)) * int(sizeof(int8_t));
          cute::set_barrier_transaction_bytes(ss.tma_barrier[st], txb);
          Tensor tAsA_st = make_tensor(ss.tensor_sA(st, 0).data(), layout(tAsA0));
          copy(tma_atom_A.with(ss.tma_barrier[st]), tAgA(_, kc), tAsA_st);
        } else {

          Tensor gA1 = local_tile(mA_tma1, make_shape(Int<128>{}, Int<BKC>{}, Int<1>{}),
                                  make_coord(rb, _, _));
          Tensor tCgA1 = cta_mma.partition_A(gA1);
          auto [tAgA1, tAsA1] = tma_partition(tma_atom_A1, Int<0>{}, Layout<_1>{},
                                              group_modes<0,4>(tCsA1), group_modes<0,4>(tCgA1));
          int txb = __popc(mb_i) * (int)size(tAsA1) + (int)size(tBsB0);
          cute::set_barrier_transaction_bytes(ss.tma_barrier[st], txb);
          CUTE_UNROLL
          for (int s = 0; s < K_DIG; ++s) {
            if (!((mb_i >> s) & 1u)) continue;
            Tensor tAsA_s = make_tensor(ss.tensor_sA(st, s).data(), layout(tAsA1));
            copy(tma_atom_A1.with(ss.tma_barrier[st]), tAgA1(_, kc, s), tAsA_s);
          }
        }
        if constexpr (BG4) {


          const int rb2 = i_tile / n_jt, jt2 = i_tile - rb2 * n_jt;
          const int nb2 = (n_tiles / n_jt) / n_mb;
          const int mu2 = rb2 / nb2;
          int8_t* bbase = (int8_t*)cute::raw_pointer_cast(ss.tensor_sB(st, 0).data());
          const int64_t plane_sm = (int64_t)NJP_MMA * BKC;
          CUTE_UNROLL
          for (int p = 0; p < K_DIG; ++p) {
            CUTE_UNROLL
            for (int g = 0; g < BKC / 4; ++g) {
              const int w0 = kc * BKC + g * 4;
              const int64_t base_i = (int64_t)mu2 * tri_kp + w0;
              int v[4];
              CUTE_UNROLL
              for (int j = 0; j < 4; ++j) {
                const int nu = bgpad[base_i + j];
                v[j] = bcmask[base_i + j] ? (p * bc_kpnu + nu)
                                          : K_DIG * bc_kpnu;
              }
              SM100_TMA_LOAD_2D_GATHER4::copy(
                  &bcT_map, &ss.tma_barrier[st],
                  static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_NORMAL),
                  bbase + p * plane_sm + (int64_t)g * 4 * NJP_MMA,
                  jt2 * NJP_MMA, v[0], v[1], v[2], v[3]);
            }
          }
        } else {
          copy(tma_atom_B.with(ss.tma_barrier[st]), tBgB(_, kc), tBsB_st);
        }
      }
      mma_pend[st] = true;
      ++q; ++i_kc; skip_empty();
    }
  } else if (warp == 1) {

    Tensor tCtAcc = cta_mma.make_fragment_C(tCgM0);
    bool t_init[2][N_T];
    int tma_phase[NST] = {}, mma_phase[NST] = {};
    bool mma_pend[NST] = {};
    int acc_empty_phase[2] = {};
    bool first_use[2] = {true, true};
    int64_t q = 0;
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
      int nkc_eff = nkc_of_tile(tile);
      if (nkc_eff <= 0) continue;


      int buf = DBUF ? ((tile / gridDim.x) & 1) : 0;
      if (!first_use[buf]) {
        cute::wait_barrier(ss.acc_empty[buf], acc_empty_phase[buf]);
        acc_empty_phase[buf] ^= 1;
      }
      first_use[buf] = false;
      CUTE_UNROLL
      for (int t = 0; t < N_T; ++t) t_init[buf][t] = false;
      for (int it = 0; it < nkc_eff; ++it) {
        int st = (int)(q % NST);
        cute::wait_barrier(ss.tma_barrier[st], tma_phase[st]);
        tma_phase[st] ^= 1;
        if (mma_pend[st]) {
          cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
          mma_phase[st] ^= 1; mma_pend[st] = false;
        }
        unsigned mb = AMASK_USE;
        if (adig_mask != nullptr) {
          int rb_m = tile / n_jt;
          int kc_m = kc_list ? (int)kc_list[kc_off[rb_m] + it] : it;
          mb = adig_mask[(int64_t)rb_m * n_kc + kc_m] & AMASK_USE;
        }
        uint32_t tb = tmem_base + buf * BUF_COLS;
        CUTE_UNROLL
        for (int s = 0; s < K_DIG; ++s) {
          if (!((mb >> s) & 1u)) continue;
          Tensor tCrA = cta_mma.make_fragment_A(ss.tensor_sA(st, s));
          int n_u = (CUT - s + 1 < K_DIG) ? CUT - s + 1 : K_DIG;

          int u0 = (SKIP_B0 == 1 || (SKIP_B0 == 2 && s >= K_DIG - 2)) ? 1 : 0;
          for (int u = u0; u < n_u; ++u) {
            int t = s + u;
            Tensor tCrB = cta_mma.make_fragment_B(ss.tensor_sB(st, u));
            tCtAcc.data() = tb + t * NJP_MMA;
            tiled_mma.accumulate_ = t_init[buf][t] ? UMMA::ScaleOut::One : UMMA::ScaleOut::Zero;
            t_init[buf][t] = true;
            for (int kk = 0; kk < size<2>(tCrA); ++kk) {
              gemm(tiled_mma, tCrA(_,_,kk), tCrB(_,_,kk), tCtAcc);
              tiled_mma.accumulate_ = UMMA::ScaleOut::One;
            }
          }
        }
        cutlass::arch::umma_arrive(&ss.mma_barrier[st]);
        mma_pend[st] = true;
        ++q;
      }
      CUTE_UNROLL
      for (int st = 0; st < NST; ++st) {
        if (mma_pend[st]) {
          cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
          mma_phase[st] ^= 1; mma_pend[st] = false;
        }
      }
      if (threadIdx.x == 32) {
        unsigned tv = 0;
        CUTE_UNROLL
        for (int t = 0; t < N_T; ++t) if (t_init[buf][t]) tv |= 1u << t;
        ss.t_valid[buf] = (unsigned char)tv;
        cute::arrive_barrier(ss.acc_full[buf]);
      }
    }
  } else if (TRIDIR && (warp == 2 || warp == 3 || (BDIR && warp == 0))) {


    //   A[m=l][k=w] = tri[s·npair·lstride + (gpid[μ][w]−1)·lstride + l0 + l_tile·128 + m]


    auto sw2dA = cute::tile_to_shape(UMMA::Layout_MN_SW128_Atom<int8_t>{},
                                     make_shape(Int<128>{}, Int<BKC>{}));
    constexpr int NU_A = BKC * 2;
    const int lane = (int)(threadIdx.x % 32);

    const int gtid = BDIR ? ((warp == 0 ? 0 : warp - 1) * 32 + lane)
                          : ((warp - 2) * 32 + lane);
    constexpr int GTHR = BDIR ? 96 : 64;

    static_assert(!BDIR || (NJP_MMA % 64 == 0), "BDIR requires NJP_MMA % 64 == 0");
    constexpr int UB = BDIR ? (NJP_MMA / 64) : 0;
    constexpr int NU_B = BKC * (UB > 0 ? UB : 1);
    int mma_phase[NST] = {};
    bool mma_pend[NST] = {};
    int i_tile = blockIdx.x, i_kc = 0;
    int i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
    auto skip_empty = [&]() {
      while (i_tile < n_tiles && i_kc >= i_nkc) {
        i_tile += gridDim.x; i_kc = 0;
        i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
      }
    };
    skip_empty();

    const int nb = (n_tiles / n_jt) / n_mb;
    int64_t q = 0;
    while (i_tile < n_tiles) {
      int st = (int)(q % NST);
      if (mma_pend[st]) {
        cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
        mma_phase[st] ^= 1; mma_pend[st] = false;
      }
      int rb = i_tile / n_jt;
      int mu = rb / nb, l_tile = rb - mu * nb;
      int kc = kc_list ? (int)kc_list[kc_off[rb] + i_kc] : i_kc;

      int nv = tri_lvalid - (tri_l0 + l_tile * 128);
      nv = (nv < 0) ? 0 : ((nv > 128) ? 128 : nv);
      const int64_t plane_stride = tri_npair * (int64_t)tri_lstride;


      for (int u = gtid; u < NU_A; u += GTHR) {
        const int w = u >> 1, half = u & 1;
        const int gw = kc * BKC + w;
        const int _lid = (int)(threadIdx.x & 31);
        int _pl = 0;
        if ((u & 1) == 0) {
          if (gpid != nullptr) {
            _pl = gpid[(int64_t)mu * tri_kp + gw];
          } else if (gw < n_mb) {
            // Dense native slice: the AO lower-triangle pair map and BDIR
            // coefficient map are analytic.  Avoid two persistent [nao,KP]
            // int32 tables, which dominate device memory in stream tiers.
            const int hi = mu > gw ? mu : gw;
            const int lo = mu > gw ? gw : mu;
            _pl = hi * (hi + 1) / 2 + lo + 1;
          }
        }
        const int pid = __shfl_sync(0xffffffffu, _pl, _lid & ~1);
        const int m0 = half * 64;
        if (pid && m0 + 64 <= nv) {
#if defined(G1_GATHER_FIXED)
          const int8_t* src0 = tri;
#else
          const int8_t* src0 = tri + (int64_t)(pid - 1) * tri_lstride
                             + (int64_t)(tri_l0 + l_tile * 128 + m0);
#endif
          CUTE_UNROLL
          for (int p = 0; p < K_DIG; ++p) {
            Tensor sA = make_tensor(
                make_smem_ptr(cute::raw_pointer_cast(ss.tensor_sA(st, p).data())), sw2dA);
            const int8_t* src = src0 + (int64_t)p * plane_stride;
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j)
              g1_cp_async16(&sA(m0 + j * 16, w), src + j * 16);
          }
        } else if (pid && m0 < nv) {
          CUTE_UNROLL
          for (int p = 0; p < K_DIG; ++p) {
            Tensor sA = make_tensor(
                make_smem_ptr(cute::raw_pointer_cast(ss.tensor_sA(st, p).data())), sw2dA);
            const int8_t* src = tri + (int64_t)p * plane_stride
                              + (int64_t)(pid - 1) * tri_lstride
                              + (int64_t)(tri_l0 + l_tile * 128 + m0);
            for (int j = 0; j < 64; ++j)
              sA(m0 + j, w) = (m0 + j < nv) ? src[j] : (int8_t)0;
          }
        } else {
          CUTE_UNROLL
          for (int p = 0; p < K_DIG; ++p) {
            Tensor sA = make_tensor(
                make_smem_ptr(cute::raw_pointer_cast(ss.tensor_sA(st, p).data())), sw2dA);
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j)
              *reinterpret_cast<int4*>(&sA(m0 + j * 16, w)) = make_int4(0, 0, 0, 0);
          }
        }
      }
      if constexpr (BDIR) {


        const int jt = i_tile - (i_tile / n_jt) * n_jt;
        const int64_t bplane = (int64_t)bc_kpnu * bc_njp_tot;


        using SwAtomBg = cute::conditional_t<(NJP_MMA % 128 == 0),
                                             UMMA::Layout_MN_SW128_Atom<int8_t>,
                                             UMMA::Layout_MN_SW64_Atom<int8_t>>;
        auto sw2dB = cute::tile_to_shape(SwAtomBg{}, make_shape(Int<NJP_MMA>{}, Int<BKC>{}));


        for (int u = gtid; u < NU_B; u += GTHR) {
          const int w = (UB > 1) ? (u / UB) : u;
          const int sub = (UB > 1) ? (u - w * UB) : 0;
          const int gw = kc * BKC + w;
          const int64_t gidx = (int64_t)mu * tri_kp + gw;


          const int nu1 = bgpad != nullptr
              ? bgpad[gidx] : (gw < n_mb ? gw + 1 : 0);
          const int j0 = sub * 64;
          if (nu1) {
#if defined(G1_GATHER_FIXED)
            const int8_t* src0 = bcT;
#else
            const int8_t* src0 = bcT + (int64_t)(nu1 - 1) * bc_njp_tot
                               + (int64_t)jt * NJP_MMA + j0;
#endif
            CUTE_UNROLL
            for (int p = 0; p < K_DIG; ++p) {
              Tensor sB = make_tensor(ss.tensor_sB(st, p).data(), sw2dB);
              const int8_t* src = src0 + (int64_t)p * bplane;
              CUTE_UNROLL
              for (int j = 0; j < 4; ++j)
                g1_cp_async16(&sB(j0 + j * 16, w), src + j * 16);
            }
          } else {
            CUTE_UNROLL
            for (int p = 0; p < K_DIG; ++p) {
              Tensor sB = make_tensor(ss.tensor_sB(st, p).data(), sw2dB);
              CUTE_UNROLL
              for (int j = 0; j < 4; ++j)
                *reinterpret_cast<int4*>(&sB(j0 + j * 16, w)) = make_int4(0, 0, 0, 0);
            }
          }
        }
      }


      __threadfence_block();
      cutlass::arch::cpasync_barrier_arrive_noinc(&ss.tma_barrier[st]);
      mma_pend[st] = true;
      ++q; ++i_kc; skip_empty();
    }
  } else if (UNPACK && (warp == 2 || warp == 3)) {
    // ═════════ UNPACK scatter role (warps 2-3): codes_coo → sA[st] clear+scatter ═════════


    using SwAtomU = cute::conditional_t<(BKC % 128 == 0),
                                        UMMA::Layout_K_SW128_Atom<int8_t>,
                                        UMMA::Layout_K_SW64_Atom<int8_t>>;
    auto sw2d = cute::tile_to_shape(SwAtomU{}, make_shape(Int<128>{}, Int<BKC>{}));
    constexpr int PLANE_B = 128 * BKC;
    const int lane = (int)(threadIdx.x % 32);
    const int wid = warp - 2;                              // 0 | 1
    const int p_lo = (wid == 0) ? 0 : (K_DIG + 1) / 2;
    const int p_hi = (wid == 0) ? (K_DIG + 1) / 2 : K_DIG;
    int64_t plane_stride = (int64_t)coo_naux * coo_nnz;
    int mma_phase[NST] = {};
    bool mma_pend[NST] = {};
    int i_tile = blockIdx.x, i_kc = 0;
    int i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
    auto skip_empty = [&]() {
      while (i_tile < n_tiles && i_kc >= i_nkc) {
        i_tile += gridDim.x; i_kc = 0;
        i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
      }
    };
    skip_empty();
    int64_t q = 0;
    while (i_tile < n_tiles) {
      int st = (int)(q % NST);
      if (mma_pend[st]) {
        cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
        mma_phase[st] ^= 1; mma_pend[st] = false;
      }
      int rb = i_tile / n_jt;
      int L = rb / n_mb, mb = rb - L * n_mb;
      int t = mb * n_kc + i_kc;
      int lo = tile_ptr[t], hi = tile_ptr[t + 1];

      int4 z4; z4.x = z4.y = z4.z = z4.w = 0;
      for (int p = p_lo; p < p_hi; ++p) {
        int4* p4 = reinterpret_cast<int4*>(
            cute::raw_pointer_cast(ss.tensor_sA(st, p).data()));
        CUTE_UNROLL
        for (int i = lane; i < PLANE_B / 16; i += 32) p4[i] = z4;
      }

      for (int p = p_lo; p < p_hi; ++p) {
        Tensor sA = make_tensor(ss.tensor_sA(st, p).data(), sw2d);
        const int8_t* src = codes_coo + (int64_t)L * coo_nnz + (int64_t)p * plane_stride;
        for (int i = lo + lane; i < hi; i += 32) {
          int lc = coo_loc[i];
          sA(lc / BKC, lc % BKC) = src[i];
        }
      }
      __syncwarp();
      if (cute::elect_one_sync()) cute::arrive_barrier(ss.tma_barrier[st]);
      mma_pend[st] = true;
      ++q; ++i_kc; skip_empty();
    }
  } else if (threadIdx.x >= 128) {


#if defined(G1_WS3_EPI_HALF) && !defined(G1_WS3_EPI_DIV)
#define G1_WS3_EPI_DIV 2
#endif
#ifndef G1_WS3_EPI_DIV
#define G1_WS3_EPI_DIV 1
#endif
#if G1_WS3_EPI_DIV > 1
    constexpr int NJP_E = NJP_MMA / G1_WS3_EPI_DIV;
    static_assert(NJP_MMA % G1_WS3_EPI_DIV == 0, "EPI_DIV must divide NJP");


    auto tiled_mma_e = make_tiled_mma(
        SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, NJP_E,
                        UMMA::Major::K, UMMA::Major::K>{});
    auto cta_mma_e = tiled_mma_e.get_slice(Int<0>{});
#else
    constexpr int NJP_E = NJP_MMA;
    auto cta_mma_e = cta_mma;
#endif
    constexpr int N_H = NJP_MMA / NJP_E;
    Tensor gM0e = local_tile(mM, make_shape(Int<128>{}, Int<NJP_E>{}), make_coord(0, 0));
    Tensor tCgM0e = cta_mma_e.partition_C(gM0e);
    Tensor tAccE = cta_mma_e.make_fragment_C(tCgM0e);
    tAccE.data() = tmem_base;
    TiledCopy tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b4x{}, tAccE);
    ThrCopy   thr_t2r   = tiled_t2r.get_slice(threadIdx.x - 128);
    int acc_full_phase[2] = {};
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
      if (nkc_of_tile(tile) <= 0) continue;
      int buf = DBUF ? ((tile / gridDim.x) & 1) : 0;
      cute::wait_barrier(ss.acc_full[buf], acc_full_phase[buf]);
      acc_full_phase[buf] ^= 1;
      unsigned tv = ss.t_valid[buf];
      int rb = tile / n_jt, jt = tile - (tile / n_jt) * n_jt;
      uint32_t tb = tmem_base + buf * BUF_COLS;
      CUTE_UNROLL
      for (int h = 0; h < N_H; ++h) {
        Tensor gM  = local_tile(mM,  make_shape(Int<128>{}, Int<NJP_E>{}),
                                make_coord(rb, jt * N_H + h));
        Tensor gcM = local_tile(mcM, make_shape(Int<128>{}, Int<NJP_E>{}),
                                make_coord(rb, jt * N_H + h));
        Tensor tCgM  = cta_mma_e.partition_C(gM);
        Tensor tCgcM = cta_mma_e.partition_C(gcM);
        Tensor tDgcM = thr_t2r.partition_D(tCgcM);
        Tensor tDrAcc = make_tensor<int32_t>(shape(thr_t2r.partition_D(tCgM)));
#if defined(G1_WS3_EPI_DUMP)


        for (int t = 0; t < N_T; ++t) {
          if (!((tv >> t) & 1u)) continue;
          tAccE.data() = tb + t * NJP_MMA + h * NJP_E;
          Tensor tDtAcc_t = thr_t2r.partition_S(tAccE);
          copy(tiled_t2r, tDtAcc_t, tDrAcc);
          diag_dump_store(tDrAcc, tDgcM, codes, t);
        }
        if (h == N_H - 1) {
          cutlass::arch::fence_view_async_tmem_load();
          cute::arrive_barrier(ss.acc_empty[buf]);
        }
#else
        Tensor tDrM   = make_tensor<MasterT>(shape(thr_t2r.partition_D(tCgM)));
        CUTE_UNROLL
        for (int i = 0; i < size(tDrM); ++i) tDrM(i) = MasterT(0);
#if !defined(G1_WS3_NOT2R)
        for (int t = 0; t < N_T; ++t) {
          if (!((tv >> t) & 1u)) continue;
          tAccE.data() = tb + t * NJP_MMA + h * NJP_E;
          Tensor tDtAcc_t = thr_t2r.partition_S(tAccE);
          copy(tiled_t2r, tDtAcc_t, tDrAcc);
          MasterT wt = w[t];
          CUTE_UNROLL
          for (int i = 0; i < size(tDrM); ++i)
            tDrM(i) += wt * static_cast<MasterT>(tDrAcc(i));
        }
#endif
        if (h == N_H - 1) {
          cutlass::arch::fence_view_async_tmem_load();
          cute::arrive_barrier(ss.acc_empty[buf]);
        }
#if !defined(G1_WS3_NOEPI)
        if (codes.codes != nullptr) {
          if (codes.direct == 4)      codes_epi_packed(tDrM, tDgcM, sa, sb, codes);
          else if (codes.direct >= 1) codes_epi_direct(tDrM, tDgcM, sa, sb, codes);
        }
#endif
#endif  /* G1_WS3_EPI_DUMP */
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) {
#if G1_WS3_GRID_OCC < 2
    tmem_allocator.release_allocation_lock();
#endif
    tmem_allocator.free(tmem_base, G1_TMEM_COLS);
  }
#if defined(G1_OCC_PROBE)
  __syncthreads();
  if (threadIdx.x == 0) atomicSub(&g1_occ_live[g1_smid()], 1);
#endif
}


template <int KP, int NJP_TOT, int NJP_MMA, int NST = 2, int BKC = 128>
static int g1_kc_ws3_run(cudaStream_t stream, const int8_t* A_codes, const int8_t* B_codes,
                         const ScaleT* sa, const ScaleT* sb, const ScaleT* w,
                         int n_i_pad, int n_i_real, int nao, int naux, int nocc,
                         ScatterOut sc, CodesOut co,
                         const int* kc_off = nullptr, const int* kc_list = nullptr,
                         const unsigned char* adig_mask = nullptr)
{
  using TypeAB = int8_t;
  static_assert(KP % BKC == 0, "BKC must divide KP");
  static_assert(N_T * NJP_MMA <= 512, "ws3 TMEM requires N_T * NJP <= 512 (single-buffer fallback if 2buf exceeds limit)");
  if (co.codes != nullptr && co.direct == 0) return -7;
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, NJP_MMA, UMMA::Major::K, UMMA::Major::K>{});
  Tensor mA = make_tensor(make_gmem_ptr(A_codes),
      make_layout(make_shape(n_i_pad, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, (int64_t)n_i_pad * KP)));
  Tensor mB = make_tensor(make_gmem_ptr(B_codes),
      make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{})));
  Tensor mM = make_tensor(make_gmem_ptr((float*)nullptr),
      make_layout(make_shape(n_i_pad, Int<NJP_TOT>{}), make_stride(Int<NJP_TOT>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));
  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(Int<128>{}, Int<BKC>{}));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}));
  using SwAtom = cute::conditional_t<(BKC % 128 == 0),
                                     UMMA::Layout_K_SW128_Atom<TypeAB>,
                                     UMMA::Layout_K_SW64_Atom<TypeAB>>;
  auto sA_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_A);
  auto sB_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_B);
  auto sA_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<K_DIG>{}));
  auto sB_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_B, Int<K_DIG>{}));
  auto sA_layout1 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<1>{}));
#if defined(INT8DFK_NATIVE_AOT)
  // A descriptor captures its operand address.  Context-local descriptors are
  // required for simultaneous native contexts; the legacy LRU-1 statics below
  // mutate shared process state and are retained only for that old backend.
  auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                                  make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
  auto tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                                  make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  auto tma_atom_A1 = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout1,
                                   make_shape(Int<128>{}, Int<BKC>{}, Int<1>{}));
#else
  static auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                                         make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                                         make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_A1 = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout1,
                                          make_shape(Int<128>{}, Int<BKC>{}, Int<1>{}));
  static const int8_t* ck_a = A_codes;
  static const int8_t* ck_b = B_codes;
  static int ck_n = n_i_pad;
  if (ck_a != A_codes || ck_b != B_codes || ck_n != n_i_pad) {
    tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                               make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                               make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_A1 = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout1,
                                make_shape(Int<128>{}, Int<BKC>{}, Int<1>{}));
    ck_a = A_codes; ck_b = B_codes; ck_n = n_i_pad;
  }
#endif
  using AtomA = decltype(tma_atom_A);
  using AtomB = decltype(tma_atom_B);
  using AtomA1 = decltype(tma_atom_A1);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));
  Tensor mA_tma1 = tma_atom_A1.get_tma_tensor(shape(mA));
  using SMEM = G1KcShared<TypeAB, decltype(sA_layout), decltype(sB_layout), NST>;
  int smemBytes = sizeof(SMEM);
  int n_kc = KP / BKC;
  constexpr int N_JT_C = NJP_TOT / NJP_MMA;
  int n_tiles = N_JT_C * (n_i_pad / 128);
  int n_ctas = g1_sm_count() * G1_WS3_GRID_OCC;
  if (n_ctas > n_tiles) n_ctas = n_tiles;
  dim3 dimBlock(256), dimCluster(1, 1, 1);
  dim3 dimGrid((unsigned)n_ctas, 1);
  auto* kernel_ptr = &g1_kc_ws3_device<NJP_MMA, NST, BKC, SMEM,
                                        decltype(sA_layout3), decltype(sB_layout3),
                                        decltype(sA_layout1),
                                        decltype(mA_tma), decltype(mB_tma), decltype(mA_tma1),
                                        decltype(mM), decltype(mcM), decltype(tiled_mma),
                                        AtomA, AtomB, AtomA1>;
  if (cudaFuncSetAttribute((void const*)kernel_ptr,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes)
      != cudaSuccess)
    return -4;
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  auto st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kernel_ptr, mA_tma, mB_tma, mA_tma1, mM, mcM, tiled_mma,
      tma_atom_A, tma_atom_B, tma_atom_A1, sa, sb, w, sc, co, n_kc, N_JT_C, n_tiles,
      kc_off, kc_list, adig_mask, /*n_mb=*/0,
      (const int8_t*)nullptr, (const int16_t*)nullptr, (const int*)nullptr,
      (int64_t)0, 0,
      (const int8_t*)nullptr, (const int*)nullptr, (int64_t)0, 0, 0, 0, 0,
      (const int8_t*)nullptr, 0, 0, (const int*)nullptr,
      (const int8_t*)nullptr, CUtensorMap{});
  return st == cutlass::Status::kSuccess ? 0 : -1;
}

// ╔══════════════════════════════════════════════════════════════════════════╗


// ╚══════════════════════════════════════════════════════════════════════════╝
template <class TypeAB, class ASmemLayout, class BSmemLayout, int NST = 2>
struct G1KcShared2Acc
{
  alignas(128) cute::ArrayEngine<TypeAB, NST * K_DIG * cute::cosize_v<ASmemLayout>> A;
  alignas(128) cute::ArrayEngine<TypeAB, NST * K_DIG * cute::cosize_v<BSmemLayout>> Bp;
  alignas(128) cute::ArrayEngine<TypeAB, NST * K_DIG * cute::cosize_v<BSmemLayout>> Bm;
  alignas(16) cute::uint64_t mma_barrier[NST];
  alignas(16) cute::uint64_t tma_barrier[NST];
  alignas(16) cute::uint64_t acc_full[2];
  alignas(16) cute::uint64_t acc_empty[2];
  alignas(4) unsigned char t_valid[2];
  alignas(16) cute::uint32_t tmem_base_ptr;
  CUTE_DEVICE constexpr auto tensor_sA(int st, int p)
  { return make_tensor(make_smem_ptr(A.begin() + (st * K_DIG + p) * cute::cosize_v<ASmemLayout>),
                       ASmemLayout{}); }
  CUTE_DEVICE constexpr auto tensor_sBp(int st, int p)
  { return make_tensor(make_smem_ptr(Bp.begin() + (st * K_DIG + p) * cute::cosize_v<BSmemLayout>),
                       BSmemLayout{}); }
  CUTE_DEVICE constexpr auto tensor_sBm(int st, int p)
  { return make_tensor(make_smem_ptr(Bm.begin() + (st * K_DIG + p) * cute::cosize_v<BSmemLayout>),
                       BSmemLayout{}); }
};

template <int NJP_MMA, int NST, int BKC, class SharedStorage,
          class ASmem3, class BSmem3, class ASmem1,
          class ATensor, class BTensor, class ATensor1,
          class MTensor, class CoordTensor,
          class TiledMMA, class TmaAtomA, class TmaAtomB, class TmaAtomA1>
__global__ static void __launch_bounds__(256, G1_WS3_MINBLK)
g1_kc_ws3_2acc_device(ATensor mA_tma, BTensor mBp_tma, BTensor mBm_tma, ATensor1 mA_tma1,
                      MTensor mM, CoordTensor mcM, TiledMMA tiled_mma,
                      CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
                      CUTE_GRID_CONSTANT TmaAtomB const tma_atom_Bp,
                      CUTE_GRID_CONSTANT TmaAtomB const tma_atom_Bm,
                      CUTE_GRID_CONSTANT TmaAtomA1 const tma_atom_A1,
                      ScaleT const* __restrict__ sa,
                      ScaleT const* __restrict__ sbp, ScaleT const* __restrict__ sbm,
                      ScaleT const* __restrict__ w,
                      ScatterOut scatter, CodesOut codes_p, CodesOut codes_m,
                      GammaOut gamma_p, GammaOut gamma_m,
                      int n_kc, int n_jt, int n_tiles,
                      const int* __restrict__ kc_off, const int* __restrict__ kc_list,
                      const unsigned char* __restrict__ adig_mask, int n_mb)
{
  extern __shared__ char shared_memory[];
  SharedStorage& ss = *reinterpret_cast<SharedStorage*>(shared_memory);
  ThrMMA cta_mma = tiled_mma.get_slice(Int<0>{});
  Tensor tCsA3 = make_tensor(ss.tensor_sA(0, 0).data(), ASmem3{});
  Tensor tCsBp3 = make_tensor(ss.tensor_sBp(0, 0).data(), BSmem3{});
  Tensor tCsBm3 = make_tensor(ss.tensor_sBm(0, 0).data(), BSmem3{});
  Tensor tCsA1 = make_tensor(ss.tensor_sA(0, 0).data(), ASmem1{});
  int warp = threadIdx.x / 32;
  using TmemAllocator = cute::TMEM::Allocator1Sm;
  TmemAllocator tmem_allocator{};
  if (threadIdx.x < 32) tmem_allocator.allocate(G1_TMEM_COLS, &ss.tmem_base_ptr);
#if G1_WS3_GRID_OCC >= 2


  if (threadIdx.x < 32) tmem_allocator.release_allocation_lock();
#endif
  __syncthreads();
  uint32_t tmem_base = ss.tmem_base_ptr;
  constexpr int BUF_COLS = N_T * NJP_MMA;
  constexpr int SET_COLS = 2 * BUF_COLS;
  static_assert(SET_COLS <= G1_TMEM_COLS, "2acc TMEM: 2·N_T·NJP ≤ G1_TMEM_COLS");


#if defined(G1_2ACC_SBUF)
  constexpr bool DBUF = false;
#else
  constexpr bool DBUF = (2 * SET_COLS <= G1_TMEM_COLS);
#endif
  if (threadIdx.x == 0) {
    CUTE_UNROLL
    for (int st = 0; st < NST; ++st) {
      cute::initialize_barrier(ss.mma_barrier[st], 1);
      cute::initialize_barrier(ss.tma_barrier[st], 1);
    }
    cute::initialize_barrier(ss.acc_full[0], 1);
    cute::initialize_barrier(ss.acc_full[1], 1);
    cute::initialize_barrier(ss.acc_empty[0], 128);
    cute::initialize_barrier(ss.acc_empty[1], 128);
  }
  __syncthreads();

  Tensor gM0 = local_tile(mM, make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(0, 0));
  Tensor tCgM0 = cta_mma.partition_C(gM0);
  auto nkc_of_tile = [&](int tile) {
    int rb = tile / n_jt;
    return kc_off ? (kc_off[rb + 1] - kc_off[rb]) : n_kc;
  };

  if (warp == 0) {

    int mma_phase[NST] = {};
    bool mma_pend[NST] = {};
    int i_tile = blockIdx.x, i_kc = 0;
    int i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
    auto skip_empty = [&]() {
      while (i_tile < n_tiles && i_kc >= i_nkc) {
        i_tile += gridDim.x; i_kc = 0;
        i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
      }
    };
    skip_empty();
    int64_t q = 0;
    while (i_tile < n_tiles) {
      int st = (int)(q % NST);
      if (mma_pend[st]) {
        cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
        mma_phase[st] ^= 1; mma_pend[st] = false;
      }
      if (threadIdx.x == 0) {
        int rb = i_tile / n_jt, jt = i_tile - (i_tile / n_jt) * n_jt;
        Tensor gBp = local_tile(mBp_tma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}),
                                make_coord(jt, _, 0));
        Tensor gBm = local_tile(mBm_tma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}),
                                make_coord(jt, _, 0));
        Tensor tCgBp = cta_mma.partition_B(gBp);
        Tensor tCgBm = cta_mma.partition_B(gBm);
        auto [tBgBp, tBsBp0] = tma_partition(tma_atom_Bp, Int<0>{}, Layout<_1>{},
                                             group_modes<0,4>(tCsBp3), group_modes<0,4>(tCgBp));
        auto [tBgBm, tBsBm0] = tma_partition(tma_atom_Bm, Int<0>{}, Layout<_1>{},
                                             group_modes<0,4>(tCsBm3), group_modes<0,4>(tCgBm));
        Tensor tBsBp_st = make_tensor(ss.tensor_sBp(st, 0).data(), layout(tBsBp0));
        Tensor tBsBm_st = make_tensor(ss.tensor_sBm(st, 0).data(), layout(tBsBm0));
        int kc = kc_list ? (int)kc_list[kc_off[rb] + i_kc] : i_kc;
        Tensor gA = local_tile(mA_tma, make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}),
                               make_coord(rb, _, 0));
        Tensor tCgA = cta_mma.partition_A(gA);
        auto [tAgA, tAsA0] = tma_partition(tma_atom_A, Int<0>{}, Layout<_1>{},
                                           group_modes<0,4>(tCsA3), group_modes<0,4>(tCgA));
        int txb = (size(tAsA0) + size(tBsBp0) + size(tBsBm0)) * int(sizeof(int8_t));
        cute::set_barrier_transaction_bytes(ss.tma_barrier[st], txb);
        Tensor tAsA_st = make_tensor(ss.tensor_sA(st, 0).data(), layout(tAsA0));
        copy(tma_atom_A.with(ss.tma_barrier[st]), tAgA(_, kc), tAsA_st);
        copy(tma_atom_Bp.with(ss.tma_barrier[st]), tBgBp(_, kc), tBsBp_st);
        copy(tma_atom_Bm.with(ss.tma_barrier[st]), tBgBm(_, kc), tBsBm_st);
      }
      mma_pend[st] = true;
      ++q; ++i_kc; skip_empty();
    }
  } else if (warp == 1) {

    Tensor tCtAcc = cta_mma.make_fragment_C(tCgM0);
    bool t_init[2][N_T];
    int tma_phase[NST] = {}, mma_phase[NST] = {};
    bool mma_pend[NST] = {};
    int acc_empty_phase[2] = {};
    bool first_use[2] = {true, true};
    int64_t q = 0;
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
      int nkc_eff = nkc_of_tile(tile);
      if (nkc_eff <= 0) continue;
      int buf = DBUF ? ((tile / gridDim.x) & 1) : 0;
      if (!first_use[buf]) {
        cute::wait_barrier(ss.acc_empty[buf], acc_empty_phase[buf]);
        acc_empty_phase[buf] ^= 1;
      }
      first_use[buf] = false;
      CUTE_UNROLL
      for (int t = 0; t < N_T; ++t) t_init[buf][t] = false;
      for (int it = 0; it < nkc_eff; ++it) {
        int st = (int)(q % NST);
        cute::wait_barrier(ss.tma_barrier[st], tma_phase[st]);
        tma_phase[st] ^= 1;
        if (mma_pend[st]) {
          cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
          mma_phase[st] ^= 1; mma_pend[st] = false;
        }
        uint32_t tb = tmem_base + buf * SET_COLS;
        CUTE_UNROLL
        for (int s = 0; s < K_DIG; ++s) {
          Tensor tCrA = cta_mma.make_fragment_A(ss.tensor_sA(st, s));
          int n_u = (CUT - s + 1 < K_DIG) ? CUT - s + 1 : K_DIG;
          for (int u = 0; u < n_u; ++u) {
            int t = s + u;
            Tensor tCrBp = cta_mma.make_fragment_B(ss.tensor_sBp(st, u));
            Tensor tCrBm = cta_mma.make_fragment_B(ss.tensor_sBm(st, u));
            // acc₊ (tb + t·NJP)
            tCtAcc.data() = tb + t * NJP_MMA;
            tiled_mma.accumulate_ = t_init[buf][t] ? UMMA::ScaleOut::One : UMMA::ScaleOut::Zero;
            for (int kk = 0; kk < size<2>(tCrA); ++kk) {
              gemm(tiled_mma, tCrA(_,_,kk), tCrBp(_,_,kk), tCtAcc);
              tiled_mma.accumulate_ = UMMA::ScaleOut::One;
            }

            tCtAcc.data() = tb + BUF_COLS + t * NJP_MMA;
            tiled_mma.accumulate_ = t_init[buf][t] ? UMMA::ScaleOut::One : UMMA::ScaleOut::Zero;
            for (int kk = 0; kk < size<2>(tCrA); ++kk) {
              gemm(tiled_mma, tCrA(_,_,kk), tCrBm(_,_,kk), tCtAcc);
              tiled_mma.accumulate_ = UMMA::ScaleOut::One;
            }
            t_init[buf][t] = true;
          }
        }
        cutlass::arch::umma_arrive(&ss.mma_barrier[st]);
        mma_pend[st] = true;
        ++q;
      }
      CUTE_UNROLL
      for (int st = 0; st < NST; ++st) {
        if (mma_pend[st]) {
          cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
          mma_phase[st] ^= 1; mma_pend[st] = false;
        }
      }
      if (threadIdx.x == 32) {
        unsigned tv = 0;
        CUTE_UNROLL
        for (int t = 0; t < N_T; ++t) if (t_init[buf][t]) tv |= 1u << t;
        ss.t_valid[buf] = (unsigned char)tv;
        cute::arrive_barrier(ss.acc_full[buf]);
      }
    }
  } else if (threadIdx.x >= 128) {

    Tensor tAccE = cta_mma.make_fragment_C(tCgM0);
    tAccE.data() = tmem_base;
    TiledCopy tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b4x{}, tAccE);
    ThrCopy thr_t2r = tiled_t2r.get_slice(threadIdx.x - 128);
    int acc_full_phase[2] = {};
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
      if (nkc_of_tile(tile) <= 0) continue;
      int buf = DBUF ? ((tile / gridDim.x) & 1) : 0;
      cute::wait_barrier(ss.acc_full[buf], acc_full_phase[buf]);
      acc_full_phase[buf] ^= 1;
      unsigned tv = ss.t_valid[buf];
      int rb = tile / n_jt, jt = tile - (tile / n_jt) * n_jt;
      Tensor gM  = local_tile(mM,  make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
      Tensor gcM = local_tile(mcM, make_shape(Int<128>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
      Tensor tCgM  = cta_mma.partition_C(gM);
      Tensor tCgcM = cta_mma.partition_C(gcM);
      Tensor tDgcM = thr_t2r.partition_D(tCgcM);
      uint32_t tb = tmem_base + buf * SET_COLS;


      for (int half = 0; half < 2; ++half) {
        uint32_t base_off = half == 0 ? 0u : (uint32_t)BUF_COLS;
        const ScaleT* sb_h = half == 0 ? sbp : sbm;
        CodesOut& co_h = half == 0 ? codes_p : codes_m;
        GammaOut& g_h = half == 0 ? gamma_p : gamma_m;
        Tensor tDrAcc = make_tensor<int32_t>(shape(thr_t2r.partition_D(tCgM)));
        Tensor tDrM   = make_tensor<MasterT>(shape(thr_t2r.partition_D(tCgM)));
        CUTE_UNROLL
        for (int i = 0; i < size(tDrM); ++i) tDrM(i) = MasterT(0);
        for (int t = 0; t < N_T; ++t) {
          if (!((tv >> t) & 1u)) continue;
          tAccE.data() = tb + base_off + t * NJP_MMA;
          Tensor tDtAcc_t = thr_t2r.partition_S(tAccE);
          copy(tiled_t2r, tDtAcc_t, tDrAcc);
          MasterT wt = w[t];
          CUTE_UNROLL
          for (int i = 0; i < size(tDrM); ++i)
            tDrM(i) += wt * static_cast<MasterT>(tDrAcc(i));
        }
        if (half == 1) {
          cutlass::arch::fence_view_async_tmem_load();
          cute::arrive_barrier(ss.acc_empty[buf]);
        }


#if defined(G1_2ACC_GAMMA)
        if (g_h.gamma != nullptr)
          gamma_epi_fragment(tDrM, tDgcM, sa, sb_h, co_h, g_h);
#else
        (void)g_h;
#endif
        if (co_h.codes != nullptr) {
          if (co_h.direct == 4)      codes_epi_packed(tDrM, tDgcM, sa, sb_h, co_h);
          else if (co_h.direct >= 1) codes_epi_direct(tDrM, tDgcM, sa, sb_h, co_h);
        }
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) {
#if G1_WS3_GRID_OCC < 2
    tmem_allocator.release_allocation_lock();
#endif
    tmem_allocator.free(tmem_base, G1_TMEM_COLS);
  }
}


template <int KP, int NJP_TOT, int NJP_MMA, int NST = 2, int BKC = 128>
static int g1_kc_ws3_2acc_run(cudaStream_t stream, const int8_t* A_codes,
                              const int8_t* Bp_codes, const int8_t* Bm_codes,
                              const ScaleT* sa, const ScaleT* sbp, const ScaleT* sbm,
                              const ScaleT* w, int n_i_pad, int n_i_real, int nao, int naux,
                              int nocc, ScatterOut sc, CodesOut co_p, CodesOut co_m,
                              const int* kc_off = nullptr, const int* kc_list = nullptr,
                              const unsigned char* adig_mask = nullptr,
                              double* gamma = nullptr,
                              const double* Up = nullptr, const double* Um = nullptr)
{
  using TypeAB = int8_t;
  static_assert(KP % BKC == 0, "BKC must divide KP");
  static_assert(N_T * NJP_MMA * 2 <= 512, "2acc TMEM: 2·N_T·NJP ≤ 512");
  if (co_p.codes != nullptr && co_p.direct == 0) return -7;
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, NJP_MMA, UMMA::Major::K, UMMA::Major::K>{});
  Tensor mA = make_tensor(make_gmem_ptr(A_codes),
      make_layout(make_shape(n_i_pad, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, (int64_t)n_i_pad * KP)));
  Tensor mBp = make_tensor(make_gmem_ptr(Bp_codes),
      make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{})));
  Tensor mBm = make_tensor(make_gmem_ptr(Bm_codes),
      make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{})));
  Tensor mM = make_tensor(make_gmem_ptr((float*)nullptr),
      make_layout(make_shape(n_i_pad, Int<NJP_TOT>{}), make_stride(Int<NJP_TOT>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));
  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(Int<128>{}, Int<BKC>{}));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}));
  using SwAtom = cute::conditional_t<(BKC % 128 == 0),
                                     UMMA::Layout_K_SW128_Atom<TypeAB>,
                                     UMMA::Layout_K_SW64_Atom<TypeAB>>;
  auto sA_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_A);
  auto sB_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_B);
  auto sA_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<K_DIG>{}));
  auto sB_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_B, Int<K_DIG>{}));
  auto sA_layout1 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<1>{}));
  static auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                                         make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_Bp = make_tma_atom(SM90_TMA_LOAD{}, mBp, sB_layout3,
                                          make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_Bm = make_tma_atom(SM90_TMA_LOAD{}, mBm, sB_layout3,
                                          make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_A1 = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout1,
                                          make_shape(Int<128>{}, Int<BKC>{}, Int<1>{}));
  static const int8_t* ck_a = A_codes;
  static const int8_t* ck_bp = Bp_codes; static const int8_t* ck_bm = Bm_codes;
  static int ck_n = n_i_pad;
  if (ck_a != A_codes || ck_bp != Bp_codes || ck_bm != Bm_codes || ck_n != n_i_pad) {
    tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                               make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_Bp = make_tma_atom(SM90_TMA_LOAD{}, mBp, sB_layout3,
                                make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_Bm = make_tma_atom(SM90_TMA_LOAD{}, mBm, sB_layout3,
                                make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_A1 = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout1,
                                make_shape(Int<128>{}, Int<BKC>{}, Int<1>{}));
    ck_a = A_codes; ck_bp = Bp_codes; ck_bm = Bm_codes; ck_n = n_i_pad;
  }
  using AtomA = decltype(tma_atom_A);
  using AtomB = decltype(tma_atom_Bp);
  using AtomA1 = decltype(tma_atom_A1);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mBp_tma = tma_atom_Bp.get_tma_tensor(shape(mBp));
  Tensor mBm_tma = tma_atom_Bm.get_tma_tensor(shape(mBm));
  Tensor mA_tma1 = tma_atom_A1.get_tma_tensor(shape(mA));
  using SMEM = G1KcShared2Acc<TypeAB, decltype(sA_layout), decltype(sB_layout), NST>;
  int smemBytes = sizeof(SMEM);
  int n_kc = KP / BKC;
  constexpr int N_JT_C = NJP_TOT / NJP_MMA;
  int n_tiles = N_JT_C * (n_i_pad / 128);
  int n_ctas = g1_sm_count() * G1_WS3_GRID_OCC;
  if (n_ctas > n_tiles) n_ctas = n_tiles;
  dim3 dimBlock(256), dimCluster(1, 1, 1);
  dim3 dimGrid((unsigned)n_ctas, 1);
  auto* kernel_ptr = &g1_kc_ws3_2acc_device<NJP_MMA, NST, BKC, SMEM,
                                            decltype(sA_layout3), decltype(sB_layout3),
                                            decltype(sA_layout1),
                                            decltype(mA_tma), decltype(mBp_tma), decltype(mA_tma1),
                                            decltype(mM), decltype(mcM), decltype(tiled_mma),
                                            AtomA, AtomB, AtomA1>;
  if (cudaFuncSetAttribute((void const*)kernel_ptr,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes)
      != cudaSuccess)
    return -4;
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  GammaOut g_p{gamma, Up, +1.0};
  GammaOut g_m{gamma, Um, -1.0};
  if (gamma == nullptr || Up == nullptr || Um == nullptr) {
    g_p = GammaOut{nullptr, nullptr, 0.0};
    g_m = GammaOut{nullptr, nullptr, 0.0};
  }
  auto st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kernel_ptr, mA_tma, mBp_tma, mBm_tma, mA_tma1, mM, mcM, tiled_mma,
      tma_atom_A, tma_atom_Bp, tma_atom_Bm, tma_atom_A1, sa, sbp, sbm, w, sc, co_p, co_m,
      g_p, g_m, n_kc, N_JT_C, n_tiles, kc_off, kc_list, adig_mask, /*n_mb=*/0);
  return st == cutlass::Status::kSuccess ? 0 : -1;
}

// ╔══════════════════════════════════════════════════════════════════════════╗


// ╚══════════════════════════════════════════════════════════════════════════╝
template <int NJP_MMA, int NST, int BKC, class SharedStorage,
          class ASmem3, class BSmem3, class ASmem1,
          class ATensor, class BTensor, class ATensor1,
          class MTensor, class CoordTensor,
          class TiledMMA, class TmaAtomA, class TmaAtomB, class TmaAtomA1>
__global__ static void __launch_bounds__(256, 1)
g1_kc_ws3_2acc_dp_device(ATensor mA_tma, BTensor mBp_tma, BTensor mBm_tma, ATensor1 mA_tma1,
                         MTensor mM, CoordTensor mcM, TiledMMA tiled_mma,
                         CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
                         CUTE_GRID_CONSTANT TmaAtomB const tma_atom_Bp,
                         CUTE_GRID_CONSTANT TmaAtomB const tma_atom_Bm,
                         CUTE_GRID_CONSTANT TmaAtomA1 const tma_atom_A1,
                         ScaleT const* __restrict__ sa,
                         ScaleT const* __restrict__ sbp, ScaleT const* __restrict__ sbm,
                         ScaleT const* __restrict__ w,
                         ScatterOut scatter, CodesOut codes_p, CodesOut codes_m,
                         int n_kc, int n_jt, int n_tiles,
                         const int* __restrict__ kc_off, const int* __restrict__ kc_list,
                         const unsigned char* __restrict__ adig_mask, int n_mb)
{
  extern __shared__ char shared_memory[];
  SharedStorage& ss = *reinterpret_cast<SharedStorage*>(shared_memory);
  ThrMMA cta_mma = tiled_mma.get_slice(Int<0>{});
  Tensor tCsA3 = make_tensor(ss.tensor_sA(0, 0).data(), ASmem3{});
  Tensor tCsBp3 = make_tensor(ss.tensor_sBp(0, 0).data(), BSmem3{});
  Tensor tCsBm3 = make_tensor(ss.tensor_sBm(0, 0).data(), BSmem3{});
  int warp = threadIdx.x / 32;
  using TmemAllocator = cute::TMEM::Allocator1Sm;
  TmemAllocator tmem_allocator{};
  if (threadIdx.x < 32) tmem_allocator.allocate(G1_TMEM_COLS, &ss.tmem_base_ptr);
  __syncthreads();
  uint32_t tmem_base = ss.tmem_base_ptr;
  constexpr uint32_t DP_HALF = (16u << 16);       // bottom-half DP (acc₋)
  constexpr int BUF_COLS = N_T * NJP_MMA;
  constexpr bool DBUF = (2 * BUF_COLS <= 512);
  static_assert(N_T * NJP_MMA <= 512, "2acc-dp: N_T·NJP ≤ 512");
  if (threadIdx.x == 0) {
    CUTE_UNROLL
    for (int st = 0; st < NST; ++st) {
      cute::initialize_barrier(ss.mma_barrier[st], 1);
      cute::initialize_barrier(ss.tma_barrier[st], 1);
    }
    cute::initialize_barrier(ss.acc_full[0], 1);
    cute::initialize_barrier(ss.acc_full[1], 1);
    cute::initialize_barrier(ss.acc_empty[0], 128);
    cute::initialize_barrier(ss.acc_empty[1], 128);
  }
  __syncthreads();

  Tensor gM0 = local_tile(mM, make_shape(Int<64>{}, Int<NJP_MMA>{}), make_coord(0, 0));
  Tensor tCgM0 = cta_mma.partition_C(gM0);
  auto nkc_of_tile = [&](int tile) {
    int rb = (tile / n_jt) >> 1;
    return kc_off ? (kc_off[rb + 1] - kc_off[rb]) : n_kc;
  };

  if (warp == 0) {

    int mma_phase[NST] = {};
    bool mma_pend[NST] = {};
    int i_tile = blockIdx.x, i_kc = 0;
    int i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
    auto skip_empty = [&]() {
      while (i_tile < n_tiles && i_kc >= i_nkc) {
        i_tile += gridDim.x; i_kc = 0;
        i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
      }
    };
    skip_empty();
    int64_t q = 0;
    while (i_tile < n_tiles) {
      int st = (int)(q % NST);
      if (mma_pend[st]) {
        cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
        mma_phase[st] ^= 1; mma_pend[st] = false;
      }
      if (threadIdx.x == 0) {
        int rb = i_tile / n_jt, jt = i_tile - (i_tile / n_jt) * n_jt;
        Tensor gA = local_tile(mA_tma, make_shape(Int<64>{}, Int<BKC>{}, Int<K_DIG>{}),
                               make_coord(rb, _, 0));
        Tensor gBp = local_tile(mBp_tma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}),
                                make_coord(jt, _, 0));
        Tensor gBm = local_tile(mBm_tma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}),
                                make_coord(jt, _, 0));
        Tensor tCgA = cta_mma.partition_A(gA);
        Tensor tCgBp = cta_mma.partition_B(gBp);
        Tensor tCgBm = cta_mma.partition_B(gBm);
        auto [tAgA, tAsA0] = tma_partition(tma_atom_A, Int<0>{}, Layout<_1>{},
                                           group_modes<0,4>(tCsA3), group_modes<0,4>(tCgA));
        auto [tBgBp, tBsBp0] = tma_partition(tma_atom_Bp, Int<0>{}, Layout<_1>{},
                                             group_modes<0,4>(tCsBp3), group_modes<0,4>(tCgBp));
        auto [tBgBm, tBsBm0] = tma_partition(tma_atom_Bm, Int<0>{}, Layout<_1>{},
                                             group_modes<0,4>(tCsBm3), group_modes<0,4>(tCgBm));
        int txb = (size(tAsA0) + size(tBsBp0) + size(tBsBm0)) * int(sizeof(int8_t));
        cute::set_barrier_transaction_bytes(ss.tma_barrier[st], txb);
        Tensor tAsA_st = make_tensor(ss.tensor_sA(st, 0).data(), layout(tAsA0));
        Tensor tBsBp_st = make_tensor(ss.tensor_sBp(st, 0).data(), layout(tBsBp0));
        Tensor tBsBm_st = make_tensor(ss.tensor_sBm(st, 0).data(), layout(tBsBm0));
        int kc = kc_list ? (int)kc_list[kc_off[rb >> 1] + i_kc] : i_kc;
        copy(tma_atom_A.with(ss.tma_barrier[st]), tAgA(_, kc), tAsA_st);
        copy(tma_atom_Bp.with(ss.tma_barrier[st]), tBgBp(_, kc), tBsBp_st);
        copy(tma_atom_Bm.with(ss.tma_barrier[st]), tBgBm(_, kc), tBsBm_st);
      }
      mma_pend[st] = true;
      ++q; ++i_kc; skip_empty();
    }
  } else if (warp == 1) {

    Tensor tCtAcc = cta_mma.make_fragment_C(tCgM0);
    bool t_init[2][N_T];
    int tma_phase[NST] = {}, mma_phase[NST] = {};
    bool mma_pend[NST] = {};
    int acc_empty_phase[2] = {};
    bool first_use[2] = {true, true};
    int64_t q = 0;
    int vld = 0;
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
      int nkc_eff = nkc_of_tile(tile);
      if (nkc_eff <= 0) continue;
      int buf = DBUF ? (vld++ & 1) : 0;
      uint32_t tb = tmem_base + buf * BUF_COLS;
      if (!first_use[buf]) {
        cute::wait_barrier(ss.acc_empty[buf], acc_empty_phase[buf]);
        acc_empty_phase[buf] ^= 1;
      }
      first_use[buf] = false;
      CUTE_UNROLL
      for (int t = 0; t < N_T; ++t) t_init[buf][t] = false;
      for (int it = 0; it < nkc_eff; ++it) {
        int st = (int)(q % NST);
        cute::wait_barrier(ss.tma_barrier[st], tma_phase[st]);
        tma_phase[st] ^= 1;
        if (mma_pend[st]) {
          cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
          mma_phase[st] ^= 1; mma_pend[st] = false;
        }
        CUTE_UNROLL
        for (int s = 0; s < K_DIG; ++s) {
          Tensor tCrA = cta_mma.make_fragment_A(ss.tensor_sA(st, s));
          int n_u = (CUT - s + 1 < K_DIG) ? CUT - s + 1 : K_DIG;
          for (int u = 0; u < n_u; ++u) {
            int t = s + u;
            Tensor tCrBp = cta_mma.make_fragment_B(ss.tensor_sBp(st, u));
            Tensor tCrBm = cta_mma.make_fragment_B(ss.tensor_sBm(st, u));
            UMMA::ScaleOut so = t_init[buf][t] ? UMMA::ScaleOut::One : UMMA::ScaleOut::Zero;
            // acc₊ : DP-top
            tCtAcc.data() = tb + t * NJP_MMA;
            tiled_mma.accumulate_ = so;
            for (int kk = 0; kk < size<2>(tCrA); ++kk) {
              gemm(tiled_mma, tCrA(_,_,kk), tCrBp(_,_,kk), tCtAcc);
              tiled_mma.accumulate_ = UMMA::ScaleOut::One;
            }

            tCtAcc.data() = tb + DP_HALF + t * NJP_MMA;
            tiled_mma.accumulate_ = so;
            for (int kk = 0; kk < size<2>(tCrA); ++kk) {
              gemm(tiled_mma, tCrA(_,_,kk), tCrBm(_,_,kk), tCtAcc);
              tiled_mma.accumulate_ = UMMA::ScaleOut::One;
            }
            t_init[buf][t] = true;
          }
        }
        cutlass::arch::umma_arrive(&ss.mma_barrier[st]);
        mma_pend[st] = true;
        ++q;
      }
      CUTE_UNROLL
      for (int st = 0; st < NST; ++st) {
        if (mma_pend[st]) {
          cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
          mma_phase[st] ^= 1; mma_pend[st] = false;
        }
      }
      if (threadIdx.x == 32) {
        unsigned tv = 0;
        CUTE_UNROLL
        for (int t = 0; t < N_T; ++t) if (t_init[buf][t]) tv |= 1u << t;
        ss.t_valid[buf] = (unsigned char)tv;
        cute::arrive_barrier(ss.acc_full[buf]);
      }
    }
  } else if (threadIdx.x >= 128) {
    // ═════════ CONSUMER: 16dp t2r — DP-top→codes₊, DP-bottom→codes₋ ═════════
    Tensor tAccE = cta_mma.make_fragment_C(tCgM0);
    tAccE.data() = tmem_base;
    TiledCopy tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_16dp32b32x{}, tAccE);
    ThrCopy thr_t2r = tiled_t2r.get_slice(threadIdx.x - 128);
    int acc_full_phase[2] = {};
    int vld = 0;
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
      if (nkc_of_tile(tile) <= 0) continue;
      int buf = DBUF ? (vld++ & 1) : 0;
      uint32_t tb = tmem_base + buf * BUF_COLS;
      cute::wait_barrier(ss.acc_full[buf], acc_full_phase[buf]);
      acc_full_phase[buf] ^= 1;
      unsigned tv = ss.t_valid[buf];
      int rb = tile / n_jt, jt = tile - (tile / n_jt) * n_jt;
      Tensor gM  = local_tile(mM,  make_shape(Int<64>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
      Tensor gcM = local_tile(mcM, make_shape(Int<64>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
      Tensor tCgM  = cta_mma.partition_C(gM);
      Tensor tCgcM = cta_mma.partition_C(gcM);
      Tensor tDgcM = thr_t2r.partition_D(tCgcM);
      for (int half = 0; half < 2; ++half) {
        uint32_t dp_off = half == 0 ? 0u : DP_HALF;
        const ScaleT* sb_h = half == 0 ? sbp : sbm;
        CodesOut& co_h = half == 0 ? codes_p : codes_m;
        Tensor tDrAcc = make_tensor<int32_t>(shape(thr_t2r.partition_D(tCgM)));
        Tensor tDrM   = make_tensor<MasterT>(shape(thr_t2r.partition_D(tCgM)));
        CUTE_UNROLL
        for (int i = 0; i < size(tDrM); ++i) tDrM(i) = MasterT(0);
        for (int t = 0; t < N_T; ++t) {
          if (!((tv >> t) & 1u)) continue;
          tAccE.data() = tb + dp_off + t * NJP_MMA;
          Tensor tDtAcc_t = thr_t2r.partition_S(tAccE);
          copy(tiled_t2r, tDtAcc_t, tDrAcc);
          MasterT wt = w[t];
          CUTE_UNROLL
          for (int i = 0; i < size(tDrM); ++i)
            tDrM(i) += wt * static_cast<MasterT>(tDrAcc(i));
        }
        if (half == 1) {
          cutlass::arch::fence_view_async_tmem_load();
          cute::arrive_barrier(ss.acc_empty[buf]);
        }
        if (co_h.codes != nullptr) {
          if (co_h.direct == 4)      codes_epi_packed(tDrM, tDgcM, sa, sb_h, co_h);
          else if (co_h.direct >= 1) codes_epi_direct(tDrM, tDgcM, sa, sb_h, co_h);
        }
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    tmem_allocator.release_allocation_lock();
    tmem_allocator.free(tmem_base, G1_TMEM_COLS);
  }
}


template <int KP, int NJP_TOT, int NJP_MMA, int NST = 2, int BKC = 128>
static int g1_kc_ws3_2acc_dp_run(cudaStream_t stream, const int8_t* A_codes,
                                 const int8_t* Bp_codes, const int8_t* Bm_codes,
                                 const ScaleT* sa, const ScaleT* sbp, const ScaleT* sbm,
                                 const ScaleT* w, int n_i_pad, int n_i_real, int nao, int naux,
                                 int nocc, ScatterOut sc, CodesOut co_p, CodesOut co_m,
                                 const int* kc_off = nullptr, const int* kc_list = nullptr,
                                 const unsigned char* adig_mask = nullptr,
                                 double* gamma = nullptr,
                                 const double* Up = nullptr, const double* Um = nullptr)
{
  using TypeAB = int8_t;
  static_assert(KP % BKC == 0, "BKC must divide KP");
  static_assert(N_T * NJP_MMA <= 512, "2acc-dp TMEM requires N_T * NJP <= 512 (DP-stack sign packing)");
  if (co_p.codes != nullptr && co_p.direct == 0) return -7;
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 64, NJP_MMA, UMMA::Major::K, UMMA::Major::K>{});
  Tensor mA = make_tensor(make_gmem_ptr(A_codes),
      make_layout(make_shape(n_i_pad, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, (int64_t)n_i_pad * KP)));
  Tensor mBp = make_tensor(make_gmem_ptr(Bp_codes),
      make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{})));
  Tensor mBm = make_tensor(make_gmem_ptr(Bm_codes),
      make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{})));
  Tensor mM = make_tensor(make_gmem_ptr((float*)nullptr),
      make_layout(make_shape(n_i_pad, Int<NJP_TOT>{}), make_stride(Int<NJP_TOT>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));
  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(Int<64>{}, Int<BKC>{}));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}));
  using SwAtom = cute::conditional_t<(BKC % 128 == 0),
                                     UMMA::Layout_K_SW128_Atom<TypeAB>,
                                     UMMA::Layout_K_SW64_Atom<TypeAB>>;
  auto sA_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_A);
  auto sB_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_B);
  auto sA_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<K_DIG>{}));
  auto sB_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_B, Int<K_DIG>{}));
  auto sA_layout1 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<1>{}));
  static auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                                         make_shape(Int<64>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_Bp = make_tma_atom(SM90_TMA_LOAD{}, mBp, sB_layout3,
                                          make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_Bm = make_tma_atom(SM90_TMA_LOAD{}, mBm, sB_layout3,
                                          make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_A1 = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout1,
                                          make_shape(Int<64>{}, Int<BKC>{}, Int<1>{}));
  static const int8_t* ck_a = A_codes;
  static const int8_t* ck_bp = Bp_codes; static const int8_t* ck_bm = Bm_codes;
  static int ck_n = n_i_pad;
  if (ck_a != A_codes || ck_bp != Bp_codes || ck_bm != Bm_codes || ck_n != n_i_pad) {
    tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                               make_shape(Int<64>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_Bp = make_tma_atom(SM90_TMA_LOAD{}, mBp, sB_layout3,
                                make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_Bm = make_tma_atom(SM90_TMA_LOAD{}, mBm, sB_layout3,
                                make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_A1 = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout1,
                                make_shape(Int<64>{}, Int<BKC>{}, Int<1>{}));
    ck_a = A_codes; ck_bp = Bp_codes; ck_bm = Bm_codes; ck_n = n_i_pad;
  }
  using AtomA = decltype(tma_atom_A);
  using AtomB = decltype(tma_atom_Bp);
  using AtomA1 = decltype(tma_atom_A1);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mBp_tma = tma_atom_Bp.get_tma_tensor(shape(mBp));
  Tensor mBm_tma = tma_atom_Bm.get_tma_tensor(shape(mBm));
  Tensor mA_tma1 = tma_atom_A1.get_tma_tensor(shape(mA));
  using SMEM = G1KcShared2Acc<TypeAB, decltype(sA_layout), decltype(sB_layout), NST>;
  int smemBytes = sizeof(SMEM);
  int n_kc = KP / BKC;
  constexpr int N_JT_C = NJP_TOT / NJP_MMA;
  int n_tiles = N_JT_C * (n_i_pad / 64);
  int n_ctas = g1_sm_count();
  if (n_ctas > n_tiles) n_ctas = n_tiles;
  dim3 dimBlock(256), dimCluster(1, 1, 1);
  dim3 dimGrid((unsigned)n_ctas, 1);
  auto* kernel_ptr = &g1_kc_ws3_2acc_dp_device<NJP_MMA, NST, BKC, SMEM,
                                               decltype(sA_layout3), decltype(sB_layout3),
                                               decltype(sA_layout1),
                                               decltype(mA_tma), decltype(mBp_tma), decltype(mA_tma1),
                                               decltype(mM), decltype(mcM), decltype(tiled_mma),
                                               AtomA, AtomB, AtomA1>;
  if (cudaFuncSetAttribute((void const*)kernel_ptr,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes)
      != cudaSuccess)
    return -4;
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  auto st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kernel_ptr, mA_tma, mBp_tma, mBm_tma, mA_tma1, mM, mcM, tiled_mma,
      tma_atom_A, tma_atom_Bp, tma_atom_Bm, tma_atom_A1, sa, sbp, sbm, w, sc, co_p, co_m,
      n_kc, N_JT_C, n_tiles, kc_off, kc_list, adig_mask, /*n_mb=*/0);
  (void)gamma; (void)Up; (void)Um;
  return st == cutlass::Status::kSuccess ? 0 : -1;
}


template <int KP, int NJP_TOT, int NJP_MMA, int NST = 2, int BKC = 64>
static int g1_kc_ws3_ell_run(cudaStream_t stream, const int8_t* A_codes, const int8_t* B_ell,
                             const ScaleT* sa, const ScaleT* sb, const ScaleT* w,
                             int n_i_pad, int n_i_real, int naop_r, int naux, int nocc,
                             int n_mb, ScatterOut sc, CodesOut co,
                             const int* kc_off)
{
  using TypeAB = int8_t;
  static_assert(KP % BKC == 0, "BKC must divide KP");
  static_assert(N_T * NJP_MMA <= 512, "ws3 TMEM: N_T·NJP ≤ 512");
  if (co.codes != nullptr && co.direct == 0) return -7;
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, NJP_MMA, UMMA::Major::K, UMMA::Major::K>{});
  Tensor mA = make_tensor(make_gmem_ptr(A_codes),
      make_layout(make_shape(n_i_pad, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, (int64_t)n_i_pad * KP)));

  Tensor mB = make_tensor(make_gmem_ptr(B_ell),
      make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}, n_mb),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{},
                              (int64_t)K_DIG * NJP_TOT * KP)));
  Tensor mM = make_tensor(make_gmem_ptr((float*)nullptr),
      make_layout(make_shape(n_i_pad, Int<NJP_TOT>{}), make_stride(Int<NJP_TOT>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));
  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(Int<128>{}, Int<BKC>{}));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}));
  using SwAtom = cute::conditional_t<(BKC % 128 == 0),
                                     UMMA::Layout_K_SW128_Atom<TypeAB>,
                                     UMMA::Layout_K_SW64_Atom<TypeAB>>;
  auto sA_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_A);
  auto sB_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_B);
  auto sA_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<K_DIG>{}));
  auto sB_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_B, Int<K_DIG>{}));
  auto sA_layout1 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<1>{}));
  static auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                                         make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                                         make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_A1 = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout1,
                                          make_shape(Int<128>{}, Int<BKC>{}, Int<1>{}));
  static const int8_t* ck_a = A_codes;
  static const int8_t* ck_b = B_ell;
  static int ck_n = n_i_pad, ck_m = 0;
  if (ck_a != A_codes || ck_b != B_ell || ck_n != n_i_pad || ck_m != n_mb) {
    tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                               make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                               make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_A1 = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout1,
                                make_shape(Int<128>{}, Int<BKC>{}, Int<1>{}));
    ck_a = A_codes; ck_b = B_ell; ck_n = n_i_pad; ck_m = n_mb;
  }
  using AtomA = decltype(tma_atom_A);
  using AtomB = decltype(tma_atom_B);
  using AtomA1 = decltype(tma_atom_A1);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));
  Tensor mA_tma1 = tma_atom_A1.get_tma_tensor(shape(mA));
  using SMEM = G1KcShared<TypeAB, decltype(sA_layout), decltype(sB_layout), NST>;
  int smemBytes = sizeof(SMEM);
  int n_kc = KP / BKC;
  constexpr int N_JT_C = NJP_TOT / NJP_MMA;
  int n_tiles = N_JT_C * (n_i_pad / 128);
  int n_ctas = g1_sm_count() * G1_WS3_GRID_OCC;
  if (n_ctas > n_tiles) n_ctas = n_tiles;
  dim3 dimBlock(256), dimCluster(1, 1, 1);
  dim3 dimGrid((unsigned)n_ctas, 1);
  auto* kernel_ptr = &g1_kc_ws3_device<NJP_MMA, NST, BKC, SMEM,
                                        decltype(sA_layout3), decltype(sB_layout3),
                                        decltype(sA_layout1),
                                        decltype(mA_tma), decltype(mB_tma), decltype(mA_tma1),
                                        decltype(mM), decltype(mcM), decltype(tiled_mma),
                                        AtomA, AtomB, AtomA1>;
  if (cudaFuncSetAttribute((void const*)kernel_ptr,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes)
      != cudaSuccess)
    return -4;
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  auto st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kernel_ptr, mA_tma, mB_tma, mA_tma1, mM, mcM, tiled_mma,
      tma_atom_A, tma_atom_B, tma_atom_A1, sa, sb, w, sc, co, n_kc, N_JT_C, n_tiles,
      kc_off, (const int*)nullptr, (const unsigned char*)nullptr, n_mb,
      (const int8_t*)nullptr, (const int16_t*)nullptr, (const int*)nullptr,
      (int64_t)0, 0,
      (const int8_t*)nullptr, (const int*)nullptr, (int64_t)0, 0, 0, 0, 0,
      (const int8_t*)nullptr, 0, 0, (const int*)nullptr,
      (const int8_t*)nullptr, CUtensorMap{});
  return st == cutlass::Status::kSuccess ? 0 : -1;
}


template <int KP, int NJP_TOT, int NJP_MMA, int NST = 2, int BKC = 64,
          bool BDIR = false, bool BG4 = false>
static int g1_kc_ws3_tridirect_run(cudaStream_t stream,
                                   const int8_t* tri, const int* gpid,
                                   int64_t tri_npair, int tri_lstride,
                                   int tri_l0, int tri_lvalid,
                                   const int8_t* B_ell,
                                   int bc_kpnu,
                                   const int* bgpad, const int8_t* bcmask,
                                   const ScaleT* sa, const ScaleT* sb, const ScaleT* w,
                                   int n_i_pad, int n_i_real, int naop_r, int naux, int nocc,
                                   int n_mb, ScatterOut sc, CodesOut co,
                                   const int* kc_off)
{
  using TypeAB = int8_t;
  static_assert(KP % BKC == 0, "BKC must divide KP");
  static_assert(N_T * NJP_MMA <= 512, "ws3 TMEM: N_T·NJP ≤ 512");
  if (co.codes != nullptr && co.direct == 0) return -7;

  constexpr UMMA::Major BMJ = (BDIR || BG4) ? UMMA::Major::MN : UMMA::Major::K;
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, NJP_MMA,
                      UMMA::Major::MN, BMJ>{});

  Tensor mA = make_tensor(make_gmem_ptr((const int8_t*)nullptr),
      make_layout(make_shape(n_i_pad, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<1>{}, n_i_pad, (int64_t)n_i_pad * KP)));


  auto mB_layout = [&] {
    if constexpr (BDIR || BG4)
      return make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}, n_mb),
                         make_stride(Int<1>{}, Int<NJP_TOT>{}, Int<NJP_TOT * KP>{},
                                     (int64_t)K_DIG * NJP_TOT * KP));
    else
      return make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}, n_mb),
                         make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{},
                                     (int64_t)K_DIG * NJP_TOT * KP));
  }();
  Tensor mB = make_tensor(make_gmem_ptr((BDIR || BG4) ? (const int8_t*)nullptr : B_ell), mB_layout);
  Tensor mM = make_tensor(make_gmem_ptr((float*)nullptr),
      make_layout(make_shape(n_i_pad, Int<NJP_TOT>{}), make_stride(Int<NJP_TOT>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));
  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(Int<128>{}, Int<BKC>{}));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}));
  using SwAtomA = UMMA::Layout_MN_SW128_Atom<TypeAB>;
  using SwAtomB = cute::conditional_t<(BDIR || BG4),
      cute::conditional_t<(NJP_MMA % 128 == 0),
                          UMMA::Layout_MN_SW128_Atom<TypeAB>,
                          UMMA::Layout_MN_SW64_Atom<TypeAB>>,
      cute::conditional_t<(BKC % 128 == 0),
                          UMMA::Layout_K_SW128_Atom<TypeAB>,
                          UMMA::Layout_K_SW64_Atom<TypeAB>>>;
  auto sA_layout  = UMMA::tile_to_mma_shape(SwAtomA{}, mma_shape_A);
  auto sB_layout  = UMMA::tile_to_mma_shape(SwAtomB{}, mma_shape_B);
  auto sA_layout3 = UMMA::tile_to_mma_shape(SwAtomA{}, append(mma_shape_A, Int<K_DIG>{}));
  auto sB_layout3 = UMMA::tile_to_mma_shape(SwAtomB{}, append(mma_shape_B, Int<K_DIG>{}));
  auto sA_layout1 = UMMA::tile_to_mma_shape(SwAtomA{}, append(mma_shape_A, Int<1>{}));
  static auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                                         make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                                         make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_A1 = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout1,
                                          make_shape(Int<128>{}, Int<BKC>{}, Int<1>{}));
  static const int8_t* ck_b = B_ell;
  static int ck_n = n_i_pad, ck_m = 0;
  if (ck_b != B_ell || ck_n != n_i_pad || ck_m != n_mb) {
    tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                               make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    ck_b = B_ell; ck_n = n_i_pad; ck_m = n_mb;
  }
  using AtomA = decltype(tma_atom_A);
  using AtomB = decltype(tma_atom_B);
  using AtomA1 = decltype(tma_atom_A1);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));
  Tensor mA_tma1 = tma_atom_A1.get_tma_tensor(shape(mA));
  using SMEM = G1KcShared<TypeAB, decltype(sA_layout), decltype(sB_layout), NST>;
  int smemBytes = sizeof(SMEM);
  int n_kc = KP / BKC;
  constexpr int N_JT_C = NJP_TOT / NJP_MMA;
  int n_tiles = N_JT_C * (n_i_pad / 128);
  int n_ctas = g1_sm_count() * G1_WS3_GRID_OCC;
  if (n_ctas > n_tiles) n_ctas = n_tiles;
  dim3 dimBlock(256), dimCluster(1, 1, 1);
  dim3 dimGrid((unsigned)n_ctas, 1);


  CUtensorMap bcT_map{};
  if constexpr (BG4) {
    uint64_t gdim[2] = {(uint64_t)NJP_TOT, (uint64_t)K_DIG * (uint64_t)bc_kpnu};
    uint64_t gstr[1] = {(uint64_t)NJP_TOT};
    uint32_t bdim[2] = {(uint32_t)NJP_MMA, 1u};
    uint32_t estr[2] = {1u, 1u};
    CUresult rc0 = cuTensorMapEncodeTiled(
        &bcT_map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, (void*)B_ell, gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        (NJP_MMA % 128 == 0) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rc0 != CUDA_SUCCESS) return -9;
  }
  auto* kernel_ptr = &g1_kc_ws3_device<NJP_MMA, NST, BKC, SMEM,
                                        decltype(sA_layout3), decltype(sB_layout3),
                                        decltype(sA_layout1),
                                        decltype(mA_tma), decltype(mB_tma), decltype(mA_tma1),
                                        decltype(mM), decltype(mcM), decltype(tiled_mma),
                                        AtomA, AtomB, AtomA1,
                                        /*UNPACK=*/false, /*TRIDIR=*/true, BDIR, BG4>;
  if (cudaFuncSetAttribute((void const*)kernel_ptr,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes)
      != cudaSuccess)
    return -4;
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  auto st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kernel_ptr, mA_tma, mB_tma, mA_tma1, mM, mcM, tiled_mma,
      tma_atom_A, tma_atom_B, tma_atom_A1, sa, sb, w, sc, co, n_kc, N_JT_C, n_tiles,
      kc_off, (const int*)nullptr, (const unsigned char*)nullptr, n_mb,
      (const int8_t*)nullptr, (const int16_t*)nullptr, (const int*)nullptr,
      (int64_t)0, 0,
      tri, gpid, tri_npair, tri_lstride, tri_l0, tri_lvalid, KP,
      BDIR ? B_ell : (const int8_t*)nullptr, bc_kpnu, NJP_TOT, bgpad, bcmask, bcT_map);
  return st == cutlass::Status::kSuccess ? 0 : -1;
}


template <int KP, int NJP_TOT, int NJP_MMA, int NST = 2, int BKC = 64>
static int g1_kc_ws3_unpack_run(cudaStream_t stream,
                                const int8_t* codes_coo, const int16_t* coo_loc,
                                const int* tile_ptr, int64_t coo_nnz, int coo_naux,
                                const int8_t* B_ell,
                                const ScaleT* sa, const ScaleT* sb, const ScaleT* w,
                                int n_i_pad, int n_i_real, int naop_r, int naux, int nocc,
                                int n_mb, ScatterOut sc, CodesOut co,
                                const int* kc_off)
{
  using TypeAB = int8_t;
  static_assert(KP % BKC == 0, "BKC must divide KP");
  static_assert(N_T * NJP_MMA <= 512, "ws3 TMEM: N_T·NJP ≤ 512");
  if (co.codes != nullptr && co.direct == 0) return -7;
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, NJP_MMA, UMMA::Major::K, UMMA::Major::K>{});
  Tensor mA = make_tensor(make_gmem_ptr(codes_coo),
      make_layout(make_shape(n_i_pad, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, (int64_t)n_i_pad * KP)));
  Tensor mB = make_tensor(make_gmem_ptr(B_ell),
      make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}, n_mb),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{},
                              (int64_t)K_DIG * NJP_TOT * KP)));
  Tensor mM = make_tensor(make_gmem_ptr((float*)nullptr),
      make_layout(make_shape(n_i_pad, Int<NJP_TOT>{}), make_stride(Int<NJP_TOT>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));
  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(Int<128>{}, Int<BKC>{}));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}));
  using SwAtom = cute::conditional_t<(BKC % 128 == 0),
                                     UMMA::Layout_K_SW128_Atom<TypeAB>,
                                     UMMA::Layout_K_SW64_Atom<TypeAB>>;
  auto sA_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_A);
  auto sB_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_B);
  auto sA_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<K_DIG>{}));
  auto sB_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_B, Int<K_DIG>{}));
  auto sA_layout1 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<1>{}));
  static auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                                         make_shape(Int<128>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                                         make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_A1 = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout1,
                                          make_shape(Int<128>{}, Int<BKC>{}, Int<1>{}));
  static const int8_t* ck_b = B_ell;
  static int ck_n = 0, ck_m = 0;
  if (ck_b != B_ell || ck_n != n_i_pad || ck_m != n_mb) {
    tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                               make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    ck_b = B_ell; ck_n = n_i_pad; ck_m = n_mb;
  }
  using AtomA = decltype(tma_atom_A);
  using AtomB = decltype(tma_atom_B);
  using AtomA1 = decltype(tma_atom_A1);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));
  Tensor mA_tma1 = tma_atom_A1.get_tma_tensor(shape(mA));
  using SMEM = G1KcShared<TypeAB, decltype(sA_layout), decltype(sB_layout), NST>;
  int smemBytes = sizeof(SMEM);
  int n_kc = KP / BKC;
  constexpr int N_JT_C = NJP_TOT / NJP_MMA;
  int n_tiles = N_JT_C * (n_i_pad / 128);
  int n_ctas = g1_sm_count() * G1_WS3_GRID_OCC;
  if (n_ctas > n_tiles) n_ctas = n_tiles;
  dim3 dimBlock(256), dimCluster(1, 1, 1);
  dim3 dimGrid((unsigned)n_ctas, 1);
  auto* kernel_ptr = &g1_kc_ws3_device<NJP_MMA, NST, BKC, SMEM,
                                        decltype(sA_layout3), decltype(sB_layout3),
                                        decltype(sA_layout1),
                                        decltype(mA_tma), decltype(mB_tma), decltype(mA_tma1),
                                        decltype(mM), decltype(mcM), decltype(tiled_mma),
                                        AtomA, AtomB, AtomA1, /*UNPACK=*/true>;
  if (cudaFuncSetAttribute((void const*)kernel_ptr,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes)
      != cudaSuccess)
    return -4;
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  auto st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kernel_ptr, mA_tma, mB_tma, mA_tma1, mM, mcM, tiled_mma,
      tma_atom_A, tma_atom_B, tma_atom_A1, sa, sb, w, sc, co, n_kc, N_JT_C, n_tiles,
      kc_off, (const int*)nullptr, (const unsigned char*)nullptr, n_mb,
      codes_coo, coo_loc, tile_ptr, coo_nnz, coo_naux,
      (const int8_t*)nullptr, (const int*)nullptr, (int64_t)0, 0, 0, 0, 0,
      (const int8_t*)nullptr, 0, 0, (const int*)nullptr,
      (const int8_t*)nullptr, CUtensorMap{});
  return st == cutlass::Status::kSuccess ? 0 : -1;
}


template <int NJP_MMA, int NST, int BKC, class SharedStorage,
          class ASmem3, class BSmem3,
          class ATensor, class BTensor, class MTensor, class CoordTensor,
          class TiledMMA, class TmaAtomA, class TmaAtomB>
__global__ static void __launch_bounds__(256, 1)
g1_kc_ws4_device(ATensor mA_tma, BTensor mB_tma, MTensor mM, CoordTensor mcM,
                 TiledMMA tiled_mma,
                 CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
                 CUTE_GRID_CONSTANT TmaAtomB const tma_atom_B,
                 ScaleT const* __restrict__ sa,
                 ScaleT const* __restrict__ sb,
                 ScaleT const* __restrict__ w,
                 ScatterOut scatter, CodesOut codes,
                 int n_kc, int n_jt, int n_tiles,
                 const int* __restrict__ kc_off, const int* __restrict__ kc_list)
{
  extern __shared__ char shared_memory[];
  SharedStorage& ss = *reinterpret_cast<SharedStorage*>(shared_memory);
  ThrMMA cta_mma = tiled_mma.get_slice(Int<0>{});
  Tensor tCsA3 = make_tensor(ss.tensor_sA(0, 0).data(), ASmem3{});
  Tensor tCsB3 = make_tensor(ss.tensor_sB(0, 0).data(), BSmem3{});
  int warp = threadIdx.x / 32;

  using TmemAllocator = cute::TMEM::Allocator1Sm;
  TmemAllocator tmem_allocator{};
  if (threadIdx.x < 32) tmem_allocator.allocate(G1_TMEM_COLS, &ss.tmem_base_ptr);
  __syncthreads();
  uint32_t tmem_base = ss.tmem_base_ptr;
  constexpr uint32_t DP_HALF = (16u << 16);
  constexpr bool DBUF = (N_T * NJP_MMA <= 512);

  if (threadIdx.x == 0) {
    CUTE_UNROLL
    for (int st = 0; st < NST; ++st) {
      cute::initialize_barrier(ss.mma_barrier[st], 1);
      cute::initialize_barrier(ss.tma_barrier[st], 1);
    }
    cute::initialize_barrier(ss.acc_full[0], 1);
    cute::initialize_barrier(ss.acc_full[1], 1);
    cute::initialize_barrier(ss.acc_empty[0], 128);
    cute::initialize_barrier(ss.acc_empty[1], 128);
  }
  __syncthreads();

  Tensor gM0 = local_tile(mM, make_shape(Int<64>{}, Int<NJP_MMA>{}), make_coord(0, 0));
  Tensor tCgM0 = cta_mma.partition_C(gM0);

  auto nkc_of_tile = [&](int tile) {
    int rb = (tile / n_jt) >> 1;
    return kc_off ? (kc_off[rb + 1] - kc_off[rb]) : n_kc;
  };

  if (warp == 0) {

#if defined(G1_WS4_DBG)
    if (blockIdx.x == 0 && threadIdx.x == 0)
      printf("WS4dbg n_tiles=%d n_jt=%d n_kc=%d n_i_pad=%d grid=%d NJP_MMA=%d\n",
             n_tiles, n_jt, n_kc, (int)size<0>(mM), gridDim.x, NJP_MMA);
#endif
    int mma_phase[NST] = {};
    bool mma_pend[NST] = {};
    int i_tile = blockIdx.x, i_kc = 0;
    int i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
    auto skip_empty = [&]() {
      while (i_tile < n_tiles && i_kc >= i_nkc) {
        i_tile += gridDim.x; i_kc = 0;
        i_nkc = (i_tile < n_tiles) ? nkc_of_tile(i_tile) : 0;
      }
    };
    skip_empty();
    int64_t q = 0;
    while (i_tile < n_tiles) {
      int st = (int)(q % NST);
      if (mma_pend[st]) {
        cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
        mma_phase[st] ^= 1; mma_pend[st] = false;
      }
      if (threadIdx.x == 0) {
        int rb = i_tile / n_jt, jt = i_tile - (i_tile / n_jt) * n_jt;
        Tensor gA = local_tile(mA_tma, make_shape(Int<64>{}, Int<BKC>{}, Int<K_DIG>{}),
                               make_coord(rb, _, 0));
        Tensor gB = local_tile(mB_tma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}),
                               make_coord(jt, _, 0));
        Tensor tCgA = cta_mma.partition_A(gA);
        Tensor tCgB = cta_mma.partition_B(gB);
        auto [tAgA, tAsA0] = tma_partition(tma_atom_A, Int<0>{}, Layout<_1>{},
                                           group_modes<0,4>(tCsA3), group_modes<0,4>(tCgA));
        auto [tBgB, tBsB0] = tma_partition(tma_atom_B, Int<0>{}, Layout<_1>{},
                                           group_modes<0,4>(tCsB3), group_modes<0,4>(tCgB));
        int txb = (size(tAsA0) + size(tBsB0)) * int(sizeof(int8_t));
        cute::set_barrier_transaction_bytes(ss.tma_barrier[st], txb);
        Tensor tAsA_st = make_tensor(ss.tensor_sA(st, 0).data(), layout(tAsA0));
        Tensor tBsB_st = make_tensor(ss.tensor_sB(st, 0).data(), layout(tBsB0));
        int kc = kc_list ? (int)kc_list[kc_off[rb >> 1] + i_kc] : i_kc;
        copy(tma_atom_A.with(ss.tma_barrier[st]), tAgA(_, kc), tAsA_st);
        copy(tma_atom_B.with(ss.tma_barrier[st]), tBgB(_, kc), tBsB_st);
      }
      mma_pend[st] = true;
      ++q; ++i_kc; skip_empty();
    }
  } else if (warp == 1) {

    Tensor tCtAcc = cta_mma.make_fragment_C(tCgM0);
    bool t_init[2][N_T];
    int tma_phase[NST] = {}, mma_phase[NST] = {};
    bool mma_pend[NST] = {};
    int acc_empty_phase[2] = {};
    bool first_use[2] = {true, true};
    int64_t q = 0;
    int vld = 0;
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
      int nkc_eff = nkc_of_tile(tile);
      if (nkc_eff <= 0) continue;
      int buf = DBUF ? (vld++ & 1) : 0;
      uint32_t buf_dp = buf ? DP_HALF : 0u;
      if (!first_use[buf]) {
        cute::wait_barrier(ss.acc_empty[buf], acc_empty_phase[buf]);
        acc_empty_phase[buf] ^= 1;
      }
      first_use[buf] = false;
      CUTE_UNROLL
      for (int t = 0; t < N_T; ++t) t_init[buf][t] = false;
      for (int it = 0; it < nkc_eff; ++it) {
        int st = (int)(q % NST);
        cute::wait_barrier(ss.tma_barrier[st], tma_phase[st]);
        tma_phase[st] ^= 1;
        if (mma_pend[st]) {
          cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
          mma_phase[st] ^= 1; mma_pend[st] = false;
        }
        uint32_t tb = tmem_base + buf_dp;
        CUTE_UNROLL
        for (int s = 0; s < K_DIG; ++s) {
          Tensor tCrA = cta_mma.make_fragment_A(ss.tensor_sA(st, s));
          int n_u = (CUT - s + 1 < K_DIG) ? CUT - s + 1 : K_DIG;
          for (int u = 0; u < n_u; ++u) {
            int t = s + u;
            Tensor tCrB = cta_mma.make_fragment_B(ss.tensor_sB(st, u));
            tCtAcc.data() = tb + t * NJP_MMA;
            tiled_mma.accumulate_ = t_init[buf][t] ? UMMA::ScaleOut::One : UMMA::ScaleOut::Zero;
            t_init[buf][t] = true;
            for (int kk = 0; kk < size<2>(tCrA); ++kk) {
              gemm(tiled_mma, tCrA(_,_,kk), tCrB(_,_,kk), tCtAcc);
              tiled_mma.accumulate_ = UMMA::ScaleOut::One;
            }
          }
        }
        cutlass::arch::umma_arrive(&ss.mma_barrier[st]);
        mma_pend[st] = true;
        ++q;
      }
      CUTE_UNROLL
      for (int st = 0; st < NST; ++st) {
        if (mma_pend[st]) {
          cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
          mma_phase[st] ^= 1; mma_pend[st] = false;
        }
      }
      if (threadIdx.x == 32) cute::arrive_barrier(ss.acc_full[buf]);
    }
  } else if (threadIdx.x >= 128) {

    Tensor tAccE = cta_mma.make_fragment_C(tCgM0);
    tAccE.data() = tmem_base;
    TiledCopy tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_16dp32b32x{}, tAccE);
    ThrCopy   thr_t2r   = tiled_t2r.get_slice(threadIdx.x - 128);
    int acc_full_phase[2] = {};
    int vld = 0;
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
      if (nkc_of_tile(tile) <= 0) continue;
      int buf = DBUF ? (vld++ & 1) : 0;
      uint32_t buf_dp = buf ? DP_HALF : 0u;
      cute::wait_barrier(ss.acc_full[buf], acc_full_phase[buf]);
      acc_full_phase[buf] ^= 1;
      int rb = tile / n_jt, jt = tile - (tile / n_jt) * n_jt;
      Tensor gM  = local_tile(mM,  make_shape(Int<64>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
      Tensor gcM = local_tile(mcM, make_shape(Int<64>{}, Int<NJP_MMA>{}), make_coord(rb, jt));
      Tensor tCgM  = cta_mma.partition_C(gM);
      Tensor tCgcM = cta_mma.partition_C(gcM);
      uint32_t tb = tmem_base + buf_dp;
      Tensor tDgcM = thr_t2r.partition_D(tCgcM);
      Tensor tDrAcc = make_tensor<int32_t>(shape(thr_t2r.partition_D(tCgM)));
      Tensor tDrM   = make_tensor<MasterT>(shape(thr_t2r.partition_D(tCgM)));
      CUTE_UNROLL
      for (int i = 0; i < size(tDrM); ++i) tDrM(i) = MasterT(0);
      for (int t = 0; t < N_T; ++t) {
        tAccE.data() = tb + t * NJP_MMA;
        Tensor tDtAcc_t = thr_t2r.partition_S(tAccE);
        copy(tiled_t2r, tDtAcc_t, tDrAcc);
        MasterT wt = w[t];
        CUTE_UNROLL
        for (int i = 0; i < size(tDrM); ++i)
          tDrM(i) += wt * static_cast<MasterT>(tDrAcc(i));
      }
      cutlass::arch::fence_view_async_tmem_load();
      cute::arrive_barrier(ss.acc_empty[buf]);
      if (codes.codes != nullptr) {
        if (codes.direct == 4)      codes_epi_packed(tDrM, tDgcM, sa, sb, codes);
        else if (codes.direct >= 1) codes_epi_direct(tDrM, tDgcM, sa, sb, codes);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    tmem_allocator.release_allocation_lock();
    tmem_allocator.free(tmem_base, G1_TMEM_COLS);
  }
}


template <int KP, int NJP_TOT, int NJP_MMA, int NST = 2, int BKC = 128>
static int g1_kc_ws4_run(cudaStream_t stream, const int8_t* A_codes, const int8_t* B_codes,
                         const ScaleT* sa, const ScaleT* sb, const ScaleT* w,
                         int n_i_pad, int n_i_real, int nao, int naux, int nocc,
                         ScatterOut sc, CodesOut co,
                         const int* kc_off = nullptr, const int* kc_list = nullptr)
{
  using TypeAB = int8_t;
  static_assert(KP % BKC == 0, "BKC must divide KP");
  static_assert(N_T * NJP_MMA <= 512, "ws4 TMEM requires N_T * NJP <= 512 (DP-stack 2buf)");
  if (co.codes != nullptr && co.direct == 0) return -7;
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 64, NJP_MMA, UMMA::Major::K, UMMA::Major::K>{});
  Tensor mA = make_tensor(make_gmem_ptr(A_codes),
      make_layout(make_shape(n_i_pad, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, (int64_t)n_i_pad * KP)));
  Tensor mB = make_tensor(make_gmem_ptr(B_codes),
      make_layout(make_shape(Int<NJP_TOT>{}, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP_TOT * KP>{})));
  Tensor mM = make_tensor(make_gmem_ptr((float*)nullptr),
      make_layout(make_shape(n_i_pad, Int<NJP_TOT>{}), make_stride(Int<NJP_TOT>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));
  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(Int<64>{}, Int<BKC>{}));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(Int<NJP_MMA>{}, Int<BKC>{}));
  using SwAtom = cute::conditional_t<(BKC % 128 == 0),
                                     UMMA::Layout_K_SW128_Atom<TypeAB>,
                                     UMMA::Layout_K_SW64_Atom<TypeAB>>;
  auto sA_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_A);
  auto sB_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_B);
  auto sA_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_A, Int<K_DIG>{}));
  auto sB_layout3 = UMMA::tile_to_mma_shape(SwAtom{}, append(mma_shape_B, Int<K_DIG>{}));
  static auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                                         make_shape(Int<64>{}, Int<BKC>{}, Int<K_DIG>{}));
  static auto tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                                         make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
  static const int8_t* ck_a = A_codes;
  static const int8_t* ck_b = B_codes;
  static int ck_n = n_i_pad;
  if (ck_a != A_codes || ck_b != B_codes || ck_n != n_i_pad) {
    tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout3,
                               make_shape(Int<64>{}, Int<BKC>{}, Int<K_DIG>{}));
    tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout3,
                               make_shape(Int<NJP_MMA>{}, Int<BKC>{}, Int<K_DIG>{}));
    ck_a = A_codes; ck_b = B_codes; ck_n = n_i_pad;
  }
  using AtomA = decltype(tma_atom_A);
  using AtomB = decltype(tma_atom_B);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));
  using SMEM = G1KcShared<TypeAB, decltype(sA_layout), decltype(sB_layout), NST>;
  int smemBytes = sizeof(SMEM);
  int n_kc = KP / BKC;
  constexpr int N_JT_C = NJP_TOT / NJP_MMA;
  int n_tiles = N_JT_C * (n_i_pad / 64);
  int n_ctas = g1_sm_count();
  if (n_ctas > n_tiles) n_ctas = n_tiles;
  dim3 dimBlock(256), dimCluster(1, 1, 1);
  dim3 dimGrid((unsigned)n_ctas, 1);
  auto* kernel_ptr = &g1_kc_ws4_device<NJP_MMA, NST, BKC, SMEM,
                                        decltype(sA_layout3), decltype(sB_layout3),
                                        decltype(mA_tma), decltype(mB_tma),
                                        decltype(mM), decltype(mcM), decltype(tiled_mma),
                                        AtomA, AtomB>;
  if (cudaFuncSetAttribute((void const*)kernel_ptr,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes)
      != cudaSuccess)
    return -4;
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  auto st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kernel_ptr, mA_tma, mB_tma, mM, mcM, tiled_mma,
      tma_atom_A, tma_atom_B, sa, sb, w, sc, co, n_kc, N_JT_C, n_tiles,
      kc_off, kc_list);
  return st == cutlass::Status::kSuccess ? 0 : -1;
}

// Canonical BASE-256 host split; plane zero is the MSB signed byte.
static void digit_split_host(const std::vector<double>& X, int rows, int K, int Kp,
                             std::vector<int8_t>& digs, std::vector<float>& scale)
{
  digs.assign((size_t)K_DIG * rows * Kp, 0);
  scale.assign(rows, 0.f);
  for (int r = 0; r < rows; ++r) {
    double amax = 0;
    for (int c = 0; c < K; ++c) amax = fmax(amax, fabs(X[(size_t)r * K + c]));
    constexpr double q5 = 127.0 * (1.0 + 256.0 + 256.0*256.0 +
        256.0*256.0*256.0 + 256.0*256.0*256.0*256.0);
    double s = fmax(amax, 1e-300) * (256.0*256.0*256.0*256.0) / q5;
    scale[r] = (float)s;
    const double u = s / (256.0*256.0*256.0*256.0);
    const long long limit = (long long)q5;
    for (int c = 0; c < K; ++c) {
      long long q = llrint(X[(size_t)r * K + c] / u);
      if (q < -limit || q > limit) throw std::overflow_error("BASE-256 digit overflow");
      for (int t = K_DIG - 1; t >= 0; --t) {
        const int low = (int)(q & 255); const int d = low >= 128 ? low - 256 : low;
        digs[((size_t)t * rows + r) * Kp + c] = (int8_t)d;
        q = (q - d) / 256;
      }
      if (q || digs[(size_t)r * Kp + c] == (int8_t)-128)
        throw std::overflow_error("non-canonical BASE-256 digit");
    }
  }
}

template <int KP, int NJP, int NST = 2>
int run_g1(int n_i, int K, bool bench, bool verify)
{
  using TypeAB = int8_t;
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, NJP, UMMA::Major::K, UMMA::Major::K>{});

  auto bM = Int<128>{};
  auto bN = Int<NJP>{};
  auto bK = Int<KP>{};
  auto mma_tiler = make_shape(bM, bN, bK);

  std::vector<int8_t> Ad, Bd;
  std::vector<ScaleT> sa(n_i, 1), sb(NJP, 1);
  std::vector<ScaleT> w(N_T);
  std::vector<float> sa_f, sb_f;
  std::vector<double> P, Ct;
  for (int t = 0; t < N_T; ++t) w[t] = (ScaleT)pow(256.0, -t);

  if (verify) {
    P.assign((size_t)n_i * K, 0);
    Ct.assign((size_t)NJP * K, 0);
    srand(11);
    for (auto& v : P)  v = (rand() / (double)RAND_MAX - 0.5) * 2.0;
    for (auto& v : Ct) v = (rand() / (double)RAND_MAX - 0.5) * 2.0;
    digit_split_host(P, n_i, K, KP, Ad, sa_f);
    digit_split_host(Ct, NJP, K, KP, Bd, sb_f);
    for (int i = 0; i < n_i; ++i) sa[i] = (ScaleT)sa_f[i];
    for (int j = 0; j < NJP; ++j) sb[j] = (ScaleT)sb_f[j];
  } else {
    Ad.resize((size_t)K_DIG * n_i * KP);
    Bd.resize((size_t)K_DIG * NJP * KP);
    srand(3);
    for (size_t i = 0; i < Ad.size(); ++i) Ad[i] = (int8_t)(rand() % 255 - 127);
    for (size_t i = 0; i < Bd.size(); ++i) Bd[i] = (int8_t)(rand() % 255 - 127);
  }

  int8_t *dA, *dB; float *dM; ScaleT *dsa, *dsb, *dw;
  cudaMalloc(&dA, Ad.size());
  cudaMalloc(&dB, Bd.size());
  cudaMalloc(&dM, sizeof(float) * (size_t)n_i * NJP);
  cudaMalloc(&dsa, sizeof(ScaleT) * n_i);
  cudaMalloc(&dsb, sizeof(ScaleT) * NJP);
  cudaMalloc(&dw, sizeof(ScaleT) * N_T);
  cudaMemcpy(dA, Ad.data(), Ad.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dB, Bd.data(), Bd.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dsa, sa.data(), sizeof(ScaleT) * n_i, cudaMemcpyHostToDevice);
  cudaMemcpy(dsb, sb.data(), sizeof(ScaleT) * NJP, cudaMemcpyHostToDevice);
  cudaMemcpy(dw, w.data(), sizeof(ScaleT) * N_T, cudaMemcpyHostToDevice);


  Tensor mA = make_tensor(make_gmem_ptr(dA),
      make_layout(make_shape(n_i, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, (int64_t)n_i * KP)));
  Tensor mB = make_tensor(make_gmem_ptr(dB),
      make_layout(make_shape(Int<NJP>{}, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP * KP>{})));
  Tensor mM = make_tensor(make_gmem_ptr(dM),
      make_layout(make_shape(n_i, Int<NJP>{}), make_stride(Int<NJP>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));

  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(bM, bK));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(bN, bK));
  auto sA_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeAB>{}, mma_shape_A);
  auto sB_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeAB>{}, mma_shape_B);


  Copy_Atom tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout, make_shape(bM, bK));
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Copy_Atom tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout, make_shape(bN, bK));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));

  using SMEM = G1Shared<TypeAB, decltype(sA_layout), decltype(sB_layout), NST>;
  int smemBytes = sizeof(SMEM);

  dim3 dimBlock(128);
  dim3 dimCluster(1, 1, 1);
  dim3 dimGrid((unsigned)(n_i / 128), 1);

  auto* kernel_ptr = &g1_fused_device<NST, SMEM, decltype(mA_tma), decltype(mB_tma), decltype(mM),
                                      decltype(mcM), decltype(mma_tiler), decltype(tiled_mma),
                                      decltype(tma_atom_A), decltype(tma_atom_B)>;
  cudaFuncSetAttribute(kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes);

  ScatterOut sc{nullptr, 0, 0, 0, 0};
  CodesOut co{nullptr, nullptr, 0, 0, 0, 0, 0};
  auto launch = [&]() {
    cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes};
    return cutlass::launch_kernel_on_cluster(
        params, (void const*)kernel_ptr, mA_tma, mB_tma, mM, mcM, mma_tiler, tiled_mma,
        tma_atom_A, tma_atom_B, dsa, dsb, dw, sc, co);
  };

  if (launch() != cutlass::Status::kSuccess) { printf("launch FAIL\n"); return 1; }
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) { printf("exec FAIL: %s\n", cudaGetErrorString(err)); return 1; }

  printf("[g1_fused_tma KP=%d NJP=%d] n_i=%d  SMEM=%.0fKB  grid=%u\n",
         KP, NJP, n_i, smemBytes / 1024.0, dimGrid.x);

  if (verify) {
    std::vector<float> hM((size_t)n_i * NJP);
    cudaMemcpy(hM.data(), dM, sizeof(float) * hM.size(), cudaMemcpyDeviceToHost);
    double max_rel_digit = 0, max_rel_exact = 0;
    for (int i = 0; i < n_i; i += 7)
      for (int j = 0; j < NJP; j += 3) {
        double acc = 0;
        for (int t = 0; t < N_T; ++t) {
          double dsum = 0;
          for (int s = 0; s <= t && s < K_DIG; ++s) {
            int u = t - s;
            if (u >= K_DIG) continue;
            double a_dot = 0;
            for (int c = 0; c < KP; ++c)
              a_dot += (double)Ad[((size_t)s * n_i + i) * KP + c] *
                       (double)Bd[((size_t)u * NJP + j) * KP + c];
            dsum += a_dot;
          }
          acc += pow(256.0, -t) * dsum;
        }
        double ref_digit = (double)sa[i] * (double)sb[j] * acc;
        double exact = 0;
        for (int c = 0; c < K; ++c) exact += P[(size_t)i * K + c] * Ct[(size_t)j * K + c];
        double got = hM[(size_t)i * NJP + j];
        double rd = fabs(got - ref_digit) / fmax(fabs(ref_digit), 1e-9);
        double re = fabs(got - exact) / fmax(fabs(exact), 1e-9);
        if (rd > max_rel_digit) max_rel_digit = rd;
        if (re > max_rel_exact) max_rel_exact = re;
      }
    printf("  vs digit-ref: max_rel=%.3e | vs exact fp64: max_rel=%.3e  => %s\n",
           max_rel_digit, max_rel_exact,
           max_rel_digit < 5e-5 ? "CORRECT" : "MISMATCH");
    if (max_rel_digit >= 5e-5) return 1;
  }

  if (bench) {
    for (int i = 0; i < 3; ++i) launch();
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int reps = 20;
    cudaEventRecord(e0);
    for (int i = 0; i < reps; ++i) launch();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    ms /= reps;
    double a_gb = (double)K_DIG * n_i * KP / 1e9;
    double m_gb = (double)n_i * NJP * 4 / 1e9;
    printf("  bench: %.3f ms | A(1x) %.2fGB + M %.2fGB -> %.2f TB/s | diag2s G1=1.007ms -> %.2fx\n",
           ms, a_gb, m_gb, (a_gb + m_gb) / (ms * 1e-3) / 1e3, 1.007 / ms);
  }

  cudaFree(dA); cudaFree(dB); cudaFree(dM); cudaFree(dsa); cudaFree(dsb); cudaFree(dw);
  return 0;
}


// sa (n_i_pad) fp32, sb (NJP) fp32, w (N_T) fp32, Mflat (nao, naux*nocc) fp32
template <int KP, int NJP, int NST = 2>
static int g1_lib_run(cudaStream_t stream, const int8_t* A_codes, const int8_t* B_codes,
                      const ScaleT* sa, const ScaleT* sb, const ScaleT* w,
                      float* Mflat, int n_i_pad, int n_i_real, int nao, int naux, int nocc,
                      CodesOut co = CodesOut{nullptr, nullptr, 0, 0, 0, 0, 0, 0})
{
  using TypeAB = int8_t;
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_S8_SS<int8_t, int8_t, int32_t, 128, NJP, UMMA::Major::K, UMMA::Major::K>{});
  auto bM = Int<128>{};
  auto bN = Int<NJP>{};
  auto bK = Int<KP>{};
  auto mma_tiler = make_shape(bM, bN, bK);

  Tensor mA = make_tensor(make_gmem_ptr(A_codes),
      make_layout(make_shape(n_i_pad, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, (int64_t)n_i_pad * KP)));
  Tensor mB = make_tensor(make_gmem_ptr(B_codes),
      make_layout(make_shape(Int<NJP>{}, Int<KP>{}, Int<K_DIG>{}),
                  make_stride(Int<KP>{}, Int<1>{}, Int<NJP * KP>{})));

  Tensor mM = make_tensor(make_gmem_ptr(Mflat),
      make_layout(make_shape(n_i_pad, Int<NJP>{}), make_stride(Int<NJP>{}, Int<1>{})));
  Tensor mcM = make_identity_tensor(shape(mM));

  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(bM, bK));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(bN, bK));
  auto sA_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeAB>{}, mma_shape_A);
  auto sB_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeAB>{}, mma_shape_B);
  using AtomA = decltype(make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout, make_shape(bM, bK)));
  using AtomB = decltype(make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout, make_shape(bN, bK)));


  struct PlanCache {
    const int8_t* a = nullptr;
    const int8_t* b = nullptr;
    int n_i_pad = 0;
    alignas(64) unsigned char atomA[sizeof(AtomA)];
    alignas(64) unsigned char atomB[sizeof(AtomB)];
  };
  static PlanCache cache;
  if (cache.a != A_codes || cache.b != B_codes || cache.n_i_pad != n_i_pad) {
    new (cache.atomA) AtomA(make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout, make_shape(bM, bK)));
    new (cache.atomB) AtomB(make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout, make_shape(bN, bK)));
    cache.a = A_codes; cache.b = B_codes; cache.n_i_pad = n_i_pad;
  }
  AtomA const& tma_atom_A = *reinterpret_cast<AtomA const*>(cache.atomA);
  AtomB const& tma_atom_B = *reinterpret_cast<AtomB const*>(cache.atomB);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));

  using SMEM = G1Shared<TypeAB, decltype(sA_layout), decltype(sB_layout), NST>;
  int smemBytes = sizeof(SMEM);
  dim3 dimBlock(128), dimCluster(1, 1, 1), dimGrid((unsigned)(n_i_pad / 128), 1);

  auto* kernel_ptr = &g1_fused_device<NST, SMEM, decltype(mA_tma), decltype(mB_tma), decltype(mM),
                                      decltype(mcM), decltype(mma_tiler), decltype(tiled_mma),
                                      AtomA, AtomB>;
  if (cudaFuncSetAttribute((void const*)kernel_ptr,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes)
      != cudaSuccess)
    return -4;
  ScatterOut sc{co.codes ? nullptr : Mflat, n_i_real, nao, naux, nocc};
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  auto st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kernel_ptr, mA_tma, mB_tma, mM, mcM, mma_tiler, tiled_mma,
      tma_atom_A, tma_atom_B, sa, sb, w, sc, co);
  return st == cutlass::Status::kSuccess ? 0 : -1;
}

#ifndef G1_KC_PIPE
#define G1_KC_PIPE 0
#endif

#endif  // CUTLASS_ARCH_MMA_SM100_SUPPORTED
#endif  // TCGEN05_G1_FUSED_CUH_
