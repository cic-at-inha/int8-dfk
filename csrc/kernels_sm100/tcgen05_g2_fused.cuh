#ifndef TCGEN05_G2_FUSED_CUH_
#define TCGEN05_G2_FUSED_CUH_


#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>

#include <cutlass/arch/barrier.h>
#include <cutlass/cluster_launch.hpp>

#include <cute/tensor.hpp>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/numeric/integral_constant.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

using namespace cute;

#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)

#if defined(G2_OCC_PROBE)

#define G2_OCC_NSM 256
__device__ int g2_occ_live[G2_OCC_NSM];
__device__ int g2_occ_max[G2_OCC_NSM];
__device__ __forceinline__ unsigned g2_smid() {
  unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s & (G2_OCC_NSM - 1);
}
extern "C" __attribute__((visibility("default")))
int g2_occ_read(int* out_max, int n) {
  if (n > G2_OCC_NSM) n = G2_OCC_NSM;
  return cudaMemcpyFromSymbol(out_max, g2_occ_max, n * sizeof(int)) == cudaSuccess ? 0 : -1;
}
extern "C" __attribute__((visibility("default")))
int g2_occ_reset() {
  static const int z[G2_OCC_NSM] = {};
  if (cudaMemcpyToSymbol(g2_occ_live, z, sizeof(z)) != cudaSuccess) return -1;
  return cudaMemcpyToSymbol(g2_occ_max, z, sizeof(z)) == cudaSuccess ? 0 : -2;
}
#endif


#ifndef G2_NSL
#define G2_NSL 3
#endif
#ifndef G2_TLO
#define G2_TLO 0
#endif
#ifndef G2_THI
#define G2_THI (2 * G2_NSL - 2)
#endif
#ifndef G2_BK
#define G2_BK 128
#endif
#ifndef G2_NST
#define G2_NST 2
#endif
#ifndef G2_NZ_TMA
#define G2_NZ_TMA 0
#endif
#ifndef G2_DETERMINISTIC
#define G2_DETERMINISTIC 0
#endif
#ifndef G2_NFOLD
#define G2_NFOLD 0
#endif
static constexpr int N_SL = G2_NSL;
static constexpr int T_LO = G2_TLO;
static constexpr int T_HI = G2_THI;
static constexpr int N_TD = T_HI - T_LO + 1;


#ifndef G2_2SM
#define G2_2SM 0
#endif
#if G2_2SM
#if defined(G2_WS) && G2_WS
#error "G2_2SM is supported only with G2_WS=0"
#endif
static constexpr int BM_G2 = 256;
#else
static constexpr int BM_G2 = 128;
#endif


#ifndef G2_TMEM_COLS
#define G2_TMEM_COLS 512
#endif


static constexpr int BN_G2 = ((G2_TMEM_COLS / N_TD) / 16 * 16) > 128 ? 128
                                                                     : ((G2_TMEM_COLS / N_TD) / 16 * 16);
static constexpr int BK_G2 = G2_BK;
static constexpr int NST_G2 = G2_NST;
static constexpr int TMEM_STRIDE_G2 = BN_G2;
static_assert(N_TD * BN_G2 <= G2_TMEM_COLS, "TMEM column limit exceeded");
static_assert(BK_G2 == 128 || BK_G2 == 64 || BK_G2 == 32, "Only SW128/64/32 atoms are supported");
#if G2_NFOLD
// The wide-N view relies on four consecutive 64-column B planes being laid
// out exactly like one N=256 operand, and on those columns addressing four
// adjacent TMEM diagonals.  Keep the experimental path deliberately narrow
// until other grades have their own layout/equivalence gates.
static_assert(N_SL == 5 && T_LO == 1 && T_HI == 8 && BN_G2 == 64,
              "G2_NFOLD currently supports fused64 N5/TLO1/THI8/BN64 only");
static_assert(!G2_2SM, "G2_NFOLD 2SM mapping has not been validated");
#endif

template <class TypeAB, class ASmemLayout, class BSmemLayout>
struct G2Shared
{

  alignas(128) cute::ArrayEngine<TypeAB, NST_G2 * N_SL * cute::cosize_v<ASmemLayout>> A;
  alignas(128) cute::ArrayEngine<TypeAB, NST_G2 * N_SL * cute::cosize_v<BSmemLayout>> B;
  alignas(16) cute::uint64_t mma_barrier[NST_G2];
  alignas(16) cute::uint64_t tma_barrier[NST_G2];
  alignas(16) cute::uint32_t tmem_base_ptr;

  alignas(16) cute::uint32_t t_any_bits;

  CUTE_DEVICE constexpr auto tensor_sA(int st, int p)
  { return make_tensor(make_smem_ptr(A.begin() + (st * N_SL + p) * cute::cosize_v<ASmemLayout>),
                       ASmemLayout{}); }
  CUTE_DEVICE constexpr auto tensor_sB(int st, int p)
  { return make_tensor(make_smem_ptr(B.begin() + (st * N_SL + p) * cute::cosize_v<BSmemLayout>),
                       BSmemLayout{}); }
};


template <class SharedStorage, class CTensor, class MmaTiler, class TiledMMA,
          class TmaAtomA, class TmaAtomB
#if G2_NFOLD
          , class TiledMMA192, class TiledMMA256
#endif
          >
__global__ static void
g2_fused_device(CTensor mC_tma,          // (NAOP, Kp, N_SL) TMA coord tensor (codes)
                double* __restrict__ Kout,
                double const* __restrict__ base,  // (nao) per-μ scale
                MmaTiler mma_tiler,
                TiledMMA tiled_mma,
                CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
                CUTE_GRID_CONSTANT TmaAtomB const tma_atom_B,
#if G2_NFOLD
                TiledMMA192 tiled_mma192,
                TiledMMA256 tiled_mma256,
#endif
                int nao, int64_t deterministic_stride,
                int n_xt, int n_yt, int kb_per_cta, int n_kblk, int tri, int tile_map,
                const unsigned char* __restrict__ nzmask,
                const unsigned char* __restrict__ otilemask)  // sparse-output: (n_xt×n_yt) uint8,


{
  extern __shared__ char shared_memory[];
  SharedStorage& ss = *reinterpret_cast<SharedStorage*>(shared_memory);

#if G2_2SM

  int tile_id = blockIdx.x / 2;
#else
  int tile_id = blockIdx.x;
#endif
  int tx, ty;
  if (tile_map == 1) {


    int id = tile_id;
    tx = 0;
    for (;;) {

      int ty_min = (tx * BM_G2) / BN_G2;
      int run = n_yt - ty_min;
      if (run <= 0) { tx += 1; continue; }
      if (id < run) { ty = ty_min + id; break; }
      id -= run;
      tx += 1;
      if (tx >= n_xt) return;
    }
  } else if (tile_map == 2) {


    constexpr int G_SW = 16;
    int nfull = n_yt / G_SW;
    int full_blocks = nfull * G_SW * n_xt;
    if (tile_id < full_blocks) {
      int bpg = G_SW * n_xt;
      int grp = tile_id / bpg, rem = tile_id % bpg;
      tx = rem / G_SW;
      ty = grp * G_SW + rem % G_SW;
    } else {
      int rem = tile_id - full_blocks;
      int ty0 = nfull * G_SW;
      int gsz = n_yt - ty0;
      if (gsz <= 0) return;
      tx = rem / gsz;
      ty = ty0 + rem % gsz;
      if (tx >= n_xt) return;
    }
    if (tri && (int64_t)tx * BM_G2 >= (int64_t)ty * BN_G2 + BN_G2) return;
  } else {
    tx = tile_id % n_xt;
    ty = tile_id / n_xt;

    if (tri && (int64_t)tx * BM_G2 >= (int64_t)ty * BN_G2 + BN_G2) return;
  }

  if (otilemask && otilemask[(size_t)tx * n_yt + ty] == 0) return;
  int kb0 = blockIdx.y * kb_per_cta;
  int kb1 = (kb0 + kb_per_cta < n_kblk) ? kb0 + kb_per_cta : n_kblk;
  if (kb0 >= n_kblk) return;

#if G2_2SM


  auto cluster_shape_g2 = make_shape(Int<2>{}, Int<1>{}, Int<1>{});
  Layout cluster_layout_vmnk = tiled_divide(make_layout(cluster_shape_g2),
                                            make_tile(typename TiledMMA::AtomThrID{}));
  auto cta_vmnk = cluster_layout_vmnk.get_flat_coord(int(cute::block_rank_in_cluster()));
  const bool elect_one_cta = (get<0>(cta_vmnk) == 0);
  ThrMMA cta_mma = tiled_mma.get_slice(get<0>(cta_vmnk));
#else
  constexpr bool elect_one_cta = true;
  ThrMMA cta_mma = tiled_mma.get_slice(Int<0>{});
#endif
#if G2_NFOLD
  ThrMMA cta_mma192 = tiled_mma192.get_slice(Int<0>{});
  ThrMMA cta_mma256 = tiled_mma256.get_slice(Int<0>{});
#endif


  Tensor gA = local_tile(mC_tma, make_shape(Int<BM_G2>{}, Int<BK_G2>{}),
                         make_coord(tx * (BM_G2 / BM_G2), _, _));
  Tensor gB = local_tile(mC_tma, make_shape(Int<BN_G2>{}, Int<BK_G2>{}),
                         make_coord(_, _, _));                      // (BN,BK, nYt, nKb, N_SL)

  Tensor tCgA = cta_mma.partition_A(gA);       // (MmaA, nM, nK, nKb, N_SL)
  Tensor tCgB = cta_mma.partition_B(gB);       // (MmaB, nN, nK, nYt, nKb, N_SL)

  Tensor tCsA0 = ss.tensor_sA(0, 0);
  Tensor tCsB0 = ss.tensor_sB(0, 0);


#if G2_2SM
  auto [tAgA, tAsA0] = tma_partition(tma_atom_A, get<2>(cta_vmnk),
                                     make_layout(size<2>(cluster_layout_vmnk)),
                                     group_modes<0,3>(tCsA0), group_modes<0,3>(tCgA));
  auto [tBgB, tBsB0] = tma_partition(tma_atom_B, get<1>(cta_vmnk),
                                     make_layout(size<1>(cluster_layout_vmnk)),
                                     group_modes<0,3>(tCsB0), group_modes<0,3>(tCgB));
  const uint16_t mcast_c = create_tma_multicast_mask<0,1>(cluster_layout_vmnk, cta_vmnk)
                         | create_tma_multicast_mask<0,2>(cluster_layout_vmnk, cta_vmnk);

  int tx_bytes = N_SL * int(size<0>(cluster_layout_vmnk))
               * (size(tAsA0) + size(tBsB0)) * int(sizeof(int8_t));
#else
  auto [tAgA, tAsA0] = tma_partition(tma_atom_A, Int<0>{}, Layout<_1>{},
                                     group_modes<0,3>(tCsA0), group_modes<0,3>(tCgA));
  auto [tBgB, tBsB0] = tma_partition(tma_atom_B, Int<0>{}, Layout<_1>{},
                                     group_modes<0,3>(tCsB0), group_modes<0,3>(tCgB));
  int tx_bytes = N_SL * (size(tAsA0) + size(tBsB0)) * int(sizeof(int8_t));
#endif


  Tensor cD = make_identity_tensor(make_shape(Int<BM_G2>{}, Int<BN_G2>{}));
  Tensor tCcD = cta_mma.partition_C(cD);
  Tensor tCtAcc = cta_mma.make_fragment_C(tCcD);
#if G2_NFOLD
  // A plane does not grow with MMA-N; B's independently TMA-loaded N64
  // planes are contiguous in SharedStorage.  Reinterpreting the first plane
  // of a run with these layouts therefore changes only the UMMA descriptor,
  // not shared-memory contents or global traffic.
  using NfoldSwAtom = cute::conditional_t<(BK_G2 >= 128), UMMA::Layout_K_SW128_Atom<int8_t>,
      cute::conditional_t<(BK_G2 >= 64), UMMA::Layout_K_SW64_Atom<int8_t>,
                          UMMA::Layout_K_SW32_Atom<int8_t>>>;
  auto nfold_a_shape192 = partition_shape_A(
      tiled_mma192, make_shape(Int<BM_G2>{}, Int<BK_G2>{}));
  auto nfold_b_shape192 = partition_shape_B(
      tiled_mma192, make_shape(Int<192>{}, Int<BK_G2>{}));
  auto nfold_a_shape256 = partition_shape_A(
      tiled_mma256, make_shape(Int<BM_G2>{}, Int<BK_G2>{}));
  auto nfold_b_shape256 = partition_shape_B(
      tiled_mma256, make_shape(Int<256>{}, Int<BK_G2>{}));
  auto nfold_sA192 = UMMA::tile_to_mma_shape(NfoldSwAtom{}, nfold_a_shape192);
  auto nfold_sB192 = UMMA::tile_to_mma_shape(NfoldSwAtom{}, nfold_b_shape192);
  auto nfold_sA256 = UMMA::tile_to_mma_shape(NfoldSwAtom{}, nfold_a_shape256);
  auto nfold_sB256 = UMMA::tile_to_mma_shape(NfoldSwAtom{}, nfold_b_shape256);

  Tensor cD192 = make_identity_tensor(make_shape(Int<BM_G2>{}, Int<192>{}));
  Tensor cD256 = make_identity_tensor(make_shape(Int<BM_G2>{}, Int<256>{}));
  Tensor tCtAcc192 = cta_mma192.make_fragment_C(cta_mma192.partition_C(cD192));
  Tensor tCtAcc256 = cta_mma256.make_fragment_C(cta_mma256.partition_C(cD256));
#endif

  uint32_t elect_one_thr = cute::elect_one_sync();
  uint32_t elect_one_warp = (threadIdx.x / 32 == 0);

#if G2_2SM
  using TmemAllocator = cute::TMEM::Allocator2Sm;
#else
  using TmemAllocator = cute::TMEM::Allocator1Sm;
#endif
  TmemAllocator tmem_allocator{};
  if (elect_one_warp) {
    tmem_allocator.allocate(G2_TMEM_COLS, &ss.tmem_base_ptr);
#if G2_TMEM_COLS < 512

    tmem_allocator.release_allocation_lock();
#endif
  }
#if defined(G2_OCC_PROBE)
  if (elect_one_warp && elect_one_thr) {
    unsigned sm = g2_smid();
    int live = atomicAdd(&g2_occ_live[sm], 1) + 1;
    atomicMax(&g2_occ_max[sm], live);
  }
#endif
  __syncthreads();
  uint32_t tmem_base = ss.tmem_base_ptr;

  if (elect_one_warp && elect_one_thr) {
    CUTE_UNROLL
    for (int st = 0; st < NST_G2; ++st) {
#if G2_2SM


      cute::initialize_barrier(ss.mma_barrier[st],
                               int(size<1>(cluster_layout_vmnk))
                             + int(size<2>(cluster_layout_vmnk)) - 1);
#else
      cute::initialize_barrier(ss.mma_barrier[st], 1);
#endif
      cute::initialize_barrier(ss.tma_barrier[st], 1);
    }
  }
  int mma_phase[NST_G2] = {}, tma_phase[NST_G2] = {};
  bool mma_pend[NST_G2] = {};
#if G2_2SM
  cute::cluster_sync();
#else
  __syncthreads();
#endif

  bool t_init[N_TD];
  CUTE_UNROLL
  for (int t = 0; t < N_TD; ++t) t_init[t] = false;


  constexpr bool NZ_OK = (BM_G2 % 64 == 0) && (BN_G2 % 64 == 0);
  bool t_any[N_TD];
  CUTE_UNROLL
  for (int t = 0; t < N_TD; ++t) t_any[t] = false;


#if defined(G2_WS) && G2_WS
  const bool tma_issuer = (threadIdx.x / 32 == 1);
#else
  const bool tma_issuer = (threadIdx.x / 32 == 0);
#endif


  constexpr bool NZ_TMA_OK = NZ_OK && (G2_NZ_TMA != 0) && (G2_2SM == 0);
  auto load_nz_masks = [&](int kb, unsigned& mskA, unsigned& mskB) {
    mskA = 0xFFu; mskB = 0xFFu;
    if constexpr (NZ_OK) {
      if (nzmask) {
        mskA = 0u; mskB = 0u;
        CUTE_UNROLL
        for (int rb = 0; rb < BM_G2 / 64; ++rb)
          mskA |= nzmask[(size_t)(tx * (BM_G2 / 64) + rb) * n_kblk + kb];
        CUTE_UNROLL
        for (int rb = 0; rb < BN_G2 / 64; ++rb)
          mskB |= nzmask[(size_t)(ty * (BN_G2 / 64) + rb) * n_kblk + kb];
      }
    }
  };
  auto issue_tma = [&](int kb, int st) {
    if (tma_issuer && elect_one_thr) {
#if G2_2SM


      if (elect_one_cta) cute::set_barrier_transaction_bytes(ss.tma_barrier[st], tx_bytes);
      for (int p = 0; p < N_SL; ++p) {
        Tensor tAsA_p = make_tensor(ss.tensor_sA(st, p).data(), layout(tAsA0));
        Tensor tBsB_p = make_tensor(ss.tensor_sB(st, p).data(), layout(tBsB0));

        copy(tma_atom_A.with(ss.tma_barrier[st]), tAgA(_, kb, p), tAsA_p);
        copy(tma_atom_B.with(ss.tma_barrier[st]), tBgB(_, ty, kb, p), tBsB_p);
      }
#else
      unsigned tmaA, tmaB;
      load_nz_masks(kb, tmaA, tmaB);
      int tx_now = tx_bytes;
      if constexpr (NZ_TMA_OK) {
        if (nzmask) {
          tx_now = (__popc(tmaA & ((1u << N_SL) - 1u)) * int(size(tAsA0))
                  + __popc(tmaB & ((1u << N_SL) - 1u)) * int(size(tBsB0)))
                 * int(sizeof(int8_t));
        }
      }

      cute::set_barrier_transaction_bytes(ss.tma_barrier[st], tx_now);
      for (int p = 0; p < N_SL; ++p) {
        Tensor tAsA_p = make_tensor(ss.tensor_sA(st, p).data(), layout(tAsA0));
        Tensor tBsB_p = make_tensor(ss.tensor_sB(st, p).data(), layout(tBsB0));
        if constexpr (NZ_TMA_OK) {
          if (!nzmask || ((tmaA >> p) & 1u))
            copy(tma_atom_A.with(ss.tma_barrier[st]), tAgA(_, kb, p), tAsA_p);
          if (!nzmask || ((tmaB >> p) & 1u))
            copy(tma_atom_B.with(ss.tma_barrier[st]), tBgB(_, ty, kb, p), tBsB_p);
        } else {
          copy(tma_atom_A.with(ss.tma_barrier[st]), tAgA(_, kb, p), tAsA_p);
          copy(tma_atom_B.with(ss.tma_barrier[st]), tBgB(_, ty, kb, p), tBsB_p);
        }
      }
#endif
    }
  };


  int n_iter = kb1 - kb0;
#if defined(G2_WS) && G2_WS


  int pmma_ph[NST_G2] = {};
  if (tma_issuer) {
    for (int i = 0; i < n_iter; ++i) {
      int st = i % NST_G2;
      if (i >= NST_G2) {
        cute::wait_barrier(ss.mma_barrier[st], pmma_ph[st]);
        pmma_ph[st] ^= 1;
      }
      issue_tma(kb0 + i, st);
    }

    for (int j = (n_iter > NST_G2 ? n_iter - NST_G2 : 0); j < n_iter; ++j) {
      int st = j % NST_G2;
      cute::wait_barrier(ss.mma_barrier[st], pmma_ph[st]);
      pmma_ph[st] ^= 1;
    }
  } else if (elect_one_warp) {
  for (int i = 0; i < n_iter; ++i) {
    int kb = kb0 + i, st = i % NST_G2;
#else
  for (int j = 0; j < NST_G2 - 1 && j < n_iter; ++j)
    issue_tma(kb0 + j, j);
  for (int i = 0; i < n_iter; ++i) {
    int kb = kb0 + i, st = i % NST_G2;
#endif
#if G2_2SM
    if (elect_one_cta) { cute::wait_barrier(ss.tma_barrier[st], tma_phase[st]); }
    tma_phase[st] ^= 1;
#else
    cute::wait_barrier(ss.tma_barrier[st], tma_phase[st]);
    tma_phase[st] ^= 1;
#endif


    unsigned mskA, mskB;
    load_nz_masks(kb, mskA, mskB);
    CUTE_UNROLL
    for (int s = 0; s < N_SL; ++s)
      if ((mskA >> s) & 1u) {
        CUTE_UNROLL
        for (int u = 0; u < N_SL; ++u) {
          int t = s + u;
          if (t >= T_LO && t <= T_HI && ((mskB >> u) & 1u)) t_any[t - T_LO] = true;
        }
      }

    if (elect_one_warp && elect_one_cta) {
#if G2_NFOLD
      unsigned activeA = mskA & 0x1fu;
      unsigned activeB = mskB & 0x1fu;
      int a_prefix_len = __popc(activeA);
      bool a_prefix3_to5 = a_prefix_len >= 3 &&
                           (activeA & (activeA + 1u)) == 0u;
      bool first3_same = (t_init[0] == t_init[1]) &&
                         (t_init[0] == t_init[2]);
      bool first4_same = (t_init[0] == t_init[1]) &&
                         (t_init[0] == t_init[2]) &&
                         (t_init[0] == t_init[3]);
      if (a_prefix3_to5 && activeB == 0x1fu && first4_same) {
        // Dense fast path: the exact nine-call schedule proved by
        // legacy/second_pass_20260830/gemm1_evt/diag_nfold_probe
        // (disabled archive). Keeping it fully unrolled is important; the old
        // unrolled N64 path below handles every other mask without
        // paying a dynamic grouping/switch penalty.
        int s_limit = a_prefix_len;
#ifndef G2_NOMMA
        Tensor sA0w = make_tensor(ss.tensor_sA(st, 0).data(),
                                  decltype(nfold_sA256){});
        Tensor sB1w = make_tensor(ss.tensor_sB(st, 1).data(),
                                  decltype(nfold_sB256){});
        Tensor tCrA0w = cta_mma256.make_fragment_A(sA0w);
        Tensor tCrB1w = cta_mma256.make_fragment_B(sB1w);
        tCtAcc256.data() = tmem_base;
        tiled_mma256.accumulate_ = t_init[0] ? UMMA::ScaleOut::One
                                             : UMMA::ScaleOut::Zero;
        for (int kk = 0; kk < size<2>(tCrA0w); ++kk) {
          gemm(tiled_mma256, tCrA0w(_,_,kk), tCrB1w(_,_,kk), tCtAcc256);
          tiled_mma256.accumulate_ = UMMA::ScaleOut::One;
        }
#endif
        CUTE_UNROLL
        for (int t = 0; t < 4; ++t) t_init[t] = true;

#ifndef G2_NOMMA
        Tensor sB0w = make_tensor(ss.tensor_sB(st, 0).data(),
                                  decltype(nfold_sB256){});
        Tensor tCrB0w = cta_mma256.make_fragment_B(sB0w);
        Tensor tCrB4 = cta_mma.make_fragment_B(ss.tensor_sB(st, 4));
#endif
        CUTE_UNROLL
        for (int s = 1; s < N_SL; ++s) {
          if (s >= s_limit) continue;
          int wide_td = s - 1;
          int tail_td = s + 3;
#ifndef G2_NOMMA
          Tensor sAw = make_tensor(ss.tensor_sA(st, s).data(),
                                   decltype(nfold_sA256){});
          Tensor tCrAw = cta_mma256.make_fragment_A(sAw);
          tCtAcc256.data() = tmem_base + wide_td * TMEM_STRIDE_G2;
          tiled_mma256.accumulate_ = t_init[wide_td] ? UMMA::ScaleOut::One
                                                     : UMMA::ScaleOut::Zero;
          for (int kk = 0; kk < size<2>(tCrAw); ++kk) {
            gemm(tiled_mma256, tCrAw(_,_,kk), tCrB0w(_,_,kk), tCtAcc256);
            tiled_mma256.accumulate_ = UMMA::ScaleOut::One;
          }

          Tensor tCrA = cta_mma.make_fragment_A(ss.tensor_sA(st, s));
          tCtAcc.data() = tmem_base + tail_td * TMEM_STRIDE_G2;
          tiled_mma.accumulate_ = t_init[tail_td] ? UMMA::ScaleOut::One
                                                  : UMMA::ScaleOut::Zero;
          for (int kk = 0; kk < size<2>(tCrA); ++kk) {
            gemm(tiled_mma, tCrA(_,_,kk), tCrB4(_,_,kk), tCtAcc);
            tiled_mma.accumulate_ = UMMA::ScaleOut::One;
          }
#endif
          // The tail creates the next diagonal on the first K block; the next
          // s-wide command must observe it as initialized immediately.
          t_init[tail_td] = true;
        }
      } else if (a_prefix3_to5 && activeB == 0x0fu && first3_same) {
        // Prefix-4 B is the dominant real sparse pattern (0x0f).  s=0 has
        // only u=1..3 after TLO=1, hence N192.  Every later row either uses a
        // single N256 when all four destinations already exist, or N192 plus
        // one N64 tail while creating the next diagonal.
        int s_limit = a_prefix_len;
#ifndef G2_NOMMA
        Tensor sA0w = make_tensor(ss.tensor_sA(st, 0).data(),
                                  decltype(nfold_sA192){});
        Tensor sB1w = make_tensor(ss.tensor_sB(st, 1).data(),
                                  decltype(nfold_sB192){});
        Tensor tCrA0w = cta_mma192.make_fragment_A(sA0w);
        Tensor tCrB1w = cta_mma192.make_fragment_B(sB1w);
        tCtAcc192.data() = tmem_base;
        tiled_mma192.accumulate_ = t_init[0] ? UMMA::ScaleOut::One
                                             : UMMA::ScaleOut::Zero;
        for (int kk = 0; kk < size<2>(tCrA0w); ++kk) {
          gemm(tiled_mma192, tCrA0w(_,_,kk), tCrB1w(_,_,kk), tCtAcc192);
          tiled_mma192.accumulate_ = UMMA::ScaleOut::One;
        }
#endif
        CUTE_UNROLL
        for (int t = 0; t < 3; ++t) t_init[t] = true;

#ifndef G2_NOMMA
        Tensor sB0_2 = make_tensor(ss.tensor_sB(st, 0).data(),
                                   decltype(nfold_sB192){});
        Tensor sB0_3 = make_tensor(ss.tensor_sB(st, 0).data(),
                                   decltype(nfold_sB256){});
        Tensor tCrB0_2 = cta_mma192.make_fragment_B(sB0_2);
        Tensor tCrB0_3 = cta_mma256.make_fragment_B(sB0_3);
        Tensor tCrB3 = cta_mma.make_fragment_B(ss.tensor_sB(st, 3));
#endif
        CUTE_UNROLL
        for (int s = 1; s < N_SL; ++s) {
          if (s >= s_limit) continue;
          int td = s - 1;
          bool four_same = (t_init[td] == t_init[td + 1]) &&
                           (t_init[td] == t_init[td + 2]) &&
                           (t_init[td] == t_init[td + 3]);
#ifndef G2_NOMMA
          if (four_same) {
            Tensor sAw = make_tensor(ss.tensor_sA(st, s).data(),
                                     decltype(nfold_sA256){});
            Tensor tCrAw = cta_mma256.make_fragment_A(sAw);
            tCtAcc256.data() = tmem_base + td * TMEM_STRIDE_G2;
            tiled_mma256.accumulate_ = t_init[td] ? UMMA::ScaleOut::One
                                                  : UMMA::ScaleOut::Zero;
            for (int kk = 0; kk < size<2>(tCrAw); ++kk) {
              gemm(tiled_mma256, tCrAw(_,_,kk), tCrB0_3(_,_,kk), tCtAcc256);
              tiled_mma256.accumulate_ = UMMA::ScaleOut::One;
            }
          } else {
            Tensor sAw = make_tensor(ss.tensor_sA(st, s).data(),
                                     decltype(nfold_sA192){});
            Tensor tCrAw = cta_mma192.make_fragment_A(sAw);
            tCtAcc192.data() = tmem_base + td * TMEM_STRIDE_G2;
            tiled_mma192.accumulate_ = t_init[td] ? UMMA::ScaleOut::One
                                                  : UMMA::ScaleOut::Zero;
            for (int kk = 0; kk < size<2>(tCrAw); ++kk) {
              gemm(tiled_mma192, tCrAw(_,_,kk), tCrB0_2(_,_,kk), tCtAcc192);
              tiled_mma192.accumulate_ = UMMA::ScaleOut::One;
            }

            Tensor tCrA = cta_mma.make_fragment_A(ss.tensor_sA(st, s));
            tCtAcc.data() = tmem_base + (td + 3) * TMEM_STRIDE_G2;
            tiled_mma.accumulate_ = t_init[td + 3] ? UMMA::ScaleOut::One
                                                   : UMMA::ScaleOut::Zero;
            for (int kk = 0; kk < size<2>(tCrA); ++kk) {
              gemm(tiled_mma, tCrA(_,_,kk), tCrB3(_,_,kk), tCtAcc);
              tiled_mma.accumulate_ = UMMA::ScaleOut::One;
            }
          }
#endif
          CUTE_UNROLL
          for (int j = 0; j < 4; ++j) t_init[td + j] = true;
        }
      } else if (a_prefix3_to5 && activeB == 0x07u) {
        // Prefix-3 B is uncommon, so reuse the existing N192 descriptor and
        // fold only rows whose three destination diagonals have the same
        // initialization state.  The first K block falls back to N64 while it
        // creates the diagonal frontier; later blocks issue one N192 per row.
        int s_limit = a_prefix_len;
#ifndef G2_NOMMA
        Tensor sB0w = make_tensor(ss.tensor_sB(st, 0).data(),
                                  decltype(nfold_sB192){});
        Tensor tCrB0w = cta_mma192.make_fragment_B(sB0w);
#endif
        CUTE_UNROLL
        for (int s = 0; s < N_SL; ++s) {
          if (s >= s_limit) continue;
          bool three_same = false;
          if (s > 0) {
            int td = s - 1;
            three_same = (t_init[td] == t_init[td + 1]) &&
                         (t_init[td] == t_init[td + 2]);
          }
#ifndef G2_NOMMA
          if (three_same) {
            int td = s - 1;
            Tensor sAw = make_tensor(ss.tensor_sA(st, s).data(),
                                     decltype(nfold_sA192){});
            Tensor tCrAw = cta_mma192.make_fragment_A(sAw);
            tCtAcc192.data() = tmem_base + td * TMEM_STRIDE_G2;
            tiled_mma192.accumulate_ = t_init[td] ? UMMA::ScaleOut::One
                                                  : UMMA::ScaleOut::Zero;
            for (int kk = 0; kk < size<2>(tCrAw); ++kk) {
              gemm(tiled_mma192, tCrAw(_,_,kk), tCrB0w(_,_,kk), tCtAcc192);
              tiled_mma192.accumulate_ = UMMA::ScaleOut::One;
            }
          } else {
            Tensor tCrA = cta_mma.make_fragment_A(ss.tensor_sA(st, s));
            CUTE_UNROLL
            for (int u = 0; u < 3; ++u) {
              int t = s + u;
              if (t < T_LO) continue;
              Tensor tCrB = cta_mma.make_fragment_B(ss.tensor_sB(st, u));
              int td = t - T_LO;
              tCtAcc.data() = tmem_base + td * TMEM_STRIDE_G2;
              tiled_mma.accumulate_ = t_init[td] ? UMMA::ScaleOut::One
                                                  : UMMA::ScaleOut::Zero;
              for (int kk = 0; kk < size<2>(tCrA); ++kk) {
                gemm(tiled_mma, tCrA(_,_,kk), tCrB(_,_,kk), tCtAcc);
                tiled_mma.accumulate_ = UMMA::ScaleOut::One;
              }
            }
          }
#endif
          CUTE_UNROLL
          for (int u = 0; u < 3; ++u) {
            int t = s + u;
            if (t >= T_LO) t_init[t - T_LO] = true;
          }
        }
      } else {
#endif
      CUTE_UNROLL
      for (int s = 0; s < N_SL; ++s) {
        if (!((mskA >> s) & 1u)) continue;
        Tensor tCrA = cta_mma.make_fragment_A(ss.tensor_sA(st, s));
        CUTE_UNROLL
        for (int u = 0; u < N_SL; ++u) {
          int t = s + u;
          if (t < T_LO || t > T_HI) continue;
          if (!((mskB >> u) & 1u)) continue;
          Tensor tCrB = cta_mma.make_fragment_B(ss.tensor_sB(st, u));
          tCtAcc.data() = tmem_base + (t - T_LO) * TMEM_STRIDE_G2;
          tiled_mma.accumulate_ = t_init[t - T_LO] ? UMMA::ScaleOut::One : UMMA::ScaleOut::Zero;
          t_init[t - T_LO] = true;
#ifndef G2_NOMMA
          for (int kk = 0; kk < size<2>(tCrA); ++kk) {
            gemm(tiled_mma, tCrA(_,_,kk), tCrB(_,_,kk), tCtAcc);
            tiled_mma.accumulate_ = UMMA::ScaleOut::One;
          }
#endif
        }
      }
#if G2_NFOLD
      }
#endif
#if G2_2SM
      cutlass::arch::umma_arrive_multicast_2x1SM(&ss.mma_barrier[st], mcast_c);
#else
      cutlass::arch::umma_arrive(&ss.mma_barrier[st]);
#endif
    }
#if defined(G2_WS) && G2_WS
  }
    if (elect_one_thr) {
      unsigned bits = 0u;
      CUTE_UNROLL
      for (int t = 0; t < N_TD; ++t) if (t_any[t]) bits |= (1u << t);
      ss.t_any_bits = bits;
    }
  }
  __syncthreads();
  {
    unsigned bits = ss.t_any_bits;
    CUTE_UNROLL
    for (int t = 0; t < N_TD; ++t) t_any[t] = ((bits >> t) & 1u) != 0u;
  }
#else
    mma_pend[st] = true;

    int nx = i + NST_G2 - 1;
    if (nx < n_iter) {
      int st2 = nx % NST_G2;
#ifndef G2_NOMMAWAIT


      if (mma_pend[st2]) {
        cute::wait_barrier(ss.mma_barrier[st2], mma_phase[st2]);
        mma_phase[st2] ^= 1;
        mma_pend[st2] = false;
      }
#else
      if (mma_pend[st2]) { mma_phase[st2] ^= 1; mma_pend[st2] = false; }
#endif
      issue_tma(kb0 + nx, st2);
    }
  }
  CUTE_UNROLL
  for (int st = 0; st < NST_G2; ++st) {
    if (mma_pend[st]) {
      cute::wait_barrier(ss.mma_barrier[st], mma_phase[st]);
      mma_phase[st] ^= 1;
      mma_pend[st] = false;
    }
  }
#endif  /* G2_WS */


#ifndef G2_NOEPI
  tCtAcc.data() = tmem_base;
  TiledCopy tiled_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b1x{}, tCtAcc);
  ThrCopy   thr_t2r   = tiled_t2r.get_slice(threadIdx.x);

  Tensor tDcD = thr_t2r.partition_D(tCcD);
  Tensor tDrAcc = make_tensor<int32_t>(shape(tDcD));
  Tensor tDrK   = make_tensor<double>(shape(tDcD));

  CUTE_UNROLL
  for (int i = 0; i < size(tDrK); ++i) tDrK(i) = 0.0;

  double w = 1.0;
  CUTE_UNROLL
  for (int t = 0; t < T_LO; ++t) w *= 256.0;
  for (int t = 0; t < N_TD; ++t) {
    if (!t_any[t]) { w *= 256.0; continue; }
    tCtAcc.data() = tmem_base + t * TMEM_STRIDE_G2;
    Tensor tDtAcc_t = thr_t2r.partition_S(tCtAcc);
    copy(tiled_t2r, tDtAcc_t, tDrAcc);
    CUTE_UNROLL
    for (int i = 0; i < size(tDrK); ++i)
      tDrK(i) += w * static_cast<double>(tDrAcc(i));
    w *= 256.0;
  }

  int x0 = tx * BM_G2, y0 = ty * BN_G2;
#if defined(G2_EPI_SKIP)
  if (x0 == -1 && y0 == -1) atomicAdd(&Kout[0], tDrK(0));
  if (tri || !tri) { __syncthreads(); if (elect_one_warp) {
#if G2_TMEM_COLS >= 512
    tmem_allocator.release_allocation_lock();
#endif
    tmem_allocator.free(tmem_base, G2_TMEM_COLS); } return; }
#endif
  if (tri) {

    CUTE_UNROLL
    for (int i = 0; i < size(tDrK); ++i) {
      auto c = tDcD(i);
      int x = x0 + get<0>(c), y = y0 + get<1>(c);
      if (x < nao && y < nao && x <= y) {
        double v = tDrK(i) * base[x] * base[y];
#if G2_DETERMINISTIC
        const int64_t split_offset =
            static_cast<int64_t>(blockIdx.y) * deterministic_stride;
        // A deterministic triangular call used to retain both symmetric
        // copies in every split-private plane.  They are bit-identical, so keep
        // one packed upper-triangle value and mirror only after the fixed-order
        // split reduction.  This halves both workspace traffic and VRAM without
        // changing the summation sequence of either output element.
        const int64_t packed = static_cast<int64_t>(y) * (y + 1) / 2 + x;
        Kout[split_offset + packed] = v;
#else
        atomicAdd(&Kout[(int64_t)x * nao + y], v);
        if (x < y) atomicAdd(&Kout[(int64_t)y * nao + x], v);
#endif
      }
    }
  } else {
    CUTE_UNROLL
    for (int i = 0; i < size(tDrK); ++i) {
      auto c = tDcD(i);
      int x = x0 + get<0>(c), y = y0 + get<1>(c);
      if (x < nao && y < nao) {
#if G2_DETERMINISTIC
        const int64_t split_offset =
            static_cast<int64_t>(blockIdx.y) * deterministic_stride;
        Kout[split_offset + static_cast<int64_t>(x) * nao + y] =
            tDrK(i) * base[x] * base[y];
#else
        atomicAdd(&Kout[(int64_t)x * nao + y],
                  tDrK(i) * base[x] * base[y]);
#endif
      }
    }
  }
#endif  /* G2_NOEPI */

  __syncthreads();
  if (elect_one_warp) {
#if G2_TMEM_COLS >= 512
    tmem_allocator.release_allocation_lock();
#endif
    tmem_allocator.free(tmem_base, G2_TMEM_COLS);
  }
#if defined(G2_OCC_PROBE)
  __syncthreads();
  if (elect_one_warp && elect_one_thr) atomicSub(&g2_occ_live[g2_smid()], 1);
#endif
}

#if G2_DETERMINISTIC
// One thread owns one output element and consumes split-K slots in increasing
// split id.  G2 calls for successive auxiliary blocks remain ordered on the
// same stream, so the final `+=` also reproduces a single fixed association.
__global__ static void g2_reduce_workspace_device(
        const double* __restrict__ workspace,
        double* __restrict__ output, int64_t output_elements,
        int64_t workspace_stride, int nao, int split_k, int triangle) {
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                       threadIdx.x;
       index < output_elements;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    int64_t workspace_index = index;
    int x = 0;
    int y = 0;
    if (triangle) {
      x = static_cast<int>(index / nao);
      y = static_cast<int>(index - static_cast<int64_t>(x) * nao);
      if (x > y) continue;
      workspace_index = static_cast<int64_t>(y) * (y + 1) / 2 + x;
    }
    double value = workspace[workspace_index];
    for (int split = 1; split < split_k; ++split) {
      value += workspace[static_cast<int64_t>(split) * workspace_stride +
                         workspace_index];
    }
    output[index] += value;
    if (triangle && x < y) {
      output[static_cast<int64_t>(y) * nao + x] += value;
    }
  }
}
#endif


template <int KP_MAX>
struct G2Runner {
  using TypeAB = int8_t;

  static int run(cudaStream_t stream, const int8_t* codes, const double* base, double* Kout,
                 int nao, int naop, int Kp, int split_k, int tri, int tile_map,
                 const unsigned char* nzmask = nullptr,
                 const unsigned char* otilemask = nullptr)
  {
#if G2_2SM


    static_assert(BN_G2 % 32 == 0, "2x1SM atom requires N to be a multiple of 32");
    TiledMMA tiled_mma = make_tiled_mma(
        SM100_MMA_S8_2x1SM_SS<int8_t, int8_t, int32_t, BM_G2, BN_G2,
                              UMMA::Major::K, UMMA::Major::K>{});
#else
    TiledMMA tiled_mma = make_tiled_mma(
        SM100_MMA_S8_SS<int8_t, int8_t, int32_t, BM_G2, BN_G2, UMMA::Major::K, UMMA::Major::K>{});
#endif
#if G2_NFOLD
    auto tiled_mma192 = make_tiled_mma(
        SM100_MMA_S8_SS<int8_t, int8_t, int32_t, BM_G2, 192,
                        UMMA::Major::K, UMMA::Major::K>{});
    auto tiled_mma256 = make_tiled_mma(
        SM100_MMA_S8_SS<int8_t, int8_t, int32_t, BM_G2, 256,
                        UMMA::Major::K, UMMA::Major::K>{});
#endif
    auto mma_tiler = make_shape(Int<BM_G2>{}, Int<BN_G2>{}, Int<BK_G2>{});


    Tensor mC = make_tensor(make_gmem_ptr(codes),
        make_layout(make_shape(naop, Kp, Int<N_SL>{}),
                    make_stride(Kp, Int<1>{}, (int64_t)naop * Kp)));

#if G2_2SM
    Layout cluster_layout_vmnk = tiled_divide(
        make_layout(make_shape(Int<2>{}, Int<1>{}, Int<1>{})),
        make_tile(typename decltype(tiled_mma)::AtomThrID{}));
#endif
    auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(Int<BM_G2>{}, Int<BK_G2>{}));
    auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(Int<BN_G2>{}, Int<BK_G2>{}));

    using SwAtom = cute::conditional_t<(BK_G2 >= 128), UMMA::Layout_K_SW128_Atom<TypeAB>,
        cute::conditional_t<(BK_G2 >= 64), UMMA::Layout_K_SW64_Atom<TypeAB>,
                            UMMA::Layout_K_SW32_Atom<TypeAB>>>;
    auto sA_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_A);
    auto sB_layout = UMMA::tile_to_mma_shape(SwAtom{}, mma_shape_B);


#if G2_2SM


    auto g2_mma_tiler = make_shape(Int<BM_G2>{}, Int<BN_G2>{}, Int<BK_G2>{});
    static auto tma_atom_A = make_tma_atom_A_sm100(
        SM100_TMA_2SM_LOAD{}, mC, sA_layout, g2_mma_tiler, tiled_mma, cluster_layout_vmnk);
    static auto tma_atom_B = make_tma_atom_B_sm100(
        SM100_TMA_2SM_LOAD{}, mC, sB_layout, g2_mma_tiler, tiled_mma, cluster_layout_vmnk);
    static const int8_t* ck = codes;
    static int cn = naop, cKp = Kp;
    if (ck != codes || cn != naop || cKp != Kp) {
      tma_atom_A = make_tma_atom_A_sm100(
          SM100_TMA_2SM_LOAD{}, mC, sA_layout, g2_mma_tiler, tiled_mma, cluster_layout_vmnk);
      tma_atom_B = make_tma_atom_B_sm100(
          SM100_TMA_2SM_LOAD{}, mC, sB_layout, g2_mma_tiler, tiled_mma, cluster_layout_vmnk);
      ck = codes; cn = naop; cKp = Kp;
    }
#else
#if defined(INT8DFK_NATIVE_AOT)
    // TMA descriptors embed the codes pointer.  Native contexts are allowed to
    // execute concurrently, so construct call-local descriptors instead of
    // mutating the legacy process-global LRU-1 cache.
    auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mC, sA_layout,
                                    make_shape(Int<BM_G2>{}, Int<BK_G2>{}));
    auto tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mC, sB_layout,
                                    make_shape(Int<BN_G2>{}, Int<BK_G2>{}));
#else
    static auto tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mC, sA_layout,
                                           make_shape(Int<BM_G2>{}, Int<BK_G2>{}));
    static auto tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mC, sB_layout,
                                           make_shape(Int<BN_G2>{}, Int<BK_G2>{}));
    static const int8_t* ck = codes;
    static int cn = naop, cKp = Kp;
    if (ck != codes || cn != naop || cKp != Kp) {
      tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mC, sA_layout,
                                 make_shape(Int<BM_G2>{}, Int<BK_G2>{}));
      tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mC, sB_layout,
                                 make_shape(Int<BN_G2>{}, Int<BK_G2>{}));
      ck = codes; cn = naop; cKp = Kp;
    }
#endif
#endif
    using AtomA = decltype(tma_atom_A);
    using AtomB = decltype(tma_atom_B);
    Tensor mC_tma = tma_atom_A.get_tma_tensor(shape(mC));

    using SMEM = G2Shared<TypeAB, decltype(sA_layout), decltype(sB_layout)>;
    static_assert(sizeof(SMEM) <= 232448, "SMEM exceeds 227 KB limit; adjust NST/BK/BN");
    int smemBytes = sizeof(SMEM);
    if (Kp % BK_G2 != 0) {
#if !defined(INT8DFK_NATIVE_AOT)
      fprintf(stderr, "[g2] Kp=%d not divisible by BK=%d\n", Kp, BK_G2);
#endif
      return -8;
    }

    int n_xt = (nao + BM_G2 - 1) / BM_G2;
    int n_yt = (nao + BN_G2 - 1) / BN_G2;
    int n_kblk = Kp / BK_G2;
    int kb_per_cta = (n_kblk + split_k - 1) / split_k;

    int n_tiles = n_xt * n_yt;
    if (tile_map == 1) {
      n_tiles = 0;
      for (int tx = 0; tx < n_xt; ++tx) {
        int ty_min = (tx * BM_G2) / BN_G2;
        if (ty_min < n_yt) n_tiles += n_yt - ty_min;
      }
    }
#if G2_2SM

    dim3 dimBlock(128), dimCluster(2, 1, 1);
    dim3 dimGrid((unsigned)n_tiles * 2u, (unsigned)split_k);
#else
    dim3 dimBlock(128), dimCluster(1, 1, 1);
    dim3 dimGrid((unsigned)n_tiles, (unsigned)split_k);
#endif

    double* kernel_output = Kout;
    const int64_t deterministic_stride = tri
        ? static_cast<int64_t>(nao) * (nao + 1) / 2
        : static_cast<int64_t>(nao) * nao;
#if G2_DETERMINISTIC
    const int64_t output_elements = static_cast<int64_t>(nao) * nao;
    if (output_elements <= 0 || deterministic_stride <= 0 ||
        static_cast<uint64_t>(deterministic_stride) >
            SIZE_MAX / sizeof(double) / static_cast<uint64_t>(split_k)) {
      return -8;
    }
    double* workspace = nullptr;
    const size_t workspace_bytes =
        static_cast<size_t>(deterministic_stride) * split_k * sizeof(double);
    cudaError_t workspace_status = cudaMallocAsync(
        reinterpret_cast<void**>(&workspace),
        workspace_bytes, stream);
    if (workspace_status != cudaSuccess) return -5;
    // A masked output tile returns before writing its split-private slots.
    // The fixed-order reducer still visits the dense workspace, so initialise
    // it only for that optional sparse-output arm.  Production passes no
    // output mask and every valid element is written exactly once per split;
    // avoiding an unconditional ~0.6--1.1 GB memset keeps that hot path cheap.
    if (otilemask != nullptr) {
      workspace_status = cudaMemsetAsync(workspace, 0, workspace_bytes, stream);
      if (workspace_status != cudaSuccess) {
        cudaFreeAsync(workspace, stream);
        return -5;
      }
    }
    kernel_output = workspace;
#endif
    auto* kernel_ptr = &g2_fused_device<SMEM, decltype(mC_tma), decltype(mma_tiler),
                                        decltype(tiled_mma), AtomA, AtomB
#if G2_NFOLD
                                        , decltype(tiled_mma192), decltype(tiled_mma256)
#endif
                                        >;
    cudaError_t ae = cudaFuncSetAttribute(
        (void const*)kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes);
    if (ae != cudaSuccess) {
#if G2_DETERMINISTIC
      cudaFreeAsync(workspace, stream);
#endif
#if !defined(INT8DFK_NATIVE_AOT)
      fprintf(stderr, "[g2 setattr fail] '%s' ptr=%p smem=%d\n",
              cudaGetErrorString(ae), (void*)kernel_ptr, smemBytes);
#endif
      return -4;
    }
    cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
    auto st = cutlass::launch_kernel_on_cluster(
        params, (void const*)kernel_ptr, mC_tma, kernel_output, base,
        mma_tiler, tiled_mma,
        tma_atom_A, tma_atom_B,
#if G2_NFOLD
        tiled_mma192, tiled_mma256,
#endif
        nao, deterministic_stride, n_xt, n_yt,
        kb_per_cta, n_kblk, tri, tile_map, nzmask,
        otilemask);
    if (st != cutlass::Status::kSuccess) {
#if G2_DETERMINISTIC
      cudaFreeAsync(workspace, stream);
#endif
#if !defined(INT8DFK_NATIVE_AOT)
      cudaError_t e = cudaGetLastError();
      fprintf(stderr, "[g2 launch fail] cutlass st=%d cuda='%s' smem=%d grid=(%u,%u)\n",
              (int)st, cudaGetErrorString(e), smemBytes, dimGrid.x, dimGrid.y);
#endif
      return -1;
    }
#if G2_DETERMINISTIC
    constexpr int reduce_threads = 256;
    const int64_t wanted_blocks =
        (output_elements + reduce_threads - 1) / reduce_threads;
    const int reduce_blocks = static_cast<int>(
        wanted_blocks < 65535 ? wanted_blocks : 65535);
    g2_reduce_workspace_device<<<reduce_blocks, reduce_threads, 0, stream>>>(
        workspace, Kout, output_elements, deterministic_stride, nao, split_k,
        tri);
    cudaError_t reduce_status = cudaPeekAtLastError();
    cudaError_t free_status = cudaFreeAsync(workspace, stream);
    if (reduce_status != cudaSuccess) return -6;
    if (free_status != cudaSuccess) return -7;
#endif
    return 0;
  }
};


__global__ static void nz_mask_build_device(const uint4* __restrict__ codes,
                                            unsigned char* __restrict__ nz,
                                            int naop, int Kp, int n_rb, int nkb)
{


  // launch failed with `cudaErrorInvalidValue`.  Flattening (rb, kb) into x
  // lifts the cap to 2^31 blocks; the atomicOr set is unchanged, so the mask is
  // bit-identical.
  const int flat = blockIdx.x;
  int rb = flat / nkb, kb = flat - rb * nkb, s = blockIdx.y;
  const uint4* p = codes + (((size_t)s * naop + (size_t)rb * 64) * Kp + (size_t)kb * 64) / 16;
  size_t row_stride = (size_t)Kp / 16;
  unsigned any = 0;
  for (int idx = threadIdx.x; idx < 64 * 4; idx += blockDim.x) {
    int r = idx / 4, c = idx % 4;
    uint4 v = p[(size_t)r * row_stride + c];
    any |= v.x | v.y | v.z | v.w;
  }
  any = __syncthreads_or(any != 0);
  if (threadIdx.x == 0 && any) {
    size_t byte = (size_t)rb * nkb + kb;
    atomicOr((unsigned int*)&nz[byte & ~3ull],
             (unsigned int)(1u << s) << (8 * (byte & 3)));
  }
}

static int nz_mask_build_run(cudaStream_t stream, const void* codes, void* nz,
                             int n_sl, int naop, int Kp)
{
  int n_rb = naop / 64, nkb = Kp / 64;
  cudaError_t clear_status = cudaMemsetAsync(
      nz, 0, (size_t)n_rb * nkb, stream);
  if (clear_status != cudaSuccess) return (int)clear_status;
  dim3 grid((unsigned)n_rb * (unsigned)nkb, (unsigned)n_sl, 1u);
  nz_mask_build_device<<<grid, 128, 0, stream>>>((const uint4*)codes, (unsigned char*)nz,
                                                 naop, Kp, n_rb, nkb);

  // native caller's `cuda_check` printed "unrecognized error code" and hid what

  return (int)cudaGetLastError();
}

#endif  // CUTLASS_ARCH_MMA_SM100_SUPPORTED
#endif  // TCGEN05_G2_FUSED_CUH_
