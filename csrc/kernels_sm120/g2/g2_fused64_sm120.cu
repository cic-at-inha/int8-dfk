// SM120 correctness-first fused64 G2 port.
//
// SM120 has no TCGEN05/TMEM accumulator path.  This implementation keeps the
// public SM100-named ABI for compatibility, but replaces the storage and MMA
// machinery with a 64x32x64 shared-memory tile and warp-level INT8 mma.sync.
// Five digit planes are staged once per K tile (30 KiB total), then the 24
// retained digit pairs are accumulated in registers and recombined in FP64.

#include <cuda_runtime.h>
#include <cuda.h>

#include <cutlass/arch/config.h>
#include <cute/algorithm/cooperative_gemm.hpp>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm100.hpp>
#include <cute/arch/mma_sm80.hpp>
#include <cute/atom/copy_traits_sm75.hpp>
#include <cute/atom/copy_traits_sm100.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/atom/mma_traits_sm80.hpp>
#include <cute/tensor.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#ifndef INT8DFK_R44_LIVE
#define INT8DFK_R44_LIVE 0
#endif
#if INT8DFK_R44_LIVE
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "r44_live.h"
#endif
#ifndef INT8DFK_R48_ACC
#define INT8DFK_R48_ACC 0
#endif
#if INT8DFK_R48_ACC
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "r48_reduce.h"
#endif

#ifndef INT8DFK_SM120_G2_NAMESPACE
#define INT8DFK_SM120_G2_NAMESPACE int8dfk_sm120_g2
#endif
#ifndef INT8DFK_SM120_G2_FUSED64_SYMBOL
#define INT8DFK_SM120_G2_FUSED64_SYMBOL int8dfk_sm100_g2_fused64
#endif
#ifndef INT8DFK_SM120_G2_MASK_SYMBOL
#define INT8DFK_SM120_G2_MASK_SYMBOL int8dfk_sm100_g2_fused64_mask
#endif

namespace INT8DFK_SM120_G2_NAMESPACE {

using namespace cute;

constexpr int kDigits = 5;
constexpr int kLowestDiagonal = 1;
#ifndef INT8DFK_SM120_OPT_VARIANT
#ifdef INT8DFK_SM120_G2_OPT_VARIANT
#define INT8DFK_SM120_OPT_VARIANT INT8DFK_SM120_G2_OPT_VARIANT
#else
#define INT8DFK_SM120_OPT_VARIANT 0
#endif
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_WARPS
#if INT8DFK_SM120_OPT_VARIANT == 41 || \
    INT8DFK_SM120_OPT_VARIANT == 43 || \
    INT8DFK_SM120_OPT_VARIANT == 44 || \
    INT8DFK_SM120_OPT_VARIANT == 45
#define INT8DFK_SM120_G2_EXPERIMENT_WARPS 4
#else
#define INT8DFK_SM120_G2_EXPERIMENT_WARPS 8
#endif
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_INT_ACCUMULATORS
#define INT8DFK_SM120_G2_EXPERIMENT_INT_ACCUMULATORS 1
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_FP64_ACCUMULATORS
#define INT8DFK_SM120_G2_EXPERIMENT_FP64_ACCUMULATORS 1
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD
#if INT8DFK_SM120_OPT_VARIANT == 41 || \
    INT8DFK_SM120_OPT_VARIANT == 43 || \
    INT8DFK_SM120_OPT_VARIANT == 44 || \
    INT8DFK_SM120_OPT_VARIANT == 45
#define INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD 4
#else
#define INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD 0
#endif
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_RADIX_KTILES
#define INT8DFK_SM120_G2_EXPERIMENT_RADIX_KTILES 1
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_TMA_STAGES
#if INT8DFK_SM120_OPT_VARIANT == 38 || \
    INT8DFK_SM120_OPT_VARIANT == 41 || \
    INT8DFK_SM120_OPT_VARIANT == 43 || \
    INT8DFK_SM120_OPT_VARIANT == 44 || \
    INT8DFK_SM120_OPT_VARIANT == 45
#define INT8DFK_SM120_G2_EXPERIMENT_TMA_STAGES 1
#else
#define INT8DFK_SM120_G2_EXPERIMENT_TMA_STAGES 2
#endif
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE
#if INT8DFK_SM120_OPT_VARIANT == 44 || \
    INT8DFK_SM120_OPT_VARIANT == 45
#define INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE 2
#else
#define INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE 0
#endif
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY
#if INT8DFK_SM120_OPT_VARIANT == 43 || \
    INT8DFK_SM120_OPT_VARIANT == 44 || \
    INT8DFK_SM120_OPT_VARIANT == 45
#define INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY 3
#else
#define INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY 0
#endif
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_SERIAL_K_LOAD
#define INT8DFK_SM120_G2_EXPERIMENT_SERIAL_K_LOAD 0
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK
#if INT8DFK_SM120_OPT_VARIANT == 43 || \
    INT8DFK_SM120_OPT_VARIANT == 44 || \
    INT8DFK_SM120_OPT_VARIANT == 45
#define INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK 1
#else
#define INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK 0
#endif
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_MASK_PLAN
#if INT8DFK_SM120_OPT_VARIANT == 43 || \
    INT8DFK_SM120_OPT_VARIANT == 44 || \
    INT8DFK_SM120_OPT_VARIANT == 45
#define INT8DFK_SM120_G2_EXPERIMENT_MASK_PLAN 4
#else
#define INT8DFK_SM120_G2_EXPERIMENT_MASK_PLAN 0
#endif
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_REDUCE_SPLIT16
#define INT8DFK_SM120_G2_EXPERIMENT_REDUCE_SPLIT16 0
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_TILE_M
#define INT8DFK_SM120_G2_EXPERIMENT_TILE_M 64
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_TILE_N
#define INT8DFK_SM120_G2_EXPERIMENT_TILE_N 64
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64
#if INT8DFK_SM120_OPT_VARIANT == 41 || \
    INT8DFK_SM120_OPT_VARIANT == 43 || \
    INT8DFK_SM120_OPT_VARIANT == 44 || \
    INT8DFK_SM120_OPT_VARIANT == 45
#define INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64 1
#else
#define INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64 0
#endif
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_DEFER_SCALE
#if INT8DFK_SM120_OPT_VARIANT == 41 || \
    INT8DFK_SM120_OPT_VARIANT == 43 || \
    INT8DFK_SM120_OPT_VARIANT == 44 || \
    INT8DFK_SM120_OPT_VARIANT == 45
#define INT8DFK_SM120_G2_EXPERIMENT_DEFER_SCALE 1
#else
#define INT8DFK_SM120_G2_EXPERIMENT_DEFER_SCALE 0
#endif
#endif
#ifndef INT8DFK_SM120_G2_EXPERIMENT_DEFER_RADIX_SCALE
#if INT8DFK_SM120_OPT_VARIANT == 41 || \
    INT8DFK_SM120_OPT_VARIANT == 43 || \
    INT8DFK_SM120_OPT_VARIANT == 44 || \
    INT8DFK_SM120_OPT_VARIANT == 45
#define INT8DFK_SM120_G2_EXPERIMENT_DEFER_RADIX_SCALE 1
#else
#define INT8DFK_SM120_G2_EXPERIMENT_DEFER_RADIX_SCALE 0
#endif
#endif
// V38 preserves the historical one-stage execution shape.  V41 adds the
// accepted four-warp full-radix INT64 schedule and defers all common output
// scaling to the deterministic reducer.  V43 adds the accepted LDSM operand
// copies, exact pair liveness and progressive mask scan.  V44 adds matching
// 64-byte TMA/CUTE swizzles for both operands.  V45 keeps the same canonical
// four-warp kernel; the production kernel pack adds a separately namespaced
// eight-warp copy and dispatches by the measured real-input shape.  Keep these
// as V31 implementation aliases after selecting defaults so old variants
// remain reproducible.
#if INT8DFK_SM120_OPT_VARIANT == 38 || \
    INT8DFK_SM120_OPT_VARIANT == 41 || \
    INT8DFK_SM120_OPT_VARIANT == 43 || \
    INT8DFK_SM120_OPT_VARIANT == 44 || \
    INT8DFK_SM120_OPT_VARIANT == 45
#undef INT8DFK_SM120_OPT_VARIANT
#define INT8DFK_SM120_OPT_VARIANT 31
#endif
#if INT8DFK_SM120_OPT_VARIANT == 31
#if INT8DFK_SM120_G2_EXPERIMENT_WARPS != 4 && \
    INT8DFK_SM120_G2_EXPERIMENT_WARPS != 8 && \
    INT8DFK_SM120_G2_EXPERIMENT_WARPS != 16
#error "V31/V38/V41/V43/V44/V45 experimental warp count must be 4, 8, or 16"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_INT_ACCUMULATORS != 1 && \
    INT8DFK_SM120_G2_EXPERIMENT_INT_ACCUMULATORS != 2
#error "V31/V38/V41/V43/V44/V45 experimental INT32 accumulator count must be 1 or 2"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_FP64_ACCUMULATORS != 1 && \
    INT8DFK_SM120_G2_EXPERIMENT_FP64_ACCUMULATORS != 2
#error "V31/V38/V41/V43/V44/V45 experimental FP64 accumulator count must be 1 or 2"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_TMA_STAGES != 1 && \
    INT8DFK_SM120_G2_EXPERIMENT_TMA_STAGES != 2
#error "V31/V38/V41/V43/V44/V45 experimental TMA stage count must be 1 or 2"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD != 0 && \
    INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD != 2 && \
    INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD != 4
#error "V31/V38/V41/V43/V44/V45 radix fold must be 0, 2, or 4"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD != 0 && \
    INT8DFK_SM120_G2_EXPERIMENT_INT_ACCUMULATORS != 1
#error "radix-fold experiments require the single-accumulator control"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_RADIX_KTILES != 1 && \
    INT8DFK_SM120_G2_EXPERIMENT_RADIX_KTILES != 2 && \
    INT8DFK_SM120_G2_EXPERIMENT_RADIX_KTILES != 4 && \
    INT8DFK_SM120_G2_EXPERIMENT_RADIX_KTILES != 8 && \
    INT8DFK_SM120_G2_EXPERIMENT_RADIX_KTILES != 16
#error "V31/V38/V41/V43/V44/V45 radix K-tile group must be 1, 2, 4, 8, or 16"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_RADIX_KTILES != 1 && \
    INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD != 4
#error "G2 radix K-tile grouping requires full radix folding"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE != 0 && \
    INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE != 2 && \
    INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE != 3 && \
    INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE != 4 && \
    INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE != 5
#error "G2 SMEM swizzle must be 0 (none), 2 (A+B 64B), 3 (A+B 128B), 4 (A-only 64B), or 5 (B-only 64B)"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY < 0 || \
    INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY > 11
#error "G2 SMEM copy must be 0..11 (default or legacy LDSM width combinations)"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_SERIAL_K_LOAD != 0 && \
    INT8DFK_SM120_G2_EXPERIMENT_SERIAL_K_LOAD != 1
#error "G2 serial K load must be 0 or 1"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK != 0 && \
    INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK != 1
#error "G2 pair mask must be 0 or 1"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_MASK_PLAN < 0 || \
    INT8DFK_SM120_G2_EXPERIMENT_MASK_PLAN > 5
#error "G2 mask plan must be 0..5 (baseline/no-memset, full-scan warp plans, or progressive warp plans)"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_REDUCE_SPLIT16 != 0 && \
    INT8DFK_SM120_G2_EXPERIMENT_REDUCE_SPLIT16 != 1
#error "G2 split-16 reducer specialization must be 0 or 1"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_TILE_M != 32 && \
    INT8DFK_SM120_G2_EXPERIMENT_TILE_M != 64 && \
    INT8DFK_SM120_G2_EXPERIMENT_TILE_M != 128
#error "G2 experimental M tile must be 32, 64, or 128"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_TILE_N != 64 && \
    INT8DFK_SM120_G2_EXPERIMENT_TILE_N != 128
#error "G2 experimental N tile must be 64 or 128"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_TILE_M == 128 && \
    INT8DFK_SM120_G2_EXPERIMENT_TMA_STAGES != 1
#error "G2 M128 requires one TMA stage to fit SM120 shared memory"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_TILE_M == 32 && \
    INT8DFK_SM120_G2_EXPERIMENT_WARPS == 16
#error "G2 M32 cannot cover the four-atom M permutation used by 16 warps"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_TILE_N == 128 && \
    INT8DFK_SM120_G2_EXPERIMENT_TMA_STAGES != 1
#error "G2 N128 requires one TMA stage to fit SM120 shared memory"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64 != 0 && \
    INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64 != 1 && \
    INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64 != 2
#error "G2 deferred FP64 experiment must be 0, 1 (two limb), or 2 (signed96)"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64 != 0 && \
    (INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD != 4 || \
     INT8DFK_SM120_G2_EXPERIMENT_RADIX_KTILES != 1 || \
     INT8DFK_SM120_G2_EXPERIMENT_INT_ACCUMULATORS != 1 || \
     INT8DFK_SM120_G2_EXPERIMENT_FP64_ACCUMULATORS != 1)
#error "G2 deferred FP64 requires full per-K radix folding and one accumulator"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_DEFER_SCALE != 0 && \
    INT8DFK_SM120_G2_EXPERIMENT_DEFER_SCALE != 1
#error "G2 deferred output scale must be 0 or 1"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_DEFER_SCALE && \
    !defined(INT8DFK_SM120_G2_DETERMINISTIC)
#error "G2 deferred output scale requires deterministic workspace reduction"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_DEFER_RADIX_SCALE != 0 && \
    INT8DFK_SM120_G2_EXPERIMENT_DEFER_RADIX_SCALE != 1
#error "G2 deferred radix scale must be 0 or 1"
#endif
#if INT8DFK_SM120_G2_EXPERIMENT_DEFER_RADIX_SCALE && \
    (INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64 != 1 || \
     !INT8DFK_SM120_G2_EXPERIMENT_DEFER_SCALE)
#error "G2 deferred radix scale requires two-limb FP64 and output-scale deferral"
#endif
#elif INT8DFK_SM120_G2_EXPERIMENT_WARPS != 8 || \
      INT8DFK_SM120_G2_EXPERIMENT_INT_ACCUMULATORS != 1 || \
      INT8DFK_SM120_G2_EXPERIMENT_FP64_ACCUMULATORS != 1 || \
      INT8DFK_SM120_G2_EXPERIMENT_TMA_STAGES != 2 || \
      INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD != 0 || \
      INT8DFK_SM120_G2_EXPERIMENT_RADIX_KTILES != 1 || \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE != 0 || \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY != 0 || \
      INT8DFK_SM120_G2_EXPERIMENT_SERIAL_K_LOAD != 0 || \
      INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK != 0 || \
      INT8DFK_SM120_G2_EXPERIMENT_MASK_PLAN != 0 || \
      INT8DFK_SM120_G2_EXPERIMENT_REDUCE_SPLIT16 != 0 || \
      INT8DFK_SM120_G2_EXPERIMENT_TILE_M != 64 || \
      INT8DFK_SM120_G2_EXPERIMENT_TILE_N != 64 || \
      INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64 != 0 || \
      INT8DFK_SM120_G2_EXPERIMENT_DEFER_SCALE != 0 || \
      INT8DFK_SM120_G2_EXPERIMENT_DEFER_RADIX_SCALE != 0
#error "G2 experimental execution controls are scoped to V31/V38/V41/V43/V44/V45"
#endif
#if defined(__CUDA_ARCH__) && INT8DFK_SM120_OPT_VARIANT == 30 && \
    !defined(CUTE_ARCH_LDSM_SM100A_ENABLED)
#error "G2 V30 requires the SM120A 8-bit ldmatrix feature set"
#endif
#if INT8DFK_SM120_OPT_VARIANT == 31
constexpr int kTileM = INT8DFK_SM120_G2_EXPERIMENT_TILE_M;
constexpr int kThreads = 32 * INT8DFK_SM120_G2_EXPERIMENT_WARPS;
#elif INT8DFK_SM120_OPT_VARIANT == 4
constexpr int kTileM = 32;
constexpr int kThreads = 64;
#elif INT8DFK_SM120_OPT_VARIANT == 18 || \
      INT8DFK_SM120_OPT_VARIANT == 24 || \
      INT8DFK_SM120_OPT_VARIANT == 26 || \
      INT8DFK_SM120_OPT_VARIANT == 29 || \
      INT8DFK_SM120_OPT_VARIANT == 30 || \
      INT8DFK_SM120_OPT_VARIANT == 31 || \
      INT8DFK_SM120_OPT_VARIANT == 32 || \
      INT8DFK_SM120_OPT_VARIANT == 33 || \
      INT8DFK_SM120_OPT_VARIANT == 34 || \
      INT8DFK_SM120_OPT_VARIANT == 35 || \
      INT8DFK_SM120_OPT_VARIANT == 36 || \
      INT8DFK_SM120_OPT_VARIANT == 37
constexpr int kTileM = 64;
constexpr int kThreads = 256;
#elif INT8DFK_SM120_OPT_VARIANT == 22 || \
      INT8DFK_SM120_OPT_VARIANT == 25
constexpr int kTileM = 128;
constexpr int kThreads = 512;
#else
constexpr int kTileM = 64;
constexpr int kThreads = 128;
#endif
#if INT8DFK_SM120_OPT_VARIANT == 31
constexpr int kTileN = INT8DFK_SM120_G2_EXPERIMENT_TILE_N;
#elif INT8DFK_SM120_OPT_VARIANT == 18 || \
    INT8DFK_SM120_OPT_VARIANT == 24 || \
    INT8DFK_SM120_OPT_VARIANT == 26 || \
    INT8DFK_SM120_OPT_VARIANT == 29 || \
    INT8DFK_SM120_OPT_VARIANT == 30 || \
    INT8DFK_SM120_OPT_VARIANT == 32 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37 || \
    INT8DFK_SM120_OPT_VARIANT == 22 || \
    INT8DFK_SM120_OPT_VARIANT == 25
constexpr int kTileN = 64;
#else
constexpr int kTileN = 32;
#endif
#if INT8DFK_SM120_OPT_VARIANT == 9
constexpr int kTileK = 32;
#else
constexpr int kTileK = 64;
#endif
#if INT8DFK_SM120_OPT_VARIANT == 31
constexpr int kPipelineStages = INT8DFK_SM120_G2_EXPERIMENT_TMA_STAGES;
#else
constexpr int kPipelineStages = 2;
#endif

#if INT8DFK_SM120_OPT_VARIANT == 4
using PlainSmemALayout = Layout<Shape<_32, _64>, Stride<_64, _1>>;
#elif INT8DFK_SM120_OPT_VARIANT == 9
using PlainSmemALayout = Layout<Shape<_64, _32>, Stride<_32, _1>>;
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_TILE_M == 32
using PlainSmemALayout = Layout<Shape<_32, _64>, Stride<_64, _1>>;
#elif INT8DFK_SM120_OPT_VARIANT == 22 || \
      INT8DFK_SM120_OPT_VARIANT == 25 || \
      (INT8DFK_SM120_OPT_VARIANT == 31 && \
       INT8DFK_SM120_G2_EXPERIMENT_TILE_M == 128)
using PlainSmemALayout = Layout<Shape<_128, _64>, Stride<_64, _1>>;
#else
using PlainSmemALayout = Layout<Shape<_64, _64>, Stride<_64, _1>>;
#endif
#if INT8DFK_SM120_OPT_VARIANT >= 5
// V5+ correct the historical B staging: logical B is (N,K), but K is
// physically contiguous, matching the CUTLASS TN INT8 default atom.
using PlainSmemBLayout = Layout<Shape<Int<kTileN>, Int<kTileK>>,
                              Stride<Int<kTileK>, _1>>;
#else
using PlainSmemBLayout = Layout<Shape<_32, _64>, Stride<_1, _32>>;
#endif
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE == 2
using SmemALayout = decltype(composition(Swizzle<2, 4, 3>{}, PlainSmemALayout{}));
using SmemBLayout = decltype(composition(Swizzle<2, 4, 3>{}, PlainSmemBLayout{}));
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE == 3
using SmemALayout = decltype(composition(Swizzle<3, 4, 3>{}, PlainSmemALayout{}));
using SmemBLayout = decltype(composition(Swizzle<3, 4, 3>{}, PlainSmemBLayout{}));
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE == 4
using SmemALayout = decltype(composition(Swizzle<2, 4, 3>{}, PlainSmemALayout{}));
using SmemBLayout = PlainSmemBLayout;
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE == 5
using SmemALayout = PlainSmemALayout;
using SmemBLayout = decltype(composition(Swizzle<2, 4, 3>{}, PlainSmemBLayout{}));
#elif INT8DFK_SM120_OPT_VARIANT == 1 || \
    INT8DFK_SM120_OPT_VARIANT == 2 || \
    INT8DFK_SM120_OPT_VARIANT == 3 || \
    INT8DFK_SM120_OPT_VARIANT == 4 || \
    INT8DFK_SM120_OPT_VARIANT == 6 || \
    INT8DFK_SM120_OPT_VARIANT == 7 || \
    INT8DFK_SM120_OPT_VARIANT == 8 || \
    INT8DFK_SM120_OPT_VARIANT == 11 || \
    INT8DFK_SM120_OPT_VARIANT == 14 || \
    INT8DFK_SM120_OPT_VARIANT == 18 || \
    INT8DFK_SM120_OPT_VARIANT == 24 || \
    INT8DFK_SM120_OPT_VARIANT == 26 || \
    INT8DFK_SM120_OPT_VARIANT == 22
using SmemALayout = decltype(composition(Swizzle<2, 4, 3>{}, PlainSmemALayout{}));
using SmemBLayout = decltype(composition(Swizzle<2, 4, 3>{}, PlainSmemBLayout{}));
#else
using SmemALayout = PlainSmemALayout;
using SmemBLayout = PlainSmemBLayout;
#endif
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_WARPS == 4
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_2, _2, _1>, Stride<_1, _2, _0>>,
    Tile<_32, _32, _32>>;
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_WARPS == 16
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_4, _4, _1>, Stride<_1, _4, _0>>,
    Tile<_64, _32, _32>>;
#elif INT8DFK_SM120_OPT_VARIANT == 4
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_1, _2, _1>, Stride<_1, _1, _0>>,
    Tile<_32, _32, _32>>;
#elif INT8DFK_SM120_OPT_VARIANT == 18 || \
      INT8DFK_SM120_OPT_VARIANT == 24 || \
      INT8DFK_SM120_OPT_VARIANT == 26 || \
      INT8DFK_SM120_OPT_VARIANT == 29 || \
      INT8DFK_SM120_OPT_VARIANT == 30 || \
      INT8DFK_SM120_OPT_VARIANT == 31 || \
      INT8DFK_SM120_OPT_VARIANT == 32 || \
      INT8DFK_SM120_OPT_VARIANT == 33 || \
      INT8DFK_SM120_OPT_VARIANT == 34 || \
      INT8DFK_SM120_OPT_VARIANT == 35 || \
      INT8DFK_SM120_OPT_VARIANT == 36 || \
      INT8DFK_SM120_OPT_VARIANT == 37
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_2, _4, _1>, Stride<_1, _2, _0>>,
    Tile<_32, _32, _32>>;
#elif INT8DFK_SM120_OPT_VARIANT == 22 || \
      INT8DFK_SM120_OPT_VARIANT == 25
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_4, _4, _1>, Stride<_1, _4, _0>>,
    // Four atoms in M span 64 rows.  M32 is an invalid permutation for this
    // atom layout and fails cooperative_gemm's copy-partition assertion.
    Tile<_64, _32, _32>>;
#else
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_2, _2, _1>, Stride<_1, _2, _0>>,
    Tile<_32, _32, _32>>;
#endif

#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE == 3
constexpr int kOperandSmemAlignment = 1024;
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      (INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE == 2 || \
       INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE == 4 || \
       INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE == 5)
constexpr int kOperandSmemAlignment = 512;
#else
constexpr int kOperandSmemAlignment = 128;
#endif

struct alignas(kOperandSmemAlignment) G2Sm120Shared {
#if INT8DFK_SM120_OPT_VARIANT == 24 || \
    INT8DFK_SM120_OPT_VARIANT == 26 || \
    INT8DFK_SM120_OPT_VARIANT == 29 || \
    INT8DFK_SM120_OPT_VARIANT == 30 || \
    INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 32 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37
  // Two complete M64/N64 operand stages.  All MMA warps issue vector async
  // copies for the next K tile before consuming the current stage.
  alignas(kOperandSmemAlignment)
      int8_t a[kPipelineStages][kDigits][kTileM * kTileK];
  alignas(kOperandSmemAlignment)
      int8_t b[kPipelineStages][kDigits][kTileN * kTileK];
#if INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37
  alignas(8) uint64_t tma_barrier[kPipelineStages];
#endif
#elif INT8DFK_SM120_OPT_VARIANT == 8
  // is the asymmetric complement to V3: one A digit is streamed outside
  // five resident B digits, for 14,336 bytes at 64x32x64.
  alignas(kOperandSmemAlignment) int8_t a[kTileM * kTileK];
  alignas(kOperandSmemAlignment) int8_t b[kDigits][kTileN * kTileK];
#else
  alignas(kOperandSmemAlignment) int8_t a[kDigits][kTileM * kTileK];
#if INT8DFK_SM120_OPT_VARIANT == 3
  alignas(kOperandSmemAlignment) int8_t b[kTileN * kTileK];
#else
  alignas(kOperandSmemAlignment) int8_t b[kDigits][kTileN * kTileK];
#endif
#endif
#if INT8DFK_SM120_OPT_VARIANT == 10
  alignas(8) uint64_t tma_barrier;
#endif
};

static_assert(sizeof(G2Sm120Shared) <=
                  ((INT8DFK_SM120_OPT_VARIANT == 22 ||
                    INT8DFK_SM120_OPT_VARIANT == 25) ? 60 * 1024 :
                   (INT8DFK_SM120_OPT_VARIANT == 24 ||
                    INT8DFK_SM120_OPT_VARIANT == 26 ||
                    INT8DFK_SM120_OPT_VARIANT == 29 ||
                    INT8DFK_SM120_OPT_VARIANT == 30 ||
                    INT8DFK_SM120_OPT_VARIANT == 32) ? 80 * 1024 :
                   (INT8DFK_SM120_OPT_VARIANT == 31 ||
                    INT8DFK_SM120_OPT_VARIANT == 33 ||
                    INT8DFK_SM120_OPT_VARIANT == 34 ||
                    INT8DFK_SM120_OPT_VARIANT == 35 ||
                    INT8DFK_SM120_OPT_VARIANT == 36 ||
                    INT8DFK_SM120_OPT_VARIANT == 37) ? 81 * 1024 :
                   INT8DFK_SM120_OPT_VARIANT == 18 ? 40 * 1024 :
                   INT8DFK_SM120_OPT_VARIANT == 10 ? 31 * 1024 : 30 * 1024),
              "SM120 G2 operand staging unexpectedly grew");

CUTE_DEVICE int smem_a_offset(int row, int column) {
  return static_cast<int>(SmemALayout{}(make_coord(row, column)));
}

CUTE_DEVICE int smem_b_offset(int row, int column) {
  return static_cast<int>(SmemBLayout{}(make_coord(row, column)));
}

#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_SERIAL_K_LOAD
// CUTLASS's cooperative GEMM preloads K block 1 before issuing MMA for K
// block 0.  That is normally useful latency hiding, but V41 already keeps two
// full INT64 output limbs live and sits at the register limit.  This isolated
// control loads and consumes each K32 operand fragment before advancing, so
// ptxas can reuse the operand registers instead of spilling an accumulator.
template <class... Args,
          class TA, class ALayout, class TB, class BLayout,
          class TC, class CLayout,
          class ALoadTransformOp = cute::identity,
          class BLoadTransformOp = cute::identity,
          class SmemCopyOpA = DefaultCopy,
          class SmemCopyOpB = DefaultCopy>
CUTE_DEVICE void sm120_cooperative_gemm_serial_k(
    uint32_t thread_idx,
    TiledMMA<Args...> const& tiled_mma,
    Tensor<TA, ALayout> const& shared_a,
    Tensor<TB, BLayout> const& shared_b,
    Tensor<TC, CLayout>& accumulator,
    ALoadTransformOp const& a_load_op = {},
    BLoadTransformOp const& b_load_op = {},
    SmemCopyOpA const& = {},
    SmemCopyOpB const& = {}) {
  CUTE_STATIC_ASSERT_V(rank(shared_a) == Int<2>{});
  CUTE_STATIC_ASSERT_V(rank(shared_b) == Int<2>{});
  CUTE_STATIC_ASSERT_V(size<1>(shared_a) == size<1>(shared_b));

  using InputTypeA = typename TA::value_type;
  using InputTypeB = typename TB::value_type;

  auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
  using ReferenceC = decltype(partition_shape_C(
      tiled_mma, make_shape(size<0>(shared_a), size<0>(shared_b))));
  CUTE_STATIC_ASSERT_V(compatible(shape(ReferenceC{}), shape(accumulator)));

  Tensor register_a = thread_mma.partition_fragment_A(shared_a);
  Tensor register_a_input = make_fragment_like<InputTypeA>(register_a);
  Tensor register_b = thread_mma.partition_fragment_B(shared_b);
  Tensor register_b_input = make_fragment_like<InputTypeB>(register_b);

  auto tiled_copy_a = make_tiled_copy_A(
      Copy_Atom<SmemCopyOpA, InputTypeA>{}, thread_mma);
  auto thread_copy_a = tiled_copy_a.get_thread_slice(thread_idx);
  Tensor copy_source_a = thread_copy_a.partition_S(shared_a);
  Tensor copy_dest_a = thread_copy_a.retile_D(register_a_input);
  CUTE_STATIC_ASSERT_V(size<1>(copy_source_a) == size<1>(copy_dest_a));
  CUTE_STATIC_ASSERT_V(size<2>(copy_source_a) == size<2>(copy_dest_a));

  auto tiled_copy_b = make_tiled_copy_B(
      Copy_Atom<SmemCopyOpB, InputTypeB>{}, thread_mma);
  auto thread_copy_b = tiled_copy_b.get_thread_slice(thread_idx);
  Tensor copy_source_b = thread_copy_b.partition_S(shared_b);
  Tensor copy_dest_b = thread_copy_b.retile_D(register_b_input);
  CUTE_STATIC_ASSERT_V(size<1>(copy_source_b) == size<1>(copy_dest_b));
  CUTE_STATIC_ASSERT_V(size<2>(copy_source_b) == size<2>(copy_dest_b));

  constexpr int kRegisterKBlocks = size<2>(register_a);
  CUTE_UNROLL
  for (int k_block = 0; k_block < kRegisterKBlocks; ++k_block) {
    copy(tiled_copy_a, copy_source_a(_, _, k_block),
         copy_dest_a(_, _, k_block));
    copy(tiled_copy_b, copy_source_b(_, _, k_block),
         copy_dest_b(_, _, k_block));
    cute::transform(register_a_input(_, _, k_block),
                    register_a(_, _, k_block), a_load_op);
    cute::transform(register_b_input(_, _, k_block),
                    register_b(_, _, k_block), b_load_op);
    gemm(thread_mma, register_a(_, _, k_block),
         register_b(_, _, k_block), accumulator);
  }
}
#define INT8DFK_SM120_G2_COOPERATIVE_GEMM sm120_cooperative_gemm_serial_k
#else
#define INT8DFK_SM120_G2_COOPERATIVE_GEMM cooperative_gemm
#endif

template <class TiledMma, class TensorA, class TensorB, class TensorC>
CUTE_DEVICE void sm120_operand_gemm(
    uint32_t thread_idx, const TiledMma& tiled_mma,
    const TensorA& shared_a, const TensorB& shared_b, TensorC& accumulator) {
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY == 1
  INT8DFK_SM120_G2_COOPERATIVE_GEMM(
                   thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   SM75_U32x4_LDSM_N{}, DefaultCopy{});
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY == 2
  INT8DFK_SM120_G2_COOPERATIVE_GEMM(
                   thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   DefaultCopy{}, SM75_U32x2_LDSM_N{});
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY == 3
  INT8DFK_SM120_G2_COOPERATIVE_GEMM(
                   thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   SM75_U32x4_LDSM_N{}, SM75_U32x2_LDSM_N{});
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY == 4
  INT8DFK_SM120_G2_COOPERATIVE_GEMM(
                   thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   SM75_U32x2_LDSM_N{}, DefaultCopy{});
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY == 5
  INT8DFK_SM120_G2_COOPERATIVE_GEMM(
                   thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   DefaultCopy{}, SM75_U32x1_LDSM_N{});
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY == 6
  INT8DFK_SM120_G2_COOPERATIVE_GEMM(
                   thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   SM75_U32x2_LDSM_N{}, SM75_U32x1_LDSM_N{});
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY == 7
  INT8DFK_SM120_G2_COOPERATIVE_GEMM(
                   thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   SM75_U32x2_LDSM_N{}, SM75_U32x2_LDSM_N{});
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY == 8
  INT8DFK_SM120_G2_COOPERATIVE_GEMM(
                   thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   SM75_U32x4_LDSM_N{}, SM75_U32x1_LDSM_N{});
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY == 9
  INT8DFK_SM120_G2_COOPERATIVE_GEMM(
                   thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   SM75_U32x1_LDSM_N{}, DefaultCopy{});
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY == 10
  INT8DFK_SM120_G2_COOPERATIVE_GEMM(
                   thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   SM75_U32x1_LDSM_N{}, SM75_U32x1_LDSM_N{});
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_COPY == 11
  INT8DFK_SM120_G2_COOPERATIVE_GEMM(
                   thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   SM75_U32x1_LDSM_N{}, SM75_U32x2_LDSM_N{});
#else
  INT8DFK_SM120_G2_COOPERATIVE_GEMM(
      thread_idx, tiled_mma, shared_a, shared_b, accumulator);
#endif
}

#undef INT8DFK_SM120_G2_COOPERATIVE_GEMM

CUTE_DEVICE void add_shifted_int32_to_signed96(
    int value, int shift, int64_t& low, int32_t& high) {
  if (shift == 64) {
    high += value;
    return;
  }
  const int64_t signed_value = static_cast<int64_t>(value);
  const uint64_t add_bits = static_cast<uint64_t>(signed_value) << shift;
  const int64_t add_low = static_cast<int64_t>(add_bits);
  const int64_t high_twos = signed_value >> (64 - shift);
  high += static_cast<int32_t>(high_twos + (add_low < 0 ? 1 : 0));

  const int64_t previous = low;
  const uint64_t sum_bits = static_cast<uint64_t>(previous) + add_bits;
  const int64_t updated = static_cast<int64_t>(sum_bits);
  if (((previous ^ add_low) >= 0) && ((previous ^ updated) < 0)) {
    high += previous < 0 ? -1 : 1;
  }
  low = updated;
}

#if INT8DFK_SM120_OPT_VARIANT == 2 || \
    INT8DFK_SM120_OPT_VARIANT == 7 || \
    INT8DFK_SM120_OPT_VARIANT == 24 || \
    INT8DFK_SM120_OPT_VARIANT == 26 || \
    INT8DFK_SM120_OPT_VARIANT == 29 || \
    INT8DFK_SM120_OPT_VARIANT == 30 || \
    INT8DFK_SM120_OPT_VARIANT == 32
CUTE_DEVICE void cp_async_16(int8_t* destination, const int8_t* source) {
  const unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(destination));
#if INT8DFK_SM120_OPT_VARIANT == 26 || \
    INT8DFK_SM120_OPT_VARIANT == 29 || \
    INT8DFK_SM120_OPT_VARIANT == 30 || \
    INT8DFK_SM120_OPT_VARIANT == 32
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
               "r"(shared), "l"(source));
#else
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::
               "r"(shared), "l"(source));
#endif
}

CUTE_DEVICE void cp_async_commit_and_wait() {
  asm volatile("cp.async.commit_group;");
  asm volatile("cp.async.wait_group 0;");
}

#if INT8DFK_SM120_OPT_VARIANT == 24 || \
    INT8DFK_SM120_OPT_VARIANT == 26 || \
    INT8DFK_SM120_OPT_VARIANT == 29 || \
    INT8DFK_SM120_OPT_VARIANT == 30 || \
    INT8DFK_SM120_OPT_VARIANT == 32
CUTE_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;");
}

CUTE_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group 0;");
}

CUTE_DEVICE void g2_v24_load_stage(
    G2Sm120Shared& storage, int stage, const int8_t* codes,
    int naop, int kp, int x0, int y0, int k0,
    unsigned a_mask, unsigned b_mask) {
  constexpr int kVectorsPerRow = kTileK / 16;
  constexpr int kVectorsPerPlaneA = kTileM * kVectorsPerRow;
  constexpr int kVectorsPerPlaneB = kTileN * kVectorsPerRow;
  constexpr int kTotalVectors =
      kDigits * (kVectorsPerPlaneA + kVectorsPerPlaneB);
  for (int vector = threadIdx.x; vector < kTotalVectors;
       vector += blockDim.x) {
    if (vector < kDigits * kVectorsPerPlaneA) {
      const int digit = vector / kVectorsPerPlaneA;
      if ((a_mask & (1u << digit)) == 0) continue;
      const int within = vector - digit * kVectorsPerPlaneA;
      const int row = within / kVectorsPerRow;
      const int column = (within - row * kVectorsPerRow) * 16;
      cp_async_16(
          &storage.a[stage][digit][smem_a_offset(row, column)],
          &codes[(static_cast<int64_t>(digit) * naop + x0 + row) * kp +
                 k0 + column]);
    } else {
      const int b_vector = vector - kDigits * kVectorsPerPlaneA;
      const int digit = b_vector / kVectorsPerPlaneB;
      if ((b_mask & (1u << digit)) == 0) continue;
      const int within = b_vector - digit * kVectorsPerPlaneB;
      const int row = within / kVectorsPerRow;
      const int column = (within - row * kVectorsPerRow) * 16;
      cp_async_16(
          &storage.b[stage][digit][smem_b_offset(row, column)],
          &codes[(static_cast<int64_t>(digit) * naop + y0 + row) * kp +
                 k0 + column]);
    }
  }
}
#endif
#endif

#if INT8DFK_SM120_OPT_VARIANT == 10 || \
    INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37
CUTE_DEVICE uint32_t tma_shared_address(const void* pointer) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

CUTE_DEVICE void tma_barrier_init(uint64_t* barrier) {
  const uint32_t address = tma_shared_address(barrier);
  constexpr uint32_t arrivals = 1;
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::
               "r"(address), "r"(arrivals) : "memory");
}

CUTE_DEVICE void tma_barrier_expect_tx(uint64_t* barrier, uint32_t bytes) {
  const uint32_t address = tma_shared_address(barrier);
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::
               "r"(address), "r"(bytes) : "memory");
}

CUTE_DEVICE void tma_load_2d(const CUtensorMap* descriptor, uint64_t* barrier,
                              void* destination, int32_t x, int32_t y) {
  const uint32_t destination_address = tma_shared_address(destination);
  const uint32_t barrier_address = tma_shared_address(barrier);
  const uint64_t descriptor_address = reinterpret_cast<uint64_t>(descriptor);
#if INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37
  // SM120 adds the explicit TMA L2 cache-hint operand.  V36 treats each
  // operand box as streaming; V37 retains boxes for cross-CTA row reuse.
  constexpr uint64_t cache_hint =
#if INT8DFK_SM120_OPT_VARIANT == 36
      0x12F0000000000000ull;
#else
      0x14F0000000000000ull;
#endif
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4}], [%2], %5;" ::
      "r"(destination_address), "l"(descriptor_address), "r"(barrier_address),
      "r"(x), "r"(y), "l"(cache_hint) : "memory");
#else
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];" ::
      "r"(destination_address), "l"(descriptor_address), "r"(barrier_address),
      "r"(x), "r"(y) : "memory");
#endif
}

#if INT8DFK_SM120_OPT_VARIANT == 34
CUTE_DEVICE void tma_prefetch_descriptor(const CUtensorMap* descriptor) {
  const uint64_t descriptor_address = reinterpret_cast<uint64_t>(descriptor);
  asm volatile("prefetch.tensormap [%0];" :: "l"(descriptor_address) : "memory");
}
#endif

#if INT8DFK_SM120_OPT_VARIANT == 35
CUTE_DEVICE void tma_prefetch_2d(const CUtensorMap* descriptor,
                                 int32_t x, int32_t y) {
  const uint64_t descriptor_address = reinterpret_cast<uint64_t>(descriptor);
  asm volatile(
      "cp.async.bulk.prefetch.tensor.2d.L2.global [%0, {%1, %2}];" ::
      "l"(descriptor_address), "r"(x), "r"(y) : "memory");
}
#endif

CUTE_DEVICE void tma_barrier_wait(uint64_t* barrier, uint32_t phase) {
  const uint32_t address = tma_shared_address(barrier);
  asm volatile(
      "{\n\t.reg .pred p;\n\ttma_wait:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra tma_wait;\n\t}\n" :: "r"(address), "r"(phase) : "memory");
}

struct alignas(128) G2TmaDescriptors {
  CUtensorMap maps[2 * kDigits];
};

// r54dc: up to kG2TmaCacheEntries persistent descriptor sets per thread (was one, first call only; the E2E J+K
// path missed on every L-block and uploaded its maps behind the ring prefetch copy).  Never evicted.
constexpr int kG2TmaCacheEntries = 32;
struct G2TmaCacheEntry {
  CUtensorMap* device_maps = nullptr;
  cudaEvent_t ready = nullptr;
  const int8_t* codes = nullptr;
  int naop = 0;
  int kp = 0;
  int device = -1;
  CUcontext context = nullptr;
};
struct G2TmaHostStaging {
  G2TmaDescriptors* descriptors = nullptr;
  cudaEvent_t upload_complete = nullptr;
  bool upload_in_flight = false;
  G2TmaCacheEntry cache[kG2TmaCacheEntries];
  int cache_used = 0;
};
thread_local G2TmaHostStaging g2_tma_host_staging;

cudaError_t acquire_tma_host_staging(G2TmaDescriptors** descriptors,
                                     cudaEvent_t* upload_complete) {
  if (g2_tma_host_staging.descriptors == nullptr) {
    cudaError_t status = cudaMallocHost(
        reinterpret_cast<void**>(&g2_tma_host_staging.descriptors),
        sizeof(G2TmaDescriptors));
    if (status != cudaSuccess) return status;
  }
  if (g2_tma_host_staging.upload_complete == nullptr) {
    cudaError_t status = cudaEventCreateWithFlags(
        &g2_tma_host_staging.upload_complete, cudaEventDisableTiming);
    if (status != cudaSuccess) return status;
  }
  if (g2_tma_host_staging.upload_in_flight) {
    cudaError_t status = cudaEventSynchronize(g2_tma_host_staging.upload_complete);
    if (status != cudaSuccess) return status;
    g2_tma_host_staging.upload_in_flight = false;
  }
  *descriptors = g2_tma_host_staging.descriptors;
  *upload_complete = g2_tma_host_staging.upload_complete;
  return cudaSuccess;
}

cudaError_t encode_tma_map(CUtensorMap* map, const int8_t* source,
                            int rows, int kp, int tile_rows,
                            CUtensorMapSwizzle smem_swizzle) {
  const cuuint64_t dimensions[2] = {static_cast<cuuint64_t>(kp),
                                    static_cast<cuuint64_t>(rows)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(kp)};
  const cuuint32_t box[2] = {static_cast<cuuint32_t>(kTileK),
                              static_cast<cuuint32_t>(tile_rows)};
  const cuuint32_t element_strides[2] = {1, 1};
  const CUresult result = cuTensorMapEncodeTiled(
      map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<int8_t*>(source),
      dimensions, strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
      smem_swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return result == CUDA_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}

cudaError_t prepare_tma_descriptors(const int8_t* codes, int naop, int kp,
                                    cudaStream_t stream,
                                    CUtensorMap** device_maps,
                                    bool* persistent_maps) {
  *persistent_maps = false;
  int current_device = -1;
  cudaError_t status = cudaGetDevice(&current_device);
  if (status != cudaSuccess) return status;
  CUcontext current_context = nullptr;
  if (cuCtxGetCurrent(&current_context) != CUDA_SUCCESS ||
      current_context == nullptr) {
    return cudaErrorUnknown;
  }
  for (int entry = 0; entry < g2_tma_host_staging.cache_used; ++entry) {
    const G2TmaCacheEntry& cached = g2_tma_host_staging.cache[entry];
    if (cached.codes == codes && cached.naop == naop && cached.kp == kp &&
        cached.device == current_device && cached.context == current_context) {
      status = cudaStreamWaitEvent(stream, cached.ready, 0);
      if (status != cudaSuccess) return status;
      *device_maps = cached.device_maps;
      *persistent_maps = true;
      return cudaSuccess;
    }
  }

  G2TmaDescriptors* host = nullptr;
  cudaEvent_t upload_complete = nullptr;
  status = acquire_tma_host_staging(&host, &upload_complete);
  if (status != cudaSuccess) return status;
  constexpr CUtensorMapSwizzle a_smem_swizzle =
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    (INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE == 2 || \
     INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE == 4)
      CU_TENSOR_MAP_SWIZZLE_64B;
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE == 3
      CU_TENSOR_MAP_SWIZZLE_128B;
#else
      CU_TENSOR_MAP_SWIZZLE_NONE;
#endif
  constexpr CUtensorMapSwizzle b_smem_swizzle =
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    (INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE == 2 || \
     INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE == 5)
      CU_TENSOR_MAP_SWIZZLE_64B;
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_SMEM_SWIZZLE == 3
      CU_TENSOR_MAP_SWIZZLE_128B;
#else
      CU_TENSOR_MAP_SWIZZLE_NONE;
#endif
  for (int digit = 0; digit < kDigits; ++digit) {
    const int8_t* plane = codes + static_cast<int64_t>(digit) * naop * kp;
    status = encode_tma_map(&host->maps[digit], plane, naop, kp, kTileM,
                            a_smem_swizzle);
    if (status != cudaSuccess) return status;
    status = encode_tma_map(&host->maps[kDigits + digit], plane, naop, kp,
                            kTileN, b_smem_swizzle);
    if (status != cudaSuccess) return status;
  }
  status = cudaMallocAsync(reinterpret_cast<void**>(device_maps), sizeof(*host), stream);
  if (status != cudaSuccess) return status;
  status = cudaMemcpyAsync(*device_maps, host, sizeof(*host), cudaMemcpyHostToDevice,
                           stream);
  if (status != cudaSuccess) {
    cudaFreeAsync(*device_maps, stream);
    *device_maps = nullptr;
    return status;
  }
  status = cudaEventRecord(upload_complete, stream);
  if (status != cudaSuccess) {
    cudaStreamSynchronize(stream);
    cudaFreeAsync(*device_maps, stream);
    *device_maps = nullptr;
    return status;
  }
  g2_tma_host_staging.upload_in_flight = true;
  if (g2_tma_host_staging.cache_used < kG2TmaCacheEntries) {
    cudaEvent_t ready = nullptr;
    if (cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) == cudaSuccess &&
        cudaEventRecord(ready, stream) == cudaSuccess) {
      G2TmaCacheEntry& entry =
          g2_tma_host_staging.cache[g2_tma_host_staging.cache_used++];
      entry.device_maps = *device_maps;
      entry.ready = ready;
      entry.codes = codes;
      entry.naop = naop;
      entry.kp = kp;
      entry.device = current_device;
      entry.context = current_context;
      *persistent_maps = true;
    } else {
      // Not cached: the caller frees these maps after its G2 as before.  Clear the
      // non-sticky error so the caller's launch check does not see it.
      if (ready) cudaEventDestroy(ready);
      (void)cudaGetLastError();
    }
  }
  return status;
}

#if INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37
CUTE_DEVICE bool g2_v31_issue_stage(
    G2Sm120Shared& storage, int stage,
    const CUtensorMap* descriptors, int x0, int y0, int k0,
    unsigned a_mask, unsigned b_mask) {
  if (a_mask == 0 || b_mask == 0) return false;
  const uint32_t bytes = static_cast<uint32_t>(
      (__popc(a_mask) * kTileM + __popc(b_mask) * kTileN) * kTileK);
  tma_barrier_expect_tx(&storage.tma_barrier[stage], bytes);
  CUTE_UNROLL
  for (int digit = 0; digit < kDigits; ++digit) {
    if (a_mask & (1u << digit)) {
      tma_load_2d(&descriptors[digit], &storage.tma_barrier[stage],
                  storage.a[stage][digit], k0, x0);
    }
    if (b_mask & (1u << digit)) {
      tma_load_2d(&descriptors[kDigits + digit],
                  &storage.tma_barrier[stage], storage.b[stage][digit],
                  k0, y0);
    }
  }
  return true;
}

#if INT8DFK_SM120_OPT_VARIANT == 35
CUTE_DEVICE void g2_v35_prefetch_stage(
    const CUtensorMap* descriptors, int x0, int y0, int k0,
    unsigned a_mask, unsigned b_mask) {
  if (a_mask == 0 || b_mask == 0) return;
  CUTE_UNROLL
  for (int digit = 0; digit < kDigits; ++digit) {
    if (a_mask & (1u << digit)) {
      tma_prefetch_2d(&descriptors[digit], k0, x0);
    }
    if (b_mask & (1u << digit)) {
      tma_prefetch_2d(&descriptors[kDigits + digit], k0, y0);
    }
  }
}
#endif
#endif
#endif

CUTE_DEVICE double diagonal_weight(int diagonal) {
  double weight = 1.0;
  for (int i = 0; i < diagonal; ++i) {
    weight *= 256.0;
  }
  return weight;
}

template <int TileRows>
CUTE_DEVICE unsigned g2_operand_nonzero_mask(
    const uint8_t* nonzero_mask, int row0, int k_block, int n_kblk) {
  constexpr unsigned kAllDigits = (1u << kDigits) - 1u;
  if (nonzero_mask == nullptr) return kAllDigits;
  unsigned mask = 0;
  CUTE_UNROLL
  for (int row_offset = 0; row_offset < TileRows; row_offset += 64) {
    mask |= static_cast<unsigned>(nonzero_mask[
        static_cast<size_t>((row0 + row_offset) / 64) * n_kblk + k_block]);
  }
  return mask & kAllDigits;
}

#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK
CUTE_DEVICE unsigned g2_active_pair_mask(unsigned a_mask, unsigned b_mask) {
  unsigned pair_mask = 0;
  CUTE_UNROLL
  for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
    const unsigned a_active =
        0u - ((a_mask >> static_cast<unsigned>(a_digit)) & 1u);
    pair_mask |= (b_mask & a_active) << (kDigits * a_digit);
  }
  return pair_mask;
}
#endif

__global__ __launch_bounds__(kThreads)
void g2_sm120_device(const int8_t* __restrict__ codes,
                     const double* __restrict__ base,
                     double* __restrict__ output,
                     int nao, int naop, int kp,
                     int n_xt, int n_yt,
                     int kb_per_cta, int n_kblk,
                     int r56_kb_origin, int r56_kb_limit,
                     int triangle, int tile_map,
                     const uint8_t* __restrict__ nonzero_mask,
#if INT8DFK_SM120_OPT_VARIANT == 10 || \
    INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37
                     const CUtensorMap* __restrict__ tma_descriptors,
#endif
                     int64_t deterministic_stride
#if INT8DFK_R48_ACC
                     , int r48_accumulate
#endif
                     ) {
#if INT8DFK_SM120_OPT_VARIANT == 22 || \
    INT8DFK_SM120_OPT_VARIANT == 24 || \
    INT8DFK_SM120_OPT_VARIANT == 26 || \
    INT8DFK_SM120_OPT_VARIANT == 29 || \
    INT8DFK_SM120_OPT_VARIANT == 30 || \
    INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 32 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37 || \
    INT8DFK_SM120_OPT_VARIANT == 25
  // The M128 full-residency and M64 two-stage experiments exceed CUDA's
  // static 48-KiB ceiling but fit SM120's opt-in per-block capacity.
  extern __shared__ __align__(1024) unsigned char dynamic_storage[];
  G2Sm120Shared& storage =
      *reinterpret_cast<G2Sm120Shared*>(dynamic_storage);
#else
  __shared__ G2Sm120Shared storage;
#endif

  int tx = 0;
  int ty = 0;
  const int tile_id = static_cast<int>(blockIdx.x);
  if (tile_map == 1) {
    int remaining = tile_id;
    for (;;) {
      const int ty_min = (tx * kTileM) / kTileN;
      const int run = n_yt - ty_min;
      if (run > 0 && remaining < run) {
        ty = ty_min + remaining;
        break;
      }
      if (run > 0) {
        remaining -= run;
      }
      if (++tx >= n_xt) {
        return;
      }
    }
  } else {
    tx = tile_id % n_xt;
    ty = tile_id / n_xt;
    if (triangle &&
        static_cast<int64_t>(tx) * kTileM >=
            static_cast<int64_t>(ty) * kTileN + kTileN) {
      return;
    }
  }

  // r56: this launch covers K blocks [r56_kb_origin, r56_kb_limit); the mask and TMA extents stay n_kblk.
  const int kb_begin = r56_kb_origin + static_cast<int>(blockIdx.y) * kb_per_cta;
  const int kb_end = min(kb_begin + kb_per_cta, r56_kb_limit);
  if (kb_begin >= kb_end) {
    return;
  }

  const int x0 = tx * kTileM;
  const int y0 = ty * kTileN;
  const Sm120TiledMma tiled_mma{};
  auto thread_mma = tiled_mma.get_thread_slice(threadIdx.x);
  auto identity_c = make_identity_tensor(make_shape(Int<kTileM>{},
                                                    Int<kTileN>{}));
  auto thread_coordinates = thread_mma.partition_C(identity_c);
  auto int_accumulator = thread_mma.make_fragment_C(thread_coordinates);
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    (INT8DFK_SM120_G2_EXPERIMENT_INT_ACCUMULATORS == 2 || \
     INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD == 2)
  auto int_accumulator_secondary =
      thread_mma.make_fragment_C(thread_coordinates);
#endif
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD == 4
  auto radix_accumulator = make_fragment_like<int64_t>(int_accumulator);
#if INT8DFK_SM120_G2_EXPERIMENT_RADIX_KTILES > 1 || \
    INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64 == 1
  auto radix_accumulator_secondary =
      make_fragment_like<int64_t>(int_accumulator);
#elif INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64 == 2
  auto radix_carry_accumulator =
      make_fragment_like<int32_t>(int_accumulator);
#endif
#endif
#if !(INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64)
  auto double_accumulator = make_fragment_like<double>(int_accumulator);
  clear(double_accumulator);
#endif
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_FP64_ACCUMULATORS == 2
  auto double_accumulator_secondary =
      make_fragment_like<double>(int_accumulator);
  clear(double_accumulator_secondary);
#endif
#if INT8DFK_SM120_OPT_VARIANT == 14
  constexpr int kIntegerAccumulationTiles = 32;
  constexpr int kDiagonalCount = 2 * kDigits - 1 - kLowestDiagonal;
  decltype(int_accumulator) diagonal_accumulators[kDiagonalCount];
  CUTE_UNROLL
  for (int diagonal = kLowestDiagonal; diagonal <= 2 * kDigits - 2;
       ++diagonal) {
    clear(diagonal_accumulators[diagonal - kLowestDiagonal]);
  }
#endif

#if INT8DFK_SM120_OPT_VARIANT == 10
  if (threadIdx.x == 0) tma_barrier_init(&storage.tma_barrier);
  __syncthreads();
#elif INT8DFK_SM120_OPT_VARIANT == 31 || \
      INT8DFK_SM120_OPT_VARIANT == 33 || \
      INT8DFK_SM120_OPT_VARIANT == 34 || \
      INT8DFK_SM120_OPT_VARIANT == 35 || \
      INT8DFK_SM120_OPT_VARIANT == 36 || \
      INT8DFK_SM120_OPT_VARIANT == 37
  // A screened-out stage does not execute an mbarrier transaction and thus
  // does not toggle parity.  Track completed transactions per physical stage;
  // deriving parity from the logical K index deadlocks after a skipped reuse.
  uint32_t tma_phase[kPipelineStages] = {};
  if (threadIdx.x == 0) {
#if INT8DFK_SM120_OPT_VARIANT == 34
    CUTE_UNROLL
    for (int descriptor = 0; descriptor < 2 * kDigits; ++descriptor) {
      tma_prefetch_descriptor(&tma_descriptors[descriptor]);
    }
#endif
    CUTE_UNROLL
    for (int stage = 0; stage < kPipelineStages; ++stage) {
      tma_barrier_init(&storage.tma_barrier[stage]);
    }
  }
  __syncthreads();
#endif

#if INT8DFK_SM120_OPT_VARIANT == 24 || \
    INT8DFK_SM120_OPT_VARIANT == 26 || \
    INT8DFK_SM120_OPT_VARIANT == 29 || \
    INT8DFK_SM120_OPT_VARIANT == 30 || \
    INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 32 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37
  // Prime stage zero.  The padded code extent guarantees that every M64/N64
  // vector is in bounds even for the final real-output tile.
  const unsigned first_a_mask =
      g2_operand_nonzero_mask<kTileM>(nonzero_mask, x0, kb_begin, n_kblk);
  const unsigned first_b_mask =
      g2_operand_nonzero_mask<kTileN>(nonzero_mask, y0, kb_begin, n_kblk);
#if INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37
  bool first_stage_has_data = false;
  if (threadIdx.x == 0) {
    first_stage_has_data = g2_v31_issue_stage(
        storage, 0, tma_descriptors, x0, y0, kb_begin * kTileK,
        first_a_mask, first_b_mask);
    if (first_stage_has_data) {
      tma_barrier_wait(&storage.tma_barrier[0], tma_phase[0]);
      tma_phase[0] ^= 1u;
    }
  }
#else
  g2_v24_load_stage(storage, 0, codes, naop, kp, x0, y0,
                    kb_begin * kTileK, first_a_mask, first_b_mask);
  cp_async_commit();
  cp_async_wait();
#endif
  __syncthreads();

#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD == 4 && \
    (INT8DFK_SM120_G2_EXPERIMENT_RADIX_KTILES > 1 || \
     INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64)
  clear(radix_accumulator);
#if INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64 == 2
  clear(radix_carry_accumulator);
#else
  clear(radix_accumulator_secondary);
#endif
#if !INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64
  bool radix_chunk_has_data = false;
#endif
#endif

  for (int kb = kb_begin; kb < kb_end; ++kb) {
    const int stage = (kb - kb_begin) % kPipelineStages;
    const unsigned a_mask =
        g2_operand_nonzero_mask<kTileM>(nonzero_mask, x0, kb, n_kblk);
    const unsigned b_mask =
        g2_operand_nonzero_mask<kTileN>(nonzero_mask, y0, kb, n_kblk);
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK
    const unsigned pair_mask = g2_active_pair_mask(a_mask, b_mask);
#endif

    const bool has_next = kb + 1 < kb_end;
#if (INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37) && \
    (INT8DFK_SM120_OPT_VARIANT != 31 || \
     INT8DFK_SM120_G2_EXPERIMENT_TMA_STAGES == 2)
    bool next_stage_has_data = false;
#endif
#if INT8DFK_SM120_OPT_VARIANT != 31 || \
    INT8DFK_SM120_G2_EXPERIMENT_TMA_STAGES == 2
    if (has_next) {
      const int next_kb = kb + 1;
      const unsigned next_a_mask =
          g2_operand_nonzero_mask<kTileM>(
              nonzero_mask, x0, next_kb, n_kblk);
      const unsigned next_b_mask =
          g2_operand_nonzero_mask<kTileN>(
              nonzero_mask, y0, next_kb, n_kblk);
#if INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37
      if (threadIdx.x == 0) {
          next_stage_has_data = g2_v31_issue_stage(
            storage, stage ^ 1, tma_descriptors, x0, y0,
            next_kb * kTileK, next_a_mask, next_b_mask);
      }
#if INT8DFK_SM120_OPT_VARIANT == 35
      if (threadIdx.x == 0 && kb + 2 < kb_end) {
        const int future_kb = kb + 2;
        const unsigned future_a_mask =
            g2_operand_nonzero_mask<kTileM>(
                nonzero_mask, x0, future_kb, n_kblk);
        const unsigned future_b_mask =
            g2_operand_nonzero_mask<kTileN>(
                nonzero_mask, y0, future_kb, n_kblk);
        g2_v35_prefetch_stage(tma_descriptors, x0, y0,
                              future_kb * kTileK,
                              future_a_mask, future_b_mask);
      }
#endif
#else
      g2_v24_load_stage(storage, stage ^ 1, codes, naop, kp, x0, y0,
                        next_kb * kTileK, next_a_mask, next_b_mask);
      cp_async_commit();
#endif
    }
#endif

#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK
    if (pair_mask != 0) {
#else
    if (a_mask != 0 && b_mask != 0) {
#endif
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD == 4
#if INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64 == 1
      // Accumulate the complete split-K range as two exact four-digit radix
      // limbs and postpone all FP64 work to the output epilogue.  The native
      // split selector caps each CTA's K chain at 65,536 values; even the
      // five-pair diagonal bound keeps either signed limb below 2^58.
      CUTE_UNROLL
      for (int group = 0; group < 2; ++group) {
        const int first_diagonal = kLowestDiagonal + 4 * group;
        const int last_diagonal = first_diagonal + 3;
        decltype(radix_accumulator)& group_accumulator =
            group == 0 ? radix_accumulator : radix_accumulator_secondary;
        CUTE_UNROLL
        for (int diagonal = first_diagonal;
             diagonal <= last_diagonal; ++diagonal) {
          clear(int_accumulator);
          CUTE_UNROLL
          for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
            const int b_digit = diagonal - a_digit;
            if (b_digit < 0 || b_digit >= kDigits ||
#if INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK
                (pair_mask &
                 (1u << (kDigits * a_digit + b_digit))) == 0) {
#else
                (a_mask & (1u << a_digit)) == 0 ||
                (b_mask & (1u << b_digit)) == 0) {
#endif
              continue;
            }
            auto shared_a = make_tensor(
                make_smem_ptr(storage.a[stage][a_digit]), SmemALayout{});
            auto shared_b = make_tensor(
                make_smem_ptr(storage.b[stage][b_digit]), SmemBLayout{});
            sm120_operand_gemm(threadIdx.x, tiled_mma,
                               shared_a, shared_b, int_accumulator);
          }
          const int64_t radix_scale =
              int64_t{1} << (8 * (diagonal - first_diagonal));
          CUTE_UNROLL
          for (int i = 0; i < size(int_accumulator); ++i) {
            group_accumulator(i) +=
                radix_scale * static_cast<int64_t>(int_accumulator(i));
          }
        }
      }
#elif INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64 == 2
      // Store the complete weighted radix polynomial as signed96.  Diagonal
      // d is an INT32 sum shifted by 8*d bits; the balanced high32/low64
      // representation preserves every bit while reducing the live fragment
      // footprint by one register per output.
      CUTE_UNROLL
      for (int diagonal = kLowestDiagonal;
           diagonal <= 2 * kDigits - 2; ++diagonal) {
        clear(int_accumulator);
        CUTE_UNROLL
        for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
          const int b_digit = diagonal - a_digit;
          if (b_digit < 0 || b_digit >= kDigits ||
#if INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK
              (pair_mask &
               (1u << (kDigits * a_digit + b_digit))) == 0) {
#else
              (a_mask & (1u << a_digit)) == 0 ||
              (b_mask & (1u << b_digit)) == 0) {
#endif
            continue;
          }
          auto shared_a = make_tensor(
              make_smem_ptr(storage.a[stage][a_digit]), SmemALayout{});
          auto shared_b = make_tensor(
              make_smem_ptr(storage.b[stage][b_digit]), SmemBLayout{});
          cooperative_gemm(threadIdx.x, tiled_mma,
                           shared_a, shared_b, int_accumulator);
        }
        CUTE_UNROLL
        for (int i = 0; i < size(int_accumulator); ++i) {
          add_shifted_int32_to_signed96(
              int_accumulator(i), 8 * diagonal, radix_accumulator(i),
              radix_carry_accumulator(i));
        }
      }
#elif INT8DFK_SM120_G2_EXPERIMENT_RADIX_KTILES == 1
      // Fold four consecutive base-256 diagonals into one exact INT64
      // fragment.  Each K64 group's worst-case magnitude is below 2^48, so
      // INT64 accumulation and conversion to FP64 are exact.  Two FP64 FMAs
      // replace the original eight while all 24 INT8 MMA operations remain.
      CUTE_UNROLL
      for (int group = 0; group < 2; ++group) {
        const int first_diagonal = kLowestDiagonal + 4 * group;
        const int last_diagonal = first_diagonal + 3;
        clear(radix_accumulator);
        bool any_group_pair = false;
        CUTE_UNROLL
        for (int diagonal = last_diagonal;
             diagonal >= first_diagonal; --diagonal) {
          clear(int_accumulator);
          bool any_pair = false;
          CUTE_UNROLL
          for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
            const int b_digit = diagonal - a_digit;
            if (b_digit < 0 || b_digit >= kDigits ||
#if INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK
                (pair_mask &
                 (1u << (kDigits * a_digit + b_digit))) == 0) {
#else
                (a_mask & (1u << a_digit)) == 0 ||
                (b_mask & (1u << b_digit)) == 0) {
#endif
              continue;
            }
            auto shared_a = make_tensor(
                make_smem_ptr(storage.a[stage][a_digit]), SmemALayout{});
            auto shared_b = make_tensor(
                make_smem_ptr(storage.b[stage][b_digit]), SmemBLayout{});
            cooperative_gemm(threadIdx.x, tiled_mma,
                             shared_a, shared_b, int_accumulator);
            any_pair = true;
          }
          any_group_pair = any_group_pair || any_pair;
          CUTE_UNROLL
          for (int i = 0; i < size(int_accumulator); ++i) {
            radix_accumulator(i) =
                radix_accumulator(i) * int64_t{256} + int_accumulator(i);
          }
        }
        if (any_group_pair) {
          const double weight = diagonal_weight(first_diagonal);
          CUTE_UNROLL
          for (int i = 0; i < size(radix_accumulator); ++i) {
            double_accumulator(i) +=
                weight * static_cast<double>(radix_accumulator(i));
          }
        }
      }
#else
      // Keep the two four-diagonal radix groups in separate INT64 fragments
      // across several K64 tiles.  A group remains below 2^52 for up to 16
      // tiles, so both the accumulation and the eventual FP64 conversion are
      // exact while two FP64 FMAs are amortized over the whole group.
      CUTE_UNROLL
      for (int group = 0; group < 2; ++group) {
        const int first_diagonal = kLowestDiagonal + 4 * group;
        const int last_diagonal = first_diagonal + 3;
        decltype(radix_accumulator)& group_accumulator =
            group == 0 ? radix_accumulator : radix_accumulator_secondary;
        CUTE_UNROLL
        for (int diagonal = first_diagonal;
             diagonal <= last_diagonal; ++diagonal) {
          clear(int_accumulator);
          bool any_pair = false;
          CUTE_UNROLL
          for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
            const int b_digit = diagonal - a_digit;
            if (b_digit < 0 || b_digit >= kDigits ||
#if INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK
                (pair_mask &
                 (1u << (kDigits * a_digit + b_digit))) == 0) {
#else
                (a_mask & (1u << a_digit)) == 0 ||
                (b_mask & (1u << b_digit)) == 0) {
#endif
              continue;
            }
            auto shared_a = make_tensor(
                make_smem_ptr(storage.a[stage][a_digit]), SmemALayout{});
            auto shared_b = make_tensor(
                make_smem_ptr(storage.b[stage][b_digit]), SmemBLayout{});
            cooperative_gemm(threadIdx.x, tiled_mma,
                             shared_a, shared_b, int_accumulator);
            any_pair = true;
          }
          if (any_pair) {
            radix_chunk_has_data = true;
            const int64_t radix_scale =
                int64_t{1} << (8 * (diagonal - first_diagonal));
            CUTE_UNROLL
            for (int i = 0; i < size(int_accumulator); ++i) {
              group_accumulator(i) +=
                  radix_scale * static_cast<int64_t>(int_accumulator(i));
            }
          }
        }
      }
#endif
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD == 2
      // Adjacent-pair control uses only one extra INT32 fragment.  The largest
      // folded K64 value is below 1.35e9 and cannot overflow signed INT32.
      CUTE_UNROLL
      for (int group = 0; group < 4; ++group) {
        const int first_diagonal = kLowestDiagonal + 2 * group;
        const int second_diagonal = first_diagonal + 1;
        clear(int_accumulator);
        clear(int_accumulator_secondary);
        bool any_pair = false;
        CUTE_UNROLL
        for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
          const int b_digit = first_diagonal - a_digit;
          if (b_digit < 0 || b_digit >= kDigits ||
#if INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK
              (pair_mask &
               (1u << (kDigits * a_digit + b_digit))) == 0) {
#else
              (a_mask & (1u << a_digit)) == 0 ||
              (b_mask & (1u << b_digit)) == 0) {
#endif
            continue;
          }
          auto shared_a = make_tensor(
              make_smem_ptr(storage.a[stage][a_digit]), SmemALayout{});
          auto shared_b = make_tensor(
              make_smem_ptr(storage.b[stage][b_digit]), SmemBLayout{});
          cooperative_gemm(threadIdx.x, tiled_mma,
                           shared_a, shared_b, int_accumulator);
          any_pair = true;
        }
        CUTE_UNROLL
        for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
          const int b_digit = second_diagonal - a_digit;
          if (b_digit < 0 || b_digit >= kDigits ||
#if INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK
              (pair_mask &
               (1u << (kDigits * a_digit + b_digit))) == 0) {
#else
              (a_mask & (1u << a_digit)) == 0 ||
              (b_mask & (1u << b_digit)) == 0) {
#endif
            continue;
          }
          auto shared_a = make_tensor(
              make_smem_ptr(storage.a[stage][a_digit]), SmemALayout{});
          auto shared_b = make_tensor(
              make_smem_ptr(storage.b[stage][b_digit]), SmemBLayout{});
          cooperative_gemm(threadIdx.x, tiled_mma,
                           shared_a, shared_b, int_accumulator_secondary);
          any_pair = true;
        }
        if (any_pair) {
          const double weight = diagonal_weight(first_diagonal);
          CUTE_UNROLL
          for (int i = 0; i < size(int_accumulator); ++i) {
            const int combined = int_accumulator(i) +
                                 int_accumulator_secondary(i) * 256;
            double_accumulator(i) +=
                weight * static_cast<double>(combined);
          }
        }
      }
#else
      CUTE_UNROLL
      for (int diagonal = kLowestDiagonal; diagonal <= 2 * kDigits - 2;
           ++diagonal) {
        clear(int_accumulator);
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_INT_ACCUMULATORS == 2
        clear(int_accumulator_secondary);
#endif
        bool any_pair = false;
        CUTE_UNROLL
        for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
          const int b_digit = diagonal - a_digit;
          if (b_digit < 0 || b_digit >= kDigits ||
#if INT8DFK_SM120_G2_EXPERIMENT_PAIR_MASK
              (pair_mask &
               (1u << (kDigits * a_digit + b_digit))) == 0) {
#else
              (a_mask & (1u << a_digit)) == 0 ||
              (b_mask & (1u << b_digit)) == 0) {
#endif
            continue;
          }
          auto shared_a = make_tensor(
              make_smem_ptr(storage.a[stage][a_digit]), SmemALayout{});
          auto shared_b = make_tensor(
              make_smem_ptr(storage.b[stage][b_digit]), SmemBLayout{});
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_INT_ACCUMULATORS == 2
          decltype(int_accumulator)& selected_int_accumulator =
              (a_digit & 1) ? int_accumulator_secondary : int_accumulator;
#else
          decltype(int_accumulator)& selected_int_accumulator = int_accumulator;
#endif
#if INT8DFK_SM120_OPT_VARIANT == 30
          cooperative_gemm(threadIdx.x, tiled_mma,
                           shared_a, shared_b, selected_int_accumulator,
                           cute::identity{}, cute::identity{},
                           SM100_U8x16_LDSM_T{}, SM100_U8x8_LDSM_T{});
#elif INT8DFK_SM120_OPT_VARIANT == 32 || \
      INT8DFK_SM120_OPT_VARIANT == 33
          cooperative_gemm(threadIdx.x, tiled_mma,
                           shared_a, shared_b, selected_int_accumulator,
                           cute::identity{}, cute::identity{},
                           SM75_U32x4_LDSM_N{}, SM75_U32x2_LDSM_N{});
#else
          cooperative_gemm(threadIdx.x, tiled_mma,
                           shared_a, shared_b, selected_int_accumulator);
#endif
          any_pair = true;
        }
        if (any_pair) {
          const double weight = diagonal_weight(diagonal);
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_FP64_ACCUMULATORS == 2
          decltype(double_accumulator)& selected_double_accumulator =
              (diagonal & 1) ? double_accumulator_secondary
                             : double_accumulator;
#else
          decltype(double_accumulator)& selected_double_accumulator =
              double_accumulator;
#endif
          CUTE_UNROLL
          for (int i = 0; i < size(int_accumulator); ++i) {
            int combined_accumulator = int_accumulator(i);
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_INT_ACCUMULATORS == 2
            combined_accumulator += int_accumulator_secondary(i);
#endif
            selected_double_accumulator(i) +=
                weight * static_cast<double>(combined_accumulator);
          }
        }
      }
#endif
    }

#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_RADIX_FOLD == 4 && \
    INT8DFK_SM120_G2_EXPERIMENT_RADIX_KTILES > 1
    const bool flush_radix =
        ((kb - kb_begin + 1) %
             INT8DFK_SM120_G2_EXPERIMENT_RADIX_KTILES == 0) ||
        !has_next;
    if (flush_radix) {
      if (radix_chunk_has_data) {
        const double low_weight = diagonal_weight(kLowestDiagonal);
        const double high_weight = diagonal_weight(kLowestDiagonal + 4);
        CUTE_UNROLL
        for (int i = 0; i < size(radix_accumulator); ++i) {
          double_accumulator(i) +=
              low_weight * static_cast<double>(radix_accumulator(i));
          double_accumulator(i) += high_weight *
              static_cast<double>(radix_accumulator_secondary(i));
        }
      }
      clear(radix_accumulator);
      clear(radix_accumulator_secondary);
      radix_chunk_has_data = false;
    }
#endif

#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_TMA_STAGES == 1
    // One stage halves the operand footprint, permitting two CTAs per SM.
    // The stage cannot be overwritten until every warp finishes its current
    // shared-memory reads, so issue and wait for the next tile between two
    // CTA-wide barriers rather than overlapping it with MMA.
    __syncthreads();
    if (has_next && threadIdx.x == 0) {
      const int next_kb = kb + 1;
      const unsigned next_a_mask =
          g2_operand_nonzero_mask<kTileM>(
              nonzero_mask, x0, next_kb, n_kblk);
      const unsigned next_b_mask =
          g2_operand_nonzero_mask<kTileN>(
              nonzero_mask, y0, next_kb, n_kblk);
      const bool next_stage_has_data = g2_v31_issue_stage(
          storage, 0, tma_descriptors, x0, y0, next_kb * kTileK,
          next_a_mask, next_b_mask);
      if (next_stage_has_data) {
        tma_barrier_wait(&storage.tma_barrier[0], tma_phase[0]);
        tma_phase[0] ^= 1u;
      }
    }
    __syncthreads();
#else
    if (has_next) {
#if INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37
      if (threadIdx.x == 0 && next_stage_has_data) {
        const int next_stage = stage ^ 1;
        tma_barrier_wait(&storage.tma_barrier[next_stage],
                         tma_phase[next_stage]);
        tma_phase[next_stage] ^= 1u;
      }
#else
      cp_async_wait();
#endif
    }
    __syncthreads();
#endif
  }
#else
  for (int kb = kb_begin; kb < kb_end; ++kb) {
    const int k0 = kb * kTileK;
    constexpr unsigned kAllDigits = (1u << kDigits) - 1u;
    unsigned a_mask = nonzero_mask
        ? static_cast<unsigned>(
              nonzero_mask[(static_cast<size_t>(x0 / 64) * n_kblk) + kb]) &
              kAllDigits
        : kAllDigits;
#if INT8DFK_SM120_OPT_VARIANT == 22 || \
    INT8DFK_SM120_OPT_VARIANT == 24 || \
    INT8DFK_SM120_OPT_VARIANT == 26 || \
    INT8DFK_SM120_OPT_VARIANT == 29 || \
    INT8DFK_SM120_OPT_VARIANT == 30 || \
    INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 32 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37 || \
    INT8DFK_SM120_OPT_VARIANT == 25
    // BM128 spans two exact 64-row census blocks.  A plane can be skipped only
    // when both halves are zero; this is the same union used by SM100 BM128.
    if (nonzero_mask) {
      a_mask |= static_cast<unsigned>(
          nonzero_mask[(static_cast<size_t>(x0 / 64 + 1) * n_kblk) + kb]) &
          kAllDigits;
    }
#endif
    const unsigned b_mask = nonzero_mask
        ? static_cast<unsigned>(
              nonzero_mask[(static_cast<size_t>(y0 / 64) * n_kblk) + kb]) &
              kAllDigits
        : kAllDigits;
    if (a_mask == 0 || b_mask == 0) {
#if INT8DFK_SM120_OPT_VARIANT == 14
      const int completed_k_tiles = kb - kb_begin + 1;
      if ((completed_k_tiles % kIntegerAccumulationTiles) == 0 ||
          kb + 1 >= kb_end) {
        CUTE_UNROLL
        for (int diagonal = kLowestDiagonal;
             diagonal <= 2 * kDigits - 2; ++diagonal) {
          auto& diagonal_accumulator =
              diagonal_accumulators[diagonal - kLowestDiagonal];
          const double weight = diagonal_weight(diagonal);
          CUTE_UNROLL
          for (int i = 0; i < size(diagonal_accumulator); ++i) {
            double_accumulator(i) += weight * static_cast<double>(
                diagonal_accumulator(i));
          }
          clear(diagonal_accumulator);
        }
      }
#endif
      continue;
    }
    constexpr int a_elements = kDigits * kTileM * kTileK;
    constexpr int b_elements = kDigits * kTileN * kTileK;

#if INT8DFK_SM120_OPT_VARIANT == 10
    const bool full_a_tile = x0 + kTileM <= naop;
    const bool full_b_tile = y0 + kTileN <= naop;
    if (threadIdx.x == 0 && (full_a_tile || full_b_tile)) {
      const uint32_t bytes =
          (full_a_tile ? kDigits * kTileM * kTileK : 0) +
          (full_b_tile ? kDigits * kTileN * kTileK : 0);
      tma_barrier_expect_tx(&storage.tma_barrier, bytes);
      if (full_a_tile) {
        CUTE_UNROLL
        for (int digit = 0; digit < kDigits; ++digit) {
          tma_load_2d(&tma_descriptors[digit], &storage.tma_barrier,
                      storage.a[digit], k0, x0);
        }
      }
      if (full_b_tile) {
        CUTE_UNROLL
        for (int digit = 0; digit < kDigits; ++digit) {
          tma_load_2d(&tma_descriptors[kDigits + digit], &storage.tma_barrier,
                      storage.b[digit], k0, y0);
        }
      }
      // Each split-K CTA owns a freshly initialized barrier; its first wait
      // is phase zero even when its global kb range starts at an odd tile.
      tma_barrier_wait(&storage.tma_barrier, (kb - kb_begin) & 1);
    }
    __syncthreads();
    if (!full_a_tile) {
      for (int index = threadIdx.x; index < a_elements; index += blockDim.x) {
        const int digit = index / (kTileM * kTileK);
        const int within = index - digit * kTileM * kTileK;
        const int row = within / kTileK;
        const int column = within - row * kTileK;
        const int global_row = x0 + row;
        storage.a[digit][smem_a_offset(row, column)] = global_row < naop
            ? codes[(static_cast<int64_t>(digit) * naop + global_row) * kp +
                    k0 + column]
            : int8_t{0};
      }
    }
    if (!full_b_tile) {
      for (int index = threadIdx.x; index < b_elements; index += blockDim.x) {
        const int digit = index / (kTileN * kTileK);
        const int within = index - digit * kTileN * kTileK;
        const int row = within / kTileK;
        const int column = within - row * kTileK;
        const int global_row = y0 + row;
        storage.b[digit][smem_b_offset(row, column)] = global_row < naop
            ? codes[(static_cast<int64_t>(digit) * naop + global_row) * kp +
                    k0 + column]
            : int8_t{0};
      }
    }
#else
    // retains all B digits and streams one A digit below.
#if INT8DFK_SM120_OPT_VARIANT != 8
    for (int index = threadIdx.x; index < a_elements; index += blockDim.x) {
      const int digit = index / (kTileM * kTileK);
#if INT8DFK_SM120_OPT_VARIANT == 11 || \
    INT8DFK_SM120_OPT_VARIANT == 14 || \
    INT8DFK_SM120_OPT_VARIANT == 18 || \
    INT8DFK_SM120_OPT_VARIANT == 22 || \
    INT8DFK_SM120_OPT_VARIANT == 25
      // The digit mask is producer metadata too: an inactive plane is never
      // consumed by an MMA below, so avoid fetching it from global memory.
      if ((a_mask & (1u << digit)) == 0) continue;
#endif
      const int within = index - digit * kTileM * kTileK;
      const int row = within / kTileK;
      const int column = within - row * kTileK;
      const int global_row = x0 + row;
#if INT8DFK_SM120_OPT_VARIANT == 2 || INT8DFK_SM120_OPT_VARIANT == 7
      if ((column & 15) == 0 && global_row < naop) {
        cp_async_16(&storage.a[digit][smem_a_offset(row, column)],
                    &codes[(static_cast<int64_t>(digit) * naop + global_row) * kp +
                           k0 + column]);
      } else if ((column & 15) == 0) {
        // Keep invalid tail vectors zero without issuing an out-of-range async load.
        #pragma unroll
        for (int lane = 0; lane < 16; ++lane) {
          storage.a[digit][smem_a_offset(row, column + lane)] = int8_t{0};
        }
      }
#else
      storage.a[digit][smem_a_offset(row, column)] = global_row < naop
          ? codes[(static_cast<int64_t>(digit) * naop + global_row) * kp +
                  k0 + column]
          : int8_t{0};
#endif
    }
#endif
#if INT8DFK_SM120_OPT_VARIANT == 2
    cp_async_commit_and_wait();
#endif
#if INT8DFK_SM120_OPT_VARIANT == 3
    // One B plane is staged and consumed at a time below.
#else
    for (int index = threadIdx.x; index < b_elements; index += blockDim.x) {
      const int digit = index / (kTileN * kTileK);
#if INT8DFK_SM120_OPT_VARIANT == 11 || \
    INT8DFK_SM120_OPT_VARIANT == 14 || \
    INT8DFK_SM120_OPT_VARIANT == 18 || \
    INT8DFK_SM120_OPT_VARIANT == 22 || \
    INT8DFK_SM120_OPT_VARIANT == 25
      if ((b_mask & (1u << digit)) == 0) continue;
#endif
      const int within = index - digit * kTileN * kTileK;
      const int row = within / kTileK;
      const int column = within - row * kTileK;
      const int global_row = y0 + row;
      // Producer and MMA consume the identical B layout mapping.
#if INT8DFK_SM120_OPT_VARIANT == 7
      if ((column & 15) == 0 && global_row < naop) {
        cp_async_16(&storage.b[digit][smem_b_offset(row, column)],
                    &codes[(static_cast<int64_t>(digit) * naop + global_row) * kp +
                           k0 + column]);
      } else if ((column & 15) == 0) {
        #pragma unroll
        for (int lane = 0; lane < 16; ++lane) {
          storage.b[digit][smem_b_offset(row, column + lane)] = int8_t{0};
        }
      }
#else
      storage.b[digit][smem_b_offset(row, column)] = global_row < naop
          ? codes[(static_cast<int64_t>(digit) * naop + global_row) * kp +
                  k0 + column]
          : int8_t{0};
#endif
    }
#endif
#if INT8DFK_SM120_OPT_VARIANT == 7
    cp_async_commit_and_wait();
#endif
#endif  // INT8DFK_SM120_OPT_VARIANT == 10
    __syncthreads();

#if INT8DFK_SM120_OPT_VARIANT == 3
    CUTE_UNROLL
    for (int b_digit = 0; b_digit < kDigits; ++b_digit) {
      if ((b_mask & (1u << b_digit)) == 0) continue;
      for (int index = threadIdx.x; index < kTileN * kTileK; index += blockDim.x) {
        const int row = index / kTileK;
        const int column = index - row * kTileK;
        const int global_row = y0 + row;
        storage.b[smem_b_offset(row, column)] = global_row < naop
            ? codes[(static_cast<int64_t>(b_digit) * naop + global_row) * kp +
                    k0 + column]
            : int8_t{0};
      }
      __syncthreads();
      CUTE_UNROLL
      for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
        if ((a_mask & (1u << a_digit)) == 0) continue;
        const int diagonal = a_digit + b_digit;
        if (diagonal < kLowestDiagonal) continue;
        auto shared_a = make_tensor(make_smem_ptr(storage.a[a_digit]), SmemALayout{});
        auto shared_b = make_tensor(make_smem_ptr(storage.b), SmemBLayout{});
        clear(int_accumulator);
        cooperative_gemm(threadIdx.x, tiled_mma, shared_a, shared_b, int_accumulator);
        const double weight = diagonal_weight(diagonal);
        CUTE_UNROLL
        for (int i = 0; i < size(int_accumulator); ++i) {
          double_accumulator(i) += weight * static_cast<double>(int_accumulator(i));
        }
      }
      __syncthreads();
    }
#elif INT8DFK_SM120_OPT_VARIANT == 8
    CUTE_UNROLL
    for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
      if ((a_mask & (1u << a_digit)) == 0) continue;
      for (int index = threadIdx.x; index < kTileM * kTileK;
           index += blockDim.x) {
        const int row = index / kTileK;
        const int column = index - row * kTileK;
        const int global_row = x0 + row;
        storage.a[smem_a_offset(row, column)] = global_row < naop
            ? codes[(static_cast<int64_t>(a_digit) * naop + global_row) * kp +
                    k0 + column]
            : int8_t{0};
      }
      __syncthreads();
      CUTE_UNROLL
      for (int b_digit = 0; b_digit < kDigits; ++b_digit) {
        if ((b_mask & (1u << b_digit)) == 0) continue;
        const int diagonal = a_digit + b_digit;
        if (diagonal < kLowestDiagonal) continue;
        auto shared_a = make_tensor(make_smem_ptr(storage.a), SmemALayout{});
        auto shared_b = make_tensor(make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
        clear(int_accumulator);
        cooperative_gemm(threadIdx.x, tiled_mma, shared_a, shared_b, int_accumulator);
        const double weight = diagonal_weight(diagonal);
        CUTE_UNROLL
        for (int i = 0; i < size(int_accumulator); ++i) {
          double_accumulator(i) += weight * static_cast<double>(int_accumulator(i));
        }
      }
      __syncthreads();
    }
#elif INT8DFK_SM120_OPT_VARIANT == 11 || \
      INT8DFK_SM120_OPT_VARIANT == 14 || \
      INT8DFK_SM120_OPT_VARIANT == 18 || \
      INT8DFK_SM120_OPT_VARIANT == 22 || \
      INT8DFK_SM120_OPT_VARIANT == 25
    // SM100 accumulated every equal-weight digit-pair diagonal in integer
    // arithmetic before the FP64 epilogue.  Recreate that schedule with the
    // fully resident SMEM operands: one register fragment is enough, and the
    // weak SM120 FP64 pipe now sees eight conversions instead of 24 per K tile.
    CUTE_UNROLL
    for (int diagonal = kLowestDiagonal; diagonal <= 2 * kDigits - 2;
         ++diagonal) {
#if INT8DFK_SM120_OPT_VARIANT == 14
      auto& diagonal_accumulator =
          diagonal_accumulators[diagonal - kLowestDiagonal];
#else
      clear(int_accumulator);
      auto& diagonal_accumulator = int_accumulator;
#endif
      bool any_pair = false;
      CUTE_UNROLL
      for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
        const int b_digit = diagonal - a_digit;
        if (b_digit < 0 || b_digit >= kDigits ||
            (a_mask & (1u << a_digit)) == 0 ||
            (b_mask & (1u << b_digit)) == 0) {
          continue;
        }
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a[a_digit]), SmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
        cooperative_gemm(threadIdx.x, tiled_mma,
                         shared_a, shared_b, diagonal_accumulator);
        any_pair = true;
      }
#if INT8DFK_SM120_OPT_VARIANT == 11 || \
    INT8DFK_SM120_OPT_VARIANT == 18 || \
    INT8DFK_SM120_OPT_VARIANT == 22 || \
    INT8DFK_SM120_OPT_VARIANT == 25
      if (any_pair) {
        const double weight = diagonal_weight(diagonal);
        CUTE_UNROLL
        for (int i = 0; i < size(diagonal_accumulator); ++i) {
          double_accumulator(i) +=
              weight * static_cast<double>(diagonal_accumulator(i));
        }
      }
#else
      (void)any_pair;
#endif
    }
#else
    CUTE_UNROLL
    for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
      CUTE_UNROLL
      for (int b_digit = 0; b_digit < kDigits; ++b_digit) {
        if ((a_mask & (1u << a_digit)) == 0 ||
            (b_mask & (1u << b_digit)) == 0) {
          continue;
        }
        const int diagonal = a_digit + b_digit;
        if (diagonal < kLowestDiagonal) {
          continue;
        }
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a[a_digit]), SmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
        clear(int_accumulator);
        cooperative_gemm(threadIdx.x, tiled_mma,
                         shared_a, shared_b, int_accumulator);
        const double weight = diagonal_weight(diagonal);
        CUTE_UNROLL
        for (int i = 0; i < size(int_accumulator); ++i) {
          double_accumulator(i) +=
              weight * static_cast<double>(int_accumulator(i));
        }
      }
    }
#endif
#if INT8DFK_SM120_OPT_VARIANT == 14
    const int completed_k_tiles = kb - kb_begin + 1;
    if ((completed_k_tiles % kIntegerAccumulationTiles) == 0 ||
        kb + 1 >= kb_end) {
      CUTE_UNROLL
      for (int diagonal = kLowestDiagonal; diagonal <= 2 * kDigits - 2;
           ++diagonal) {
        auto& diagonal_accumulator =
            diagonal_accumulators[diagonal - kLowestDiagonal];
        const double weight = diagonal_weight(diagonal);
        CUTE_UNROLL
        for (int i = 0; i < size(diagonal_accumulator); ++i) {
          double_accumulator(i) += weight * static_cast<double>(
              diagonal_accumulator(i));
        }
        clear(diagonal_accumulator);
      }
    }
#endif
    __syncthreads();
  }
#endif

#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_FP64_ACCUMULATORS == 2
  CUTE_UNROLL
  for (int i = 0; i < size(double_accumulator); ++i) {
    double_accumulator(i) += double_accumulator_secondary(i);
  }
#endif
  CUTE_UNROLL
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64
  for (int i = 0; i < size(radix_accumulator); ++i) {
#else
  for (int i = 0; i < size(double_accumulator); ++i) {
#endif
    const auto coordinate = thread_coordinates(i);
    const int x = x0 + get<0>(coordinate);
    const int y = y0 + get<1>(coordinate);
    if (x >= nao || y >= nao || (triangle && x > y)) {
      continue;
    }
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64 == 1
#if INT8DFK_SM120_G2_EXPERIMENT_DEFER_RADIX_SCALE
    // The omitted factor is exactly 2^8.  Store each split's unscaled radix
    // value and apply that exact exponent shift once after deterministic
    // reduction, rather than issuing it in every split-K CTA.
    const double contraction =
        static_cast<double>(radix_accumulator_secondary(i)) *
            4294967296.0 +
        static_cast<double>(radix_accumulator(i));
#else
    const double contraction =
        (static_cast<double>(radix_accumulator_secondary(i)) *
             4294967296.0 +
         static_cast<double>(radix_accumulator(i))) * 256.0;
#endif
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64 == 2
    const double contraction =
        static_cast<double>(radix_carry_accumulator(i)) *
            18446744073709551616.0 +
        static_cast<double>(radix_accumulator(i));
#else
    const double contraction = double_accumulator(i);
#endif
#if defined(INT8DFK_SM120_G2_DETERMINISTIC) && \
    INT8DFK_SM120_G2_EXPERIMENT_DEFER_SCALE
    // Every split-K CTA shares the same row scales.  Preserve the unscaled
    // contraction here and apply the two FP64 multiplies once after the fixed-
    // order reduction instead of repeating them for every split.
    const double value = contraction;
#else
    const double value = contraction * base[x] * base[y];
#endif
#if defined(INT8DFK_SM120_G2_DETERMINISTIC)
    const int64_t split_offset =
        static_cast<int64_t>(blockIdx.y) * deterministic_stride;
#if INT8DFK_R48_ACC
    // r48: park the value in the (now idle) operand shared memory; the slots are updated below, after the
    // unrolled conversion loop, so that the read-modify-write does not raise the kernel's register count.
    reinterpret_cast<double*>(dynamic_storage)[
        static_cast<int>(threadIdx.x) * static_cast<int>(size(radix_accumulator)) + i] = value;
#else
    if (triangle) {
      const int64_t packed = static_cast<int64_t>(y) * (y + 1) / 2 + x;
      output[split_offset + packed] = value;
    } else {
      output[split_offset + static_cast<int64_t>(x) * nao + y] = value;
    }
#endif
#else
    atomicAdd(output + static_cast<int64_t>(x) * nao + y, value);
    if (triangle && x < y) {
      atomicAdd(output + static_cast<int64_t>(y) * nao + x, value);
    }
#endif
  }
#if INT8DFK_R48_ACC
#if !defined(INT8DFK_SM120_G2_DETERMINISTIC) || INT8DFK_SM120_OPT_VARIANT != 31 || \
    !INT8DFK_SM120_G2_EXPERIMENT_DEFER_FP64
#error "r48 needs the deterministic two-limb (V45) path"
#endif
  // r48: every (split, element) slot is written by exactly one thread of one CTA of a launch.  The first L
  // block of a K call stores, later L blocks add; the launches are ordered on the stream.
  static_assert(sizeof(G2Sm120Shared) >= sizeof(double) * kTileM * kTileN, "r48 stage fits the operand shared memory");
  {
    const double* const r48_stage = reinterpret_cast<const double*>(dynamic_storage) +
        static_cast<int>(threadIdx.x) * static_cast<int>(size(radix_accumulator));
    const int64_t r48_split = static_cast<int64_t>(blockIdx.y) * deterministic_stride;
    for (int i = 0; i < size(radix_accumulator); ++i) {
      const auto coordinate = thread_coordinates(i);
      const int x = x0 + get<0>(coordinate);
      const int y = y0 + get<1>(coordinate);
      if (x >= nao || y >= nao || (triangle && x > y)) {
        continue;
      }
      double* const r48_slot = output + r48_split +
          (triangle ? static_cast<int64_t>(y) * (y + 1) / 2 + x : static_cast<int64_t>(x) * nao + y);
      const double r48_value = r48_stage[i];
      *r48_slot = r48_accumulate ? *r48_slot + r48_value : r48_value;
    }
  }
#endif
}

#if defined(INT8DFK_SM120_G2_DETERMINISTIC)
__global__ void g2_sm120_reduce_workspace(
    const double* __restrict__ workspace,
    const double* __restrict__ base,
    double* __restrict__ output,
    int64_t output_elements, int64_t workspace_stride,
    int nao, int split_k, int triangle) {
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
      if (x > y) {
        continue;
      }
      workspace_index = static_cast<int64_t>(y) * (y + 1) / 2 + x;
#if INT8DFK_SM120_G2_EXPERIMENT_DEFER_SCALE
    } else {
      x = static_cast<int>(index / nao);
      y = static_cast<int>(index - static_cast<int64_t>(x) * nao);
#endif
    }
    double value = workspace[workspace_index];
    for (int split = 1; split < split_k; ++split) {
      value += workspace[static_cast<int64_t>(split) * workspace_stride +
                         workspace_index];
    }
#if INT8DFK_SM120_G2_EXPERIMENT_DEFER_SCALE
#if INT8DFK_SM120_G2_EXPERIMENT_DEFER_RADIX_SCALE
    value *= 256.0 * base[x] * base[y];
#else
    value *= base[x] * base[y];
#endif
#else
    (void)base;
#endif
    output[index] += value;
    if (triangle && x < y) {
      output[static_cast<int64_t>(y) * nao + x] += value;
    }
  }
}

#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_REDUCE_SPLIT16
// Production selects split-K=16 for the current molecule range.  Keep the
// exact left-to-right FP64 reduction order, but expose the fixed trip count so
// ptxas can remove the runtime loop branch and split-stride multiply.
__global__ void g2_sm120_reduce_workspace_split16(
    const double* __restrict__ workspace,
    const double* __restrict__ base,
    double* __restrict__ output,
    int64_t output_elements, int64_t workspace_stride,
    int nao, int triangle) {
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
      if (x > y) {
        continue;
      }
      workspace_index = static_cast<int64_t>(y) * (y + 1) / 2 + x;
#if INT8DFK_SM120_G2_EXPERIMENT_DEFER_SCALE
    } else {
      x = static_cast<int>(index / nao);
      y = static_cast<int>(index - static_cast<int64_t>(x) * nao);
#endif
    }
    double value = workspace[workspace_index];
    CUTE_UNROLL
    for (int split = 1; split < 16; ++split) {
      value += workspace[
          static_cast<int64_t>(split) * workspace_stride + workspace_index];
    }
#if INT8DFK_SM120_G2_EXPERIMENT_DEFER_SCALE
#if INT8DFK_SM120_G2_EXPERIMENT_DEFER_RADIX_SCALE
    value *= 256.0 * base[x] * base[y];
#else
    value *= base[x] * base[y];
#endif
#else
    (void)base;
#endif
    output[index] += value;
    if (triangle && x < y) {
      output[static_cast<int64_t>(y) * nao + x] += value;
    }
  }
}
#endif
#endif

#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_MASK_PLAN >= 2
__global__ void g2_sm120_mask_device(const uint4* __restrict__ codes,
                                     unsigned char* __restrict__ mask,
                                     int naop, int kp, int nkb) {
  const int flat = static_cast<int>(blockIdx.x);
  const int row_block = flat / nkb;
  const int k_block = flat - row_block * nkb;
  const size_t row_stride = static_cast<size_t>(kp) / 16;
  constexpr int kWarpsPerDigit =
      (INT8DFK_SM120_G2_EXPERIMENT_MASK_PLAN == 2 ||
       INT8DFK_SM120_G2_EXPERIMENT_MASK_PLAN == 4) ? 1 : 2;
  constexpr int kMaskWarps = kDigits * kWarpsPerDigit;
  __shared__ unsigned char warp_nonzero[kMaskWarps];
  const int warp = static_cast<int>(threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int digit = warp / kWarpsPerDigit;
  const int digit_warp = warp - digit * kWarpsPerDigit;
  const uint4* plane = codes +
      (((static_cast<size_t>(digit) * naop + row_block * 64ull) * kp +
        k_block * 64ull) / 16);
  unsigned warp_has_data = 0;
#if INT8DFK_SM120_G2_EXPERIMENT_MASK_PLAN >= 4
  // Exact early exit: a single nonzero byte proves this digit plane active.
  // Dense planes normally stop after the first 1/8 (or 1/4) of the tile;
  // an all-zero plane still visits every vector before returning false.
  for (int index = lane + digit_warp * 32; index < 64 * 4;
       index += 32 * kWarpsPerDigit) {
    const int row = index / 4;
    const int column = index - row * 4;
    const uint4 value = plane[static_cast<size_t>(row) * row_stride + column];
    const unsigned any = value.x | value.y | value.z | value.w;
    if (__any_sync(0xffffffffu, any != 0)) {
      warp_has_data = 1;
      break;
    }
  }
#else
  unsigned any = 0;
  for (int index = lane + digit_warp * 32; index < 64 * 4;
       index += 32 * kWarpsPerDigit) {
    const int row = index / 4;
    const int column = index - row * 4;
    const uint4 value = plane[static_cast<size_t>(row) * row_stride + column];
    any |= value.x | value.y | value.z | value.w;
  }
  warp_has_data = __any_sync(0xffffffffu, any != 0);
#endif
  if (lane == 0) {
    warp_nonzero[warp] = static_cast<unsigned char>(warp_has_data);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned bits = 0;
    CUTE_UNROLL
    for (int candidate_digit = 0; candidate_digit < kDigits;
         ++candidate_digit) {
      unsigned digit_has_data = 0;
      CUTE_UNROLL
      for (int candidate_warp = 0; candidate_warp < kWarpsPerDigit;
           ++candidate_warp) {
        digit_has_data |= warp_nonzero[
            candidate_digit * kWarpsPerDigit + candidate_warp];
      }
      bits |= (digit_has_data != 0) << candidate_digit;
    }
    mask[static_cast<size_t>(row_block) * nkb + k_block] =
        static_cast<unsigned char>(bits);
  }
}
#else
__global__ void g2_sm120_mask_device(const uint4* __restrict__ codes,
                                     unsigned char* __restrict__ mask,
                                     int naop, int kp, int nkb) {
  const int flat = static_cast<int>(blockIdx.x);
  const int row_block = flat / nkb;
  const int k_block = flat - row_block * nkb;
  const size_t row_stride = static_cast<size_t>(kp) / 16;
  unsigned bits = 0;
  CUTE_UNROLL
  for (int digit = 0; digit < kDigits; ++digit) {
    const uint4* plane = codes +
        (((static_cast<size_t>(digit) * naop + row_block * 64ull) * kp +
          k_block * 64ull) / 16);
    unsigned any = 0;
    for (int index = threadIdx.x; index < 64 * 4; index += blockDim.x) {
      const int row = index / 4;
      const int column = index - row * 4;
      const uint4 value = plane[static_cast<size_t>(row) * row_stride + column];
      any |= value.x | value.y | value.z | value.w;
    }
    if (__syncthreads_or(any != 0)) bits |= 1u << digit;
  }
  if (threadIdx.x == 0) {
    mask[static_cast<size_t>(row_block) * nkb + k_block] =
        static_cast<unsigned char>(bits);
  }
}
#endif


// (n_tiles of them, a few waves of resident CTAs) share their operand tiles through the L2 cache.  A slice touches
//   row tiles x kTileM x kTileK bytes x kDigits planes x K blocks per CTA,
// which grows with the occupied-column width.  Once that outgrows L2, every wave re-reads the code planes from DRAM
// (g4p_gly60 with 905 columns in one pass: G2 +11.1 %).  The entry therefore launches the kernel once per K window so
// that a slice stays within INT8DFK_G2_SLICE_MIB (r55: unset = 256 MiB; 0 = one launch, bit-identical to r54).  The workspace slots
// (split_k), the reduction and the per-CTA arithmetic do not change; windows after the first add to the slots.
static int r56_windows_wanted(int row_tiles, int kb_per_cta) {
#if INT8DFK_R48_ACC
  static const long long budget = [] {
    const char* const text = std::getenv("INT8DFK_G2_SLICE_MIB");
    if (!text || !*text) return 256LL << 20;   // default: slices <= 256 MiB (2 x L2)
    char* end = nullptr;
    const long long value = std::strtoll(text, &end, 10);
    if (*end != '\0' || value < 0 || value > 1048576) {
      std::fprintf(stderr, "INT8DFK_G2_SLICE_MIB=%s is not a number of MiB in [0, 1048576]\n", text);
      std::abort();
    }
    return value << 20;
  }();
  if (budget <= 0) return 1;
  const long long slice = static_cast<long long>(row_tiles) * kTileM * kTileK * kDigits * kb_per_cta;
  const long long wanted = (slice + budget - 1) / budget;
  return wanted < 1 ? 1 : (wanted > kb_per_cta ? kb_per_cta : static_cast<int>(wanted));
#else
  (void)row_tiles; (void)kb_per_cta;
  return 1;   // without the r48 add path a second window would overwrite the first
#endif
}
struct R56Stats {
  long long calls = 0, launches = 0, max_windows = 0;
  ~R56Stats() {
    if (std::getenv("INT8DFK_G2_SLICE_STATS"))
      std::fprintf(stderr, "R56_G2_WINDOWS calls=%lld launches=%lld max_windows=%lld\n", calls, launches, max_windows);
  }
};
static R56Stats r56_stats;

extern "C" __attribute__((visibility("default")))
int INT8DFK_SM120_G2_FUSED64_SYMBOL(
    uint64_t stream_value, const int8_t* codes, const double* base,
    double* output, int nao, int naop, int kp, int split_k,
    int triangle, int tile_map, const uint8_t* nonzero_mask,
    const uint8_t* output_tile_mask, int zero_output) {
  if (!codes || !base || !output || nao <= 0 || naop < nao ||
      (naop % 128) != 0 || kp <= 0 || (kp % kTileK) != 0 ||
      split_k <= 0 || split_k > kp / kTileK ||
      (triangle != 0 && triangle != 1) ||
      (tile_map != 0 && tile_map != 1) ||
      (zero_output != 0 && zero_output != 1)) {
    return -8;
  }
  (void)output_tile_mask;   // SM120 retile makes the SM100 mask geometry stale.
#if INT8DFK_R49_FIX
  // r49: minimally cleared planes hold stale bytes that only the liveness mask hides.
  if (!nonzero_mask && int8dfk_r44::minimal(codes)) {
    std::fprintf(stderr, "R49: G2 without a mask on minimally cleared planes\n");
    return -9;
  }
#endif

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
  if (zero_output) {
    const cudaError_t status = cudaMemsetAsync(
        output, 0, static_cast<size_t>(nao) * nao * sizeof(double), stream);
    if (status != cudaSuccess) {
      return static_cast<int>(status);
    }
  }

  const int n_xt = (nao + kTileM - 1) / kTileM;
  const int n_yt = (nao + kTileN - 1) / kTileN;
  const int n_kblk = kp / kTileK;
  const int kb_per_cta = (n_kblk + split_k - 1) / split_k;
  // r56: K blocks per CTA and per launch.  One window: r56_kb_per_cta == kb_per_cta and the window is the K range.
  const int r56_wanted = r56_windows_wanted(n_xt, kb_per_cta);
  const int r56_kb_per_cta = (kb_per_cta + r56_wanted - 1) / r56_wanted;
  const int r56_window_kblk = r56_kb_per_cta * split_k;
  const int r56_windows = (n_kblk + r56_window_kblk - 1) / r56_window_kblk;
  ++r56_stats.calls;
  r56_stats.launches += r56_windows;
  if (r56_windows > r56_stats.max_windows) r56_stats.max_windows = r56_windows;
  int n_tiles = n_xt * n_yt;
  if (tile_map == 1) {
    n_tiles = 0;
    for (int tx = 0; tx < n_xt; ++tx) {
      const int ty_min = (tx * kTileM) / kTileN;
      if (ty_min < n_yt) {
        n_tiles += n_yt - ty_min;
      }
    }
  }

  const int64_t deterministic_stride = triangle
      ? static_cast<int64_t>(nao) * (nao + 1) / 2
      : static_cast<int64_t>(nao) * nao;
  double* kernel_output = output;
#if defined(INT8DFK_SM120_G2_DETERMINISTIC)
  if (deterministic_stride <= 0 ||
      static_cast<uint64_t>(deterministic_stride) >
          std::numeric_limits<size_t>::max() / sizeof(double) /
              static_cast<uint64_t>(split_k)) {
    return -8;
  }
  const size_t workspace_bytes =
      static_cast<size_t>(deterministic_stride) * split_k * sizeof(double);
#if INT8DFK_R48_ACC
  // r48: the unchanged reduction kernels, launched once per K call (or per call in the old scheme).
  const auto r48_reduce = [](cudaStream_t r48_stream, const double* r48_workspace, const double* r48_base,
                             double* r48_output, int r48_nao, int r48_split, int r48_triangle) -> cudaError_t {
    constexpr int r48_threads = 256;
    const int64_t r48_elements = static_cast<int64_t>(r48_nao) * r48_nao;
    const int64_t r48_wanted = (r48_elements + r48_threads - 1) / r48_threads;
    const int r48_blocks = static_cast<int>(r48_wanted < 65535 ? r48_wanted : 65535);
    const int64_t r48_stride = r48_triangle ? static_cast<int64_t>(r48_nao) * (r48_nao + 1) / 2 : r48_elements;
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_REDUCE_SPLIT16
    if (r48_split == 16) {
      g2_sm120_reduce_workspace_split16<<<r48_blocks, r48_threads, 0, r48_stream>>>(
          r48_workspace, r48_base, r48_output, r48_elements, r48_stride, r48_nao, r48_triangle);
    } else
#endif
    {
      g2_sm120_reduce_workspace<<<r48_blocks, r48_threads, 0, r48_stream>>>(
          r48_workspace, r48_base, r48_output, r48_elements, r48_stride, r48_nao, r48_split, r48_triangle);
    }
    return cudaPeekAtLastError();
  };
  const char* const r48_selftest = std::getenv("R48_SELFTEST");
  if (r48_selftest) int8dfk_r48::announce(codes, 0, 1, 1);   // stand-alone G2 tests: a one-block K call
  int8dfk_r48::Plan r48_plan = int8dfk_r48::plan(
      stream, codes, base, output, nao, split_k, triangle, zero_output, workspace_bytes);
  if (r48_plan.reduce_first) {   // an open run this call cannot join: reduce it now, nothing is lost
    int8dfk_r48::Run* const r48_old = r48_plan.reduce_first;
    const cudaError_t r48_status = r48_reduce(r48_old->stream, r48_old->workspace, r48_old->base,
                                              r48_old->output, r48_old->nao, r48_old->split_k, r48_old->triangle);
    int8dfk_r48::close(r48_old);
    if (r48_status != cudaSuccess) {
      if (r48_plan.run) int8dfk_r48::close(r48_plan.run);
      return static_cast<int>(r48_status);
    }
  }
  cudaError_t status = cudaSuccess;
  if (r48_plan.run) {
    kernel_output = r48_plan.run->workspace;
    if (r48_selftest && r48_selftest[0] == '2' && !r48_plan.accumulate) {   // test of the add path: 0 + v
      status = cudaMemsetAsync(kernel_output, 0, workspace_bytes, stream);
      r48_plan.accumulate = 1;
    }
  } else {
    status = cudaMallocAsync(reinterpret_cast<void**>(&kernel_output), workspace_bytes, stream);
  }
  if (status != cudaSuccess) {
    if (r48_plan.run) int8dfk_r48::close(r48_plan.run);
    return -5;
  }
#define INT8DFK_R48_RELEASE() \
  (r48_plan.run ? static_cast<void>(int8dfk_r48::close(r48_plan.run)) \
                : static_cast<void>(cudaFreeAsync(kernel_output, stream)))
#else
  cudaError_t status = cudaMallocAsync(
      reinterpret_cast<void**>(&kernel_output), workspace_bytes, stream);
  if (status != cudaSuccess) {
    return -5;
  }
#define INT8DFK_R48_RELEASE() static_cast<void>(cudaFreeAsync(kernel_output, stream))
#endif
#endif

  const dim3 grid(static_cast<unsigned>(n_tiles),
                  static_cast<unsigned>(split_k));
#if INT8DFK_SM120_OPT_VARIANT == 22 || \
    INT8DFK_SM120_OPT_VARIANT == 24 || \
    INT8DFK_SM120_OPT_VARIANT == 26 || \
    INT8DFK_SM120_OPT_VARIANT == 29 || \
    INT8DFK_SM120_OPT_VARIANT == 30 || \
    INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 32 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37 || \
    INT8DFK_SM120_OPT_VARIANT == 25
  // The attribute is device-specific but invariant across launches.  Avoid a
  // driver attribute call on every G2 invocation while remaining correct if
  // one host thread switches devices or CUDA contexts on the same device.
  static thread_local int dynamic_shared_device = -1;
  static thread_local CUcontext dynamic_shared_context = nullptr;
  int current_device = -1;
  cudaError_t dynamic_shared_status = cudaGetDevice(&current_device);
  CUcontext current_context = nullptr;
  if (dynamic_shared_status == cudaSuccess &&
      cuCtxGetCurrent(&current_context) != CUDA_SUCCESS) {
    dynamic_shared_status = cudaErrorUnknown;
  }
  if (dynamic_shared_status == cudaSuccess &&
      (dynamic_shared_device != current_device ||
       dynamic_shared_context != current_context)) {
    dynamic_shared_status = cudaFuncSetAttribute(
        g2_sm120_device, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(G2Sm120Shared)));
    if (dynamic_shared_status == cudaSuccess) {
      // cudaFuncSetAttribute initializes the runtime context if the caller had
      // not already made it current.  Cache the post-call identity.
      if (cuCtxGetCurrent(&current_context) != CUDA_SUCCESS ||
          current_context == nullptr) {
        dynamic_shared_status = cudaErrorUnknown;
      }
    }
    if (dynamic_shared_status == cudaSuccess) {
      dynamic_shared_device = current_device;
      dynamic_shared_context = current_context;
    }
  }
  if (dynamic_shared_status != cudaSuccess) {
#if defined(INT8DFK_SM120_G2_DETERMINISTIC)
    INT8DFK_R48_RELEASE();
#endif
    return static_cast<int>(dynamic_shared_status);
  }
  constexpr size_t dynamic_shared_bytes = sizeof(G2Sm120Shared);
#else
  constexpr size_t dynamic_shared_bytes = 0;
#endif
#if INT8DFK_SM120_OPT_VARIANT == 10 || \
    INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37
  CUtensorMap* tma_descriptors = nullptr;
  bool persistent_tma_descriptors = false;
  cudaError_t descriptor_status = prepare_tma_descriptors(
      codes, naop, kp, stream, &tma_descriptors,
      &persistent_tma_descriptors);
  if (descriptor_status != cudaSuccess) {
#if defined(INT8DFK_SM120_G2_DETERMINISTIC)
    INT8DFK_R48_RELEASE();
#endif
    return static_cast<int>(descriptor_status);
  }
#endif
  for (int r56_w = 0; r56_w < r56_windows; ++r56_w) {
  const int r56_origin = r56_w * r56_window_kblk;
  const int r56_limit = r56_origin + r56_window_kblk < n_kblk ? r56_origin + r56_window_kblk : n_kblk;
  g2_sm120_device<<<grid, kThreads, dynamic_shared_bytes, stream>>>(
      codes, base, kernel_output, nao, naop, kp, n_xt, n_yt,
      r56_kb_per_cta, n_kblk, r56_origin, r56_limit, triangle, tile_map, nonzero_mask,
#if INT8DFK_SM120_OPT_VARIANT == 10 || \
    INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37
      tma_descriptors,
#endif
      deterministic_stride
#if INT8DFK_R48_ACC
      , (r56_w == 0 ? r48_plan.accumulate : 1)
#endif
      );
  }
#if INT8DFK_R48_ACC
  if (r48_plan.run && r48_plan.run->shadow && cudaPeekAtLastError() == cudaSuccess) {
    // R48_VERIFY: the same block in the old scheme (own workspace, reduced now) into the shadow matrix.
    double* r48_block = nullptr;
    if (cudaMallocAsync(reinterpret_cast<void**>(&r48_block), workspace_bytes, stream) == cudaSuccess) {
      for (int r56_w = 0; r56_w < r56_windows; ++r56_w) {
      const int r56_origin = r56_w * r56_window_kblk;
      const int r56_limit = r56_origin + r56_window_kblk < n_kblk ? r56_origin + r56_window_kblk : n_kblk;
      g2_sm120_device<<<grid, kThreads, dynamic_shared_bytes, stream>>>(
          codes, base, r48_block, nao, naop, kp, n_xt, n_yt,
          r56_kb_per_cta, n_kblk, r56_origin, r56_limit, triangle, tile_map, nonzero_mask,
#if INT8DFK_SM120_OPT_VARIANT == 10 || \
        INT8DFK_SM120_OPT_VARIANT == 31 || \
        INT8DFK_SM120_OPT_VARIANT == 33 || \
        INT8DFK_SM120_OPT_VARIANT == 34 || \
        INT8DFK_SM120_OPT_VARIANT == 35 || \
        INT8DFK_SM120_OPT_VARIANT == 36 || \
        INT8DFK_SM120_OPT_VARIANT == 37
          tma_descriptors,
#endif
          deterministic_stride, (r56_w == 0 ? 0 : 1));
      }

      if (cudaPeekAtLastError() == cudaSuccess)
        r48_reduce(stream, r48_block, base, r48_plan.run->shadow, nao, split_k, triangle);
      cudaFreeAsync(r48_block, stream);
    }
  }
#endif
  cudaError_t launch_status = cudaPeekAtLastError();
#if INT8DFK_SM120_OPT_VARIANT == 10 || \
    INT8DFK_SM120_OPT_VARIANT == 31 || \
    INT8DFK_SM120_OPT_VARIANT == 33 || \
    INT8DFK_SM120_OPT_VARIANT == 34 || \
    INT8DFK_SM120_OPT_VARIANT == 35 || \
    INT8DFK_SM120_OPT_VARIANT == 36 || \
    INT8DFK_SM120_OPT_VARIANT == 37
  const cudaError_t descriptor_free_status = persistent_tma_descriptors
      ? cudaSuccess : cudaFreeAsync(tma_descriptors, stream);
  if (launch_status != cudaSuccess) {
#if defined(INT8DFK_SM120_G2_DETERMINISTIC)
    INT8DFK_R48_RELEASE();
#endif
    return static_cast<int>(launch_status);
  }
  if (descriptor_free_status != cudaSuccess) {
#if defined(INT8DFK_SM120_G2_DETERMINISTIC)
    INT8DFK_R48_RELEASE();
#endif
    return static_cast<int>(descriptor_free_status);
  }
#endif
  if (launch_status != cudaSuccess) {
#if defined(INT8DFK_SM120_G2_DETERMINISTIC)
    INT8DFK_R48_RELEASE();
#endif
    return static_cast<int>(launch_status);
  }

#if defined(INT8DFK_SM120_G2_DETERMINISTIC) && INT8DFK_R48_ACC
  if (r48_plan.run) {
    int8dfk_r48::Run* const r48_run = r48_plan.run;
    if (!r48_plan.flush) return 0;   // the contribution stays in the workspace until the range is complete
    double* r48_total = nullptr;     // R48_VERIFY: what this run adds to the output
    const size_t r48_matrix = static_cast<size_t>(nao) * nao;
    if (r48_run->shadow) {
      cudaError_t r48_status = cudaMalloc(&r48_total, r48_matrix * sizeof(double));
      if (r48_status == cudaSuccess) r48_status = cudaMemsetAsync(r48_total, 0, r48_matrix * sizeof(double), stream);
      if (r48_status == cudaSuccess)
        r48_status = r48_reduce(stream, r48_run->workspace, base, r48_total, nao, split_k, triangle);
      if (r48_status != cudaSuccess) {
        if (r48_total) { cudaStreamSynchronize(stream); cudaFree(r48_total); }
        int8dfk_r48::close(r48_run);
        return -9;
      }
    }
    cudaError_t r48_status = r48_reduce(stream, r48_run->workspace, base, output, nao, split_k, triangle);
    if (r48_status == cudaSuccess && r48_total) {
      std::vector<double> r48_new(r48_matrix), r48_ref(r48_matrix);
      r48_status = cudaStreamSynchronize(stream);
      if (r48_status == cudaSuccess)
        r48_status = cudaMemcpy(r48_new.data(), r48_total, r48_matrix * sizeof(double), cudaMemcpyDeviceToHost);
      if (r48_status == cudaSuccess)
        r48_status = cudaMemcpy(r48_ref.data(), r48_run->shadow, r48_matrix * sizeof(double), cudaMemcpyDeviceToHost);
      if (r48_status == cudaSuccess) {
        long double r48_diff = 0, r48_norm = 0;
        double r48_max = 0;
        size_t r48_same = 0;
        for (size_t index = 0; index < r48_matrix; ++index) {
          const double d = r48_new[index] - r48_ref[index];
          r48_diff += static_cast<long double>(d) * d;
          r48_norm += static_cast<long double>(r48_ref[index]) * r48_ref[index];
          if (std::fabs(d) > r48_max) r48_max = std::fabs(d);
          r48_same += r48_new[index] == r48_ref[index];
        }
        const double r48_rel = r48_norm > 0 ? static_cast<double>(std::sqrt(r48_diff / r48_norm))
                                            : (r48_diff > 0 ? 1.0 : 0.0);
        int8dfk_r48::verified(r48_rel);
        std::fprintf(stderr, "R48_VERIFY nao=%d blocks=%d split=%d rel_fro=%.3e max_abs=%.3e fro=%.6e "
                     "identical=%zu/%zu\n", nao, r48_run->blocks, split_k, r48_rel, r48_max,
                     static_cast<double>(std::sqrt(r48_norm)), r48_same, r48_matrix);
        if (!(r48_rel <= 1e-13)) r48_status = cudaErrorUnknown;
      }
    }
    if (r48_total) { cudaStreamSynchronize(stream); cudaFree(r48_total); }
    const cudaError_t r48_free = int8dfk_r48::close(r48_run);
    if (r48_status != cudaSuccess) return r48_status == cudaErrorUnknown ? -9 : static_cast<int>(r48_status);
    return static_cast<int>(r48_free);
  }
#endif
#if defined(INT8DFK_SM120_G2_DETERMINISTIC)
  constexpr int reduce_threads = 256;
  const int64_t output_elements = static_cast<int64_t>(nao) * nao;
  const int64_t wanted_blocks =
      (output_elements + reduce_threads - 1) / reduce_threads;
  const int reduce_blocks = static_cast<int>(
      wanted_blocks < 65535 ? wanted_blocks : 65535);
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    INT8DFK_SM120_G2_EXPERIMENT_REDUCE_SPLIT16
  if (split_k == 16) {
    g2_sm120_reduce_workspace_split16<<<
        reduce_blocks, reduce_threads, 0, stream>>>(
        kernel_output, base, output, output_elements, deterministic_stride,
        nao, triangle);
  } else
#endif
  {
    g2_sm120_reduce_workspace<<<reduce_blocks, reduce_threads, 0, stream>>>(
        kernel_output, base, output, output_elements, deterministic_stride,
        nao, split_k, triangle);
  }
  launch_status = cudaPeekAtLastError();
  const cudaError_t free_status = cudaFreeAsync(kernel_output, stream);
  if (launch_status != cudaSuccess) {
    return static_cast<int>(launch_status);
  }
  if (free_status != cudaSuccess) {
    return static_cast<int>(free_status);
  }
#endif
  return 0;
}

#if INT8DFK_R44_LIVE
// r44: one CTA of 64 threads per mask byte.  Thread t ORs the liveness bytes of row 64*row_block + t that fall
// into this 64-column block (4 bytes for 16-column pieces, 16 bytes for 4-column pieces).
__global__ void r44_mask_reduce_device(const unsigned char* __restrict__ detail,
                                       unsigned char* __restrict__ mask, int kp, int nkb, int gran) {
  const int flat = static_cast<int>(blockIdx.x);
  const int row_block = flat / nkb;
  const int k_block = flat - row_block * nkb;
  const size_t stride = static_cast<size_t>(kp / gran);
  const unsigned char* piece = detail +
      (static_cast<size_t>(row_block) * 64 + threadIdx.x) * stride +
      static_cast<size_t>(k_block) * static_cast<size_t>(64 / gran);
  unsigned bits = 0;
  if (gran == 16) {
    bits = *reinterpret_cast<const uint32_t*>(piece);
  } else if (gran == 4) {
    const uint4 value = *reinterpret_cast<const uint4*>(piece);
    bits = value.x | value.y | value.z | value.w;
  } else {
    for (int index = 0; index < 64 / gran; ++index) bits |= static_cast<unsigned>(piece[index]) << (8 * (index & 3));
  }
  bits |= bits >> 16;
  bits |= bits >> 8;
  bits &= 0xffu;
  for (int offset = 16; offset; offset >>= 1) bits |= __shfl_down_sync(0xffffffffu, bits, offset);
  __shared__ unsigned char warp_bits[2];
  if ((threadIdx.x & 31) == 0) warp_bits[threadIdx.x >> 5] = static_cast<unsigned char>(bits);
  __syncthreads();
  if (threadIdx.x == 0) mask[flat] = static_cast<unsigned char>((warp_bits[0] | warp_bits[1]) & 31u);
}
#endif

#ifndef INT8DFK_R49_FIX
#define INT8DFK_R49_FIX 0
#endif
#if INT8DFK_R49_FIX
// r49: one warp per mask byte (8 mask bytes per 256-thread CTA).  Lane t ORs the liveness bytes of rows
// 64*row_block + t and + t + 32 inside this 64-column block.  Only pieces the producer writes are read
// (row < rows, column position < live_end), so the detail array needs no clearing.
__global__ void r49_mask_reduce_device(const unsigned char* __restrict__ detail,
                                       unsigned char* __restrict__ mask, int kp, int nkb, int gran,
                                       int cells, int rows, int live_end) {
  const int flat = static_cast<int>(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
  if (flat >= cells) return;
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int row_block = flat / nkb;
  const int k_block = flat - row_block * nkb;
  int pieces = (live_end - k_block * 64) / gran;
  if (pieces > 64 / gran) pieces = 64 / gran;
  unsigned bits = 0;
  if (pieces > 0) {
    const size_t stride = static_cast<size_t>(kp / gran);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = row_block * 64 + lane + 32 * half;
      if (row < rows) {
        const unsigned char* piece = detail + static_cast<size_t>(row) * stride +
            static_cast<size_t>(k_block) * static_cast<size_t>(64 / gran);
        if (gran == 16) {
          unsigned value = *reinterpret_cast<const uint32_t*>(piece);
          if (pieces < 4) value &= (1u << (8 * pieces)) - 1u;
          bits |= value;
        } else if (gran == 4) {
          const uint4 value = *reinterpret_cast<const uint4*>(piece);
          const unsigned word[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const int have = pieces - 4 * w;
            if (have >= 4) bits |= word[w];
            else if (have > 0) bits |= word[w] & ((1u << (8 * have)) - 1u);
          }
        } else {
          for (int index = 0; index < pieces; ++index) bits |= static_cast<unsigned>(piece[index]);
        }
      }
    }
  }
  bits |= bits >> 16;
  bits |= bits >> 8;
  bits &= 0xffu;
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) bits |= __shfl_down_sync(0xffffffffu, bits, offset);
  if (lane == 0) mask[flat] = static_cast<unsigned char>(bits & 31u);
}
#endif

extern "C" __attribute__((visibility("default")))
int INT8DFK_SM120_G2_MASK_SYMBOL(
    uint64_t stream_value, const int8_t* codes, uint8_t* mask,
    int naop, int kp) {
  if (!codes || !mask || naop <= 0 || (naop % 64) != 0 ||
      kp <= 0 || (kp % 64) != 0) {
    return -8;
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
  const int row_blocks = naop / 64;
  const int k_blocks = kp / 64;
#if INT8DFK_R44_LIVE
  // r44: the boundary producer may have registered per-piece plane liveness for these planes.
  uint8_t* r44_scan = nullptr;            // R44_VERIFY only: the scan result goes here
  uint8_t* const r44_reduced = mask;
  if (int8dfk_r44::Slot* const r44_slot = int8dfk_r44::consume(codes, naop, kp)) {
#if INT8DFK_R49_FIX
    const int r49_cells = row_blocks * k_blocks;
    r49_mask_reduce_device<<<static_cast<unsigned>((r49_cells + 7) / 8), 256, 0, stream>>>(
        r44_slot->detail, mask, kp, k_blocks, r44_slot->gran, r49_cells, r44_slot->rows, r44_slot->live_end);
#else
    r44_mask_reduce_device<<<static_cast<unsigned>(row_blocks * k_blocks), 64, 0, stream>>>(
        r44_slot->detail, mask, kp, k_blocks, r44_slot->gran);
#endif
    const cudaError_t r44_status = cudaPeekAtLastError();
    int8dfk_r44::consumed(stream, r44_slot);
    if (r44_status != cudaSuccess) return static_cast<int>(r44_status);
    const char* const r44_verify = std::getenv("R44_VERIFY");
    if (!r44_verify || r44_verify[0] != '1') return 0;
#if INT8DFK_R49_FIX
    if (int8dfk_r44::minimal(codes)) {
      std::fprintf(stderr, "R49: R44_VERIFY needs R49_FULL_CLEAR=1 (the plane scan would read stale bytes)\n");
      return -9;
    }
#endif
    if (cudaMalloc(&r44_scan, static_cast<size_t>(row_blocks) * k_blocks) != cudaSuccess) return -9;
    mask = r44_scan;                       // the scan below must reproduce the reduction byte for byte
  }
#if INT8DFK_R49_FIX
  else if (int8dfk_r44::minimal(codes)) {
    std::fprintf(stderr, "R49: no liveness for minimally cleared planes (naop %d kp %d); refusing the plane scan\n",
                 naop, kp);
    return -9;
  }
#endif
#endif
#if INT8DFK_SM120_OPT_VARIANT != 31 || \
    INT8DFK_SM120_G2_EXPERIMENT_MASK_PLAN == 0
  const cudaError_t status = cudaMemsetAsync(
      mask, 0, static_cast<size_t>(row_blocks) * k_blocks, stream);
  if (status != cudaSuccess) {
    return static_cast<int>(status);
  }
#endif
  const dim3 grid(static_cast<unsigned>(row_blocks * k_blocks));
  constexpr int mask_threads =
#if INT8DFK_SM120_OPT_VARIANT == 31 && \
    (INT8DFK_SM120_G2_EXPERIMENT_MASK_PLAN == 2 || \
     INT8DFK_SM120_G2_EXPERIMENT_MASK_PLAN == 4)
      5 * 32;
#elif INT8DFK_SM120_OPT_VARIANT == 31 && \
      (INT8DFK_SM120_G2_EXPERIMENT_MASK_PLAN == 3 || \
       INT8DFK_SM120_G2_EXPERIMENT_MASK_PLAN == 5)
      10 * 32;
#else
      128;
#endif
  g2_sm120_mask_device<<<grid, mask_threads, 0, stream>>>(
      reinterpret_cast<const uint4*>(codes), mask, naop, kp, k_blocks);
#if INT8DFK_R44_LIVE
  if (r44_scan) {
    const size_t r44_bytes = static_cast<size_t>(row_blocks) * k_blocks;
    std::vector<uint8_t> r44_a(r44_bytes), r44_b(r44_bytes);
    cudaError_t r44_status = cudaPeekAtLastError();
    if (r44_status == cudaSuccess) r44_status = cudaStreamSynchronize(stream);
    if (r44_status == cudaSuccess) r44_status = cudaMemcpy(r44_a.data(), r44_reduced, r44_bytes, cudaMemcpyDeviceToHost);
    if (r44_status == cudaSuccess) r44_status = cudaMemcpy(r44_b.data(), r44_scan, r44_bytes, cudaMemcpyDeviceToHost);
    cudaFree(r44_scan);
    if (r44_status != cudaSuccess) return static_cast<int>(r44_status);
    size_t r44_different = 0;
    for (size_t index = 0; index < r44_bytes; ++index) r44_different += r44_a[index] != r44_b[index];
    if (r44_different) {
      std::fprintf(stderr, "R44_VERIFY mismatch: %zu of %zu mask bytes (naop %d kp %d)\n", r44_different, r44_bytes, naop, kp);
      return -9;
    }
    static long long r44_checked = 0;
    if (std::getenv("R44_STATS") && (++r44_checked & (r44_checked - 1)) == 0)
      std::fprintf(stderr, "R44_VERIFY identical masks: %lld launches\n", r44_checked);
    return 0;
  }
#endif
  return static_cast<int>(cudaPeekAtLastError());
}

}  // namespace INT8DFK_SM120_G2_NAMESPACE

#if INT8DFK_R48_ACC && INT8DFK_SM120_G2_EXPERIMENT_WARPS == 8
// r54fx: the core's L-block ring path calls the TRIDIR G1 entry with the slot-local auxiliary range, so the note
// that entry leaves says "complete K call" and G2 would reduce after every L-block.  Right after that G1 call the
// core re-announces the global range [l_begin, l_begin + l_valid) of naux for the same plane buffer, so the ring
// path accumulates and reduces exactly like the resident path (one reduction per K call).  Defined once per
// kernel pack (warp8 object); the registry is the one the G1 and G2 entries of this shared object use.
extern "C" __attribute__((visibility("default")))
int int8dfk_r48_set_chunk(int chunk, int nchunks) { return int8dfk_r48::set_chunk(chunk, nchunks); }
extern "C" __attribute__((visibility("default")))
int int8dfk_r48_announce_range(const void* codes, int l_begin, int l_valid, int naux) {
  if (!codes || l_begin < 0 || l_valid <= 0 || naux <= 0 || l_begin + l_valid > naux) return -8;
  int8dfk_r48::announce(codes, l_begin, l_valid, naux);
  return 0;
}
#endif
