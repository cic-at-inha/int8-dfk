// SM120 dense fused64 G1 port.
//
// The public symbol names remain ABI-compatible with the original SM100 pack.
// TCGEN05/TMEM accumulation is replaced by a 64x32x64 shared-memory operand
// tile, warp INT8 mma.sync, register int32 fragments, FP64 diagonal
// recombination, and direct base-256 output quantization.

#include <cuda_runtime.h>
#include "experiment_epilogue.cuh"
#ifndef EXP_R24_CLEAN
#define EXP_R24_CLEAN 0
#endif
#ifndef EXP_R24_REQ
#define EXP_R24_REQ 0
#endif
#ifndef EXP_R24_I2F53
#define EXP_R24_I2F53 0
#endif
#ifndef EXP_R24_HOIST
#define EXP_R24_HOIST 0
#endif
#if EXP_R24_REQ && !EXP_R24_CLEAN
#error "EXP_R24_REQ requires EXP_R24_CLEAN"
#endif
#if EXP_R24_REQ == 2 && !EXP_R24_I2F53
#error "the bit-exact power-of-two path (EXP_R24_REQ=2) requires EXP_R24_I2F53"
#endif
#if EXP_R24_CLEAN && (INT8DFK_SM120_G1_FP64_BOUNDARY || !EXP_SMEM_CALL || !EXP_SMEM_EPI)
#error "r24 epilogue variants are OURS staged-epilogue only"
#endif
#if EXP_R24_CLEAN
#include "r24_requant.cuh"
#include "r25_requant.cuh"
#include "r27_integer_scale.cuh"
#include "r28_integer.cuh"
#include "r29_integer.cuh"
#include "r30_integer.cuh"
#include "r31_integer.cuh"
#include "r33_integer.cuh"
#include "r35_integer.cuh"
#include "r37_integer.cuh"
#include "r40_shift.cuh"
#ifndef EXP_R41_X8
#define EXP_R41_X8 0
#endif
#ifndef EXP_R41_BOUND
#define EXP_R41_BOUND 0
#endif
#if EXP_R41_BOUND && !EXP_R41_X8
#error "r41 timing-only bounds are defined on the x8 epilogue"
#endif
#ifndef EXP_R43_BYTE
#define EXP_R43_BYTE 0
#endif
#if EXP_R43_BYTE && (EXP_R41_X8 != 1 || EXP_R41_BOUND)
#error "r43 byte-aligned requantisation: on the r41 x8 epilogue, no timing-only bound"
#endif
#ifndef EXP_R44_LIVE
#define EXP_R44_LIVE 0
#endif
#ifndef EXP_R49_FIX
#define EXP_R49_FIX 0
#endif
#if EXP_R49_FIX && !EXP_R44_LIVE
#error "r49 fixed-work removal builds on the r44 liveness hand-over"
#endif
#if EXP_R44_LIVE
#include "r44_live.h"
#if defined(EXP_R48_RED) && EXP_R48_RED
#include "r48_reduce.h"
#endif
#define R44_LIVE_ARG , r44_live
#else
#define R44_LIVE_ARG
#endif
#ifndef EXP_R40_SHIFT
#define EXP_R40_SHIFT 0
#endif
#if EXP_R40_SHIFT && (!EXP_R35_LEAN || !EXP_R31_DIRECT || EXP_R36_MODE || EXP_R36_HOIST || EXP_R37_FULL)
#error "r40 shift epilogue: lean direct base without r36/r37 modes"
#endif
#ifndef EXP_R37_FULL
#define EXP_R37_FULL 0
#endif
#if EXP_R37_FULL && (!EXP_R35_LEAN || EXP_R36_MODE)
#error "r37 full-domain path requires the lean epilogue without ablation modes"
#endif
#ifndef EXP_R35_LEAN
#define EXP_R35_LEAN 0
#endif
#ifndef EXP_R35_ROUND
#define EXP_R35_ROUND 1
#endif
#ifndef EXP_R35_EXACT_HIGH
#define EXP_R35_EXACT_HIGH 0
#endif
#ifndef EXP_R35_PHASED
#define EXP_R35_PHASED 0
#endif
#ifndef EXP_R36_MODE
#define EXP_R36_MODE 0
#endif
#ifndef EXP_R36_HOIST
#define EXP_R36_HOIST 0
#endif
#ifndef EXP_R36_COMPACT
#define EXP_R36_COMPACT 0
#endif
#if (EXP_R36_MODE || EXP_R36_HOIST || EXP_R36_COMPACT) && !EXP_R35_LEAN
#error "r36 options require the r35 lean epilogue"
#endif
#if EXP_R36_HOIST && !EXP_R24_HOIST
#error "r36 scale hoist builds on the r24 row-scale hoist"
#endif
#if EXP_R35_LEAN && !EXP_R24_CLEAN
#error "r35 lean epilogue requires the r24 clean staged epilogue"
#endif
#ifndef EXP_R33_QUEUE
#define EXP_R33_QUEUE 0
#endif
#if EXP_R33_QUEUE && (!EXP_R31_DIRECT || !EXP_R28_INLINE)
#error "Queue requires direct inlined epilogue"
#endif
#ifndef EXP_R31_DIRECT
#define EXP_R31_DIRECT 0
#endif
#ifndef EXP_R28_Q
#define EXP_R28_Q 1
#endif
#ifndef EXP_R28_NR
#define EXP_R28_NR 0
#endif
#ifndef EXP_R28_CACHE
#define EXP_R28_CACHE 0
#endif
#ifndef EXP_R28_INLINE
#define EXP_R28_INLINE 0
#endif
#ifndef EXP_R27_MODE
#define EXP_R27_MODE 0
#endif
#ifndef EXP_R25_MODE
#define EXP_R25_MODE 0
#endif
#endif
#include <cuda.h>

#include <cutlass/arch/config.h>
#include <cute/algorithm/cooperative_gemm.hpp>
#include <cute/arch/copy_sm75.hpp>
#if INT8DFK_SM120_G1_OPT_VARIANT == 27
#include <cute/arch/copy_sm100.hpp>
#endif
#include <cute/arch/mma_sm80.hpp>
#include <cute/atom/copy_traits_sm75.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/atom/mma_traits_sm80.hpp>
#include <cute/tensor.hpp>

#include <cstddef>
#include <cstdint>
#include <string>

namespace int8dfk_sm120_g1 {

using namespace cute;

constexpr int kDigits = 5;
constexpr int kMaxDiagonal = 4;
constexpr int kOutputDigits = 5;
#ifndef INT8DFK_SM120_OPT_VARIANT
#ifdef INT8DFK_SM120_G1_OPT_VARIANT
#define INT8DFK_SM120_OPT_VARIANT INT8DFK_SM120_G1_OPT_VARIANT
#else
#define INT8DFK_SM120_OPT_VARIANT 0
#endif
#endif
#ifndef INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT
#if INT8DFK_SM120_OPT_VARIANT == 39
#define INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT 2
#else
#define INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT 0
#endif
#endif
#ifndef INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD
#if INT8DFK_SM120_OPT_VARIANT == 40 || \
    INT8DFK_SM120_OPT_VARIANT == 42
#define INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD 5
#else
#define INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD 0
#endif
#endif
#ifndef INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES
#define INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES 1
#endif
#ifndef INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE
#define INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE 0
#endif
#ifndef INT8DFK_SM120_G1_EXPERIMENT_SMEM_COPY
#define INT8DFK_SM120_G1_EXPERIMENT_SMEM_COPY 0
#endif
#ifndef INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT
#if INT8DFK_SM120_OPT_VARIANT == 42
#define INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT 5
#else
#define INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT 0
#endif
#endif
#ifndef INT8DFK_SM120_G1_EXPERIMENT_EPILOGUE
#define INT8DFK_SM120_G1_EXPERIMENT_EPILOGUE 0
#endif
#ifndef INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64
#if INT8DFK_SM120_OPT_VARIANT == 40 || \
    INT8DFK_SM120_OPT_VARIANT == 42
#define INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 3
#else
#define INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 0
#endif
#endif
#ifndef INT8DFK_SM120_G1_EXPERIMENT_SCALE_CACHE
#if INT8DFK_SM120_OPT_VARIANT == 40 || \
    INT8DFK_SM120_OPT_VARIANT == 42
#define INT8DFK_SM120_G1_EXPERIMENT_SCALE_CACHE 1
#else
#define INT8DFK_SM120_G1_EXPERIMENT_SCALE_CACHE 0
#endif
#endif
#ifndef INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
#if INT8DFK_SM120_OPT_VARIANT == 40 || \
    INT8DFK_SM120_OPT_VARIANT == 42
#define INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE 1
#else
#define INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE 0
#endif
#endif
// V39 preserves the historical M-first eight-warp execution shape.  V40 is
// the accepted four-warp, full-radix INT64 schedule with its FP64 epilogue
// scales cached/fused.  V42 adds the accepted pitch-68 TRIDIR A layout.  Select
// their defaults first, then retain as the single implementation body so
// the historical controls keep their meaning.
#if INT8DFK_SM120_OPT_VARIANT == 39 || \
    INT8DFK_SM120_OPT_VARIANT == 40 || \
    INT8DFK_SM120_OPT_VARIANT == 42
#undef INT8DFK_SM120_OPT_VARIANT
#define INT8DFK_SM120_OPT_VARIANT 15
#endif
#if INT8DFK_SM120_OPT_VARIANT == 15
#if INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT < 0 || \
    INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT > 6
#error "V15/V39/V40/V42 experimental MMA layout must be in [0,6]"
#endif
#if INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD != 0 && \
    INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD != 2 && \
    INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD != 5
#error "V15/V39/V40/V42 radix fold must be 0, 2, or 5"
#endif
#if INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES != 1 && \
    INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES != 2 && \
    INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES != 4 && \
    INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES != 8
#error "V15/V39/V40/V42 radix K-tile group must be 1, 2, 4, or 8"
#endif
#if INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES != 1 && \
    INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD != 5
#error "G1 radix K-tile grouping requires full radix folding"
#endif
#if INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE != 0 && \
    INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE != 2 && \
    INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE != 3 && \
    INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE != 4 && \
    INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE != 5
#error "G1 SMEM swizzle must be 0 (none), 2 (A+B 64B), 3 (A+B 128B), 4 (A-only 64B), or 5 (B-only 64B)"
#endif
#if INT8DFK_SM120_G1_EXPERIMENT_SMEM_COPY < 0 || \
    INT8DFK_SM120_G1_EXPERIMENT_SMEM_COPY > 6
#error "G1 SMEM copy must be 0..6 (default, non-transposed LDSM, or transposed LDSM combinations)"
#endif
#if INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT < 0 || \
    INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT > 7
#error "G1 TRIDIR layout must be 0..7 (row, vector-column/swizzle, or padded-row variants)"
#endif
#if INT8DFK_SM120_G1_EXPERIMENT_EPILOGUE != 0 && \
    INT8DFK_SM120_G1_EXPERIMENT_EPILOGUE != 16 && \
    INT8DFK_SM120_G1_EXPERIMENT_EPILOGUE != 28
#error "G1 epilogue experiment must be 0, 16 (SMEM retile), or 28 (warp pack)"
#endif
#if INT8DFK_SM120_G1_EXPERIMENT_EPILOGUE == 28 && \
    INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT != 0
#error "G1 warp-packed epilogue requires the four-warp layout"
#endif
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 != 0 && \
    INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 != 1 && \
    INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 != 2 && \
    INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 != 3
#error "G1 deferred FP64 experiment must be 0, 1 (two limb), 2 (signed96), or 3 (bounded int64)"
#endif
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 != 0 && \
    (INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD != 5 || \
     INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES != 1 || \
     INT8DFK_SM120_G1_EXPERIMENT_EPILOGUE != 0)
#error "G1 deferred FP64 requires full per-K radix folding and direct epilogue"
#endif
#if INT8DFK_SM120_G1_EXPERIMENT_SCALE_CACHE != 0 && \
    INT8DFK_SM120_G1_EXPERIMENT_SCALE_CACHE != 1
#error "G1 output-scale cache must be 0 or 1"
#endif
#if INT8DFK_SM120_G1_EXPERIMENT_SCALE_CACHE && \
    INT8DFK_SM120_G1_EXPERIMENT_EPILOGUE != 0
#error "G1 output-scale cache requires the direct epilogue"
#endif
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE != 0 && \
    INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE != 1
#error "G1 deferred weight/scale fusion must be 0 or 1"
#endif
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE && \
    (!INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 || \
     !INT8DFK_SM120_G1_EXPERIMENT_SCALE_CACHE)
#error "G1 deferred weight/scale fusion requires deferred FP64 and scale cache"
#endif
#elif INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT != 0
#error "G1 experimental MMA layout is scoped to V15/V39/V40/V42"
#elif INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD != 0
#error "G1 experimental radix fold is scoped to V15/V39/V40/V42"
#elif INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES != 1
#error "G1 experimental radix K-tile grouping is scoped to V15/V39/V40/V42"
#elif INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE != 0
#error "G1 experimental SMEM swizzle is scoped to V15/V39/V40/V42"
#elif INT8DFK_SM120_G1_EXPERIMENT_SMEM_COPY != 0
#error "G1 experimental SMEM copy is scoped to V15/V39/V40/V42"
#elif INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT != 0
#error "G1 experimental TRIDIR layout is scoped to V15/V39/V40/V42"
#elif INT8DFK_SM120_G1_EXPERIMENT_EPILOGUE != 0
#error "G1 experimental epilogue is scoped to V15/V39/V40/V42"
#elif INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 != 0
#error "G1 deferred FP64 is scoped to V15/V39/V40/V42"
#elif INT8DFK_SM120_G1_EXPERIMENT_SCALE_CACHE != 0
#error "G1 output-scale cache is scoped to V15/V39/V40/V42"
#elif INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE != 0
#error "G1 deferred weight/scale fusion is scoped to V15/V39/V40/V42"
#endif
#ifndef INT8DFK_SM120_ARCH_NAME
#define INT8DFK_SM120_ARCH_NAME "sm_120"
#endif
#define INT8DFK_SM120_STRINGIFY_IMPL(value) #value
#define INT8DFK_SM120_STRINGIFY(value) INT8DFK_SM120_STRINGIFY_IMPL(value)
// Non-fusion FP64-boundary build: G1 stores the FP64 value its epilogue would
// round, and a separate kernel (g1_fp64_boundary_sm120.cuh) produces the INT8
// G2 input.  The default 0 leaves the OURS kernels and entries unchanged.
#ifndef INT8DFK_SM120_G1_FP64_BOUNDARY
#define INT8DFK_SM120_G1_FP64_BOUNDARY 0
#endif
#if INT8DFK_SM120_G1_FP64_BOUNDARY && \
    !(INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_EPILOGUE == 0)
#error "G1 FP64 boundary supports only the V15-family direct epilogue"
#endif
#if INT8DFK_SM120_OPT_VARIANT == 10 || \
    INT8DFK_SM120_OPT_VARIANT == 12 || \
    INT8DFK_SM120_OPT_VARIANT == 13 || \
    INT8DFK_SM120_OPT_VARIANT == 15 || \
    INT8DFK_SM120_OPT_VARIANT == 16 || \
    INT8DFK_SM120_OPT_VARIANT == 27 || \
    INT8DFK_SM120_OPT_VARIANT == 28 || \
    INT8DFK_SM120_OPT_VARIANT == 19 || \
    INT8DFK_SM120_OPT_VARIANT == 23
#define INT8DFK_SM120_G1_DENSE_TMA 1
#else
#define INT8DFK_SM120_G1_DENSE_TMA 0
#endif
#if defined(__CUDA_ARCH__) && INT8DFK_SM120_OPT_VARIANT == 27 && \
    !defined(CUTE_ARCH_LOAD256_SM100A_ENABLED)
#error "G1 V27 requires the SM120A/F 256-bit global-load feature set"
#endif
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    (INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 1 || \
     INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 2 || \
     INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 4)
constexpr int kTileM = 64;
constexpr int kThreads = 256;
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      (INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 3 || \
       INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 6)
constexpr int kTileM =
    INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 6 ? 128 : 64;
constexpr int kThreads = 512;
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 5
constexpr int kTileM = 128;
constexpr int kThreads = 256;
#elif INT8DFK_SM120_OPT_VARIANT == 4
constexpr int kTileM = 32;
constexpr int kThreads = 64;
#elif INT8DFK_SM120_OPT_VARIANT == 19
constexpr int kTileM = 64;
constexpr int kThreads = 256;
#elif INT8DFK_SM120_OPT_VARIANT == 23
constexpr int kTileM = 128;
constexpr int kThreads = 512;
#else
constexpr int kTileM = 64;
constexpr int kThreads = 128;
#endif
#if (INT8DFK_SM120_OPT_VARIANT == 15 && \
     (INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 4 || \
      INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 6)) || \
    INT8DFK_SM120_OPT_VARIANT == 19 || \
    INT8DFK_SM120_OPT_VARIANT == 23
constexpr int kTileN = 64;
#else
constexpr int kTileN = 32;
#endif
#if INT8DFK_SM120_OPT_VARIANT == 9
constexpr int kTileK = 32;
#else
constexpr int kTileK = 64;
#endif
// A K64 tile's complete five-diagonal radix polynomial is strictly below
// 2^53.  At most 1024 such tiles therefore fit in signed INT64, including the
// worst signed-INT8 dot-product endpoint.
constexpr int kBoundedInt64MaxK = 65536;

#if INT8DFK_SM120_OPT_VARIANT == 4
using PlainSmemALayout = Layout<Shape<_32, _64>, Stride<_64, _1>>;
#elif INT8DFK_SM120_OPT_VARIANT == 9
using PlainSmemALayout = Layout<Shape<_64, _32>, Stride<_32, _1>>;
#elif INT8DFK_SM120_OPT_VARIANT == 23 || \
      (INT8DFK_SM120_OPT_VARIANT == 15 && \
       (INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 5 || \
        INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 6))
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
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE == 2
using SmemALayout = decltype(composition(Swizzle<2, 4, 3>{}, PlainSmemALayout{}));
using SmemBLayout = decltype(composition(Swizzle<2, 4, 3>{}, PlainSmemBLayout{}));
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE == 3
using SmemALayout = decltype(composition(Swizzle<3, 4, 3>{}, PlainSmemALayout{}));
using SmemBLayout = decltype(composition(Swizzle<3, 4, 3>{}, PlainSmemBLayout{}));
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE == 4
using SmemALayout = decltype(composition(Swizzle<2, 4, 3>{}, PlainSmemALayout{}));
using SmemBLayout = PlainSmemBLayout;
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE == 5
using SmemALayout = PlainSmemALayout;
using SmemBLayout = decltype(composition(Swizzle<2, 4, 3>{}, PlainSmemBLayout{}));
#elif INT8DFK_SM120_OPT_VARIANT == 1 || \
    INT8DFK_SM120_OPT_VARIANT == 2 || \
    INT8DFK_SM120_OPT_VARIANT == 3 || \
    INT8DFK_SM120_OPT_VARIANT == 4 || \
    INT8DFK_SM120_OPT_VARIANT == 6 || \
    INT8DFK_SM120_OPT_VARIANT == 7 || \
    INT8DFK_SM120_OPT_VARIANT == 8 || \
    INT8DFK_SM120_OPT_VARIANT == 17
// The swizzle is part of the tensor layout, not merely a load-store permutation:
// both the producer stores and cooperative_gemm consume these exact maps.
using SmemALayout = decltype(composition(Swizzle<2, 4, 3>{}, PlainSmemALayout{}));
using SmemBLayout = decltype(composition(Swizzle<2, 4, 3>{}, PlainSmemBLayout{}));
#else
using SmemALayout = PlainSmemALayout;
using SmemBLayout = PlainSmemBLayout;
#endif

// TRIDIR's A source is contiguous in the logical M/l dimension.  Keeping that
// dimension contiguous in shared memory lets the producer preserve each
// 16-byte global vector as one aligned shared store instead of transposing it
// into sixteen conflict-heavy STS.U8 operations.  Dense/TMA staging retains
// the established row-major layouts above.  Mode 2 applies the same idea to
// direct-B experiments; production's indirect B remains best represented by
// the row-major layout in mode 1.  Modes 3/4 retain the same vector-preserving
// A map and xor only address bits above the 16-byte store granule, mirroring
// the SM100 gather layout without importing its tcgen05-specific atom.  Modes
// 5--7 instead retain row-major K and add one 32-bit bank to the A pitch, B
// pitch, or both.  Pitch 68 walks all 32 banks rather than repeating pitch
// 64's half-bank pattern, while its payload still permits three resident CTAs.
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    (INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT == 5 || \
     INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT == 7)
constexpr int kTridirAPitch = kTileK + 4;
#else
constexpr int kTridirAPitch = kTileK;
#endif
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    (INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT == 6 || \
     INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT == 7)
constexpr int kTridirBPitch = kTileK + 4;
#else
constexpr int kTridirBPitch = kTileK;
#endif
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT >= 1 && \
    INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT <= 4
using PlainTridirColSmemALayout =
    Layout<Shape<Int<kTileM>, Int<kTileK>>, Stride<_1, Int<kTileM>>>;
#if INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT == 3
using TridirSmemALayout = decltype(
    composition(Swizzle<2, 4, 3>{}, PlainTridirColSmemALayout{}));
#elif INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT == 4
using TridirSmemALayout = decltype(
    composition(Swizzle<3, 4, 3>{}, PlainTridirColSmemALayout{}));
#else
using TridirSmemALayout = PlainTridirColSmemALayout;
#endif
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      (INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT == 5 || \
       INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT == 7)
using TridirSmemALayout =
    Layout<Shape<Int<kTileM>, Int<kTileK>>,
           Stride<Int<kTridirAPitch>, _1>>;
#else
using TridirSmemALayout = SmemALayout;
#endif
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT == 2
using TridirSmemBLayout =
    Layout<Shape<Int<kTileN>, Int<kTileK>>, Stride<_1, Int<kTileN>>>;
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      (INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT == 6 || \
       INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT == 7)
using TridirSmemBLayout =
    Layout<Shape<Int<kTileN>, Int<kTileK>>,
           Stride<Int<kTridirBPitch>, _1>>;
#else
using TridirSmemBLayout = SmemBLayout;
#endif
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 1
// Eight warps span N first; CUTE repeats the M32 permutation over M64.
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_2, _4, _1>, Stride<_1, _2, _0>>,
    Tile<_32, _32, _32>>;
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 2
// Eight warps span M first; CUTE repeats the N16 permutation over N32.
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_4, _2, _1>, Stride<_1, _4, _0>>,
    Tile<_64, _16, _32>>;
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 3
// One warp owns each 16x8 spatial atom of the M64/N32 tile.
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_4, _4, _1>, Stride<_1, _4, _0>>,
    Tile<_64, _32, _32>>;
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 4
// M64/N64: reuse each gathered operand tile across twice as many outputs.
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_2, _4, _1>, Stride<_1, _2, _0>>,
    Tile<_32, _32, _32>>;
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 5
// M128/N32: reuse each B tile across twice as many flattened (mu,l) rows.
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_4, _2, _1>, Stride<_1, _4, _0>>,
    Tile<_64, _16, _32>>;
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 6
// M128/N64 keeps the per-thread output ownership of the four-warp anchor.
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_4, _4, _1>, Stride<_1, _4, _0>>,
    Tile<_64, _32, _32>>;
#elif INT8DFK_SM120_OPT_VARIANT == 4
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_1, _2, _1>, Stride<_1, _1, _0>>,
    Tile<_32, _32, _32>>;
#elif INT8DFK_SM120_OPT_VARIANT == 19
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_2, _4, _1>, Stride<_1, _2, _0>>,
    Tile<_32, _32, _32>>;
#elif INT8DFK_SM120_OPT_VARIANT == 23
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_4, _4, _1>, Stride<_1, _4, _0>>,
    // Four atoms in M span 64 rows.  The permutation tile must not be
    // narrower than that natural atom layout; M32 makes cooperative_gemm's
    // shared-to-register copy partition inconsistent.
    Tile<_64, _32, _32>>;
#else
using Sm120TiledMma = TiledMMA<
    MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
    Layout<Shape<_2, _2, _1>, Stride<_1, _2, _0>>,
    Tile<_32, _32, _32>>;
#endif

#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE == 3
constexpr int kOperandSmemAlignment = 1024;
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      (INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE == 2 || \
       INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE == 4 || \
       INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE == 5)
constexpr int kOperandSmemAlignment = 512;
#else
constexpr int kOperandSmemAlignment = 128;
#endif

#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT == 4
constexpr int kTridirOperandSmemAlignment = 1024;
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT == 3
constexpr int kTridirOperandSmemAlignment = 512;
#else
constexpr int kTridirOperandSmemAlignment = kOperandSmemAlignment;
#endif

#if INT8DFK_SM120_OPT_VARIANT == 23 || \
    (INT8DFK_SM120_OPT_VARIANT == 15 && \
     (INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 5 || \
      INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 6))
#define INT8DFK_SM120_G1_DYNAMIC_SHARED 1
#else
#define INT8DFK_SM120_G1_DYNAMIC_SHARED 0
#endif

constexpr size_t kG1FullOperandBytes =
    static_cast<size_t>(kDigits) * (kTileM + kTileN) * kTileK;

struct alignas(kOperandSmemAlignment) G1Sm120Shared {
#if INT8DFK_SM120_OPT_VARIANT == 8
  // is the asymmetric complement to V3: one A digit is streamed outside
  // five resident B digits, for 14,336 bytes at 64x32x64.
  alignas(kOperandSmemAlignment) int8_t a[kTileM * kTileK];
  alignas(kOperandSmemAlignment) int8_t b[kDigits][kTileN * kTileK];
#else
  alignas(kOperandSmemAlignment) int8_t a[kDigits][kTileM * kTileK];
#if INT8DFK_SM120_OPT_VARIANT == 3
  // Five A planes are reused across all B digits.  One B plane keeps this at
  // 22,528 bytes for 64x32x64, safely under the 25,600-byte 4-CTA threshold.
  alignas(kOperandSmemAlignment) int8_t b[kTileN * kTileK];
#else
  alignas(kOperandSmemAlignment) int8_t b[kDigits][kTileN * kTileK];
#endif
#endif
#if INT8DFK_SM120_G1_DENSE_TMA
  alignas(8) uint64_t tma_barrier;
#endif
};

static_assert(sizeof(G1Sm120Shared) <=
                  kG1FullOperandBytes + kOperandSmemAlignment,
              "SM120 G1 operand staging unexpectedly grew");

#ifndef EXP_BTMA
#define EXP_BTMA 0
#endif
#ifndef EXP_R20_AMN
#define EXP_R20_AMN 0
#endif
#ifndef EXP_R20_AASYNC
#define EXP_R20_AASYNC 0
#endif
#ifndef EXP_R20_ASWIZZLE
#define EXP_R20_ASWIZZLE 1
#endif
#if EXP_R20_AMN && !(EXP_LDSM && EXP_LDSM_SCHED == 3 && EXP_LDSM_PREFETCH == 0)
#error "R20 MN-major A requires SCHED=3 without register prefetch"
#endif
// The epilogue parks 20,992 bytes in retired A storage. Keep 's padded
// allocation (and occupancy) identical; MN-major data use 4096 B per plane.
constexpr int kR20APlaneBytes = kTileM * kTridirAPitch;
#ifndef EXP_R21_KA
#define EXP_R21_KA 0
#endif
#if EXP_R21_KA && !(EXP_BTMA && EXP_LDSM && EXP_LDSM_SCHED == 3 && EXP_LDSM_PREFETCH == 0)
#error "R21 A_ell TMA requires the BTMA SCHED=3 mainloop without register prefetch"
#endif
#if EXP_R21_KA && EXP_R20_AMN
#error "R21 A_ell replaces the R20 MN-major gather; do not combine them"
#endif
#if INT8DFK_SM120_G1_DENSE_TMA
// only changes dense regular-box staging. Keep TRIDIR's fully resident
// V5-equivalent source layout free of the mbarrier allocation and its resource
// side effect; indirect maps cannot be represented by a regular tensor box.
struct alignas(kTridirOperandSmemAlignment) G1Sm120TridirShared {
  alignas(kTridirOperandSmemAlignment)
      int8_t a[kDigits][kR20APlaneBytes];
  alignas(kTridirOperandSmemAlignment)
      int8_t b[kDigits][kTileN * kTridirBPitch];
};
constexpr size_t kG1TridirOperandBytes =
    static_cast<size_t>(kDigits) *
    (kR20APlaneBytes + kTileN * kTridirBPitch);
static_assert(sizeof(G1Sm120TridirShared) == kG1TridirOperandBytes,
              "TRIDIR staging must match its pitched operand payload");
#endif

CUTE_DEVICE int smem_a_offset(int row, int column) {
  return static_cast<int>(SmemALayout{}(make_coord(row, column)));
}

CUTE_DEVICE int smem_b_offset(int row, int column) {
  return static_cast<int>(SmemBLayout{}(make_coord(row, column)));
}

CUTE_DEVICE int tridir_smem_a_offset(int row, int column) {
  return static_cast<int>(
      TridirSmemALayout{}(make_coord(row, column)));
}

CUTE_DEVICE int tridir_smem_b_offset(int row, int column) {
  return static_cast<int>(
      TridirSmemBLayout{}(make_coord(row, column)));
}

template <class TiledMma, class TensorA, class TensorB, class TensorC>
CUTE_DEVICE void sm120_operand_gemm(
    uint32_t thread_idx, const TiledMma& tiled_mma,
    const TensorA& shared_a, const TensorB& shared_b, TensorC& accumulator) {
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_SMEM_COPY == 1
  cooperative_gemm(thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   SM75_U32x4_LDSM_N{}, DefaultCopy{});
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_SMEM_COPY == 2
  cooperative_gemm(thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   DefaultCopy{}, SM75_U32x2_LDSM_N{});
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_SMEM_COPY == 3
  cooperative_gemm(thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   SM75_U32x4_LDSM_N{}, SM75_U32x2_LDSM_N{});
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_SMEM_COPY == 4
  cooperative_gemm(thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   SM75_U16x8_LDSM_T{}, DefaultCopy{});
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_SMEM_COPY == 5
  cooperative_gemm(thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   DefaultCopy{}, SM75_U16x4_LDSM_T{});
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_SMEM_COPY == 6
  cooperative_gemm(thread_idx, tiled_mma, shared_a, shared_b, accumulator,
                   cute::identity{}, cute::identity{},
                   SM75_U16x8_LDSM_T{}, SM75_U16x4_LDSM_T{});
#else
  cooperative_gemm(thread_idx, tiled_mma, shared_a, shared_b, accumulator);
#endif
}

CUTE_DEVICE void add_signed64_to_signed96(
    int64_t addend, int64_t& low, int32_t& high) {
  const int64_t previous = low;
  const uint64_t sum_bits = static_cast<uint64_t>(previous) +
                            static_cast<uint64_t>(addend);
  const int64_t updated = static_cast<int64_t>(sum_bits);
  if (((previous ^ addend) >= 0) && ((previous ^ updated) < 0)) {
    high += previous < 0 ? -1 : 1;
  }
  low = updated;
}

#if INT8DFK_SM120_OPT_VARIANT == 27
CUTE_DEVICE void load_32_no_allocate(const int8_t* source,
                                     uint32_t (&words)[8]) {
  const auto& source_word =
      *reinterpret_cast<const cute::uint256_t*>(source);
  cute::SM100_LOAD_256bit_CACHE_NOALLOCATION::copy(
      source_word, words[0], words[1], words[2], words[3],
      words[4], words[5], words[6], words[7]);
}
#endif

#if INT8DFK_SM120_OPT_VARIANT == 2 || INT8DFK_SM120_OPT_VARIANT == 7
CUTE_DEVICE void cp_async_16(int8_t* destination, const int8_t* source) {
  const unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(destination));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::
               "r"(shared), "l"(source));
}

CUTE_DEVICE void cp_async_commit_and_wait() {
  asm volatile("cp.async.commit_group;");
  asm volatile("cp.async.wait_group 0;");
}
#endif

#if INT8DFK_SM120_G1_DENSE_TMA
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
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];" ::
      "r"(destination_address), "l"(descriptor_address), "r"(barrier_address),
      "r"(x), "r"(y) : "memory");
}

CUTE_DEVICE void tma_barrier_wait(uint64_t* barrier, uint32_t phase) {
  const uint32_t address = tma_shared_address(barrier);
  asm volatile(
      "{\n\t.reg .pred p;\n\ttma_wait:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra tma_wait;\n\t}\n" :: "r"(address), "r"(phase) : "memory");
}

struct alignas(128) G1TmaDescriptors {
  CUtensorMap maps[2 * kDigits];
};

// cudaMemcpyAsync may outlive ordinary host storage.  This tiny per-thread
// pinned buffer is reused only after its H2D completion event; it does not
// cache a descriptor across calls or retain any user pointer/shape state.
struct G1TmaHostStaging {
  G1TmaDescriptors* descriptors = nullptr;
  cudaEvent_t upload_complete = nullptr;
  bool upload_in_flight = false;
};
thread_local G1TmaHostStaging g1_tma_host_staging;

cudaError_t acquire_tma_host_staging(G1TmaDescriptors** descriptors,
                                     cudaEvent_t* upload_complete) {
  if (g1_tma_host_staging.descriptors == nullptr) {
    cudaError_t status = cudaMallocHost(
        reinterpret_cast<void**>(&g1_tma_host_staging.descriptors),
        sizeof(G1TmaDescriptors));
    if (status != cudaSuccess) return status;
  }
  if (g1_tma_host_staging.upload_complete == nullptr) {
    cudaError_t status = cudaEventCreateWithFlags(
        &g1_tma_host_staging.upload_complete, cudaEventDisableTiming);
    if (status != cudaSuccess) return status;
  }
  if (g1_tma_host_staging.upload_in_flight) {
    cudaError_t status = cudaEventSynchronize(g1_tma_host_staging.upload_complete);
    if (status != cudaSuccess) return status;
  }
  *descriptors = g1_tma_host_staging.descriptors;
  *upload_complete = g1_tma_host_staging.upload_complete;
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

cudaError_t prepare_dense_tma_descriptors(
    const int8_t* a_codes, const int8_t* b_codes, int n_i_pad, int njp, int kp,
    cudaStream_t stream, CUtensorMap** device_maps) {
  G1TmaDescriptors* host = nullptr;
  cudaEvent_t upload_complete = nullptr;
  cudaError_t status = acquire_tma_host_staging(&host, &upload_complete);
  if (status != cudaSuccess) return status;
  constexpr CUtensorMapSwizzle a_smem_swizzle =
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    (INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE == 2 || \
     INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE == 4)
      CU_TENSOR_MAP_SWIZZLE_64B;
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE == 3
      CU_TENSOR_MAP_SWIZZLE_128B;
#else
      CU_TENSOR_MAP_SWIZZLE_NONE;
#endif
  constexpr CUtensorMapSwizzle b_smem_swizzle =
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    (INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE == 2 || \
     INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE == 5)
      CU_TENSOR_MAP_SWIZZLE_64B;
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_SMEM_SWIZZLE == 3
      CU_TENSOR_MAP_SWIZZLE_128B;
#else
      CU_TENSOR_MAP_SWIZZLE_NONE;
#endif
  for (int digit = 0; digit < kDigits; ++digit) {
    status = encode_tma_map(
        &host->maps[digit], a_codes + static_cast<int64_t>(digit) * n_i_pad * kp,
        n_i_pad, kp, kTileM, a_smem_swizzle);
    if (status != cudaSuccess) return status;
    status = encode_tma_map(
        &host->maps[kDigits + digit],
        b_codes + static_cast<int64_t>(digit) * njp * kp, njp, kp, kTileN,
        b_smem_swizzle);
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
  g1_tma_host_staging.upload_in_flight = true;
  return status;
}
#endif

__global__ __launch_bounds__(kThreads)
void g1_sm120_dense_device(
    const int8_t* __restrict__ a_codes,
    const int8_t* __restrict__ b_codes,
    const double* __restrict__ a_scales,
    const double* __restrict__ b_scales,
    const double* __restrict__ weights,
    int8_t* __restrict__ output_codes,
    const double* __restrict__ output_base,
#if INT8DFK_SM120_G1_DENSE_TMA
    const CUtensorMap* __restrict__ tma_descriptors,
#endif
    int n_i_pad, int n_i_real, int njp, int kp,
    int naop, int nocc, int output_kp) {
#if INT8DFK_SM120_G1_DYNAMIC_SHARED
  // The M128 full-residency experiment needs slightly more than CUDA's 48-KiB
  // static shared-memory limit.  Keep this variant opt-in/dynamic so the
  // production variants retain their ordinary static allocation.
  extern __shared__ __align__(1024) unsigned char dynamic_storage[];
  G1Sm120Shared& storage =
      *reinterpret_cast<G1Sm120Shared*>(dynamic_storage);
#else
  __shared__ G1Sm120Shared storage;
#endif

  const int n_m_tiles = n_i_pad / kTileM;
  const int tile_id = static_cast<int>(blockIdx.x);
  const int m_tile = tile_id % n_m_tiles;
  const int n_tile = tile_id / n_m_tiles;
  const int row0 = m_tile * kTileM;
  const int column0 = n_tile * kTileN;

  const Sm120TiledMma tiled_mma{};
  auto thread_mma = tiled_mma.get_thread_slice(threadIdx.x);
  auto identity_c = make_identity_tensor(make_shape(Int<kTileM>{},
                                                    Int<kTileN>{}));
  auto thread_coordinates = thread_mma.partition_C(identity_c);
  auto int_accumulator = thread_mma.make_fragment_C(thread_coordinates);
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD == 2
  auto int_accumulator_secondary =
      thread_mma.make_fragment_C(thread_coordinates);
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD == 5
  auto radix_accumulator = make_fragment_like<int64_t>(int_accumulator);
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 1
  auto radix_accumulator_secondary =
      make_fragment_like<int64_t>(int_accumulator);
#elif INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 2
  auto radix_carry_accumulator =
      make_fragment_like<int32_t>(int_accumulator);
#endif
#endif
#if !(INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64)
  auto double_accumulator = make_fragment_like<double>(int_accumulator);
  clear(double_accumulator);
#endif
#if INT8DFK_SM120_OPT_VARIANT == 13
  // A signed INT8 K=64 dot is at most 1,032,256.  Even the five-pair
  // diagonal remains below 166 million over 32 K tiles, safely inside INT32.
  constexpr int kIntegerAccumulationTiles = 32;
  decltype(int_accumulator) diagonal_accumulators[kMaxDiagonal + 1];
  CUTE_UNROLL
  for (int diagonal = 0; diagonal <= kMaxDiagonal; ++diagonal) {
    clear(diagonal_accumulators[diagonal]);
  }
#endif

#if INT8DFK_SM120_G1_DENSE_TMA
  if (threadIdx.x == 0) tma_barrier_init(&storage.tma_barrier);
  __syncthreads();
#endif
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD == 5 && \
    (INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES > 1 || \
     INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64)
  clear(radix_accumulator);
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 1
  clear(radix_accumulator_secondary);
#elif INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 2
  clear(radix_carry_accumulator);
#endif
#endif

  for (int k0 = 0; k0 < kp; k0 += kTileK) {
    constexpr int b_elements = kDigits * kTileN * kTileK;
#if INT8DFK_SM120_G1_DENSE_TMA
    const bool full_b_tile = column0 + kTileN <= njp;
    if (threadIdx.x == 0) {
      const uint32_t bytes = kDigits * kTileM * kTileK +
          (full_b_tile ? kDigits * kTileN * kTileK : 0);
      tma_barrier_expect_tx(&storage.tma_barrier, bytes);
      CUTE_UNROLL
      for (int digit = 0; digit < kDigits; ++digit) {
        tma_load_2d(&tma_descriptors[digit], &storage.tma_barrier, storage.a[digit],
                    k0, row0);
      }
      if (full_b_tile) {
        CUTE_UNROLL
        for (int digit = 0; digit < kDigits; ++digit) {
          tma_load_2d(&tma_descriptors[kDigits + digit], &storage.tma_barrier,
                      storage.b[digit], k0, column0);
        }
      }
      tma_barrier_wait(&storage.tma_barrier, (k0 / kTileK) & 1);
    }
    __syncthreads();
    if (!full_b_tile) {
      for (int index = threadIdx.x; index < b_elements; index += blockDim.x) {
        const int digit = index / (kTileN * kTileK);
        const int within = index - digit * kTileN * kTileK;
        const int row = within / kTileK;
        const int column = within - row * kTileK;
        const int global_column = column0 + row;
        storage.b[digit][smem_b_offset(row, column)] = global_column < njp
            ? b_codes[(static_cast<int64_t>(digit) * njp + global_column) * kp +
                      k0 + column]
            : int8_t{0};
      }
    }
#else
    // retains all B digits and streams one A digit below.
#if INT8DFK_SM120_OPT_VARIANT != 8
    constexpr int a_elements = kDigits * kTileM * kTileK;
    for (int index = threadIdx.x; index < a_elements; index += blockDim.x) {
      const int digit = index / (kTileM * kTileK);
      const int within = index - digit * kTileM * kTileK;
      const int row = within / kTileK;
      const int column = within - row * kTileK;
#if INT8DFK_SM120_OPT_VARIANT == 2 || INT8DFK_SM120_OPT_VARIANT == 7
      // Dense A tiles are 16-byte aligned (kp/k0 are multiples of 64).  The
      // swizzle preserves the low four K bits, so a vector is contiguous in
      // physical shared memory.  Edge rows are already padded by the ABI.
      if ((column & 15) == 0) {
        cp_async_16(&storage.a[digit][smem_a_offset(row, column)],
                    &a_codes[(static_cast<int64_t>(digit) * n_i_pad + row0 + row) * kp +
                             k0 + column]);
      }
#else
      storage.a[digit][smem_a_offset(row, column)] = a_codes[
          (static_cast<int64_t>(digit) * n_i_pad + row0 + row) * kp +
          k0 + column];
#endif
    }
#endif
#if INT8DFK_SM120_OPT_VARIANT == 2
    cp_async_commit_and_wait();
#endif
#if INT8DFK_SM120_OPT_VARIANT == 3
    // B is streamed plane-by-plane below; retain the all-A residency.
#else
    for (int index = threadIdx.x; index < b_elements; index += blockDim.x) {
      const int digit = index / (kTileN * kTileK);
      const int within = index - digit * kTileN * kTileK;
      const int row = within / kTileK;
      const int column = within - row * kTileK;
      const int global_column = column0 + row;
#if INT8DFK_SM120_OPT_VARIANT == 7
      if ((column & 15) == 0 && global_column < njp) {
        cp_async_16(&storage.b[digit][smem_b_offset(row, column)],
                    &b_codes[(static_cast<int64_t>(digit) * njp + global_column) * kp +
                             k0 + column]);
      } else if ((column & 15) == 0) {
        #pragma unroll
        for (int lane = 0; lane < 16; ++lane) {
          storage.b[digit][smem_b_offset(row, column + lane)] = int8_t{0};
        }
      }
#else
      storage.b[digit][smem_b_offset(row, column)] = global_column < njp
          ? b_codes[(static_cast<int64_t>(digit) * njp + global_column) * kp +
                    k0 + column]
          : int8_t{0};
#endif
    }
#endif
#if INT8DFK_SM120_OPT_VARIANT == 7
    cp_async_commit_and_wait();
#endif
#endif  // INT8DFK_SM120_G1_DENSE_TMA
    __syncthreads();

#if INT8DFK_SM120_OPT_VARIANT == 12 || \
    INT8DFK_SM120_OPT_VARIANT == 13 || \
    INT8DFK_SM120_OPT_VARIANT == 15 || \
    INT8DFK_SM120_OPT_VARIANT == 16 || \
    INT8DFK_SM120_OPT_VARIANT == 17 || \
    INT8DFK_SM120_OPT_VARIANT == 27 || \
    INT8DFK_SM120_OPT_VARIANT == 28 || \
    INT8DFK_SM120_OPT_VARIANT == 19 || \
    INT8DFK_SM120_OPT_VARIANT == 23
    // Keep equal-weight digit pairs in INT32 until the diagonal is complete.
    // This is the SM100 accumulator schedule expressed with one reusable
    // register fragment, avoiding 15 separate FP64 conversions per K tile.
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD == 5
    // The five G1 weights are exact successive factors of 1/256.  Fold all
    // five diagonal fragments into one signed base-256 integer, then perform
    // one INT64->FP64 conversion per output element instead of five.  For a
    // K64 tile the absolute bound is below 2^53, so the integer and its FP64
    // conversion are both exact.  The experimental multi-K path keeps that
    // packed integer live for several tiles to further amortize the weak FP64
    // pipe; its numerical effect is closed by the full output-code gate.
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 1
    // Keep the complete K contraction in two signed radix limbs.  The high
    // limb represents diagonals 0..1 and the low limb 2..4; with the native
    // G1 K extents both remain well inside INT64.  This removes the FP64
    // accumulator from the MMA loop entirely without adding another live
    // 64-bit fragment relative to the ordinary radix+double schedule.
    CUTE_UNROLL
    for (int group = 0; group < 2; ++group) {
      const int first_diagonal = group == 0 ? 0 : 2;
      const int last_diagonal = group == 0 ? 1 : 4;
      decltype(radix_accumulator)& group_accumulator =
          group == 0 ? radix_accumulator : radix_accumulator_secondary;
      CUTE_UNROLL
      for (int diagonal = first_diagonal;
           diagonal <= last_diagonal; ++diagonal) {
        clear(int_accumulator);
        CUTE_UNROLL
        for (int a_digit = 0; a_digit <= diagonal; ++a_digit) {
          const int b_digit = diagonal - a_digit;
          auto shared_a = make_tensor(
              make_smem_ptr(storage.a[a_digit]), SmemALayout{});
          auto shared_b = make_tensor(
              make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
          cooperative_gemm(threadIdx.x, tiled_mma,
                           shared_a, shared_b, int_accumulator);
        }
        const int64_t radix_scale =
            int64_t{1} << (8 * (last_diagonal - diagonal));
        CUTE_UNROLL
        for (int i = 0; i < size(int_accumulator); ++i) {
          group_accumulator(i) +=
              radix_scale * static_cast<int64_t>(int_accumulator(i));
        }
      }
    }
#elif INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 3
    // Production TRIDIR K extents are short enough to retain the complete
    // radix polynomial in one signed INT64 fragment.  Unlike the two-limb
    // general path this removes both the loop FP64 accumulator and the second
    // 64-bit fragment.  The public entry point rejects K beyond the proven
    // 65,536-value bound for this experimental mode.
    CUTE_UNROLL
    for (int diagonal = 0; diagonal <= kMaxDiagonal; ++diagonal) {
      clear(int_accumulator);
      CUTE_UNROLL
      for (int a_digit = 0; a_digit <= diagonal; ++a_digit) {
        const int b_digit = diagonal - a_digit;
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a[a_digit]), SmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
        sm120_operand_gemm(threadIdx.x, tiled_mma,
                           shared_a, shared_b, int_accumulator);
      }
      const int64_t radix_scale =
          int64_t{1} << (8 * (kMaxDiagonal - diagonal));
      CUTE_UNROLL
      for (int i = 0; i < size(int_accumulator); ++i) {
        radix_accumulator(i) +=
            radix_scale * static_cast<int64_t>(int_accumulator(i));
      }
    }
#elif INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 2
    // Signed-96 mode stores the full five-diagonal radix polynomial as a
    // balanced (signed high32, signed low64) pair.  It is overflow-safe for
    // every int32 K extent while using one register less per output than two
    // independent INT64 limbs.
    CUTE_UNROLL
    for (int diagonal = 0; diagonal <= kMaxDiagonal; ++diagonal) {
      clear(int_accumulator);
      CUTE_UNROLL
      for (int a_digit = 0; a_digit <= diagonal; ++a_digit) {
        const int b_digit = diagonal - a_digit;
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a[a_digit]), SmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
        cooperative_gemm(threadIdx.x, tiled_mma,
                         shared_a, shared_b, int_accumulator);
      }
      const int64_t radix_scale =
          int64_t{1} << (8 * (kMaxDiagonal - diagonal));
      CUTE_UNROLL
      for (int i = 0; i < size(int_accumulator); ++i) {
        const int64_t addend =
            radix_scale * static_cast<int64_t>(int_accumulator(i));
        add_signed64_to_signed96(addend, radix_accumulator(i),
                                 radix_carry_accumulator(i));
      }
    }
#else
#if INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES == 1
    clear(radix_accumulator);
#endif
    CUTE_UNROLL
    for (int diagonal = 0; diagonal <= kMaxDiagonal; ++diagonal) {
      clear(int_accumulator);
      CUTE_UNROLL
      for (int a_digit = 0; a_digit <= diagonal; ++a_digit) {
        const int b_digit = diagonal - a_digit;
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a[a_digit]), SmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
        cooperative_gemm(threadIdx.x, tiled_mma,
                         shared_a, shared_b, int_accumulator);
      }
      CUTE_UNROLL
      for (int i = 0; i < size(int_accumulator); ++i) {
#if INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES == 1
        radix_accumulator(i) =
            radix_accumulator(i) * int64_t{256} + int_accumulator(i);
#else
        const int64_t radix_scale =
            int64_t{1} << (8 * (kMaxDiagonal - diagonal));
        radix_accumulator(i) +=
            radix_scale * static_cast<int64_t>(int_accumulator(i));
#endif
      }
    }
#if INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES == 1
    constexpr bool flush_radix = true;
#else
    const bool flush_radix =
        ((k0 / kTileK + 1) %
             INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES == 0) ||
        k0 + kTileK >= kp;
#endif
    if (flush_radix) {
      const double folded_weight = weights[kMaxDiagonal];
      CUTE_UNROLL
      for (int i = 0; i < size(radix_accumulator); ++i) {
        double_accumulator(i) +=
            folded_weight * static_cast<double>(radix_accumulator(i));
      }
#if INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES > 1
      clear(radix_accumulator);
#endif
    }
#endif  // INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD == 2
    // Lower-register control: combine adjacent diagonal pairs in INT32.
    // The worst K64 pair is below 0.81e9, safely inside signed INT32.
    CUTE_UNROLL
    for (int group = 0; group < 3; ++group) {
      const int first_diagonal = 2 * group;
      const int second_diagonal = first_diagonal + 1;
      clear(int_accumulator);
      clear(int_accumulator_secondary);
      CUTE_UNROLL
      for (int a_digit = 0; a_digit <= first_diagonal; ++a_digit) {
        const int b_digit = first_diagonal - a_digit;
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a[a_digit]), SmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
        cooperative_gemm(threadIdx.x, tiled_mma,
                         shared_a, shared_b, int_accumulator);
      }
      if (second_diagonal <= kMaxDiagonal) {
        CUTE_UNROLL
        for (int a_digit = 0; a_digit <= second_diagonal; ++a_digit) {
          const int b_digit = second_diagonal - a_digit;
          auto shared_a = make_tensor(
              make_smem_ptr(storage.a[a_digit]), SmemALayout{});
          auto shared_b = make_tensor(
              make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
          cooperative_gemm(threadIdx.x, tiled_mma,
                           shared_a, shared_b, int_accumulator_secondary);
        }
      }
      const int weight_diagonal =
          second_diagonal <= kMaxDiagonal ? second_diagonal : first_diagonal;
      const double weight = weights[weight_diagonal];
      CUTE_UNROLL
      for (int i = 0; i < size(int_accumulator); ++i) {
        const int combined = second_diagonal <= kMaxDiagonal
            ? int_accumulator(i) * 256 + int_accumulator_secondary(i)
            : int_accumulator(i);
        double_accumulator(i) += weight * static_cast<double>(combined);
      }
    }
#else
    CUTE_UNROLL
    for (int diagonal = 0; diagonal <= kMaxDiagonal; ++diagonal) {
#if INT8DFK_SM120_OPT_VARIANT == 13
      auto& diagonal_accumulator = diagonal_accumulators[diagonal];
#else
      clear(int_accumulator);
      auto& diagonal_accumulator = int_accumulator;
#endif
      CUTE_UNROLL
      for (int a_digit = 0; a_digit <= diagonal; ++a_digit) {
        const int b_digit = diagonal - a_digit;
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a[a_digit]), SmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
        cooperative_gemm(threadIdx.x, tiled_mma,
                         shared_a, shared_b, diagonal_accumulator);
      }
#if INT8DFK_SM120_OPT_VARIANT == 12 || \
    INT8DFK_SM120_OPT_VARIANT == 15 || \
    INT8DFK_SM120_OPT_VARIANT == 16 || \
    INT8DFK_SM120_OPT_VARIANT == 17 || \
    INT8DFK_SM120_OPT_VARIANT == 27 || \
    INT8DFK_SM120_OPT_VARIANT == 28 || \
    INT8DFK_SM120_OPT_VARIANT == 19 || \
    INT8DFK_SM120_OPT_VARIANT == 23
      const double weight = weights[diagonal];
      CUTE_UNROLL
      for (int i = 0; i < size(diagonal_accumulator); ++i) {
        double_accumulator(i) +=
            weight * static_cast<double>(diagonal_accumulator(i));
      }
#endif
    }
#endif
#elif INT8DFK_SM120_OPT_VARIANT == 3
    CUTE_UNROLL
    for (int b_digit = 0; b_digit < kDigits; ++b_digit) {
      for (int index = threadIdx.x; index < kTileN * kTileK; index += blockDim.x) {
        const int row = index / kTileK;
        const int column = index - row * kTileK;
        const int global_column = column0 + row;
        storage.b[smem_b_offset(row, column)] = global_column < njp
            ? b_codes[(static_cast<int64_t>(b_digit) * njp + global_column) * kp +
                      k0 + column]
            : int8_t{0};
      }
      __syncthreads();
      CUTE_UNROLL
      for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
        const int diagonal = a_digit + b_digit;
        if (diagonal > kMaxDiagonal) continue;
        auto shared_a = make_tensor(make_smem_ptr(storage.a[a_digit]), SmemALayout{});
        auto shared_b = make_tensor(make_smem_ptr(storage.b), SmemBLayout{});
        clear(int_accumulator);
        cooperative_gemm(threadIdx.x, tiled_mma, shared_a, shared_b, int_accumulator);
        const double weight = weights[diagonal];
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
      for (int index = threadIdx.x; index < kTileM * kTileK;
           index += blockDim.x) {
        const int row = index / kTileK;
        const int column = index - row * kTileK;
        storage.a[smem_a_offset(row, column)] = a_codes[
            (static_cast<int64_t>(a_digit) * n_i_pad + row0 + row) * kp +
            k0 + column];
      }
      __syncthreads();
      CUTE_UNROLL
      for (int b_digit = 0; b_digit < kDigits; ++b_digit) {
        const int diagonal = a_digit + b_digit;
        if (diagonal > kMaxDiagonal) continue;
        auto shared_a = make_tensor(make_smem_ptr(storage.a), SmemALayout{});
        auto shared_b = make_tensor(make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
        clear(int_accumulator);
        cooperative_gemm(threadIdx.x, tiled_mma, shared_a, shared_b, int_accumulator);
        const double weight = weights[diagonal];
        CUTE_UNROLL
        for (int i = 0; i < size(int_accumulator); ++i) {
          double_accumulator(i) += weight * static_cast<double>(int_accumulator(i));
        }
      }
      __syncthreads();
    }
#else
    CUTE_UNROLL
    for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
      CUTE_UNROLL
      for (int b_digit = 0; b_digit < kDigits; ++b_digit) {
        const int diagonal = a_digit + b_digit;
        if (diagonal > kMaxDiagonal) {
          continue;
        }
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a[a_digit]), SmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
        clear(int_accumulator);
        cooperative_gemm(threadIdx.x, tiled_mma,
                         shared_a, shared_b, int_accumulator);
        const double weight = weights[diagonal];
        CUTE_UNROLL
        for (int i = 0; i < size(int_accumulator); ++i) {
          double_accumulator(i) +=
              weight * static_cast<double>(int_accumulator(i));
        }
      }
    }
#endif
#if INT8DFK_SM120_OPT_VARIANT == 13
    const int completed_k_tiles = k0 / kTileK + 1;
    if ((completed_k_tiles % kIntegerAccumulationTiles) == 0 ||
        k0 + kTileK >= kp) {
      CUTE_UNROLL
      for (int diagonal = 0; diagonal <= kMaxDiagonal; ++diagonal) {
        const double weight = weights[diagonal];
        CUTE_UNROLL
        for (int i = 0; i < size(diagonal_accumulators[diagonal]); ++i) {
          double_accumulator(i) += weight * static_cast<double>(
              diagonal_accumulators[diagonal](i));
        }
        clear(diagonal_accumulators[diagonal]);
      }
    }
#endif
    __syncthreads();
  }

#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_SCALE_CACHE
  // Operand SMEM is dead after the final K tile.  Reuse its first cache line
  // group to divide each row scale by output_base once per CTA row rather
  // than issuing a full FP64 divide for every output element.
  double* const cached_row_scale =
      reinterpret_cast<double*>(&storage.a[0][0]);
  for (int local_row = threadIdx.x; local_row < kTileM;
       local_row += blockDim.x) {
    const int cached_row = row0 + local_row;
    if (cached_row < n_i_real) {
      const int cached_auxiliary = cached_row / naop;
      const int cached_mu = cached_row - cached_auxiliary * naop;
      cached_row_scale[local_row] =
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
          weights[kMaxDiagonal] * a_scales[cached_row] /
          output_base[cached_mu];
#else
          a_scales[cached_row] / output_base[cached_mu];
#endif
    }
  }
  __syncthreads();
#endif

  const int padded_nocc = (nocc + 3) & ~3;
  const int64_t output_plane = static_cast<int64_t>(naop) * output_kp;
#if EXP_PAIR_STORE
  static_assert(size(radix_accumulator) % 2 == 0, "paired accumulator fragments");
  long long pending_q = 0;
  int64_t pending_offset = 0;
  bool pending_valid = false;
#endif
  CUTE_UNROLL
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64
  for (int index = 0; index < size(radix_accumulator); ++index) {
#else
  for (int index = 0; index < size(double_accumulator); ++index) {
#endif
    const auto coordinate = thread_coordinates(index);
    const int row = row0 + get<0>(coordinate);
    const int column = column0 + get<1>(coordinate);
    if (row >= n_i_real || column >= nocc) {
#if EXP_PAIR_STORE
      if ((index & 1) && pending_valid)
        int8dfk_exp::single5(output_codes, output_plane, pending_offset, pending_q);
      pending_valid = false;
#endif
      continue;
    }
    const int auxiliary = row / naop;
    const int mu = row - auxiliary * naop;
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 1
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
    const double contraction =
        int8dfk_exp::ll2d(radix_accumulator(index)) * 16777216.0 +
        static_cast<double>(radix_accumulator_secondary(index));
#else
    const double contraction = weights[kMaxDiagonal] *
        (int8dfk_exp::ll2d(radix_accumulator(index)) * 16777216.0 +
         static_cast<double>(radix_accumulator_secondary(index)));
#endif
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 2
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
    const double contraction =
        static_cast<double>(radix_carry_accumulator(index)) *
            18446744073709551616.0 +
        int8dfk_exp::ll2d(radix_accumulator(index));
#else
    const double contraction = weights[kMaxDiagonal] *
        (static_cast<double>(radix_carry_accumulator(index)) *
             18446744073709551616.0 +
         int8dfk_exp::ll2d(radix_accumulator(index)));
#endif
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 3
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
    const double contraction = int8dfk_exp::ll2d(radix_accumulator(index));
#else
    const double contraction =
        weights[kMaxDiagonal] * int8dfk_exp::ll2d(radix_accumulator(index));
#endif
#else
    const double contraction = double_accumulator(index);
#endif
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_SCALE_CACHE
    const double value =
        contraction * cached_row_scale[row - row0] * b_scales[column];
#if INT8DFK_SM120_G1_FP64_BOUNDARY
    const double rounding_input = value;
#else
    long long quantized = int8dfk_exp::rne_ll(value);
#endif
#else
    const double value = contraction * a_scales[row] * b_scales[column];
#if INT8DFK_SM120_G1_FP64_BOUNDARY
    const double rounding_input = value / output_base[mu];
#else
    long long quantized = __double2ll_rn(value / output_base[mu]);
#endif
#endif
    const int64_t output_offset =
        static_cast<int64_t>(mu) * output_kp +
        static_cast<int64_t>(auxiliary) * padded_nocc + column;
#if INT8DFK_SM120_G1_FP64_BOUNDARY
    // Non-fusion: store the unrounded operand of the INT8 conversion.
    // output_codes points to the FP64 boundary buffer in this build.
    (void)output_plane;
    reinterpret_cast<double*>(output_codes)[output_offset] = rounding_input;
#elif EXP_PAIR_STORE
    if ((index & 1) == 0) {
      pending_q = quantized;
      pending_offset = output_offset;
      pending_valid = true;
    } else {
      if (pending_valid)
        int8dfk_exp::pair5(output_codes, output_plane, pending_offset, pending_q,
                         output_offset, quantized);
      else
        int8dfk_exp::single5(output_codes, output_plane, output_offset, quantized);
      pending_valid = false;
    }
#else
    CUTE_UNROLL
    for (int digit = 0; digit < kOutputDigits; ++digit) {
      const int value_digit =
          static_cast<int>(((quantized + 128) & 255) - 128);
      output_codes[static_cast<int64_t>(digit) * output_plane + output_offset] =
          static_cast<int8_t>(value_digit);
      quantized = (quantized - value_digit) >> 8;
    }
#endif
  }
}


#if EXP_SMEM_EPI && EXP_SMEM_CALL && !INT8DFK_SM120_G1_FP64_BOUNDARY
// Out-of-line staged epilogue.  Kept __noinline__ so the K loop's register
// allocation is not perturbed by the epilogue (inlined, the kernel grew to
// 176 registers and lost its third resident CTA).  The caller parks each
// thread's 16 radix accumulators and their (row, column) coordinates in the
// retired A tile; this function reproduces exactly the archived arithmetic.
__device__ __forceinline__ void g1_tridir_staged_copy_out(
    uint8_t* stage, int8_t* output_codes, int column0, int tile_mu, int l_tile0,
    int l_valid, int nocc, int padded_nocc, int output_kp, long long output_plane,
    unsigned char* r44_live = nullptr) {
  constexpr int kStagePlane = kTileM * kTileN;
  const int tid = static_cast<int>(threadIdx.x);
  int8_t* const tile_out = output_codes + static_cast<int64_t>(tile_mu) * output_kp + column0;
  const uintptr_t out_align = reinterpret_cast<uintptr_t>(output_codes) |
      static_cast<uintptr_t>(output_plane) | static_cast<uintptr_t>(output_kp);
  if ((padded_nocc & 15) == 0 && (out_align & 15) == 0) {
    const int r = tid >> 1;
    const int h = tid & 1;
    if (l_tile0 + r < l_valid && column0 + 16 * h < nocc) {
      const int source = r * kTileN + (((4 * h) ^ (((r >> 2) & 1) << 2)) << 2);
      int8_t* const target = tile_out + static_cast<int64_t>(l_tile0 + r) * padded_nocc + 16 * h;
      // r44: the thread holds the 16 bytes of every plane it stores; report which planes are non-zero.
      unsigned r44_bits = 0;
#pragma unroll
      for (int digit = 0; digit < kOutputDigits; ++digit) {
        const int4 r44_piece = *reinterpret_cast<const int4*>(stage + digit * kStagePlane + source);
        int8dfk_exp::st16(target + digit * output_plane, r44_piece);
        r44_bits |= ((r44_piece.x | r44_piece.y | r44_piece.z | r44_piece.w) != 0 ? 1u : 0u) << digit;
      }
      if (r44_live)
        r44_live[static_cast<int64_t>(tile_mu) * (output_kp >> 4) +
                 ((static_cast<int64_t>(l_tile0 + r) * padded_nocc + column0 + 16 * h) >> 4)] =
            static_cast<unsigned char>(r44_bits);
    }
  } else if ((padded_nocc & 7) == 0 && (out_align & 7) == 0) {
    const int w = tid & 3;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      const int r = (tid >> 2) + 32 * part;
      if (l_tile0 + r < l_valid && column0 + 8 * w < nocc) {
        const int source = r * kTileN + (((2 * w) ^ (((r >> 2) & 1) << 2)) << 2);
        int8_t* const target = tile_out + static_cast<int64_t>(l_tile0 + r) * padded_nocc + 8 * w;
#pragma unroll
        for (int digit = 0; digit < kOutputDigits; ++digit)
          int8dfk_exp::st8(target + digit * output_plane,
              *reinterpret_cast<const uint2*>(stage + digit * kStagePlane + source));
      }
    }
  } else if ((out_align & 3) == 0) {
    const int w = tid & 7;
#pragma unroll
    for (int part = 0; part < 4; ++part) {
      const int r = (tid >> 3) + 16 * part;
      if (l_tile0 + r < l_valid && column0 + 4 * w < nocc) {
        const int source = r * kTileN + ((w ^ (((r >> 2) & 1) << 2)) << 2);
        int8_t* const target = tile_out + static_cast<int64_t>(l_tile0 + r) * padded_nocc + 4 * w;
#pragma unroll
        for (int digit = 0; digit < kOutputDigits; ++digit)
          int8dfk_exp::st4(target + digit * output_plane,
              *reinterpret_cast<const uint32_t*>(stage + digit * kStagePlane + source));
      }
    }
  } else {
    for (int unit = tid; unit < kTileM * kTileN; unit += kThreads) {
      const int r = unit / kTileN;
      const int c = unit - r * kTileN;
      if (l_tile0 + r < l_valid && column0 + c < nocc) {
        int8_t* const target = tile_out + static_cast<int64_t>(l_tile0 + r) * padded_nocc + c;
        const int source = int8dfk_exp::stage_offset(r, c);
#pragma unroll
        for (int digit = 0; digit < kOutputDigits; ++digit)
          target[digit * output_plane] = static_cast<int8_t>(stage[digit * kStagePlane + source]);
      }
    }
  }
}

__device__ __noinline__ void g1_tridir_staged_epilogue(
    uint8_t* stage, const long long* acc_smem, const uint16_t* coord_smem,
    const double* row_scale, const double* __restrict__ b_scales,
    int8_t* output_codes, int row0, int column0, int tile_mu, int l_span_pad,
    int l_valid, int nocc, int padded_nocc, int output_kp, long long output_plane,
    double weight4) {
  constexpr int kStagePlane = kTileM * kTileN;
  constexpr int kAccumulators = 16;
  const int tid = static_cast<int>(threadIdx.x);
  const int l_tile0 = row0 - tile_mu * l_span_pad;
#pragma unroll 2
  for (int index = 0; index < kAccumulators; index += 2) {
    const int w0 = coord_smem[index * kThreads + tid];
    const int w1 = coord_smem[(index + 1) * kThreads + tid];
    const int r0 = w0 >> 8, c0 = w0 & 255, r1 = w1 >> 8, c1 = w1 & 255;
    long long q0 = 0, q1 = 0;
    if (l_tile0 + r0 < l_valid && column0 + c0 < nocc) {
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
      const double contraction = int8dfk_exp::ll2d(acc_smem[index * kThreads + tid]);
#else
      const double contraction = weight4 * int8dfk_exp::ll2d(acc_smem[index * kThreads + tid]);
#endif
      const double value = contraction * row_scale[r0] * b_scales[column0 + c0];
      q0 = int8dfk_exp::rne_ll(value);
    }
    if (l_tile0 + r1 < l_valid && column0 + c1 < nocc) {
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
      const double contraction = int8dfk_exp::ll2d(acc_smem[(index + 1) * kThreads + tid]);
#else
      const double contraction = weight4 * int8dfk_exp::ll2d(acc_smem[(index + 1) * kThreads + tid]);
#endif
      const double value = contraction * row_scale[r1] * b_scales[column0 + c1];
      q1 = int8dfk_exp::rne_ll(value);
    }
    const unsigned long long y0 = static_cast<unsigned long long>(q0) + 0x8080808080ull;
    const unsigned long long y1 = static_cast<unsigned long long>(q1) + 0x8080808080ull;
    const uint32_t lo0 = static_cast<uint32_t>(y0) ^ 0x80808080u;
    const uint32_t lo1 = static_cast<uint32_t>(y1) ^ 0x80808080u;
    const uint32_t hi0 = static_cast<uint32_t>(y0 >> 32) ^ 0x80u;
    const uint32_t hi1 = static_cast<uint32_t>(y1 >> 32) ^ 0x80u;
    if (r0 == r1 && c1 == c0 + 1 && (c0 & 1) == 0) {
      uint8_t* const p = stage + int8dfk_exp::stage_offset(r0, c0);
      *reinterpret_cast<uint16_t*>(p + 0 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0040));
      *reinterpret_cast<uint16_t*>(p + 1 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0051));
      *reinterpret_cast<uint16_t*>(p + 2 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0062));
      *reinterpret_cast<uint16_t*>(p + 3 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0073));
      *reinterpret_cast<uint16_t*>(p + 4 * kStagePlane) = static_cast<uint16_t>(__byte_perm(hi0, hi1, 0x0040));
    } else {
      uint8_t* const p0 = stage + int8dfk_exp::stage_offset(r0, c0);
      uint8_t* const p1 = stage + int8dfk_exp::stage_offset(r1, c1);
      p0[0 * kStagePlane] = static_cast<uint8_t>(lo0);
      p0[1 * kStagePlane] = static_cast<uint8_t>(lo0 >> 8);
      p0[2 * kStagePlane] = static_cast<uint8_t>(lo0 >> 16);
      p0[3 * kStagePlane] = static_cast<uint8_t>(lo0 >> 24);
      p0[4 * kStagePlane] = static_cast<uint8_t>(hi0);
      p1[0 * kStagePlane] = static_cast<uint8_t>(lo1);
      p1[1 * kStagePlane] = static_cast<uint8_t>(lo1 >> 8);
      p1[2 * kStagePlane] = static_cast<uint8_t>(lo1 >> 16);
      p1[3 * kStagePlane] = static_cast<uint8_t>(lo1 >> 24);
      p1[4 * kStagePlane] = static_cast<uint8_t>(hi1);
    }
  }
  __syncthreads();
  g1_tridir_staged_copy_out(stage, output_codes, column0, tile_mu, l_tile0, l_valid, nocc,
                            padded_nocc, output_kp, output_plane);
}

#if EXP_R24_CLEAN
#if !INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
#error "r24 epilogue assumes the 2^-32 weight folded into the cached row scale"
#endif
// r24 (research_r24/): OURS-only staged epilogue.  Each thread owns the 4 rows x
// 4 columns of its C fragment (row 32mm+16wm+lane/4+8v1, column
// 16nn+8wn+2(lane%4)+v0, index v0+2v1+4mm+8nn).  The coordinates are not parked,
// the 4 row and 4 column scales are loaded once, the index pairs (2k, 2k+1)
// always share a row and an even column pair (the old else path never ran), and
// the staging address is a per-thread base plus immediates.
__device__ __forceinline__ void r24_store_pair(uint8_t* stage, int offset,
                                               long long q0, long long q1) {
  constexpr int kStagePlane = kTileM * kTileN;
  const unsigned long long y0 = static_cast<unsigned long long>(q0) + 0x8080808080ull;
  const unsigned long long y1 = static_cast<unsigned long long>(q1) + 0x8080808080ull;
  const uint32_t lo0 = static_cast<uint32_t>(y0) ^ 0x80808080u;
  const uint32_t lo1 = static_cast<uint32_t>(y1) ^ 0x80808080u;
  const uint32_t hi0 = static_cast<uint32_t>(y0 >> 32) ^ 0x80u;
  const uint32_t hi1 = static_cast<uint32_t>(y1 >> 32) ^ 0x80u;
  uint8_t* const p = stage + offset;
  *reinterpret_cast<uint16_t*>(p + 0 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0040));
  *reinterpret_cast<uint16_t*>(p + 1 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0051));
  *reinterpret_cast<uint16_t*>(p + 2 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0062));
  *reinterpret_cast<uint16_t*>(p + 3 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0073));
  *reinterpret_cast<uint16_t*>(p + 4 * kStagePlane) = static_cast<uint16_t>(__byte_perm(hi0, hi1, 0x0040));
}

// r41: r24_store_pair for values that already carry the balanced-digit bias (y = q + 0x8080808080).
__device__ __forceinline__ void r41_store_biased(uint8_t* stage, int offset,
                                                 long long y0, long long y1) {
  constexpr int kStagePlane = kTileM * kTileN;
  const uint32_t lo0 = static_cast<uint32_t>(y0) ^ 0x80808080u;
  const uint32_t lo1 = static_cast<uint32_t>(y1) ^ 0x80808080u;
  const uint32_t hi0 = static_cast<uint32_t>(static_cast<unsigned long long>(y0) >> 32) ^ 0x80u;
  const uint32_t hi1 = static_cast<uint32_t>(static_cast<unsigned long long>(y1) >> 32) ^ 0x80u;
  uint8_t* const p = stage + offset;
  *reinterpret_cast<uint16_t*>(p + 0 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0040));
  *reinterpret_cast<uint16_t*>(p + 1 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0051));
  *reinterpret_cast<uint16_t*>(p + 2 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0062));
  *reinterpret_cast<uint16_t*>(p + 3 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0073));
  *reinterpret_cast<uint16_t*>(p + 4 * kStagePlane) = static_cast<uint16_t>(__byte_perm(hi0, hi1, 0x0040));
}

// r43: the five digits are bytes 1..5 of s = T + 0x808080808080 (T = R >> (x - 7)); byte 0 is discarded.
__device__ __forceinline__ void r43_store_biased_b1(uint8_t* stage, int offset,
                                                    long long s0, long long s1) {
  constexpr int kStagePlane = kTileM * kTileN;
  const uint32_t lo0 = static_cast<uint32_t>(s0) ^ 0x80808000u;
  const uint32_t lo1 = static_cast<uint32_t>(s1) ^ 0x80808000u;
  const uint32_t hi0 = static_cast<uint32_t>(static_cast<unsigned long long>(s0) >> 32) ^ 0x8080u;
  const uint32_t hi1 = static_cast<uint32_t>(static_cast<unsigned long long>(s1) >> 32) ^ 0x8080u;
  uint8_t* const p = stage + offset;
  *reinterpret_cast<uint16_t*>(p + 0 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0051));
  *reinterpret_cast<uint16_t*>(p + 1 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0062));
  *reinterpret_cast<uint16_t*>(p + 2 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0073));
  *reinterpret_cast<uint16_t*>(p + 3 * kStagePlane) = static_cast<uint16_t>(__byte_perm(hi0, hi1, 0x0040));
  *reinterpret_cast<uint16_t*>(p + 4 * kStagePlane) = static_cast<uint16_t>(__byte_perm(hi0, hi1, 0x0051));
}

__device__ __forceinline__ long long r24_fp64(long long R, double rs, double bs) {
  return int8dfk_exp::rne_ll((int8dfk_exp::ll2d(R) * rs) * bs);
}

#if EXP_R31_DIRECT
template<class R31Acc>
#endif
#if EXP_R28_INLINE
__device__ __forceinline__
#else
__device__ __noinline__
#endif
void g1_r24_staged_epilogue(
    uint8_t* stage, const long long* acc_smem,
#if EXP_R31_DIRECT
    const R31Acc& acc_register,
#endif
#if EXP_R36_HOIST
    const r35::Scale* __restrict__ r36_rows, const r35::Scale* __restrict__ r36_cols,
#endif
#if EXP_R41_X8
    const short* x8,
#endif
#if EXP_R44_LIVE
    unsigned char* r44_live,
#endif
    const double* row_scale, const double* __restrict__ b_scales,
    int8_t* output_codes, int row0, int column0, int tile_mu, int l_span_pad,
    int l_valid, int nocc, int padded_nocc, int output_kp, long long output_plane) {
  const int tid = static_cast<int>(threadIdx.x);
#if EXP_R33_QUEUE
  auto& queue=*reinterpret_cast<r33::Queue<EXP_R33_QUEUE>*>(const_cast<long long*>(acc_smem));
  static_assert(sizeof(queue)<=20480,"retired A storage queue bound");
  if(tid==0)queue.count=0;
  __syncthreads();
#endif
  const int l_tile0 = row0 - tile_mu * l_span_pad;
#if EXP_R41_X8
  // r41 (research_r41/): x8[0..63] row parts (-e_r - 1), x8[64..95] column parts (-e_c) of this tile,
  // 8192 for a row/column outside the problem or with a zero scale; x8[96] != 0 when some valid scale of
  // the launch is not a positive-normal power of two (then the r40 code below runs unchanged).
  if (x8[kTileM + kTileN] == 0) {
#if EXP_R41_BOUND == 3
    {  // timing-only: no epilogue at all, the folded accumulators are only kept alive
      long long sink = 0;
#pragma unroll
      for (int k = 0; k < 16; ++k) sink ^= acc_register(k);
      *reinterpret_cast<long long*>(stage + 8 * tid) = sink;
      return;
    }
#else
    int xr[4], xc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      xr[i] = x8[r24::frag_row(tid, i & 1, i >> 1)];
      xc[i] = x8[kTileM + r24::frag_col(tid, i & 1, i >> 1)];
    }
    // Half-up rounding and the balanced-digit bias in one constant:
    // ((t + 1) >> 1) + 0x8080808080 == (t + 0x10101010101) >> 1.
    const long long bias = 0x10101010101LL;
    const int lowest = min(min(xr[0], xr[1]), min(xr[2], xr[3])) +
                       min(min(xc[0], xc[1]), min(xc[2], xc[3]));
#if EXP_R41_BOUND == 2
    long long sink = 0;
#endif
#if EXP_R43_BYTE
    if (__all_sync(0xffffffffu, lowest >= 7)) {
      // r43: every output of the warp has x >= 7.  T = R >> (x - 7); (T + 128*bias) >> 8 equals
      // ((R >> x) + bias) >> 1, so the digits are bytes 1..5 of T + 0x808080808080: no final shift.
      // An invalid part saturates the count at 63: T in {0,-1}, bytes 1..5 all 0x80, digits 0.
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int v1 = k & 1, mm = (k >> 1) & 1, nn = k >> 2;
        const int rr = v1 + 2 * mm, c0 = 2 * nn, c1 = 2 * nn + 1;
        const long long s0 = (acc_register(2 * k) >> min(xr[rr] + xc[c0] - 7, 63)) + 0x808080808080LL;
        const long long s1 = (acc_register(2 * k + 1) >> min(xr[rr] + xc[c1] - 7, 63)) + 0x808080808080LL;
        r43_store_biased_b1(stage, r24::stage_pair_offset(tid, v1, mm, nn), s0, s1);
      }
    } else
#endif
    if (__all_sync(0xffffffffu, lowest >= 0)) {
      // Every output of the warp is a right shift (an invalid part gives x >= 63, t in {0,-1}, q = 0).
#pragma unroll
      for (int k = 0; k < 8; ++k) {  // k = v1 + 2*mm + 4*nn; pair (2k, 2k+1) differs in v0
        const int v1 = k & 1, mm = (k >> 1) & 1, nn = k >> 2;
        const int rr = v1 + 2 * mm, c0 = 2 * nn, c1 = 2 * nn + 1;
        const long long y0 = ((acc_register(2 * k) >> min(xr[rr] + xc[c0], 63)) + bias) >> 1;
        const long long y1 = ((acc_register(2 * k + 1) >> min(xr[rr] + xc[c1], 63)) + bias) >> 1;
#if EXP_R41_BOUND == 2
        sink ^= y0 ^ y1;
#else
        r41_store_biased(stage, r24::stage_pair_offset(tid, v1, mm, nn), y0, y1);
#endif
      }
    } else {
      // Some output of the warp needs the exact left shift (s <= 0).
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int v1 = k & 1, mm = (k >> 1) & 1, nn = k >> 2;
        const int rr = v1 + 2 * mm, c0 = 2 * nn, c1 = 2 * nn + 1;
        const int x0 = xr[rr] + xc[c0], x1 = xr[rr] + xc[c1];
        const long long t0 = static_cast<long long>(
            static_cast<unsigned long long>(acc_register(2 * k)) << r40::clamp063(-x0)) >> r40::clamp063(x0);
        const long long t1 = static_cast<long long>(
            static_cast<unsigned long long>(acc_register(2 * k + 1)) << r40::clamp063(-x1)) >> r40::clamp063(x1);
        const long long y0 = (t0 + bias) >> 1, y1 = (t1 + bias) >> 1;
#if EXP_R41_BOUND == 2
        sink ^= y0 ^ y1;
#else
        r41_store_biased(stage, r24::stage_pair_offset(tid, v1, mm, nn), y0, y1);
#endif
      }
    }
#if EXP_R41_BOUND == 2
    *reinterpret_cast<long long*>(stage + 8 * tid) = sink;   // timing-only: no staging, no copy-out
    return;
#elif EXP_R41_BOUND == 1
    return;                                                  // timing-only: staged, no copy-out
#else
    __syncthreads();
    g1_tridir_staged_copy_out(stage, output_codes, column0, tile_mu, l_tile0, l_valid, nocc,
                              padded_nocc, output_kp, output_plane R44_LIVE_ARG);
    return;
#endif
#endif  // EXP_R41_BOUND == 3
  }
#endif  // EXP_R41_X8
  double rs[4], bs[4];
  bool row_ok[4], col_ok[4];
#pragma unroll
  for (int rr = 0; rr < 4; ++rr) {  // rr = v1 + 2*mm
    const int row = r24::frag_row(tid, rr & 1, rr >> 1);
    row_ok[rr] = l_tile0 + row < l_valid;
#if !(EXP_R35_LEAN && (EXP_R36_HOIST || EXP_R36_MODE))
    rs[rr] = row_ok[rr] ? row_scale[row] : 0.0;
#else
    rs[rr] = 0.0;
#endif
  }
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {  // cc = v0 + 2*nn
    const int col = column0 + r24::frag_col(tid, cc & 1, cc >> 1);
    col_ok[cc] = col < nocc;
#if !(EXP_R35_LEAN && (EXP_R36_HOIST || EXP_R36_MODE))
    bs[cc] = col_ok[cc] ? b_scales[col] : 0.0;
#else
    bs[cc] = 0.0;
#endif
  }
#if EXP_R28_Q
  r28::Scale r28_row[4],r28_col[4];
#pragma unroll
  for(int i=0;i<4;++i){r28_row[i]=r29::scale_bound(r27::bits(rs[i]));r28_col[i]=r29::scale_bound(r27::bits(bs[i]));}
#endif
#if EXP_R28_Q == 5 || EXP_R28_Q == 7
  r29::Scale32 r29_row[4],r29_col[4];
#pragma unroll
  for(int i=0;i<4;++i){r29_row[i]=r29::scale32(r27::bits(rs[i]));r29_col[i]=r29::scale32(r27::bits(bs[i]));}
#endif
#if EXP_R25_MODE == 1
  r25::Sig sr[4], sc[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    sr[i] = r25::scale(rs[i]); sc[i] = r25::scale(bs[i]);
  }
#elif EXP_R25_MODE == 2 || EXP_R25_MODE == 5
  r24::FxRow fr25[4], fc25[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    fr25[i] = r24::fx_prepare(rs[i]); fc25[i] = r24::fx_prepare(bs[i]);
  }
#elif EXP_R25_MODE == 3 || EXP_R25_MODE == 4
  r25::FF fr25[4], fc25[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    fr25[i] = r25::ff_scale(rs[i]); fc25[i] = r25::ff_scale(bs[i]);
  }
#endif
#if EXP_R24_REQ == 1 || EXP_R24_REQ == 2 || EXP_R24_REQ == 3
  int er[4], ec[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    er[i] = r24::exponent_of(rs[i]);
    ec[i] = r24::exponent_of(bs[i]);
  }
#endif
#if EXP_R24_REQ == 1 || EXP_R24_REQ == 2
  // Per-tile (uniform) choice of the integer path; the FP64 fallback is a
  // separate loop, so it is never if-converted into the integer loop.
  bool ok = true;
#pragma unroll
  for (int rr = 0; rr < 4; ++rr) {
#if EXP_R24_REQ == 2
    if (row_ok[rr] && !r24::is_power_of_two(rs[rr])) ok = false;
#else
    if (row_ok[rr] && !r24::is_positive_normal(rs[rr])) ok = false;
#endif
  }
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
#if EXP_R24_REQ == 2
    if (col_ok[cc] && !r24::is_power_of_two(bs[cc])) ok = false;
#else
    if (col_ok[cc] && !r24::is_positive_normal(bs[cc])) ok = false;
#endif
  }
#pragma unroll
  for (int rr = 0; rr < 4; ++rr) {
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      if (row_ok[rr] && col_ok[cc]) {
#if EXP_R24_REQ == 2
        if (-(er[rr] + ec[cc]) < 10) ok = false;
#else
        if (!r24::fx_in_range(er[rr], ec[cc])) ok = false;
#endif
      }
    }
  }
  const bool tile_int = __syncthreads_and(ok);
#endif
#if EXP_R24_REQ == 1
  r24::FxRow fr[4], fc[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    fr[i] = r24::fx_prepare(rs[i]);
    fc[i] = r24::fx_prepare(bs[i]);
  }
#endif

#if EXP_R24_REQ == 1 || EXP_R24_REQ == 2
  if (tile_int) {
#endif
#if EXP_R35_LEAN && EXP_R40_SHIFT
  {
    // r40 (research_r40/r40_shift.cuh): power-of-two scales.  Each output is a rounding
    // shift of R by s = -(e_r + e_c) bits (an exact left shift when s <= 0) on one
    // branch-free path; a row or column outside the tile carries r40::kOut and gives 0.
    // A thread with a valid scale that is not a positive-normal power of two takes the
    // bit-exact legacy path (parked accumulators, rolled loop); never with the r39 quantizer.
    int xr[4], xc[4];
    bool p2 = true;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned long long rb = r40::bits(rs[i]), cb = r40::bits(bs[i]);
      if (row_ok[i]) p2 = p2 && r40::pow2_normal(rb);
      if (col_ok[i]) p2 = p2 && r40::pow2_normal(cb);
      xr[i] = row_ok[i] ? r40::row_part(rb) : r40::kOut;
      xc[i] = col_ok[i] ? r40::col_part(cb) : r40::kOut;
    }
    if (p2) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {  // k = v1 + 2*mm + 4*nn; pair (2k, 2k+1) differs in v0
        const int v1 = k & 1, mm = (k >> 1) & 1, nn = k >> 2;
        const int rr = v1 + 2 * mm, c0 = 2 * nn, c1 = 2 * nn + 1;
        const long long R0 = acc_register(2 * k), R1 = acc_register(2 * k + 1);
        const long long q0 = r40::requant<EXP_R40_SHIFT>(R0, xr[rr] + xc[c0]);
        const long long q1 = r40::requant<EXP_R40_SHIFT>(R1, xr[rr] + xc[c1]);
        r24_store_pair(stage, r24::stage_pair_offset(tid, v1, mm, nn), q0, q1);
      }
    } else {
      long long* const park = const_cast<long long*>(acc_smem) + tid;
#pragma unroll
      for (int k = 0; k < 16; ++k) park[k * kThreads] = acc_register(k);
#pragma unroll 1
      for (int k = 0; k < 8; ++k) {
        const int v1 = k & 1, mm = (k >> 1) & 1, nn = k >> 2;
        const int row = r24::frag_row(tid, v1, mm);
        const int col0 = column0 + r24::frag_col(tid, 0, nn), col1 = col0 + 1;
        const bool r_ok = l_tile0 + row < l_valid;
        const long long R0 = park[(2 * k) * kThreads], R1 = park[(2 * k + 1) * kThreads];
        const unsigned long long rbits = r27::bits(r_ok ? row_scale[row] : 0.0);
        long long q0 = 0, q1 = 0;
        if (r_ok && col0 < nocc) q0 = r33::ordered(R0, rbits, r27::bits(b_scales[col0]));
        if (r_ok && col1 < nocc) q1 = r33::ordered(R1, rbits, r27::bits(b_scales[col1]));
        r24_store_pair(stage, r24::stage_pair_offset(tid, v1, mm, nn), q0, q1);
      }
    }
  }
#elif EXP_R35_LEAN
  {
    // r35 (research_r35/r35_integer.cuh): per-thread uniform lean fixed-point path.
    // All eight scales decoded once; invalid rows/columns get m11 = 0 and a valid
    // exponent, so every output of the fast loop is branch-free and select-free.
    r35::Scale dr[4], dc[4];
    bool okay = true, any_row = false, any_col = false;
    int er_min = 4096, er_max = -4096, ec_min = 4096, ec_max = -4096;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#if EXP_R36_MODE == 1
      dr[i] = r35::Scale{1ULL << 63, -20, 1u}; dc[i] = r35::Scale{1ULL << 63, 0, 1u};  // timing-only
#elif EXP_R36_MODE == 2
      dr[i] = r35::Scale{0xB504F333F9DE6484ULL, -18, 1u}; dc[i] = r35::Scale{0xA000000000000000ULL, -16, 1u};  // timing-only, s = 32
#elif EXP_R36_HOIST
      dr[i] = r36_rows[r24::frag_row(tid, i & 1, i >> 1)];
      dc[i] = r36_cols[r24::frag_col(tid, i & 1, i >> 1)];
#else
      dr[i] = r35::decode(rs[i]);
      dc[i] = r35::decode(bs[i]);
#endif
      if (row_ok[i]) { okay = okay && dr[i].ok != 0u; er_min = min(er_min, dr[i].e); er_max = max(er_max, dr[i].e); any_row = true; }
      if (col_ok[i]) { okay = okay && dc[i].ok != 0u; ec_min = min(ec_min, dc[i].e); ec_max = max(ec_max, dc[i].e); any_col = true; }
    }
    const int s_min = -2 - er_max - ec_max, s_max = -2 - er_min - ec_min;
#if EXP_R36_MODE
    const bool fast = true; (void)okay; (void)any_row; (void)any_col; (void)s_min; (void)s_max;
#elif EXP_R37_FULL
    // r37: variant A (hi3 products) for s in [2,63]; variant B (exact 128-bit product and shift)
    // for any s in [-40,63]; threads without a single valid output store zeros directly.
    const bool fastA = okay && any_row && any_col && s_min >= 2 && s_max <= 63;
    const bool fast = okay && any_row && any_col && s_min >= -40 && s_max <= 63;
#else
    const bool fast = okay && any_row && any_col && s_min >= 2 && s_max <= 63;
#endif
#if EXP_R37_FULL
    if (!(any_row && any_col)) {
#pragma unroll
      for (int k = 0; k < 8; ++k) r24_store_pair(stage, r24::stage_pair_offset(tid, k & 1, (k >> 1) & 1, k >> 2), 0, 0);
    } else
#endif
    if (fast) {
      int sr[4], sc[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (!row_ok[i]) { dr[i].m11 = 0ULL; dr[i].e = er_min; }
        if (!col_ok[i]) { dc[i].m11 = 0ULL; dc[i].e = ec_min; }
        sr[i] = -2 - dr[i].e;
        sc[i] = -dc[i].e;
      }
#if EXP_R35_PHASED
      long long qv[16];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int v1 = k & 1, mm = (k >> 1) & 1, nn = k >> 2;
        const int rr = v1 + 2 * mm, c0 = 2 * nn, c1 = 2 * nn + 1;
#if EXP_R31_DIRECT
        const long long R0 = acc_register(2 * k), R1 = acc_register(2 * k + 1);
#else
        const long long R0 = acc_smem[(2 * k) * kThreads + tid];
        const long long R1 = acc_smem[(2 * k + 1) * kThreads + tid];
#endif
        qv[2 * k] = r35::requant<EXP_R35_ROUND, EXP_R35_EXACT_HIGH>(R0, dr[rr].m11, dc[c0].m11, sr[rr] + sc[c0]);
        qv[2 * k + 1] = r35::requant<EXP_R35_ROUND, EXP_R35_EXACT_HIGH>(R1, dr[rr].m11, dc[c1].m11, sr[rr] + sc[c1]);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int v1 = k & 1, mm = (k >> 1) & 1, nn = k >> 2;
        r24_store_pair(stage, r24::stage_pair_offset(tid, v1, mm, nn), qv[2 * k], qv[2 * k + 1]);
      }
#else
#if EXP_R37_FULL
      if (fastA) {
#endif
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int v1 = k & 1, mm = (k >> 1) & 1, nn = k >> 2;
        const int rr = v1 + 2 * mm, c0 = 2 * nn, c1 = 2 * nn + 1;
#if EXP_R31_DIRECT
        const long long R0 = acc_register(2 * k), R1 = acc_register(2 * k + 1);
#else
        const long long R0 = acc_smem[(2 * k) * kThreads + tid];
        const long long R1 = acc_smem[(2 * k + 1) * kThreads + tid];
#endif
#if EXP_R36_MODE == 1
        const long long q0 = R0 >> 20, q1 = R1 >> 20; (void)rr; (void)c0; (void)c1;
#else
        const long long q0 = r35::requant<EXP_R35_ROUND, EXP_R35_EXACT_HIGH>(R0, dr[rr].m11, dc[c0].m11, sr[rr] + sc[c0]);
        const long long q1 = r35::requant<EXP_R35_ROUND, EXP_R35_EXACT_HIGH>(R1, dr[rr].m11, dc[c1].m11, sr[rr] + sc[c1]);
#endif
        r24_store_pair(stage, r24::stage_pair_offset(tid, v1, mm, nn), q0, q1);
      }
#if EXP_R37_FULL
      } else {
        // Variant B (uncommon: some s <= 1): exact 128-bit product and 128-bit shift.
        // Rolled loop over parked accumulators keeps the code small; the 4+4 scale
        // operands are picked with selects, never with dynamically indexed registers.
        long long* const park = const_cast<long long*>(acc_smem) + tid;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
#if EXP_R31_DIRECT
          park[k * kThreads] = acc_register(k);
#else
          park[k * kThreads] = acc_smem[k * kThreads + tid];
#endif
        }
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
          const int v1 = k & 1, mm = (k >> 1) & 1, nn = k >> 2;
          const int rr = v1 + 2 * mm, c0 = 2 * nn, c1 = 2 * nn + 1;
          const unsigned long long mr = rr == 0 ? dr[0].m11 : rr == 1 ? dr[1].m11 : rr == 2 ? dr[2].m11 : dr[3].m11;
          const int srr = rr == 0 ? sr[0] : rr == 1 ? sr[1] : rr == 2 ? sr[2] : sr[3];
          const unsigned long long mc0 = nn ? dc[2].m11 : dc[0].m11, mc1 = nn ? dc[3].m11 : dc[1].m11;
          const int sc0 = nn ? sc[2] : sc[0], sc1 = nn ? sc[3] : sc[1];
          const long long R0 = park[(2 * k) * kThreads], R1 = park[(2 * k + 1) * kThreads];
          const long long q0 = r37::requant<EXP_R35_ROUND>(R0, mr, mc0, srr + sc0);
          const long long q1 = r37::requant<EXP_R35_ROUND>(R1, mr, mc1, srr + sc1);
          r24_store_pair(stage, r24::stage_pair_offset(tid, v1, mm, nn), q0, q1);
        }
      }
#endif  // EXP_R37_FULL
#endif  // EXP_R35_PHASED
    } else {
      // Out-of-domain scales (zero, subnormal, inf/NaN, shift outside [2, 63]):
      // bit-exact legacy ordered rounding per output (cold, rare).
#if EXP_R35_LEAN && (EXP_R36_HOIST || EXP_R36_MODE)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        rs[i] = row_ok[i] ? row_scale[r24::frag_row(tid, i & 1, i >> 1)] : 0.0;
        bs[i] = col_ok[i] ? b_scales[column0 + r24::frag_col(tid, i & 1, i >> 1)] : 0.0;
      }
#endif
#if EXP_R36_COMPACT
      // Park this thread's sixteen accumulators in the retired A tile and run one
      // rolled loop (no dynamically indexed registers, one cold call site).
      long long* const park = const_cast<long long*>(acc_smem) + tid;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
#if EXP_R31_DIRECT
        park[k * kThreads] = acc_register(k);
#else
        park[k * kThreads] = acc_smem[k * kThreads + tid];
#endif
      }
#pragma unroll 1
      for (int k = 0; k < 8; ++k) {
        const int v1 = k & 1, mm = (k >> 1) & 1, nn = k >> 2;
        const int row = r24::frag_row(tid, v1, mm);
        const int col0 = column0 + r24::frag_col(tid, 0, nn), col1 = col0 + 1;
        const bool r_ok = l_tile0 + row < l_valid;
        const long long R0 = park[(2 * k) * kThreads], R1 = park[(2 * k + 1) * kThreads];
        const unsigned long long rbits = r27::bits(r_ok ? row_scale[row] : 0.0);
        long long q0 = 0, q1 = 0;
        if (r_ok && col0 < nocc) q0 = r33::ordered(R0, rbits, r27::bits(b_scales[col0]));
        if (r_ok && col1 < nocc) q1 = r33::ordered(R1, rbits, r27::bits(b_scales[col1]));
        r24_store_pair(stage, r24::stage_pair_offset(tid, v1, mm, nn), q0, q1);
      }
#else
      // Fully unrolled so no array is indexed dynamically (a rolled loop spilled the accumulators to the stack).
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int v1 = k & 1, mm = (k >> 1) & 1, nn = k >> 2;
        const int rr = v1 + 2 * mm, c0 = 2 * nn, c1 = 2 * nn + 1;
#if EXP_R31_DIRECT
        const long long R0 = acc_register(2 * k), R1 = acc_register(2 * k + 1);
#else
        const long long R0 = acc_smem[(2 * k) * kThreads + tid];
        const long long R1 = acc_smem[(2 * k + 1) * kThreads + tid];
#endif
        long long q0 = 0, q1 = 0;
        if (row_ok[rr] && col_ok[c0]) q0 = r33::ordered(R0, r27::bits(rs[rr]), r27::bits(bs[c0]));
        if (row_ok[rr] && col_ok[c1]) q1 = r33::ordered(R1, r27::bits(rs[rr]), r27::bits(bs[c1]));
        r24_store_pair(stage, r24::stage_pair_offset(tid, v1, mm, nn), q0, q1);
      }
#endif  // EXP_R36_COMPACT
    }
  }
#else  // EXP_R35_LEAN
#pragma unroll
    for (int k = 0; k < 8; ++k) {  // k = v1 + 2*mm + 4*nn; pair (2k, 2k+1) differs in v0
      const int v1 = k & 1, mm = (k >> 1) & 1, nn = k >> 2;
      const int rr = v1 + 2 * mm, c0 = 2 * nn, c1 = 2 * nn + 1;
#if EXP_R31_DIRECT
      const long long R0 = acc_register(2*k), R1 = acc_register(2*k+1);
#else
      const long long R0 = acc_smem[(2 * k) * kThreads + tid];
      const long long R1 = acc_smem[(2 * k + 1) * kThreads + tid];
#endif
      long long q0 = 0, q1 = 0;
#if EXP_R25_MODE
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int cc = c0 + j;
        const long long R = j ? R1 : R0;
        long long q = 0;
        bool pending = false;
        if (row_ok[rr] && col_ok[cc]) {
#if EXP_R28_Q == 16
          q=r33::zero_fast(R,r28_row[rr],r28_col[cc]);
#elif EXP_R28_Q == 17
          q=r33::rne64<false>(R,r28_row[rr],r28_col[cc]);
#elif EXP_R28_Q == 18
          q=r33::rne32(R,r28_row[rr],r28_col[cc]);
#elif EXP_R28_Q == 19
#if EXP_R33_QUEUE
          const auto p=r33::probe(R,r28_row[rr],r28_col[cc]);q=p.q;pending=p.pending;
#else
          q=r33::exact(R,r28_row[rr],r28_col[cc]);
#endif
#elif EXP_R28_Q == 20
          q=r33::rne64<true>(R,r28_row[rr],r28_col[cc]);
#elif EXP_R28_Q == 21
          q=r33::signed_rne(R,r28_row[rr],r28_col[cc]);
#elif EXP_R28_Q == 10
          q=r31::exact3(R,r28_row[rr],r28_col[cc]);
#elif EXP_R28_Q == 11
          q=r31::fast3(R,r28_row[rr],r28_col[cc]);
#elif EXP_R28_Q == 8
          q=r30::wide(R,r28_row[rr],r28_col[cc]);
#elif EXP_R28_Q == 9
          q=r30::narrow(R,r28_row[rr],r28_col[cc]);
#elif EXP_R28_Q == 4
          q=r29::bounded(R,r28_row[rr],r28_col[cc]);
#elif EXP_R28_Q == 5
          q=r29::m32(R,r29_row[rr],r29_col[cc],true);
#elif EXP_R28_Q == 6
          q=r29::c32(R,r28_row[rr],r28_col[cc]);
#elif EXP_R28_Q == 7
          q=r29::m32(R,r29_row[rr],r29_col[cc],false);
#elif EXP_R28_Q == 1
          q=r28::exact(R,r28_row[rr],r28_col[cc]);
#elif EXP_R28_Q == 2
          q=r28::guarded(R,r28_row[rr],r28_col[cc]);
#elif EXP_R28_Q == 3
          q=r28::fast(R,r28_row[rr],r28_col[cc]);
#elif EXP_R27_MODE == 1
          q = r27::requant_exact(R, r27::bits(rs[rr]), r27::bits(bs[cc]));
#elif EXP_R25_MODE == 1
          q = r25::soft(R, sr[rr], sc[cc]);
#elif EXP_R25_MODE == 2 || EXP_R25_MODE == 5
          if (r24::is_positive_normal(rs[rr]) && r24::is_positive_normal(bs[cc]) &&
              r24::fx_in_range(fr25[rr].e, fc25[cc].e)) {
#if EXP_R25_MODE == 2
            q = r24::fx_requant(R, fr25[rr], fc25[cc]);
#else
            const auto M = r24::umulhi(fr25[rr].m11, fc25[cc].m11);
            const auto u = static_cast<unsigned long long>(R < 0 ? -R : R);
            const int g = 62 - (fr25[rr].e + fc25[cc].e) - 65;
            const auto qa = ((r24::umulhi(u, M) >> g) + 1) >> 1;
            q = R < 0 ? -static_cast<long long>(qa) : static_cast<long long>(qa);
#endif
          } else {
            // Entirely integer fallback for out-of-range scale products.
#if EXP_R27_MODE
            q = r27::requant_exact(R, r27::bits(rs[rr]), r27::bits(bs[cc]));
#else
            q = r25::soft(R, r25::scale(rs[rr]), r25::scale(bs[cc]));
#endif
          }
#elif EXP_R25_MODE == 3
          q = r25::compensated(R, fr25[rr], fc25[cc]);
#elif EXP_R25_MODE == 4
          q = r25::single(R, fr25[rr], fc25[cc]);
#elif EXP_R25_MODE == 9
          q = R >> 20;
#endif
        }
#if EXP_R33_QUEUE
        q=r33::enqueue(queue,pending,q,R,r28_row[rr].raw,r28_col[cc].raw,
                       r24::stage_pair_offset(tid,v1,mm,nn)+j);
#endif
        if (j) q1 = q; else q0 = q;
      }
#elif EXP_R24_REQ == 0
      if (row_ok[rr] && col_ok[c0]) q0 = r24_fp64(R0, rs[rr], bs[c0]);
      if (row_ok[rr] && col_ok[c1]) q1 = r24_fp64(R1, rs[rr], bs[c1]);
#elif EXP_R24_REQ == 9
      if (row_ok[rr] && col_ok[c0]) q0 = R0 >> 20;
      if (row_ok[rr] && col_ok[c1]) q1 = R1 >> 20;
#elif EXP_R24_REQ == 3
      int s0 = -(er[rr] + ec[c0]), s1 = -(er[rr] + ec[c1]);
      s0 = s0 < 10 ? 10 : (s0 > 61 ? 61 : s0);
      s1 = s1 < 10 ? 10 : (s1 > 61 ? 61 : s1);
#if EXP_R24_I2F53
      if (row_ok[rr] && col_ok[c0]) q0 = r24::rne_shift_i2f53(R0, s0);
      if (row_ok[rr] && col_ok[c1]) q1 = r24::rne_shift_i2f53(R1, s1);
#else
      if (row_ok[rr] && col_ok[c0]) q0 = r24::rne_shift(R0, s0);
      if (row_ok[rr] && col_ok[c1]) q1 = r24::rne_shift(R1, s1);
#endif
#elif EXP_R24_REQ == 2
      int s0 = -(er[rr] + ec[c0]), s1 = -(er[rr] + ec[c1]);
      s0 = s0 > 61 ? 61 : s0;
      s1 = s1 > 61 ? 61 : s1;
      if (row_ok[rr] && col_ok[c0]) q0 = r24::rne_shift_i2f53(R0, s0);
      if (row_ok[rr] && col_ok[c1]) q1 = r24::rne_shift_i2f53(R1, s1);
#elif EXP_R24_REQ == 1
      if (row_ok[rr] && col_ok[c0]) q0 = r24::fx_requant(R0, fr[rr], fc[c0]);
      if (row_ok[rr] && col_ok[c1]) q1 = r24::fx_requant(R1, fr[rr], fc[c1]);
#else
#error "unknown EXP_R24_REQ"
#endif
      r24_store_pair(stage, r24::stage_pair_offset(tid, v1, mm, nn), q0, q1);
    }
#endif  // EXP_R35_LEAN
#if EXP_R24_REQ == 1 || EXP_R24_REQ == 2
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int v1 = k & 1, mm = (k >> 1) & 1, nn = k >> 2;
      const int rr = v1 + 2 * mm, c0 = 2 * nn, c1 = 2 * nn + 1;
#if EXP_R31_DIRECT
      const long long R0 = acc_register(2*k), R1 = acc_register(2*k+1);
#else
      const long long R0 = acc_smem[(2 * k) * kThreads + tid];
      const long long R1 = acc_smem[(2 * k + 1) * kThreads + tid];
#endif
      long long q0 = 0, q1 = 0;
      if (row_ok[rr] && col_ok[c0]) q0 = r24_fp64(R0, rs[rr], bs[c0]);
      if (row_ok[rr] && col_ok[c1]) q1 = r24_fp64(R1, rs[rr], bs[c1]);
      r24_store_pair(stage, r24::stage_pair_offset(tid, v1, mm, nn), q0, q1);
    }
  }
#endif
  __syncthreads();
#if EXP_R33_QUEUE
  r33::drain(queue,stage);
  __syncthreads();
#endif
  g1_tridir_staged_copy_out(stage, output_codes, column0, tile_mu, l_tile0, l_valid, nocc,
                            padded_nocc, output_kp, output_plane R44_LIVE_ARG);
}
#endif  // EXP_R24_CLEAN

#if EXP_EPI_ILP
// Two-phase copy of g1_tridir_staged_epilogue (OURS only): the sixteen
// independent int64 -> double -> scaled -> rounded chains are issued first,
// with no shared stores between them, so ptxas interleaves the FP64
// latencies; the digit splits and staged stores then run as before.
__device__ __noinline__ void g1_tridir_staged_epilogue_ilp(
    uint8_t* __restrict__ stage, const long long* __restrict__ acc_smem,
    const uint16_t* __restrict__ coord_smem,
    const double* __restrict__ row_scale, const double* __restrict__ b_scales,
    int8_t* output_codes, int row0, int column0, int tile_mu, int l_span_pad,
    int l_valid, int nocc, int padded_nocc, int output_kp, long long output_plane,
    double weight4) {
  constexpr int kStagePlane = kTileM * kTileN;
  constexpr int kAccumulators = 16;
  const int tid = static_cast<int>(threadIdx.x);
  const int l_tile0 = row0 - tile_mu * l_span_pad;
  long long q[kAccumulators];
  int rr[kAccumulators], cc[kAccumulators];
#pragma unroll
  for (int index = 0; index < kAccumulators; ++index) {
    const int w = coord_smem[index * kThreads + tid];
    rr[index] = w >> 8;
    cc[index] = w & 255;
    q[index] = 0;
    if (l_tile0 + rr[index] < l_valid && column0 + cc[index] < nocc) {
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
      const double contraction = int8dfk_exp::ll2d(acc_smem[index * kThreads + tid]);
#else
      const double contraction = weight4 * int8dfk_exp::ll2d(acc_smem[index * kThreads + tid]);
#endif
      const double value = contraction * row_scale[rr[index]] * b_scales[column0 + cc[index]];
      q[index] = int8dfk_exp::rne_ll(value);
    }
  }
#pragma unroll
  for (int index = 0; index < kAccumulators; index += 2) {
    const int r0 = rr[index], c0 = cc[index], r1 = rr[index + 1], c1 = cc[index + 1];
    const unsigned long long y0 = static_cast<unsigned long long>(q[index]) + 0x8080808080ull;
    const unsigned long long y1 = static_cast<unsigned long long>(q[index + 1]) + 0x8080808080ull;
    const uint32_t lo0 = static_cast<uint32_t>(y0) ^ 0x80808080u;
    const uint32_t lo1 = static_cast<uint32_t>(y1) ^ 0x80808080u;
    const uint32_t hi0 = static_cast<uint32_t>(y0 >> 32) ^ 0x80u;
    const uint32_t hi1 = static_cast<uint32_t>(y1 >> 32) ^ 0x80u;
    if (r0 == r1 && c1 == c0 + 1 && (c0 & 1) == 0) {
      uint8_t* const p = stage + int8dfk_exp::stage_offset(r0, c0);
      *reinterpret_cast<uint16_t*>(p + 0 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0040));
      *reinterpret_cast<uint16_t*>(p + 1 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0051));
      *reinterpret_cast<uint16_t*>(p + 2 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0062));
      *reinterpret_cast<uint16_t*>(p + 3 * kStagePlane) = static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0073));
      *reinterpret_cast<uint16_t*>(p + 4 * kStagePlane) = static_cast<uint16_t>(__byte_perm(hi0, hi1, 0x0040));
    } else {
      uint8_t* const p0 = stage + int8dfk_exp::stage_offset(r0, c0);
      uint8_t* const p1 = stage + int8dfk_exp::stage_offset(r1, c1);
      p0[0 * kStagePlane] = static_cast<uint8_t>(lo0);
      p0[1 * kStagePlane] = static_cast<uint8_t>(lo0 >> 8);
      p0[2 * kStagePlane] = static_cast<uint8_t>(lo0 >> 16);
      p0[3 * kStagePlane] = static_cast<uint8_t>(lo0 >> 24);
      p0[4 * kStagePlane] = static_cast<uint8_t>(hi0);
      p1[0 * kStagePlane] = static_cast<uint8_t>(lo1);
      p1[1 * kStagePlane] = static_cast<uint8_t>(lo1 >> 8);
      p1[2 * kStagePlane] = static_cast<uint8_t>(lo1 >> 16);
      p1[3 * kStagePlane] = static_cast<uint8_t>(lo1 >> 24);
      p1[4 * kStagePlane] = static_cast<uint8_t>(hi1);
    }
  }
  __syncthreads();
  g1_tridir_staged_copy_out(stage, output_codes, column0, tile_mu, l_tile0, l_valid, nocc,
                            padded_nocc, output_kp, output_plane);
}
#endif
#endif


#if EXP_LDSM
#if EXP_ZSTATS
#error "EXP_LDSM stages operands in its own layout; EXP_ZSTATS reads the pitched one"
#endif
#if !(INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 3 && \
      INT8DFK_SM120_G1_DENSE_TMA && \
      INT8DFK_SM120_G1_EXPERIMENT_MMA_LAYOUT == 0)
#error "EXP_LDSM is written for the V42 TRIDIR path (64x32x64, four warps, bounded INT64 radix)"
#endif
namespace ldsm {
// Byte offset of 16-byte chunk `chunk` (8 rows m) of K-pair row `kpair`
// inside one staged A digit plane (32 x 128 bytes, xor-swizzled).
CUTE_DEVICE int a_offset(int kpair, int chunk) {
  return kpair * 128 + ((chunk ^ (kpair & 7)) << 4);
}
// Byte offset of 16-byte chunk `chunk` (16 values of K) of row n inside one
// staged B digit plane (32 x 64 bytes, xor-swizzled).
CUTE_DEVICE int b_offset(int n, int chunk) {
  return n * 64 + ((chunk ^ ((n >> 1) & 3)) << 4);
}
}  // namespace ldsm
#if EXP_R20_AMN
namespace ldsm {
CUTE_DEVICE int mn_a_offset(int k, int l_chunk) {
#if EXP_R20_ASWIZZLE
  l_chunk ^= (k >> 1) & 3;
#endif
  return k * kTileM + (l_chunk << 4);
}
}  // namespace ldsm
#endif
#if EXP_BTMA
namespace ldsm {
// TMA writes B with CU_TENSOR_MAP_SWIZZLE_64B: 16-byte chunk bits 4-5 are xored
// with *absolute* shared-address bits 7-8.  Every B plane is 128-byte aligned and
// 2048 bytes long, so all planes share base bits 7-8; fold them into the row term.
CUTE_DEVICE int b_offset_at(const int8_t* plane, int n, int chunk) {
  const int base = static_cast<int>(
      (static_cast<uint32_t>(__cvta_generic_to_shared(plane)) >> 7) & 3u);
  return n * 64 + ((chunk ^ (((n >> 1) + base) & 3)) << 4);
}
}  // namespace ldsm
#define LDSM_B_OFFSET(plane, n, chunk) ldsm::b_offset_at((plane), (n), (chunk))
#else
#define LDSM_B_OFFSET(plane, n, chunk) ldsm::b_offset((n), (chunk))
#endif
// Order of the four 8x8 matrices in the B ldmatrix.x4.  EXP_LDSM_BORDER=1
// returns {b0,b1} of N atom 0 in registers 0,1 and of atom 1 in 2,3, the
// adjacent pairs mma.sync wants, so no register copies precede the MMAs.
// 0 keeps the first measured order (atom-major) for reproducibility.
#if EXP_LDSM_BORDER
#define LDSM_B_ROW(mi) (16 * ((mi) >> 1))
#define LDSM_B_CHUNK(mi) ((mi) & 1)
#define LDSM_B_LO(nn) (2 * (nn))
#define LDSM_B_HI(nn) (2 * (nn) + 1)
#else
#define LDSM_B_ROW(mi) (16 * ((mi) & 1))
#define LDSM_B_CHUNK(mi) ((mi) >> 1)
#define LDSM_B_LO(nn) (nn)
#define LDSM_B_HI(nn) ((nn) + 2)
#endif
static_assert(kTileM * kTridirAPitch >= 32 * 128,
              "an A digit plane must hold 32 K-pair rows of 128 bytes");
static_assert(kTileN * kTridirBPitch >= 32 * 64,
              "a B digit plane must hold 32 rows of 64 bytes");
static_assert((kTileM * kTridirAPitch) % 128 == 0 &&
              (kTileN * kTridirBPitch) % 128 == 0,
              "digit planes keep 128-byte alignment");
#endif

// Recompute row metadata on every G1 invocation, inside the complete K timer.
// Reuse storage only; never reuse a C_occ-dependent scale across K calls.
#if EXP_R28_CACHE
namespace r28_workspace {
__global__ void prepare_scale_device(const double* a,const double* base,
    const double* weights,double* result,int rows,int l_span,int valid,unsigned span_magic) {
  const unsigned row=blockIdx.x*blockDim.x+threadIdx.x;
  if(row>=static_cast<unsigned>(rows))return;
  const unsigned mu=r28::index_quotient(row,static_cast<unsigned>(l_span),span_magic);
  const unsigned l=row-mu*static_cast<unsigned>(l_span);
  unsigned long long raw=0;
  if(l<static_cast<unsigned>(valid)) {
#if EXP_R28_NR
    raw=r28::row_scale(r27::bits(a[row]),r27::bits(base[mu]),
      r27::bits(weights[kMaxDiagonal]),INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE!=0);
#else
    raw=r27::row_scale(r27::bits(a[row]),r27::bits(base[mu]),
      r27::bits(weights[kMaxDiagonal]),INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE!=0);
#endif
  }
  result[row]=r27::metadata(raw);
}
struct State {
  double* pointer=nullptr;
  size_t capacity=0;
  cudaEvent_t last=nullptr;
  bool recorded=false;
  ~State(){if(pointer)cudaFree(pointer);if(last)cudaEventDestroy(last);}
};
State& state(){static thread_local State value;return value;}
cudaError_t prepare(cudaStream_t stream,const double* a,const double* base,
    const double* weights,int rows,int span,int valid,unsigned span_magic,
    const double** result) {
  State& s=state();
  cudaError_t status;
  if(!s.last){status=cudaEventCreateWithFlags(&s.last,cudaEventDisableTiming);if(status!=cudaSuccess)return status;}
  if(s.recorded){status=cudaStreamWaitEvent(stream,s.last,0);if(status!=cudaSuccess)return status;}
  const size_t need=static_cast<size_t>(rows)*sizeof(double);
  if(need>s.capacity) {
    double* next=nullptr;
    status=cudaMallocAsync(&next,need,stream);if(status!=cudaSuccess)return status;
    if(s.pointer){status=cudaFreeAsync(s.pointer,stream);if(status!=cudaSuccess){cudaFreeAsync(next,stream);return status;}}
    s.pointer=next;s.capacity=need;
  }
  prepare_scale_device<<<(static_cast<unsigned>(rows)+255)/256,256,0,stream>>>(
      a,base,weights,s.pointer,rows,span,valid,span_magic);
  *result=s.pointer;
  return cudaPeekAtLastError();
}
cudaError_t finish(cudaStream_t stream){
  State& s=state();const cudaError_t status=cudaEventRecord(s.last,stream);
  if(status==cudaSuccess)s.recorded=true;return status;
}
} // namespace r28_workspace
#endif
#if EXP_R41_X8
#if !(EXP_R28_CACHE && EXP_R24_HOIST && EXP_R24_CLEAN && EXP_R35_LEAN && EXP_R31_DIRECT && EXP_R40_SHIFT == 1)
#error "r41 x8 epilogue: r40 half-up shift base with prepared row scales"
#endif
// r41 (research_r41/): int16 exponent parts of the power-of-two G1 scales, prepared once per launch.
namespace r41_workspace {
// A positive-normal power of two has parts in [-1024, 1022]; kInvalid + (-1024) >= 63, so an invalid part
// makes the shift count saturate at 63 and the output exactly 0.
constexpr int kInvalid = 8192;
__global__ void prepare_parts_device(const double* __restrict__ row_scale,
    const double* __restrict__ b_scales, short* __restrict__ row_part,
    short* __restrict__ col_part, int* bad, int rows, int l_span, int valid,
    unsigned span_magic, int nao, int nocc, int njp) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < static_cast<unsigned>(rows)) {
    const unsigned mu = r28::index_quotient(index, static_cast<unsigned>(l_span), span_magic);
    const unsigned l = index - mu * static_cast<unsigned>(l_span);
    int part = kInvalid;
    if (mu < static_cast<unsigned>(nao) && l < static_cast<unsigned>(valid)) {
      const unsigned long long b = r40::bits(row_scale[index]);
      if (b != 0ULL) {   // +0 scale: every output of the row is 0, same as the FP64 product
        if (r40::pow2_normal(b)) part = r40::row_part(b); else *bad = 1;
      }
    }
    row_part[index] = static_cast<short>(part);
  }
  if (index < static_cast<unsigned>(njp)) {
    int part = kInvalid;
    if (index < static_cast<unsigned>(nocc)) {
      const unsigned long long b = r40::bits(b_scales[index]);
      if (b != 0ULL) {
        if (r40::pow2_normal(b)) part = r40::col_part(b); else *bad = 1;
      }
    }
    col_part[index] = static_cast<short>(part);
  }
}
struct State {
  short* pointer=nullptr;
  size_t capacity=0;
  cudaEvent_t last=nullptr;
  bool recorded=false;
  ~State(){if(pointer)cudaFree(pointer);if(last)cudaEventDestroy(last);}
};
State& state(){static thread_local State value;return value;}
cudaError_t prepare(cudaStream_t stream,const double* row_scale,const double* b_scales,
    int rows,int span,int valid,unsigned span_magic,int nao,int nocc,int njp,
    const short** row_part,const short** col_part,const int** bad) {
  State& s=state();
  cudaError_t status;
  if(!s.last){status=cudaEventCreateWithFlags(&s.last,cudaEventDisableTiming);if(status!=cudaSuccess)return status;}
  if(s.recorded){status=cudaStreamWaitEvent(stream,s.last,0);if(status!=cudaSuccess)return status;}
  // offsets in int16 elements; every region starts on a 64-byte boundary
  const size_t col_offset=(static_cast<size_t>(rows)+31)&~size_t{31};
  const size_t bad_offset=col_offset+((static_cast<size_t>(njp)+31)&~size_t{31});
  const size_t need=(bad_offset+32)*sizeof(short);
  if(need>s.capacity) {
    short* next=nullptr;
    status=cudaMallocAsync(&next,need,stream);if(status!=cudaSuccess)return status;
    if(s.pointer){status=cudaFreeAsync(s.pointer,stream);if(status!=cudaSuccess){cudaFreeAsync(next,stream);return status;}}
    s.pointer=next;s.capacity=need;
  }
  int* const flag=reinterpret_cast<int*>(s.pointer+bad_offset);
  status=cudaMemsetAsync(flag,0,sizeof(int),stream);if(status!=cudaSuccess)return status;
  const unsigned count=static_cast<unsigned>(rows>njp?rows:njp);
  prepare_parts_device<<<(count+255)/256,256,0,stream>>>(row_scale,b_scales,s.pointer,
      s.pointer+col_offset,flag,rows,span,valid,span_magic,nao,nocc,njp);
  *row_part=s.pointer;*col_part=s.pointer+col_offset;*bad=flag;
  return cudaPeekAtLastError();
}
cudaError_t finish(cudaStream_t stream){
  State& s=state();const cudaError_t status=cudaEventRecord(s.last,stream);
  if(status==cudaSuccess)s.recorded=true;return status;
}
} // namespace r41_workspace
#endif
#if EXP_R49_FIX
#if !(EXP_R28_CACHE && EXP_R41_X8)
#error "r49: prepared row scales and x8 exponent parts"
#endif
// r49 (research_r49/): one kernel per launch = r28 row scales + r41 int16 exponent parts + minimal padding
// clear.  Values are those of prepare_scale_device / prepare_parts_device (same expressions, same inputs).
// The bad-scale flag comes from a ring of slots that are zero until used, so no per-launch memset.
namespace r49_workspace {
constexpr int kFlags = 4096;
__global__ void r49_prepare_device(const double* a,const double* base,const double* weights,
    const double* __restrict__ b_scales,double* result,short* __restrict__ row_part,
    short* __restrict__ col_part,int* bad,int rows,int l_span,int valid,unsigned span_magic,
    int nao,int nocc,int njp,unsigned main_blocks,int8dfk_exp::R49Pad pad) {
  if(blockIdx.x>=main_blocks){int8dfk_exp::r49_pad_block(pad,blockIdx.x-main_blocks);return;}
  const unsigned index=blockIdx.x*blockDim.x+threadIdx.x;
  if(index<static_cast<unsigned>(rows)) {
    const unsigned mu=r28::index_quotient(index,static_cast<unsigned>(l_span),span_magic);
    const unsigned l=index-mu*static_cast<unsigned>(l_span);
    unsigned long long raw=0;
    if(l<static_cast<unsigned>(valid)) {
#if EXP_R28_NR
      raw=r28::row_scale(r27::bits(a[index]),r27::bits(base[mu]),
        r27::bits(weights[kMaxDiagonal]),INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE!=0);
#else
      raw=r27::row_scale(r27::bits(a[index]),r27::bits(base[mu]),
        r27::bits(weights[kMaxDiagonal]),INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE!=0);
#endif
    }
    const double scale=r27::metadata(raw);
    result[index]=scale;
    int part=r41_workspace::kInvalid;
    if(mu<static_cast<unsigned>(nao)&&l<static_cast<unsigned>(valid)) {
      const unsigned long long b=r40::bits(scale);
      if(b!=0ULL) {
        if(r40::pow2_normal(b))part=r40::row_part(b);else *bad=1;
      }
    }
    row_part[index]=static_cast<short>(part);
  }
  if(index<static_cast<unsigned>(njp)) {
    int part=r41_workspace::kInvalid;
    if(index<static_cast<unsigned>(nocc)) {
      const unsigned long long b=r40::bits(b_scales[index]);
      if(b!=0ULL) {
        if(r40::pow2_normal(b))part=r40::col_part(b);else *bad=1;
      }
    }
    col_part[index]=static_cast<short>(part);
  }
}
struct State {
  double* scale=nullptr;
  size_t scale_capacity=0;
  short* parts=nullptr;
  size_t parts_capacity=0;
  int* flags=nullptr;
  int cursor=0;
  cudaEvent_t last=nullptr;
  bool recorded=false;
  ~State(){if(scale)cudaFree(scale);if(parts)cudaFree(parts);if(flags)cudaFree(flags);if(last)cudaEventDestroy(last);}
};
State& state(){static thread_local State value;return value;}
cudaError_t prepare(cudaStream_t stream,const double* a,const double* base,const double* weights,
    const double* b_scales,int rows,int span,int valid,unsigned span_magic,int nao,int nocc,int njp,
    const int8dfk_exp::R49Pad& pad,const double** scale,const short** row_part,const short** col_part,
    const int** bad) {
  State& s=state();
  cudaError_t status;
  if(!s.last){status=cudaEventCreateWithFlags(&s.last,cudaEventDisableTiming);if(status!=cudaSuccess)return status;}
  if(s.recorded){status=cudaStreamWaitEvent(stream,s.last,0);if(status!=cudaSuccess)return status;}
  const size_t scale_need=static_cast<size_t>(rows)*sizeof(double);
  if(scale_need>s.scale_capacity) {
    double* next=nullptr;
    status=cudaMallocAsync(&next,scale_need,stream);if(status!=cudaSuccess)return status;
    if(s.scale){status=cudaFreeAsync(s.scale,stream);if(status!=cudaSuccess){cudaFreeAsync(next,stream);return status;}}
    s.scale=next;s.scale_capacity=scale_need;
  }
  // offsets in int16 elements; the column parts start on a 64-byte boundary
  const size_t col_offset=(static_cast<size_t>(rows)+31)&~size_t{31};
  const size_t parts_need=(col_offset+((static_cast<size_t>(njp)+31)&~size_t{31}))*sizeof(short);
  if(parts_need>s.parts_capacity) {
    short* next=nullptr;
    status=cudaMallocAsync(&next,parts_need,stream);if(status!=cudaSuccess)return status;
    if(s.parts){status=cudaFreeAsync(s.parts,stream);if(status!=cudaSuccess){cudaFreeAsync(next,stream);return status;}}
    s.parts=next;s.parts_capacity=parts_need;
  }
  if(!s.flags) {   // once per host thread
    status=cudaMalloc(&s.flags,kFlags*sizeof(int));if(status!=cudaSuccess){s.flags=nullptr;return status;}
    status=cudaMemset(s.flags,0,kFlags*sizeof(int));if(status!=cudaSuccess)return status;
    s.cursor=0;
  }
  if(s.cursor==kFlags) {   // every launch that read a slot is ordered before this (event wait above / same stream)
    status=cudaMemsetAsync(s.flags,0,kFlags*sizeof(int),stream);if(status!=cudaSuccess)return status;
    s.cursor=0;
  }
  int* const flag=s.flags+s.cursor++;
  const unsigned count=static_cast<unsigned>(rows>njp?rows:njp);
  const unsigned main_blocks=(count+255)/256;
  r49_prepare_device<<<main_blocks+static_cast<unsigned>(pad.blocks),256,0,stream>>>(a,base,weights,b_scales,
      s.scale,s.parts,s.parts+col_offset,flag,rows,span,valid,span_magic,nao,nocc,njp,main_blocks,pad);
  *scale=s.scale;*row_part=s.parts;*col_part=s.parts+col_offset;*bad=flag;
  return cudaPeekAtLastError();
}
cudaError_t finish(cudaStream_t stream){
  State& s=state();const cudaError_t status=cudaEventRecord(s.last,stream);
  if(status==cudaSuccess)s.recorded=true;return status;
}
} // namespace r49_workspace
#endif

#if EXP_LDSM && EXP_LDSM_MINB3
__global__ __launch_bounds__(kThreads, 3)
#else
__global__ __launch_bounds__(kThreads)
#endif
void g1_sm120_tridir_device(
    const int8_t* __restrict__ triangle,
    const int* __restrict__ pair_ids,
    const int8_t* __restrict__ coefficient_codes,
    const int* __restrict__ coefficient_indices,
    const int* __restrict__ kc_off,
    const double* __restrict__ a_scales,
    const double* __restrict__ b_scales,
    const double* __restrict__ weights,
    int8_t* __restrict__ output_codes,
    const double* __restrict__ output_base,
    int nao, int l_span_pad, int l_valid,
    int nocc, int kp, int njp, int naop, int output_kp,
    int b_direct, int64_t triangle_pairs, int triangle_lstride,
    int l_begin, int b_nu_extent,
    unsigned r28_nt_recip,unsigned r28_span_recip,const double* r28_prepared_scale
#if EXP_R41_X8
    , const short* __restrict__ r41_row_part, const short* __restrict__ r41_col_part,
    const int* __restrict__ r41_bad
#endif
#if EXP_R44_LIVE
    , unsigned char* __restrict__ r44_live
#endif
#if EXP_BTMA
    , const __grid_constant__ CUtensorMap b_tma_map
    , const int* __restrict__ r55_b_ell_base
#endif
#if EXP_R21_KA
    , const int* __restrict__ a_ell_base
    , const __grid_constant__ CUtensorMap a_tma_map
#endif
    ) {
  // Keep the historical arithmetic branches readable below while selecting
  // the TRIDIR-only operand maps for every shared-to-register MMA copy.
  using SmemALayout = TridirSmemALayout;
  using SmemBLayout = TridirSmemBLayout;
#if INT8DFK_SM120_G1_DENSE_TMA
#if INT8DFK_SM120_G1_DYNAMIC_SHARED
  extern __shared__ __align__(1024) unsigned char dynamic_storage[];
  G1Sm120TridirShared& storage =
      *reinterpret_cast<G1Sm120TridirShared*>(dynamic_storage);
#else
  __shared__ G1Sm120TridirShared storage;
#endif
#else
  __shared__ G1Sm120Shared storage;
#endif
#if EXP_BTMA
#if !(EXP_LDSM && EXP_LDSM_SCHED >= 3 && EXP_LDSM_PREFETCH == 0 && INT8DFK_SM120_G1_DENSE_TMA)
#error "EXP_BTMA is written for the EXP_LDSM SCHED>=3 mainloop without register prefetch"
#endif
  __shared__ alignas(8) uint64_t btma_barrier;
  uint32_t btma_phase = 0u;
  if (threadIdx.x == 0) tma_barrier_init(&btma_barrier);
  __syncthreads();
#endif

  const int n_i_pad = nao * l_span_pad;
  const int n_m_tiles = n_i_pad / kTileM;
  const int tile_id = static_cast<int>(blockIdx.x);
#if EXP_TILE_NFAST
  // Column-fastest CTA order: the njp/kTileN CTAs that share one gathered A
  // tile (same mu, l range and K prefix) are issued back to back, so the
  // repeated A gathers hit L2 instead of DRAM and neighbouring output row
  // segments are produced together.  Each CTA computes exactly the same tile.
  const int n_n_tiles = (njp + kTileN - 1) / kTileN;
  const int m_tile = static_cast<int>(r28::index_quotient(static_cast<unsigned>(tile_id), static_cast<unsigned>(n_n_tiles),r28_nt_recip));
  const int n_tile = tile_id - m_tile * n_n_tiles;
  (void)n_m_tiles;
#else
  const int m_tile = tile_id % n_m_tiles;
  const int n_tile = tile_id / n_m_tiles;
#endif
  const int row0 = m_tile * kTileM;
  const int column0 = n_tile * kTileN;
  const int tile_mu = static_cast<int>(r28::index_quotient(static_cast<unsigned>(row0),static_cast<unsigned>(l_span_pad),r28_span_recip));
#if EXP_BTMA
  // compact shared coefficient copy -- first 64-wide tile of this mu's list (null: old layout).
  const int r55_tile_base = r55_b_ell_base ? r55_b_ell_base[tile_mu] : 0;
#endif
  const int l_tile = (row0 - tile_mu * l_span_pad) / 128;
  const int row_block = tile_mu * (l_span_pad / 128) + l_tile;
  const int active_k_blocks = kc_off
      ? kc_off[row_block + 1] - kc_off[row_block]
      : kp / kTileK;
  const int active_k_extent = min(kp, active_k_blocks * kTileK);
#if EXP_ZSTATS
  if (threadIdx.x == 0) {
    atomicAdd(&int8dfk_exp::g_zstats[13], 1ull);
    if (row0 - tile_mu * l_span_pad >= l_valid || column0 >= nocc)
      atomicAdd(&int8dfk_exp::g_zstats[12], 1ull);
  }
#endif
#if EXP_SKIP_DEAD
  // Shared G1 change (both arms): a tile whose rows all lie past l_valid (the
  // last L block) or whose columns all lie past nocc (njp padding) owns no
  // output element.  Its stores are all predicated off and its operands are
  // zero padding, yet it used to run the whole K loop.  The test is uniform
  // per CTA and precedes every barrier.
  if (row0 - tile_mu * l_span_pad >= l_valid || column0 >= nocc) return;
#endif

#if EXP_R24_HOIST && INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_SCALE_CACHE
  // r24 shared change (both arms): load and divide the 64 row scales before the
  // K loop so the global-load and FP64-divide latency overlaps the mainloop
  // instead of stalling the whole CTA after it.  Same values as below.
#if EXP_R41_X8
  // r41 (OURS only): 64 row parts, 32 column parts and the launch flag instead of 64 cached doubles.
  // The loads overlap the mainloop; the first barrier of the K loop publishes them.
  __shared__ short r41_parts[kTileM + kTileN + 8];
  static_assert(kThreads > kTileM + kTileN, "one thread per cached part and one for the flag");
  {
    const int t = static_cast<int>(threadIdx.x);
    if (t < kTileM) {
      const int cached_l = row0 + t - tile_mu * l_span_pad;
      r41_parts[t] = (tile_mu < nao && cached_l < l_valid) ? r41_row_part[row0 + t]
                                                          : static_cast<short>(r41_workspace::kInvalid);
    } else if (t < kTileM + kTileN) {
      const int col = column0 + t - kTileM;
      r41_parts[t] = col < nocc ? r41_col_part[col] : static_cast<short>(r41_workspace::kInvalid);
    } else if (t == kTileM + kTileN) {
      r41_parts[t] = static_cast<short>(*r41_bad != 0);
    }
  }
#else
  __shared__ double r24_row_scale[kTileM];
#endif
#if EXP_R36_HOIST
  __shared__ r35::Scale r36_row_dec[kTileM];
  __shared__ r35::Scale r36_col_dec[kTileN];
#endif
#if !EXP_R41_X8
  static_assert(kThreads >= kTileM, "one thread per cached row");
  if (threadIdx.x < kTileM) {
    const int local_row = static_cast<int>(threadIdx.x);
    const int cached_row = row0 + local_row;
    const int cached_mu = tile_mu;
    const int cached_l = cached_row - cached_mu * l_span_pad;
    if (cached_mu < nao && cached_l < l_valid) {
      r24_row_scale[local_row] =
#if EXP_R28_CACHE
          r28_prepared_scale[cached_row];
#elif EXP_R28_NR
          r27::metadata(r28::row_scale(
              r27::bits(a_scales[cached_row]), r27::bits(output_base[cached_mu]),
              r27::bits(weights[kMaxDiagonal]),
              INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE != 0));
#elif EXP_R27_MODE
          r27::metadata(r27::row_scale(
              r27::bits(a_scales[cached_row]), r27::bits(output_base[cached_mu]),
              r27::bits(weights[kMaxDiagonal]),
              INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE != 0));
#elif INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
          weights[kMaxDiagonal] * a_scales[cached_row] /
          output_base[cached_mu];
#else
          a_scales[cached_row] / output_base[cached_mu];
#endif
    }
  }
#endif  // !EXP_R41_X8
#if EXP_R36_HOIST
  // r36 (OURS only): the lean epilogue needs each scale as {m11, e, ok}.  Decode all
  // 64 row and 32 column scales here, where the global loads and the integer decode
  // overlap the mainloop instead of heading the epilogue's dependency chain.
  static_assert(kThreads >= kTileM + kTileN, "one thread per decoded scale");
  if (threadIdx.x < kTileM) {
    const int local_row = static_cast<int>(threadIdx.x);
    const int cached_l = row0 + local_row - tile_mu * l_span_pad;
    const bool valid = tile_mu < nao && cached_l < l_valid;
    r36_row_dec[local_row] = r35::decode(valid ? r24_row_scale[local_row] : 0.0);
  } else if (threadIdx.x < kTileM + kTileN) {
    const int local_col = static_cast<int>(threadIdx.x) - kTileM;
    const int col = column0 + local_col;
    r36_col_dec[local_col] = r35::decode(col < nocc ? b_scales[col] : 0.0);
  }
#endif
#endif
  const Sm120TiledMma tiled_mma{};
  auto thread_mma = tiled_mma.get_thread_slice(threadIdx.x);
  auto identity_c = make_identity_tensor(make_shape(Int<kTileM>{},
                                                    Int<kTileN>{}));
  auto thread_coordinates = thread_mma.partition_C(identity_c);
  auto int_accumulator = thread_mma.make_fragment_C(thread_coordinates);
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD == 2
  auto int_accumulator_secondary =
      thread_mma.make_fragment_C(thread_coordinates);
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD == 5
  auto radix_accumulator = make_fragment_like<int64_t>(int_accumulator);
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 1
  auto radix_accumulator_secondary =
      make_fragment_like<int64_t>(int_accumulator);
#elif INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 2
  auto radix_carry_accumulator =
      make_fragment_like<int32_t>(int_accumulator);
#endif
#endif
#if !(INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64)
  auto double_accumulator = make_fragment_like<double>(int_accumulator);
  clear(double_accumulator);
#endif
#if INT8DFK_SM120_OPT_VARIANT == 13
  constexpr int kIntegerAccumulationTiles = 32;
  decltype(int_accumulator) diagonal_accumulators[kMaxDiagonal + 1];
  CUTE_UNROLL
  for (int diagonal = 0; diagonal <= kMaxDiagonal; ++diagonal) {
    clear(diagonal_accumulators[diagonal]);
  }
#endif

#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD == 5 && \
    (INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES > 1 || \
     INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64)
  clear(radix_accumulator);
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 1
  clear(radix_accumulator_secondary);
#elif INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 2
  clear(radix_carry_accumulator);
#endif
#endif

#if EXP_IDX_HOIST == 2
  int v9_next_pid0 = 0, v9_next_pid1 = 0, v9_next_nu = 0;
  if (active_k_extent > 0) {
    if (pair_ids) {
      v9_next_pid0 = pair_ids[static_cast<int64_t>(tile_mu) * kp + (static_cast<int>(threadIdx.x) >> 2)];
      v9_next_pid1 = pair_ids[static_cast<int64_t>(tile_mu) * kp + ((static_cast<int>(threadIdx.x) + 128) >> 2)];
    }
    if (coefficient_indices)
      v9_next_nu = coefficient_indices[static_cast<int64_t>(tile_mu) * kp + (static_cast<int>(threadIdx.x) >> 1)];
  }
#endif
#if EXP_LDSM
  // Shared G1 change (both arms): ldmatrix operand staging.  One thread owns
  // one K pair x 16 rows of A and one row n x 16 K of B per K64 tile.
  const int ldsm_kpair = static_cast<int>(threadIdx.x) >> 2;
  const int ldsm_row0 = (static_cast<int>(threadIdx.x) & 3) * 16;
  const int ldsm_l0 = row0 - tile_mu * l_span_pad + ldsm_row0;
  const int ldsm_bn = static_cast<int>(threadIdx.x) >> 2;
  const int ldsm_bchunk = static_cast<int>(threadIdx.x) & 3;
  uint32_t ldsm_va[kDigits][2][4];
  uint32_t ldsm_vb[kDigits][4];
  // Same pair selection as the archived producer (all 64 rows share mu).
  auto ldsm_pid = [&](int k) -> int {
    if (ldsm_l0 >= l_valid) return 0;
    if (pair_ids) return pair_ids[static_cast<int64_t>(tile_mu) * kp + k];
    if (k < nao) {
      const int hi = tile_mu > k ? tile_mu : k;
      const int lo = tile_mu > k ? k : tile_mu;
      return hi * (hi + 1) / 2 + lo + 1;
    }
    return 0;
  };
#if EXP_R20_AMN
  auto ldsm_issue_a = [&](int pid0, int pid1, uint32_t (&)[kDigits][2][4]) {
    CUTE_UNROLL
    for (int h = 0; h < 2; ++h) {
      const int pid = h == 0 ? pid0 : pid1;
      const int k_row = 2 * ldsm_kpair + h;
      const bool valid = pid > 0 && pid <= triangle_pairs && ldsm_l0 < l_valid;
      const int remaining = l_valid - ldsm_l0;
      const int bytes = valid ? (remaining >= 16 ? 16 : remaining) : 0;
      CUTE_UNROLL
      for (int digit = 0; digit < kDigits; ++digit) {
        const int8_t* source = triangle;
        if (valid) {
          source = triangle +
              (static_cast<int64_t>(digit) * triangle_pairs + pid - 1) *
                  triangle_lstride + l_begin + ldsm_l0;
        }
        int8_t* const dest = &storage.a[digit][ldsm::mn_a_offset(k_row, ldsm_row0 >> 4)];
        const bool aligned = (reinterpret_cast<uintptr_t>(source) & 15u) == 0;
#if EXP_R20_AASYNC
        if (aligned) {
          const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(dest));
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                       :: "r"(address), "l"(source), "r"(bytes) : "memory");
        } else
#endif
        {
          uint4 packed = make_uint4(0u, 0u, 0u, 0u);
          if (bytes == 16 && aligned) {
            packed = *reinterpret_cast<const uint4*>(source);
          } else {
            uint8_t* const data = reinterpret_cast<uint8_t*>(&packed);
            CUTE_UNROLL
            for (int j = 0; j < 16; ++j) {
              if (j < bytes) data[j] = static_cast<uint8_t>(source[j]);
            }
          }
          *reinterpret_cast<uint4*>(dest) = packed;
        }
      }
    }
#if EXP_R20_AASYNC
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
  };
  auto ldsm_store_a = [&](const uint32_t (&)[kDigits][2][4]) {};
#else
  auto ldsm_issue_a = [&](int pid0, int pid1, uint32_t (&va)[kDigits][2][4]) {
#if EXP_LDSM_AFAST
    // Same values as the per-digit path below.  The validity and alignment
    // tests do not depend on the digit when the digit-plane stride is a
    // multiple of 16 bytes, so test once per half and issue the five vector
    // loads back to back; anything else takes the original per-digit path.
    const int64_t ldsm_plane_stride =
        static_cast<int64_t>(triangle_pairs) * triangle_lstride;
    CUTE_UNROLL
    for (int h = 0; h < 2; ++h) {
      const int pid = h == 0 ? pid0 : pid1;
      const bool valid = pid > 0 && pid <= triangle_pairs;
      const int8_t* const base = triangle +
          static_cast<int64_t>(valid ? pid - 1 : 0) * triangle_lstride + l_begin + ldsm_l0;
      if (valid && ldsm_l0 + 16 <= l_valid &&
          (reinterpret_cast<uintptr_t>(base) & 15u) == 0 && (ldsm_plane_stride & 15) == 0) {
        CUTE_UNROLL
        for (int digit = 0; digit < kDigits; ++digit) {
          const uint4 packed = *reinterpret_cast<const uint4*>(base + digit * ldsm_plane_stride);
          va[digit][h][0] = packed.x;
          va[digit][h][1] = packed.y;
          va[digit][h][2] = packed.z;
          va[digit][h][3] = packed.w;
        }
      } else {
        CUTE_UNROLL
        for (int digit = 0; digit < kDigits; ++digit) {
          uint4 packed = make_uint4(0u, 0u, 0u, 0u);
          bool loaded = false;
          if (valid && ldsm_l0 + 16 <= l_valid) {
            const int8_t* const source = triangle +
                (static_cast<int64_t>(digit) * triangle_pairs + pid - 1) *
                    triangle_lstride + l_begin + ldsm_l0;
            if ((reinterpret_cast<uintptr_t>(source) & 15u) == 0) {
              packed = *reinterpret_cast<const uint4*>(source);
              loaded = true;
            }
          }
          if (!loaded) {
            uint8_t* const bytes = reinterpret_cast<uint8_t*>(&packed);
            CUTE_UNROLL
            for (int lane = 0; lane < 16; ++lane) {
              const int l = ldsm_l0 + lane;
              bytes[lane] = (valid && l < l_valid)
                  ? static_cast<uint8_t>(triangle[
                        (static_cast<int64_t>(digit) * triangle_pairs + pid - 1) *
                            triangle_lstride + l_begin + l])
                  : uint8_t{0};
            }
          }
          va[digit][h][0] = packed.x;
          va[digit][h][1] = packed.y;
          va[digit][h][2] = packed.z;
          va[digit][h][3] = packed.w;
        }
      }
    }
#else
    CUTE_UNROLL
    for (int digit = 0; digit < kDigits; ++digit) {
      CUTE_UNROLL
      for (int h = 0; h < 2; ++h) {
        const int pid = h == 0 ? pid0 : pid1;
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        bool loaded = false;
        if (pid > 0 && pid <= triangle_pairs && ldsm_l0 + 16 <= l_valid) {
          const int8_t* const source = triangle +
              (static_cast<int64_t>(digit) * triangle_pairs + pid - 1) *
                  triangle_lstride + l_begin + ldsm_l0;
          if ((reinterpret_cast<uintptr_t>(source) & 15u) == 0) {
            packed = *reinterpret_cast<const uint4*>(source);
            loaded = true;
          }
        }
        if (!loaded) {
          uint8_t* const bytes = reinterpret_cast<uint8_t*>(&packed);
          CUTE_UNROLL
          for (int lane = 0; lane < 16; ++lane) {
            const int l = ldsm_l0 + lane;
            bytes[lane] = (pid > 0 && pid <= triangle_pairs && l < l_valid)
                ? static_cast<uint8_t>(triangle[
                      (static_cast<int64_t>(digit) * triangle_pairs + pid - 1) *
                          triangle_lstride + l_begin + l])
                : uint8_t{0};
          }
        }
        va[digit][h][0] = packed.x;
        va[digit][h][1] = packed.y;
        va[digit][h][2] = packed.z;
        va[digit][h][3] = packed.w;
      }
    }
#endif  // EXP_LDSM_AFAST
  };
  auto ldsm_store_a = [&](const uint32_t (&va)[kDigits][2][4]) {
    const int chunk = ldsm_row0 >> 3;
    CUTE_UNROLL
    for (int digit = 0; digit < kDigits; ++digit) {
      int8_t* const plane = &storage.a[digit][0];
      uint32_t o[8];
      CUTE_UNROLL
      for (int j = 0; j < 4; ++j) {
        // bytes (m, k), (m, k+1) for m = 4j..4j+3 of this 16-row vector pair
        o[2 * j] = __byte_perm(va[digit][0][j], va[digit][1][j], 0x5140);
        o[2 * j + 1] = __byte_perm(va[digit][0][j], va[digit][1][j], 0x7362);
      }
      *reinterpret_cast<uint4*>(plane + ldsm::a_offset(ldsm_kpair, chunk)) =
          make_uint4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<uint4*>(plane + ldsm::a_offset(ldsm_kpair, chunk + 1)) =
          make_uint4(o[4], o[5], o[6], o[7]);
    }
  };
#endif  // EXP_R20_AMN
  // b_direct == 0: per-mu dense B [digit][n][k], K contiguous.
  auto ldsm_issue_b = [&](int kbase, uint32_t (&vb)[kDigits][4]) {
    const int global_column = column0 + ldsm_bn;
    const int8_t* const source0 = coefficient_codes +
        (static_cast<int64_t>(tile_mu) * kDigits * njp + global_column) * kp +
        kbase + ldsm_bchunk * 16;
    const bool aligned = (reinterpret_cast<uintptr_t>(source0) & 15u) == 0;
    CUTE_UNROLL
    for (int digit = 0; digit < kDigits; ++digit) {
      uint4 packed = make_uint4(0u, 0u, 0u, 0u);
      if (global_column < njp) {
        const int8_t* const source =
            source0 + static_cast<int64_t>(digit) * njp * kp;
        if (aligned) {
          packed = *reinterpret_cast<const uint4*>(source);
        } else {
          uint8_t* const bytes = reinterpret_cast<uint8_t*>(&packed);
          CUTE_UNROLL
          for (int lane = 0; lane < 16; ++lane)
            bytes[lane] = static_cast<uint8_t>(source[lane]);
        }
      }
      vb[digit][0] = packed.x;
      vb[digit][1] = packed.y;
      vb[digit][2] = packed.z;
      vb[digit][3] = packed.w;
    }
  };
  auto ldsm_store_b = [&](const uint32_t (&vb)[kDigits][4]) {
    CUTE_UNROLL
    for (int digit = 0; digit < kDigits; ++digit) {
      *reinterpret_cast<uint4*>(&storage.b[digit][0] +
                                LDSM_B_OFFSET(&storage.b[digit][0], ldsm_bn, ldsm_bchunk)) =
          make_uint4(vb[digit][0], vb[digit][1], vb[digit][2], vb[digit][3]);
    }
  };
  // b_direct == 1: BDIR [digit][nu][j] contiguous in j; byte transposition.
  auto ldsm_bytes_b = [&](int kbase) {
    for (int index = static_cast<int>(threadIdx.x);
         index < kDigits * kTileN * kTileK; index += kThreads) {
      const int digit = index / (kTileN * kTileK);
      const int within = index - digit * kTileN * kTileK;
      const int local_column = within / kTileK;
      const int k_local = within - local_column * kTileK;
      const int k = kbase + k_local;
      const int global_column = column0 + local_column;
      int8_t value = 0;
      if (global_column < njp) {
        const int nu1 = coefficient_indices
            ? coefficient_indices[static_cast<int64_t>(tile_mu) * kp + k]
            : (k < b_nu_extent ? k + 1 : 0);
        if (nu1 > 0 && nu1 <= b_nu_extent) {
          value = coefficient_codes[
              (static_cast<int64_t>(digit) * b_nu_extent + nu1 - 1) * njp +
              global_column];
        }
      }
      storage.b[digit][LDSM_B_OFFSET(&storage.b[digit][0], local_column, k_local >> 4) +
                       (k_local & 15)] = value;
    }
  };
#if EXP_LDSM_SCHED >= 3
  // Per-diagonal int32 accumulators that persist across the K loop; one
  // exact radix fold follows the loop.  Each K64 tile adds at most
  // 5 x 64 x 128 x 128 = 5,242,880 per diagonal, so kp <= 16384 (256 tiles)
  // stays inside int32; the entry point rejects larger kp in this mode.
  uint32_t ldsm_acc[kMaxDiagonal + 1][16];
  CUTE_UNROLL
  for (int d = 0; d <= kMaxDiagonal; ++d) {
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) ldsm_acc[d][i] = 0u;
  }
#endif
  int ldsm_pid0 = 0, ldsm_pid1 = 0;
  if (active_k_extent > 0) {
#if !EXP_R21_KA
    ldsm_pid0 = ldsm_pid(2 * ldsm_kpair);
    ldsm_pid1 = ldsm_pid(2 * ldsm_kpair + 1);
#endif
#if EXP_LDSM_PREFETCH >= 2
    ldsm_issue_a(ldsm_pid0, ldsm_pid1, ldsm_va);
#endif
#if EXP_LDSM_PREFETCH >= 1
    if (!b_direct) ldsm_issue_b(0, ldsm_vb);
#endif
  }
#endif
#if EXP_R21_KA
  // A_ell tile index of this mu's first K64 block and the CTA's l offset in
  // the L block (all 64 rows share mu).
  const int r21_a_base = active_k_extent > 0 ? a_ell_base[tile_mu] : 0;
  const int r21_l_off = row0 - tile_mu * l_span_pad;
#endif
  // kc_off describes a compact per-row-block K prefix.  Do not merely zero
  // inactive tail operands: ending the loop here is the screening speedup.
  for (int k0 = 0; k0 < active_k_extent; k0 += kTileK) {
    const int k_block = k0 / kTileK;
#if EXP_IDX_HOIST == 1
    const int v9_pid0 = pair_ids ? pair_ids[static_cast<int64_t>(tile_mu) * kp + k0 +
                                            (static_cast<int>(threadIdx.x) >> 2)] : 0;
    const int v9_pid1 = pair_ids ? pair_ids[static_cast<int64_t>(tile_mu) * kp + k0 +
                                            ((static_cast<int>(threadIdx.x) + 128) >> 2)] : 0;
    const int v9_nu = coefficient_indices
        ? coefficient_indices[static_cast<int64_t>(tile_mu) * kp + k0 + (static_cast<int>(threadIdx.x) >> 1)]
        : 0;
#elif EXP_IDX_HOIST == 2
    const int v9_pid0 = v9_next_pid0;
    const int v9_pid1 = v9_next_pid1;
    const int v9_nu = v9_next_nu;
#endif
    constexpr int b_elements = kDigits * kTileN * kTileK;
    // retains all B digits and gathers one indirect A digit below.
#if INT8DFK_SM120_OPT_VARIANT != 8
#if INT8DFK_SM120_OPT_VARIANT == 15 || \
    INT8DFK_SM120_OPT_VARIANT == 16 || \
    INT8DFK_SM120_OPT_VARIANT == 17 || \
    INT8DFK_SM120_OPT_VARIANT == 27 || \
    INT8DFK_SM120_OPT_VARIANT == 28 || \
    INT8DFK_SM120_OPT_VARIANT == 19 || \
    INT8DFK_SM120_OPT_VARIANT == 23
#if EXP_LDSM
    {
#if EXP_LDSM_PREFETCH >= 2
      // This tile's A and B vectors were issued one tile earlier.
#elif EXP_LDSM_PREFETCH == 1
      ldsm_issue_a(ldsm_pid0, ldsm_pid1, ldsm_va);
#elif EXP_BTMA && EXP_R21_KA
      // A: five regular TMA boxes from the K-order copy (no pair lookup, no
      // per-thread copies).  B: unchanged per-mu dense TMA (b_direct == 0).
      if (threadIdx.x == 0) {
        tma_barrier_expect_tx(&btma_barrier, kDigits * kTileM * kTileK +
                                             (b_direct ? 0 : kDigits * kTileN * kTileK));
        const int r21_tile = r21_a_base + k_block;
        CUTE_UNROLL
        for (int digit = 0; digit < kDigits; ++digit) {
#if EXP_R21_KA == 1
          tma_load_2d(&a_tma_map, &btma_barrier, &storage.a[digit][0], 0,
                      (r21_tile * kDigits + digit) * l_span_pad + r21_l_off);
#else
          tma_load_2d(&a_tma_map, &btma_barrier, &storage.a[digit][0], r21_l_off,
                      (r21_tile * kDigits + digit) * kTileK);
#endif
        }
        if (!b_direct) {
          CUTE_UNROLL
          for (int digit = 0; digit < kDigits; ++digit) {
            tma_load_2d(&b_tma_map, &btma_barrier, &storage.b[digit][0], r55_b_ell_base ? 0 : k0,
                        (r55_b_ell_base ? (r55_tile_base + k0 / kTileK) * kDigits + digit
                                        : tile_mu * kDigits + digit) * njp + column0);
          }
        }
      }
#elif EXP_BTMA
      if (!b_direct && threadIdx.x == 0) {
        tma_barrier_expect_tx(&btma_barrier, kDigits * kTileN * kTileK);
        CUTE_UNROLL
        for (int digit = 0; digit < kDigits; ++digit) {
          tma_load_2d(&b_tma_map, &btma_barrier, &storage.b[digit][0], r55_b_ell_base ? 0 : k0,
                      (r55_b_ell_base ? (r55_tile_base + k0 / kTileK) * kDigits + digit
                                      : tile_mu * kDigits + digit) * njp + column0);
        }
      }
      ldsm_issue_a(ldsm_pid0, ldsm_pid1, ldsm_va);
#else
      ldsm_issue_a(ldsm_pid0, ldsm_pid1, ldsm_va);
      if (!b_direct) ldsm_issue_b(k0, ldsm_vb);
#endif
      // Next tile's pair ids are fetched before the producer barrier so they
      // arrive during the MMA phase (the index hoist, same values).
      const bool ldsm_more = k0 + kTileK < active_k_extent;
      int ldsm_npid0 = 0, ldsm_npid1 = 0;
#if !EXP_R21_KA
      if (ldsm_more) {
        ldsm_npid0 = ldsm_pid(k0 + kTileK + 2 * ldsm_kpair);
        ldsm_npid1 = ldsm_pid(k0 + kTileK + 2 * ldsm_kpair + 1);
      }
      ldsm_store_a(ldsm_va);
#endif
#if EXP_BTMA
      if (b_direct) ldsm_bytes_b(k0);
#else
      if (b_direct) ldsm_bytes_b(k0); else ldsm_store_b(ldsm_vb);
#endif
#if EXP_LDSM_PREFETCH >= 1
      if (ldsm_more && !b_direct) ldsm_issue_b(k0 + kTileK, ldsm_vb);
#endif
#if EXP_LDSM_PREFETCH >= 2
      if (ldsm_more) ldsm_issue_a(ldsm_npid0, ldsm_npid1, ldsm_va);
#endif
      ldsm_pid0 = ldsm_npid0;
      ldsm_pid1 = ldsm_npid1;
    }
#else
    // The triangle is contiguous in l, not in pair/K.  The old producer made
    // adjacent lanes walk different pairs and used about five bytes of every
    // 32-byte global sector.  Assign one work item to a contiguous l segment,
    // reuse the pair lookup, and transpose into row-major-K shared memory.
#if INT8DFK_SM120_OPT_VARIANT == 27
    constexpr int kRowsPerVector = 32;
    constexpr uintptr_t kVectorAlignmentMask = 31u;
#else
    constexpr int kRowsPerVector = 16;
    constexpr uintptr_t kVectorAlignmentMask = 15u;
#endif
    constexpr int kRowVectors = kTileM / kRowsPerVector;
    constexpr int a_vector_units = kTileK * kRowVectors;
    for (int unit = threadIdx.x; unit < a_vector_units;
         unit += blockDim.x) {
      const int k_local = unit / kRowVectors;
      const int local_row0 = (unit - k_local * kRowVectors) * kRowsPerVector;
      const int k = k0 + k_local;
      const int global_row0 = row0 + local_row0;
      const int mu = static_cast<int>(r28::index_quotient(static_cast<unsigned>(global_row0),static_cast<unsigned>(l_span_pad),r28_span_recip));
      const int l0 = global_row0 - mu * l_span_pad;
      int pair_id = 0;
      if (l0 < l_valid) {
        if (pair_ids) {
#if EXP_IDX_HOIST
          pair_id = (unit < static_cast<int>(blockDim.x)) ? v9_pid0 : v9_pid1;
#else
          pair_id = pair_ids[static_cast<int64_t>(mu) * kp + k];
#endif
        } else if (k < nao) {
          const int hi = mu > k ? mu : k;
          const int lo = mu > k ? k : mu;
          pair_id = hi * (hi + 1) / 2 + lo + 1;
        }
      }
      CUTE_UNROLL
      for (int digit = 0; digit < kDigits; ++digit) {
#if INT8DFK_SM120_OPT_VARIANT == 27
        uint32_t packed[8]{};
#else
        int4 packed = make_int4(0, 0, 0, 0);
#endif
        const bool full_vector = pair_id > 0 && pair_id <= triangle_pairs &&
            l0 + kRowsPerVector <= l_valid;
        const int8_t* source = nullptr;
        bool vector_loaded = false;
        if (full_vector) {
          source = triangle +
              (static_cast<int64_t>(digit) * triangle_pairs + pair_id - 1) *
                  triangle_lstride + l_begin + l0;
          if ((reinterpret_cast<uintptr_t>(source) &
               kVectorAlignmentMask) == 0) {
#if INT8DFK_SM120_OPT_VARIANT == 27
            load_32_no_allocate(source, packed);
#else
            packed = *reinterpret_cast<const int4*>(source);
#endif
            vector_loaded = true;
#if INT8DFK_SM120_OPT_VARIANT == 27
          } else if ((reinterpret_cast<uintptr_t>(source) & 15u) == 0) {
            // Some supported B/G1 strides are 16-byte but not 32-byte aligned.
            // Preserve 's vector path instead of degrading those rows to
            // byte loads when the SM120A transaction cannot be issued.
            auto* halves = reinterpret_cast<int4*>(packed);
            halves[0] = *reinterpret_cast<const int4*>(source);
            halves[1] = *reinterpret_cast<const int4*>(source + 16);
            vector_loaded = true;
#endif
          }
        }
        int8_t* bytes = reinterpret_cast<int8_t*>(&packed);
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT >= 1 && \
    INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT <= 4
        if (!vector_loaded) {
          CUTE_UNROLL
          for (int lane = 0; lane < kRowsPerVector; ++lane) {
            const int l = l0 + lane;
            bytes[lane] =
                (pair_id > 0 && pair_id <= triangle_pairs && l < l_valid)
                ? triangle[
                      (static_cast<int64_t>(digit) * triangle_pairs +
                       pair_id - 1) * triangle_lstride + l_begin + l]
                : 0;
          }
        }
        static_assert(kRowsPerVector == sizeof(int4),
                      "TRIDIR A vector store requires one int4");
        *reinterpret_cast<int4*>(&storage.a[digit][tridir_smem_a_offset(
            local_row0, k_local)]) = packed;
#else
        CUTE_UNROLL
        for (int lane = 0; lane < kRowsPerVector; ++lane) {
          int8_t value = bytes[lane];
          if (!vector_loaded) {
            const int l = l0 + lane;
            value = (pair_id > 0 && pair_id <= triangle_pairs && l < l_valid)
                ? triangle[
                      (static_cast<int64_t>(digit) * triangle_pairs +
                       pair_id - 1) * triangle_lstride + l_begin + l]
                : 0;
          }
          storage.a[digit][tridir_smem_a_offset(
              local_row0 + lane, k_local)] = value;
        }
#endif
      }
    }
#endif  // EXP_LDSM A producer
#else
    constexpr int a_elements = kDigits * kTileM * kTileK;
    for (int index = threadIdx.x; index < a_elements; index += blockDim.x) {
      const int digit = index / (kTileM * kTileK);
      const int within = index - digit * kTileM * kTileK;
      const int local_row = within / kTileK;
      const int k = k0 + within - local_row * kTileK;
      const int global_row = row0 + local_row;
      const int mu = static_cast<int>(r28::index_quotient(static_cast<unsigned>(global_row),static_cast<unsigned>(l_span_pad),r28_span_recip));
      const int l = global_row - mu * l_span_pad;
      int8_t value = 0;
      if (k_block < active_k_blocks && l < l_valid) {
        int pair_id = 0;
        if (pair_ids) {
          pair_id = pair_ids[static_cast<int64_t>(mu) * kp + k];
        } else if (k < nao) {
          const int hi = mu > k ? mu : k;
          const int lo = mu > k ? k : mu;
          pair_id = hi * (hi + 1) / 2 + lo + 1;
        }
        if (pair_id > 0 && pair_id <= triangle_pairs) {
          value = triangle[
              (static_cast<int64_t>(digit) * triangle_pairs + pair_id - 1) *
                  triangle_lstride + l_begin + l];
        }
      }
      storage.a[digit][tridir_smem_a_offset(
          local_row, within - local_row * kTileK)] = value;
    }
#endif
#endif
#if INT8DFK_SM120_OPT_VARIANT == 3
    // Indirect A has no safe vectorized global source.  As in dense G1, B is
    // streamed one digit at a time after this all-A residency is established.
#else
#if EXP_LDSM
    // B was staged together with A above.
#else
#if INT8DFK_SM120_OPT_VARIANT == 15 || \
    INT8DFK_SM120_OPT_VARIANT == 16 || \
    INT8DFK_SM120_OPT_VARIANT == 17 || \
    INT8DFK_SM120_OPT_VARIANT == 27 || \
    INT8DFK_SM120_OPT_VARIANT == 28 || \
    INT8DFK_SM120_OPT_VARIANT == 19 || \
    INT8DFK_SM120_OPT_VARIANT == 23
    if (b_direct) {
      // BDIR is contiguous in j.  Load one aligned vector for each (digit,nu),
      // reuse the nu map across all five digits, then transpose into
      // row-major-K shared memory.
#if INT8DFK_SM120_OPT_VARIANT == 27
      constexpr int kColumnsPerVector = 32;
      constexpr uintptr_t kVectorAlignmentMask = 31u;
#else
      constexpr int kColumnsPerVector = 16;
      constexpr uintptr_t kVectorAlignmentMask = 15u;
#endif
      constexpr int kColumnVectors = kTileN / kColumnsPerVector;
      constexpr int b_vector_units = kTileK * kColumnVectors;
      for (int unit = threadIdx.x; unit < b_vector_units;
           unit += blockDim.x) {
        const int k_local = unit / kColumnVectors;
        const int local_column0 =
            (unit - k_local * kColumnVectors) * kColumnsPerVector;
        const int k = k0 + k_local;
        const int global_column0 = column0 + local_column0;
        const int nu1 = coefficient_indices
#if EXP_IDX_HOIST
            ? v9_nu
#else
            ? coefficient_indices[static_cast<int64_t>(tile_mu) * kp + k]
#endif
            : (k < b_nu_extent ? k + 1 : 0);
        CUTE_UNROLL
        for (int digit = 0; digit < kDigits; ++digit) {
#if INT8DFK_SM120_OPT_VARIANT == 27
          uint32_t packed[8]{};
#else
          int4 packed = make_int4(0, 0, 0, 0);
#endif
          if (nu1 > 0 && nu1 <= b_nu_extent &&
              global_column0 + kColumnsPerVector <= njp) {
            const int8_t* source = coefficient_codes +
                (static_cast<int64_t>(digit) * b_nu_extent + nu1 - 1) *
                    njp + global_column0;
            if ((reinterpret_cast<uintptr_t>(source) &
                 kVectorAlignmentMask) == 0) {
#if INT8DFK_SM120_OPT_VARIANT == 27
              load_32_no_allocate(source, packed);
#else
              packed = *reinterpret_cast<const int4*>(source);
#endif
#if INT8DFK_SM120_OPT_VARIANT == 27
            } else if ((reinterpret_cast<uintptr_t>(source) & 15u) == 0) {
              auto* halves = reinterpret_cast<int4*>(packed);
              halves[0] = *reinterpret_cast<const int4*>(source);
              halves[1] = *reinterpret_cast<const int4*>(source + 16);
#endif
            } else {
              int8_t* bytes = reinterpret_cast<int8_t*>(&packed);
              CUTE_UNROLL
              for (int lane = 0; lane < kColumnsPerVector; ++lane) {
                bytes[lane] = source[lane];
              }
            }
          }
          const int8_t* bytes = reinterpret_cast<const int8_t*>(&packed);
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_TRIDIR_LAYOUT == 2
          static_assert(kColumnsPerVector == sizeof(int4),
                        "TRIDIR B vector store requires one int4");
          *reinterpret_cast<int4*>(&storage.b[digit][tridir_smem_b_offset(
              local_column0, k_local)]) = packed;
#else
          CUTE_UNROLL
          for (int lane = 0; lane < kColumnsPerVector; ++lane) {
            storage.b[digit][tridir_smem_b_offset(
                local_column0 + lane, k_local)] = bytes[lane];
          }
#endif
        }
      }
    } else {
#endif
    for (int index = threadIdx.x; index < b_elements; index += blockDim.x) {
      const int digit = index / (kTileN * kTileK);
      const int within = index - digit * kTileN * kTileK;
      const int local_column = within / kTileK;
      const int k = k0 + within - local_column * kTileK;
      const int global_column = column0 + local_column;
      int8_t value = 0;
      if (k_block < active_k_blocks && global_column < njp) {
        if (b_direct) {
          const int nu1 = coefficient_indices
              ? coefficient_indices[static_cast<int64_t>(tile_mu) * kp + k]
              : (k < b_nu_extent ? k + 1 : 0);
          if (nu1 > 0 && nu1 <= b_nu_extent) {
            value = coefficient_codes[
                (static_cast<int64_t>(digit) * b_nu_extent + nu1 - 1) *
                    njp + global_column];
          }
        } else {
          value = coefficient_codes[
              ((static_cast<int64_t>(tile_mu) * kDigits + digit) * njp +
               global_column) * kp + k];
        }
      }
      storage.b[digit][tridir_smem_b_offset(
          local_column, within - local_column * kTileK)] = value;
    }
#if INT8DFK_SM120_OPT_VARIANT == 15 || \
    INT8DFK_SM120_OPT_VARIANT == 16 || \
    INT8DFK_SM120_OPT_VARIANT == 17 || \
    INT8DFK_SM120_OPT_VARIANT == 27 || \
    INT8DFK_SM120_OPT_VARIANT == 28 || \
    INT8DFK_SM120_OPT_VARIANT == 19 || \
    INT8DFK_SM120_OPT_VARIANT == 23
    }
#endif
#endif  // EXP_LDSM B producer
#endif
#if EXP_IDX_HOIST == 2
    if (k0 + kTileK < active_k_extent) {
      if (pair_ids) {
        v9_next_pid0 = pair_ids[static_cast<int64_t>(tile_mu) * kp + k0 + kTileK +
                                (static_cast<int>(threadIdx.x) >> 2)];
        v9_next_pid1 = pair_ids[static_cast<int64_t>(tile_mu) * kp + k0 + kTileK +
                                ((static_cast<int>(threadIdx.x) + 128) >> 2)];
      }
      if (coefficient_indices)
        v9_next_nu = coefficient_indices[static_cast<int64_t>(tile_mu) * kp + k0 + kTileK +
                                         (static_cast<int>(threadIdx.x) >> 1)];
    }
#endif
#if EXP_R20_AMN && EXP_R20_AASYNC
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
#if EXP_BTMA
#if EXP_R21_KA
    {
#else
    if (!b_direct) {
#endif
      tma_barrier_wait(&btma_barrier, btma_phase);
      btma_phase ^= 1u;
    }
#endif
    __syncthreads();
#if EXP_ZSTATS
    {
      // Diagnostic only: which staged digit planes of this K64 tile are zero.
      __shared__ unsigned zstats_flags;
      if (threadIdx.x == 0) zstats_flags = 0u;
      __syncthreads();
      unsigned local = 0u;
      for (int unit = threadIdx.x; unit < kDigits * kTileM * (kTileK / 4); unit += blockDim.x) {
        const int digit = unit / (kTileM * (kTileK / 4));
        const int within = unit - digit * kTileM * (kTileK / 4);
        const int row = within / (kTileK / 4);
        const int word = within - row * (kTileK / 4);
        const uint32_t v = *reinterpret_cast<const uint32_t*>(
            &storage.a[digit][tridir_smem_a_offset(row, 4 * word)]);
        if (v) local |= 1u << digit;
      }
      for (int unit = threadIdx.x; unit < kDigits * kTileN * kTileK; unit += blockDim.x) {
        const int digit = unit / (kTileN * kTileK);
        const int within = unit - digit * kTileN * kTileK;
        const int row = within / kTileK;
        const int k = within - row * kTileK;
        if (storage.b[digit][tridir_smem_b_offset(row, k)]) local |= 1u << (5 + digit);
      }
      if (local) atomicOr(&zstats_flags, local);
      __syncthreads();
      if (threadIdx.x == 0) {
        const unsigned f = zstats_flags;
        atomicAdd(&int8dfk_exp::g_zstats[10], 1ull);
        unsigned long long active = 0;
        for (int a = 0; a < kDigits; ++a)
          for (int b = 0; a + b <= kMaxDiagonal; ++b)
            if (((f >> a) & 1u) && ((f >> (5 + b)) & 1u)) ++active;
        atomicAdd(&int8dfk_exp::g_zstats[11], active);
        for (int d = 0; d < kDigits; ++d) {
          if (!((f >> d) & 1u)) atomicAdd(&int8dfk_exp::g_zstats[d], 1ull);
          if (!((f >> (5 + d)) & 1u)) atomicAdd(&int8dfk_exp::g_zstats[5 + d], 1ull);
        }
      }
      __syncthreads();
    }
#endif

#if INT8DFK_SM120_OPT_VARIANT == 12 || \
    INT8DFK_SM120_OPT_VARIANT == 13 || \
    INT8DFK_SM120_OPT_VARIANT == 15 || \
    INT8DFK_SM120_OPT_VARIANT == 16 || \
    INT8DFK_SM120_OPT_VARIANT == 17 || \
    INT8DFK_SM120_OPT_VARIANT == 27 || \
    INT8DFK_SM120_OPT_VARIANT == 28 || \
    INT8DFK_SM120_OPT_VARIANT == 19 || \
    INT8DFK_SM120_OPT_VARIANT == 23
    // TRIDIR is the production G1 path.  Its irregular operand gather stays in
    // SMEM, but the arithmetic follows the SM100 diagonal-fusion schedule so
    // the weak SM120 FP64 pipe sees five conversions rather than 15.
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD == 5
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 1
    CUTE_UNROLL
    for (int group = 0; group < 2; ++group) {
      const int first_diagonal = group == 0 ? 0 : 2;
      const int last_diagonal = group == 0 ? 1 : 4;
      decltype(radix_accumulator)& group_accumulator =
          group == 0 ? radix_accumulator : radix_accumulator_secondary;
      CUTE_UNROLL
      for (int diagonal = first_diagonal;
           diagonal <= last_diagonal; ++diagonal) {
        clear(int_accumulator);
        CUTE_UNROLL
        for (int a_digit = 0; a_digit <= diagonal; ++a_digit) {
          const int b_digit = diagonal - a_digit;
          auto shared_a = make_tensor(
              make_smem_ptr(storage.a[a_digit]), SmemALayout{});
          auto shared_b = make_tensor(
              make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
          cooperative_gemm(threadIdx.x, tiled_mma,
                           shared_a, shared_b, int_accumulator);
        }
        const int64_t radix_scale =
            int64_t{1} << (8 * (last_diagonal - diagonal));
        CUTE_UNROLL
        for (int i = 0; i < size(int_accumulator); ++i) {
          group_accumulator(i) +=
              radix_scale * static_cast<int64_t>(int_accumulator(i));
        }
      }
    }
#elif INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 3
#if EXP_LDSM
    {
      // Hand-scheduled copy of the V42 diagonal loop: one ldmatrix.x4 per
      // fragment, mma.sync m16n8k32, int32 accumulation per diagonal, then
      // the same exact radix fold.  acc[i] follows the cute C-fragment order
      // (row 32mm+16wm+lane/4+8v1, column 16nn+8wn+2(lane%4)+v0, i=v0+2v1+4mm+8nn).
      const int lane = static_cast<int>(threadIdx.x) & 31;
      const int warp = static_cast<int>(threadIdx.x) >> 5;
      const int wm = warp & 1;
      const int wn = warp >> 1;
      const int mi = lane >> 3;
      const int mr = lane & 7;
#if EXP_LDSM_SCHED == 1
      // Bounded-live-range schedule: per M tile and K32 step, the fragments
      // of all five A and five B digits are loaded once (10 ldmatrix.x4) and
      // the 15 digit pairs accumulate into five per-diagonal int32 fragments;
      // the exact radix fold runs once per diagonal and M tile.  Integer
      // sums are order independent, so the result is unchanged.
      CUTE_UNROLL
      for (int mm = 0; mm < 2; ++mm) {
        uint32_t acc[kMaxDiagonal + 1][2][4];
        CUTE_UNROLL
        for (int d = 0; d <= kMaxDiagonal; ++d) {
          CUTE_UNROLL
          for (int v = 0; v < 4; ++v) {
            acc[d][0][v] = 0u;
            acc[d][1][v] = 0u;
          }
        }
        CUTE_UNROLL
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t af[kDigits][4];
          uint32_t bf[kDigits][4];
          CUTE_UNROLL
          for (int digit = 0; digit < kDigits; ++digit) {
            SM75_U32x4_LDSM_N::copy(
                *reinterpret_cast<const uint128_t*>(&storage.b[digit][0] + LDSM_B_OFFSET(&storage.b[digit][0],
                    8 * wn + LDSM_B_ROW(mi) + mr, 2 * ks + LDSM_B_CHUNK(mi))),
                bf[digit][0], bf[digit][1], bf[digit][2], bf[digit][3]);
            SM75_U16x8_LDSM_T::copy(
                *reinterpret_cast<const uint128_t*>(&storage.a[digit][0] + ldsm::a_offset(
                    16 * ks + 8 * (mi >> 1) + mr, 4 * mm + 2 * wm + (mi & 1))),
                af[digit][0], af[digit][1], af[digit][2], af[digit][3]);
          }
          CUTE_UNROLL
          for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
            CUTE_UNROLL
            for (int b_digit = 0; a_digit + b_digit <= kMaxDiagonal; ++b_digit) {
              const int d = a_digit + b_digit;
              SM80_16x8x32_S32S8S8S32_TN::fma(
                  acc[d][0][0], acc[d][0][1], acc[d][0][2], acc[d][0][3],
                  af[a_digit][0], af[a_digit][1], af[a_digit][2], af[a_digit][3],
                  bf[b_digit][LDSM_B_LO(0)], bf[b_digit][LDSM_B_HI(0)],
                  acc[d][0][0], acc[d][0][1], acc[d][0][2], acc[d][0][3]);
              SM80_16x8x32_S32S8S8S32_TN::fma(
                  acc[d][1][0], acc[d][1][1], acc[d][1][2], acc[d][1][3],
                  af[a_digit][0], af[a_digit][1], af[a_digit][2], af[a_digit][3],
                  bf[b_digit][LDSM_B_LO(1)], bf[b_digit][LDSM_B_HI(1)],
                  acc[d][1][0], acc[d][1][1], acc[d][1][2], acc[d][1][3]);
            }
          }
        }
        CUTE_UNROLL
        for (int d = 0; d <= kMaxDiagonal; ++d) {
          const int64_t radix_scale = int64_t{1} << (8 * (kMaxDiagonal - d));
          CUTE_UNROLL
          for (int nn = 0; nn < 2; ++nn) {
            CUTE_UNROLL
            for (int v = 0; v < 4; ++v) {
              radix_accumulator(v + 4 * mm + 8 * nn) += radix_scale *
                  static_cast<int64_t>(static_cast<int32_t>(acc[d][nn][v]));
            }
          }
        }
      }
#elif EXP_LDSM_SCHED == 5
      // Schedule 3 with the fifteen digit pairs issued in a diagonal
      // round-robin order (4,3,2,4,1,0,4,3,2,4,3,1,4,3,2): two dependent
      // accumulations of one diagonal are never closer than three pairs
      // (six MMAs), so ptxas needs no NOP padding.  All five A and five B
      // fragments of a (K32, M tile) step stay live (40 registers).
      CUTE_UNROLL
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t bf[kDigits][4];
        CUTE_UNROLL
        for (int digit = 0; digit < kDigits; ++digit) {
          SM75_U32x4_LDSM_N::copy(
              *reinterpret_cast<const uint128_t*>(&storage.b[digit][0] + LDSM_B_OFFSET(&storage.b[digit][0],
                  8 * wn + LDSM_B_ROW(mi) + mr, 2 * ks + LDSM_B_CHUNK(mi))),
              bf[digit][0], bf[digit][1], bf[digit][2], bf[digit][3]);
        }
        CUTE_UNROLL
        for (int mm = 0; mm < 2; ++mm) {
          uint32_t af[kDigits][4];
          CUTE_UNROLL
          for (int digit = 0; digit < kDigits; ++digit) {
            SM75_U16x8_LDSM_T::copy(
                *reinterpret_cast<const uint128_t*>(&storage.a[digit][0] + ldsm::a_offset(
                    16 * ks + 8 * (mi >> 1) + mr, 4 * mm + 2 * wm + (mi & 1))),
                af[digit][0], af[digit][1], af[digit][2], af[digit][3]);
          }
          constexpr int kOrderA[15] = {0, 0, 0, 1, 0, 0, 2, 1, 1, 3, 2, 1, 4, 3, 2};
          constexpr int kOrderB[15] = {4, 3, 2, 3, 1, 0, 2, 2, 1, 1, 1, 0, 0, 0, 0};
          CUTE_UNROLL
          for (int pair = 0; pair < 15; ++pair) {
            const int a_digit = kOrderA[pair];
            const int b_digit = kOrderB[pair];
            const int d = a_digit + b_digit;
            SM80_16x8x32_S32S8S8S32_TN::fma(
                ldsm_acc[d][4 * mm], ldsm_acc[d][4 * mm + 1],
                ldsm_acc[d][4 * mm + 2], ldsm_acc[d][4 * mm + 3],
                af[a_digit][0], af[a_digit][1], af[a_digit][2], af[a_digit][3],
                bf[b_digit][LDSM_B_LO(0)], bf[b_digit][LDSM_B_HI(0)],
                ldsm_acc[d][4 * mm], ldsm_acc[d][4 * mm + 1],
                ldsm_acc[d][4 * mm + 2], ldsm_acc[d][4 * mm + 3]);
            SM80_16x8x32_S32S8S8S32_TN::fma(
                ldsm_acc[d][8 + 4 * mm], ldsm_acc[d][9 + 4 * mm],
                ldsm_acc[d][10 + 4 * mm], ldsm_acc[d][11 + 4 * mm],
                af[a_digit][0], af[a_digit][1], af[a_digit][2], af[a_digit][3],
                bf[b_digit][LDSM_B_LO(1)], bf[b_digit][LDSM_B_HI(1)],
                ldsm_acc[d][8 + 4 * mm], ldsm_acc[d][9 + 4 * mm],
                ldsm_acc[d][10 + 4 * mm], ldsm_acc[d][11 + 4 * mm]);
          }
        }
      }
#elif EXP_LDSM_SCHED == 4
      // Schedule 3 with both M tiles interleaved: the A fragments of one digit
      // for mm = 0 and 1 are loaded together and every digit pair issues four
      // independent MMAs, doubling the distance between dependent
      // accumulations of the same diagonal.  Same loads, same arithmetic.
      CUTE_UNROLL
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t bf[kDigits][4];
        CUTE_UNROLL
        for (int digit = 0; digit < kDigits; ++digit) {
          SM75_U32x4_LDSM_N::copy(
              *reinterpret_cast<const uint128_t*>(&storage.b[digit][0] + LDSM_B_OFFSET(&storage.b[digit][0],
                  8 * wn + LDSM_B_ROW(mi) + mr, 2 * ks + LDSM_B_CHUNK(mi))),
              bf[digit][0], bf[digit][1], bf[digit][2], bf[digit][3]);
        }
        CUTE_UNROLL
        for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
          uint32_t af[2][4];
          CUTE_UNROLL
          for (int mm = 0; mm < 2; ++mm) {
            SM75_U16x8_LDSM_T::copy(
                *reinterpret_cast<const uint128_t*>(&storage.a[a_digit][0] + ldsm::a_offset(
                    16 * ks + 8 * (mi >> 1) + mr, 4 * mm + 2 * wm + (mi & 1))),
                af[mm][0], af[mm][1], af[mm][2], af[mm][3]);
          }
          CUTE_UNROLL
          for (int b_digit = 0; a_digit + b_digit <= kMaxDiagonal; ++b_digit) {
            const int d = a_digit + b_digit;
            CUTE_UNROLL
            for (int mm = 0; mm < 2; ++mm) {
              SM80_16x8x32_S32S8S8S32_TN::fma(
                  ldsm_acc[d][4 * mm], ldsm_acc[d][4 * mm + 1],
                  ldsm_acc[d][4 * mm + 2], ldsm_acc[d][4 * mm + 3],
                  af[mm][0], af[mm][1], af[mm][2], af[mm][3],
                  bf[b_digit][LDSM_B_LO(0)], bf[b_digit][LDSM_B_HI(0)],
                  ldsm_acc[d][4 * mm], ldsm_acc[d][4 * mm + 1],
                  ldsm_acc[d][4 * mm + 2], ldsm_acc[d][4 * mm + 3]);
              SM80_16x8x32_S32S8S8S32_TN::fma(
                  ldsm_acc[d][8 + 4 * mm], ldsm_acc[d][9 + 4 * mm],
                  ldsm_acc[d][10 + 4 * mm], ldsm_acc[d][11 + 4 * mm],
                  af[mm][0], af[mm][1], af[mm][2], af[mm][3],
                  bf[b_digit][LDSM_B_LO(1)], bf[b_digit][LDSM_B_HI(1)],
                  ldsm_acc[d][8 + 4 * mm], ldsm_acc[d][9 + 4 * mm],
                  ldsm_acc[d][10 + 4 * mm], ldsm_acc[d][11 + 4 * mm]);
            }
          }
        }
      }
#elif EXP_LDSM_SCHED == 3
      // Persistent per-diagonal accumulators (ldsm_acc): no radix fold in the
      // K loop.  B fragments of all five digits per K32 step, A fragment per
      // digit just before its b_digit loop; 30 ldmatrix.x4 per K64 tile.
      CUTE_UNROLL
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t bf[kDigits][4];
        CUTE_UNROLL
        for (int digit = 0; digit < kDigits; ++digit) {
          SM75_U32x4_LDSM_N::copy(
              *reinterpret_cast<const uint128_t*>(&storage.b[digit][0] + LDSM_B_OFFSET(&storage.b[digit][0],
                  8 * wn + LDSM_B_ROW(mi) + mr, 2 * ks + LDSM_B_CHUNK(mi))),
              bf[digit][0], bf[digit][1], bf[digit][2], bf[digit][3]);
        }
        CUTE_UNROLL
        for (int mm = 0; mm < 2; ++mm) {
          CUTE_UNROLL
          for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
            uint32_t a0, a1, a2, a3;
#if EXP_R21_KA == 1
            // K-major rows (row = l, 64 k bytes, TMA SWIZZLE_64B): the plain
            // ldmatrix.x4 b16 view is the mma.m16n8k32 s8 A fragment.
            SM75_U32x4_LDSM_N::copy(
                *reinterpret_cast<const uint128_t*>(&storage.a[a_digit][0] + ldsm::b_offset_at(
                    &storage.a[a_digit][0], 16 * (2 * mm + wm) + (lane & 15), 2 * ks + (lane >> 4))),
                a0, a1, a2, a3);
#elif EXP_R21_KA == 2
            // MN-major rows (row = k, 64 l bytes, TMA SWIZZLE_64B): 8-bit transpose.
            const uint32_t a_address = static_cast<uint32_t>(__cvta_generic_to_shared(
                &storage.a[a_digit][0] + ldsm::b_offset_at(&storage.a[a_digit][0], 32 * ks + lane, 2 * mm + wm)));
            asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_address));
#elif EXP_R20_AMN
            const uint32_t a_address = static_cast<uint32_t>(__cvta_generic_to_shared(
                &storage.a[a_digit][ldsm::mn_a_offset(32 * ks + lane, 2 * mm + wm)]));
            asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_address));
#else
            SM75_U16x8_LDSM_T::copy(
                *reinterpret_cast<const uint128_t*>(&storage.a[a_digit][0] + ldsm::a_offset(
                    16 * ks + 8 * (mi >> 1) + mr, 4 * mm + 2 * wm + (mi & 1))),
                a0, a1, a2, a3);
#endif
            CUTE_UNROLL
            for (int b_digit = 0; a_digit + b_digit <= kMaxDiagonal; ++b_digit) {
              const int d = a_digit + b_digit;
              SM80_16x8x32_S32S8S8S32_TN::fma(
                  ldsm_acc[d][4 * mm], ldsm_acc[d][4 * mm + 1],
                  ldsm_acc[d][4 * mm + 2], ldsm_acc[d][4 * mm + 3],
                  a0, a1, a2, a3, bf[b_digit][LDSM_B_LO(0)], bf[b_digit][LDSM_B_HI(0)],
                  ldsm_acc[d][4 * mm], ldsm_acc[d][4 * mm + 1],
                  ldsm_acc[d][4 * mm + 2], ldsm_acc[d][4 * mm + 3]);
              SM80_16x8x32_S32S8S8S32_TN::fma(
                  ldsm_acc[d][8 + 4 * mm], ldsm_acc[d][9 + 4 * mm],
                  ldsm_acc[d][10 + 4 * mm], ldsm_acc[d][11 + 4 * mm],
                  a0, a1, a2, a3, bf[b_digit][LDSM_B_LO(1)], bf[b_digit][LDSM_B_HI(1)],
                  ldsm_acc[d][8 + 4 * mm], ldsm_acc[d][9 + 4 * mm],
                  ldsm_acc[d][10 + 4 * mm], ldsm_acc[d][11 + 4 * mm]);
            }
          }
        }
      }
#elif EXP_LDSM_SCHED == 2
      // Like schedule 1, but the A fragment of each digit is loaded just
      // before its b_digit loop (4 live registers instead of 20).
      CUTE_UNROLL
      for (int mm = 0; mm < 2; ++mm) {
        uint32_t acc[kMaxDiagonal + 1][2][4];
        CUTE_UNROLL
        for (int d = 0; d <= kMaxDiagonal; ++d) {
          CUTE_UNROLL
          for (int v = 0; v < 4; ++v) {
            acc[d][0][v] = 0u;
            acc[d][1][v] = 0u;
          }
        }
        CUTE_UNROLL
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t bf[kDigits][4];
          CUTE_UNROLL
          for (int digit = 0; digit < kDigits; ++digit) {
            SM75_U32x4_LDSM_N::copy(
                *reinterpret_cast<const uint128_t*>(&storage.b[digit][0] + LDSM_B_OFFSET(&storage.b[digit][0],
                    8 * wn + LDSM_B_ROW(mi) + mr, 2 * ks + LDSM_B_CHUNK(mi))),
                bf[digit][0], bf[digit][1], bf[digit][2], bf[digit][3]);
          }
          CUTE_UNROLL
          for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
            uint32_t a0, a1, a2, a3;
            SM75_U16x8_LDSM_T::copy(
                *reinterpret_cast<const uint128_t*>(&storage.a[a_digit][0] + ldsm::a_offset(
                    16 * ks + 8 * (mi >> 1) + mr, 4 * mm + 2 * wm + (mi & 1))),
                a0, a1, a2, a3);
            CUTE_UNROLL
            for (int b_digit = 0; a_digit + b_digit <= kMaxDiagonal; ++b_digit) {
              const int d = a_digit + b_digit;
              SM80_16x8x32_S32S8S8S32_TN::fma(
                  acc[d][0][0], acc[d][0][1], acc[d][0][2], acc[d][0][3],
                  a0, a1, a2, a3, bf[b_digit][LDSM_B_LO(0)], bf[b_digit][LDSM_B_HI(0)],
                  acc[d][0][0], acc[d][0][1], acc[d][0][2], acc[d][0][3]);
              SM80_16x8x32_S32S8S8S32_TN::fma(
                  acc[d][1][0], acc[d][1][1], acc[d][1][2], acc[d][1][3],
                  a0, a1, a2, a3, bf[b_digit][LDSM_B_LO(1)], bf[b_digit][LDSM_B_HI(1)],
                  acc[d][1][0], acc[d][1][1], acc[d][1][2], acc[d][1][3]);
            }
          }
        }
        CUTE_UNROLL
        for (int d = 0; d <= kMaxDiagonal; ++d) {
          const int64_t radix_scale = int64_t{1} << (8 * (kMaxDiagonal - d));
          CUTE_UNROLL
          for (int nn = 0; nn < 2; ++nn) {
            CUTE_UNROLL
            for (int v = 0; v < 4; ++v) {
              radix_accumulator(v + 4 * mm + 8 * nn) += radix_scale *
                  static_cast<int64_t>(static_cast<int32_t>(acc[d][nn][v]));
            }
          }
        }
      }
#else
      CUTE_UNROLL
      for (int diagonal = 0; diagonal <= kMaxDiagonal; ++diagonal) {
        uint32_t acc[16];
        CUTE_UNROLL
        for (int i = 0; i < 16; ++i) acc[i] = 0u;
        CUTE_UNROLL
        for (int a_digit = 0; a_digit <= diagonal; ++a_digit) {
          const int b_digit = diagonal - a_digit;
          const int8_t* const a_plane = &storage.a[a_digit][0];
          const int8_t* const b_plane = &storage.b[b_digit][0];
          CUTE_UNROLL
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t bq[4];
            SM75_U32x4_LDSM_N::copy(
                *reinterpret_cast<const uint128_t*>(b_plane + LDSM_B_OFFSET(b_plane,
                    8 * wn + LDSM_B_ROW(mi) + mr, 2 * ks + LDSM_B_CHUNK(mi))),
                bq[0], bq[1], bq[2], bq[3]);
            CUTE_UNROLL
            for (int mm = 0; mm < 2; ++mm) {
              uint32_t a0, a1, a2, a3;
              SM75_U16x8_LDSM_T::copy(
                  *reinterpret_cast<const uint128_t*>(a_plane + ldsm::a_offset(
                      16 * ks + 8 * (mi >> 1) + mr, 4 * mm + 2 * wm + (mi & 1))),
                  a0, a1, a2, a3);
              SM80_16x8x32_S32S8S8S32_TN::fma(
                  acc[4 * mm], acc[4 * mm + 1], acc[4 * mm + 2], acc[4 * mm + 3],
                  a0, a1, a2, a3, bq[LDSM_B_LO(0)], bq[LDSM_B_HI(0)],
                  acc[4 * mm], acc[4 * mm + 1], acc[4 * mm + 2], acc[4 * mm + 3]);
              SM80_16x8x32_S32S8S8S32_TN::fma(
                  acc[8 + 4 * mm], acc[9 + 4 * mm], acc[10 + 4 * mm], acc[11 + 4 * mm],
                  a0, a1, a2, a3, bq[LDSM_B_LO(1)], bq[LDSM_B_HI(1)],
                  acc[8 + 4 * mm], acc[9 + 4 * mm], acc[10 + 4 * mm], acc[11 + 4 * mm]);
            }
          }
        }
        const int64_t radix_scale =
            int64_t{1} << (8 * (kMaxDiagonal - diagonal));
        CUTE_UNROLL
        for (int i = 0; i < 16; ++i) {
          radix_accumulator(i) += radix_scale *
              static_cast<int64_t>(static_cast<int32_t>(acc[i]));
        }
      }
#endif  // EXP_LDSM_SCHED
    }
#else
    CUTE_UNROLL
    for (int diagonal = 0; diagonal <= kMaxDiagonal; ++diagonal) {
      clear(int_accumulator);
      CUTE_UNROLL
      for (int a_digit = 0; a_digit <= diagonal; ++a_digit) {
        const int b_digit = diagonal - a_digit;
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a[a_digit]), SmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
        sm120_operand_gemm(threadIdx.x, tiled_mma,
                           shared_a, shared_b, int_accumulator);
      }
      const int64_t radix_scale =
          int64_t{1} << (8 * (kMaxDiagonal - diagonal));
      CUTE_UNROLL
      for (int i = 0; i < size(int_accumulator); ++i) {
        radix_accumulator(i) +=
            radix_scale * static_cast<int64_t>(int_accumulator(i));
      }
    }
#endif  // EXP_LDSM MMA
#elif INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 2
    CUTE_UNROLL
    for (int diagonal = 0; diagonal <= kMaxDiagonal; ++diagonal) {
      clear(int_accumulator);
      CUTE_UNROLL
      for (int a_digit = 0; a_digit <= diagonal; ++a_digit) {
        const int b_digit = diagonal - a_digit;
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a[a_digit]), SmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
        cooperative_gemm(threadIdx.x, tiled_mma,
                         shared_a, shared_b, int_accumulator);
      }
      const int64_t radix_scale =
          int64_t{1} << (8 * (kMaxDiagonal - diagonal));
      CUTE_UNROLL
      for (int i = 0; i < size(int_accumulator); ++i) {
        const int64_t addend =
            radix_scale * static_cast<int64_t>(int_accumulator(i));
        add_signed64_to_signed96(addend, radix_accumulator(i),
                                 radix_carry_accumulator(i));
      }
    }
#else
#if INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES == 1
    clear(radix_accumulator);
#endif
    CUTE_UNROLL
    for (int diagonal = 0; diagonal <= kMaxDiagonal; ++diagonal) {
      clear(int_accumulator);
      CUTE_UNROLL
      for (int a_digit = 0; a_digit <= diagonal; ++a_digit) {
        const int b_digit = diagonal - a_digit;
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a[a_digit]), SmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
        cooperative_gemm(threadIdx.x, tiled_mma,
                         shared_a, shared_b, int_accumulator);
      }
      CUTE_UNROLL
      for (int i = 0; i < size(int_accumulator); ++i) {
#if INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES == 1
        radix_accumulator(i) =
            radix_accumulator(i) * int64_t{256} + int_accumulator(i);
#else
        const int64_t radix_scale =
            int64_t{1} << (8 * (kMaxDiagonal - diagonal));
        radix_accumulator(i) +=
            radix_scale * static_cast<int64_t>(int_accumulator(i));
#endif
      }
    }
#if INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES == 1
    constexpr bool flush_radix = true;
#else
    const bool flush_radix =
        ((k_block + 1) % INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES == 0) ||
        k0 + kTileK >= active_k_extent;
#endif
    if (flush_radix) {
      const double folded_weight = weights[kMaxDiagonal];
      CUTE_UNROLL
      for (int i = 0; i < size(radix_accumulator); ++i) {
        double_accumulator(i) +=
            folded_weight * static_cast<double>(radix_accumulator(i));
      }
#if INT8DFK_SM120_G1_EXPERIMENT_RADIX_KTILES > 1
      clear(radix_accumulator);
#endif
    }
#endif  // INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_RADIX_FOLD == 2
    CUTE_UNROLL
    for (int group = 0; group < 3; ++group) {
      const int first_diagonal = 2 * group;
      const int second_diagonal = first_diagonal + 1;
      clear(int_accumulator);
      clear(int_accumulator_secondary);
      CUTE_UNROLL
      for (int a_digit = 0; a_digit <= first_diagonal; ++a_digit) {
        const int b_digit = first_diagonal - a_digit;
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a[a_digit]), SmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
        cooperative_gemm(threadIdx.x, tiled_mma,
                         shared_a, shared_b, int_accumulator);
      }
      if (second_diagonal <= kMaxDiagonal) {
        CUTE_UNROLL
        for (int a_digit = 0; a_digit <= second_diagonal; ++a_digit) {
          const int b_digit = second_diagonal - a_digit;
          auto shared_a = make_tensor(
              make_smem_ptr(storage.a[a_digit]), SmemALayout{});
          auto shared_b = make_tensor(
              make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
          cooperative_gemm(threadIdx.x, tiled_mma,
                           shared_a, shared_b, int_accumulator_secondary);
        }
      }
      const int weight_diagonal =
          second_diagonal <= kMaxDiagonal ? second_diagonal : first_diagonal;
      const double weight = weights[weight_diagonal];
      CUTE_UNROLL
      for (int i = 0; i < size(int_accumulator); ++i) {
        const int combined = second_diagonal <= kMaxDiagonal
            ? int_accumulator(i) * 256 + int_accumulator_secondary(i)
            : int_accumulator(i);
        double_accumulator(i) += weight * static_cast<double>(combined);
      }
    }
#else
    CUTE_UNROLL
    for (int diagonal = 0; diagonal <= kMaxDiagonal; ++diagonal) {
#if INT8DFK_SM120_OPT_VARIANT == 13
      auto& diagonal_accumulator = diagonal_accumulators[diagonal];
#else
      clear(int_accumulator);
      auto& diagonal_accumulator = int_accumulator;
#endif
      CUTE_UNROLL
      for (int a_digit = 0; a_digit <= diagonal; ++a_digit) {
        const int b_digit = diagonal - a_digit;
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a[a_digit]), SmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b[b_digit]), SmemBLayout{});
        cooperative_gemm(threadIdx.x, tiled_mma,
                         shared_a, shared_b, diagonal_accumulator);
      }
#if INT8DFK_SM120_OPT_VARIANT == 12 || \
    INT8DFK_SM120_OPT_VARIANT == 15 || \
    INT8DFK_SM120_OPT_VARIANT == 16 || \
    INT8DFK_SM120_OPT_VARIANT == 17 || \
    INT8DFK_SM120_OPT_VARIANT == 27 || \
    INT8DFK_SM120_OPT_VARIANT == 28 || \
    INT8DFK_SM120_OPT_VARIANT == 19 || \
    INT8DFK_SM120_OPT_VARIANT == 23
      const double weight = weights[diagonal];
      CUTE_UNROLL
      for (int i = 0; i < size(diagonal_accumulator); ++i) {
        double_accumulator(i) +=
            weight * static_cast<double>(diagonal_accumulator(i));
      }
#endif
    }
#endif
#elif INT8DFK_SM120_OPT_VARIANT == 3
    CUTE_UNROLL
    for (int b_digit = 0; b_digit < kDigits; ++b_digit) {
      for (int index = threadIdx.x; index < kTileN * kTileK; index += blockDim.x) {
        const int local_column = index / kTileK;
        const int k = k0 + index - local_column * kTileK;
        const int global_column = column0 + local_column;
        int8_t value = 0;
        if (k_block < active_k_blocks && global_column < njp) {
          if (b_direct) {
            const int nu1 = coefficient_indices
                ? coefficient_indices[static_cast<int64_t>(tile_mu) * kp + k]
                : (k < b_nu_extent ? k + 1 : 0);
            if (nu1 > 0 && nu1 <= b_nu_extent) {
              value = coefficient_codes[(static_cast<int64_t>(b_digit) * b_nu_extent +
                                         nu1 - 1) * njp + global_column];
            }
          } else {
            value = coefficient_codes[((static_cast<int64_t>(tile_mu) * kDigits + b_digit) *
                                       njp + global_column) * kp + k];
          }
        }
        storage.b[tridir_smem_b_offset(
            local_column, index - local_column * kTileK)] = value;
      }
      __syncthreads();
      CUTE_UNROLL
      for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
        const int diagonal = a_digit + b_digit;
        if (diagonal > kMaxDiagonal) continue;
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a[a_digit]), TridirSmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b), TridirSmemBLayout{});
        clear(int_accumulator);
        cooperative_gemm(threadIdx.x, tiled_mma, shared_a, shared_b, int_accumulator);
        const double weight = weights[diagonal];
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
      for (int index = threadIdx.x; index < kTileM * kTileK;
           index += blockDim.x) {
        const int local_row = index / kTileK;
        const int k = k0 + index - local_row * kTileK;
        const int global_row = row0 + local_row;
        const int mu = static_cast<int>(r28::index_quotient(static_cast<unsigned>(global_row),static_cast<unsigned>(l_span_pad),r28_span_recip));
        const int l = global_row - mu * l_span_pad;
        int8_t value = 0;
        if (k_block < active_k_blocks && l < l_valid) {
          int pair_id = 0;
          if (pair_ids) {
            pair_id = pair_ids[static_cast<int64_t>(mu) * kp + k];
          } else if (k < nao) {
            const int hi = mu > k ? mu : k;
            const int lo = mu > k ? k : mu;
            pair_id = hi * (hi + 1) / 2 + lo + 1;
          }
          if (pair_id > 0 && pair_id <= triangle_pairs) {
            value = triangle[(static_cast<int64_t>(a_digit) * triangle_pairs + pair_id - 1) *
                             triangle_lstride + l_begin + l];
          }
        }
        storage.a[tridir_smem_a_offset(
            local_row, index - local_row * kTileK)] = value;
      }
      __syncthreads();
      CUTE_UNROLL
      for (int b_digit = 0; b_digit < kDigits; ++b_digit) {
        const int diagonal = a_digit + b_digit;
        if (diagonal > kMaxDiagonal) continue;
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a), TridirSmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b[b_digit]), TridirSmemBLayout{});
        clear(int_accumulator);
        cooperative_gemm(threadIdx.x, tiled_mma, shared_a, shared_b, int_accumulator);
        const double weight = weights[diagonal];
        CUTE_UNROLL
        for (int i = 0; i < size(int_accumulator); ++i) {
          double_accumulator(i) += weight * static_cast<double>(int_accumulator(i));
        }
      }
      __syncthreads();
    }
#else
    CUTE_UNROLL
    for (int a_digit = 0; a_digit < kDigits; ++a_digit) {
      CUTE_UNROLL
      for (int b_digit = 0; b_digit < kDigits; ++b_digit) {
        const int diagonal = a_digit + b_digit;
        if (diagonal > kMaxDiagonal) {
          continue;
        }
        auto shared_a = make_tensor(
            make_smem_ptr(storage.a[a_digit]), TridirSmemALayout{});
        auto shared_b = make_tensor(
            make_smem_ptr(storage.b[b_digit]), TridirSmemBLayout{});
        clear(int_accumulator);
        cooperative_gemm(threadIdx.x, tiled_mma,
                         shared_a, shared_b, int_accumulator);
        const double weight = weights[diagonal];
        CUTE_UNROLL
        for (int i = 0; i < size(int_accumulator); ++i) {
          double_accumulator(i) +=
              weight * static_cast<double>(int_accumulator(i));
        }
      }
    }
#endif
#if INT8DFK_SM120_OPT_VARIANT == 13
    const int completed_k_tiles = k0 / kTileK + 1;
    if ((completed_k_tiles % kIntegerAccumulationTiles) == 0 ||
        k0 + kTileK >= active_k_extent) {
      CUTE_UNROLL
      for (int diagonal = 0; diagonal <= kMaxDiagonal; ++diagonal) {
        const double weight = weights[diagonal];
        CUTE_UNROLL
        for (int i = 0; i < size(diagonal_accumulators[diagonal]); ++i) {
          double_accumulator(i) += weight * static_cast<double>(
              diagonal_accumulators[diagonal](i));
        }
        clear(diagonal_accumulators[diagonal]);
      }
    }
#endif
    __syncthreads();
  }

#if EXP_LDSM && EXP_LDSM_SCHED >= 3
  // The single exact radix fold of the whole K loop: sum_d 256^(4-d) sum_tiles
  // acc_d equals the archived per-tile fold (integer arithmetic, no overflow).
  CUTE_UNROLL
  for (int i = 0; i < 16; ++i) {
    int64_t folded = 0;
    CUTE_UNROLL
    for (int d = 0; d <= kMaxDiagonal; ++d) {
      folded += (int64_t{1} << (8 * (kMaxDiagonal - d))) *
          static_cast<int64_t>(static_cast<int32_t>(ldsm_acc[d][i]));
    }
    radix_accumulator(i) = folded;
  }
#endif
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_SCALE_CACHE
#if EXP_R24_HOIST
#if EXP_R41_X8
  // Only the flagged fallback reads the scales as doubles, straight from the prepared VRAM table.
  const double* const cached_row_scale = r28_prepared_scale + row0;
#else
  double* const cached_row_scale = r24_row_scale;
#endif
#else
  // The direct epilogue can retire the operand tile and cache one combined
  // (A scale / output base) value for each flattened (mu,l) row.
  double* const cached_row_scale =
      reinterpret_cast<double*>(&storage.a[0][0]);
#if EXP_R25_MODE != 9
  static_assert(kThreads >= kTileM, "one thread per cached row");
  if (threadIdx.x < kTileM) {
    const int local_row = static_cast<int>(threadIdx.x);
    const int cached_row = row0 + local_row;
    const int cached_mu = tile_mu;
    const int cached_l = cached_row - cached_mu * l_span_pad;
    if (cached_mu < nao && cached_l < l_valid) {
      cached_row_scale[local_row] =
#if EXP_R28_CACHE
          r28_prepared_scale[cached_row];
#elif EXP_R28_NR
          r27::metadata(r28::row_scale(
              r27::bits(a_scales[cached_row]), r27::bits(output_base[cached_mu]),
              r27::bits(weights[kMaxDiagonal]),
              INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE != 0));
#elif EXP_R27_MODE
          r27::metadata(r27::row_scale(
              r27::bits(a_scales[cached_row]), r27::bits(output_base[cached_mu]),
              r27::bits(weights[kMaxDiagonal]),
              INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE != 0));
#elif INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
          weights[kMaxDiagonal] * a_scales[cached_row] /
          output_base[cached_mu];
#else
          a_scales[cached_row] / output_base[cached_mu];
#endif
    }
  }
#endif  // EXP_R25_MODE != 9
#endif  // EXP_R24_HOIST
  __syncthreads();
#endif

  const int padded_nocc = (nocc + 3) & ~3;
  const int64_t output_plane = static_cast<int64_t>(naop) * output_kp;
#if INT8DFK_SM120_OPT_VARIANT == 16 || \
    (INT8DFK_SM120_OPT_VARIANT == 15 && \
     INT8DFK_SM120_G1_EXPERIMENT_EPILOGUE == 16)
  // SM100 G1_EPI_WIDE relies on a C-fragment whose register order already
  // contains sixteen consecutive columns.  SM120's mma.sync ownership is
  // interleaved, so first retile the five quantized planes into the retired
  // operand shared memory, then let the CTA issue contiguous vector stores.
  constexpr int kOutputStagePlane = kTileM * kTileN;
  static_assert(kOutputDigits * kOutputStagePlane <= sizeof(G1Sm120TridirShared),
                "wide epilogue must fit in retired operand shared memory");
  int8_t* const output_stage = reinterpret_cast<int8_t*>(&storage);
  CUTE_UNROLL
  for (int index = 0; index < size(double_accumulator); ++index) {
    const auto coordinate = thread_coordinates(index);
    const int local_row = get<0>(coordinate);
    const int local_column = get<1>(coordinate);
    const int row = row0 + local_row;
    const int column = column0 + local_column;
    const int mu = static_cast<int>(r28::index_quotient(static_cast<unsigned>(row),static_cast<unsigned>(l_span_pad),r28_span_recip));
    const int l = row - mu * l_span_pad;
    if (mu >= nao || l >= l_valid || column >= nocc) continue;
    const double value = double_accumulator(index) *
                         a_scales[row] * b_scales[column];
    long long quantized = __double2ll_rn(value / output_base[mu]);
    CUTE_UNROLL
    for (int digit = 0; digit < kOutputDigits; ++digit) {
      const int value_digit =
          static_cast<int>(((quantized + 128) & 255) - 128);
      output_stage[digit * kOutputStagePlane + local_row * kTileN +
                   local_column] = static_cast<int8_t>(value_digit);
      quantized = (quantized - value_digit) >> 8;
    }
  }
  __syncthreads();

  constexpr int kColumnsPerWideStore = 16;
  constexpr int kWideStoresPerRow = kTileN / kColumnsPerWideStore;
  constexpr int kWideStoresPerPlane = kTileM * kWideStoresPerRow;
  constexpr int kWideStoreUnits = kOutputDigits * kWideStoresPerPlane;
  for (int unit = threadIdx.x; unit < kWideStoreUnits;
       unit += blockDim.x) {
    const int digit = unit / kWideStoresPerPlane;
    const int within_plane = unit - digit * kWideStoresPerPlane;
    const int local_row = within_plane / kWideStoresPerRow;
    const int local_column =
        (within_plane - local_row * kWideStoresPerRow) *
        kColumnsPerWideStore;
    const int row = row0 + local_row;
    const int column = column0 + local_column;
    const int mu = static_cast<int>(r28::index_quotient(static_cast<unsigned>(row),static_cast<unsigned>(l_span_pad),r28_span_recip));
    const int l = row - mu * l_span_pad;
    if (mu >= nao || l >= l_valid || column >= nocc) continue;
    int8_t* const destination = output_codes +
        static_cast<int64_t>(digit) * output_plane +
        static_cast<int64_t>(mu) * output_kp +
        static_cast<int64_t>(l) * padded_nocc + column;
    const int8_t* const source = output_stage +
        digit * kOutputStagePlane + local_row * kTileN + local_column;
    if (column + kColumnsPerWideStore <= nocc &&
        (reinterpret_cast<uintptr_t>(destination) & 15u) == 0) {
      *reinterpret_cast<int4*>(destination) =
          *reinterpret_cast<const int4*>(source);
      continue;
    }
    CUTE_UNROLL
    for (int chunk = 0; chunk < kColumnsPerWideStore; chunk += 4) {
      if (column + chunk + 4 <= nocc) {
        *reinterpret_cast<uint32_t*>(destination + chunk) =
            *reinterpret_cast<const uint32_t*>(source + chunk);
      } else {
        CUTE_UNROLL
        for (int lane = 0; lane < 4; ++lane) {
          if (column + chunk + lane < nocc)
            destination[chunk + lane] = source[chunk + lane];
        }
      }
    }
  }
#elif INT8DFK_SM120_OPT_VARIANT == 28 || \
      (INT8DFK_SM120_OPT_VARIANT == 15 && \
       INT8DFK_SM120_G1_EXPERIMENT_EPILOGUE == 28)
  // The SM80-compatible m16n8 fragment gives every lane two adjacent columns,
  // and four adjacent lanes form one contiguous eight-column row segment.
  // Quantize each lane pair, exchange the five packed byte pairs within that
  // four-lane group, and let its leader issue one 8-byte store per digit.
  // Unlike this does not round-trip the output tile through shared memory.
  static_assert((size(double_accumulator) % 2) == 0,
                "warp-packed epilogue requires adjacent fragment pairs");
  const unsigned warp_mask = __activemask();
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int lane_in_quad = lane & 3;
  const int quad_leader = lane & ~3;
  const unsigned quad_mask = 0xfu << quad_leader;

  CUTE_UNROLL
  for (int index = 0; index < size(double_accumulator); index += 2) {
    const auto coordinate0 = thread_coordinates(index);
    const auto coordinate1 = thread_coordinates(index + 1);
    const int local_row0 = get<0>(coordinate0);
    const int local_row1 = get<0>(coordinate1);
    const int local_column0 = get<1>(coordinate0);
    const int local_column1 = get<1>(coordinate1);
    const int row0_global = row0 + local_row0;
    const int row1_global = row0 + local_row1;
    const int column0_global = column0 + local_column0;
    const int column1_global = column0 + local_column1;
    const int mu0 = static_cast<int>(r28::index_quotient(static_cast<unsigned>(row0_global),static_cast<unsigned>(l_span_pad),r28_span_recip));
    const int mu1 = static_cast<int>(r28::index_quotient(static_cast<unsigned>(row1_global),static_cast<unsigned>(l_span_pad),r28_span_recip));
    const int l0 = row0_global - mu0 * l_span_pad;
    const int l1 = row1_global - mu1 * l_span_pad;
    const bool valid0 = mu0 < nao && l0 < l_valid && column0_global < nocc;
    const bool valid1 = mu1 < nao && l1 < l_valid && column1_global < nocc;

    long long quantized0 = 0;
    long long quantized1 = 0;
    if (valid0) {
      const double value0 = double_accumulator(index) *
                            a_scales[row0_global] * b_scales[column0_global];
      quantized0 = __double2ll_rn(value0 / output_base[mu0]);
    }
    if (valid1) {
      const double value1 = double_accumulator(index + 1) *
                            a_scales[row1_global] * b_scales[column1_global];
      quantized1 = __double2ll_rn(value1 / output_base[mu1]);
    }

    uint16_t packed_digits[kOutputDigits]{};
    CUTE_UNROLL
    for (int digit = 0; digit < kOutputDigits; ++digit) {
      const int value_digit0 =
          static_cast<int>(((quantized0 + 128) & 255) - 128);
      const int value_digit1 =
          static_cast<int>(((quantized1 + 128) & 255) - 128);
      packed_digits[digit] =
          static_cast<uint16_t>(static_cast<uint8_t>(value_digit0)) |
          (static_cast<uint16_t>(static_cast<uint8_t>(value_digit1)) << 8);
      quantized0 = (quantized0 - value_digit0) >> 8;
      quantized1 = (quantized1 - value_digit1) >> 8;
    }

    const int leader_row = __shfl_sync(warp_mask, row0_global, quad_leader);
    const int leader_column =
        __shfl_sync(warp_mask, column0_global, quad_leader);
    const bool fragment_pair = row0_global == row1_global &&
                               column1_global == column0_global + 1;
    const bool quad_layout = fragment_pair && row0_global == leader_row &&
                             column0_global == leader_column + 2 * lane_in_quad;
    const unsigned ready_mask =
        __ballot_sync(warp_mask, quad_layout && valid0 && valid1);
    const bool full_quad = (ready_mask & quad_mask) == quad_mask;
    const int leader_mu = static_cast<int>(r28::index_quotient(static_cast<unsigned>(leader_row),static_cast<unsigned>(l_span_pad),r28_span_recip));
    const int leader_l = leader_row - leader_mu * l_span_pad;
    const int64_t leader_offset =
        static_cast<int64_t>(leader_mu) * output_kp +
        static_cast<int64_t>(leader_l) * padded_nocc + leader_column;
    const uintptr_t leader_address = reinterpret_cast<uintptr_t>(output_codes) +
        static_cast<uintptr_t>(leader_offset);
    const bool wide_store = full_quad && (leader_address & 7u) == 0;

    CUTE_UNROLL
    for (int digit = 0; digit < kOutputDigits; ++digit) {
      const uint32_t own_pair = packed_digits[digit];
      uint64_t packed_quad = 0;
      CUTE_UNROLL
      for (int source_lane = 0; source_lane < 4; ++source_lane) {
        packed_quad |= static_cast<uint64_t>(__shfl_sync(
                           warp_mask, own_pair, quad_leader + source_lane) &
                       0xffffu) << (16 * source_lane);
      }
      if (wide_store) {
        if (lane_in_quad == 0) {
          auto* destination = output_codes +
              static_cast<int64_t>(digit) * output_plane + leader_offset;
          *reinterpret_cast<uint64_t*>(destination) = packed_quad;
        }
      } else {
        if (valid0 && valid1 && fragment_pair) {
          const int64_t offset0 =
              static_cast<int64_t>(mu0) * output_kp +
              static_cast<int64_t>(l0) * padded_nocc + column0_global;
          auto* destination = output_codes +
              static_cast<int64_t>(digit) * output_plane + offset0;
          if ((reinterpret_cast<uintptr_t>(destination) & 1u) == 0) {
            *reinterpret_cast<uint16_t*>(destination) = packed_digits[digit];
          } else {
            destination[0] = static_cast<int8_t>(own_pair & 0xffu);
            destination[1] = static_cast<int8_t>((own_pair >> 8) & 0xffu);
          }
        } else {
          if (valid0) {
            const int64_t offset0 =
                static_cast<int64_t>(mu0) * output_kp +
                static_cast<int64_t>(l0) * padded_nocc + column0_global;
            output_codes[static_cast<int64_t>(digit) * output_plane + offset0] =
                static_cast<int8_t>(own_pair & 0xffu);
          }
          if (valid1) {
            const int64_t offset1 =
                static_cast<int64_t>(mu1) * output_kp +
                static_cast<int64_t>(l1) * padded_nocc + column1_global;
            output_codes[static_cast<int64_t>(digit) * output_plane + offset1] =
                static_cast<int8_t>((own_pair >> 8) & 0xffu);
          }
        }
      }
    }
  }
#else
#if EXP_SMEM_EPI && !INT8DFK_SM120_G1_FP64_BOUNDARY
#if !(INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 3 && \
      INT8DFK_SM120_G1_EXPERIMENT_SCALE_CACHE && \
      INT8DFK_SM120_G1_DENSE_TMA)
#error "EXP_SMEM_EPI requires the V42 bounded-INT64 radix, scale-cache TRIDIR path"
#endif
  {
    // Staged OURS epilogue.  Values, FP64 rounding order, round-to-nearest-
    // even and the signed base-256 digits are unchanged.  Each thread writes
    // its fragment's digit pairs into the retired B operand tile; the CTA then
    // writes every output row segment with aligned coalesced stores instead
    // of five scattered 16-bit stores per element pair (8x store sectors).
    static_assert(kTileM == 64 && kTileN == 32 && kThreads == 128,
                  "staged epilogue is written for the 64x32 tile, 128 threads");
    static_assert(size(radix_accumulator) % 2 == 0,
                  "paired accumulator fragments");
    constexpr int kStagePlane = kTileM * kTileN;
    static_assert(static_cast<size_t>(kOutputDigits) * kStagePlane <=
                      sizeof(storage.b),
                  "five staged planes must fit in the retired B tile");
    uint8_t* const stage = reinterpret_cast<uint8_t*>(&storage.b[0][0]);
#if EXP_SMEM_CALL
    {
      static_assert(size(radix_accumulator) == 16, "sixteen accumulators per thread");
      static_assert(512 + 16 * kThreads * 10 <= sizeof(storage.a),
                    "parked accumulators and coordinates fit in the retired A tile");
      long long* const acc_smem = reinterpret_cast<long long*>(
          reinterpret_cast<unsigned char*>(&storage.a[0][0]) + 512);
      uint16_t* const coord_smem = reinterpret_cast<uint16_t*>(
          reinterpret_cast<unsigned char*>(&storage.a[0][0]) + 512 + 16 * kThreads * 8);
      const int tid = static_cast<int>(threadIdx.x);
      CUTE_UNROLL
      for (int index = 0; index < 16; ++index) {
        const auto coordinate = thread_coordinates(index);
#if !EXP_R31_DIRECT
        acc_smem[index * kThreads + tid] = radix_accumulator(index);
#endif
#if !EXP_R24_CLEAN
        coord_smem[index * kThreads + tid] = static_cast<uint16_t>(
            (get<0>(coordinate) << 8) | get<1>(coordinate));
#else
        (void)coordinate;
#endif
      }
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
      const double weight4 = 1.0;
#else
      const double weight4 = weights[kMaxDiagonal];
#endif
#if EXP_R24_CLEAN
      (void)coord_smem;
      (void)weight4;
      g1_r24_staged_epilogue(stage, acc_smem,
#if EXP_R31_DIRECT
                             radix_accumulator,
#endif
#if EXP_R36_HOIST
                             r36_row_dec, r36_col_dec,
#endif
#if EXP_R41_X8
                             r41_parts,
#endif
#if EXP_R44_LIVE
                             r44_live,
#endif
                             cached_row_scale, b_scales,
                             output_codes, row0, column0, tile_mu, l_span_pad, l_valid,
                             nocc, padded_nocc, output_kp, output_plane);
#else
#if EXP_EPI_ILP
      g1_tridir_staged_epilogue_ilp(stage, acc_smem, coord_smem, cached_row_scale, b_scales,
#else
      g1_tridir_staged_epilogue(stage, acc_smem, coord_smem, cached_row_scale, b_scales,
#endif
                                output_codes, row0, column0, tile_mu, l_span_pad, l_valid,
                                nocc, padded_nocc, output_kp, output_plane, weight4);
#endif  // EXP_R24_CLEAN
    }
    if (true) return;
#endif
    // All 64 rows of a tile share mu because l_span_pad is a multiple of 128.
    const int l_tile0 = row0 - tile_mu * l_span_pad;
    CUTE_UNROLL
    for (int index = 0; index < size(radix_accumulator); index += 2) {
      const auto coordinate0 = thread_coordinates(index);
      const auto coordinate1 = thread_coordinates(index + 1);
      const int r0 = get<0>(coordinate0);
      const int c0 = get<1>(coordinate0);
      const int r1 = get<0>(coordinate1);
      const int c1 = get<1>(coordinate1);
      long long q0 = 0;
      long long q1 = 0;
      if (l_tile0 + r0 < l_valid && column0 + c0 < nocc) {
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
        const double contraction =
            int8dfk_exp::ll2d(radix_accumulator(index));
#else
        const double contraction = weights[kMaxDiagonal] *
            int8dfk_exp::ll2d(radix_accumulator(index));
#endif
        const double value =
            contraction * cached_row_scale[r0] * b_scales[column0 + c0];
        q0 = int8dfk_exp::rne_ll(value);
      }
      if (l_tile0 + r1 < l_valid && column0 + c1 < nocc) {
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
        const double contraction =
            static_cast<double>(radix_accumulator(index + 1));
#else
        const double contraction = weights[kMaxDiagonal] *
            static_cast<double>(radix_accumulator(index + 1));
#endif
        const double value =
            contraction * cached_row_scale[r1] * b_scales[column0 + c1];
        q1 = int8dfk_exp::rne_ll(value);
      }
      // digit_d = byte_d(q + 0x8080808080) ^ 0x80 (independent digits).
      const unsigned long long y0 =
          static_cast<unsigned long long>(q0) + 0x8080808080ull;
      const unsigned long long y1 =
          static_cast<unsigned long long>(q1) + 0x8080808080ull;
      const uint32_t lo0 = static_cast<uint32_t>(y0) ^ 0x80808080u;
      const uint32_t lo1 = static_cast<uint32_t>(y1) ^ 0x80808080u;
      const uint32_t hi0 = static_cast<uint32_t>(y0 >> 32) ^ 0x80u;
      const uint32_t hi1 = static_cast<uint32_t>(y1 >> 32) ^ 0x80u;
      if (r0 == r1 && c1 == c0 + 1 && (c0 & 1) == 0) {
        uint8_t* const p = stage + int8dfk_exp::stage_offset(r0, c0);
        *reinterpret_cast<uint16_t*>(p + 0 * kStagePlane) =
            static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0040));
        *reinterpret_cast<uint16_t*>(p + 1 * kStagePlane) =
            static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0051));
        *reinterpret_cast<uint16_t*>(p + 2 * kStagePlane) =
            static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0062));
        *reinterpret_cast<uint16_t*>(p + 3 * kStagePlane) =
            static_cast<uint16_t>(__byte_perm(lo0, lo1, 0x0073));
        *reinterpret_cast<uint16_t*>(p + 4 * kStagePlane) =
            static_cast<uint16_t>(__byte_perm(hi0, hi1, 0x0040));
      } else {
        uint8_t* const p0 = stage + int8dfk_exp::stage_offset(r0, c0);
        uint8_t* const p1 = stage + int8dfk_exp::stage_offset(r1, c1);
        p0[0 * kStagePlane] = static_cast<uint8_t>(lo0);
        p0[1 * kStagePlane] = static_cast<uint8_t>(lo0 >> 8);
        p0[2 * kStagePlane] = static_cast<uint8_t>(lo0 >> 16);
        p0[3 * kStagePlane] = static_cast<uint8_t>(lo0 >> 24);
        p0[4 * kStagePlane] = static_cast<uint8_t>(hi0);
        p1[0 * kStagePlane] = static_cast<uint8_t>(lo1);
        p1[1 * kStagePlane] = static_cast<uint8_t>(lo1 >> 8);
        p1[2 * kStagePlane] = static_cast<uint8_t>(lo1 >> 16);
        p1[3 * kStagePlane] = static_cast<uint8_t>(lo1 >> 24);
        p1[4 * kStagePlane] = static_cast<uint8_t>(hi1);
      }
    }
    __syncthreads();
    // Invalid rows are not written.  A written vector starts at a valid
    // column and never crosses padded_nocc (a multiple of the vector width
    // in the selected path); its bytes beyond nocc are the zero padding that
    // clear_g1_padding has already written on this stream.
    const int tid = static_cast<int>(threadIdx.x);
    int8_t* const tile_out = output_codes +
        static_cast<int64_t>(tile_mu) * output_kp + column0;
    const uintptr_t out_align = reinterpret_cast<uintptr_t>(output_codes) |
        static_cast<uintptr_t>(output_plane) |
        static_cast<uintptr_t>(output_kp);
    if ((padded_nocc & 15) == 0 && (out_align & 15) == 0) {
      const int r = tid >> 1;
      const int h = tid & 1;
      if (l_tile0 + r < l_valid && column0 + 16 * h < nocc) {
        const int source =
            r * kTileN + (((4 * h) ^ (((r >> 2) & 1) << 2)) << 2);
        int8_t* const target = tile_out +
            static_cast<int64_t>(l_tile0 + r) * padded_nocc + 16 * h;
        CUTE_UNROLL
        for (int digit = 0; digit < kOutputDigits; ++digit) {
          *reinterpret_cast<int4*>(target + digit * output_plane) =
              *reinterpret_cast<const int4*>(stage + digit * kStagePlane + source);
        }
      }
    } else if ((padded_nocc & 7) == 0 && (out_align & 7) == 0) {
      const int w = tid & 3;
      CUTE_UNROLL
      for (int part = 0; part < 2; ++part) {
        const int r = (tid >> 2) + 32 * part;
        if (l_tile0 + r < l_valid && column0 + 8 * w < nocc) {
          const int source =
              r * kTileN + (((2 * w) ^ (((r >> 2) & 1) << 2)) << 2);
          int8_t* const target = tile_out +
              static_cast<int64_t>(l_tile0 + r) * padded_nocc + 8 * w;
          CUTE_UNROLL
          for (int digit = 0; digit < kOutputDigits; ++digit) {
            *reinterpret_cast<uint2*>(target + digit * output_plane) =
                *reinterpret_cast<const uint2*>(stage + digit * kStagePlane + source);
          }
        }
      }
    } else if ((out_align & 3) == 0) {
      const int w = tid & 7;
      CUTE_UNROLL
      for (int part = 0; part < 4; ++part) {
        const int r = (tid >> 3) + 16 * part;
        if (l_tile0 + r < l_valid && column0 + 4 * w < nocc) {
          const int source = r * kTileN + ((w ^ (((r >> 2) & 1) << 2)) << 2);
          int8_t* const target = tile_out +
              static_cast<int64_t>(l_tile0 + r) * padded_nocc + 4 * w;
          CUTE_UNROLL
          for (int digit = 0; digit < kOutputDigits; ++digit) {
            *reinterpret_cast<uint32_t*>(target + digit * output_plane) =
                *reinterpret_cast<const uint32_t*>(stage + digit * kStagePlane + source);
          }
        }
      }
    } else {
      for (int unit = tid; unit < kTileM * kTileN; unit += kThreads) {
        const int r = unit / kTileN;
        const int c = unit - r * kTileN;
        if (l_tile0 + r < l_valid && column0 + c < nocc) {
          int8_t* const target = tile_out +
              static_cast<int64_t>(l_tile0 + r) * padded_nocc + c;
          const int source = int8dfk_exp::stage_offset(r, c);
          CUTE_UNROLL
          for (int digit = 0; digit < kOutputDigits; ++digit) {
            target[digit * output_plane] =
                static_cast<int8_t>(stage[digit * kStagePlane + source]);
          }
        }
      }
    }
  }
#else
#if EXP_PAIR_STORE
  static_assert(size(radix_accumulator) % 2 == 0, "paired accumulator fragments");
  long long pending_q = 0;
  int64_t pending_offset = 0;
  bool pending_valid = false;
#endif
  CUTE_UNROLL
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64
  for (int index = 0; index < size(radix_accumulator); ++index) {
#else
  for (int index = 0; index < size(double_accumulator); ++index) {
#endif
    const auto coordinate = thread_coordinates(index);
    const int row = row0 + get<0>(coordinate);
    const int column = column0 + get<1>(coordinate);
    const int mu = static_cast<int>(r28::index_quotient(static_cast<unsigned>(row),static_cast<unsigned>(l_span_pad),r28_span_recip));
    const int l = row - mu * l_span_pad;
    if (mu >= nao || l >= l_valid || column >= nocc) {
#if EXP_PAIR_STORE
      if ((index & 1) && pending_valid)
        int8dfk_exp::single5(output_codes, output_plane, pending_offset, pending_q);
      pending_valid = false;
#endif
      continue;
    }
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 1
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
    const double contraction =
        int8dfk_exp::ll2d(radix_accumulator(index)) * 16777216.0 +
        static_cast<double>(radix_accumulator_secondary(index));
#else
    const double contraction = weights[kMaxDiagonal] *
        (int8dfk_exp::ll2d(radix_accumulator(index)) * 16777216.0 +
         static_cast<double>(radix_accumulator_secondary(index)));
#endif
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 2
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
    const double contraction =
        static_cast<double>(radix_carry_accumulator(index)) *
            18446744073709551616.0 +
        int8dfk_exp::ll2d(radix_accumulator(index));
#else
    const double contraction = weights[kMaxDiagonal] *
        (static_cast<double>(radix_carry_accumulator(index)) *
             18446744073709551616.0 +
         int8dfk_exp::ll2d(radix_accumulator(index)));
#endif
#elif INT8DFK_SM120_OPT_VARIANT == 15 && \
      INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 3
#if INT8DFK_SM120_G1_EXPERIMENT_DEFER_WEIGHT_SCALE
    const double contraction = int8dfk_exp::ll2d(radix_accumulator(index));
#else
    const double contraction =
        weights[kMaxDiagonal] * int8dfk_exp::ll2d(radix_accumulator(index));
#endif
#else
    const double contraction = double_accumulator(index);
#endif
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_SCALE_CACHE
    const double value =
        contraction * cached_row_scale[row - row0] * b_scales[column];
#if INT8DFK_SM120_G1_FP64_BOUNDARY
    const double rounding_input = value;
#else
    long long quantized = int8dfk_exp::rne_ll(value);
#endif
#else
    const double value = contraction * a_scales[row] * b_scales[column];
#if INT8DFK_SM120_G1_FP64_BOUNDARY
    const double rounding_input = value / output_base[mu];
#else
    long long quantized = __double2ll_rn(value / output_base[mu]);
#endif
#endif
    const int64_t output_offset =
        static_cast<int64_t>(mu) * output_kp +
        static_cast<int64_t>(l) * padded_nocc + column;
#if INT8DFK_SM120_G1_FP64_BOUNDARY
    // Non-fusion: store the unrounded operand of the INT8 conversion.
    // output_codes points to the FP64 boundary buffer in this build.
    (void)output_plane;
    reinterpret_cast<double*>(output_codes)[output_offset] = rounding_input;
#elif EXP_PAIR_STORE
    if ((index & 1) == 0) {
      pending_q = quantized;
      pending_offset = output_offset;
      pending_valid = true;
    } else {
      if (pending_valid)
        int8dfk_exp::pair5(output_codes, output_plane, pending_offset, pending_q,
                         output_offset, quantized);
      else
        int8dfk_exp::single5(output_codes, output_plane, output_offset, quantized);
      pending_valid = false;
    }
#else
    CUTE_UNROLL
    for (int digit = 0; digit < kOutputDigits; ++digit) {
      const int value_digit =
          static_cast<int>(((quantized + 128) & 255) - 128);
      output_codes[static_cast<int64_t>(digit) * output_plane + output_offset] =
          static_cast<int8_t>(value_digit);
      quantized = (quantized - value_digit) >> 8;
    }
#endif
  }
#endif  // EXP_SMEM_EPI
#endif
}

}  // namespace int8dfk_sm120_g1

#if INT8DFK_SM120_G1_FP64_BOUNDARY
#include "g1_fp64_boundary_sm120.cuh"
#endif

#if EXP_ZSTATS
// [0..4] K64 tiles whose A digit plane d is zero, [5..9] same for B,
// [10] K64 tiles, [11] active digit pairs, [12] dead CTAs, [13] CTAs.
extern "C" __attribute__((visibility("default")))
int int8dfk_exp_zstats(unsigned long long* out, int n, int reset) {
  if (!out || n < 16) return -1;
  cudaError_t e = cudaDeviceSynchronize();
  if (e == cudaSuccess) e = cudaMemcpyFromSymbol(out, int8dfk_exp::g_zstats, 16 * sizeof(unsigned long long));
  if (e == cudaSuccess && reset) {
    const unsigned long long zero[16] = {};
    e = cudaMemcpyToSymbol(int8dfk_exp::g_zstats, zero, sizeof(zero));
  }
  return static_cast<int>(e);
}
#endif

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g1_fused64_ws3(
    uint64_t stream_value, const int8_t* a_codes,
    const int8_t* b_codes, const double* a_scales,
    const double* b_scales, const double* weights,
    int8_t* output_codes, const double* output_base,
    int n_i_pad, int n_i_real, int nao, int naux, int nocc,
    int kp, int njp, int naop, int output_kp, int packed) {
  using namespace int8dfk_sm120_g1;
#if defined(EXP_R48_RED) && EXP_R48_RED
  int8dfk_r48::forget(output_codes);  // dense G1: no L-block announcement, G2 reduces per call
#endif
  if (!a_codes || !b_codes || !a_scales || !b_scales || !weights ||
      !output_codes || !output_base || n_i_pad <= 0 ||
      (n_i_pad % 128) != 0 || n_i_real <= 0 || n_i_real > n_i_pad ||
      nao <= 0 || naux <= 0 || nocc <= 0 || nocc > njp ||
      naop < nao || (naop % 128) != 0 ||
      output_kp < naux * nocc || (output_kp % 128) != 0 ||
      (packed != 1 && packed != 4) ||
      !((kp == 128 && njp == 64) ||
        (kp == 256 && njp == 64) ||
        (kp == 384 && njp == 80))) {
    return -8;
  }

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
  const int64_t output_plane = static_cast<int64_t>(naop) * output_kp;
#if INT8DFK_SM120_G1_FP64_BOUNDARY
  // G1 writes FP64 to the boundary buffer.  The separate G2 input
  // preparation writes every code byte, so the planes are not cleared here.
  const cudaError_t clear_status = int8dfk_exp::clear(output_codes, 1, n_i_real, naop, nocc, output_kp, 0, stream);
  if (clear_status != cudaSuccess) return static_cast<int>(clear_status);
  const auto boundary_layout =
      int8dfk_sm120_g1_fp64_boundary::Layout::dense(n_i_real, naop, nocc,
                                                    output_kp);
  if (!boundary_layout.fits()) return -8;
  int8dfk_sm120_g1_fp64_boundary::Call boundary(stream, boundary_layout);
  cudaError_t status = boundary.begin();
  if (status != cudaSuccess) {
    return static_cast<int>(status);
  }
  int8_t* const g1_output = boundary.g1_output();
#else
  cudaError_t status = int8dfk_exp::clear(output_codes, 1, n_i_real, naop, nocc, output_kp, 0, stream);
  if (status != cudaSuccess) {
    return static_cast<int>(status);
  }
  int8_t* const g1_output = output_codes;
#if EXP_R44_LIVE
  int8dfk_r44::invalidate(output_codes);  // dense G1 does not report liveness
#endif
#endif
  const int m_tiles = n_i_pad / kTileM;
  const int n_tiles = (njp + kTileN - 1) / kTileN;
#if INT8DFK_SM120_G1_DYNAMIC_SHARED
  status = cudaFuncSetAttribute(
      g1_sm120_dense_device, cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(sizeof(G1Sm120Shared)));
  if (status != cudaSuccess) return static_cast<int>(status);
  constexpr size_t dynamic_shared_bytes = sizeof(G1Sm120Shared);
#else
  constexpr size_t dynamic_shared_bytes = 0;
#endif
#if INT8DFK_SM120_G1_DENSE_TMA
  CUtensorMap* tma_descriptors = nullptr;
  status = prepare_dense_tma_descriptors(a_codes, b_codes, n_i_pad, njp, kp,
                                         stream, &tma_descriptors);
  if (status != cudaSuccess) return static_cast<int>(status);
#endif
  g1_sm120_dense_device<<<m_tiles * n_tiles, kThreads,
                          dynamic_shared_bytes, stream>>>(
      a_codes, b_codes, a_scales, b_scales, weights,
      g1_output, output_base,
#if INT8DFK_SM120_G1_DENSE_TMA
      tma_descriptors,
#endif
      n_i_pad, n_i_real, njp, kp,
      naop, nocc, output_kp);
  const cudaError_t launch_status = cudaPeekAtLastError();
#if INT8DFK_SM120_G1_DENSE_TMA
  const cudaError_t free_status = cudaFreeAsync(tma_descriptors, stream);
  if (launch_status != cudaSuccess) return static_cast<int>(launch_status);
  if (free_status != cudaSuccess) return static_cast<int>(free_status);
#endif
#if INT8DFK_SM120_G1_FP64_BOUNDARY
  if (launch_status != cudaSuccess) return static_cast<int>(launch_status);
  return static_cast<int>(boundary.finish(output_codes));
#else
  return static_cast<int>(launch_status);
#endif
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g1_fused64_supported(int kp, int njp) {
  return ((kp == 128 && njp == 64) ||
          (kp == 256 && njp == 64) ||
          (kp == 384 && njp == 80)) ? 1 : 0;
}

#if EXP_R21_KA
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <unistd.h>
namespace r21 {
constexpr int kBlock = 64;

// Largest active K64 prefix of each mu over the L block's 128-row tiles; the
// kernel never reads past min(kp, active blocks * 64) of its own row block.
__global__ void kblk_kernel(const int* __restrict__ kc_off, int nao, int kp, int l_tiles,
                            int* __restrict__ kblk) {
  const int mu = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (mu >= nao) return;
  const int kmax = kp / kBlock;
  int m = kmax;
  if (kc_off) {
    m = 0;
    for (int t = 0; t < l_tiles; ++t) {
      const int rb = mu * l_tiles + t;
      const int v = kc_off[rb + 1] - kc_off[rb];
      m = v > m ? v : m;
    }
    m = m < kmax ? m : kmax;
  }
  kblk[mu] = m;
}

__global__ void uniform_base_kernel(int nao, int stride, int* __restrict__ base) {
  const int mu = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (mu < nao) base[mu] = mu * stride;
}

// One CTA = one (64-l chunk, K64 block, mu) for all five digits.  Values are
// exactly the operand bytes the TRIDIR producer stages (zero for invalid
// pairs and for l >= l_valid).
template <int Mode>
__global__ __launch_bounds__(256) void build_kernel(
    const int8_t* __restrict__ triangle, const int* __restrict__ pair_ids,
    const int* __restrict__ kblk, const int* __restrict__ base,
    int nao, int kp, int64_t npair, int lstride, int l_begin, int l_span_pad,
    int l_valid, int8_t* __restrict__ out) {
  const int lc = static_cast<int>(blockIdx.x);
  const int kb = static_cast<int>(blockIdx.y);
  const int mu = static_cast<int>(blockIdx.z);
  if (kb >= kblk[mu]) return;
  __shared__ uint32_t tile[kBlock][kBlock / 4 + 1];
  const int t = static_cast<int>(threadIdx.x);
  const int kl = t >> 2;
  const int chunk = t & 3;
  const int k = kb * kBlock + kl;
  const int l = lc * kBlock + chunk * 16;
  int pid = 0;
  if (pair_ids) {
    pid = pair_ids[static_cast<int64_t>(mu) * kp + k];
  } else if (k < nao) {
    const int hi = mu > k ? mu : k;
    const int lo = mu > k ? k : mu;
    pid = hi * (hi + 1) / 2 + lo + 1;
  }
  const bool valid = pid > 0 && pid <= npair;
  const int64_t tile_index = static_cast<int64_t>(base[mu]) + kb;
  for (int digit = 0; digit < 5; ++digit) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (valid && l < l_valid) {
      const int8_t* src = triangle +
          (static_cast<int64_t>(digit) * npair + pid - 1) * lstride + l_begin + l;
      const int bytes = l_valid - l >= 16 ? 16 : l_valid - l;
      if (bytes == 16 && (reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
        v = *reinterpret_cast<const uint4*>(src);
      } else {
        uint8_t* d = reinterpret_cast<uint8_t*>(&v);
        for (int j = 0; j < 16; ++j)
          if (j < bytes) d[j] = static_cast<uint8_t>(src[j]);
      }
    }
    if (Mode == 2) {
      *reinterpret_cast<uint4*>(out + ((tile_index * 5 + digit) * kBlock + kl) *
                                          static_cast<int64_t>(l_span_pad) + l) = v;
    } else {
      tile[kl][chunk * 4 + 0] = v.x;
      tile[kl][chunk * 4 + 1] = v.y;
      tile[kl][chunk * 4 + 2] = v.z;
      tile[kl][chunk * 4 + 3] = v.w;
      __syncthreads();
      const int l2 = t >> 2;
      const int c2 = t & 3;
      uint32_t o[4];
      for (int w = 0; w < 4; ++w) {
        uint32_t word = 0u;
        for (int b = 0; b < 4; ++b) {
          const uint32_t s = tile[c2 * 16 + 4 * w + b][l2 >> 2];
          word |= ((s >> (8 * (l2 & 3))) & 0xffu) << (8 * b);
        }
        o[w] = word;
      }
      *reinterpret_cast<uint4*>(out + ((tile_index * 5 + digit) * static_cast<int64_t>(l_span_pad) +
                                       lc * kBlock + l2) * kBlock + c2 * 16) =
          make_uint4(o[0], o[1], o[2], o[3]);
      __syncthreads();
    }
  }
}

// Zero 32-byte chunk census over rows [row0, row0 + rows) of a strided 2D
// region; bytes at or past `valid` within a row count as zero (ZC32 proxy).
__global__ void zero_chunk_kernel(const int8_t* __restrict__ p, int64_t rows, int64_t stride,
                                  int row_bytes, int valid, unsigned long long* counts) {
  const int per_row = row_bytes / 32;
  const int64_t total = rows * per_row;
  unsigned long long zero = 0, all = 0;
  for (int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; c < total;
       c += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t row = c / per_row;
    const int col = static_cast<int>(c - row * per_row) * 32;
    const int8_t* q = p + row * stride + col;
    bool z = true;
    for (int j = 0; j < 32; j += 4) {
      if (col + j >= valid) break;
      uint32_t w;
      memcpy(&w, q + j, 4);
      if (col + j + 4 > valid) w &= (1u << (8 * (valid - col - j))) - 1u;
      if (w) { z = false; break; }
    }
    zero += z;
    ++all;
  }
  atomicAdd(&counts[0], zero);
  atomicAdd(&counts[1], all);
}

struct Entry {
  const void* triangle = nullptr;
  const void* pair_ids = nullptr;
  const void* kc_off = nullptr;
  int nao = 0, kp = 0, l_begin = 0, l_span_pad = 0, l_valid = 0, lstride = 0;
  int64_t npair = 0;
  int8_t* data = nullptr;
  int* base = nullptr;
  int* kblk = nullptr;
  int64_t tiles = 0;
  size_t bytes = 0;
};

struct State {
  bool init = false;
  bool persist = false;
  bool zc_stats = false;
  std::string log_dir, dump_dir;
  std::vector<Entry> cache;
  Entry transient;
  size_t transient_capacity = 0;
  int base_nao = 0;
  cudaEvent_t last_use = nullptr;
  bool dumped_ids = false;
  std::vector<int> dumped_lbegin;
};

State& state() {
  static State s;
  return s;
}

void log_line(const State& s, const std::string& line) {
  if (s.log_dir.empty()) return;
  const std::string path = s.log_dir + "/ka_" + std::to_string(getpid()) + ".jsonl";
  if (FILE* f = std::fopen(path.c_str(), "a")) {
    std::fprintf(f, "%s\n", line.c_str());
    std::fclose(f);
  }
}

template <class T>
cudaError_t dump_array(const std::string& path, const T* device, size_t count, cudaStream_t stream) {
  std::vector<T> host(count);
  cudaError_t s = cudaMemcpyAsync(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost, stream);
  if (s == cudaSuccess) s = cudaStreamSynchronize(stream);
  if (s != cudaSuccess) return s;
  if (FILE* f = std::fopen(path.c_str(), "wb")) {
    std::fwrite(host.data(), sizeof(T), count, f);
    std::fclose(f);
  }
  return cudaSuccess;
}

cudaError_t encode(CUtensorMap* map, const int8_t* data, int64_t rows, int inner) {
  const cuuint64_t dimensions[2] = {static_cast<cuuint64_t>(inner), static_cast<cuuint64_t>(rows)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(inner)};
  const cuuint32_t box[2] = {static_cast<cuuint32_t>(kBlock), static_cast<cuuint32_t>(kBlock)};
  const cuuint32_t element_strides[2] = {1, 1};
  const CUresult result = cuTensorMapEncodeTiled(
      map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<int8_t*>(data), dimensions, strides, box,
      element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return result == CUDA_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}

cudaError_t launch_build(cudaStream_t stream, const Entry& e, const int8_t* triangle,
                         const int* pair_ids) {
  const dim3 grid(e.l_span_pad / kBlock, e.kp / kBlock, e.nao);
#if EXP_R21_KA == 1
  build_kernel<1><<<grid, 256, 0, stream>>>(
#else
  build_kernel<2><<<grid, 256, 0, stream>>>(
#endif
      triangle, pair_ids, e.kblk, e.base, e.nao, e.kp, e.npair, e.lstride, e.l_begin,
      e.l_span_pad, e.l_valid, e.data);
  return cudaPeekAtLastError();
}

cudaError_t prepare(cudaStream_t stream, const int8_t* triangle, const int* pair_ids,
                    const int* coefficient_indices, const int* kc_off, int nao, int naux, int kp,
                    int64_t npair, int lstride, int l_begin, int l_span_pad, int l_valid,
                    const int** base_out, CUtensorMap* map) {
  State& s = state();
  cudaError_t st = cudaSuccess;
  if (!s.init) {
    const char* p = std::getenv("R21_KA_PERSIST");
    s.persist = p && std::atoi(p) == 1;
    const char* z = std::getenv("R21_ZC_STATS");
    s.zc_stats = z && std::atoi(z) == 1;
    if (const char* d = std::getenv("R21_KA_LOG_DIR")) s.log_dir = d;
    if (const char* d = std::getenv("R21_DUMP_DIR")) s.dump_dir = d;
    st = cudaEventCreateWithFlags(&s.last_use, cudaEventDisableTiming);
    if (st != cudaSuccess) return st;
    s.init = true;
  }
  const int l_tiles = l_span_pad / 128;
  const int kmax = kp / kBlock;
  if (!s.dump_dir.empty()) {
    const std::string stem = s.dump_dir + "/nao" + std::to_string(nao) + "_kp" + std::to_string(kp) +
                             "_np" + std::to_string(npair);
    if (!s.dumped_ids) {
      if (pair_ids) st = dump_array(stem + "_pair_ids.i32", pair_ids, static_cast<size_t>(nao) * kp, stream);
      if (st == cudaSuccess && coefficient_indices)
        st = dump_array(stem + "_coef_idx.i32", coefficient_indices, static_cast<size_t>(nao) * kp, stream);
      if (st != cudaSuccess) return st;
      if (FILE* f = std::fopen((stem + "_meta.json").c_str(), "w")) {
        std::fprintf(f, "{\"nao\":%d,\"naux\":%d,\"kp\":%d,\"npair\":%lld,\"lstride\":%d,"
                        "\"l_span_pad\":%d,\"mapped\":%d}\n", nao, naux, kp,
                     static_cast<long long>(npair), lstride, l_span_pad, pair_ids ? 1 : 0);
        std::fclose(f);
      }
      s.dumped_ids = true;
    }
    if (kc_off && std::find(s.dumped_lbegin.begin(), s.dumped_lbegin.end(), l_begin) == s.dumped_lbegin.end()) {
      st = dump_array(stem + "_kc_off_l" + std::to_string(l_begin) + "_v" + std::to_string(l_valid) + ".i32",
                      kc_off, static_cast<size_t>(nao) * l_tiles + 1, stream);
      if (st != cudaSuccess) return st;
      s.dumped_lbegin.push_back(l_begin);
    }
  }
  const Entry* e = nullptr;
  if (s.persist) {
    for (const Entry& c : s.cache) {
      if (c.triangle == triangle && c.pair_ids == pair_ids && c.kc_off == kc_off && c.nao == nao &&
          c.kp == kp && c.l_begin == l_begin && c.l_span_pad == l_span_pad && c.l_valid == l_valid &&
          c.lstride == lstride && c.npair == npair) {
        e = &c;
        break;
      }
    }
    if (!e) {
      Entry n;
      n.triangle = triangle; n.pair_ids = pair_ids; n.kc_off = kc_off;
      n.nao = nao; n.kp = kp; n.l_begin = l_begin; n.l_span_pad = l_span_pad;
      n.l_valid = l_valid; n.lstride = lstride; n.npair = npair;
      if ((st = cudaMalloc(&n.kblk, sizeof(int) * nao)) != cudaSuccess) return st;
      if ((st = cudaMalloc(&n.base, sizeof(int) * nao)) != cudaSuccess) return st;
      kblk_kernel<<<(nao + 127) / 128, 128, 0, stream>>>(kc_off, nao, kp, l_tiles, n.kblk);
      std::vector<int> kblk(nao), base(nao);
      if ((st = cudaMemcpyAsync(kblk.data(), n.kblk, sizeof(int) * nao, cudaMemcpyDeviceToHost, stream)) != cudaSuccess) return st;
      if ((st = cudaStreamSynchronize(stream)) != cudaSuccess) return st;
      for (int mu = 0; mu < nao; ++mu) { base[mu] = static_cast<int>(n.tiles); n.tiles += kblk[mu]; }
      if (n.tiles * 5 * static_cast<int64_t>(l_span_pad) > 0x7fffffffLL) return cudaErrorInvalidValue;
      if ((st = cudaMemcpyAsync(n.base, base.data(), sizeof(int) * nao, cudaMemcpyHostToDevice, stream)) != cudaSuccess) return st;
      n.bytes = static_cast<size_t>(n.tiles) * 5 * l_span_pad * kBlock;
      // An L block whose mu are all inactive never issues A TMA; keep one
      // valid tile so the tensor map stays well formed.
      const size_t alloc = std::max(n.bytes, static_cast<size_t>(5) * l_span_pad * kBlock);
      if ((st = cudaMalloc(&n.data, alloc)) != cudaSuccess) return st;
      cudaEvent_t b0, b1;
      cudaEventCreate(&b0);
      cudaEventCreate(&b1);
      cudaEventRecord(b0, stream);
      if ((st = launch_build(stream, n, triangle, pair_ids)) != cudaSuccess) return st;
      cudaEventRecord(b1, stream);
      if ((st = cudaEventSynchronize(b1)) != cudaSuccess) return st;
      float ms = 0.f;
      cudaEventElapsedTime(&ms, b0, b1);
      cudaEventDestroy(b0);
      cudaEventDestroy(b1);
      char line[512];
      std::snprintf(line, sizeof(line),
                    "{\"event\":\"build\",\"mode\":%d,\"nao\":%d,\"naux\":%d,\"kp\":%d,\"npair\":%lld,"
                    "\"lstride\":%d,\"l_begin\":%d,\"l_span_pad\":%d,\"l_valid\":%d,\"tiles\":%lld,"
                    "\"uniform_tiles\":%lld,\"bytes\":%zu,\"triangle_block_bytes\":%lld,\"build_ms\":%.4f}",
                    EXP_R21_KA, nao, naux, kp, static_cast<long long>(npair), lstride, l_begin,
                    l_span_pad, l_valid, static_cast<long long>(n.tiles),
                    static_cast<long long>(nao) * kmax, n.bytes,
                    static_cast<long long>(npair) * 5 * l_span_pad, ms);
      log_line(s, line);
      if (s.zc_stats) {
        unsigned long long* counts = nullptr;
        if ((st = cudaMalloc(&counts, 4 * sizeof(unsigned long long))) != cudaSuccess) return st;
        cudaMemsetAsync(counts, 0, 4 * sizeof(unsigned long long), stream);
        const int valid_l = l_valid < l_span_pad ? l_valid : l_span_pad;
        // Triangle slice of this L block: 5 * npair rows of l_span_pad bytes at l_begin.
        zero_chunk_kernel<<<1024, 256, 0, stream>>>(triangle + l_begin, 5 * npair, lstride,
                                                    l_span_pad, valid_l, counts);
#if EXP_R21_KA == 1
        zero_chunk_kernel<<<1024, 256, 0, stream>>>(n.data, n.tiles * 5 * l_span_pad, kBlock,
                                                    kBlock, kBlock, counts + 2);
#else
        zero_chunk_kernel<<<1024, 256, 0, stream>>>(n.data, n.tiles * 5 * kBlock, l_span_pad,
                                                    l_span_pad, valid_l, counts + 2);
#endif
        unsigned long long h[4] = {0, 0, 0, 0};
        cudaMemcpyAsync(h, counts, sizeof(h), cudaMemcpyDeviceToHost, stream);
        if ((st = cudaStreamSynchronize(stream)) != cudaSuccess) return st;
        cudaFree(counts);
        std::snprintf(line, sizeof(line),
                      "{\"event\":\"zc32\",\"mode\":%d,\"nao\":%d,\"kp\":%d,\"l_begin\":%d,"
                      "\"triangle_zero\":%llu,\"triangle_chunks\":%llu,\"aell_zero\":%llu,\"aell_chunks\":%llu}",
                      EXP_R21_KA, nao, kp, l_begin, h[0], h[1], h[2], h[3]);
        log_line(s, line);
      }
      s.cache.push_back(n);
      e = &s.cache.back();
    }
  } else {
    // Transient materialization: uniform layout, rebuilt on every call into
    // one reused buffer; earlier users (any stream) finish first.
    if ((st = cudaStreamWaitEvent(stream, s.last_use, 0)) != cudaSuccess) return st;
    const size_t need = static_cast<size_t>(nao) * kmax * 5 * l_span_pad * kBlock;
    if (static_cast<int64_t>(nao) * kmax * 5 * l_span_pad > 0x7fffffffLL) return cudaErrorInvalidValue;
    Entry& t = s.transient;
    if (need > s.transient_capacity) {
      if (t.data) {
        if ((st = cudaStreamSynchronize(stream)) != cudaSuccess) return st;
        cudaFree(t.data);
      }
      if ((st = cudaMalloc(&t.data, need > 0 ? need : 64)) != cudaSuccess) return st;
      s.transient_capacity = need;
    }
    if (nao > s.base_nao) {
      if (t.base) {
        if ((st = cudaStreamSynchronize(stream)) != cudaSuccess) return st;
        cudaFree(t.base);
        cudaFree(t.kblk);
      }
      if ((st = cudaMalloc(&t.base, sizeof(int) * nao)) != cudaSuccess) return st;
      if ((st = cudaMalloc(&t.kblk, sizeof(int) * nao)) != cudaSuccess) return st;
      s.base_nao = nao;
    }
    uniform_base_kernel<<<(nao + 127) / 128, 128, 0, stream>>>(nao, kmax, t.base);
    kblk_kernel<<<(nao + 127) / 128, 128, 0, stream>>>(kc_off, nao, kp, l_tiles, t.kblk);
    t.nao = nao; t.kp = kp; t.l_begin = l_begin; t.l_span_pad = l_span_pad; t.l_valid = l_valid;
    t.lstride = lstride; t.npair = npair; t.tiles = static_cast<int64_t>(nao) * kmax; t.bytes = need;
    if ((st = launch_build(stream, t, triangle, pair_ids)) != cudaSuccess) return st;
    e = &t;
  }
  const int64_t map_tiles = e->tiles > 0 ? e->tiles : 1;
#if EXP_R21_KA == 1
  st = encode(map, e->data, map_tiles * 5 * l_span_pad, kBlock);
#else
  st = encode(map, e->data, map_tiles * 5 * kBlock, l_span_pad);
#endif
  if (st != cudaSuccess) return st;
  *base_out = e->base;
  return cudaSuccess;
}

void finish(cudaStream_t stream) {
  State& s = state();
  if (s.init) cudaEventRecord(s.last_use, stream);
}
}  // namespace r21
#endif  // EXP_R21_KA

static int r55_tridir_impl(
    uint64_t stream_value, const int8_t* triangle,
    const int* pair_ids, const int8_t* coefficient_codes_transposed,
    const int* coefficient_indices, const int* kc_off,
    const double* a_scales_mu_p,
    const double* b_scales, const double* weights,
    int8_t* output_codes, const double* output_base,
    int nao, int naux, int nocc, int kp, int njp,
    int naop, int output_kp, int b_direct, int64_t tri_npair,
    int l_begin, int l_block, int b_nu_extent,
    const int* r55_b_ell_base, int64_t r55_b_ell_tiles) {
  using namespace int8dfk_sm120_g1;
  if (r55_b_ell_base && (b_direct != 0 || r55_b_ell_tiles <= 0 || !kc_off)) return -8;
  const int output_aux = l_block > 0 ? l_block : naux;
  const int l_valid = l_begin >= naux
      ? 0 : ((naux - l_begin) < output_aux ? naux - l_begin : output_aux);
#if defined(EXP_R48_RED) && EXP_R48_RED
  // r48: tell the G2 entry which auxiliary rows these planes will hold (one reduction per K call).
  int8dfk_r48::announce(output_codes, l_begin, l_valid, naux);
#endif
  const int64_t l_span_pad64 =
      (static_cast<int64_t>(output_aux) + 127) / 128 * 128;
  const int map_count = (pair_ids ? 1 : 0) +
                        (coefficient_indices ? 1 : 0) +
                        (kc_off ? 1 : 0);
  if (!triangle || !coefficient_codes_transposed || !a_scales_mu_p ||
      !b_scales || !weights || !output_codes || !output_base ||
      nao <= 0 || naux <= 0 || nocc <= 0 || nocc > njp ||
      kp <= 0 || (kp % 128) != 0 || njp <= 0 || (njp % 64) != 0 ||
#if INT8DFK_SM120_OPT_VARIANT == 15 && \
    INT8DFK_SM120_G1_EXPERIMENT_DEFER_FP64 == 3
      kp > kBoundedInt64MaxK ||
#endif
#if EXP_LDSM && EXP_LDSM_SCHED >= 3
      kp > 16384 ||
#endif
      l_begin < 0 || l_valid <= 0 || output_aux <= 0 ||
      l_span_pad64 > 0x7fffffffLL ||
      (coefficient_indices == nullptr && kp < nao) ||
      b_nu_extent < nao || (b_nu_extent % 128) != 0 ||
      naop < nao || (naop % 128) != 0 ||
      static_cast<int64_t>(output_kp) <
          static_cast<int64_t>(output_aux) * nocc ||
      (output_kp % 128) != 0 || (b_direct != 0 && b_direct != 1) ||
      tri_npair <= 0 || (map_count != 0 && map_count != 3)) {
    return -8;
  }

  const int stride_target = 384;
  const int stride_blocks = (naux + stride_target - 1) / stride_target;
  const int stride_balanced = (naux + stride_blocks - 1) / stride_blocks;
  const int stride_block = (stride_balanced + 127) / 128 * 128;
  const int triangle_lstride =
      (naux + stride_block - 1) / stride_block * stride_block;
  const int l_span_pad = static_cast<int>(l_span_pad64);
  const int64_t n_i_pad64 = static_cast<int64_t>(nao) * l_span_pad;
  if (n_i_pad64 <= 0 || n_i_pad64 > 0x7fffffffLL) {
    return -8;
  }

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
  const int64_t output_plane = static_cast<int64_t>(naop) * output_kp;
#if INT8DFK_SM120_G1_FP64_BOUNDARY
  // G1 writes FP64 to the boundary buffer.  The separate G2 input
  // preparation writes every code byte, so the planes are not cleared here.
  const cudaError_t clear_status = int8dfk_exp::clear(output_codes, 0, nao, naop, nocc, output_kp, l_valid, stream);
  if (clear_status != cudaSuccess) return static_cast<int>(clear_status);
  const auto boundary_layout =
      int8dfk_sm120_g1_fp64_boundary::Layout::tridir(nao, l_valid, naop,
                                                     nocc, output_kp);
  if (!boundary_layout.fits()) return -8;
  int8dfk_sm120_g1_fp64_boundary::Call boundary(stream, boundary_layout);
  cudaError_t status = boundary.begin();
  if (status != cudaSuccess) {
    return static_cast<int>(status);
  }
  int8_t* const g1_output = boundary.g1_output();
#else
#if EXP_R49_FIX
  // r49: the clear is decided below, once it is known whether liveness is handed over.
  cudaError_t status = cudaSuccess;
  if (static_cast<int64_t>(l_valid) * ((nocc + 3) & ~3) > output_kp) return -8;
#else
  cudaError_t status = int8dfk_exp::clear(output_codes, 0, nao, naop, nocc, output_kp, l_valid, stream);
  if (status != cudaSuccess) {
    return static_cast<int>(status);
  }
#endif
  int8_t* const g1_output = output_codes;
#endif
  const int n_i_pad = static_cast<int>(n_i_pad64);
  const int m_tiles = n_i_pad / kTileM;
  const int n_tiles = (njp + kTileN - 1) / kTileN;
#if INT8DFK_SM120_G1_DYNAMIC_SHARED
  status = cudaFuncSetAttribute(
      g1_sm120_tridir_device, cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(sizeof(G1Sm120TridirShared)));
  if (status != cudaSuccess) return static_cast<int>(status);
  constexpr size_t dynamic_shared_bytes = sizeof(G1Sm120TridirShared);
#else
  constexpr size_t dynamic_shared_bytes = 0;
#endif
#if EXP_BTMA
  // Per-mu dense B [mu][digit][j][k] as a 2D (rows = (mu*5+digit)*njp + j, kp) map.
  CUtensorMap b_tma_map{};
  if (!b_direct) {
    const int64_t b_rows = (r55_b_ell_base ? r55_b_ell_tiles : static_cast<int64_t>(nao)) * kDigits * njp;
    if (b_rows > 0x7fffffffLL) return -8;
    const cudaError_t map_status = encode_tma_map(
        &b_tma_map, coefficient_codes_transposed, static_cast<int>(b_rows), r55_b_ell_base ? kTileK : kp, kTileN,
        CU_TENSOR_MAP_SWIZZLE_64B);
    if (map_status != cudaSuccess) return static_cast<int>(map_status);
  }
#endif
#if EXP_R21_KA
  const int* r21_base = nullptr;
  CUtensorMap a_tma_map{};
  {
    const cudaError_t r21_status = r21::prepare(
        stream, triangle, pair_ids, coefficient_indices, kc_off, nao, naux, kp, tri_npair,
        triangle_lstride, l_begin, l_span_pad, l_valid, &r21_base, &a_tma_map);
    if (r21_status != cudaSuccess) return static_cast<int>(r21_status);
  }
#endif
  const unsigned r28_nt_recip=n_tiles==1?0:static_cast<unsigned>((uint64_t{1}<<32)/static_cast<unsigned>(n_tiles));
  const unsigned r28_span_recip=static_cast<unsigned>((uint64_t{1}<<32)/static_cast<unsigned>(l_span_pad));
  const double* r28_prepared_scale=nullptr;
#if EXP_R49_FIX
  // r49: liveness first; with it the padding clear shrinks to the bytes that share a live mask cell with a
  // valid byte and rides in the one preparation kernel.  Without it: the old clear of every invalid byte.
  const short* r41_row_part=nullptr;
  const short* r41_col_part=nullptr;
  const int* r41_bad=nullptr;
  unsigned char* r44_live = nullptr;
  {
    const int r44_padded = (nocc + 3) & ~3;
    const uintptr_t r44_align = reinterpret_cast<uintptr_t>(output_codes) |
        static_cast<uintptr_t>(output_plane) | static_cast<uintptr_t>(output_kp);
    if ((r44_padded & 15) == 0 && (r44_align & 15) == 0 && std::getenv("R44_LIVE_OFF") == nullptr)
      r44_live = int8dfk_r44::begin(stream, output_codes, naop, output_kp, 16, nao, l_valid * r44_padded);
    else
      int8dfk_r44::invalidate(output_codes);
    int8dfk_exp::R49Pad r49_pad{};
    if (r44_live && std::getenv("R49_FULL_CLEAR") == nullptr) {
      if (std::getenv("R49_POISON")) {
        status = int8dfk_exp::r49_poison(output_codes, nao, naop, nocc, output_kp, l_valid, stream);
        if (status != cudaSuccess) return static_cast<int>(status);
      }
      r49_pad = int8dfk_exp::r49_make_pad(output_codes, nao, naop, nocc, output_kp, l_valid);
      int8dfk_r44::set_minimal(output_codes);
    } else {
      status = int8dfk_exp::clear(output_codes, 0, nao, naop, nocc, output_kp, l_valid, stream);
      if (status != cudaSuccess) return static_cast<int>(status);
    }
    status=r49_workspace::prepare(stream,a_scales_mu_p,output_base,weights,b_scales,n_i_pad,l_span_pad,l_valid,
        r28_span_recip,nao,nocc,njp,r49_pad,&r28_prepared_scale,&r41_row_part,&r41_col_part,&r41_bad);
    if(status!=cudaSuccess)return static_cast<int>(status);
  }
#else
#if EXP_R28_CACHE
  status=r28_workspace::prepare(stream,a_scales_mu_p,output_base,weights,n_i_pad,
      l_span_pad,l_valid,r28_span_recip,&r28_prepared_scale);
  if(status!=cudaSuccess)return static_cast<int>(status);
#endif
#if EXP_R41_X8
  const short* r41_row_part=nullptr;
  const short* r41_col_part=nullptr;
  const int* r41_bad=nullptr;
  status=r41_workspace::prepare(stream,r28_prepared_scale,b_scales,n_i_pad,l_span_pad,l_valid,
      r28_span_recip,nao,nocc,njp,&r41_row_part,&r41_col_part,&r41_bad);
  if(status!=cudaSuccess)return static_cast<int>(status);
#endif
#endif
#if EXP_R44_LIVE && !EXP_R49_FIX
  // r44: when every valid piece goes through the 16-byte copy-out (same test as the kernel), the copy-out
  // reports plane liveness per piece and the G2 mask entry reduces it instead of scanning the planes.
  unsigned char* r44_live = nullptr;
  {
    const int r44_padded = (nocc + 3) & ~3;
    const uintptr_t r44_align = reinterpret_cast<uintptr_t>(output_codes) |
        static_cast<uintptr_t>(output_plane) | static_cast<uintptr_t>(output_kp);
    if ((r44_padded & 15) == 0 && (r44_align & 15) == 0 && std::getenv("R44_LIVE_OFF") == nullptr)
      r44_live = int8dfk_r44::begin(stream, output_codes, naop, output_kp, 16);
    else
      int8dfk_r44::invalidate(output_codes);
  }
#endif
  g1_sm120_tridir_device<<<m_tiles * n_tiles, kThreads,
                           dynamic_shared_bytes, stream>>>(
      triangle, pair_ids, coefficient_codes_transposed,
      coefficient_indices, kc_off, a_scales_mu_p, b_scales, weights,
      g1_output, output_base, nao, l_span_pad, l_valid,
      nocc, kp, njp, naop, output_kp, b_direct,
      tri_npair, triangle_lstride, l_begin, b_nu_extent,
      r28_nt_recip,r28_span_recip,r28_prepared_scale
#if EXP_R41_X8
      , r41_row_part, r41_col_part, r41_bad
#endif
#if EXP_R44_LIVE
      , r44_live
#endif
#if EXP_BTMA
      , b_tma_map, r55_b_ell_base
#endif
#if EXP_R21_KA
      , r21_base, a_tma_map
#endif
      );
#if EXP_R49_FIX
  status=r49_workspace::finish(stream);
  if(status!=cudaSuccess)return static_cast<int>(status);
#else
#if EXP_R28_CACHE
  status=r28_workspace::finish(stream);
  if(status!=cudaSuccess)return static_cast<int>(status);
#endif
#if EXP_R41_X8
  status=r41_workspace::finish(stream);
  if(status!=cudaSuccess)return static_cast<int>(status);
#endif
#endif
#if EXP_R44_LIVE
  if (r44_live && cudaPeekAtLastError() == cudaSuccess) int8dfk_r44::end(stream, output_codes);
#endif
#if EXP_R21_KA
  r21::finish(stream);
#endif
#if INT8DFK_SM120_G1_FP64_BOUNDARY
  const cudaError_t launch_status = cudaPeekAtLastError();
  if (launch_status != cudaSuccess) return static_cast<int>(launch_status);
  return static_cast<int>(boundary.finish(output_codes));
#else
  return static_cast<int>(cudaPeekAtLastError());
#endif
}

#include <cstdio>
#include <cstdlib>

#define R55_TRIDIR_PARAMS \
    uint64_t stream_value, const int8_t* triangle, \
    const int* pair_ids, const int8_t* coefficient_codes_transposed, \
    const int* coefficient_indices, const int* kc_off, \
    const double* a_scales_mu_p, const double* b_scales, const double* weights, \
    int8_t* output_codes, const double* output_base, \
    int nao, int naux, int nocc, int kp, int njp, \
    int naop, int output_kp, int b_direct, int64_t tri_npair, \
    int l_begin, int l_block, int b_nu_extent
#define R55_TRIDIR_ARGS \
    stream_value, triangle, pair_ids, coefficient_codes_transposed, coefficient_indices, kc_off, \
    a_scales_mu_p, b_scales, weights, output_codes, output_base, nao, naux, nocc, kp, njp, \
    naop, output_kp, b_direct, tri_npair, l_begin, l_block, b_nu_extent
extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g1_fused64_tridir_b_ws3(R55_TRIDIR_PARAMS) {
  return r55_tridir_impl(R55_TRIDIR_ARGS, nullptr, 0);
}
extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g1_fused64_tridir_b_ws4(R55_TRIDIR_PARAMS, const int* b_ell_base, int64_t b_ell_tiles) {
  if (!b_ell_base) return -8;
  return r55_tridir_impl(R55_TRIDIR_ARGS, b_ell_base, b_ell_tiles);
}
#undef R55_TRIDIR_PARAMS
#undef R55_TRIDIR_ARGS


// 512-column ceiling was a support policy, not a kernel limit.  INT8DFK_G1_TRIDIR_MAX_NJP raises it
// (multiple of 64 in [512, 2048]) so the core runs the occupied columns in one G1/G2 pass instead of
// 512-wide chunks.  Unset = 512 = r54_*_fx behaviour.  An invalid value aborts (no silent fallback).
static int int8dfk_r54fxw_njp_cap() {
  static const int cap = [] {
    const char* v = std::getenv("INT8DFK_G1_TRIDIR_MAX_NJP");
    if (v == nullptr || *v == '\0') return 1152;   // one pass over the occupied columns by default
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || x < 512 || x > 2048 || (x % 64) != 0) {
      std::fprintf(stderr, "INT8DFK_G1_TRIDIR_MAX_NJP=%s invalid (multiple of 64 in [512, 2048])\n", v);
      std::abort();
    }
    return static_cast<int>(x);
  }();
  return cap;
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g1_tridir_b_ws3_supported(int kp, int njp, int b_direct) {
  return (kp >= 128 && kp <= 16384 && (kp % 128) == 0 &&
          njp >= 64 && njp <= int8dfk_r54fxw_njp_cap() && (njp % 64) == 0 &&
          (b_direct == 0 || b_direct == 1)) ? 1 : 0;
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g1_tridir_b_ws3_max_njp(int kp, int b_direct) {
  return int8dfk_sm100_g1_tridir_b_ws3_supported(kp, 64, b_direct)
      ? int8dfk_r54fxw_njp_cap() : 0;
}

extern "C" __attribute__((visibility("default")))
int int8dfk_r54fxw_g1_tridir_njp_cap(void) { return int8dfk_r54fxw_njp_cap(); }

extern "C" __attribute__((visibility("default")))
const char* int8dfk_sm100_g1_tridir_profile_id(void) {
  return "sm120-fused64-runtime-tiled-v1";
}

extern "C" __attribute__((visibility("default")))
const char* int8dfk_sm100_g1_tridir_manifest_json(void) {
  return "[{\"grade\":\"fused64\",\"runner\":\"tridir_smem_mma_sync\","
         "\"kp_min\":128,\"kp_max\":16384,\"kp_step\":128,"
         "\"njp_min\":64,\"njp_max\":512,\"njp_step\":64,"
#if INT8DFK_SM120_OPT_VARIANT == 19
         "\"tile\":[64,64,64],\"bdir\":[0,1]}]";
#elif INT8DFK_SM120_OPT_VARIANT == 23
         "\"tile\":[128,64,64],\"bdir\":[0,1]}]";
#else
         "\"tile\":[64,32,64],\"bdir\":[0,1]}]";
#endif
}

extern "C" __attribute__((visibility("default")))
const char* int8dfk_sm100_int8_manifest_json(void) {
  static const std::string document =
      "{\"schema\":1,\"architecture\":\"" INT8DFK_SM120_ARCH_NAME "\","
      "\"runtime_compile\":false,\"g1_variant\":"
#ifdef INT8DFK_SM120_G1_OPT_VARIANT
      INT8DFK_SM120_STRINGIFY(INT8DFK_SM120_G1_OPT_VARIANT) ","
#else
      INT8DFK_SM120_STRINGIFY(INT8DFK_SM120_OPT_VARIANT) ","
#endif
      "\"g2_variant\":"
      INT8DFK_SM120_STRINGIFY(INT8DFK_SM120_G2_OPT_VARIANT) ","
      "\"g1_backend\":\"smem-mma-sync\","
#if INT8DFK_SM120_OPT_VARIANT == 19
      "\"g1_tile\":[64,64,64],\"g2_backend\":\"smem-mma-sync\","
#elif INT8DFK_SM120_OPT_VARIANT == 23
      "\"g1_tile\":[128,64,64],\"g2_backend\":\"smem-mma-sync\","
#else
      "\"g1_tile\":[64,32,64],\"g2_backend\":\"smem-mma-sync\","
#endif
#if INT8DFK_SM120_G2_OPT_VARIANT == 18 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 24 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 26 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 29 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 30 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 31 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 32 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 33 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 34 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 35 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 36 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 37 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 38 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 41 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 43 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 44 || \
    INT8DFK_SM120_G2_OPT_VARIANT == 45
      "\"g2_tile\":[64,64,64]}";
#elif INT8DFK_SM120_G2_OPT_VARIANT == 22 || \
      INT8DFK_SM120_G2_OPT_VARIANT == 25
      "\"g2_tile\":[128,64,64]}";
#else
      "\"g2_tile\":[64,32,64]}";
#endif
  return document.c_str();
}
