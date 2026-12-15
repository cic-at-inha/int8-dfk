// C ABI of libcbemu_dfk.so -- the cuBLAS FP64 (native or fixed-point emulated)
// DF-K backend used by the cb* comparison arm.
//
// One library, three callers: the P1 GEMM fixture (ctypes), the cbcore hook in
// int8dfk_get_jk (dlopen), and the optional GPU4PySCF cross-check (ctypes).
//
// Data model (all device pointers, all FP64 unless noted):
//   tri        [slot][L] plain (unweighted) DF tensor B, L fastest, row stride
//              `naux` -- exactly the post-solve pair-block stage layout.
//   slot_pairs int2 per slot: x = mu, y = nu, mu >= nu (caller AO order).
//   C          occupied coefficients, row-major nao x ldc (ldc >= nocc); the
//              caller folds sqrt(occ) in, sqrt(2) arrives as G1 alpha.
//   dense      one L block of B in the layout of the configured G1 orientation:
//                orient NN : (mu, L, nu), nu fastest
//                orient NT, TT : (nu, mu, L), L fastest
//              size nao * nL * nao doubles; the caller zero-fills it once at
//              allocation (screened positions are never written).
//   T          (mu, L, i), i fastest = column-major nocc x (nL*nao), ld nocc.
//   K          nao x nao, symmetric after finish_k.
#ifndef CBEMU_ABI_H
#define CBEMU_ABI_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif


#define CBEMU_ABI_VERSION 3

// G1 SCR (v3): OURS-level screening around cuBLAS GEMMs.  AO rows mu are cut
//   into tiles of g1_tile consecutive mu; tile I contracts only over N_I, the
//   union of the screened nu of its rows (the OURS per-mu ragged K is
//   g1_tile = 1), padded with zeros to a multiple of g1_kq (capped at nao).
//   Per L block the unpack writes the compact operand B_I (k_I x rows_I*nL,
//   column (mu_local, L), ld k_I) into `dense`; G1 gathers C_I = C[N_I, :] and
//   runs one cuBLAS DgemmBatched per (k_I, rows_I) bucket:
//     T[mu0_I..] (nocc x rows_I*nL) = alpha * C_I^T-view . B_I
//   T keeps the NN layout (mu, L, i), so G2 / finish are unchanged.  Screened
//   pairs are exact zeros of B, so only zero products are skipped.
enum cbemu_orient { CBEMU_G1_NN = 0, CBEMU_G1_NT = 1, CBEMU_G1_TT = 2, CBEMU_G1_SCR = 3 };
// G2 TRI (v2): the lower block triangle of K as g2_blocks column-block DGEMMs,
//   K[c0:, c0:c1] = T[:, c0:]^T T[:, c0:c1]  (K symmetric -> ~(nb+1)/(2nb) of
//   the full GEMM's MACs; every call is a plain DGEMM, so it emulates);
//   finish_k then mirrors the lower triangle onto the upper one.
enum cbemu_g2 { CBEMU_G2_GEMM = 0, CBEMU_G2_SYRK = 1, CBEMU_G2_TRI = 2 };
// TILESKIP (v2): the NN tile unpack restricted to the (mu, 32-wide nu tile)
//   rows that hold at least one stored pair (list built once at attach); the
//   other tiles keep the caller's one-time zero fill.
enum cbemu_unpack { CBEMU_UNPACK_SCATTER = 0, CBEMU_UNPACK_TILE = 1, CBEMU_UNPACK_TILESKIP = 2 };

typedef struct cbemu_config {
  int32_t math;        // 0 native FP64 (DEFAULT_MATH), 1 FP64 fixed-point emulation
  int32_t strategy;    // cublasEmulationStrategy_t: 0 default, 1 performant, 2 eager
  int32_t control;     // 0 dynamic, 1 fixed mantissa control
  int32_t bits_g1;     // max mantissa bits for G1 (0 = library default)
  int32_t bits_g2;     // max mantissa bits for G2 (0 = library default)
  int32_t offset;      // mantissa bit offset (dynamic control)
  int32_t special;     // -1 = library default, else cudaEmulationSpecialValuesSupport mask
  int32_t g1_orient;   // cbemu_orient
  int32_t g2_mode;     // cbemu_g2
  int32_t unpack;      // cbemu_unpack (NN only; NT/TT always use the L-vector copy)
  int32_t verify;      // 1: -2 sentinel + BitCountPointer around every G1/G2 call
  int32_t g2_blocks;   // CBEMU_G2_TRI: maximum column blocks (2..64); must be 0 otherwise
  int32_t g2_min_width;  // CBEMU_G2_TRI: minimum column-block width (0 = none); blocks used =
                         //   clamp(nao / g2_min_width, 1, g2_blocks) -- 1 block is the plain full
                         //   GEMM (small nao: thin emulated split-K GEMMs lose more than the MACs saved)
  int32_t g1_tile;     // CBEMU_G1_SCR: mu rows per tile (1..1024); must be 0 otherwise
  int32_t g1_kq;       // CBEMU_G1_SCR: contraction padding quantum (1..1024); must be 0 otherwise
  int32_t reserved;    // 0
} cbemu_config;

typedef struct cbemu_int2 { int32_t x, y; } cbemu_int2;

typedef struct cbemu_api_v1 {
  int32_t abi_version;
  // Creates both cuBLAS handles (K: per cfg; N: native for J/transposes) and
  // binds them to `stream` (cudaStream_t). Returns 0 or an error code.
  int (*create)(const cbemu_config* cfg, void* stream, void** backend);
  // Optional fixed workspace for the K handle (set after the stream). bytes = 0
  // leaves allocation to cuBLAS.
  int (*set_workspace)(void* backend, void* workspace, size_t bytes);
  // Attach the resident triangle; builds the backend-owned pair map for the NN
  // tile unpack. Pointers must stay valid until destroy.
  int (*attach)(void* backend, const double* tri, const cbemu_int2* slot_pairs,
                int64_t nslots, int64_t naux, int32_t nao);
  // Unpack aux functions [l0, l0 + l_valid) into `dense` (stride nL; L in
  // [l_valid, nL) is written as zero).
  int (*unpack)(void* backend, int64_t l0, int32_t l_valid, int32_t nL, double* dense);
  // G1: T = alpha * B_block . C  (orientation per cfg).
  int (*g1)(void* backend, const double* C, int32_t ldc, int32_t nocc, const double* dense,
            int32_t nL, double alpha, double* T);
  // G2: K = beta * K + T^T T  (GEMM; upper triangle with SYRK; lower block
  // triangle with TRI).
  int (*g2)(void* backend, const double* T, int32_t nL, int32_t nocc, double beta, double* K);
  // Makes K exactly symmetric (copies the computed upper triangle; the lower
  // one for TRI).
  int (*finish_k)(void* backend, double* K);
  // J for one density matrix (row-major nao x nao): native FP64 DGEMV x 2.
  // scratch >= 2 * nslots + naux doubles.
  int (*j)(void* backend, const double* dm, double* scratch, double* J);
  // JSON receipt (versions, config, counters, retained-bit summary). Syncs the stream.
  int (*receipt)(void* backend, char* buffer, size_t length);
  void (*destroy)(void* backend);
  // v3: doubles the caller must provide in `dense` for one L block of nL aux
  // functions (nao*nL*nao for NN/NT/TT, the compact sum_I k_I*rows_I*nL for SCR).
  int (*dense_elements)(void* backend, int32_t nL, int64_t* elements);
} cbemu_api_v1;

// The only exported symbol.
const cbemu_api_v1* cbemu_get_api(int32_t abi_version);

#ifdef __cplusplus
}
#endif
#endif
