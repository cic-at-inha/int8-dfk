// libcbemu_dfk.so -- cuBLAS FP64 (native or fixed-point emulated) DF-K backend
// for the cb* comparison arm.  ABI: cbemu_abi.h (only cbemu_get_api exported).
//
// Per aux L-block:  unpack [slot][L] triangle -> dense block (orientation layout)
//                   G1 = one DGEMM (m = nocc, n = nL*nao, k = nao)
//                   G2 = one DGEMM(T,N) or DSYRK (m = n = nao, k = nL*nocc)
// J (once per call, native): d -> gamma = tri.d -> J_slot = tri^T.gamma -> scatter.
//
// Screened G1 (v3, ORIENT=scr): per-mu ragged K, one DgemmBatched per (k, rows) bucket; the C panels are
// gathered once per K call.  INT8DFK_CB_PERSIST=1 (v3h) keeps the compact operand of every L block
// between K calls instead of rebuilding it from the triangle each call (the OURS R21_KA_PERSIST analog).
//
// cuBLAS entry points that exist only from 13.1 (fixed-point emulation
// controls) are resolved with dlsym so that the library also loads under the
// conda cuBLAS 13.0.2 the production worker preloads (native math only).
#include <cuda_runtime.h>
#if CUDART_VERSION < 13010
// CUDA 13.0 runtime headers predate the emulation enums used by the cuBLAS
// 13.1 headers; values copied from the 13.1 library_types.h (r22 shim).
typedef enum cudaEmulationMantissaControl_t {
  CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC = 0,
  CUDA_EMULATION_MANTISSA_CONTROL_FIXED = 1,
} cudaEmulationMantissaControl;
typedef enum cudaEmulationSpecialValuesSupport_t {
  CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_DEFAULT = 0xFFFF,
  CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_NONE = 0,
  CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_INFINITY = 1,
  CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_NAN = 2,
} cudaEmulationSpecialValuesSupport;
#endif
#include <cublas_v2.h>
#include <nvtx3/nvToolsExt.h>

#include <dlfcn.h>
#include <algorithm>
#include <climits>
#include <utility>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <new>
#include <set>
#include <string>
#include <vector>

#include "cbemu_abi.h"

#define CBEMU_EXPORT __attribute__((visibility("default")))

namespace {

// ------------------------------------------------------------------ errors
// Return codes: 0 ok; 1000 + cudaError_t; 2000 + cublasStatus_t; 3xxx backend.
enum : int {
  kErrArg = 3001,
  kErrNoEmulationApi = 3002,
  kErrNotAttached = 3003,
  kErrOverflow = 3004,
  kErrAbi = 3005,
};
#define CB_CUDA(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return 1000 + (int)e_; } while (0)
#define CB_BLAS(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) return 2000 + (int)s_; } while (0)

struct Nvtx {
  explicit Nvtx(const char* name) { nvtxRangePushA(name); }
  ~Nvtx() { nvtxRangePop(); }
};

// ------------------------------------------------------------------ kernels
// NT / TT layout (nu, mu, L), L fastest: one warp per slot copies the L vector
// of the block to both symmetric positions; fully coalesced on both sides.
__global__ void k_unpack_lvec(const double* __restrict__ tri, const cbemu_int2* __restrict__ pairs,
                              int64_t nslots, int64_t naux, int64_t l0, int l_valid, int nL, int nao,
                              double* __restrict__ dense) {
  const int64_t warp = (blockIdx.x * (int64_t)blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= nslots) return;
  const cbemu_int2 p = pairs[warp];  // x = mu, y = nu
  const double* src = tri + warp * naux + l0;
  double* d1 = dense + ((int64_t)p.y * nao + p.x) * nL;  // (nu, mu, :)
  double* d2 = dense + ((int64_t)p.x * nao + p.y) * nL;  // (mu, nu, :)
  const bool offdiag = p.x != p.y;
  for (int L = lane; L < nL; L += 32) {
    const double v = L < l_valid ? src[L] : 0.0;
    d1[L] = v;
    if (offdiag) d2[L] = v;
  }
}

// NN layout (mu, L, nu), nu fastest, scatter variant: reads coalesced over L,
// writes strided by nao.  Screened positions stay zero from the one-time fill.
__global__ void k_unpack_nn_scatter(const double* __restrict__ tri, const cbemu_int2* __restrict__ pairs,
                                    int64_t nslots, int64_t naux, int64_t l0, int l_valid, int nL, int nao,
                                    double* __restrict__ dense) {
  const int64_t total = nslots * nL;
  for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < total;
       idx += (int64_t)gridDim.x * blockDim.x) {
    const int64_t s = idx / nL;
    const int L = (int)(idx - s * nL);
    const cbemu_int2 p = pairs[s];
    const double v = L < l_valid ? tri[s * naux + l0 + L] : 0.0;
    dense[((int64_t)p.x * nL + L) * nao + p.y] = v;
    dense[((int64_t)p.y * nL + L) * nao + p.x] = v;
  }
}

// NN layout, gather/tile variant: every destination element is written (zeros
// for screened pairs), via a 32x32 shared-memory transpose, using the
// symmetric pair map (nao x nao slot index, -1 = screened).
__global__ void k_unpack_nn_tile(const double* __restrict__ tri, const int* __restrict__ pair_map,
                                 int64_t naux, int64_t l0, int l_valid, int nL, int nao,
                                 double* __restrict__ dense) {
  __shared__ double tile[32][33];
  const int mu = blockIdx.z;
  const int nu0 = blockIdx.x * 32, L0 = blockIdx.y * 32;
  for (int r = threadIdx.y; r < 32; r += blockDim.y) {  // r = nu offset, threadIdx.x = L offset
    const int nu = nu0 + r, L = L0 + threadIdx.x;
    double v = 0.0;
    if (nu < nao && L < l_valid) {
      const int s = pair_map[(int64_t)mu * nao + nu];
      if (s >= 0) v = tri[(int64_t)s * naux + l0 + L];
    }
    tile[r][threadIdx.x] = v;
  }
  __syncthreads();
  for (int r = threadIdx.y; r < 32; r += blockDim.y) {  // r = L offset, threadIdx.x = nu offset
    const int L = L0 + r, nu = nu0 + threadIdx.x;
    if (L < nL && nu < nao) dense[((int64_t)mu * nL + L) * nao + nu] = tile[threadIdx.x][r];
  }
}

// TILESKIP: the same tile body over the attach-time list of (mu, nu tile)
// rows that hold a stored pair (tile id = mu * ntile + nu0 / 32).
__global__ void k_unpack_nn_tilelist(const double* __restrict__ tri, const int* __restrict__ pair_map,
                                     const int* __restrict__ tiles, int ntile, int64_t naux, int64_t l0,
                                     int l_valid, int nL, int nao, double* __restrict__ dense) {
  __shared__ double tile[32][33];
  const int t = tiles[blockIdx.x];
  const int mu = t / ntile;
  const int nu0 = (t - mu * ntile) * 32, L0 = blockIdx.y * 32;
  for (int r = threadIdx.y; r < 32; r += blockDim.y) {
    const int nu = nu0 + r, L = L0 + threadIdx.x;
    double v = 0.0;
    if (nu < nao && L < l_valid) {
      const int s = pair_map[(int64_t)mu * nao + nu];
      if (s >= 0) v = tri[(int64_t)s * naux + l0 + L];
    }
    tile[r][threadIdx.x] = v;
  }
  __syncthreads();
  for (int r = threadIdx.y; r < 32; r += blockDim.y) {
    const int L = L0 + r, nu = nu0 + threadIdx.x;
    if (L < nL && nu < nao) dense[((int64_t)mu * nL + L) * nao + nu] = tile[threadIdx.x][r];
  }
}

__global__ void k_tile_flags(const cbemu_int2* __restrict__ pairs, int64_t nslots, int ntile,
                             uint8_t* __restrict__ flags) {
  for (int64_t s = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; s < nslots; s += (int64_t)gridDim.x * blockDim.x) {
    const cbemu_int2 p = pairs[s];
    flags[(int64_t)p.x * ntile + (p.y >> 5)] = 1;
    flags[(int64_t)p.y * ntile + (p.x >> 5)] = 1;
  }
}

// ---- G1 SCR (v3) -------------------------------------------------------------
// One work item = (tile I, mu_local, 32-wide k chunk); blockIdx.y = 32-wide L
// chunk.  Reads the screened slot rows (coalesced over L), writes the compact
// operand B_I (coalesced over k) through a shared-memory transpose.  Padded and
// screened (mu, nu) positions are written as zeros, so no prior fill is needed.
struct ScrWork {
  long long dst_base;  // P_I: compact offset of tile I in units of nL elements
  long long smap_row;  // offset of the (I, mu_local) row of the slot map
  int mu_local, k_tile, kbase, pad;
};

__global__ void k_unpack_scr(const double* __restrict__ tri, const int* __restrict__ smap,
                             const ScrWork* __restrict__ work, int64_t naux, int64_t l0, int l_valid, int nL,
                             int wlimit, double* __restrict__ dst) {
  __shared__ double tile[32][33];
  const ScrWork w = work[blockIdx.x];
  const int L0 = blockIdx.y * 32;
  for (int r = threadIdx.y; r < 32; r += blockDim.y) {  // r = k offset, threadIdx.x = L offset
    const int k = w.kbase + r, L = L0 + threadIdx.x;
    double v = 0.0;
    if (k < w.k_tile && L < l_valid) {
      const int s = smap[w.smap_row + k];
      if (s >= 0) v = tri[(int64_t)s * naux + l0 + L];
    }
    tile[r][threadIdx.x] = v;
  }
  __syncthreads();
  for (int r = threadIdx.y; r < 32; r += blockDim.y) {  // r = L offset, threadIdx.x = k offset
    const int L = L0 + r, k = w.kbase + threadIdx.x;
    if (L < wlimit && k < w.k_tile)   // wlimit = l_valid for per-mu tiles (G1 reads only the live columns)
      dst[w.dst_base * nL + ((int64_t)w.mu_local * nL + L) * w.k_tile + k] = tile[threadIdx.x][r];
  }
}

// C_I panels: column q of G (ld nocc) = row cmap[q] of C (row-major, ld ldc), zero for padding.
__global__ void k_gather_c_scr(const double* __restrict__ C, int ldc, int nocc, const int* __restrict__ cmap,
                               int64_t sum_k, double* __restrict__ G) {
  const int64_t total = sum_k * nocc;
  for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < total;
       idx += (int64_t)gridDim.x * blockDim.x) {
    const int64_t q = idx / nocc;
    const int i = (int)(idx - q * nocc);
    const int nu = cmap[q];
    G[idx] = nu >= 0 ? C[(int64_t)nu * ldc + i] : 0.0;
  }
}

// Pointer arrays of the batched calls (entries ordered by bucket), rebuilt per
// G1 call because nL / nocc / the T and dense addresses are per call.
// nLb: column stride of the compact operand (nL, or l_valid for a persisted trimmed last block);
// nL: aux width of the T layout [mu][L][i].
__global__ void k_build_ptrs_scr(const int* __restrict__ order, int n, const long long* __restrict__ qk,
                                 const long long* __restrict__ pk, const int* __restrict__ mu0, const double* G,
                                 int nocc, const double* dense, int nLb, int nL, double* T, const double** Ap,
                                 const double** Bp, double** Cp) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  const int t = order[j];
  Ap[j] = G + qk[t] * nocc;
  Bp[j] = dense + pk[t] * nLb;
  Cp[j] = T + (int64_t)mu0[t] * nL * nocc;
}

__global__ void k_pair_map(const cbemu_int2* __restrict__ pairs, int64_t nslots, int nao, int* __restrict__ map) {
  for (int64_t s = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; s < nslots; s += (int64_t)gridDim.x * blockDim.x) {
    const cbemu_int2 p = pairs[s];
    map[(int64_t)p.x * nao + p.y] = (int)s;
    map[(int64_t)p.y * nao + p.x] = (int)s;
  }
}

// K is symmetric; copy the upper triangle (column-major i <= j, which is what
// DSYRK UPPER writes) onto the lower one so both triangles hold identical bits.
__global__ void k_symmetrize_upper(double* __restrict__ K, int n) {
  const int64_t total = (int64_t)n * n;
  for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < total;
       idx += (int64_t)gridDim.x * blockDim.x) {
    const int64_t i = idx % n, j = idx / n;  // column-major (i, j)
    if (i > j) K[idx] = K[j + i * (int64_t)n];
  }
}

// G2 TRI computed the lower block triangle: copy the lower triangle (i > j)
// onto the upper one.
__global__ void k_symmetrize_lower(double* __restrict__ K, int n) {
  const int64_t total = (int64_t)n * n;
  for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < total;
       idx += (int64_t)gridDim.x * blockDim.x) {
    const int64_t i = idx % n, j = idx / n;  // column-major (i, j)
    if (i < j) K[idx] = K[j + i * (int64_t)n];
  }
}

// d_s = D[mu,mu] on the diagonal, D[mu,nu] + D[nu,mu] off the diagonal.
__global__ void k_gather_density(const cbemu_int2* __restrict__ pairs, int64_t nslots, const double* __restrict__ dm,
                                 int nao, double* __restrict__ d) {
  for (int64_t s = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; s < nslots; s += (int64_t)gridDim.x * blockDim.x) {
    const cbemu_int2 p = pairs[s];
    const double a = dm[(int64_t)p.x * nao + p.y];
    d[s] = p.x == p.y ? a : a + dm[(int64_t)p.y * nao + p.x];
  }
}

__global__ void k_scatter_j(const cbemu_int2* __restrict__ pairs, int64_t nslots, const double* __restrict__ js,
                            int nao, double* __restrict__ J) {
  for (int64_t s = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; s < nslots; s += (int64_t)gridDim.x * blockDim.x) {
    const cbemu_int2 p = pairs[s];
    J[(int64_t)p.x * nao + p.y] = js[s];
    J[(int64_t)p.y * nao + p.x] = js[s];
  }
}

__global__ void k_set_int(int* p, int v) { *p = v; }
__global__ void k_record_int(const int* p, int* ring, uint32_t slot) { ring[slot] = *p; }

// ------------------------------------------------------------------ backend
struct EmuFns {  // cuBLAS >= 13.1 only
  cublasStatus_t (*set_control)(cublasHandle_t, cudaEmulationMantissaControl) = nullptr;
  cublasStatus_t (*set_max_bits)(cublasHandle_t, int) = nullptr;
  cublasStatus_t (*set_offset)(cublasHandle_t, int) = nullptr;
  cublasStatus_t (*set_bitptr)(cublasHandle_t, int*) = nullptr;
  cublasStatus_t (*set_special)(cublasHandle_t, cudaEmulationSpecialValuesSupport) = nullptr;
};

struct Backend {
  cbemu_config cfg{};
  cudaStream_t stream = nullptr;
  cublasHandle_t hk = nullptr;  // K handle (math per cfg)
  cublasHandle_t hn = nullptr;  // native handle (J, transposes)
  EmuFns fn;
  // attached triangle
  const double* tri = nullptr;
  const cbemu_int2* pairs = nullptr;
  int64_t nslots = 0, naux = 0;
  int nao = 0;
  int* pair_map = nullptr;
  size_t pair_map_bytes = 0;
  int* tiles = nullptr;  // TILESKIP: active (mu, nu tile) ids
  int64_t n_tiles = 0, tiles_total = 0;
  int ntile = 0;
  int g2_blocks_used = 0;  // TRI: column blocks after the min-width rule (last call)
  int last_l_valid = 0;    // l_valid of the most recent unpack (G1/G2 of that block skip L >= l_valid)
  // G1 SCR (v3)
  struct ScrBucket { int k, rows, start, count; };
  std::vector<ScrBucket> scr_buckets;
  int scr_ntiles = 0;
  int64_t scr_sum_k = 0;        // sum_I k_I (C panel columns)
  int64_t scr_p_total = 0;      // sum_I k_I * rows_I (compact elements per unit nL)
  int64_t scr_useful = 0;       // sum_mu deg(mu): screened (mu, nu) products actually nonzero
  int64_t scr_work_items = 0;
  int* scr_cmap = nullptr;      // [sum_k] nu or -1
  int* scr_smap = nullptr;      // [p_total] slot or -1, row (I, mu_local) at Sk_I + mu_local*k_I
  ScrWork* scr_work = nullptr;  // unpack work list
  int* scr_order = nullptr;     // tile ids ordered by bucket
  long long* scr_qk = nullptr;  // per tile: C panel column offset
  long long* scr_pk = nullptr;  // per tile: compact offset in units of nL
  int* scr_mu0 = nullptr;       // per tile: first mu
  double* scr_g = nullptr;      // C panels, sum_k x nocc
  size_t scr_g_bytes = 0;
  void* scr_ptrs = nullptr;     // 3 x ntiles device pointers
  uint64_t n_g1_batched = 0;
  // Persist (INT8DFK_CB_PERSIST=1, read here like the kernel pack reads R21_KA_PERSIST): the compact G1
  // operand of every L block is built once and kept for later K calls (OURS `_pers` analog). The first
  // block lives in the core's unpack buffer, the others in backend allocations; a trimmed last block
  // (per-mu tiles) is stored with column stride l_valid.
  struct PersistEntry {
    const double* tri;
    int64_t l0;
    int l_valid, nL, stride;
    double* buf;
    size_t bytes;
    bool owned;
  };
  bool persist = false;
  std::vector<PersistEntry> pcache;
  const double* p_core_dense = nullptr;  // core buffer the cache was built against (realloc -> rebuild)
  int p_core_nL = 0;
  const double* g1_b = nullptr;          // operand of the block of the most recent unpack (persist only)
  int g1_b_stride = 0;
  uint64_t n_persist_hits = 0, n_persist_builds = 0;
  size_t persist_owned_bytes = 0;
  // C panels are gathered once per K call and reused by every L block (OURS: one C gather per call).
  uint64_t kcall = 0;                    // bumped by unpack(l0 == 0) = start of a K call
  const double* g_src = nullptr;
  int g_ldc = 0, g_nocc = 0;
  uint64_t g_kcall = ~0ull;
  uint64_t n_gather = 0;
  double* ct = nullptr;  // transposed C for the TT orientation
  size_t ct_bytes = 0;
  // verify mode: per-call retained-bit receipts
  int* bitptr = nullptr;
  int* ring = nullptr;
  uint32_t ring_len = 0, ring_cursor = 0;
  std::vector<uint8_t> ring_role;  // 1 = G1, 2 = G2
  // counters
  uint64_t n_unpack = 0, n_g1 = 0, n_g2 = 0, n_g2_gemm = 0, n_finish = 0, n_j = 0;
  size_t ws_bytes = 0;
  bool ws_set = false;
};

int resolve_emulation(Backend* b) {
  void* self = RTLD_DEFAULT;
  b->fn.set_control = reinterpret_cast<decltype(b->fn.set_control)>(
      dlsym(self, "cublasSetFixedPointEmulationMantissaControl"));
  b->fn.set_max_bits = reinterpret_cast<decltype(b->fn.set_max_bits)>(
      dlsym(self, "cublasSetFixedPointEmulationMaxMantissaBitCount"));
  b->fn.set_offset = reinterpret_cast<decltype(b->fn.set_offset)>(
      dlsym(self, "cublasSetFixedPointEmulationMantissaBitOffset"));
  b->fn.set_bitptr = reinterpret_cast<decltype(b->fn.set_bitptr)>(
      dlsym(self, "cublasSetFixedPointEmulationMantissaBitCountPointer"));
  b->fn.set_special = reinterpret_cast<decltype(b->fn.set_special)>(
      dlsym(self, "cublasSetEmulationSpecialValuesSupport"));
  if (!b->fn.set_control || !b->fn.set_max_bits || !b->fn.set_offset || !b->fn.set_bitptr || !b->fn.set_special)
    return kErrNoEmulationApi;
  return 0;
}

int configure_k_handle(Backend* b) {
  const cbemu_config& c = b->cfg;
  if (!c.math) {
    CB_BLAS(cublasSetMathMode(b->hk, CUBLAS_DEFAULT_MATH));
    return 0;
  }
  CB_BLAS(cublasSetMathMode(b->hk, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
  CB_BLAS(cublasSetEmulationStrategy(b->hk, (cublasEmulationStrategy_t)c.strategy));
  CB_BLAS(b->fn.set_control(b->hk, (cudaEmulationMantissaControl)c.control));
  CB_BLAS(b->fn.set_offset(b->hk, c.offset));
  CB_BLAS(b->fn.set_special(b->hk, c.special < 0 ? CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_DEFAULT
                                                  : (cudaEmulationSpecialValuesSupport)c.special));
  CB_BLAS(b->fn.set_max_bits(b->hk, c.bits_g1));
  CB_BLAS(b->fn.set_bitptr(b->hk, c.verify ? b->bitptr : nullptr));
  return 0;
}

// verify-mode bracket around one emulated cuBLAS call
int verify_before(Backend* b) {
  if (!b->cfg.verify || !b->cfg.math) return 0;
  k_set_int<<<1, 1, 0, b->stream>>>(b->bitptr, -2);
  CB_CUDA(cudaGetLastError());
  return 0;
}
int verify_after(Backend* b, uint8_t role) {
  if (!b->cfg.verify || !b->cfg.math) return 0;
  if (b->ring_cursor >= b->ring_len) {  // grow (host sync is fine: verify runs are not timed)
    const uint32_t len = b->ring_len ? 2 * b->ring_len : 4096;
    int* bigger = nullptr;
    CB_CUDA(cudaStreamSynchronize(b->stream));
    CB_CUDA(cudaMalloc(&bigger, (size_t)len * sizeof(int)));
    if (b->ring) {
      CB_CUDA(cudaMemcpy(bigger, b->ring, (size_t)b->ring_len * sizeof(int), cudaMemcpyDeviceToDevice));
      CB_CUDA(cudaFree(b->ring));
    }
    b->ring = bigger;
    b->ring_len = len;
  }
  k_record_int<<<1, 1, 0, b->stream>>>(b->bitptr, b->ring, b->ring_cursor);
  CB_CUDA(cudaGetLastError());
  b->ring_role.push_back(role);
  ++b->ring_cursor;
  return 0;
}

std::string mapped_paths(const char* needle) {
  std::ifstream maps("/proc/self/maps");
  std::string line;
  std::set<std::string> seen;
  while (std::getline(maps, line)) {
    const auto pos = line.find('/');
    if (pos != std::string::npos && line.find(needle) != std::string::npos) seen.insert(line.substr(pos));
  }
  std::string out;
  for (const auto& s : seen) out += (out.empty() ? "" : ";") + s;
  return out;
}

template <class V>
int upload_vec(Backend* b, V** dst, const std::vector<V>& src) {
  if (*dst) CB_CUDA(cudaFree(*dst));
  *dst = nullptr;
  if (src.empty()) return 0;
  CB_CUDA(cudaMalloc(reinterpret_cast<void**>(dst), src.size() * sizeof(V)));
  CB_CUDA(cudaMemcpyAsync(*dst, src.data(), src.size() * sizeof(V), cudaMemcpyHostToDevice, b->stream));
  return 0;
}

// G1 SCR structures, built once at attach (host round trip = setup time):
// per-mu screened neighbour lists -> tiles of g1_tile rows -> union N_I padded
// to g1_kq (capped at nao) -> C gather map, slot map, unpack work list, buckets.
int scr_build(Backend* b) {
  const int nao = b->nao, bt = b->cfg.g1_tile, kq = b->cfg.g1_kq;
  std::vector<cbemu_int2> pairs((size_t)b->nslots);
  CB_CUDA(cudaMemcpyAsync(pairs.data(), b->pairs, pairs.size() * sizeof(cbemu_int2), cudaMemcpyDeviceToHost,
                          b->stream));
  CB_CUDA(cudaStreamSynchronize(b->stream));
  std::vector<int64_t> deg((size_t)nao + 1, 0);
  for (const auto& p : pairs) {
    if (p.x < 0 || p.y < 0 || p.x >= nao || p.y >= nao) return kErrArg;
    deg[(size_t)p.x + 1]++;
    if (p.x != p.y) deg[(size_t)p.y + 1]++;
  }
  for (int m = 0; m < nao; ++m) deg[(size_t)m + 1] += deg[(size_t)m];
  std::vector<int> nb_nu((size_t)deg[nao]), nb_slot((size_t)deg[nao]);
  std::vector<int64_t> fill(deg.begin(), deg.end() - 1);
  for (int64_t s = 0; s < (int64_t)pairs.size(); ++s) {
    const cbemu_int2 p = pairs[(size_t)s];
    nb_nu[(size_t)fill[p.x]] = p.y;
    nb_slot[(size_t)fill[p.x]++] = (int)s;
    if (p.x != p.y) {
      nb_nu[(size_t)fill[p.y]] = p.x;
      nb_slot[(size_t)fill[p.y]++] = (int)s;
    }
  }
  std::vector<std::pair<int, int>> row;
  for (int m = 0; m < nao; ++m) {  // sort each row by nu (deterministic layout)
    row.clear();
    for (int64_t e = deg[m]; e < deg[(size_t)m + 1]; ++e) row.emplace_back(nb_nu[(size_t)e], nb_slot[(size_t)e]);
    std::sort(row.begin(), row.end());
    for (size_t e = 0; e < row.size(); ++e) {
      nb_nu[(size_t)deg[m] + e] = row[e].first;
      nb_slot[(size_t)deg[m] + e] = row[e].second;
    }
  }
  const int ntiles = (nao + bt - 1) / bt;
  std::vector<int> mu0((size_t)ntiles), rows((size_t)ntiles), kt((size_t)ntiles), cmap, smap, uni;
  std::vector<long long> qk((size_t)ntiles), pk((size_t)ntiles);
  std::vector<ScrWork> work;
  std::vector<char> mark((size_t)nao, 0);
  int64_t sum_k = 0, p_total = 0, useful = 0;
  for (int t = 0; t < ntiles; ++t) {
    const int m0 = t * bt, r = std::min(bt, nao - m0);
    uni.clear();
    for (int m = m0; m < m0 + r; ++m) {
      useful += deg[(size_t)m + 1] - deg[(size_t)m];
      for (int64_t e = deg[m]; e < deg[(size_t)m + 1]; ++e) {
        const int nu = nb_nu[(size_t)e];
        if (!mark[(size_t)nu]) {
          mark[(size_t)nu] = 1;
          uni.push_back(nu);
        }
      }
    }
    std::sort(uni.begin(), uni.end());
    for (const int nu : uni) mark[(size_t)nu] = 0;
    const int k = (int)uni.size();
    const int kpad = (int)std::min<int64_t>((((int64_t)std::max(k, 1) + kq - 1) / kq) * kq, (int64_t)nao);
    mu0[(size_t)t] = m0;
    rows[(size_t)t] = r;
    kt[(size_t)t] = kpad;
    qk[(size_t)t] = sum_k;
    pk[(size_t)t] = p_total;
    for (int q = 0; q < kpad; ++q) cmap.push_back(q < k ? uni[(size_t)q] : -1);
    for (int ml = 0; ml < r; ++ml) {
      const int m = m0 + ml;
      const long long row_off = (long long)smap.size();
      int64_t e = deg[m];
      for (int q = 0; q < kpad; ++q) {
        int s = -1;
        if (q < k) {
          const int nu = uni[(size_t)q];
          while (e < deg[(size_t)m + 1] && nb_nu[(size_t)e] < nu) ++e;
          if (e < deg[(size_t)m + 1] && nb_nu[(size_t)e] == nu) s = nb_slot[(size_t)e];
        }
        smap.push_back(s);
      }
      for (int kb = 0; kb < kpad; kb += 32) work.push_back(ScrWork{(long long)p_total, row_off, ml, kpad, kb, 0});
    }
    sum_k += kpad;
    p_total += (int64_t)kpad * r;
  }
  if (p_total > (int64_t)nao * nao || (int64_t)work.size() > INT_MAX) return kErrOverflow;
  std::map<std::pair<int, int>, std::vector<int>> groups;
  for (int t = 0; t < ntiles; ++t) groups[{kt[(size_t)t], rows[(size_t)t]}].push_back(t);
  std::vector<int> order;
  b->scr_buckets.clear();
  for (const auto& g : groups) {
    b->scr_buckets.push_back({g.first.first, g.first.second, (int)order.size(), (int)g.second.size()});
    order.insert(order.end(), g.second.begin(), g.second.end());
  }
  int rc;
  if ((rc = upload_vec(b, &b->scr_cmap, cmap)) || (rc = upload_vec(b, &b->scr_smap, smap)) ||
      (rc = upload_vec(b, &b->scr_work, work)) || (rc = upload_vec(b, &b->scr_order, order)) ||
      (rc = upload_vec(b, &b->scr_qk, qk)) || (rc = upload_vec(b, &b->scr_pk, pk)) ||
      (rc = upload_vec(b, &b->scr_mu0, mu0)))
    return rc;
  if (b->scr_ptrs) CB_CUDA(cudaFree(b->scr_ptrs));
  CB_CUDA(cudaMalloc(&b->scr_ptrs, (size_t)3 * ntiles * sizeof(void*)));
  CB_CUDA(cudaStreamSynchronize(b->stream));  // host vectors die here
  b->scr_ntiles = ntiles;
  b->scr_sum_k = sum_k;
  b->scr_p_total = p_total;
  b->scr_useful = useful;
  b->scr_work_items = (int64_t)work.size();
  return 0;
}

// Live aux columns of the current block: l_valid of the most recent unpack (G1 / G2 always follow the
// unpack of their block); nL if no unpack was recorded.
int scr_live_l(const Backend* b, int nL) {
  return (b->last_l_valid > 0 && b->last_l_valid <= nL) ? b->last_l_valid : nL;
}

void persist_clear(Backend* b) {
  for (const auto& e : b->pcache)
    if (e.owned && e.buf) cudaFree(e.buf);
  b->pcache.clear();
  b->persist_owned_bytes = 0;
  b->g1_b = nullptr;
  b->g1_b_stride = 0;
}

// ------------------------------------------------------------------ API
int api_create(const cbemu_config* cfg, void* stream, void** out) {
  if (!cfg || !out) return kErrArg;
  if (cfg->g1_orient < 0 || cfg->g1_orient > 3 || cfg->g2_mode < 0 || cfg->g2_mode > 2 || cfg->unpack < 0 ||
      cfg->unpack > 2 || cfg->math < 0 || cfg->math > 1)
    return kErrArg;
  if (cfg->g1_orient == CBEMU_G1_SCR ? (cfg->g1_tile < 1 || cfg->g1_tile > 1024 || cfg->g1_kq < 1 ||
                                        cfg->g1_kq > 1024 || cfg->unpack != 0)
                                     : (cfg->g1_tile != 0 || cfg->g1_kq != 0))
    return kErrArg;
  if (cfg->g2_mode == CBEMU_G2_TRI ? (cfg->g2_blocks < 2 || cfg->g2_blocks > 64 || cfg->g2_min_width < 0)
                                   : (cfg->g2_blocks != 0 || cfg->g2_min_width != 0))
    return kErrArg;
  if (cfg->reserved != 0) return kErrArg;
  if (cfg->unpack == CBEMU_UNPACK_TILESKIP && cfg->g1_orient != CBEMU_G1_NN) return kErrArg;
  bool persist = false;
  if (const char* p = std::getenv("INT8DFK_CB_PERSIST")) {  // strict: "", "0" or "1"
    if (std::strcmp(p, "1") == 0) persist = true;
    else if (*p && std::strcmp(p, "0") != 0) return kErrArg;
  }
  if (persist && cfg->g1_orient != CBEMU_G1_SCR) return kErrArg;  // implemented for the screened G1 only
  Backend* b = new (std::nothrow) Backend();
  if (!b) return kErrArg;
  b->cfg = *cfg;
  b->persist = persist;
  b->stream = static_cast<cudaStream_t>(stream);
  int rc = 0;
  if (cfg->math && (rc = resolve_emulation(b)) != 0) { delete b; return rc; }
  if (cublasCreate(&b->hk) != CUBLAS_STATUS_SUCCESS || cublasCreate(&b->hn) != CUBLAS_STATUS_SUCCESS) {
    delete b;
    return 2000 + (int)CUBLAS_STATUS_NOT_INITIALIZED;
  }
  // Stream first: cublasSetStream resets any workspace set earlier.
  if (cublasSetStream(b->hk, b->stream) != CUBLAS_STATUS_SUCCESS ||
      cublasSetStream(b->hn, b->stream) != CUBLAS_STATUS_SUCCESS) {
    cublasDestroy(b->hk); cublasDestroy(b->hn); delete b;
    return 2000 + (int)CUBLAS_STATUS_INVALID_VALUE;
  }
  cublasSetMathMode(b->hn, CUBLAS_DEFAULT_MATH);
  if (cfg->verify && cfg->math && cudaMalloc(&b->bitptr, sizeof(int)) != cudaSuccess) {
    cublasDestroy(b->hk); cublasDestroy(b->hn); delete b;
    return 1000 + (int)cudaErrorMemoryAllocation;
  }
  if ((rc = configure_k_handle(b)) != 0) {
    cublasDestroy(b->hk); cublasDestroy(b->hn); if (b->bitptr) cudaFree(b->bitptr); delete b;
    return rc;
  }
  *out = b;
  return 0;
}

int api_set_workspace(void* backend, void* ws, size_t bytes) {
  Backend* b = static_cast<Backend*>(backend);
  if (!b) return kErrArg;
  CB_BLAS(cublasSetWorkspace(b->hk, ws, bytes));
  b->ws_bytes = bytes;
  b->ws_set = true;
  return 0;
}

int api_attach(void* backend, const double* tri, const cbemu_int2* pairs, int64_t nslots, int64_t naux, int32_t nao) {
  Backend* b = static_cast<Backend*>(backend);
  if (!b || !tri || !pairs || nslots <= 0 || naux <= 0 || nao <= 0) return kErrArg;
  if (nslots > INT_MAX) return kErrOverflow;  // slot indices are stored as int in the pair map
  CB_CUDA(cudaStreamSynchronize(b->stream));  // a re-attach invalidates every persisted operand
  persist_clear(b);
  b->p_core_dense = nullptr;
  b->p_core_nL = 0;
  b->g_src = nullptr;
  b->tri = tri;
  b->pairs = pairs;
  b->nslots = nslots;
  b->naux = naux;
  b->nao = nao;
  if (b->cfg.g1_orient == CBEMU_G1_NN &&
      (b->cfg.unpack == CBEMU_UNPACK_TILE || b->cfg.unpack == CBEMU_UNPACK_TILESKIP)) {
    const size_t bytes = (size_t)nao * (size_t)nao * sizeof(int);
    if (b->pair_map_bytes != bytes) {
      if (b->pair_map) CB_CUDA(cudaFree(b->pair_map));
      CB_CUDA(cudaMalloc(&b->pair_map, bytes));
      b->pair_map_bytes = bytes;
    }
    CB_CUDA(cudaMemsetAsync(b->pair_map, 0xff, bytes, b->stream));  // -1 = screened
    k_pair_map<<<1024, 256, 0, b->stream>>>(pairs, nslots, nao, b->pair_map);
    CB_CUDA(cudaGetLastError());
  }
  if (b->cfg.g1_orient == CBEMU_G1_NN && b->cfg.unpack == CBEMU_UNPACK_TILESKIP) {
    // Active-tile list, built once (host round trip at attach = setup time).
    const int ntile = (nao + 31) / 32;
    const size_t nflags = (size_t)nao * (size_t)ntile;
    if (nflags > (size_t)INT_MAX) return kErrOverflow;
    uint8_t* flags_d = nullptr;
    CB_CUDA(cudaMalloc(&flags_d, nflags));
    CB_CUDA(cudaMemsetAsync(flags_d, 0, nflags, b->stream));
    k_tile_flags<<<1024, 256, 0, b->stream>>>(pairs, nslots, ntile, flags_d);
    CB_CUDA(cudaGetLastError());
    std::vector<uint8_t> flags(nflags);
    CB_CUDA(cudaMemcpyAsync(flags.data(), flags_d, nflags, cudaMemcpyDeviceToHost, b->stream));
    CB_CUDA(cudaStreamSynchronize(b->stream));
    CB_CUDA(cudaFree(flags_d));
    std::vector<int> list;
    list.reserve(nflags);
    for (size_t t = 0; t < nflags; ++t)
      if (flags[t]) list.push_back((int)t);
    if (b->tiles) CB_CUDA(cudaFree(b->tiles));
    b->tiles = nullptr;
    b->n_tiles = (int64_t)list.size();
    b->tiles_total = (int64_t)nflags;
    b->ntile = ntile;
    if (b->n_tiles) {
      CB_CUDA(cudaMalloc(&b->tiles, list.size() * sizeof(int)));
      CB_CUDA(cudaMemcpyAsync(b->tiles, list.data(), list.size() * sizeof(int), cudaMemcpyHostToDevice, b->stream));
      CB_CUDA(cudaStreamSynchronize(b->stream));
    }
  }
  if (b->cfg.g1_orient == CBEMU_G1_SCR) {
    const int rc = scr_build(b);
    if (rc) return rc;
  }
  return 0;
}

int api_unpack(void* backend, int64_t l0, int32_t l_valid, int32_t nL, double* dense) {
  Backend* b = static_cast<Backend*>(backend);
  if (!b || !dense || nL <= 0 || l_valid < 0 || l_valid > nL) return kErrArg;
  if (!b->tri) return kErrNotAttached;
  if (l0 < 0 || l0 + l_valid > b->naux) return kErrArg;
  b->last_l_valid = l_valid;
  Nvtx range("CB|unpack");
  if (b->cfg.g1_orient == CBEMU_G1_SCR) {
    if (l0 == 0) ++b->kcall;  // every K call starts with the block at l0 = 0
    // Per-mu tiles (rows == 1): G1 contracts only the l_valid live columns, so the rest is not written.
    const int wlimit = b->cfg.g1_tile == 1 ? l_valid : nL;
    double* dst = dense;
    int stride = nL;
    if (b->persist) {
      if (dense != b->p_core_dense || nL != b->p_core_nL) {  // new core buffer / block width: rebuild
        persist_clear(b);
        b->p_core_dense = dense;
        b->p_core_nL = nL;
      }
      for (const auto& e : b->pcache) {
        if (e.tri == b->tri && e.l0 == l0 && e.l_valid == l_valid && e.nL == nL) {
          b->g1_b = e.buf;
          b->g1_b_stride = e.stride;
          ++b->n_persist_hits;
          ++b->n_unpack;
          return 0;
        }
      }
      stride = b->cfg.g1_tile == 1 ? std::max(l_valid, 1) : nL;
      const size_t bytes = (size_t)b->scr_p_total * (size_t)stride * sizeof(double);
      bool core_used = false;
      for (const auto& e : b->pcache) core_used |= !e.owned;
      bool owned = false;
      if (core_used) {
        CB_CUDA(cudaMalloc(&dst, bytes));
        owned = true;
        b->persist_owned_bytes += bytes;
      }
      b->pcache.push_back(Backend::PersistEntry{b->tri, l0, l_valid, nL, stride, dst, bytes, owned});
      b->g1_b = dst;
      b->g1_b_stride = stride;
      ++b->n_persist_builds;
    }
    if (b->scr_work_items && wlimit > 0) {
      const dim3 grid((unsigned)b->scr_work_items, (wlimit + 31) / 32), block(32, 8);
      k_unpack_scr<<<grid, block, 0, b->stream>>>(b->tri, b->scr_smap, b->scr_work, b->naux, l0, l_valid, stride,
                                                  wlimit, dst);
    }
  } else if (b->cfg.g1_orient == CBEMU_G1_NN) {
    if (b->cfg.unpack == CBEMU_UNPACK_TILE) {
      const dim3 grid((b->nao + 31) / 32, (nL + 31) / 32, b->nao), block(32, 8);
      k_unpack_nn_tile<<<grid, block, 0, b->stream>>>(b->tri, b->pair_map, b->naux, l0, l_valid, nL, b->nao, dense);
    } else if (b->cfg.unpack == CBEMU_UNPACK_TILESKIP) {
      if (b->n_tiles) {
        const dim3 grid((unsigned)b->n_tiles, (nL + 31) / 32), block(32, 8);
        k_unpack_nn_tilelist<<<grid, block, 0, b->stream>>>(b->tri, b->pair_map, b->tiles, b->ntile, b->naux, l0,
                                                             l_valid, nL, b->nao, dense);
      }
    } else {
      k_unpack_nn_scatter<<<4096, 256, 0, b->stream>>>(b->tri, b->pairs, b->nslots, b->naux, l0, l_valid, nL,
                                                       b->nao, dense);
    }
  } else {
    const int64_t threads = b->nslots * 32;
    const int64_t blocks = (threads + 255) / 256;
    k_unpack_lvec<<<(unsigned)blocks, 256, 0, b->stream>>>(b->tri, b->pairs, b->nslots, b->naux, l0, l_valid, nL,
                                                           b->nao, dense);
  }
  CB_CUDA(cudaGetLastError());
  ++b->n_unpack;
  return 0;
}

int api_g1(void* backend, const double* C, int32_t ldc, int32_t nocc, const double* dense, int32_t nL, double alpha,
           double* T) {
  Backend* b = static_cast<Backend*>(backend);
  if (!b || !C || !dense || !T || nocc <= 0 || ldc < nocc || nL <= 0) return kErrArg;
  if (!b->tri) return kErrNotAttached;
  const int64_t nao = b->nao, n = (int64_t)nL * nao;
  const double zero = 0.0;
  Nvtx range("CB|G1");
  if (b->cfg.math) CB_BLAS(b->fn.set_max_bits(b->hk, b->cfg.bits_g1));
  int rc = verify_before(b);
  if (rc) return rc;
  switch (b->cfg.g1_orient) {
    case CBEMU_G1_NN:  // T = C^T-view (nocc x nao, ld ldc) . B(mu,L,nu) viewed nao x n (ld nao)
      CB_BLAS(cublasDgemm_64(b->hk, CUBLAS_OP_N, CUBLAS_OP_N, nocc, n, nao, &alpha, C, ldc, dense, nao, &zero, T,
                             nocc));
      break;
    case CBEMU_G1_NT:  // B(nu,mu,L) viewed n x nao (ld n), op T
      CB_BLAS(cublasDgemm_64(b->hk, CUBLAS_OP_N, CUBLAS_OP_T, nocc, n, nao, &alpha, C, ldc, dense, n, &zero, T,
                             nocc));
      break;
    case CBEMU_G1_TT: {  // transposed C layout: A = C stored nao x nocc (ld nao), op T; B as NT
      const size_t bytes = (size_t)nao * (size_t)nocc * sizeof(double);
      if (b->ct_bytes < bytes) {
        if (b->ct) CB_CUDA(cudaFree(b->ct));
        CB_CUDA(cudaMalloc(&b->ct, bytes));
        b->ct_bytes = bytes;
      }
      const double one = 1.0;
      // ct (nao x nocc, column-major) = transpose of the (nocc x nao, ld ldc) view of C
      CB_BLAS(cublasDgeam(b->hn, CUBLAS_OP_T, CUBLAS_OP_N, (int)nao, nocc, &one, C, ldc, &zero, b->ct, (int)nao,
                          b->ct, (int)nao));
      CB_BLAS(cublasDgemm_64(b->hk, CUBLAS_OP_T, CUBLAS_OP_T, nocc, n, nao, &alpha, b->ct, nao, dense, n, &zero, T,
                             nocc));
      break;
    }
    case CBEMU_G1_SCR: {  // screened ragged K: C panels + one DgemmBatched per (k_I, rows_I) bucket
      const size_t gbytes = (size_t)b->scr_sum_k * (size_t)nocc * sizeof(double);
      if (b->scr_g_bytes < gbytes) {
        if (b->scr_g) CB_CUDA(cudaFree(b->scr_g));
        b->scr_g = nullptr;
        b->scr_g_bytes = 0;
        b->g_src = nullptr;  // panel cache invalid
        CB_CUDA(cudaMalloc(&b->scr_g, gbytes));
        b->scr_g_bytes = gbytes;
      }
      // Same C view within the same K call (later L blocks of a closed-shell / single-chunk call): the
      // panels from the first block are still in scr_g (stream order), so the gather is skipped.
      if (!(b->g_src == C && b->g_ldc == ldc && b->g_nocc == nocc && b->g_kcall == b->kcall)) {
        k_gather_c_scr<<<1024, 256, 0, b->stream>>>(C, ldc, nocc, b->scr_cmap, b->scr_sum_k, b->scr_g);
        CB_CUDA(cudaGetLastError());
        b->g_src = C;
        b->g_ldc = ldc;
        b->g_nocc = nocc;
        b->g_kcall = b->kcall;
        ++b->n_gather;
      }
      const double* bsrc = dense;
      int bstride = nL;
      if (b->persist && b->g1_b) {  // persisted operand of the current block
        bsrc = b->g1_b;
        bstride = b->g1_b_stride;
      }
      const int nt = b->scr_ntiles;
      void** base = static_cast<void**>(b->scr_ptrs);
      const double** Ap = static_cast<const double**>(static_cast<void*>(base));
      const double** Bp = static_cast<const double**>(static_cast<void*>(base + nt));
      double** Cp = static_cast<double**>(static_cast<void*>(base + 2 * (size_t)nt));
      k_build_ptrs_scr<<<(nt + 255) / 256, 256, 0, b->stream>>>(b->scr_order, nt, b->scr_qk, b->scr_pk, b->scr_mu0,
                                                                 b->scr_g, nocc, bsrc, bstride, nL, T, Ap, Bp, Cp);
      CB_CUDA(cudaGetLastError());
      for (size_t j = 0; j < b->scr_buckets.size(); ++j) {
        const auto& bk = b->scr_buckets[j];
        if (j > 0) {  // one verify record per cuBLAS call
          if ((rc = verify_after(b, 1)) != 0) return rc;
          if ((rc = verify_before(b)) != 0) return rc;
        }
        // rows == 1 (per-mu ragged K): only the l_valid live L columns (OURS dead-CTA skip analog);
        // the T columns L >= l_valid are never read because G2 trims its K extent the same way.
        const int64_t ncol = bk.rows == 1 ? (int64_t)scr_live_l(b, nL) : (int64_t)bk.rows * nL;
        CB_BLAS(cublasDgemmBatched_64(b->hk, CUBLAS_OP_N, CUBLAS_OP_N, nocc, ncol, bk.k, &alpha,
                                      Ap + bk.start, nocc, Bp + bk.start, bk.k, &zero, Cp + bk.start, nocc,
                                      bk.count));
        ++b->n_g1_batched;
      }
      break;
    }
    default:
      return kErrArg;
  }
  if ((rc = verify_after(b, 1)) != 0) return rc;
  ++b->n_g1;
  return 0;
}

int api_g2(void* backend, const double* T, int32_t nL, int32_t nocc, double beta, double* K) {
  Backend* b = static_cast<Backend*>(backend);
  if (!b || !T || !K || nL <= 0 || nocc <= 0) return kErrArg;
  if (!b->tri) return kErrNotAttached;
  // T columns are (L, i) per mu with stride ld = nL*nocc; only L < l_valid carry data (the rest are zero or,
  // for the per-mu screened G1, unwritten), so the contraction runs over k2 = l_valid*nocc (OURS compact T
  // columns / dead-CTA skip analog; changes nothing but the partial last block).
  const int64_t nao = b->nao, ld = (int64_t)nL * nocc, k2 = (int64_t)scr_live_l(b, nL) * nocc;
  const double one = 1.0;
  Nvtx range("CB|G2");
  if (b->cfg.math) CB_BLAS(b->fn.set_max_bits(b->hk, b->cfg.bits_g2));
  int rc = verify_before(b);
  if (rc) return rc;
  if (b->cfg.g2_mode == CBEMU_G2_TRI) {
    // Column blocks [c0, c1) of (nearly) equal width, boundaries on multiples
    // of 64 (the last one ends at nao): K[c0:, c0:c1] = T[:, c0:]^T T[:, c0:c1].
    // Row / column scales of the emulated product depend only on the rows of
    // op(A) and the columns of B, so each entry sees the same scaling as in
    // the full GEMM; only the computed region changes.
    int nb = b->cfg.g2_blocks;
    if (b->cfg.g2_min_width > 0) {
      const int64_t fit = nao / b->cfg.g2_min_width;
      nb = (int)(fit < 1 ? 1 : (fit < nb ? fit : nb));
    }
    b->g2_blocks_used = nb;
    int64_t c0 = 0;
    for (int blk = 1; blk <= nb && c0 < nao; ++blk) {
      int64_t c1 = blk == nb ? nao : ((nao * blk / nb + 63) / 64) * 64;
      if (c1 > nao) c1 = nao;
      if (c1 <= c0) continue;
      if (blk > 1 && (rc = verify_before(b)) != 0) return rc;
      CB_BLAS(cublasDgemm_64(b->hk, CUBLAS_OP_T, CUBLAS_OP_N, nao - c0, c1 - c0, k2, &one, T + c0 * ld, ld,
                             T + c0 * ld, ld, &beta, K + c0 + c0 * nao, nao));
      if ((rc = verify_after(b, 2)) != 0) return rc;
      ++b->n_g2_gemm;
      c0 = c1;
    }
    ++b->n_g2;
    return 0;
  }
  if (b->cfg.g2_mode == CBEMU_G2_SYRK)
    CB_BLAS(cublasDsyrk_64(b->hk, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, nao, k2, &one, T, ld, &beta, K, nao));
  else
    CB_BLAS(cublasDgemm_64(b->hk, CUBLAS_OP_T, CUBLAS_OP_N, nao, nao, k2, &one, T, ld, T, ld, &beta, K, nao));
  if ((rc = verify_after(b, 2)) != 0) return rc;
  ++b->n_g2;
  ++b->n_g2_gemm;
  return 0;
}

int api_finish_k(void* backend, double* K) {
  Backend* b = static_cast<Backend*>(backend);
  if (!b || !K) return kErrArg;
  if (!b->tri) return kErrNotAttached;
  Nvtx range("CB|finish");
  if (b->cfg.g2_mode == CBEMU_G2_TRI)
    k_symmetrize_lower<<<2048, 256, 0, b->stream>>>(K, b->nao);
  else
    k_symmetrize_upper<<<2048, 256, 0, b->stream>>>(K, b->nao);
  CB_CUDA(cudaGetLastError());
  ++b->n_finish;
  return 0;
}

int api_j(void* backend, const double* dm, double* scratch, double* J) {
  Backend* b = static_cast<Backend*>(backend);
  if (!b || !dm || !scratch || !J) return kErrArg;
  if (!b->tri) return kErrNotAttached;
  Nvtx range("CB|J");
  double* d = scratch;
  double* gamma = scratch + b->nslots;
  double* js = gamma + b->naux;
  const double one = 1.0, zero = 0.0;
  k_gather_density<<<2048, 256, 0, b->stream>>>(b->pairs, b->nslots, dm, b->nao, d);
  CB_CUDA(cudaGetLastError());
  // tri viewed column-major (naux x nslots, ld naux)
  CB_BLAS(cublasDgemv_64(b->hn, CUBLAS_OP_N, b->naux, b->nslots, &one, b->tri, b->naux, d, 1, &zero, gamma, 1));
  CB_BLAS(cublasDgemv_64(b->hn, CUBLAS_OP_T, b->naux, b->nslots, &one, b->tri, b->naux, gamma, 1, &zero, js, 1));
  CB_CUDA(cudaMemsetAsync(J, 0, (size_t)b->nao * (size_t)b->nao * sizeof(double), b->stream));
  k_scatter_j<<<2048, 256, 0, b->stream>>>(b->pairs, b->nslots, js, b->nao, J);
  CB_CUDA(cudaGetLastError());
  ++b->n_j;
  return 0;
}

int api_receipt(void* backend, char* buffer, size_t length) {
  Backend* b = static_cast<Backend*>(backend);
  if (!b || !buffer || length == 0) return kErrArg;
  CB_CUDA(cudaStreamSynchronize(b->stream));
  int major = -1, minor = -1, patch = -1;
  cublasGetProperty(MAJOR_VERSION, &major);
  cublasGetProperty(MINOR_VERSION, &minor);
  cublasGetProperty(PATCH_LEVEL, &patch);
  // retained-bit summary per role
  std::map<int, uint64_t> hist[3];
  uint64_t not_emulated[3] = {0, 0, 0};
  if (b->ring_cursor) {
    std::vector<int> host(b->ring_cursor);
    CB_CUDA(cudaMemcpy(host.data(), b->ring, host.size() * sizeof(int), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < host.size(); ++i) {
      const int role = b->ring_role[i];
      hist[role][host[i]] += 1;
      if (host[i] == -2 || host[i] > 79) not_emulated[role] += 1;
    }
  }
  auto hist_json = [&](int role) {
    std::string s = "{";
    bool first = true;
    for (const auto& kv : hist[role]) {
      s += (first ? "" : ",") + std::string("\"") + std::to_string(kv.first) + "\":" + std::to_string(kv.second);
      first = false;
    }
    return s + "}";
  };
  const cbemu_config& c = b->cfg;
  const int n = std::snprintf(
      buffer, length,
      "{\"backend\":\"cbemu_dfk\",\"abi\":%d,\"cublas_property\":\"%d.%d.%d\",\"mapped_cublas\":\"%s\","
      "\"config\":{\"math\":%d,\"strategy\":%d,\"control\":%d,\"bits_g1\":%d,\"bits_g2\":%d,\"offset\":%d,"
      "\"special\":%d,\"g1_orient\":%d,\"g2_mode\":%d,\"unpack\":%d,\"verify\":%d,\"g2_blocks\":%d,"
      "\"g2_min_width\":%d,\"g2_blocks_used\":%d},"
      "\"counters\":{\"unpack\":%llu,\"g1\":%llu,\"g2\":%llu,\"g2_gemm_calls\":%llu,\"finish_k\":%llu,\"j\":%llu},"
      "\"retained_bits\":{\"g1\":%s,\"g2\":%s,\"g1_not_emulated\":%llu,\"g2_not_emulated\":%llu,\"recorded\":%u},"
      "\"bytes\":{\"pair_map\":%zu,\"ct\":%zu,\"workspace\":%zu,\"workspace_set\":%d,\"tiles\":%zu},"
      "\"tiles\":{\"active\":%lld,\"total\":%lld},"
      "\"scr\":{\"tile\":%d,\"kq\":%d,\"tiles\":%d,\"buckets\":%d,\"sum_k\":%lld,\"p_total\":%lld,"
      "\"useful_fraction\":%.6f,\"issued_fraction\":%.6f,\"work_items\":%lld,\"batched_calls\":%llu,"
      "\"gather_calls\":%llu},"
      "\"persist\":{\"on\":%d,\"entries\":%zu,\"builds\":%llu,\"hits\":%llu,\"owned_bytes\":%zu},"
      "\"attached\":{\"nslots\":%lld,\"naux\":%lld,\"nao\":%d}}",
      CBEMU_ABI_VERSION, major, minor, patch, mapped_paths("libcublas.so").c_str(), c.math, c.strategy, c.control,
      c.bits_g1, c.bits_g2, c.offset, c.special, c.g1_orient, c.g2_mode, c.unpack, c.verify, c.g2_blocks,
      c.g2_min_width, b->g2_blocks_used,
      (unsigned long long)b->n_unpack, (unsigned long long)b->n_g1, (unsigned long long)b->n_g2,
      (unsigned long long)b->n_g2_gemm, (unsigned long long)b->n_finish, (unsigned long long)b->n_j,
      hist_json(1).c_str(), hist_json(2).c_str(), (unsigned long long)not_emulated[1],
      (unsigned long long)not_emulated[2], b->ring_cursor, b->pair_map_bytes, b->ct_bytes, b->ws_bytes,
      b->ws_set ? 1 : 0, (size_t)b->n_tiles * sizeof(int), (long long)b->n_tiles, (long long)b->tiles_total,
      c.g1_tile, c.g1_kq, b->scr_ntiles, (int)b->scr_buckets.size(), (long long)b->scr_sum_k,
      (long long)b->scr_p_total, b->nao ? (double)b->scr_useful / ((double)b->nao * b->nao) : 0.0,
      b->nao ? (double)b->scr_p_total / ((double)b->nao * b->nao) : 0.0, (long long)b->scr_work_items,
      (unsigned long long)b->n_g1_batched, (unsigned long long)b->n_gather, b->persist ? 1 : 0, b->pcache.size(),
      (unsigned long long)b->n_persist_builds, (unsigned long long)b->n_persist_hits, b->persist_owned_bytes,
      (long long)b->nslots, (long long)b->naux, b->nao);
  if (n < 0 || (size_t)n >= length) return kErrOverflow;
  return 0;
}

int api_dense_elements(void* backend, int32_t nL, int64_t* elements) {
  Backend* b = static_cast<Backend*>(backend);
  if (!b || !elements || nL <= 0) return kErrArg;
  if (!b->tri) return kErrNotAttached;
  *elements = b->cfg.g1_orient == CBEMU_G1_SCR ? b->scr_p_total * (int64_t)nL
                                              : (int64_t)b->nao * (int64_t)nL * (int64_t)b->nao;
  return 0;
}

void api_destroy(void* backend) {
  Backend* b = static_cast<Backend*>(backend);
  if (!b) return;
  cudaStreamSynchronize(b->stream);
  if (b->hk) cublasDestroy(b->hk);
  if (b->hn) cublasDestroy(b->hn);
  if (b->pair_map) cudaFree(b->pair_map);
  if (b->tiles) cudaFree(b->tiles);
  persist_clear(b);
  for (void* p : {(void*)b->scr_cmap, (void*)b->scr_smap, (void*)b->scr_work, (void*)b->scr_order, (void*)b->scr_qk,
                  (void*)b->scr_pk, (void*)b->scr_mu0, (void*)b->scr_g, b->scr_ptrs})
    if (p) cudaFree(p);
  if (b->ct) cudaFree(b->ct);
  if (b->bitptr) cudaFree(b->bitptr);
  if (b->ring) cudaFree(b->ring);
  delete b;
}

const cbemu_api_v1 kApi = {
    CBEMU_ABI_VERSION, api_create, api_set_workspace, api_attach, api_unpack, api_g1,
    api_g2,            api_finish_k, api_j,          api_receipt, api_destroy, api_dense_elements,
};

}  // namespace

extern "C" CBEMU_EXPORT const cbemu_api_v1* cbemu_get_api(int32_t abi_version) {
  return abi_version == CBEMU_ABI_VERSION ? &kApi : nullptr;
}
