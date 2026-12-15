
//
// Old copy (sm100_p2.cu g1_b_ell_gather_kernel): b_ell[mu][digit][j][k], k in [0, kp), one copy per AO, padded to
// the longest neighbour list.  New copy: b_ell[t][digit][j][k64] with one 64-wide tile per (distinct list, K block).
// tile_mu[t] = an AO that owns the list, tile_kb[t] = the K block.  For k in [0, 64) the tile holds exactly the bytes
// the old copy held at (mu, digit, j, tile_kb * 64 + k), so the G1 arithmetic is unchanged.
// Source: k-major coefficient digit planes planes[digit][j][nu] (row length b_nu); coefficient_indices[mu][k] = nu + 1,
// 0 = padding slot (written as 0, as before).
#include <cuda_runtime.h>
#include <cstdint>

namespace {
__global__ void r55_b_ell_tiles_kernel(const int8_t* __restrict__ planes_k_major,
                                       const int* __restrict__ coefficient_indices,
                                       const int* __restrict__ tile_mu, const int* __restrict__ tile_kb,
                                       int8_t* __restrict__ b_ell, int64_t tiles, int64_t njp, int64_t kp,
                                       int64_t b_nu) {
  constexpr int64_t k4_per_tile = 64 / 4;
  const int64_t total = tiles * 5 * njp * k4_per_tile;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
       index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t k4 = index % k4_per_tile;
    int64_t rest = index / k4_per_tile;
    const int64_t j = rest % njp;
    rest /= njp;
    const int64_t digit = rest % 5;
    const int64_t t = rest / 5;
    const int64_t mu = tile_mu[t];
    const int64_t k = static_cast<int64_t>(tile_kb[t]) * 64 + k4 * 4;
    const int4 columns = *reinterpret_cast<const int4*>(coefficient_indices + mu * kp + k);
    const int8_t* row = planes_k_major + (digit * njp + j) * b_nu;
    uchar4 out;
    out.x = columns.x <= 0 ? 0 : static_cast<unsigned char>(row[columns.x - 1]);
    out.y = columns.y <= 0 ? 0 : static_cast<unsigned char>(row[columns.y - 1]);
    out.z = columns.z <= 0 ? 0 : static_cast<unsigned char>(row[columns.z - 1]);
    out.w = columns.w <= 0 ? 0 : static_cast<unsigned char>(row[columns.w - 1]);
    reinterpret_cast<uchar4*>(b_ell + ((t * 5 + digit) * njp + j) * 64)[k4] = out;
  }
}
}  // namespace

extern "C" __attribute__((visibility("default")))
int int8dfk_r55_b_ell_tiles_gather(uint64_t stream_value, const int8_t* planes_k_major,
                                   const int* coefficient_indices, const int* tile_mu, const int* tile_kb,
                                   int8_t* b_ell, int64_t tiles, int64_t njp, int64_t kp, int64_t b_nu,
                                   int64_t nao) {
  if (!planes_k_major || !coefficient_indices || !tile_mu || !tile_kb || !b_ell || tiles <= 0 || njp <= 0 ||
      kp <= 0 || (kp % 64) != 0 || b_nu < nao) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
  constexpr int threads = 256;
  const int64_t total = tiles * 5 * njp * 16;
  int64_t blocks = (total + threads - 1) / threads;
  if (blocks > 65535) blocks = 65535;   // grid-stride loop, same cap as the old gather (pb_grid_blocks)
  r55_b_ell_tiles_kernel<<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
      planes_k_major, coefficient_indices, tile_mu, tile_kb, b_ell, tiles, njp, kp, b_nu);
  return static_cast<int>(cudaPeekAtLastError());
}


namespace {
__global__ void r55_max_inplace_kernel(double* __restrict__ target, const double* __restrict__ source, int64_t count) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    target[i] = fmax(target[i], source[i]);
  }
}
}  // namespace

extern "C" __attribute__((visibility("default")))
int int8dfk_r55_max_inplace(uint64_t stream_value, double* target, const double* source, int64_t count) {
  if (!target || !source || count <= 0) return static_cast<int>(cudaErrorInvalidValue);
  int64_t blocks = (count + 255) / 256;
  if (blocks > 65535) blocks = 65535;
  r55_max_inplace_kernel<<<static_cast<unsigned>(blocks), 256, 0, reinterpret_cast<cudaStream_t>(stream_value)>>>(
      target, source, count);
  return static_cast<int>(cudaPeekAtLastError());
}


// Same output as gather_digit_scale_block_kernel (sm100_p2.cu) on a plane whose rows are all c_l:
//   block[mu * pad128(l_block) + l] = (l < l_block && l_begin + l < naux) ? c_l[l_begin + l] : 0.
namespace {
__global__ void r55_fill_block_scales_kernel(const double* __restrict__ cl, double* __restrict__ block, int64_t naux,
                                             int64_t nao, int64_t l_begin, int64_t l_block) {
  const int64_t stride = (l_block + 127) / 128 * 128;
  const int64_t total = nao * stride;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
       index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t mu = index / stride;
    const int64_t l = index - mu * stride;
    const int64_t source = l_begin + l;
    block[index] = (l < l_block && source < naux) ? cl[source] : 0.0;
  }
}
}  // namespace

extern "C" __attribute__((visibility("default")))
int int8dfk_r55_fill_block_scales(uint64_t stream_value, const double* cl_padded, double* block_scales_mu_p,
                                  int64_t naux, int64_t nao, int l_begin, int l_block) {
  if (!cl_padded || !block_scales_mu_p || naux <= 0 || nao <= 0 || l_begin < 0 || l_block <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int64_t total = nao * ((static_cast<int64_t>(l_block) + 127) / 128 * 128);
  int64_t blocks = (total + 255) / 256;
  if (blocks > 65535) blocks = 65535;
  r55_fill_block_scales_kernel<<<static_cast<unsigned>(blocks), 256, 0, reinterpret_cast<cudaStream_t>(stream_value)>>>(
      cl_padded, block_scales_mu_p, naux, nao, l_begin, l_block);
  return static_cast<int>(cudaPeekAtLastError());
}
