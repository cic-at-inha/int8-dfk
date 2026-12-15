#include <cuda_runtime_api.h>
#include <stdint.h>

#include "int8dfk_kernel_shape.hpp"
#include "int8dfk_radix.hpp"

#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <math.h>

namespace {

constexpr int kStoredDigits = 5;
constexpr int kMaxDigitCount = 7;

__device__ __forceinline__ double base256_msb_scale5(double maximum) {
    // Keep the legacy scale graph (Q first, then the exact binary exponent)
    // while spelling out the production five-digit path for nvcc.
    double sum = 1.0;
    sum = sum * 256.0 + 1.0;
    sum = sum * 256.0 + 1.0;
    sum = sum * 256.0 + 1.0;
    sum = sum * 256.0 + 1.0;
    return ldexp(fmax(maximum, 1e-300) / (127.0 * sum), 32);
}

__device__ __forceinline__ double base256_msb_scale(double maximum, int count) {
    if (count < 1 || count > kMaxDigitCount) asm volatile("trap;");
    if (count == kStoredDigits) return base256_msb_scale5(maximum);
    double sum = 0.0;
    for (int t = 0; t < count; ++t) sum = sum * 256.0 + 1.0;
    // Keep the operation order identical to radix.py and the host helper:
    // divide by the exactly representable integer Q_k first, then apply the
    // power-of-two exponent.  Reassociation changes some scales by one ULP
    // and breaks the byte-for-byte cross-runtime contract.
    const double protected_maximum = fmax(maximum, 1e-300);
    double unit = protected_maximum / (127.0 * sum);
    long long isum = 0;
    for (int t = 0; t < count; ++t) isum = isum * 256LL + 1LL;
    const long long limit = 127LL * isum;
    const double infinity = __longlong_as_double(0x7ff0000000000000LL);
    for (int attempt = 0; attempt < 16; ++attempt) {
        if (llrint(protected_maximum / unit) <= limit) {
            return ldexp(unit, 8 * (count - 1));
        }
        unit = nextafter(unit, infinity);
    }
    asm volatile("trap;");
    return ldexp(unit, 8 * (count - 1));
}

#ifndef R39_POW2_SCALES
#define R39_POW2_SCALES 1
#endif
__device__ __forceinline__ double r39_pow2_ceil(double x) {
#if R39_POW2_SCALES
    if (!(x > 0.0) || isinf(x)) return x;
    int e = 0;
    const double m = frexp(x, &e);  // x = m * 2^e, m in [0.5, 1)
    return ldexp(1.0, m == 0.5 ? e - 1 : e);
#else
    return x;
#endif
}

__device__ __forceinline__ bool base256_digits5(
        double value, double scale0, int8_t* out) {
    const double unit = ldexp(scale0, -32);
    long long q = llrint(value / unit);  // CUDA llrint is IEEE nearest-even.
    constexpr long long sum = 4311810305LL;  // 1 + 256 + ... + 256^4
    const long long limit = 127LL * sum;
    if (q < -limit || q > limit) return false;

    int low = static_cast<int>(q & 255LL);
    int digit = low >= 128 ? low - 256 : low;
    out[4] = static_cast<int8_t>(digit);
    q = int8dfk::radix::exact_base256_quotient(q - digit);
    low = static_cast<int>(q & 255LL);
    digit = low >= 128 ? low - 256 : low;
    out[3] = static_cast<int8_t>(digit);
    q = int8dfk::radix::exact_base256_quotient(q - digit);
    low = static_cast<int>(q & 255LL);
    digit = low >= 128 ? low - 256 : low;
    out[2] = static_cast<int8_t>(digit);
    q = int8dfk::radix::exact_base256_quotient(q - digit);
    low = static_cast<int>(q & 255LL);
    digit = low >= 128 ? low - 256 : low;
    out[1] = static_cast<int8_t>(digit);
    q = int8dfk::radix::exact_base256_quotient(q - digit);
    low = static_cast<int>(q & 255LL);
    digit = low >= 128 ? low - 256 : low;
    out[0] = static_cast<int8_t>(digit);
    q = int8dfk::radix::exact_base256_quotient(q - digit);
    return q == 0 && out[0] != -128;
}

__device__ __forceinline__ bool base256_digits(
        double value, double scale0, int count, int8_t* out) {
    if (count < 1 || count > kMaxDigitCount) return false;
    if (count == kStoredDigits) return base256_digits5(value, scale0, out);
    const double unit = ldexp(scale0, -8 * (count - 1));
    long long q = llrint(value / unit);  // CUDA llrint is IEEE nearest-even.
    long long sum = 0;
    for (int t = 0; t < count; ++t) sum = sum * 256LL + 1LL;
    const long long limit = 127LL * sum;
    if (q < -limit || q > limit) return false;
    for (int t = count - 1; t >= 0; --t) {
        const int low = static_cast<int>(q & 255LL);
        const int digit = low >= 128 ? low - 256 : low;
        out[t] = static_cast<int8_t>(digit);
        q = int8dfk::radix::exact_base256_quotient(q - digit);
    }
    return q == 0 && out[0] != -128;
}

// Five stored BASE-256 bytes are exact as a four-byte int32 prefix plus one
// binary-scaled tail.  All terms are powers of two; no rounded reciprocal is
// allowed here because this helper is shared by setup/fallback consumers.
__device__ __forceinline__ double base256_decode_five_msb(
        int8_t d0, int8_t d1, int8_t d2, int8_t d3, int8_t d4) {
    const int32_t prefix = (((static_cast<int32_t>(d0) * 256 + d1) * 256 + d2)
                            * 256 + d3);
    return ldexp(static_cast<double>(prefix), -24) +
           ldexp(static_cast<double>(d4), -32);
}

__device__ __forceinline__ double base256_decode_msb_at(
        const int8_t* digits, int64_t plane_stride, int64_t index,
        int digit_count) {
    if (digit_count == 5) {
        return base256_decode_five_msb(
            digits[index], digits[plane_stride + index],
            digits[2 * plane_stride + index],
            digits[3 * plane_stride + index],
            digits[4 * plane_stride + index]);
    }
    if (digit_count < 5 || digit_count > kMaxDigitCount) asm volatile("trap;");
    const int32_t prefix =
        (((static_cast<int32_t>(digits[index]) * 256 +
           digits[plane_stride + index]) * 256 +
          digits[2 * plane_stride + index]) * 256 +
         digits[3 * plane_stride + index]);
    int32_t tail = 0;
    for (int plane = 4; plane < digit_count; ++plane) {
        tail = tail * 256 + digits[static_cast<int64_t>(plane) *
                                   plane_stride + index];
    }
    return ldexp(static_cast<double>(prefix), -24) +
           ldexp(static_cast<double>(tail), -8 * (digit_count - 1));
}

// G1 codes are stored in reverse plane order (d4 MSB ... d0 LSB).  Its
// integer value is still exact, but the five-byte value no longer fits the
// int32 prefix alone; keep the final multiply/add in FP64 as specified.
__device__ __forceinline__ double base256_decode_five_reverse_integer(
        int8_t d4, int8_t d3, int8_t d2, int8_t d1, int8_t d0) {
    const int32_t prefix = (((static_cast<int32_t>(d4) * 256 + d3) * 256 + d2)
                            * 256 + d1);
    return static_cast<double>(prefix) * 256.0 + static_cast<double>(d0);
}

__device__ __forceinline__ void base256_require(bool ok) {
    if (!ok) asm volatile("trap;"); // explicit fault; never silently saturate.
}

// ⭐⭐ Auxiliary row strides are derived from `naux` so the host and kernels can
// never disagree.  Both digit and scale rows retain only the one mandatory
// 128-row tail needed by the fused G1/J address contract.
//
//   digit_row_stride  — the TRIDIR gather issues 16-byte `cp.async` loads at
//                       `tri + pair * stride + l`.  Aligning only to that vector
//                       width leaves successive pair rows at rotating
//                       128-byte sector offsets.  align128(naux) is sufficient
//                       for every pair row without retaining a full common
//                       L-block for the final ragged frame.
//   scale_row_stride  — the mu-major G1 row index is `ig = mu * stride + l` and
//                       the kernel derives its per-mu row-block count as
//                       `(n_i_pad / 128) / nao`, so the scale row period must be
//                       the 128-padded extent.
//
// The triangle itself is only *read* up to `naux` (the gather clamps its last
// l-tile with `nv`), so the padding bytes carry no data in either layout.
__host__ __device__ __forceinline__ int64_t digit_row_stride(int64_t naux) {
    return int8dfk::native::compact_lblock_rows_unchecked(naux);
}

__host__ __device__ __forceinline__ int64_t scale_row_stride(int64_t naux) {
    return int8dfk::native::align_kernel_width_unchecked(naux, 128);
}

__device__ __forceinline__ double digit_scale_at(
        const double* __restrict__ scales, int p, int mu, int naux, int nao,
        int scale_block, int64_t scale_stride_override = 0) {
    if (scale_block > 0) {
        return scales[int8dfk::native::blocked_lblock_scale_index_unchecked(
            p, mu, naux, nao, scale_block)];
    }
    const int64_t stride = scale_stride_override > 0
        ? scale_stride_override : scale_row_stride(naux);
    return scales[static_cast<int64_t>(mu) * stride + p];
}

__global__ void prepack_b_kernel(const double* __restrict__ b,
                                 double* __restrict__ b_mu_p_r,
                                 int64_t naux, int64_t nao) {
    const int64_t total = naux * nao * nao;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t p = index / (nao * nao);
        const int64_t mr = index - p * nao * nao;
        const int64_t mu = mr / nao;
        const int64_t r = mr - mu * nao;
        b_mu_p_r[(mu * naux + p) * nao + r] = b[index];
    }
}

// Lossless resident format for large dense transition tensors.  DF factors are
// symmetric in their AO indices, so one triangle contains every value needed by
// J/K.  Setup packs [P,mu,nu] and each JK call expands directly to the
// [mu,P,nu] GEMM layout; neither operation changes floating-point bits.
__global__ void pack_b_triangle_kernel(const double* __restrict__ b,
                                       double* __restrict__ b_triangle,
                                       int64_t naux, int64_t nao) {
    const int64_t nu = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t mu = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (mu >= nao || nu > mu) return;
    const int64_t pair = mu * (mu + 1) / 2 + nu;
    for (int64_t p = blockIdx.z; p < naux; p += gridDim.z) {
        b_triangle[pair * naux + p] = b[(p * nao + mu) * nao + nu];
    }
}

__global__ void expand_b_triangle_kernel(const double* __restrict__ b_triangle,
                                         double* __restrict__ b_mu_p_r,
                                         int64_t naux, int64_t nao) {
    const int64_t nu = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t mu = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (mu >= nao || nu >= nao) return;
    const int64_t hi = mu >= nu ? mu : nu;
    const int64_t lo = mu >= nu ? nu : mu;
    const int64_t pair = hi * (hi + 1) / 2 + lo;
    for (int64_t p = blockIdx.z; p < naux; p += gridDim.z) {
        b_mu_p_r[(mu * naux + p) * nao + nu] =
            b_triangle[pair * naux + p];
    }
}

// The resident tier uses canonical BASE-256 signed-byte digits.  A row is one
// [P,mu,:] slice; its scale is deterministic because max is order independent
// and digit generation is an element-local recurrence.
//

// and legacy's J kernels are structurally capped at five
// (`signed char b[5][4]`, `if (K_DIG > 4)` in int8_scf/jengine.py), so the
// extra plane cost 20 percent of the triangle in storage, PCIe and disk while
// changing only native's J -- away from legacy.  `RunParams.kdig` is 5 and had
// no way to reach here at all: it is not an env knob, and `int8_scf/native.py`
// rejects any key outside `knobs.SCHEMA`.
__global__ void b_digit_scale_kernel(const double* __restrict__ b,
                                     double* __restrict__ scales,
                                     int64_t naux, int64_t nao,
                                     int digit_count) {
    constexpr int kWarps = 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t p = blockIdx.x;
    const int64_t mu = static_cast<int64_t>(blockIdx.y) * kWarps + warp;
    if (p >= naux || mu >= nao) return;
    const double* row = b + (p * nao + mu) * nao;
    double maximum = 0.0;
    for (int64_t nu = lane; nu < nao; nu += 32) {
        maximum = fmax(maximum, fabs(row[nu]));
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        maximum = fmax(maximum,
                       __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    if (lane == 0) {
        scales[p * nao + mu] = r39_pow2_ceil(base256_msb_scale(maximum, digit_count));
    }
}

// One symmetric triangle can represent both AO orientations only when both
// rows use the same scale.  The AOT TRIDIR path therefore uses one scale per
// auxiliary matrix (repeated across mu); five BASE-256 planes retain the native
// storage accuracy while the first five are consumed directly by fused64 G1.
__global__ void b_digit_symmetric_scale_kernel(
        const double* __restrict__ b, double* __restrict__ scales,
        int64_t naux, int64_t nao, int digit_count) {
    const int64_t p = static_cast<int64_t>(blockIdx.x);
    if (p >= naux) return;
    double maximum = 0.0;
    const int64_t matrix_elements = nao * nao;
    const double* matrix = b + p * matrix_elements;
    for (int64_t index = threadIdx.x; index < matrix_elements;
         index += blockDim.x) {
        maximum = fmax(maximum, fabs(matrix[index]));
    }
    for (int offset = 16; offset; offset >>= 1) {
        maximum = fmax(maximum,
                       __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    __shared__ double warp_maximum[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_maximum[warp] = maximum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double matrix_maximum = 0.0;
        for (int index = 0; index < 8; ++index) {
            matrix_maximum = fmax(matrix_maximum, warp_maximum[index]);
        }
        warp_maximum[0] = r39_pow2_ceil(base256_msb_scale(matrix_maximum, digit_count));
    }
    __syncthreads();
    const double scale = warp_maximum[0];
    for (int64_t mu = threadIdx.x; mu < nao; mu += blockDim.x) {
        scales[p * nao + mu] = scale;
    }
}

// Runtime-extent full-row splitter used by the INT8 G1 path.  Keep the
// reduction and element recurrence in lockstep with the former
// int8_scf.gemm1 `_DSPLIT_SRC`: the setup artifact is a byte-level contract,
// not merely an approximately equivalent quantization.  Strides are in
// elements so padded/chunked native storage does not require a shape-specific
// kernel instantiation.
__global__ void digit_split_rows_kernel(
        const double* __restrict__ input,
        int8_t* __restrict__ digits,
        double* __restrict__ scales,
        int64_t n_rows, int64_t width, int64_t padded_width,
        int64_t input_row_stride, int64_t digit_row_stride,
        int64_t digit_plane_stride, int digit_count,

        // to the caller: `get_jk` undoes it unconditionally on the boundary
        // (K = W K~ W), so digits that encode A rather than A/(w_mu w_nu) come
        // back over-corrected.  Measured cost of omitting it: K off by 8.4%.
        const double* __restrict__ symw, int64_t row_period) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_rows) return;
    const double* source = input + row * input_row_stride;
    const double row_weight = symw ? symw[row % row_period] : 1.0;
    double maximum = 0.0;
    for (int64_t column = threadIdx.x; column < width;
         column += blockDim.x) {
        const double value = symw
            ? source[column] / (row_weight * symw[column])
            : source[column];
        maximum = fmax(maximum, fabs(value));
    }
    for (int offset = 16; offset; offset >>= 1) {
        maximum = fmax(maximum,
                       __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    __shared__ double warp_maximum[33];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_maximum[warp] = maximum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double row_maximum = 0.0;
        const int warp_count = (blockDim.x + 31) >> 5;
        for (int index = 0; index < warp_count; ++index) {
            row_maximum = fmax(row_maximum, warp_maximum[index]);
        }
        const double scale = r39_pow2_ceil(base256_msb_scale(row_maximum, digit_count));
        warp_maximum[32] = scale;
        scales[row] = scale;
    }
    __syncthreads();
    const double scale = warp_maximum[32];
    for (int64_t column = threadIdx.x; column < padded_width;
         column += blockDim.x) {
        if (column >= width) {
            for (int digit = 0; digit < digit_count; ++digit) {
                digits[static_cast<int64_t>(digit) * digit_plane_stride +
                       row * digit_row_stride + column] = 0;
            }
            continue;
        }
        const double element = symw
            ? source[column] / (row_weight * symw[column])
            : source[column];
        int8_t encoded[kMaxDigitCount];
        base256_require(base256_digits(element, scale, digit_count, encoded));
        for (int digit = 0; digit < digit_count; ++digit)
            digits[static_cast<int64_t>(digit) * digit_plane_stride +
                   row * digit_row_stride + column] = encoded[digit];
    }
}

__device__ __forceinline__ void atomic_max_nonnegative(double* address,
                                                        double value) {
    auto* bits = reinterpret_cast<unsigned long long*>(address);
    unsigned long long observed = *bits;
    const unsigned long long wanted = __double_as_longlong(value);
    while (observed < wanted) {
        const unsigned long long previous = atomicCAS(bits, observed, wanted);
        if (previous == observed) break;
        observed = previous;
    }
}

__device__ __forceinline__ double block_sum(double value,
                                             double* warp_values) {
    for (int offset = 16; offset; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_values[warp] = value;
    __syncthreads();
    double total = 0.0;
    if (warp == 0) {
        const int warp_count = (blockDim.x + 31) >> 5;
        total = lane < warp_count ? warp_values[lane] : 0.0;
        for (int offset = 16; offset; offset >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, offset);
        }
    }
    return total;
}

__global__ void g1_row_norm_max_kernel(
        const double* __restrict__ input,
        const double* __restrict__ symw,
        double* __restrict__ rowmax,
        int64_t n_rows, int64_t width, int64_t row_stride,
        int64_t row_period) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_rows) return;
    const double* source = input + row * row_stride;
    double square_sum = 0.0;
    for (int64_t column = threadIdx.x; column < width;
         column += blockDim.x) {
        double value = source[column];
        // The bound has to be on the same tensor the digits encode.
        if (symw) value /= symw[row % row_period] * symw[column];
        square_sum += value * value;
    }
    __shared__ double warp_values[8];
    const double total = block_sum(square_sum, warp_values);
    if (threadIdx.x == 0) {
        atomic_max_nonnegative(rowmax + row % row_period, sqrt(total));
    }
}

// Occupied MO columns arrive as a C-contiguous [nao,stride] matrix.  Reading
// input[ao*stride+occ] here performs the transpose and RHF occupation scaling
// while generating the same canonical full-row digits as digit_split_rows.
__global__ void g1_coefficient_split_kernel(
        const double* __restrict__ coefficient,
        int8_t* __restrict__ digits,
        double* __restrict__ scales,
        double* __restrict__ maximum_norm,
        int nao, int nocc, int coefficient_stride, int njp, int kp,
        double multiplier,
        int transposed, const double* __restrict__ occupations) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= nocc) return;


    if (occupations) multiplier = sqrt(occupations[row]);
    double maximum = 0.0;
    double square_sum = 0.0;
    for (int ao = threadIdx.x; ao < nao; ao += blockDim.x) {
        const double value = multiplier *
            coefficient[static_cast<int64_t>(ao) * coefficient_stride + row];
        maximum = fmax(maximum, fabs(value));
        square_sum += value * value;
    }
    for (int offset = 16; offset; offset >>= 1) {
        maximum = fmax(maximum,
                       __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    __shared__ double warp_maximum[8];
    __shared__ double warp_sum[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_maximum[warp] = maximum;
    const double total = block_sum(square_sum, warp_sum);
    __syncthreads();
    if (threadIdx.x == 0) {
        double row_maximum = 0.0;
        const int warp_count = (blockDim.x + 31) >> 5;
        for (int index = 0; index < warp_count; ++index) {
            row_maximum = fmax(row_maximum, warp_maximum[index]);
        }
        const double scale = r39_pow2_ceil(base256_msb_scale(row_maximum, 5));
        warp_maximum[0] = scale;
        scales[row] = scale;
        atomic_max_nonnegative(maximum_norm, sqrt(total));
    }
    __syncthreads();
    const double scale = warp_maximum[0];
    const int64_t plane_stride = static_cast<int64_t>(njp) * kp;
    for (int column = threadIdx.x; column < kp; column += blockDim.x) {
        if (column >= nao) continue; // whole payload was zeroed by the wrapper
        const double value = multiplier *
            coefficient[static_cast<int64_t>(column) * coefficient_stride + row];
        int8_t encoded[kMaxDigitCount];
        base256_require(base256_digits(value, scale, 5, encoded));
        for (int digit = 0; digit < 5; ++digit) {
            const int64_t payload_index = transposed
                ? static_cast<int64_t>(column) * njp + row
                : static_cast<int64_t>(row) * kp + column;
            digits[static_cast<int64_t>(digit) * plane_stride +
                   payload_index] = encoded[digit];
        }
    }
}

__global__ void g1_output_base_kernel(
        const double* __restrict__ rowmax,
        const double* __restrict__ maximum_norm,
        double* __restrict__ base, int nao, int naop) {
    for (int row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < naop; row += blockDim.x * gridDim.x) {
        base[row] = row < nao
            ? r39_pow2_ceil(fmax(rowmax[row] * maximum_norm[0], 1e-30) /
                  (127.0 * 256.0 * 256.0 * 256.0 * 256.0))
            : 0.0;
    }
}

// `pair_ids` addresses the digit planes, which are compacted with the solve,
// so the id it stores is the compacted rank rather than the packed triangle
// index.  A null `pair_rank` keeps the uncompacted numbering.
__global__ void g1_dense_tridir_maps_kernel(
        int* __restrict__ pair_ids,
        int* __restrict__ coefficient_indices, int nao, int kp,
        const int* __restrict__ pair_rank) {
    const int64_t total = static_cast<int64_t>(nao) * kp;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
             threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int mu = static_cast<int>(index / kp);
        const int nu = static_cast<int>(index - static_cast<int64_t>(mu) * kp);
        if (nu < nao) {
            const int hi = mu > nu ? mu : nu;
            const int lo = mu > nu ? nu : mu;
            const int64_t packed =
                static_cast<int64_t>(hi) * (hi + 1) / 2 + lo;
            const int column = pair_rank ? pair_rank[packed]
                                         : static_cast<int>(packed);
            pair_ids[index] = column < 0 ? 0 : column + 1;
            coefficient_indices[index] = column < 0 ? 0 : nu + 1;
        } else {
            pair_ids[index] = 0;
            coefficient_indices[index] = 0;
        }
    }
}

// Screened variant of the map above: column w of row mu is mu's w-th surviving
// nu instead of nu = w.  Columns past k_eff(mu) are padding and must be zero --
// the kernel reads the pair id and the fused `nu + 1` index and zero-fills the
// SMEM tile when either is 0.  `kc_off` then caps the trip count so most of that
// padding is never visited at all.
__global__ void g1_screened_tridir_maps_kernel(
        const int* __restrict__ row_offsets, const int* __restrict__ columns,
        int* __restrict__ pair_ids, int* __restrict__ coefficient_indices,
        int nao, int kp, const int* __restrict__ pair_rank) {
    const int64_t total = static_cast<int64_t>(nao) * kp;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
             threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int mu = static_cast<int>(index / kp);
        const int w = static_cast<int>(index - static_cast<int64_t>(mu) * kp);
        const int begin = row_offsets[mu];
        const int k_eff = row_offsets[mu + 1] - begin;
        if (w < k_eff) {
            const int nu = columns[begin + w];
            const int hi = mu > nu ? mu : nu;
            const int lo = mu > nu ? nu : mu;
            const int64_t packed =
                static_cast<int64_t>(hi) * (hi + 1) / 2 + lo;
            const int column = pair_rank ? pair_rank[packed]
                                         : static_cast<int>(packed);
            pair_ids[index] = column < 0 ? 0 : column + 1;
            coefficient_indices[index] = column < 0 ? 0 : nu + 1;
        } else {
            pair_ids[index] = 0;
            coefficient_indices[index] = 0;
        }
    }
}

// The mu-major G1 row index is `ig = mu * naux_pad + l`, so the destination
// row period is the 128-padded auxiliary extent rather than `naux`.  Rows with
// `l >= naux` are padding: the epilogue drops them through `CodesOut.nao_real`
// and the gather zero-fills their digits, but the scale still participates in
// address arithmetic, so it must be written rather than left uninitialised.
__global__ void transpose_digit_scales_kernel(
        const double* __restrict__ scales_p_mu,
        double* __restrict__ scales_mu_p, int64_t naux, int64_t nao,
        int l_block) {
    const int64_t total = naux * nao;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
             threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t p = index / nao;
        const int64_t mu = index - p * nao;
        int64_t destination = 0;
        if (l_block > 0) {
            destination =
                int8dfk::native::blocked_lblock_scale_index_unchecked(
                static_cast<int>(p), static_cast<int>(mu),
                static_cast<int>(naux), static_cast<int>(nao), l_block);
        } else {
            destination = mu * scale_row_stride(naux) + p;
        }
        scales_mu_p[destination] = scales_p_mu[index];
    }
}

__global__ void untranspose_digit_scales_kernel(
        const double* __restrict__ scales_mu_p,
        double* __restrict__ scales_p_mu, int64_t naux, int64_t nao,
        int l_block) {
    const int64_t naux_pad = scale_row_stride(naux);
    const int64_t total = naux * nao;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
             threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t p = index / nao;
        const int64_t mu = index - p * nao;
        const int64_t source = l_block > 0
            ? int8dfk::native::blocked_lblock_scale_index_unchecked(
                  static_cast<int>(p), static_cast<int>(mu),
                  static_cast<int>(naux), static_cast<int>(nao), l_block)
            : mu * naux_pad + p;
        scales_p_mu[index] = scales_mu_p[source];
    }
}

// Legacy G1_LBLK presents every G1 launch with a standalone [mu,L] scale
// plane.  Streamed native tiers transiently keep [mu,pad128(naux)], so gather
// one block into the launch-local row period and zero its padded tail.  The
// resident tier is already block-major and bypasses this kernel entirely.
__global__ void gather_digit_scale_block_kernel(
        const double* __restrict__ scales_mu_p,
        double* __restrict__ block_scales_mu_p,
        int64_t naux, int64_t nao, int l_begin, int l_block) {
    const int64_t source_stride = scale_row_stride(naux);
    const int64_t block_stride = scale_row_stride(l_block);
    const int64_t total = nao * block_stride;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
             threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t mu = index / block_stride;
        const int64_t l = index - mu * block_stride;
        const int64_t source_l = static_cast<int64_t>(l_begin) + l;
        block_scales_mu_p[index] =
            (l < l_block && source_l < naux)
                ? scales_mu_p[mu * source_stride + source_l] : 0.0;
    }
}

__device__ __forceinline__ void triangle_pair_coordinates(
        int64_t pair, int64_t nao, int64_t* mu, int64_t* nu) {
    int64_t lo = 0;
    int64_t hi = nao;
    while (lo + 1 < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (mid * (mid + 1) / 2 <= pair) lo = mid;
        else hi = mid;
    }
    *mu = lo;
    *nu = pair - lo * (lo + 1) / 2;
}

// The TRIDIR gather issues 16-byte `cp.async` loads at
// `tri + (pair) * naux_stride + l`.  Successive pair rows also need a stable
// 128-byte sector offset, so the shared shape contract stores exactly
// `align128(naux)` rows and zeroes that one mandatory tail.
// `triangle_elements` is the *padded* plane stride throughout this file.
__global__ void quantize_b_digits_kernel(
        const double* __restrict__ b, const double* __restrict__ scales,
        const double* __restrict__ symw,
        int8_t* __restrict__ digits, int64_t naux, int64_t nao,
        int64_t triangle_elements, int digit_count) {
    const int64_t stride = digit_row_stride(naux);
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < triangle_elements;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t pair = index / stride;
        const int64_t p = index - pair * stride;
        if (p >= naux) {                       // stride padding: contributes 0
            for (int digit = 0; digit < digit_count; ++digit) {
                digits[static_cast<int64_t>(digit) * triangle_elements +
                       index] = 0;
            }
            continue;
        }
        int64_t mu = 0;
        int64_t nu = 0;
        triangle_pair_coordinates(pair, nao, &mu, &nu);
        const double scale = scales[p * nao + mu];
        const double x = symw
            ? b[(p * nao + mu) * nao + nu] / (symw[mu] * symw[nu])
            : b[(p * nao + mu) * nao + nu];
        int8_t encoded[kMaxDigitCount];
        base256_require(base256_digits(x, scale, digit_count, encoded));
        for (int digit = 0; digit < digit_count; ++digit)
            digits[static_cast<int64_t>(digit) * triangle_elements + index] = encoded[digit];
    }
}

__global__ void expand_b_digits_kernel(
        const int8_t* __restrict__ digits,
        const double* __restrict__ scales,
        double* __restrict__ b_mu_p_r,
        int64_t naux, int64_t nao, int64_t triangle_elements,
        int digit_count) {
    const int64_t stride = digit_row_stride(naux);
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < triangle_elements;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t pair = index / stride;
        const int64_t p = index - pair * stride;
        if (p >= naux) continue;               // stride padding carries no data
        int64_t mu = 0;
        int64_t nu = 0;
        triangle_pair_coordinates(pair, nao, &mu, &nu);
        const double value = base256_decode_msb_at(
            digits, triangle_elements, index, digit_count) *
            scales[p * nao + mu];
        b_mu_p_r[(mu * naux + p) * nao + nu] = value;
        if (mu != nu) {
            b_mu_p_r[(nu * naux + p) * nao + mu] = value;
        }
    }
}

constexpr int kDigitJNuPerWarp = 8;
constexpr int kDigitJNuPerBlock = 8 * kDigitJNuPerWarp;

// ---- J, transcribed from the legacy production recurrence -----------------
//
// `int8_scf/jengine.py` reconstructs a stored element with an **int32 BASE-256
// Horner** over the first four planes plus one FP64 term for the fifth
// (`_J2_DENSE_SRC:354-370`, `j2_tri:511-523`).  The split is at four because
// canonical prefix bound is 127*256^3 + 128*(256^2+256+1) < 2^31. Per element
// that is two int->double converts and three FP64 operations.
//
// This port previously reconstructed per plane in FP64 -- six converts and six
// FP64 operations, six planes deep -- and did it twice, once for gamma and once
// for the output.  Measured against legacy that was 7.5..8.2x, and the give-away
// was that native's effective bandwidth sat near 0.9 TB/s at *every* size while
// legacy climbed to 3.0 TB/s: an arithmetic bound, not a traffic one.  Tuning
// the sweep could not have fixed it; only the recurrence could.
//
// Legacy's J kernels are also structurally capped at five planes
// (`signed char b[5][4]`, `if (K_DIG > 4)`), so a sixth stored plane has no
// legacy consumer and would move J and nothing else.  Read exactly five.
constexpr int kJHornerPlanes = 4;
constexpr int kJPlanes = kStoredDigits;
// BASE-256 powers are exact binary scales, so the int32 prefix and the FP64
// fifth-byte tail have no cross-backend constant-folding ambiguity.
constexpr double kJHornerHigh = 1.0 / (256.0 * 256.0 * 256.0);
constexpr double kJHornerLow = 1.0 / (256.0 * 256.0 * 256.0 * 256.0);

// Four consecutive auxiliary indices of one AO pair.  The triangle is stored
// pair-major with `p` contiguous (`index = pair * digit_row_stride + p`), so a
// warp issuing `char4` loads covers 128 contiguous bytes per plane -- the same
// access legacy's pair-major `j2_tri` gets from its `char4` lane loads.  The
// row stride is a multiple of 16 and the quad offset a multiple of 4, so the
// vector loads are always aligned.
__device__ __forceinline__ void j_pair_quad(
        const int8_t* __restrict__ base, int64_t plane_elements,
        int byte_offset, double out[4]) {
    // The recurrence below is hand-unrolled; these tie it to the constants.
    static_assert(kJHornerPlanes == 4,
                  "j_pair_quad unrolls exactly four int32 Horner planes");
    static_assert(kJPlanes == kJHornerPlanes + 1,
                  "j_pair_quad reads exactly one FP64 tail plane");
    const char4 d0 = *reinterpret_cast<const char4*>(base + byte_offset);
    const char4 d1 = *reinterpret_cast<const char4*>(
        base + plane_elements + byte_offset);
    const char4 d2 = *reinterpret_cast<const char4*>(
        base + 2 * plane_elements + byte_offset);
    const char4 d3 = *reinterpret_cast<const char4*>(
        base + 3 * plane_elements + byte_offset);
    const char4 d4 = *reinterpret_cast<const char4*>(
        base + 4 * plane_elements + byte_offset);
    int q = d0.x;
    q = q * 256 + d1.x;
    q = q * 256 + d2.x;
    q = q * 256 + d3.x;
    out[0] = static_cast<double>(q) * kJHornerHigh +
        static_cast<double>(d4.x) * kJHornerLow;
    q = d0.y;
    q = q * 256 + d1.y;
    q = q * 256 + d2.y;
    q = q * 256 + d3.y;
    out[1] = static_cast<double>(q) * kJHornerHigh +
        static_cast<double>(d4.y) * kJHornerLow;
    q = d0.z;
    q = q * 256 + d1.z;
    q = q * 256 + d2.z;
    q = q * 256 + d3.z;
    out[2] = static_cast<double>(q) * kJHornerHigh +
        static_cast<double>(d4.z) * kJHornerLow;
    q = d0.w;
    q = q * 256 + d1.w;
    q = q * 256 + d2.w;
    q = q * 256 + d3.w;
    out[3] = static_cast<double>(q) * kJHornerHigh +
        static_cast<double>(d4.w) * kJHornerLow;
}

// One nu tile of the symmetrised density row, staged once per block so the
// `dm[nu][mu]` half is not re-read column-wise by every warp.
constexpr int kJGammaNuTile = 512;

__global__ void digit_j_gamma_partial_kernel(
        const int8_t* __restrict__ digits,
        const double* __restrict__ scales,
        const double* __restrict__ dm,
        double* __restrict__ partial,
        int naux, int nao, int nspin, int scale_block,
        int64_t plane_elements,
        const int* __restrict__ pair_rank) {
    extern __shared__ double density_tile[];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const int mu = static_cast<int>(blockIdx.y);
    const int spin = static_cast<int>(blockIdx.z);
    if (mu >= nao || spin >= nspin) return;
    const double* dm_spin = dm + static_cast<int64_t>(spin) * nao * nao;
    const int64_t stride = digit_row_stride(naux);
    const int64_t pair_base = static_cast<int64_t>(mu) * (mu + 1) / 2;
    const int quads = (naux + 3) / 4;
    const int quad = (static_cast<int>(blockIdx.x) * warps + warp) * 32 + lane;
    const bool active = quad < quads;
    const int byte_offset = quad * 4;
    double acc[4] = {0.0, 0.0, 0.0, 0.0};
    for (int tile = 0; tile <= mu; tile += kJGammaNuTile) {
        const int count = min(kJGammaNuTile, mu + 1 - tile);
        for (int i = static_cast<int>(threadIdx.x); i < count;
             i += static_cast<int>(blockDim.x)) {
            const int nu = tile + i;
            density_tile[i] = nu == mu
                ? dm_spin[static_cast<int64_t>(mu) * nao + nu]
                : dm_spin[static_cast<int64_t>(mu) * nao + nu] +
                  dm_spin[static_cast<int64_t>(nu) * nao + mu];
        }
        __syncthreads();
        if (active) {
            for (int i = 0; i < count; ++i) {
                // A screened pair has no digit column at all now that the
                // planes are compacted; its value is exactly zero, so skipping
                // it is the same accumulator and one less trip.
                const int64_t packed = pair_base + tile + i;
                const int64_t column = pair_rank ? pair_rank[packed] : packed;
                if (column < 0) continue;
                const int8_t* base = digits + column * stride;
                double value[4];
                j_pair_quad(base, plane_elements, byte_offset, value);
                const double density = density_tile[i];
                acc[0] += value[0] * density;
                acc[1] += value[1] * density;
                acc[2] += value[2] * density;
                acc[3] += value[3] * density;
            }
        }
        __syncthreads();
    }
    if (!active) return;
    // The scale is a per-element factor of the sum, so it comes out of the nu
    // loop.  Resident AOT data is already [L-block,mu,L]; streamed data keeps
    // the older [mu,pad(P)] layout.
    double* out = partial + (static_cast<int64_t>(spin) * nao + mu) * naux;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = byte_offset + j;
        if (p < naux) {
            out[p] = acc[j] *
                digit_scale_at(scales, p, mu, naux, nao, scale_block);
        }
    }
}

__global__ void digit_j_gamma_reduce_kernel(
        const double* __restrict__ partial,
        double* __restrict__ gamma,
        int naux, int nao, int nspin) {
    const int p = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int spin = static_cast<int>(blockIdx.y);
    if (p >= naux || spin >= nspin) return;
    double sum = 0.0;
    for (int mu = 0; mu < nao; ++mu) {
        sum += partial[
            (static_cast<int64_t>(spin) * nao + mu) * naux + p];
    }
    gamma[static_cast<int64_t>(spin) * naux + p] = sum;
}

__global__ void digit_j_output_kernel(
        const int8_t* __restrict__ digits,
        const double* __restrict__ scales,
        const double* __restrict__ gamma,
        double* __restrict__ vj,
        int naux, int nao, int nspin, int l_block, int scale_block,
        int64_t plane_elements,
        const int* __restrict__ pair_rank,


        int64_t row_stride_override, int64_t scale_stride_override,
        int accumulate) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int mu = static_cast<int>(blockIdx.x);
    const int nu0 = static_cast<int>(blockIdx.y) * kDigitJNuPerBlock +
        warp * kDigitJNuPerWarp;
    const int spin = static_cast<int>(blockIdx.z);
    if (mu >= nao || nu0 > mu || spin >= nspin) return;
    const double* gamma_spin = gamma + static_cast<int64_t>(spin) * naux;
    const int64_t stride = row_stride_override > 0
        ? row_stride_override : digit_row_stride(naux);
    const int64_t pair_base = static_cast<int64_t>(mu) * (mu + 1) / 2;
    // Legacy J2 launches once per G1 auxiliary block.  A warp sums that block
    // in lane-strided char4 order, reduces the lanes, and atomic-adds the block
    // result into J before the next launch.  Summing the whole auxiliary axis
    // in one native launch is algebraically equivalent but changes FP64
    // association by ~1e-14; DIIS can amplify that harmless last-bit change
    // into a several-e-9 converged-energy spread.  Preserve the exact block,
    // lane, and addition order here while retaining one native launch.
    double totals[kDigitJNuPerWarp] = {};
    for (int block_begin = 0; block_begin < naux; block_begin += l_block) {
        const int block_end = min(naux, block_begin + l_block);
        double block_sums[kDigitJNuPerWarp] = {};
        for (int byte_offset = block_begin + lane * 4;
             byte_offset < block_end; byte_offset += 128) {
            double weight[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = byte_offset + j;
                weight[j] = p < block_end
                    ? digit_scale_at(scales, p, mu, naux, nao, scale_block,
                                     scale_stride_override) * gamma_spin[p]
                    : 0.0;
            }
#pragma unroll
            for (int q = 0; q < kDigitJNuPerWarp; ++q) {
                const int nu = nu0 + q;
                if (nu > mu) continue;
                const int64_t column =
                    pair_rank ? pair_rank[pair_base + nu] : pair_base + nu;
                if (column < 0) continue;      // screened pair contributes 0
                double value[4];
                j_pair_quad(digits + column * stride, plane_elements,
                            byte_offset, value);
                // Four separate statements match legacy's inner `j` loop;
                // one source expression lets nvcc reassociate the additions.
                block_sums[q] += value[0] * weight[0];
                block_sums[q] += value[1] * weight[1];
                block_sums[q] += value[2] * weight[2];
                block_sums[q] += value[3] * weight[3];
            }
        }
#pragma unroll
        for (int q = 0; q < kDigitJNuPerWarp; ++q) {
            for (int offset = 16; offset > 0; offset >>= 1) {
                block_sums[q] += __shfl_down_sync(
                    0xffffffffu, block_sums[q], offset);
            }
            if (lane == 0) totals[q] += block_sums[q];
        }
    }
    if (lane == 0) {
        double* vj_spin = vj +
            static_cast<int64_t>(spin) * nao * nao;
#pragma unroll
        for (int q = 0; q < kDigitJNuPerWarp; ++q) {
            const int nu = nu0 + q;
            if (nu <= mu) {
                const int64_t upper = static_cast<int64_t>(mu) * nao + nu;
                const int64_t lower = static_cast<int64_t>(nu) * nao + mu;
                vj_spin[upper] = accumulate ? vj_spin[upper] + totals[q]
                                            : totals[q];
                if (mu != nu) {
                    vj_spin[lower] = accumulate ? vj_spin[lower] + totals[q]
                                                : totals[q];
                }
            }
        }
    }
}

// Lossless ZC32 secondary codec.  The format is intentionally identical to
// int8_scf/zc32.py so transition artifacts can be compared byte-for-byte:
//
//   uint64 raw_nbytes, uint64 encoded_nbytes
//   uint32 masks[ceil(raw_nbytes/1024)]
//   uint32 live_chunk_offsets[ngroup+1]
//   padding to 32 bytes, then live 32-byte chunks
//
// CUB is shipped with CUDA and is used only for the setup-time prefix scan;
// all storage and temporary memory is supplied by the owning C++ context.
constexpr uint64_t kZc32GroupBytes = 1024;
constexpr uint64_t kZc32ChunkBytes = 32;
constexpr uint64_t kZc32HeaderBytes = 16;

__host__ __device__ constexpr uint64_t align_up_u64(uint64_t value,
                                                     uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

__host__ __device__ constexpr uint64_t zc32_group_count(uint64_t nbytes) {
    return (nbytes + kZc32GroupBytes - 1) / kZc32GroupBytes;
}

__host__ __device__ constexpr uint64_t zc32_payload_offset(uint64_t nbytes) {
    const uint64_t groups = zc32_group_count(nbytes);
    return align_up_u64(kZc32HeaderBytes + 4 * groups + 4 * (groups + 1),
                        kZc32ChunkBytes);
}

__global__ void zc32_analyze_kernel(const uint8_t* __restrict__ input,
                                    uint64_t nbytes,
                                    uint32_t* __restrict__ masks,
                                    uint32_t* __restrict__ counts,
                                    int groups) {
    const int group = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (group >= groups) return;
    __shared__ uint32_t warp_masks[8];
    uint32_t local = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int chunk = warp + 8 * q;
        const uint64_t index = static_cast<uint64_t>(group) * 1024 +
            static_cast<uint64_t>(chunk) * 32 + lane;
        const uint32_t vote = __ballot_sync(
            0xffffffffu, index < nbytes && input[index] != 0);
        if (lane == 0 && vote) local |= 1u << chunk;
    }
    if (lane == 0) warp_masks[warp] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t mask = 0;
#pragma unroll
        for (int index = 0; index < 8; ++index) mask |= warp_masks[index];
        masks[group] = mask;
        counts[group] = static_cast<uint32_t>(__popc(mask));
    }
}

__global__ void zc32_finish_offsets_kernel(const uint32_t* __restrict__ counts,
                                           uint32_t* __restrict__ offsets,
                                           int groups) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        offsets[groups] = groups == 0 ? 0u :
            offsets[groups - 1] + counts[groups - 1];
    }
}

__global__ void zc32_pack_kernel(const uint8_t* __restrict__ input,
                                 uint64_t nbytes,
                                 const uint32_t* __restrict__ masks,
                                 const uint32_t* __restrict__ offsets,
                                 uint8_t* __restrict__ output,
                                 uint64_t payload_offset,
                                 int groups) {
    const int group = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (group >= groups) return;
    if (group == 0 && threadIdx.x == 0) {
        auto* header = reinterpret_cast<uint64_t*>(output);
        header[0] = nbytes;
        header[1] = payload_offset +
            static_cast<uint64_t>(offsets[groups]) * kZc32ChunkBytes;
    }
    const uint32_t mask = masks[group];
    const uint32_t base = offsets[group];
    uint8_t* payload = output + payload_offset;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int chunk = warp + 8 * q;
        if ((mask >> chunk) & 1u) {
            const uint32_t lower = chunk
                ? mask & ((1u << chunk) - 1u) : 0u;
            const uint32_t rank = static_cast<uint32_t>(__popc(lower));
            const uint64_t input_index = static_cast<uint64_t>(group) * 1024 +
                static_cast<uint64_t>(chunk) * 32 + lane;
            payload[(static_cast<uint64_t>(base) + rank) * 32 + lane] =
                input_index < nbytes ? input[input_index] : 0;
        }
    }
}

__global__ void zc32_empty_header_kernel(uint8_t* output,
                                         uint64_t encoded_nbytes) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        auto* header = reinterpret_cast<uint64_t*>(output);
        header[0] = 0;
        header[1] = encoded_nbytes;
    }
}

__global__ void zc32_decode_v1_kernel(
        const uint32_t* __restrict__ masks,
        const uint32_t* __restrict__ offsets,
        const uint8_t* __restrict__ payload,
        uint8_t* __restrict__ output, uint64_t nbytes, int groups) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = static_cast<int>(blockIdx.x) * 8 + warp;
    if (group >= groups) return;
    const uint32_t mask = masks[group];
    const uint32_t base = offsets[group];
    const uint64_t output_base = static_cast<uint64_t>(group) * 1024;
#pragma unroll
    for (int chunk = 0; chunk < 32; ++chunk) {
        const uint64_t output_index = output_base +
            static_cast<uint64_t>(chunk) * 32 + lane;
        if (output_index >= nbytes) continue;
        uint8_t value = 0;
        if ((mask >> chunk) & 1u) {
            const uint32_t lower = chunk
                ? mask & ((1u << chunk) - 1u) : 0u;
            const uint32_t rank = static_cast<uint32_t>(__popc(lower));
            value = payload[(static_cast<uint64_t>(base) + rank) * 32 + lane];
        }
        output[output_index] = value;
    }
}

__global__ void zc32_decode_v4_kernel(
        const uint32_t* __restrict__ masks,
        const uint32_t* __restrict__ offsets,
        const uint8_t* __restrict__ payload,
        uint8_t* __restrict__ output, uint64_t nbytes, int groups,
        int skip_zero) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = static_cast<int>(blockIdx.x) * 8 + warp;
    if (group >= groups) return;
    const uint32_t mask = masks[group];
    const uint32_t base = offsets[group];
    const uint64_t output_base = static_cast<uint64_t>(group) * 1024;
    const int sub = lane >> 3;
    const int position = (lane & 7) << 2;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int chunk = (q << 2) + sub;
        const bool live = ((mask >> chunk) & 1u) != 0u;
        if (!live && skip_zero) continue;
        const uint64_t output_index = output_base +
            static_cast<uint64_t>(chunk) * 32 + position;
        const uint32_t lower = live && chunk
            ? mask & ((1u << chunk) - 1u) : 0u;
        const uint32_t rank = live
            ? static_cast<uint32_t>(__popc(lower)) : 0u;
        const uint8_t* source = payload +
            (static_cast<uint64_t>(base) + rank) * 32 + position;
        if (output_index + 4 <= nbytes) {
            uchar4 value = make_uchar4(0, 0, 0, 0);
            if (live) value = *reinterpret_cast<const uchar4*>(source);
            *reinterpret_cast<uchar4*>(output + output_index) = value;
        } else if (output_index < nbytes) {
            for (int byte = 0; byte < 4 &&
                    output_index + static_cast<uint64_t>(byte) < nbytes; ++byte) {
                output[output_index + byte] = live ? source[byte] : 0;
            }
        }
    }
}

// Storage-ablation diagnostics stay entirely on device.  FP64 pair-block
// solves arrive as [segment_pair, aux]; scatter them into the same compact
// L-block geometry used by the production digit store.  Earlier blocks have
// the common span, and only the final block can have a smaller aligned span,
// so `block * common_span` is also the compact physical-row prefix.
__global__ void storage_ablation_scatter_fp64_kernel(
        const double* __restrict__ stage,
        const int* __restrict__ slot_rank,
        double* __restrict__ tile,
        int64_t used, int64_t naux, int64_t tile_begin,
        int64_t tile_pairs, int64_t common_span) {
    const int64_t total = used * naux;
    for (int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                              threadIdx.x;
         linear < total;
         linear += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t row = linear / naux;
        const int64_t aux = linear - row * naux;
        const int64_t rank = slot_rank[row];
        const int64_t local_pair = rank - tile_begin;
        if (local_pair < 0 || local_pair >= tile_pairs) continue;
        const int64_t lblock = aux / common_span;
        const int64_t l_begin = lblock * common_span;
        const int64_t valid = min(common_span, naux - l_begin);
        const int64_t execution_span =
            int8dfk::native::align_kernel_width_unchecked(
                valid, int8dfk::native::kKernelAoAlignment);
        const int64_t frame_base = tile_pairs * l_begin;
        tile[frame_base + local_pair * execution_span + (aux - l_begin)] =
            stage[linear];
    }
}

__global__ void storage_ablation_compare_bytes_kernel(
        const uint8_t* __restrict__ expected,
        const uint8_t* __restrict__ decoded,
        uint64_t nbytes, uint32_t* __restrict__ mismatch) {
    for (uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x +
                              threadIdx.x;
         index < nbytes;
         index += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        if (expected[index] != decoded[index]) atomicExch(mismatch, 1u);
    }
}

__global__ void pack_dm_triangle_kernel(const double* __restrict__ dm,
                                        double* __restrict__ dm_triangle,
                                        int nao, int nspin) {
    const int64_t npair = static_cast<int64_t>(nao) * (nao + 1) / 2;
    const int64_t total = static_cast<int64_t>(nspin) * npair;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int spin = static_cast<int>(index / npair);
        const int64_t pair = index - static_cast<int64_t>(spin) * npair;
        // Invert q=mu(mu+1)/2+nu without a per-element square root.  AO sizes in
        // this backend are small enough that binary search is bounded by int32.
        int lo = 0;
        int hi = nao;
        while (lo + 1 < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (static_cast<int64_t>(mid) * (mid + 1) / 2 <= pair) lo = mid;
            else hi = mid;
        }
        const int mu = lo;
        const int nu = static_cast<int>(pair - static_cast<int64_t>(mu) * (mu + 1) / 2);
        const int64_t base = static_cast<int64_t>(spin) * nao * nao;
        const double value = dm[base + static_cast<int64_t>(mu) * nao + nu];
        dm_triangle[index] = mu == nu ? value :
            value + dm[base + static_cast<int64_t>(nu) * nao + mu];
    }
}

__global__ void expand_j_triangle_kernel(const double* __restrict__ j_triangle,
                                         double* __restrict__ vj,
                                         int nao, int nspin) {
    const int64_t nao2 = static_cast<int64_t>(nao) * nao;
    const int64_t npair = static_cast<int64_t>(nao) * (nao + 1) / 2;
    const int64_t total = static_cast<int64_t>(nspin) * nao2;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int spin = static_cast<int>(index / nao2);
        const int64_t mn = index - static_cast<int64_t>(spin) * nao2;
        const int mu = static_cast<int>(mn / nao);
        const int nu = static_cast<int>(mn - static_cast<int64_t>(mu) * nao);
        const int hi = mu >= nu ? mu : nu;
        const int lo = mu >= nu ? nu : mu;
        const int64_t pair = static_cast<int64_t>(hi) * (hi + 1) / 2 + lo;
        vj[index] = j_triangle[static_cast<int64_t>(spin) * npair + pair];
    }
}

__global__ void transpose_int3c_mnp_to_pmn_kernel(
        const double* __restrict__ source_mnp,
        double* __restrict__ destination_pmn,
        int64_t mu0, int64_t mu_count, int64_t naux, int64_t nao) {
    // source is a contiguous [mu_count*nao, naux] matrix.  Transpose 32x32
    // tiles into the corresponding columns of destination [naux, nao*nao].
    __shared__ double tile[32][33];
    const int64_t source_col = static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.x;
    const int64_t source_row0 = static_cast<int64_t>(blockIdx.y) * 32 + threadIdx.y;
    const int64_t row_count = mu_count * nao;
    for (int offset = 0; offset < 32; offset += 8) {
        const int64_t source_row = source_row0 + offset;
        if (source_row < row_count && source_col < naux) {
            tile[threadIdx.y + offset][threadIdx.x] =
                source_mnp[source_row * naux + source_col];
        }
    }
    __syncthreads();
    const int64_t destination_col = static_cast<int64_t>(blockIdx.y) * 32 + threadIdx.x;
    const int64_t destination_row0 = static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.y;
    for (int offset = 0; offset < 32; offset += 8) {
        const int64_t destination_row = destination_row0 + offset;
        if (destination_row < naux && destination_col < row_count) {
            destination_pmn[destination_row * nao * nao +
                            mu0 * nao + destination_col] =
                tile[threadIdx.x][threadIdx.y + offset];
        }
    }
}

__global__ void symmetrize_int3c_upper_kernel(double* __restrict__ int3c,
                                               int64_t naux, int64_t nao,
                                               int shell_size) {
    const int64_t total = naux * nao * nao;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t p = index / (nao * nao);
        const int64_t mn = index - p * nao * nao;
        const int64_t mu = mn / nao;
        const int64_t nu = mn - mu * nao;
        // GINT evaluates the complete Cartesian square for a diagonal shell
        // pair.  Legacy preserves both halves of that small square; they can
        // differ by an ULP and a later two-axis C2S observes the orientation.
        // Only mirror genuinely absent *shell blocks*, never entries inside a
        // shell's own square.
        if (mu / shell_size > nu / shell_size) {
            int3c[index] = int3c[(p * nao + nu) * nao + mu];
        }
    }
}

__global__ void scatter_int3c_block_kernel(
        const double* __restrict__ source,
        double* __restrict__ destination,
        const int* __restrict__ ao_order,
        int64_t naux, int64_t nao, int i0, int j0, int ni, int nj,
        int mirror) {
    const int64_t block_elements = static_cast<int64_t>(ni) * nj;
    const int64_t total = naux * block_elements;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t p = index / block_elements;
        const int64_t local = index - p * block_elements;
        const int j = static_cast<int>(local / ni);
        const int i = static_cast<int>(local - static_cast<int64_t>(j) * ni);
        const int original_i = ao_order[i0 + i];
        const int original_j = ao_order[j0 + j];
        const double value = source[index];
        destination[(p * nao + original_j) * nao + original_i] = value;
        if (mirror) {
            destination[(p * nao + original_i) * nao + original_j] = value;
        }
    }
}

// The metric solve runs over the *surviving* pairs only, the way legacy's
// `iter_pair_blocks` does.  `pair_rank` maps a packed lower-triangle index to
// its column in that compacted solve, or -1 for a screened-out pair -- whose
// value is exactly 0 because libgint never filled it and the destination is
// memset.  A null `pair_rank` selects the uncompacted layout unchanged.
__device__ __forceinline__ double triangle_element(
        const double* __restrict__ base, const int* __restrict__ pair_rank,
        int64_t pair) {
    if (!pair_rank) return base[pair];
    const int rank = pair_rank[pair];
    return rank >= 0 ? base[rank] : 0.0;
}

// Scatter straight into the packed AO lower triangle, `[naux, npair]` with the
// pair index contiguous-per-P.  The dense `[naux, nao, nao]` destination it
// replaces was a pure intermediate on the digit path -- written by the scatter,
// read once by the quantiser, then released -- but it forced the metric solve
// to run over `nao^2` right-hand sides when only `npair` are independent, and
// it cost `naux * nao^2 * 8` bytes (33.7 GB at c40h82) while it lived.
//
// `mirror` keeps its meaning but changes role.  An off-diagonal block holds
// each unordered AO pair exactly once and in one orientation, so it must be

// those pairs outright (caught by `native_equivalence.py` at `j_relative`
// 0.43).  A diagonal block holds both orientations, so one is skipped instead
// of writing the same slot twice.
__global__ void scatter_int3c_block_triangle_kernel(
        const double* __restrict__ source,
        double* __restrict__ destination,
        const int* __restrict__ ao_order,
        const int* __restrict__ pair_rank,
        int64_t naux, int64_t pair_count, int i0, int j0, int ni, int nj,
        int mirror) {
    const int64_t block_elements = static_cast<int64_t>(ni) * nj;
    const int64_t total = naux * block_elements;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t p = index / block_elements;
        const int64_t local = index - p * block_elements;
        const int j = static_cast<int>(local / ni);
        const int i = static_cast<int>(local - static_cast<int64_t>(j) * ni);
        const int64_t original_i = ao_order[i0 + i];
        const int64_t original_j = ao_order[j0 + j];
        if (!mirror && original_i > original_j) continue;   // diagonal duplicate
        const int64_t hi = original_i > original_j ? original_i : original_j;
        const int64_t lo = original_i > original_j ? original_j : original_i;
        const int64_t pair = hi * (hi + 1) / 2 + lo;
        int64_t column = pair;
        if (pair_rank) {
            const int rank = pair_rank[pair];
            if (rank < 0) {
                // The block spans the whole group x group tile, not just the
                // surviving shell pairs inside it, so an AO pair whose shell
                // pair was screened out still appears here -- with the exactly
                // zero libgint left in its memset block.  Dropping *that* is
                // correct; dropping a nonzero value is the defect that produced
                // `j_relative` 0.43 during the triangular port, so it still
                // fails loudly rather than silently losing data.
                if (source[index] != 0.0) __trap();
                continue;
            }
            column = rank;
        }
        destination[p * pair_count + column] = source[index];
    }
}

__global__ void b_digit_symmetric_scale_triangle_kernel(
        const double* __restrict__ triangle, double* __restrict__ scales,
        int64_t naux, int64_t nao, int64_t pair_count, int digit_count) {
    const int64_t p = static_cast<int64_t>(blockIdx.x);
    if (p >= naux) return;
    double maximum = 0.0;
    const double* row = triangle + p * pair_count;
    for (int64_t index = threadIdx.x; index < pair_count;
         index += blockDim.x) {
        maximum = fmax(maximum, fabs(row[index]));
    }
    for (int offset = 16; offset; offset >>= 1) {
        maximum = fmax(maximum,
                       __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    __shared__ double warp_maximum[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_maximum[warp] = maximum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double matrix_maximum = 0.0;
        for (int index = 0; index < 8; ++index) {
            matrix_maximum = fmax(matrix_maximum, warp_maximum[index]);
        }
        warp_maximum[0] = r39_pow2_ceil(base256_msb_scale(matrix_maximum, digit_count));
    }
    __syncthreads();
    const double scale = warp_maximum[0];
    for (int64_t mu = threadIdx.x; mu < nao; mu += blockDim.x) {
        scales[p * nao + mu] = scale;
    }
}

// Same element recurrence as `quantize_b_digits_kernel`, reading the packed
// triangle instead of the dense square.  Digit bytes are byte-identical: the
// scale is the same number and the recurrence is element-local.

// triangle was the setup VRAM wall: at c90 the solve is 56.6 GB and the full
// planes 118.1 GB, and the peak hit 182.8 of 191.5 GB.  `column` is now the
// compacted rank and `pair_index` maps it back to (mu, nu); a null map is the
// uncompacted layout unchanged.
__global__ void quantize_b_digits_triangle_kernel(
        const double* __restrict__ triangle, const double* __restrict__ scales,
        const double* __restrict__ symw,
        int8_t* __restrict__ digits, int64_t naux, int64_t nao,
        int64_t triangle_elements, int64_t pair_count,
        const int* __restrict__ pair_index, int digit_count) {
    const int64_t stride = digit_row_stride(naux);
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < triangle_elements;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t column = index / stride;
        const int64_t pair = pair_index ? pair_index[column] : column;
        const int64_t p = index - column * stride;
        if (p >= naux) {                       // stride padding: contributes 0
            for (int digit = 0; digit < digit_count; ++digit) {
                digits[static_cast<int64_t>(digit) * triangle_elements +
                       index] = 0;
            }
            continue;
        }
        int64_t mu = 0;
        int64_t nu = 0;
        triangle_pair_coordinates(pair, nao, &mu, &nu);
        const double scale = scales[p * nao + mu];

        // `x = A / (w_mu * w_nu)` (product first, then divide), then `y = x/c`.
        // `int8_scf/pairblock_gen.py:181-186` calls this out explicitly.
        const double element = triangle[p * pair_count + column];
        const double x = symw ? element / (symw[mu] * symw[nu]) : element;
        int8_t encoded[kMaxDigitCount];
        base256_require(base256_digits(x, scale, digit_count, encoded));
        for (int digit = 0; digit < digit_count; ++digit)
            digits[static_cast<int64_t>(digit) * triangle_elements + index] = encoded[digit];
    }
}

// ── Pair-block onepass setup (`int8_scf/pairblock_gen.py`) ──────────────────
// Legacy production never materialises the full fp64 cderi: it generates one
// pair block at a time, solves L^-1 against just those columns, quantises them
// with a *provisional* per-l scale (`blkmax`), and renormalises the digits to
// the global scale at the end (`renorm_pb`, int8 -> int8, zero regenerations).
// These kernels are that dataflow, one for one; the arithmetic order inside
// each element matches the legacy kernels exactly, because the digit bytes are
// the contract, not merely an equivalent quantisation.
//
// The stage buffer is column-major `(naux, cap)` -- an l-contiguous column per
// pair, the same F-order legacy's `ints_slices_f` uses -- so the solve is the
// same cuBLAS call shape as legacy's `solve_triangular(L, F)` and the kernels
// below read it coalesced.

// Slot map entries: >= 0 is the stage column, and the two negatives are
// distinct on purpose -- a mirrored duplicate carries a legitimate nonzero
// that must be skipped silently, while a screened pair carrying a nonzero is
// the defect that produced `j_relative` 0.43 during the triangular port.
constexpr int kPairSlotScreened = -1;
constexpr int kPairSlotDuplicate = -2;

__global__ void pb_scatter_stage_kernel(
        const double* __restrict__ source, double* __restrict__ stage,
        const int* __restrict__ block_map, int64_t naux, int64_t slot_base,
        int64_t block_elements) {
    const int64_t total = naux * block_elements;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t p = index / block_elements;
        const int64_t local = index - p * block_elements;
        const int slot = block_map[local];
        if (slot == kPairSlotDuplicate) continue;
        if (slot == kPairSlotScreened) {
            if (source[index] != 0.0) __trap();
            continue;
        }
        stage[(slot_base + slot) * naux + p] = source[index];
    }
}

// Provisional per-l scale of one flush segment: `max |X / (w_mu w_nu)|` over
// the segment's pairs.  Values are non-negative, so the bit pattern is
// monotone and `atomicMax` on the longlong view is a max on the doubles --
// the same trick legacy's `blkmax` uses.  Consecutive threads walk l, so the
// atomics land on distinct addresses.
__global__ void pb_blkmax_kernel(
        const double* __restrict__ stage, const int* __restrict__ slot_rank,
        const int* __restrict__ pair_index, const double* __restrict__ symw,
        double* __restrict__ cprov_row, int64_t naux, int64_t nao,
        int64_t used) {
    const int64_t total = used * naux;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t slot = index / naux;
        const int64_t rank = slot_rank[slot];
        const int64_t pair = pair_index ? pair_index[rank] : rank;
        int64_t mu = 0;
        int64_t nu = 0;
        triangle_pair_coordinates(pair, nao, &mu, &nu);
        const double value = fabs(stage[index]) / (symw[mu] * symw[nu]);
        atomicMax(reinterpret_cast<unsigned long long*>(
                      cprov_row + (index - slot * naux)),
                  __double_as_longlong(value));
    }
}

// Convert a per-segment magnitude to the canonical BASE-256 MSB scale.
__global__ void pb_segment_scale_kernel(double* __restrict__ cprov_row,
                                        int64_t naux, int digit_count) {
    const int64_t l = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (l >= naux) return;
    cprov_row[l] = r39_pow2_ceil(base256_msb_scale(cprov_row[l], digit_count));
}

// Quantise one solved flush segment into the *global* digit planes at the
// compacted column `rank`, with the segment's provisional scale.  Same
// element recurrence as `quantize_b_digits_triangle_kernel`; the padding rows
// `l >= naux` are zeroed here so the digit planes never need a global memset.
__global__ void pb_quantize_kernel(
        const double* __restrict__ stage, const int* __restrict__ slot_rank,
        const int* __restrict__ pair_index, const double* __restrict__ symw,
        const double* __restrict__ cprov_row,
        int8_t* __restrict__ digits, int64_t naux, int64_t nao, int64_t used,
        int64_t triangle_elements, int64_t pair_base, int digit_count) {
    const int64_t stride = digit_row_stride(naux);
    const int64_t total = used * stride;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t slot = index / stride;
        const int64_t l = index - slot * stride;
        const int64_t column = slot_rank[slot];


        const int64_t destination = (column - pair_base) * stride + l;
        if (l >= naux) {                       // stride padding: contributes 0
            for (int digit = 0; digit < digit_count; ++digit) {
                digits[static_cast<int64_t>(digit) * triangle_elements +
                       destination] = 0;
            }
            continue;
        }
        const int64_t pair = pair_index ? pair_index[column] : column;
        int64_t mu = 0;
        int64_t nu = 0;
        triangle_pair_coordinates(pair, nao, &mu, &nu);

        // `x = A / (w_mu * w_nu)` (product first, then divide), then `y = x/c`.
        const double x = stage[slot * naux + l] / (symw[mu] * symw[nu]);
        int8_t encoded[kMaxDigitCount];
        base256_require(base256_digits(x, cprov_row[l], digit_count, encoded));
        for (int digit = 0; digit < digit_count; ++digit)
            digits[static_cast<int64_t>(digit) * triangle_elements +
                   destination] = encoded[digit];
    }
}

// `cl[l] = max over segments of cprov[seg, l]` -- `onepass_finalize`.
__global__ void pb_cl_finalize_kernel(const double* __restrict__ cprov,
                                      int64_t nseg, double* __restrict__ cl,
                                      int64_t naux) {
    const int64_t l = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (l >= naux) return;
    double maximum = 0.0;
    for (int64_t seg = 0; seg < nseg; ++seg) {
        maximum = fmax(maximum, cprov[seg * naux + l]);
    }
    cl[l] = maximum;
}

// Renormalise the provisional digits to the global scale -- `renorm_pb`.
// `ratio <= 1` so clipping is impossible, and `ratio == 1` (the segment that
// owns the maximum for that l) is a bit-invariant skip.  The error is at most
// twice the lowest-digit rounding.
// Literal launch/signature/arithmetic graph of legacy RawModule `renorm_pb`.
// Keeping its apparently redundant lg0/lg1/pair_base parameters matters: CUDA
// 13 lowers this runtime-kdig loop differently from the algebraically reduced

// of the final digit rounding boundary.
// Intentionally do not factor this five-digit decode in this slice: its
// rounding-boundary sensitivity is higher-risk than the setup gain, and the
// host contract test records the old Horner graph as the accepted reference.
__global__ void pb_renorm_kernel(
        signed char* tri, long long npair, long long lstride, int kdig,
        const int* __restrict__ blkid, long long pair_base,
        const double* __restrict__ cprov, const double* __restrict__ cl,
        int naux, int lg0, int lg1) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    int lw = lg1 - lg0;
    long long n = npair * (long long)lw;
    if (i >= n) return;
    long long p = i / lw;
    int lg = lg0 + (int)(i - p * lw);
    double ratio =
        cprov[(long long)blkid[pair_base + p] * naux + lg] / cl[lg];
    if (ratio >= 1.0) return;
    long long base = p * lstride + (lg - lg0);
    long long dstride = npair * lstride;
    double y = 0.0, f = 1.0;
    for (int t = 0; t < kdig; ++t) {
        y += (double)tri[(long long)t * dstride + base] * f;
        f *= (1.0 / 256.0);
    }
    y *= ratio;
    int8_t encoded[kMaxDigitCount];
    base256_require(base256_digits(y, 1.0, kdig, encoded));
    for (int t = 0; t < kdig; ++t)
        tri[(long long)t * dstride + base] = encoded[t];
}

// The consumers index `scales[p * nao + mu]`; the pair-block scale is per-l
// only (`c_l`), so it is replicated across mu -- the same shape
// `b_digit_symmetric_scale_triangle_kernel` produces.
__global__ void pb_scales_fill_kernel(const double* __restrict__ cl,
                                      double* __restrict__ scales,
                                      int64_t naux, int64_t nao) {
    const int64_t total = naux * nao;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        scales[index] = cl[index / nao];
    }
}

// `rowmaxP[mu] = max_l ||x~(l, mu, :)||_2`, decoded from the renormalised
// digit planes.  Legacy accumulates the same norms with `atomicAdd` during
// its quantise pass, which is not bit-reproducible run to run; a rowmax that
// wobbles at the ULP makes two same-input builds disagree, and
// `test_native_g1_screen_is_exact_and_reduces_trips` pins build determinism.
// Decoding the digits instead fixes the summation order (per-thread serial
// walk, then an order-free max), at the cost of quantisation resolution
// (~256^-5 relative) in what is only the G1 accumulator base scale.
//
// One thread block per mu; threads stride l so the digit reads at
// `column * stride + l` coalesce.  `row_offsets`/`columns` is the surviving
// per-mu CSR (both orientations); null selects the dense fallback.
__global__ void pb_rowmax_from_digits_kernel(
        const int8_t* __restrict__ digits, const double* __restrict__ cl,
        const int* __restrict__ row_offsets, const int* __restrict__ columns,
        const int* __restrict__ pair_rank, double* __restrict__ rowmax,
        int64_t naux, int64_t nao, int64_t triangle_elements,
        int64_t row_stride_override, int64_t l_begin, int64_t l_count,
        int accumulate) {
    const int64_t stride = row_stride_override > 0 ? row_stride_override
                                                   : digit_row_stride(naux);
    const int64_t mu = static_cast<int64_t>(blockIdx.x);
    if (mu >= nao) return;
    const int begin = row_offsets ? row_offsets[mu] : 0;
    const int end = row_offsets ? row_offsets[mu + 1]
                                : static_cast<int>(nao);
    double maximum = 0.0;


    const int64_t count = l_count > 0 ? l_count : naux;
    for (int64_t l = threadIdx.x; l < count; l += blockDim.x) {
        const double scale = cl[l_begin + l];
        double total = 0.0;
        for (int entry = begin; entry < end; ++entry) {
            const int64_t nu = row_offsets ? columns[entry] : entry;
            const int64_t hi = mu > nu ? mu : nu;
            const int64_t lo = mu > nu ? nu : mu;
            const int64_t pair = hi * (hi + 1) / 2 + lo;
            const int64_t column = pair_rank ? pair_rank[pair] : pair;
            if (column < 0) continue;          // dense fallback, screened pair
            const int64_t base = column * stride + l;
            const int64_t dbase = base;
            const double y = base256_decode_five_msb(
                digits[dbase], digits[triangle_elements + dbase],
                digits[2 * triangle_elements + dbase],
                digits[3 * triangle_elements + dbase],
                digits[4 * triangle_elements + dbase]);
            const double value = y * scale;
            total += value * value;
        }
        maximum = fmax(maximum, total);
    }
    for (int offset = 16; offset; offset >>= 1) {
        maximum = fmax(maximum,
                       __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    __shared__ double warp_maximum[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_maximum[warp] = maximum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double block_maximum = 0.0;
        const int warp_count = (blockDim.x + 31) >> 5;
        for (int index = 0; index < warp_count; ++index) {
            block_maximum = fmax(block_maximum, warp_maximum[index]);
        }
        const double value = sqrt(block_maximum);
        rowmax[mu] = accumulate ? fmax(rowmax[mu], value) : value;
    }
}

__global__ void dense_j_gamma_kernel(const double* __restrict__ b_mu_p_r,
                                     const double* __restrict__ dm,
                                     double* __restrict__ gamma,
                                     int naux, int nao, int nspin) {
    const int p = static_cast<int>(blockIdx.x);
    const int spin = static_cast<int>(blockIdx.y);
    if (p >= naux || spin >= nspin) return;
    const int64_t nao2 = static_cast<int64_t>(nao) * nao;
    double sum = 0.0;
    for (int64_t mn = threadIdx.x; mn < nao2; mn += blockDim.x) {
        const int mu = static_cast<int>(mn / nao);
        const int nu = static_cast<int>(mn - static_cast<int64_t>(mu) * nao);
        const double b = b_mu_p_r[
            (static_cast<int64_t>(mu) * naux + p) * nao + nu];
        sum += b * dm[static_cast<int64_t>(spin) * nao2 + mn];
    }
    __shared__ double partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) partial[threadIdx.x] += partial[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) gamma[static_cast<int64_t>(spin) * naux + p] = partial[0];
}

__global__ void dense_j_output_kernel(const double* __restrict__ b_mu_p_r,
                                      const double* __restrict__ gamma,
                                      double* __restrict__ vj,
                                      int naux, int nao, int nspin) {
    const int64_t nao2 = static_cast<int64_t>(nao) * nao;
    const int64_t total = static_cast<int64_t>(nspin) * nao2;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int spin = static_cast<int>(index / nao2);
        const int64_t mn = index - static_cast<int64_t>(spin) * nao2;
        const int mu = static_cast<int>(mn / nao);
        const int nu = static_cast<int>(mn - static_cast<int64_t>(mu) * nao);
        double sum = 0.0;
        for (int p = 0; p < naux; ++p) {
            sum += b_mu_p_r[(static_cast<int64_t>(mu) * naux + p) * nao + nu] *
                   gamma[static_cast<int64_t>(spin) * naux + p];
        }
        vj[index] = sum;
    }
}

__global__ void dense_j_partial_reduce_kernel(
        const double* __restrict__ partial_mu_p,
        double* __restrict__ gamma, int naux, int nao) {
    for (int p = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         p < naux; p += blockDim.x * gridDim.x) {
        double sum = 0.0;
        for (int mu = 0; mu < nao; ++mu) {
            sum += partial_mu_p[static_cast<int64_t>(mu) * naux + p];
        }
        gamma[p] = sum;
    }
}

constexpr int metric_tuv_count(int angular) {
    return (angular + 1) * (angular + 2) * (angular + 3) / 6;
}

__device__ __forceinline__ int metric_tuv_index(int t, int u, int v) {
    const int total = t + u + v;
    const int before = total * (total + 1) * (total + 2) / 6;
    return before + t * (total + 1) - t * (t - 1) / 2 + u;
}

template <int L>
__device__ __forceinline__ void metric_boys(double value, double (&boys)[L + 1]) {
    if (value < 1.0e-12) {
#pragma unroll 1
        for (int n = 0; n <= L; ++n) boys[n] = 1.0 / (2 * n + 1);
        return;
    }
    if (value >= 30.0) {
        constexpr double pi = 3.14159265358979323846;

        // term is tiny against F_0 (9e-14 at T=30) but F_n falls off like
        // (2n-1)!!/(2T)^n, so by n=8 it is 1e-6 of the value and by n=12 it is
        // 1e-4 -- which is exactly the l=(4,4) long-range metric error.  Keep it.
        boys[0] = 0.5 * sqrt(pi / value) * erf(sqrt(value));
        const double exponential = exp(-value);
        const double inverse = 0.5 / value;
#pragma unroll 1
        for (int n = 1; n <= L; ++n) {
            boys[n] = ((2 * n - 1) * boys[n - 1] - exponential) * inverse;
        }
        return;
    }
    const double exponential = exp(-value);
    const double twice = 2.0 * value;
    double term = 1.0 / (2 * L + 1);
    double sum = term;
    for (int k = 1; k < 200; ++k) {
        term *= twice / (2 * L + 2 * k + 1);
        sum += term;
        if (term < 1.0e-18 * sum) break;
    }
    boys[L] = sum * exponential;
#pragma unroll 1
    for (int n = L; n > 0; --n) {
        boys[n - 1] = (twice * boys[n] + exponential) / (2 * n - 1);
    }
}

template <int L>
__device__ __forceinline__ void metric_cart_component(
        int component, int& x, int& y, int& z) {
    int current = 0;
#pragma unroll 1
    for (int lx = L; lx >= 0; --lx) {
#pragma unroll 1
        for (int ly = L - lx; ly >= 0; --ly) {
            if (current == component) {
                x = lx;
                y = ly;
                z = L - lx - ly;
                return;
            }
            ++current;
        }
    }
    x = y = z = 0;
}

template <int LP, int LQ>
__global__ void metric_2c_kernel(
        const int* __restrict__ bra_shells, int nbra,
        const int* __restrict__ ket_shells, int nket,
        const int* __restrict__ atm, const int* __restrict__ bas,
        const double* __restrict__ env, const int* __restrict__ ao_loc,
        int aux_cart_base, int naux_cart, double* __restrict__ output,
        int mirror) {
    constexpr int total_angular = LP + LQ;
    constexpr int ntuv = metric_tuv_count(total_angular);
    constexpr int ncart_p = (LP + 1) * (LP + 2) / 2;
    constexpr int ncart_q = (LQ + 1) * (LQ + 2) / 2;
    const int pair = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int npair = nbra * nket;
    if (pair >= npair) return;
    const int ish = bra_shells[pair / nket];
    const int jsh = ket_shells[pair - (pair / nket) * nket];
    constexpr int atm_slots = 6;
    constexpr int bas_slots = 8;
    constexpr int atom_of = 0;
    constexpr int nprim_of = 2;
    constexpr int ptr_exp = 5;
    constexpr int ptr_coeff = 6;
    constexpr int ptr_coord = 1;
    const int iatom = bas[ish * bas_slots + atom_of];
    const int jatom = bas[jsh * bas_slots + atom_of];
    const int icoord = atm[iatom * atm_slots + ptr_coord];
    const int jcoord = atm[jatom * atm_slots + ptr_coord];
    const double dx = env[icoord] - env[jcoord];
    const double dy = env[icoord + 1] - env[jcoord + 1];
    const double dz = env[icoord + 2] - env[jcoord + 2];
    const double distance2 = dx * dx + dy * dy + dz * dz;
    const int ni_primitive = bas[ish * bas_slots + nprim_of];
    const int nj_primitive = bas[jsh * bas_slots + nprim_of];
    const int i_exp = bas[ish * bas_slots + ptr_exp];
    const int j_exp = bas[jsh * bas_slots + ptr_exp];
    const int i_coeff = bas[ish * bas_slots + ptr_coeff];
    const int j_coeff = bas[jsh * bas_slots + ptr_coeff];
    double accumulator[ncart_p * ncart_q] = {};

    for (int ip = 0; ip < ni_primitive; ++ip) {
        const double exponent_p = env[i_exp + ip];
        const double coefficient_p = env[i_coeff + ip];
        for (int jp = 0; jp < nj_primitive; ++jp) {
            const double exponent_q = env[j_exp + jp];
            const double coefficient_q = env[j_coeff + jp];
            const double inverse_2p = 0.5 / exponent_p;
            const double inverse_2q = 0.5 / exponent_q;
            const double alpha = exponent_p * exponent_q /
                                 (exponent_p + exponent_q);
            double boys[total_angular + 1];
            metric_boys<total_angular>(alpha * distance2, boys);
            double hermite[(total_angular + 1) * ntuv];
            double power = 1.0;
#pragma unroll 1
            for (int n = 0; n <= total_angular; ++n) {
                hermite[n * ntuv] = power * boys[n];
                power *= -2.0 * alpha;
            }
#pragma unroll 1
            for (int total = 1; total <= total_angular; ++total) {
#pragma unroll 1
                for (int t = 0; t <= total; ++t) {
#pragma unroll 1
                    for (int u = 0; u <= total - t; ++u) {
                        const int v = total - t - u;
                        const int destination = metric_tuv_index(t, u, v);
#pragma unroll 1
                        for (int n = 0; n <= total_angular - total; ++n) {
                            double result;
                            if (t > 0) {
                                result = dx * hermite[
                                    (n + 1) * ntuv + metric_tuv_index(t - 1, u, v)];
                                if (t > 1) {
                                    result += (t - 1) * hermite[
                                        (n + 1) * ntuv +
                                        metric_tuv_index(t - 2, u, v)];
                                }
                            } else if (u > 0) {
                                result = dy * hermite[
                                    (n + 1) * ntuv + metric_tuv_index(t, u - 1, v)];
                                if (u > 1) {
                                    result += (u - 1) * hermite[
                                        (n + 1) * ntuv +
                                        metric_tuv_index(t, u - 2, v)];
                                }
                            } else {
                                result = dz * hermite[
                                    (n + 1) * ntuv + metric_tuv_index(t, u, v - 1)];
                                if (v > 1) {
                                    result += (v - 1) * hermite[
                                        (n + 1) * ntuv +
                                        metric_tuv_index(t, u, v - 2)];
                                }
                            }
                            hermite[n * ntuv + destination] = result;
                        }
                    }
                }
            }
            double expansion_p[(LP + 1) * (LP + 1)] = {};
            double expansion_q[(LQ + 1) * (LQ + 1)] = {};
            expansion_p[0] = 1.0;
            expansion_q[0] = 1.0;
#pragma unroll 1
            for (int degree = 1; degree <= LP; ++degree) {
#pragma unroll 1
                for (int index = 0; index <= degree; ++index) {
                    double value = 0.0;
                    if (index > 0) {
                        value += inverse_2p *
                            expansion_p[(degree - 1) * (LP + 1) + index - 1];
                    }
                    if (index + 1 <= degree - 1) {
                        value += (index + 1) *
                            expansion_p[(degree - 1) * (LP + 1) + index + 1];
                    }
                    expansion_p[degree * (LP + 1) + index] = value;
                }
            }
#pragma unroll 1
            for (int degree = 1; degree <= LQ; ++degree) {
#pragma unroll 1
                for (int index = 0; index <= degree; ++index) {
                    double value = 0.0;
                    if (index > 0) {
                        value += inverse_2q *
                            expansion_q[(degree - 1) * (LQ + 1) + index - 1];
                    }
                    if (index + 1 <= degree - 1) {
                        value += (index + 1) *
                            expansion_q[(degree - 1) * (LQ + 1) + index + 1];
                    }
                    expansion_q[degree * (LQ + 1) + index] = value;
                }
            }
            const double weight = coefficient_p * coefficient_q *
                34.986836655249725693 /
                (exponent_p * exponent_q * sqrt(exponent_p + exponent_q));
#pragma unroll 1
            for (int component_p = 0; component_p < ncart_p; ++component_p) {
                int px, py, pz;
                metric_cart_component<LP>(component_p, px, py, pz);
#pragma unroll 1
                for (int component_q = 0; component_q < ncart_q; ++component_q) {
                    int qx, qy, qz;
                    metric_cart_component<LQ>(component_q, qx, qy, qz);
                    double contracted = 0.0;
                    for (int tx = 0; tx <= px; ++tx) {
                        const double ex = expansion_p[px * (LP + 1) + tx];
                        if (ex == 0.0) continue;
                        for (int ty = 0; ty <= py; ++ty) {
                            const double ey = expansion_p[py * (LP + 1) + ty];
                            if (ey == 0.0) continue;
                            for (int tz = 0; tz <= pz; ++tz) {
                                const double ez = expansion_p[pz * (LP + 1) + tz];
                                if (ez == 0.0) continue;
                                for (int qtx = 0; qtx <= qx; ++qtx) {
                                    const double qex = expansion_q[
                                        qx * (LQ + 1) + qtx];
                                    if (qex == 0.0) continue;
                                    for (int qty = 0; qty <= qy; ++qty) {
                                        const double qey = expansion_q[
                                            qy * (LQ + 1) + qty];
                                        if (qey == 0.0) continue;
                                        for (int qtz = 0; qtz <= qz; ++qtz) {
                                            const double qez = expansion_q[
                                                qz * (LQ + 1) + qtz];
                                            if (qez == 0.0) continue;
                                            const double sign =
                                                ((qtx + qty + qtz) & 1) ? -1.0 : 1.0;
                                            contracted += sign * ex * ey * ez *
                                                qex * qey * qez * hermite[
                                                    metric_tuv_index(
                                                        tx + qtx, ty + qty,
                                                        tz + qtz)];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    accumulator[component_p * ncart_q + component_q] +=
                        weight * contracted;
                }
            }
        }
    }
    const int row0 = ao_loc[ish] - aux_cart_base;
    const int column0 = ao_loc[jsh] - aux_cart_base;
#pragma unroll 1
    for (int component_p = 0; component_p < ncart_p; ++component_p) {
#pragma unroll 1
        for (int component_q = 0; component_q < ncart_q; ++component_q) {
            const double value = accumulator[component_p * ncart_q + component_q];
            const int row = row0 + component_p;
            const int column = column0 + component_q;
            output[static_cast<int64_t>(row) * naux_cart + column] = value;
            if (mirror) {
                output[static_cast<int64_t>(column) * naux_cart + row] = value;
            }
        }
    }
}

template <int LP, int LQ>
int launch_metric_2c(
        cudaStream_t stream, const int* bra_shells, int nbra,
        const int* ket_shells, int nket, const int* atm, const int* bas,
        const double* env, const int* ao_loc, int aux_cart_base,
        int naux_cart, double* output, int mirror) {
    constexpr int threads = 128;
    const int64_t pairs = static_cast<int64_t>(nbra) * nket;
    const unsigned blocks = static_cast<unsigned>((pairs + threads - 1) / threads);
    metric_2c_kernel<LP, LQ><<<blocks, threads, 0, stream>>>(
        bra_shells, nbra, ket_shells, nket, atm, bas, env, ao_loc,
        aux_cart_base, naux_cart, output, mirror);
    return static_cast<int>(cudaPeekAtLastError());
}

template <int LP>
int dispatch_metric_2c_ket(
        int lq, cudaStream_t stream,
        const int* bra_shells, int nbra,
        const int* ket_shells, int nket, const int* atm, const int* bas,
        const double* env, const int* ao_loc, int aux_cart_base,
        int naux_cart, double* output, int mirror) {
#define INT8DFK_METRIC_KET_CASE(LQ) \
    case LQ: \
        if constexpr (LP <= LQ) { \
            return launch_metric_2c<LP, LQ>( \
                stream, bra_shells, nbra, ket_shells, nket, atm, bas, env, ao_loc, \
                aux_cart_base, naux_cart, output, mirror); \
        } else { \
            return static_cast<int>(cudaErrorInvalidValue); \
        }
    switch (lq) {
        INT8DFK_METRIC_KET_CASE(0);
        INT8DFK_METRIC_KET_CASE(1);
        INT8DFK_METRIC_KET_CASE(2);
        INT8DFK_METRIC_KET_CASE(3);
        INT8DFK_METRIC_KET_CASE(4);
        INT8DFK_METRIC_KET_CASE(5);
        INT8DFK_METRIC_KET_CASE(6);
        default: return static_cast<int>(cudaErrorInvalidValue);
    }
#undef INT8DFK_METRIC_KET_CASE
}

__device__ __forceinline__ void metric_boys_runtime(
        int angular, double value, double* boys) {
    if (value < 1.0e-12) {
        for (int n = 0; n <= angular; ++n) boys[n] = 1.0 / (2 * n + 1);
        return;
    }
    if (value >= 30.0) {
        constexpr double pi = 3.14159265358979323846;
        // See metric_boys: the neglected e^{-T} is 1e-4 of F_12 at T=30.
        boys[0] = 0.5 * sqrt(pi / value) * erf(sqrt(value));
        const double exponential = exp(-value);
        const double inverse = 0.5 / value;
        for (int n = 1; n <= angular; ++n) {
            boys[n] = ((2 * n - 1) * boys[n - 1] - exponential) * inverse;
        }
        return;
    }
    const double exponential = exp(-value);
    const double twice = 2.0 * value;
    double term = 1.0 / (2 * angular + 1);
    double sum = term;
    for (int k = 1; k < 200; ++k) {
        term *= twice / (2 * angular + 2 * k + 1);
        sum += term;
        if (term < 1.0e-18 * sum) break;
    }
    boys[angular] = sum * exponential;
    for (int n = angular; n > 0; --n) {
        boys[n - 1] = (twice * boys[n] + exponential) / (2 * n - 1);
    }
}

__device__ __forceinline__ void metric_cart_component_runtime(
        int angular, int component, int& x, int& y, int& z) {
    int current = 0;
    for (int lx = angular; lx >= 0; --lx) {
        for (int ly = angular - lx; ly >= 0; --ly) {
            if (current == component) {
                x = lx;
                y = ly;
                z = angular - lx - ly;
                return;
            }
            ++current;
        }
    }
    x = y = z = 0;
}

__global__ void metric_2c_runtime_kernel(
        int lp, int lq,
        const int* __restrict__ bra_shells, int nbra,
        const int* __restrict__ ket_shells, int nket,
        const int* __restrict__ atm, const int* __restrict__ bas,
        const double* __restrict__ env, const int* __restrict__ ao_loc,
        int aux_cart_base, int naux_cart,
        double* __restrict__ workspace, int64_t workspace_stride,
        double* __restrict__ output,
        int normalize_spherical, int mirror) {
    const int pair = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int npair = nbra * nket;
    if (pair >= npair) return;
    const int total_angular = lp + lq;
    const int ncart_p = (lp + 1) * (lp + 2) / 2;
    const int ncart_q = (lq + 1) * (lq + 2) / 2;
    const int ish = bra_shells[pair / nket];
    const int jsh = ket_shells[pair - (pair / nket) * nket];
    constexpr int atm_slots = 6;
    constexpr int bas_slots = 8;
    constexpr int atom_of = 0;
    constexpr int nprim_of = 2;
    constexpr int ptr_exp = 5;
    constexpr int ptr_coeff = 6;
    constexpr int ptr_coord = 1;
    const int iatom = bas[ish * bas_slots + atom_of];
    const int jatom = bas[jsh * bas_slots + atom_of];
    const int icoord = atm[iatom * atm_slots + ptr_coord];
    const int jcoord = atm[jatom * atm_slots + ptr_coord];
    const double dx = env[icoord] - env[jcoord];
    const double dy = env[icoord + 1] - env[jcoord + 1];
    const double dz = env[icoord + 2] - env[jcoord + 2];
    const double distance2 = dx * dx + dy * dy + dz * dz;
    const int ni_primitive = bas[ish * bas_slots + nprim_of];
    const int nj_primitive = bas[jsh * bas_slots + nprim_of];
    const int i_exp = bas[ish * bas_slots + ptr_exp];
    const int j_exp = bas[jsh * bas_slots + ptr_exp];
    const int i_coeff = bas[ish * bas_slots + ptr_coeff];
    const int j_coeff = bas[jsh * bas_slots + ptr_coeff];
    const int ntuv = metric_tuv_count(total_angular);
    double* thread_workspace = workspace +
        static_cast<int64_t>(pair) * workspace_stride;
    double* accumulator = thread_workspace;
    double* boys = accumulator + ncart_p * ncart_q;
    double* hermite = boys + total_angular + 1;
    double* expansion_p = hermite + (total_angular + 1) * ntuv;
    double* expansion_q = expansion_p + (lp + 1) * (lp + 1);
    for (int component = 0; component < ncart_p * ncart_q; ++component) {
        accumulator[component] = 0.0;
    }

    for (int ip = 0; ip < ni_primitive; ++ip) {
        const double exponent_p = env[i_exp + ip];
        const double coefficient_p = env[i_coeff + ip];
        for (int jp = 0; jp < nj_primitive; ++jp) {
            const double exponent_q = env[j_exp + jp];
            const double coefficient_q = env[j_coeff + jp];
            const double inverse_2p = 0.5 / exponent_p;
            const double inverse_2q = 0.5 / exponent_q;
            const double alpha = exponent_p * exponent_q /
                                 (exponent_p + exponent_q);
            metric_boys_runtime(total_angular, alpha * distance2, boys);
            double power = 1.0;
            for (int n = 0; n <= total_angular; ++n) {
                hermite[n * ntuv] = power * boys[n];
                power *= -2.0 * alpha;
            }
            for (int total = 1; total <= total_angular; ++total) {
                for (int t = 0; t <= total; ++t) {
                    for (int u = 0; u <= total - t; ++u) {
                        const int v = total - t - u;
                        const int destination = metric_tuv_index(t, u, v);
                        for (int n = 0; n <= total_angular - total; ++n) {
                            double result;
                            if (t > 0) {
                                result = dx * hermite[
                                    (n + 1) * ntuv +
                                    metric_tuv_index(t - 1, u, v)];
                                if (t > 1) {
                                    result += (t - 1) * hermite[
                                        (n + 1) * ntuv +
                                        metric_tuv_index(t - 2, u, v)];
                                }
                            } else if (u > 0) {
                                result = dy * hermite[
                                    (n + 1) * ntuv +
                                    metric_tuv_index(t, u - 1, v)];
                                if (u > 1) {
                                    result += (u - 1) * hermite[
                                        (n + 1) * ntuv +
                                        metric_tuv_index(t, u - 2, v)];
                                }
                            } else {
                                result = dz * hermite[
                                    (n + 1) * ntuv +
                                    metric_tuv_index(t, u, v - 1)];
                                if (v > 1) {
                                    result += (v - 1) * hermite[
                                        (n + 1) * ntuv +
                                        metric_tuv_index(t, u, v - 2)];
                                }
                            }
                            hermite[n * ntuv + destination] = result;
                        }
                    }
                }
            }
            const int expansion_p_stride = lp + 1;
            const int expansion_q_stride = lq + 1;
            for (int index = 0; index < expansion_p_stride * expansion_p_stride;
                 ++index) expansion_p[index] = 0.0;
            for (int index = 0; index < expansion_q_stride * expansion_q_stride;
                 ++index) expansion_q[index] = 0.0;
            expansion_p[0] = 1.0;
            expansion_q[0] = 1.0;
            for (int degree = 1; degree <= lp; ++degree) {
                for (int index = 0; index <= degree; ++index) {
                    double value = 0.0;
                    if (index > 0) {
                        value += inverse_2p * expansion_p[
                            (degree - 1) * expansion_p_stride + index - 1];
                    }
                    if (index + 1 <= degree - 1) {
                        value += (index + 1) * expansion_p[
                            (degree - 1) * expansion_p_stride + index + 1];
                    }
                    expansion_p[degree * expansion_p_stride + index] = value;
                }
            }
            for (int degree = 1; degree <= lq; ++degree) {
                for (int index = 0; index <= degree; ++index) {
                    double value = 0.0;
                    if (index > 0) {
                        value += inverse_2q * expansion_q[
                            (degree - 1) * expansion_q_stride + index - 1];
                    }
                    if (index + 1 <= degree - 1) {
                        value += (index + 1) * expansion_q[
                            (degree - 1) * expansion_q_stride + index + 1];
                    }
                    expansion_q[degree * expansion_q_stride + index] = value;
                }
            }
            const double weight = coefficient_p * coefficient_q *
                34.986836655249725693 /
                (exponent_p * exponent_q * sqrt(exponent_p + exponent_q));
            for (int component_p = 0; component_p < ncart_p; ++component_p) {
                int px, py, pz;
                metric_cart_component_runtime(lp, component_p, px, py, pz);
                for (int component_q = 0; component_q < ncart_q; ++component_q) {
                    int qx, qy, qz;
                    metric_cart_component_runtime(lq, component_q, qx, qy, qz);
                    double contracted = 0.0;
                    for (int tx = 0; tx <= px; ++tx) {
                        const double ex = expansion_p[
                            px * expansion_p_stride + tx];
                        if (ex == 0.0) continue;
                        for (int ty = 0; ty <= py; ++ty) {
                            const double ey = expansion_p[
                                py * expansion_p_stride + ty];
                            if (ey == 0.0) continue;
                            for (int tz = 0; tz <= pz; ++tz) {
                                const double ez = expansion_p[
                                    pz * expansion_p_stride + tz];
                                if (ez == 0.0) continue;
                                for (int qtx = 0; qtx <= qx; ++qtx) {
                                    const double qex = expansion_q[
                                        qx * expansion_q_stride + qtx];
                                    if (qex == 0.0) continue;
                                    for (int qty = 0; qty <= qy; ++qty) {
                                        const double qey = expansion_q[
                                            qy * expansion_q_stride + qty];
                                        if (qey == 0.0) continue;
                                        for (int qtz = 0; qtz <= qz; ++qtz) {
                                            const double qez = expansion_q[
                                                qz * expansion_q_stride + qtz];
                                            if (qez == 0.0) continue;
                                            const double sign =
                                                ((qtx + qty + qtz) & 1) ? -1.0 : 1.0;
                                            contracted += sign * ex * ey * ez *
                                                qex * qey * qez * hermite[
                                                    metric_tuv_index(
                                                        tx + qtx, ty + qty,
                                                        tz + qtz)];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    accumulator[component_p * ncart_q + component_q] +=
                        weight * contracted;
                }
            }
        }
    }
    const int row0 = ao_loc[ish] - aux_cart_base;
    const int column0 = ao_loc[jsh] - aux_cart_base;
    double normalization = 1.0;
    if (normalize_spherical) {
        constexpr double s_normalization = 0.28209479177387814347;
        constexpr double p_normalization = 0.48860251190291992159;
        normalization *= lp == 0 ? s_normalization :
                         lp == 1 ? p_normalization : 1.0;
        normalization *= lq == 0 ? s_normalization :
                         lq == 1 ? p_normalization : 1.0;
    }
    for (int component_p = 0; component_p < ncart_p; ++component_p) {
        for (int component_q = 0; component_q < ncart_q; ++component_q) {
            const double value = normalization *
                accumulator[component_p * ncart_q + component_q];
            const int row = row0 + component_p;
            const int column = column0 + component_q;
            output[static_cast<int64_t>(row) * naux_cart + column] = value;
            if (mirror) {
                output[static_cast<int64_t>(column) * naux_cart + row] = value;
            }
        }
    }
}

int launch_metric_2c_runtime(
        cudaStream_t stream, int lp, int lq,
        const int* bra_shells, int nbra,
        const int* ket_shells, int nket, const int* atm, const int* bas,
        const double* env, const int* ao_loc, int aux_cart_base,
        int naux_cart, double* workspace, int64_t workspace_stride,
        double* output, int normalize_spherical, int mirror) {
    constexpr int threads = 32;
    const int64_t pairs = static_cast<int64_t>(nbra) * nket;
    const unsigned blocks = static_cast<unsigned>((pairs + threads - 1) / threads);
    metric_2c_runtime_kernel<<<blocks, threads, 0, stream>>>(
        lp, lq, bra_shells, nbra, ket_shells, nket, atm, bas, env, ao_loc,
        aux_cart_base, naux_cart, workspace, workspace_stride,
        output, normalize_spherical, mirror);
    return static_cast<int>(cudaPeekAtLastError());
}

}  // namespace

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_metric_2c(
        uint64_t stream_value, int lp, int lq,
        const int* bra_shells, int nbra,
        const int* ket_shells, int nket, const int* atm, const int* bas,
        const double* env, const int* ao_loc, int aux_cart_base,
        int naux_cart, double* workspace, int64_t workspace_stride,
        double* output, int normalize_spherical, int mirror) {
    if (lp < 0 || lp > 6 || lq < lp || lq > 6) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    return launch_metric_2c_runtime(
        stream, lp, lq, bra_shells, nbra, ket_shells, nket,
        atm, bas, env, ao_loc, aux_cart_base, naux_cart,
        workspace, workspace_stride, output,
        normalize_spherical, mirror);
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_prepack_b(uint64_t stream_value,
                           const double* b, double* b_mu_p_r,
                           int64_t naux, int64_t nao) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const int64_t total = naux * nao * nao;
    const int64_t wanted = (total + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
    prepack_b_kernel<<<blocks, threads, 0, stream>>>(b, b_mu_p_r, naux, nao);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_pack_b_triangle(uint64_t stream_value,
                                 const double* b, double* b_triangle,
                                 int64_t naux, int64_t nao) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr unsigned tx = 32;
    constexpr unsigned ty = 8;
    const dim3 threads(tx, ty);
    const dim3 blocks(static_cast<unsigned>((nao + tx - 1) / tx),
                      static_cast<unsigned>((nao + ty - 1) / ty),
                      static_cast<unsigned>(std::min<int64_t>(naux, 65535)));
    pack_b_triangle_kernel<<<blocks, threads, 0, stream>>>(
        b, b_triangle, naux, nao);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_expand_b_triangle(uint64_t stream_value,
                                   const double* b_triangle,
                                   double* b_mu_p_r,
                                   int64_t naux, int64_t nao) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr unsigned tx = 32;
    constexpr unsigned ty = 8;
    const dim3 threads(tx, ty);
    const dim3 blocks(static_cast<unsigned>((nao + tx - 1) / tx),
                      static_cast<unsigned>((nao + ty - 1) / ty),
                      static_cast<unsigned>(std::min<int64_t>(naux, 65535)));
    expand_b_triangle_kernel<<<blocks, threads, 0, stream>>>(
        b_triangle, b_mu_p_r, naux, nao);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_quantize_b_digits(
        uint64_t stream_value, const double* b, int8_t* digits,
        double* scales, const double* symw, int64_t naux, int64_t nao) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    constexpr int warps = threads / 32;
    cudaError_t status = cudaSuccess;
    if (!symw) {
        const dim3 scale_blocks(
            static_cast<unsigned>(naux),
            static_cast<unsigned>((nao + warps - 1) / warps));
        b_digit_scale_kernel<<<scale_blocks, threads, 0, stream>>>(
            b, scales, naux, nao, kStoredDigits);
        status = cudaPeekAtLastError();
        if (status != cudaSuccess) return static_cast<int>(status);
    }
    // Padded plane stride: the gather needs a 128-aligned auxiliary row.
    const int64_t triangle_elements =
        digit_row_stride(naux) * nao * (nao + 1) / 2;
    const int64_t wanted = (triangle_elements + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
    quantize_b_digits_kernel<<<blocks, threads, 0, stream>>>(
        b, scales, symw, digits, naux, nao, triangle_elements,
        kStoredDigits);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_quantize_b_digits_symmetric(
        uint64_t stream_value, const double* b, int8_t* digits,
        double* scales, const double* symw, int64_t naux, int64_t nao) {
    if (!b || !digits || !scales || naux <= 0 || nao <= 0 ||
            naux > 0x7fffffffLL) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    cudaError_t status = cudaSuccess;
    if (!symw) {
        b_digit_symmetric_scale_kernel<<<static_cast<unsigned>(naux), threads,
                                         0, stream>>>(b, scales, naux, nao,
                                                      kStoredDigits);
        status = cudaPeekAtLastError();
        if (status != cudaSuccess) return static_cast<int>(status);
    }
    // Padded plane stride: the gather needs a 128-aligned auxiliary row.
    const int64_t triangle_elements =
        digit_row_stride(naux) * nao * (nao + 1) / 2;
    const int64_t wanted = (triangle_elements + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
    quantize_b_digits_kernel<<<blocks, threads, 0, stream>>>(
        b, scales, symw, digits, naux, nao, triangle_elements,
        kStoredDigits);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_quantize_b_digits_symmetric_triangle(
        uint64_t stream_value, const double* triangle, int8_t* digits,
        double* scales, const double* symw, int64_t naux, int64_t nao,
        const int* pair_index, int64_t solve_pair_count) {
    if (!triangle || !digits || !scales || naux <= 0 || nao <= 0 ||
            naux > 0x7fffffffLL) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const int64_t pair_count = nao * (nao + 1) / 2;
    // Solve and digit planes share the compacted extent.  A screened pair is
    // exactly 0 and cannot be a maximum, so scanning only the surviving columns
    // gives the same per-slab scale.
    const int64_t solve_count =
        solve_pair_count > 0 ? solve_pair_count : pair_count;
    cudaError_t status = cudaSuccess;
    if (!symw) {
        // No rank-1 transform: keep the plain per-slab maximum.
        b_digit_symmetric_scale_triangle_kernel<<<static_cast<unsigned>(naux),
                                                  threads, 0, stream>>>(
            triangle, scales, naux, nao, solve_count, kStoredDigits);
        status = cudaPeekAtLastError();
        if (status != cudaSuccess) return static_cast<int>(status);
    }
    const int64_t triangle_elements = digit_row_stride(naux) * solve_count;
    const int64_t wanted = (triangle_elements + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
    quantize_b_digits_triangle_kernel<<<blocks, threads, 0, stream>>>(
        triangle, scales, symw, digits, naux, nao, triangle_elements,
        solve_count, pair_index, kStoredDigits);
    return static_cast<int>(cudaPeekAtLastError());
}

namespace {

unsigned pb_grid_blocks(int64_t total, int threads) {
    const int64_t wanted = (total + threads - 1) / threads;
    return static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
}

}  // namespace


//


//   X[l,p] = sA[l]·sB[p]·Σ_{s+u≤mts} 256^-(s+u) · Σ_k dA[s][l,k]·dB[u][p,k]
// digit split uses one nearest-even int64 quantisation and exact signed-byte
// extraction. X is materialised in pb_stage so downstream layout is unchanged.

namespace {


__global__ void i8_dsplit_rows_kernel(
        const double* __restrict__ A, int64_t lda, int64_t n_rows, int64_t K,
        int64_t Kpad, int ndig, int lower_only, int8_t* __restrict__ digits,
        int64_t plane_stride, double* __restrict__ scale) {
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    const double* xr = A + row * lda;
    const int64_t kmax = lower_only ? (row + 1 < K ? row + 1 : K) : K;
    double a = 0.0;
    for (int64_t k = threadIdx.x; k < kmax; k += blockDim.x) {
        a = fmax(a, fabs(xr[k]));
    }
    for (int off = 16; off; off >>= 1) {
        a = fmax(a, __shfl_down_sync(0xffffffffu, a, off));
    }
    __shared__ double sm[33];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = a;
    __syncthreads();
    if (threadIdx.x == 0) {
        double m = 0.0;
        const int nw = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nw; ++i) m = fmax(m, sm[i]);
        long long sum = 0; for (int t = 0; t < ndig; ++t) sum = sum * 256 + 1;
        m = ldexp(fmax(m, 1e-300) / (127.0 * (double)sum),
                  8 * (ndig - 1));
        sm[32] = m;
        scale[row] = m;
    }
    __syncthreads();
    const double s = sm[32];
    int8_t* drow = digits + row * Kpad;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        int8_t encoded[kMaxDigitCount];
        base256_require(base256_digits(k < kmax ? xr[k] : 0.0, s, ndig, encoded));
        for (int t = 0; t < ndig; ++t)
            drow[static_cast<int64_t>(t) * plane_stride + k] = encoded[t];
    }
}


__global__ void i8_accumulate_kernel(
        const int* __restrict__ G, int64_t ldg, int64_t naux, int64_t used,
        double weight, int first, int last, const double* __restrict__ sA,
        const double* __restrict__ sB, double* __restrict__ X, int64_t ldx) {
    const int64_t total = naux * used;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t p = i / naux;
        const int64_t l = i - p * naux;
        double acc = weight * static_cast<double>(G[p * ldg + l]);
        double* dst = X + p * ldx + l;
        if (!first) acc += *dst;
        if (last) acc = (acc * sA[l]) * sB[p];
        *dst = acc;
    }
}

}  // namespace

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_i8_dsplit_rows(
        uint64_t stream_value, const double* A, int64_t lda, int64_t n_rows,
        int64_t K, int64_t Kpad, int ndig, int lower_only, int8_t* digits,
        int64_t plane_stride, double* scale) {
    if (!A || !digits || !scale || lda <= 0 || n_rows <= 0 || K <= 0 ||
            Kpad < K || ndig <= 0 || ndig > kMaxDigitCount ||
            plane_stride < n_rows * Kpad) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (n_rows > 2147483647LL) return static_cast<int>(cudaErrorInvalidValue);
    i8_dsplit_rows_kernel<<<static_cast<unsigned>(n_rows), 256, 0,
        reinterpret_cast<cudaStream_t>(stream_value)>>>(
        A, lda, n_rows, K, Kpad, ndig, lower_only, digits, plane_stride, scale);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_i8_accumulate(
        uint64_t stream_value, const int* G, int64_t ldg, int64_t naux,
        int64_t used, double weight, int first, int last, const double* sA,
        const double* sB, double* X, int64_t ldx) {
    if (!G || !sA || !sB || !X || ldg < naux || naux <= 0 || used <= 0 ||
            ldx < naux) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int threads = 256;
    i8_accumulate_kernel<<<pb_grid_blocks(naux * used, threads), threads, 0,
        reinterpret_cast<cudaStream_t>(stream_value)>>>(
        G, ldg, naux, used, weight, first, last, sA, sB, X, ldx);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_pb_scatter_stage(
        uint64_t stream_value, const double* source, double* stage,
        const int* block_map, int64_t naux, int64_t slot_base,
        int64_t block_elements) {
    if (!source || !stage || !block_map || naux <= 0 || block_elements <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    pb_scatter_stage_kernel<<<pb_grid_blocks(naux * block_elements, threads),
                              threads, 0, stream>>>(
        source, stage, block_map, naux, slot_base, block_elements);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_pb_blkmax(
        uint64_t stream_value, const double* stage, const int* slot_rank,
        const int* pair_index, const double* symw, double* cprov_row,
        int64_t naux, int64_t nao, int64_t used) {
    if (!stage || !slot_rank || !symw || !cprov_row || naux <= 0 || nao <= 0 ||
            used <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    pb_blkmax_kernel<<<pb_grid_blocks(used * naux, threads), threads, 0,
                       stream>>>(
        stage, slot_rank, pair_index, symw, cprov_row, naux, nao, used);
    if (cudaPeekAtLastError() != cudaSuccess) {
        return static_cast<int>(cudaPeekAtLastError());
    }
    pb_segment_scale_kernel<<<pb_grid_blocks(naux, threads), threads, 0,
                              stream>>>(cprov_row, naux, kStoredDigits);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_pb_quantize(
        uint64_t stream_value, const double* stage, const int* slot_rank,
        const int* pair_index, const double* symw, const double* cprov_row,
        int8_t* digits, int64_t naux, int64_t nao,
        int64_t used, int64_t triangle_elements, int64_t pair_base) {
    if (!stage || !slot_rank || !symw || !cprov_row || !digits ||
            naux <= 0 || nao <= 0 || used <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    pb_quantize_kernel<<<pb_grid_blocks(used * digit_row_stride(naux), threads),
                         threads, 0, stream>>>(
        stage, slot_rank, pair_index, symw, cprov_row, digits, naux,
        nao, used, triangle_elements, pair_base, kStoredDigits);
    return static_cast<int>(cudaPeekAtLastError());
}


extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_pb_finalize_scales(
        uint64_t stream_value, const double* cprov, double* cl, double* scales,
        int64_t nseg, int64_t naux, int64_t nao) {
    if (!cprov || !cl || !scales || nseg <= 0 || naux <= 0 || nao <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    pb_cl_finalize_kernel<<<pb_grid_blocks(naux, threads), threads, 0,
                            stream>>>(cprov, nseg, cl, naux);
    if (cudaPeekAtLastError() != cudaSuccess) {
        return static_cast<int>(cudaPeekAtLastError());
    }
    pb_scales_fill_kernel<<<pb_grid_blocks(naux * nao, threads), threads, 0,
                            stream>>>(cl, scales, naux, nao);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_pb_renorm_block(
        uint64_t stream_value, int8_t* digits, int64_t pair_count,
        int64_t row_stride, int digit_count, const int* blkid,
        int64_t pair_base, const double* cprov, const double* cl,
        int64_t naux, int64_t l_begin, int64_t l_end) {
    if (!digits || !blkid || !cprov || !cl || pair_count <= 0 ||
            row_stride <= 0 || digit_count <= 0 ||
            digit_count > kMaxDigitCount || naux <= 0 ||
            l_begin < 0 || l_end > naux) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (l_end <= l_begin) return static_cast<int>(cudaSuccess);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const int64_t total = pair_count * (l_end - l_begin);
    const unsigned blocks = static_cast<unsigned>(
        (total + threads - 1) / threads);
    pb_renorm_kernel<<<blocks, threads, 0, stream>>>(
        digits, static_cast<long long>(pair_count),
        static_cast<long long>(row_stride), digit_count, blkid,
        static_cast<long long>(pair_base), cprov, cl,
        static_cast<int>(naux), static_cast<int>(l_begin),
        static_cast<int>(l_end));
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_pb_finalize(
        uint64_t stream_value, int8_t* digits, const int* blkid,
        const double* cprov, double* cl, double* scales, int64_t nseg,
        int64_t naux, int64_t nao, int64_t solve_pair_count,
        int64_t triangle_elements, int digit_count) {
    if (!digits || !blkid || !cprov || !cl || !scales || nseg <= 0 ||
            naux <= 0 || nao <= 0 || solve_pair_count <= 0 ||
            digit_count <= 0 || digit_count > kMaxDigitCount) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    pb_cl_finalize_kernel<<<pb_grid_blocks(naux, threads), threads, 0,
                            stream>>>(cprov, nseg, cl, naux);
    if (cudaPeekAtLastError() != cudaSuccess) {
        return static_cast<int>(cudaPeekAtLastError());
    }
    const int64_t renorm_total = solve_pair_count * naux;
    const unsigned renorm_blocks = static_cast<unsigned>(
        (renorm_total + threads - 1) / threads);
    pb_renorm_kernel<<<renorm_blocks, threads, 0, stream>>>(
        digits, static_cast<long long>(solve_pair_count),
        static_cast<long long>(triangle_elements / solve_pair_count),
        digit_count, blkid, 0, cprov, cl, static_cast<int>(naux), 0,
        static_cast<int>(naux));
    if (cudaPeekAtLastError() != cudaSuccess) {
        return static_cast<int>(cudaPeekAtLastError());
    }
    pb_scales_fill_kernel<<<pb_grid_blocks(naux * nao, threads), threads, 0,
                            stream>>>(cl, scales, naux, nao);
    return static_cast<int>(cudaPeekAtLastError());
}

// Per-mu B_ell gather for the non-BDIR (TMA) G1 arm -- the transcription of
// legacy's `muell_bgather4` (`scf_loop._b_ell_gather`): each mu's slice holds
// the coefficient digit codes of *its own* compacted column list, so the TMA
// arm reads B linearly where BDIR gathered it in-kernel.  Layout contract
// (docs A28): `b_ell (nao, 5, njp, kp)` int8 C-contiguous; the source is the
// *transposed* MO plane payload (`column * njp + row`).  A negative map entry
// (screened / analytic padding) contributes exactly 0, mirroring the BDIR
// gather.
// Legacy's access shape (`muell_bgather4`): the source is the *K-major*
// planes, so a fixed (digit, j) row is one `kp`-byte strip that stays in L1
// while a thread gathers along it; the writes go out as `uchar4`.  The first
// version of this kernel read the transposed planes instead and cost 21 ms
// against legacy's 5.9 -- the layout of the source is the whole difference.
__global__ void g1_b_ell_gather_kernel(
        const int8_t* __restrict__ planes_k_major,
        const int* __restrict__ coefficient_indices,
        int8_t* __restrict__ b_ell, int64_t nao, int64_t njp, int64_t kp,
        int64_t b_nu) {
    // `kp` is the **A column extent** (the compacted survivor width) and sizes
    // both the map and `b_ell`; `b_nu` is the source plane's **nu extent**,
    // which stays >= nao because the coefficient digits are nu-indexed.  They
    // were the same number until the compacted-width parity round; aliasing
    // them again would read a wrong row of the source plane.
    const int64_t kp4 = kp / 4;
    const int64_t total = nao * 5 * njp * kp4;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
             threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t k4 = index % kp4;
        int64_t rest = index / kp4;
        const int64_t j = rest % njp;
        rest /= njp;
        const int64_t digit = rest % 5;
        const int64_t mu = rest / 5;

        // `g1_screened_tridir_maps_kernel`); a 0-based read here shifts every
        // column by one AO, which is exactly the class of defect that
        // produced the K rel 1.15 bake this arm was once banned for.
        const int4 columns = reinterpret_cast<const int4*>(
            coefficient_indices + mu * kp)[k4];
        const int8_t* row = planes_k_major + (digit * njp + j) * b_nu;
        uchar4 out;
        out.x = columns.x <= 0 ? 0 : static_cast<unsigned char>(row[columns.x - 1]);
        out.y = columns.y <= 0 ? 0 : static_cast<unsigned char>(row[columns.y - 1]);
        out.z = columns.z <= 0 ? 0 : static_cast<unsigned char>(row[columns.z - 1]);
        out.w = columns.w <= 0 ? 0 : static_cast<unsigned char>(row[columns.w - 1]);
        reinterpret_cast<uchar4*>(
            b_ell + ((mu * 5 + digit) * njp + j) * kp)[k4] = out;
    }
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g1_b_ell_gather(
        uint64_t stream_value, const int8_t* planes_k_major,
        const int* coefficient_indices, int8_t* b_ell, int64_t nao,
        int64_t njp, int64_t kp, int64_t b_nu) {
    if (!planes_k_major || !coefficient_indices || !b_ell || nao <= 0 ||
            njp <= 0 || kp <= 0 || (kp & 3) || b_nu < nao) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    g1_b_ell_gather_kernel<<<pb_grid_blocks(nao * 5 * njp * (kp / 4), threads),
                             threads, 0, stream>>>(
        planes_k_major, coefficient_indices, b_ell, nao, njp, kp, b_nu);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_pb_rowmax_from_digits(
        uint64_t stream_value, const int8_t* digits, const double* cl,
        const int* row_offsets, const int* columns, const int* pair_rank,
        double* rowmax, int64_t naux, int64_t nao,
        int64_t triangle_elements, int64_t row_stride_override,
        int64_t l_begin, int64_t l_count, int accumulate) {
    if (!digits || !cl || !rowmax || naux <= 0 || nao <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    pb_rowmax_from_digits_kernel<<<static_cast<unsigned>(nao), threads, 0,
                                   stream>>>(
        digits, cl, row_offsets, columns, pair_rank, rowmax, naux, nao,
        triangle_elements, row_stride_override, l_begin, l_count, accumulate);
    return static_cast<int>(cudaPeekAtLastError());
}

// The auxiliary Cartesian-to-spherical transform is **block diagonal**: a
// spherical auxiliary function is a combination of the Cartesian functions of
// its own shell and nothing else.  Issuing it as a dense
// `[cart_pair, naux_cart] x [naux_cart, naux]` GEMM therefore does about
// `naux / ncart(shell)` times the necessary work -- measured 781 ms of the
// 829 ms spent transforming at c40h82, against 139 ms for the integral
// evaluation itself.  These two kernels find each spherical function's
// Cartesian span once per build and then multiply only inside it.
//
// The span is read off the transform matrix rather than assumed from the shell
// ordering, so it stays correct whatever `native/src/setup.cpp` does with the
// segmentation.  Skipped terms are exactly `0.0`, so nothing is dropped.
__global__ void aux_c2s_span_kernel(
        const double* __restrict__ transform,
        int2* __restrict__ spans, int64_t naux, int64_t naux_cart) {
    const int64_t q = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (q >= naux) return;
    int64_t begin = naux_cart;
    int64_t end = 0;
    for (int64_t c = 0; c < naux_cart; ++c) {
        if (transform[q + c * naux] != 0.0) {
            if (c < begin) begin = c;
            end = c + 1;
        }
    }
    if (begin > end) { begin = 0; end = 0; }
    spans[q] = make_int2(static_cast<int>(begin), static_cast<int>(end - begin));
}

__global__ void aux_c2s_apply_kernel(
        const double* __restrict__ cartesian,
        const double* __restrict__ transform,
        const int2* __restrict__ spans,
        double* __restrict__ out,
        int64_t cart_pair, int64_t naux) {
    const int64_t element =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t q = static_cast<int64_t>(blockIdx.y);
    if (element >= cart_pair) return;
    const int2 span = spans[q];
    double sum = 0.0;
    for (int step = 0; step < span.y; ++step) {
        const int64_t c = span.x + step;
        sum += cartesian[element + c * cart_pair] * transform[q + c * naux];
    }
    out[element + q * cart_pair] = sum;
}

// The auxiliary metric closes a congruence `M = T M_cart T^T`, and the same
// spans cover it from both sides -- but `aux_c2s_apply_kernel` only contracts
// the *column* index of its input.  This one contracts the row index, so the
// congruence is two span kernels with no transpose between them:
//
//     W = M_cart T^T   aux_c2s_apply_kernel        [naux_cart, naux]
//     M = T W          aux_c2s_apply_left_kernel   [naux, naux]
//
// `M_cart` is symmetric, so `W` is `(T M_cart)^T` and the second product closes
// the congruence exactly.  This replaced two dense DGEMMs that were doing
// `naux/ncart(shell)` times the necessary work for the same reason the block
// transform above was.  Skipped terms are exactly `0.0`.
__global__ void aux_c2s_apply_left_kernel(
        const double* __restrict__ transform,
        const double* __restrict__ input,
        const int2* __restrict__ spans,
        double* __restrict__ out,
        int64_t rows, int64_t columns, int64_t naux) {
    const int64_t column =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t q = static_cast<int64_t>(blockIdx.y);
    if (column >= columns) return;
    const int2 span = spans[q];
    double sum = 0.0;
    for (int step = 0; step < span.y; ++step) {
        const int64_t c = span.x + step;
        sum += transform[q + c * naux] * input[c + column * rows];
    }
    out[q + column * naux] = sum;
}

// Legacy evaluates its auxiliary metric in the original Cartesian order,
// applies the ordinary PySCF C2S matrix with two dense GEMMs, and only then
// permutes both spherical axes into VHFOpt's sorted order.  The native plan's
// transform has sorted Cartesian rows but original spherical columns and uses
// normalized="sp" (identity s/p blocks).  This one pass turns it into the
// exactly equivalent matrix needed by those GEMMs:
//
//   T_metric[sorted_cart, sorted_sph]
//       = D_sp[sorted_cart]
//         * T_plan[sorted_cart, original_sph[sorted_sph]]
//
// For s/p, multiplying the identity by D_sp materialises the same constants
// as gto.cart2sph(); for l>=2 the scale is exactly 1.  Keeping normalization in
// T, rather than multiplying the integral inside the MD kernel, also preserves
// legacy's floating-point operation order.
__global__ void metric_transform_legacy_kernel(
        const double* __restrict__ source,
        const int* __restrict__ sorted_to_original,
        const double* __restrict__ row_scale,
        double* __restrict__ destination,
        int64_t naux_cart, int64_t naux) {
    const int64_t total = naux_cart * naux;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
             threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t row = index / naux;
        const int64_t sorted_column = index - row * naux;
        const int original_column = sorted_to_original[sorted_column];
        destination[index] = row_scale[row] *
            source[row * naux + original_column];
    }
}

// Copy a row-major lower triangle into row-major upper.  Before a generic
// column-major LOWER POTRF this makes that solver consume the selected row
// lower.  After legacy's column-major UPPER POTRF it converts the row-view L
// into the in-place column-major L layout consumed by TRSM.
__global__ void symmetrize_lower_to_upper_kernel(
        double* __restrict__ matrix, int64_t size) {
    const int64_t total = size * size;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
             threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t row = index / size;
        const int64_t column = index - row * size;
        if (row < column) matrix[index] = matrix[column * size + row];
    }
}

// ---- Symmetric rank-1 scale (INT8_SYMSCALE), transcribed from legacy -------
//
// Legacy does not quantise B directly.  It first finds a rank-1 max-plus
// diagonal similarity `A ~ W A~ W`, `W = diag(w)`, quantises `A~` with a
// per-auxiliary scale `c_l`, and undoes the transform at the engine boundary
// (`int8_scf/gpu_setup.py:377-410`, `int8_scf/engine.py:95-126`):
//
//     Ssc[l,mu] = max_nu |A[l,mu,nu]| / 127
//     c_l = max_mu Ssc                                  (u = 1)
//     repeat 4x:  u_mu = max_l (Ssc / c_l) ;  c_l = max_mu (Ssc / u_mu)
//     w = sqrt(u) ;  y = (A / (w_mu w_nu)) / c_l
//

// auxiliary slab.  That makes the step constant across the slab where legacy's
// is tight per (mu,nu), so a row whose max is 1e-k of the slab max carried 1e+k
// more absolute truncation error -- and that dynamic range widens with the
// molecule.  `symw`/`c_l` did not exist anywhere in `native/src`; `sym_scale`
// appeared only as an ABI descriptor the build *rejects*.
__global__ void symscale_row_max_triangle_kernel(
        const double* __restrict__ triangle, double* __restrict__ row_scale,
        int64_t naux, int64_t nao, int64_t pair_count,
        const int* __restrict__ pair_rank) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= naux * nao) return;
    const int64_t p = row / nao;
    const int64_t mu = row - p * nao;
    const double* base = triangle + p * pair_count;
    const int64_t lower = mu * (mu + 1) / 2;
    double maximum = 0.0;
    for (int64_t nu = threadIdx.x; nu < nao; nu += blockDim.x) {
        const double value = triangle_element(
            base, pair_rank, nu <= mu ? lower + nu : nu * (nu + 1) / 2 + mu);
        maximum = fmax(maximum, fabs(value));
    }
    for (int offset = 16; offset; offset >>= 1) {
        maximum = fmax(maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    __shared__ double warp_maximum[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_maximum[warp] = maximum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double total = 0.0;
        const int warps = (blockDim.x + 31) >> 5;
        for (int index = 0; index < warps; ++index) {
            total = fmax(total, warp_maximum[index]);
        }
        // The 1e-300 floor is legacy's (`gpu_setup.py`, `Ssc` clamp): an empty
        // row must not produce a zero divisor in the sweeps below.
        row_scale[p * nao + mu] = r39_pow2_ceil(base256_msb_scale(total, kStoredDigits));
    }
}

// Same quantity from the dense [P, mu, nu] layout, so the caller-supplied-B
// build entries get the identical preconditioner.  Legacy applies it always --
// `INT8_SYMSCALE` is forced on in `int8_scf/params.py:77` -- while native used
// to skip it whenever the caller handed over B.
__global__ void symscale_row_max_dense_kernel(
        const double* __restrict__ b, double* __restrict__ row_scale,
        int64_t naux, int64_t nao) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= naux * nao) return;
    const double* source = b + row * nao;
    double maximum = 0.0;
    for (int64_t nu = threadIdx.x; nu < nao; nu += blockDim.x) {
        maximum = fmax(maximum, fabs(source[nu]));
    }
    for (int offset = 16; offset; offset >>= 1) {
        maximum = fmax(maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    __shared__ double warp_maximum[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_maximum[warp] = maximum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double total = 0.0;
        const int warps = (blockDim.x + 31) >> 5;
        for (int index = 0; index < warps; ++index) {
            total = fmax(total, warp_maximum[index]);
        }
        row_scale[row] = r39_pow2_ceil(base256_msb_scale(total, kStoredDigits));
    }
}

// c_l = max_mu (Ssc[l,mu] / u_mu).  `u` may be null for the initial pass.
__global__ void symscale_reduce_c_kernel(
        const double* __restrict__ row_scale, const double* __restrict__ u,
        double* __restrict__ c, int64_t naux, int64_t nao) {
    const int64_t p = static_cast<int64_t>(blockIdx.x);
    if (p >= naux) return;
    const double* row = row_scale + p * nao;
    double maximum = 0.0;
    for (int64_t mu = threadIdx.x; mu < nao; mu += blockDim.x) {
        const double value = u ? row[mu] / u[mu] : row[mu];
        maximum = fmax(maximum, value);
    }
    for (int offset = 16; offset; offset >>= 1) {
        maximum = fmax(maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    __shared__ double warp_maximum[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_maximum[warp] = maximum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double total = 0.0;
        const int warps = (blockDim.x + 31) >> 5;
        for (int index = 0; index < warps; ++index) {
            total = fmax(total, warp_maximum[index]);
        }
        c[p] = fmax(total, base256_msb_scale(0.0, kStoredDigits));
    }
}

// u_mu = max_l (Ssc[l,mu] / c_l).
__global__ void symscale_reduce_u_kernel(
        const double* __restrict__ row_scale, const double* __restrict__ c,
        double* __restrict__ u, int64_t naux, int64_t nao) {
    const int64_t mu = static_cast<int64_t>(blockIdx.x);
    if (mu >= nao) return;
    double maximum = 0.0;
    for (int64_t p = threadIdx.x; p < naux; p += blockDim.x) {
        maximum = fmax(maximum, row_scale[p * nao + mu] / c[p]);
    }
    for (int offset = 16; offset; offset >>= 1) {
        maximum = fmax(maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    __shared__ double warp_maximum[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_maximum[warp] = maximum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double total = 0.0;
        const int warps = (blockDim.x + 31) >> 5;
        for (int index = 0; index < warps; ++index) {
            total = fmax(total, warp_maximum[index]);
        }
        u[mu] = fmax(total, 1e-300);
    }
}

__global__ void symscale_finish_kernel(const double* __restrict__ u,
                                       double* __restrict__ w, int64_t nao) {
    const int64_t mu = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (mu >= nao) return;
    w[mu] = sqrt(u[mu]);
}

// `scales[p*nao+mu] = c_l[p]` -- still mu-invariant, so the storage layout and
// the mu-major transpose downstream are unchanged.
__global__ void symscale_broadcast_kernel(const double* __restrict__ c,
                                          double* __restrict__ scales,
                                          int64_t naux, int64_t nao) {
    const int64_t index =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= naux * nao) return;
    scales[index] = c[index / nao];
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_symmetric_rank1_scale(
        uint64_t stream_value, const double* source, double* row_scale,
        double* c, double* u, double* w, double* scales,
        int64_t naux, int64_t nao, int sweeps, int triangle_layout,
        const int* pair_rank, int64_t solve_pair_count) {
    if (!source || !row_scale || !c || !u || !w || !scales ||
            naux <= 0 || nao <= 0 || naux * nao > 0x7fffffffLL) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    const int64_t pair_count = nao * (nao + 1) / 2;
    constexpr int threads = 256;
    if (triangle_layout) {
        symscale_row_max_triangle_kernel<<<
            static_cast<unsigned>(naux * nao), threads, 0, stream>>>(
            source, row_scale, naux, nao,
            solve_pair_count > 0 ? solve_pair_count : pair_count, pair_rank);
    } else {
        symscale_row_max_dense_kernel<<<
            static_cast<unsigned>(naux * nao), threads, 0, stream>>>(
            source, row_scale, naux, nao);
    }
    cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    symscale_reduce_c_kernel<<<static_cast<unsigned>(naux), threads, 0,
                               stream>>>(row_scale, nullptr, c, naux, nao);
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        symscale_reduce_u_kernel<<<static_cast<unsigned>(nao), threads, 0,
                                   stream>>>(row_scale, c, u, naux, nao);
        symscale_reduce_c_kernel<<<static_cast<unsigned>(naux), threads, 0,
                                   stream>>>(row_scale, u, c, naux, nao);
    }
    symscale_finish_kernel<<<
        static_cast<unsigned>((nao + threads - 1) / threads), threads, 0,
        stream>>>(u, w, nao);
    symscale_broadcast_kernel<<<
        static_cast<unsigned>((naux * nao + threads - 1) / threads), threads, 0,
        stream>>>(c, scales, naux, nao);
    return static_cast<int>(cudaPeekAtLastError());
}

// Boundary of the rank-1 transform.  The digits encode `A~ = A/(w_mu w_nu)`,
// so the engine sees `dm~ = W dm W` and `C~ = W C` going in and its output is
// `K~`/`J~`, which come back as `W K~ W` (`int8_scf/engine.py:100-126`).
__global__ void symscale_apply_2d_kernel(
        const double* __restrict__ input, const double* __restrict__ w,
        double* __restrict__ output, int64_t nspin, int64_t nao) {
    const int64_t total = nspin * nao * nao;
    // The wrapper deliberately caps grid.x at 65535.  A one-shot index left
    // the tail unwritten as soon as nao^2 needed more blocks (first at
    // nao=4096 with two spins, or nao=4097 with one).  The uninitialised DM
    // tail then contaminated every row of the following GEMM.  Keep the cap
    // for portable launch geometry and cover the runtime extent by striding.
    for (int64_t index =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t within = index % (nao * nao);
        const int64_t row = within / nao;
        const int64_t column = within - row * nao;
        output[index] = input[index] * w[row] * w[column];
    }
}

__global__ void symscale_apply_rows_kernel(
        const double* __restrict__ input, const double* __restrict__ w,
        double* __restrict__ output, int64_t nspin, int64_t nao,
        int64_t columns) {
    const int64_t total = nspin * nao * columns;
    for (int64_t index =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t within = index % (nao * columns);
        output[index] = input[index] * w[within / columns];
    }
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_symscale_apply_2d(
        uint64_t stream_value, const double* input, const double* w,
        double* output, int64_t nspin, int64_t nao) {
    if (!input || !w || !output || nspin <= 0 || nao <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int threads = 256;
    const int64_t total = nspin * nao * nao;
    const unsigned blocks = static_cast<unsigned>(
        std::min<int64_t>(65535, (total + threads - 1) / threads));
    symscale_apply_2d_kernel<<<blocks, threads, 0,
                               reinterpret_cast<cudaStream_t>(stream_value)>>>(
        input, w, output, nspin, nao);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_symscale_apply_rows(
        uint64_t stream_value, const double* input, const double* w,
        double* output, int64_t nspin, int64_t nao, int64_t columns) {
    if (!input || !w || !output || nspin <= 0 || nao <= 0 || columns <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int threads = 256;
    const int64_t total = nspin * nao * columns;
    const unsigned blocks = static_cast<unsigned>(
        std::min<int64_t>(65535, (total + threads - 1) / threads));
    symscale_apply_rows_kernel<<<blocks, threads, 0,
                                 reinterpret_cast<cudaStream_t>(stream_value)>>>(
        input, w, output, nspin, nao, columns);
    return static_cast<int>(cudaPeekAtLastError());
}

// Pack an eigendecomposition into the coefficient layout the tagged K path
// already consumes: row-major `[nao, stride]`, occupied-first, with `sqrt(w)`
// folded in so `D = C C^T` exactly.  cuSOLVER returns ascending eigenvalues and
// column-major eigenvectors, so this is a transpose, a gather of the positive
// tail and a scale in one pass.
__global__ void density_factor_pack_kernel(
        const double* __restrict__ vectors,
        const double* __restrict__ values,
        double* __restrict__ coefficients,
        int64_t nao, int64_t stride, int64_t first, int64_t rank) {
    const int64_t column = static_cast<int64_t>(blockIdx.x) * blockDim.x +
        threadIdx.x;
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    if (column >= stride || row >= nao) return;
    double value = 0.0;
    if (column < rank) {
        const int64_t index = first + column;
        value = vectors[row + index * nao] * sqrt(values[index]);
    }
    coefficients[row * stride + column] = value;
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_pack_density_factor(
        uint64_t stream_value, const double* vectors, const double* values,
        double* coefficients, int64_t nao, int64_t stride, int64_t first,
        int64_t rank) {
    if (!vectors || !values || !coefficients || nao <= 0 || stride <= 0 ||
            first < 0 || rank < 0 || first + rank > nao || rank > stride ||
            nao > 65535) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int threads = 128;
    const dim3 blocks(static_cast<unsigned>((stride + threads - 1) / threads),
                      static_cast<unsigned>(nao));
    density_factor_pack_kernel<<<blocks, threads, 0,
                                 reinterpret_cast<cudaStream_t>(stream_value)>>>(
        vectors, values, coefficients, nao, stride, first, rank);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_aux_c2s_spans(
        uint64_t stream_value, const double* transform, int* spans,
        int64_t naux, int64_t naux_cart) {
    if (!transform || !spans || naux <= 0 || naux_cart <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int threads = 128;
    aux_c2s_span_kernel<<<static_cast<unsigned>((naux + threads - 1) / threads),
                          threads, 0,
                          reinterpret_cast<cudaStream_t>(stream_value)>>>(
        transform, reinterpret_cast<int2*>(spans), naux, naux_cart);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_aux_c2s_apply(
        uint64_t stream_value, const double* cartesian, const double* transform,
        const int* spans, double* out, int64_t cart_pair, int64_t naux) {
    if (!cartesian || !transform || !spans || !out || cart_pair <= 0 ||
            naux <= 0 || naux > 65535) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int threads = 128;
    const dim3 blocks(
        static_cast<unsigned>((cart_pair + threads - 1) / threads),
        static_cast<unsigned>(naux));
    aux_c2s_apply_kernel<<<blocks, threads, 0,
                           reinterpret_cast<cudaStream_t>(stream_value)>>>(
        cartesian, transform, reinterpret_cast<const int2*>(spans), out,
        cart_pair, naux);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_aux_c2s_apply_left(
        uint64_t stream_value, const double* transform, const double* input,
        const int* spans, double* out, int64_t rows, int64_t columns,
        int64_t naux) {
    if (!transform || !input || !spans || !out || rows <= 0 || columns <= 0 ||
            naux <= 0 || naux > 65535) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int threads = 128;
    const dim3 blocks(
        static_cast<unsigned>((columns + threads - 1) / threads),
        static_cast<unsigned>(naux));
    aux_c2s_apply_left_kernel<<<blocks, threads, 0,
                                reinterpret_cast<cudaStream_t>(stream_value)>>>(
        transform, input, reinterpret_cast<const int2*>(spans), out,
        rows, columns, naux);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_metric_transform_legacy(
        uint64_t stream_value, const double* source,
        const int* sorted_to_original, const double* row_scale,
        double* destination, int64_t naux_cart, int64_t naux) {
    if (!source || !sorted_to_original || !row_scale || !destination ||
            naux_cart <= 0 || naux <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int threads = 256;
    const int64_t total = naux_cart * naux;
    const int64_t wanted = (total + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
    metric_transform_legacy_kernel<<<blocks, threads, 0,
        reinterpret_cast<cudaStream_t>(stream_value)>>>(
        source, sorted_to_original, row_scale, destination, naux_cart, naux);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_symmetrize_lower_to_upper(
        uint64_t stream_value, double* matrix, int64_t size) {
    if (!matrix || size <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int threads = 256;
    const int64_t total = size * size;
    const int64_t wanted = (total + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
    symmetrize_lower_to_upper_kernel<<<blocks, threads, 0,
        reinterpret_cast<cudaStream_t>(stream_value)>>>(matrix, size);
    return static_cast<int>(cudaPeekAtLastError());
}

// `aux_transform` carries two things at once: the Cartesian-to-spherical
// coefficients and the sorted->original auxiliary permutation (`_sort_segmented`
// permutes the matrix rows only, so the columns still address original PySCF
// auxiliary indices).  Transcribing the c2s shell-locally therefore needs the
// permutation split out and applied afterwards -- writing the group-contiguous
// result straight out is off by that permutation, measured J/K relative 1e6.
__global__ void permute_rows_kernel(
        const double* __restrict__ source, double* __restrict__ destination,
        const int* __restrict__ permutation, int64_t rows, int64_t stride) {
    const int64_t total = rows * stride;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t row = index / stride;
        const int64_t column = index - row * stride;
        destination[static_cast<int64_t>(permutation[row]) * stride + column] =
            source[index];
    }
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_permute_rows(
        uint64_t stream_value, const double* source, double* destination,
        const int* permutation, int64_t rows, int64_t stride) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const int64_t total = rows * stride;
    const int64_t wanted = (total + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
    permute_rows_kernel<<<blocks, threads, 0, stream>>>(
        source, destination, permutation, rows, stride);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_scatter_int3c_block_triangle(
        uint64_t stream_value, const double* source, double* destination,
        const int* ao_order, const int* pair_rank, int64_t naux, int64_t nao,
        int64_t solve_pair_count, int i0, int j0, int ni, int nj, int mirror) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const int64_t total = naux * static_cast<int64_t>(ni) * nj;
    const int64_t wanted = (total + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
    scatter_int3c_block_triangle_kernel<<<blocks, threads, 0, stream>>>(
        source, destination, ao_order, pair_rank, naux,
        solve_pair_count > 0 ? solve_pair_count : nao * (nao + 1) / 2,
        i0, j0, ni, nj, mirror);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_digit_split_rows(
        uint64_t stream_value, const double* input, int8_t* digits,
        double* scales, int64_t n_rows, int64_t width,
        int64_t padded_width, int64_t input_row_stride,
        int64_t digit_row_stride, int64_t digit_plane_stride,
        int digit_count) {
    if (!input || !digits || !scales || n_rows <= 0 || width <= 0 ||
            padded_width < width || input_row_stride < width ||
            digit_row_stride < padded_width ||
            digit_row_stride > INT64_MAX / n_rows ||
            digit_plane_stride < n_rows * digit_row_stride ||
            digit_count <= 0 || digit_count > kMaxDigitCount ||
            n_rows > 0x7fffffffLL) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    digit_split_rows_kernel<<<static_cast<unsigned>(n_rows), threads, 0,
                              stream>>>(
        input, digits, scales, n_rows, width, padded_width,
        input_row_stride, digit_row_stride, digit_plane_stride,
        digit_count, nullptr, width);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_prepare_g1_a(
        uint64_t stream_value, const double* input, int8_t* digits,
        double* scales, double* rowmax, int naux, int nao,
        int n_i_pad, int kp, const double* symw) {
    const int64_t n_rows = static_cast<int64_t>(naux) * nao;
    if (!input || !digits || !scales || !rowmax || naux <= 0 || nao <= 0 ||
            n_i_pad < n_rows || (n_i_pad % 128) != 0 || kp < nao ||
            (kp % 128) != 0 || n_rows > 0x7fffffffLL) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    const size_t digit_bytes = static_cast<size_t>(5) * n_i_pad * kp;
    cudaError_t status = cudaMemsetAsync(digits, 0, digit_bytes, stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    status = cudaMemsetAsync(scales, 0,
                             static_cast<size_t>(n_i_pad) * sizeof(double),
                             stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    status = cudaMemsetAsync(rowmax, 0,
                             static_cast<size_t>(nao) * sizeof(double), stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    constexpr int threads = 256;
    digit_split_rows_kernel<<<static_cast<unsigned>(n_rows), threads, 0,
                              stream>>>(
        input, digits, scales, n_rows, nao, kp, nao, kp,
        static_cast<int64_t>(n_i_pad) * kp, 5, symw, nao);
    status = cudaPeekAtLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    g1_row_norm_max_kernel<<<static_cast<unsigned>(n_rows), threads, 0,
                             stream>>>(input, symw, rowmax, n_rows, nao, nao,
                                       nao);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_prepare_g1_rowmax(
        uint64_t stream_value, const double* input, const double* symw,
        double* rowmax, int naux, int nao) {
    const int64_t n_rows = static_cast<int64_t>(naux) * nao;
    if (!input || !rowmax || naux <= 0 || nao <= 0 ||
            n_rows > 0x7fffffffLL) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    cudaError_t status = cudaMemsetAsync(
        rowmax, 0, static_cast<size_t>(nao) * sizeof(double), stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    constexpr int threads = 256;
    g1_row_norm_max_kernel<<<static_cast<unsigned>(n_rows), threads, 0,
                             stream>>>(input, symw, rowmax, n_rows, nao, nao,
                                       nao);
    return static_cast<int>(cudaPeekAtLastError());
}

// Same quantity as `g1_row_norm_max_kernel` -- `rowmax[mu] = max_p ||B[p,mu,:]||`
// -- read out of the packed triangle, where a mu row is a contiguous run for
// `nu <= mu` and a strided walk above it.
__global__ void g1_row_norm_max_triangle_kernel(
        const double* __restrict__ triangle,
        const double* __restrict__ symw,
        double* __restrict__ rowmax,
        int64_t naux, int64_t nao, int64_t pair_count,
        const int* __restrict__ pair_rank) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= naux * nao) return;
    const int64_t p = row / nao;
    const int64_t mu = row - p * nao;
    const double* base = triangle + p * pair_count;
    const int64_t lower = mu * (mu + 1) / 2;
    double square_sum = 0.0;
    for (int64_t nu = threadIdx.x; nu < nao; nu += blockDim.x) {
        double value = triangle_element(
            base, pair_rank, nu <= mu ? lower + nu : nu * (nu + 1) / 2 + mu);
        // The a-priori bound has to be taken on the same tensor the digits

        if (symw) value /= symw[mu] * symw[nu];
        square_sum += value * value;
    }
    __shared__ double warp_values[8];
    const double total = block_sum(square_sum, warp_values);
    if (threadIdx.x == 0) {
        atomic_max_nonnegative(rowmax + mu, sqrt(total));
    }
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_prepare_g1_rowmax_triangle(
        uint64_t stream_value, const double* triangle, const double* symw,
        double* rowmax, int naux, int nao,
        const int* pair_rank, int64_t solve_pair_count) {
    const int64_t n_rows = static_cast<int64_t>(naux) * nao;
    if (!triangle || !rowmax || naux <= 0 || nao <= 0 ||
            n_rows > 0x7fffffffLL) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    cudaError_t status = cudaMemsetAsync(
        rowmax, 0, static_cast<size_t>(nao) * sizeof(double), stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    constexpr int threads = 256;
    g1_row_norm_max_triangle_kernel<<<static_cast<unsigned>(n_rows), threads, 0,
                                      stream>>>(
        triangle, symw, rowmax, naux, nao,
        solve_pair_count > 0 ? solve_pair_count
                             : static_cast<int64_t>(nao) * (nao + 1) / 2,
        pair_rank);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_prepare_g1_dense_tridir_maps(
        uint64_t stream_value, int* pair_ids, int* coefficient_indices,
        int nao, int kp, const int* pair_rank) {
    if (!pair_ids || !coefficient_indices || nao <= 0 || kp < nao ||
            kp > 0x7fffffff / nao) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int threads = 256;
    const int64_t total = static_cast<int64_t>(nao) * kp;
    const unsigned blocks = static_cast<unsigned>(
        std::min<int64_t>(65535, (total + threads - 1) / threads));
    g1_dense_tridir_maps_kernel<<<blocks, threads, 0,
                                  reinterpret_cast<cudaStream_t>(stream_value)>>>(
        pair_ids, coefficient_indices, nao, kp, pair_rank);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_prepare_g1_screened_tridir_maps(
        uint64_t stream_value, const int* row_offsets, const int* columns,
        int* pair_ids, int* coefficient_indices, int nao, int kp,
        const int* pair_rank) {

    //    w-th **survivor**, so `kp` only has to cover `max_mu k_eff` -- that is
    //    legacy's `W_max = bucket_w(pad128(max k_eff))` and refusing `kp < nao`
    //    here is what kept native running a 1.07-2.50x wider A.  The caller owns
    //    that contract (`core.cpp` walks `row_offsets` for the widest row before
    //    it narrows); a kp below it would drop survivors silently, so it is not
    //    checkable from here without a device round trip.
    if (!row_offsets || !columns || !pair_ids || !coefficient_indices ||
            nao <= 0 || kp <= 0 || kp > 0x7fffffff / nao) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int threads = 256;
    const int64_t total = static_cast<int64_t>(nao) * kp;
    const unsigned blocks = static_cast<unsigned>(
        std::min<int64_t>(65535, (total + threads - 1) / threads));
    g1_screened_tridir_maps_kernel<<<blocks, threads, 0,
                                     reinterpret_cast<cudaStream_t>(stream_value)>>>(
        row_offsets, columns, pair_ids, coefficient_indices, nao, kp,
        pair_rank);
    return static_cast<int>(cudaPeekAtLastError());
}

// `scale_occupied_columns_kernel`: C̃[:, j] = C[:, j] * sqrt(occ[j]).
//


__global__ void scale_occupied_columns_kernel(
        const double* __restrict__ input, const double* __restrict__ occupations,
        double* __restrict__ output, int64_t nao, int64_t columns,
        int64_t live) {
    const int64_t total = nao * columns;
    for (int64_t index =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t column = index % columns;
        output[index] = column < live && occupations[column] > 0.0
            ? input[index] * sqrt(occupations[column])
            : 0.0;
    }
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_scale_occupied_columns(
        uint64_t stream_value, const double* input, const double* occupations,
        double* output, int64_t nao, int64_t columns, int64_t live) {
    if (!input || !occupations || !output || nao <= 0 || columns <= 0 ||
            live <= 0 || live > columns || columns > nao) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int threads = 256;
    const int64_t total = nao * columns;
    const unsigned blocks = static_cast<unsigned>(
        std::min<int64_t>(65535, (total + threads - 1) / threads));
    scale_occupied_columns_kernel<<<blocks, threads, 0,
                                    reinterpret_cast<cudaStream_t>(stream_value)>>>(
        input, occupations, output, nao, columns, live);
    return static_cast<int>(cudaPeekAtLastError());
}

// Pack selected source columns in their original order while applying the
// occupation weight after symscale.  The selection itself is owned by C++ and
// the copy is a native CUDA launch; Python never reduces or gathers tags.
__global__ void gather_scale_occupied_columns_kernel(
        const double* __restrict__ input, const double* __restrict__ occupations,
        const int* __restrict__ selected, double* __restrict__ output,
        int64_t nao, int64_t input_columns, int64_t output_stride,
        int64_t live) {
    const int64_t total = nao * live;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t out_column = index % live;
        const int64_t row = index / live;
        const int source_column = selected[out_column];
        output[row * output_stride + out_column] =
            input[row * input_columns + source_column] *
            sqrt(occupations[source_column]);
    }
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_gather_scale_occupied_columns(
        uint64_t stream_value, const double* input, const double* occupations,
        const int* selected, double* output, int64_t nao, int64_t input_columns,
        int64_t output_stride, int64_t live) {
    if (!input || !occupations || !selected || !output || nao <= 0 ||
            input_columns <= 0 || input_columns > nao || output_stride < live ||
            output_stride > nao || live <= 0 || live > input_columns) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int threads = 256;
    const int64_t total = nao * live;
    const unsigned blocks = static_cast<unsigned>(
        std::min<int64_t>(65535, (total + threads - 1) / threads));
    gather_scale_occupied_columns_kernel<<<blocks, threads, 0,
        reinterpret_cast<cudaStream_t>(stream_value)>>>(
            input, occupations, selected, output, nao, input_columns,
            output_stride, live);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_prepare_g1_b_base(
        uint64_t stream_value, const double* coefficient,
        int8_t* digits, double* scales, const double* rowmax,
        double* base, double* maximum_norm, int nao, int nocc,
        int coefficient_stride, int njp, int kp, int naop, double multiplier,
        const double* occupations) {
    if (!coefficient || !digits || !scales || !rowmax || !base ||
            !maximum_norm || nao <= 0 || nocc <= 0 ||
            coefficient_stride < nocc || coefficient_stride > nao || nocc > njp ||
            njp <= 0 || kp < nao || naop < nao ||
            (naop % 128) != 0 || !isfinite(multiplier) || multiplier <= 0.0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    const size_t digit_bytes = static_cast<size_t>(5) * njp * kp;
    cudaError_t status = cudaMemsetAsync(digits, 0, digit_bytes, stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    status = cudaMemsetAsync(scales, 0,
                             static_cast<size_t>(njp) * sizeof(double), stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    status = cudaMemsetAsync(maximum_norm, 0, sizeof(double), stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    constexpr int threads = 256;
    g1_coefficient_split_kernel<<<static_cast<unsigned>(nocc), threads, 0,
                                  stream>>>(
        coefficient, digits, scales, maximum_norm, nao, nocc,
        coefficient_stride, njp, kp, multiplier, 0, occupations);
    status = cudaPeekAtLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    const int blocks = std::min(65535, (naop + threads - 1) / threads);
    g1_output_base_kernel<<<blocks, threads, 0, stream>>>(
        rowmax, maximum_norm, base, nao, naop);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_prepare_g1_b_base_transposed(
        uint64_t stream_value, const double* coefficient,
        int8_t* digits, double* scales, const double* rowmax,
        double* base, double* maximum_norm, int nao, int nocc,
        int coefficient_stride, int njp, int kp, int naop, double multiplier,
        const double* occupations) {
    if (!coefficient || !digits || !scales || !rowmax || !base ||
            !maximum_norm || nao <= 0 || nocc <= 0 ||
            coefficient_stride < nocc || coefficient_stride > nao || nocc > njp ||
            njp <= 0 || kp < nao || naop < nao ||
            (naop % 128) != 0 || !isfinite(multiplier) || multiplier <= 0.0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    const size_t digit_bytes = static_cast<size_t>(5) * njp * kp;
    cudaError_t status = cudaMemsetAsync(digits, 0, digit_bytes, stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    status = cudaMemsetAsync(scales, 0,
                             static_cast<size_t>(njp) * sizeof(double), stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    status = cudaMemsetAsync(maximum_norm, 0, sizeof(double), stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    constexpr int threads = 256;
    g1_coefficient_split_kernel<<<static_cast<unsigned>(nocc), threads, 0,
                                  stream>>>(
        coefficient, digits, scales, maximum_norm, nao, nocc,
        coefficient_stride, njp, kp, multiplier, 1, occupations);
    status = cudaPeekAtLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    const int blocks = std::min(65535, (naop + threads - 1) / threads);
    g1_output_base_kernel<<<blocks, threads, 0, stream>>>(
        rowmax, maximum_norm, base, nao, naop);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_transpose_digit_scales(
        uint64_t stream_value, const double* scales_p_mu,
        double* scales_mu_p, int64_t naux, int64_t nao, int l_block) {
    if (!scales_p_mu || !scales_mu_p || naux <= 0 || nao <= 0 ||
            l_block < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const int64_t extent = scale_row_stride(naux);
    const int64_t storage_total = nao * extent;
    cudaError_t status = cudaMemsetAsync(
        scales_mu_p, 0,
        static_cast<size_t>(storage_total) * sizeof(double), stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    const int64_t total = naux * nao;
    const int64_t wanted = (total + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
    transpose_digit_scales_kernel<<<blocks, threads, 0, stream>>>(
        scales_p_mu, scales_mu_p, naux, nao, l_block);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_untranspose_digit_scales(
        uint64_t stream_value, const double* scales_mu_p,
        double* scales_p_mu, int64_t naux, int64_t nao, int l_block) {
    if (!scales_mu_p || !scales_p_mu || naux <= 0 || nao <= 0 ||
            l_block < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const int64_t total = naux * nao;
    const int64_t wanted = (total + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
    untranspose_digit_scales_kernel<<<blocks, threads, 0, stream>>>(
        scales_mu_p, scales_p_mu, naux, nao, l_block);
    return static_cast<int>(cudaPeekAtLastError());
}


//

__global__ void gather_digit_lblock_kernel(
        const int8_t* __restrict__ digits,
        int8_t* __restrict__ block_digits,
        int64_t pair_count, int64_t row_stride, int64_t l_begin,
        int64_t span, int planes) {
    const int64_t total = static_cast<int64_t>(planes) * pair_count * span;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
             threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t l = index % span;
        const int64_t rest = index / span;
        const int64_t pair = rest % pair_count;
        const int64_t plane = rest / pair_count;
        const int64_t source =
            (plane * pair_count + pair) * row_stride + l_begin + l;
        block_digits[index] = digits[source];
    }
}


__global__ void scatter_digit_lblock_kernel(
        const int8_t* __restrict__ block_digits,
        int8_t* __restrict__ digits,
        int64_t pair_count, int64_t row_stride, int64_t l_begin,
        int64_t span, int planes) {
    const int64_t total = static_cast<int64_t>(planes) * pair_count * span;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
             threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t l = index % span;
        const int64_t rest = index / span;
        const int64_t pair = rest % pair_count;
        const int64_t plane = rest / pair_count;
        digits[(plane * pair_count + pair) * row_stride + l_begin + l] =
            block_digits[index];
    }
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_scatter_digit_lblock(
        uint64_t stream_value, const int8_t* block_digits, int8_t* digits,
        int64_t pair_count, int64_t row_stride, int64_t l_begin,
        int64_t span, int planes) {
    if (!digits || !block_digits || pair_count <= 0 || row_stride <= 0 ||
            l_begin < 0 || span <= 0 || planes <= 0 ||
            l_begin + span > row_stride) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const int64_t total = static_cast<int64_t>(planes) * pair_count * span;
    const int64_t wanted = (total + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(
        wanted < 65535 ? wanted : 65535);
    scatter_digit_lblock_kernel<<<blocks, threads, 0, stream>>>(
        block_digits, digits, pair_count, row_stride, l_begin, span, planes);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_gather_digit_lblock(
        uint64_t stream_value, const int8_t* digits, int8_t* block_digits,
        int64_t pair_count, int64_t row_stride, int64_t l_begin,
        int64_t span, int planes) {
    if (!digits || !block_digits || pair_count <= 0 || row_stride <= 0 ||
            l_begin < 0 || span <= 0 || planes <= 0 ||
            l_begin + span > row_stride) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const int64_t total = static_cast<int64_t>(planes) * pair_count * span;
    const int64_t wanted = (total + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(
        wanted < 65535 ? wanted : 65535);
    gather_digit_lblock_kernel<<<blocks, threads, 0, stream>>>(
        digits, block_digits, pair_count, row_stride, l_begin, span, planes);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_gather_digit_scale_block(
        uint64_t stream_value, const double* scales_mu_p,
        double* block_scales_mu_p, int64_t naux, int64_t nao,
        int l_begin, int l_block) {
    if (!scales_mu_p || !block_scales_mu_p || naux <= 0 || nao <= 0 ||
            l_begin < 0 || l_begin >= naux || l_block <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const int64_t total = nao * scale_row_stride(l_block);
    const int64_t wanted = (total + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(
        wanted < 65535 ? wanted : 65535);
    gather_digit_scale_block_kernel<<<blocks, threads, 0, stream>>>(
        scales_mu_p, block_scales_mu_p, naux, nao, l_begin, l_block);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_expand_b_digits(
        uint64_t stream_value, const int8_t* digits, const double* scales,
        double* b_mu_p_r, int64_t naux, int64_t nao) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    // Padded plane stride: the gather needs a 128-aligned auxiliary row.
    const int64_t triangle_elements =
        digit_row_stride(naux) * nao * (nao + 1) / 2;
    const int64_t wanted = (triangle_elements + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
    expand_b_digits_kernel<<<blocks, threads, 0, stream>>>(
        digits, scales, b_mu_p_r, naux, nao, triangle_elements,
        kStoredDigits);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_digit_j(
        uint64_t stream_value, const int8_t* digits, const double* scales,
        const double* dm, double* partial, double* gamma, double* vj,
        int naux, int nao, int nspin, int l_block, int scale_block,
        const int* pair_rank, int64_t solve_pair_count) {
    if (!digits || !scales || !dm || !partial || !gamma || !vj ||
            naux <= 0 || nao <= 0 || l_block < 0 ||
            (l_block != 0 && (l_block % 128) != 0) ||
            scale_block < 0 ||
            (scale_block != 0 && (scale_block % 128) != 0) ||
            (nspin != 1 && nspin != 2)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t pair_count =
        static_cast<int64_t>(nao) * (nao + 1) / 2;
    if (nao > 65535 || pair_count <= 0 ||
            pair_count > INT64_MAX / naux) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t columns =
        solve_pair_count > 0 ? solve_pair_count : pair_count;
    const int64_t plane_elements = columns * digit_row_stride(naux);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    constexpr int warps = threads / 32;
    // One warp owns 32 `char4` quads = 128 auxiliary indices; blockIdx.y is mu
    // so the staged density tile is shared by every warp in the block.
    const int quads = (naux + 3) / 4;
    const dim3 partial_blocks(
        static_cast<unsigned>((quads + 32 * warps - 1) / (32 * warps)),
        static_cast<unsigned>(nao), static_cast<unsigned>(nspin));
    const size_t density_bytes = kJGammaNuTile * sizeof(double);
    digit_j_gamma_partial_kernel<<<partial_blocks, threads, density_bytes,
                                   stream>>>(
        digits, scales, dm, partial, naux, nao, nspin, scale_block,
        plane_elements, pair_rank);
    cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    const dim3 reduce_blocks(
        static_cast<unsigned>((naux + threads - 1) / threads),
        static_cast<unsigned>(nspin));
    digit_j_gamma_reduce_kernel<<<reduce_blocks, threads, 0, stream>>>(
        partial, gamma, naux, nao, nspin);
    status = cudaPeekAtLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    const dim3 output_blocks(
        static_cast<unsigned>(nao),
        static_cast<unsigned>((nao + kDigitJNuPerBlock - 1) /
                              kDigitJNuPerBlock),
        static_cast<unsigned>(nspin));
    digit_j_output_kernel<<<output_blocks, threads, 0, stream>>>(
        digits, scales, gamma, vj, naux, nao, nspin,
        l_block > 0 ? l_block : naux, scale_block, plane_elements, pair_rank,
        0, 0, 0);
    return static_cast<int>(cudaPeekAtLastError());
}

// ---- gamma off the G1 codes, transcribed from legacy `gamma_acc` -----------
//
// Legacy's production J takes gamma as a byproduct of K: G1 already holds
// `B^p_{mu,i}` in flight, so gamma is a reduction over the codes rather than a
// second pass over the stored triangle (`int8_scf/jengine.py:_GAMMA_SRC`,
// driven from `int8_scf/engine.py:_gamma_reduce`).
//
//   gamma[l] += sum_mu sum_i  v(mu, l*ncol+i) * base[mu] * multiplier * C[mu,i]
//

// is not the canonical BASE-256 plane-0-major convention the stored triangle uses
// (`quantize_b_digits_kernel`).  Mixing the two is silent.
//

// `256^4` alone overflows int32.  Legacy selects the wide path with
// `WIDE = n_sl > 3` (`jengine.py:275`), and n_sl is always 5 here.
//
// `multiplier` is the same `coefficient_scale` G1 was given (sqrt(2) for the
// closed-shell RHF spin sum, 1 otherwise).  Folding it in here rather than into
// C is what makes RHF, UHF and the factorized-density chunks share one formula:
// the codes decode to `multiplier * B`, and gamma wants `dm . B` with
// `dm = multiplier^2 sum_i C C^T`.
constexpr int kGammaCodesAuxPerBlock = 8;
constexpr int kGammaCodesRowsPerBlock = 8;

__global__ void gamma_weights_kernel(
        const double* __restrict__ output_base,
        const double* __restrict__ coefficient,
        double* __restrict__ weights, int nao, int nocc, int ncol,
        int coefficient_stride, double multiplier) {
    const int64_t total = static_cast<int64_t>(nao) * ncol;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
             threadIdx.x;
         index < total;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int row = static_cast<int>(index / ncol);
        const int column = static_cast<int>(index -
            static_cast<int64_t>(row) * ncol);
        if (column < nocc) {
            const double scaled_coefficient = multiplier *
                coefficient[static_cast<int64_t>(row) * coefficient_stride +
                            column];
            weights[index] = output_base[row] * scaled_coefficient;
        } else {
            weights[index] = 0.0;
        }
    }
}

__global__ void gamma_from_g1_codes_partial_kernel(
        const int8_t* __restrict__ codes,
        const double* __restrict__ weights,
        double* __restrict__ partials,
        int nao, int ncol, int naux, int64_t plane, int64_t output_kp) {
    extern __shared__ double coefficient_row[];
    const int aux = static_cast<int>(blockIdx.x) * blockDim.y + threadIdx.y;
    const int64_t column0 = static_cast<int64_t>(aux) * ncol;
    const int row0 = static_cast<int>(blockIdx.y) * kGammaCodesRowsPerBlock;
    const int row1 = min(row0 + kGammaCodesRowsPerBlock, nao);
    const int thread = threadIdx.y * blockDim.x + threadIdx.x;
    const int threads = blockDim.x * blockDim.y;
    double total = 0.0;
    for (int row = row0; row < row1; ++row) {
        for (int column = thread; column < ncol; column += threads)
            coefficient_row[column] =
                weights[static_cast<int64_t>(row) * ncol + column];
        __syncthreads();
        if (aux < naux) {
            const int8_t* base = codes +
                static_cast<int64_t>(row) * output_kp + column0;
            double partial = 0.0;
            for (int column = threadIdx.x; column < ncol;
                 column += blockDim.x) {
                const double value = base256_decode_five_reverse_integer(
                    base[4 * plane + column], base[3 * plane + column],
                    base[2 * plane + column], base[plane + column],
                    base[column]);
                partial += value * coefficient_row[column];
            }
            for (int offset = 16; offset; offset >>= 1) {
                partial += __shfl_down_sync(0xffffffffu, partial, offset);
            }
            total += partial;
        }
        __syncthreads();      // the next row must not overwrite a live stage
    }
    if (aux < naux && (threadIdx.x & 31) == 0) {
        partials[static_cast<int64_t>(blockIdx.y) * naux + aux] = total;
    }
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_prepare_gamma_weights(
        uint64_t stream_value, const double* output_base,
        const double* coefficient, double* weights, int nao, int nocc,
        int ncol, int coefficient_stride, double multiplier) {
    if (!output_base || !coefficient || !weights || nao <= 0 || nocc <= 0 ||
            ncol < nocc || coefficient_stride < nocc ||
            !isfinite(multiplier) || multiplier <= 0.0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const int64_t total = static_cast<int64_t>(nao) * ncol;
    gamma_weights_kernel<<<pb_grid_blocks(total, threads), threads, 0, stream>>>(
        output_base, coefficient, weights, nao, nocc, ncol,
        coefficient_stride, multiplier);
    return static_cast<int>(cudaPeekAtLastError());
}

__global__ void gamma_from_g1_codes_reduce_kernel(
        const double* __restrict__ partials, double* __restrict__ gamma,
        int naux, int row_groups) {
    const int aux = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (aux >= naux) return;
    double total = 0.0;
    for (int group = 0; group < row_groups; ++group) {
        total += partials[static_cast<int64_t>(group) * naux + aux];
    }
    gamma[aux] += total;
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_gamma_from_g1_codes(
        uint64_t stream_value, const int8_t* codes, const double* weights,
        double* partials, double* gamma, int nao, int naop, int ncol,
        int naux, int output_kp) {
    if (!codes || !weights || !partials || !gamma || nao <= 0 ||
            naop < nao || ncol <= 0 || naux <= 0 || output_kp <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (static_cast<int64_t>(naux) * ncol > output_kp) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    const int64_t plane = static_cast<int64_t>(naop) * output_kp;
    const int row_groups =
        (nao + kGammaCodesRowsPerBlock - 1) / kGammaCodesRowsPerBlock;
    const dim3 blocks(
        static_cast<unsigned>((naux + kGammaCodesAuxPerBlock - 1) /
                              kGammaCodesAuxPerBlock),
        static_cast<unsigned>(row_groups));
    const dim3 threads(32, kGammaCodesAuxPerBlock);
    gamma_from_g1_codes_partial_kernel<<<
        blocks, threads, static_cast<size_t>(ncol) * sizeof(double), stream>>>(
        codes, weights, partials, nao, ncol, naux, plane, output_kp);
    cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    constexpr int reduce_threads = 256;
    gamma_from_g1_codes_reduce_kernel<<<
        (naux + reduce_threads - 1) / reduce_threads, reduce_threads, 0,
        stream>>>(partials, gamma, naux, row_groups);
    return static_cast<int>(cudaPeekAtLastError());
}

// The output half of `int8dfk_sm100_digit_j` on its own: gamma is already in
// hand (off the codes), so only `J = sum_p gamma_p B_p` remains.
extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_digit_j_output(
        uint64_t stream_value, const int8_t* digits, const double* scales,
        const double* gamma, double* vj, int naux, int nao, int nspin,
        int l_block, int scale_block,
        const int* pair_rank, int64_t solve_pair_count) {
    if (!digits || !scales || !gamma || !vj || naux <= 0 || nao <= 0 ||
            l_block < 0 || (l_block != 0 && (l_block % 128) != 0) ||
            scale_block < 0 ||
            (scale_block != 0 && (scale_block % 128) != 0) ||
            (nspin != 1 && nspin != 2)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t pair_count = static_cast<int64_t>(nao) * (nao + 1) / 2;
    if (nao > 65535 || pair_count <= 0 || pair_count > INT64_MAX / naux) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t columns =
        solve_pair_count > 0 ? solve_pair_count : pair_count;
    const int64_t plane_elements = columns * digit_row_stride(naux);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const dim3 output_blocks(
        static_cast<unsigned>(nao),
        static_cast<unsigned>((nao + kDigitJNuPerBlock - 1) /
                              kDigitJNuPerBlock),
        static_cast<unsigned>(nspin));
    digit_j_output_kernel<<<output_blocks, threads, 0, stream>>>(
        digits, scales, gamma, vj, naux, nao, nspin,
        l_block > 0 ? l_block : naux, scale_block, plane_elements, pair_rank,
        0, 0, 0);
    return static_cast<int>(cudaPeekAtLastError());
}


extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_digit_j_output_block(
        uint64_t stream_value, const int8_t* block_digits,
        const double* block_scales, const double* gamma_block, double* vj,
        int l_valid, int span, int nao,
        const int* pair_rank, int64_t solve_pair_count, int accumulate) {
    if (!block_digits || !block_scales || !gamma_block || !vj ||
            l_valid <= 0 || span <= 0 || l_valid > span || nao <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t pair_count = static_cast<int64_t>(nao) * (nao + 1) / 2;
    if (nao > 65535 || pair_count <= 0 || pair_count > INT64_MAX / span) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t columns =
        solve_pair_count > 0 ? solve_pair_count : pair_count;
    const int64_t plane_elements = columns * span;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const dim3 output_blocks(
        static_cast<unsigned>(nao),
        static_cast<unsigned>((nao + kDigitJNuPerBlock - 1) /
                              kDigitJNuPerBlock),
        1u);


    digit_j_output_kernel<<<output_blocks, threads, 0, stream>>>(
        block_digits, block_scales, gamma_block, vj, l_valid, nao, 1,
        l_valid, 0, plane_elements, pair_rank,
        static_cast<int64_t>(span), static_cast<int64_t>(span), accumulate);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
uint64_t int8dfk_sm100_zc32_max_encoded_bytes(uint64_t nbytes) {
    const uint64_t groups = zc32_group_count(nbytes);
    if (groups > static_cast<uint64_t>(INT32_MAX)) return 0;
    const uint64_t payload_offset = zc32_payload_offset(nbytes);
    const uint64_t chunks = (nbytes + kZc32ChunkBytes - 1) / kZc32ChunkBytes;
    if (chunks > UINT32_MAX ||
            chunks > (UINT64_MAX - payload_offset) / kZc32ChunkBytes) return 0;
    return payload_offset + chunks * kZc32ChunkBytes;
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_storage_ablation_scatter_fp64(
        uint64_t stream_value, const double* stage, const int* slot_rank,
        double* tile, int64_t used, int64_t naux, int64_t tile_begin,
        int64_t tile_pairs, int64_t common_span) {
    if (!stage || !slot_rank || !tile || used <= 0 || naux <= 0 ||
            tile_begin < 0 || tile_pairs <= 0 || common_span <= 0 ||
            common_span % int8dfk::native::kKernelAoAlignment != 0 ||
            used > INT64_MAX / naux) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t total = used * naux;
    constexpr int threads = 256;
    const unsigned blocks = static_cast<unsigned>(std::min<int64_t>(
        (total + threads - 1) / threads, 65535));
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    storage_ablation_scatter_fp64_kernel<<<blocks, threads, 0, stream>>>(
        stage, slot_rank, tile, used, naux, tile_begin, tile_pairs,
        common_span);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_storage_ablation_compare_bytes(
        uint64_t stream_value, const uint8_t* expected,
        const uint8_t* decoded, uint64_t nbytes, uint32_t* mismatch) {
    if (!expected || !decoded || !mismatch || !nbytes) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr int threads = 256;
    const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>(
        (nbytes + threads - 1) / threads, 65535));
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    storage_ablation_compare_bytes_kernel<<<blocks, threads, 0, stream>>>(
        expected, decoded, nbytes, mismatch);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
uint64_t int8dfk_sm100_zc32_encode_workspace_bytes(uint64_t nbytes) {
    const uint64_t groups_u64 = zc32_group_count(nbytes);
    if (groups_u64 == 0) return 0;
    if (groups_u64 > static_cast<uint64_t>(INT32_MAX)) return 0;
    const int groups = static_cast<int>(groups_u64);
    size_t scan_bytes = 0;
    const cudaError_t status = cub::DeviceScan::ExclusiveSum(
        nullptr, scan_bytes, static_cast<const uint32_t*>(nullptr),
        static_cast<uint32_t*>(nullptr), groups);
    if (status != cudaSuccess) return 0;
    const uint64_t arrays = (3 * groups_u64 + 1) * sizeof(uint32_t);
    const uint64_t temporary_offset = align_up_u64(arrays, 256);
    if (scan_bytes > UINT64_MAX - temporary_offset) return 0;
    return temporary_offset + static_cast<uint64_t>(scan_bytes);
}

// First pass for memory-bounded setup.  The old one-shot API required an
// allocation at the worst-case encoded size before it could discover how many
// 32-byte chunks are live.  At c120, raw + worst-case output alone exceeds a
// B200 when another process owns ~40 GB.  Keep masks/offsets in the caller's
// workspace and return the exact byte count; `pack_analyzed` consumes the same
// workspace without changing the on-disk format.
extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_zc32_analyze(
        uint64_t stream_value, const uint8_t* input, uint64_t nbytes,
        void* workspace, uint64_t workspace_bytes,
        uint64_t* encoded_nbytes_host) {
    if (!encoded_nbytes_host || (nbytes && !input)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const uint64_t maximum = int8dfk_sm100_zc32_max_encoded_bytes(nbytes);
    if (!maximum) return static_cast<int>(cudaErrorInvalidValue);
    const uint64_t groups_u64 = zc32_group_count(nbytes);
    const uint64_t payload_offset = zc32_payload_offset(nbytes);
    if (groups_u64 == 0) {
        *encoded_nbytes_host = payload_offset;
        return static_cast<int>(cudaSuccess);
    }
    const uint64_t required_workspace =
        int8dfk_sm100_zc32_encode_workspace_bytes(nbytes);
    if (!workspace || !required_workspace ||
            workspace_bytes < required_workspace ||
            groups_u64 > static_cast<uint64_t>(INT32_MAX)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int groups = static_cast<int>(groups_u64);
    auto* masks = reinterpret_cast<uint32_t*>(workspace);
    auto* counts = masks + groups;
    auto* offsets = counts + groups;
    const uint64_t arrays = (3 * groups_u64 + 1) * sizeof(uint32_t);
    const uint64_t temporary_offset = align_up_u64(arrays, 256);
    auto* scan_temporary = reinterpret_cast<uint8_t*>(workspace) + temporary_offset;
    size_t scan_bytes = static_cast<size_t>(workspace_bytes - temporary_offset);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);

    zc32_analyze_kernel<<<groups, 256, 0, stream>>>(
        input, nbytes, masks, counts, groups);
    cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    status = cub::DeviceScan::ExclusiveSum(
        scan_temporary, scan_bytes, counts, offsets, groups, stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    zc32_finish_offsets_kernel<<<1, 1, 0, stream>>>(counts, offsets, groups);
    status = cudaPeekAtLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    uint32_t live_chunks = 0;
    status = cudaMemcpyAsync(&live_chunks, offsets + groups,
                             sizeof(live_chunks), cudaMemcpyDeviceToHost,
                             stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    status = cudaStreamSynchronize(stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    const uint64_t exact = payload_offset +
        static_cast<uint64_t>(live_chunks) * kZc32ChunkBytes;
    if (exact > maximum) return static_cast<int>(cudaErrorInvalidValue);
    *encoded_nbytes_host = exact;
    return static_cast<int>(cudaSuccess);
}

// Asynchronous companion to `zc32_analyze`.  The synchronous ABI above is
// intentionally kept for small/legacy callers, but pair-group setup invokes
// the analyzer once per L piece.  Copying the live-chunk count to host and
// synchronising the producer stream for every piece made that loop serialize
// the otherwise independent gather/analyse work.  Leave the count in a caller
// supplied device scalar; the host can queue two (or more) analyses and drain
// them together before allocating their exact output records.
extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_zc32_analyze_async(
        uint64_t stream_value, const uint8_t* input, uint64_t nbytes,
        void* workspace, uint64_t workspace_bytes,
        uint32_t* live_chunks_device) {
    if (!live_chunks_device || (nbytes && !input)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const uint64_t maximum = int8dfk_sm100_zc32_max_encoded_bytes(nbytes);
    if (!maximum) return static_cast<int>(cudaErrorInvalidValue);
    const uint64_t groups_u64 = zc32_group_count(nbytes);
    if (groups_u64 == 0 || groups_u64 > static_cast<uint64_t>(INT32_MAX)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const uint64_t required_workspace =
        int8dfk_sm100_zc32_encode_workspace_bytes(nbytes);
    if (!workspace || !required_workspace ||
            workspace_bytes < required_workspace) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int groups = static_cast<int>(groups_u64);
    auto* masks = reinterpret_cast<uint32_t*>(workspace);
    auto* counts = masks + groups;
    auto* offsets = counts + groups;
    const uint64_t arrays = (3 * groups_u64 + 1) * sizeof(uint32_t);
    const uint64_t temporary_offset = align_up_u64(arrays, 256);
    auto* scan_temporary = reinterpret_cast<uint8_t*>(workspace) +
        temporary_offset;
    size_t scan_bytes = static_cast<size_t>(workspace_bytes - temporary_offset);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);

    zc32_analyze_kernel<<<groups, 256, 0, stream>>>(
        input, nbytes, masks, counts, groups);
    cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    status = cub::DeviceScan::ExclusiveSum(
        scan_temporary, scan_bytes, counts, offsets, groups, stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    zc32_finish_offsets_kernel<<<1, 1, 0, stream>>>(counts, offsets, groups);
    status = cudaPeekAtLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    // offsets[groups] is the total live-chunk count.  The copy is ordered on
    // the same stream but deliberately not synchronised here.
    status = cudaMemcpyAsync(live_chunks_device, offsets + groups,
                             sizeof(uint32_t), cudaMemcpyDeviceToDevice,
                             stream);
    return static_cast<int>(status);
}

// `zc32_analyze` has already copied the exact live-chunk count to the host and
// synchronised the producer stream.  The historical pack entry point repeated
// that D2H read/synchronisation, which made every pair-group piece and every
// final L-block pay two full stream drains.  Keep the old ABI for callers that
// do not have the size, but let setup pass the analysed size through this
// internal implementation so the second drain disappears.
static int zc32_pack_analyzed_impl(
    uint64_t stream_value, const uint8_t* input, uint64_t nbytes,
    uint8_t* output, uint64_t output_capacity,
    const void* workspace, uint64_t workspace_bytes,
    uint64_t exact_hint) {
    if (!output || (nbytes && !input)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const uint64_t groups_u64 = zc32_group_count(nbytes);
    const uint64_t payload_offset = zc32_payload_offset(nbytes);
    if (output_capacity < payload_offset) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    if (groups_u64 == 0) {
        zc32_empty_header_kernel<<<1, 1, 0, stream>>>(output, payload_offset);
        return static_cast<int>(cudaPeekAtLastError());
    }
    const uint64_t required_workspace =
        int8dfk_sm100_zc32_encode_workspace_bytes(nbytes);
    if (!workspace || !required_workspace ||
            workspace_bytes < required_workspace ||
            groups_u64 > static_cast<uint64_t>(INT32_MAX)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int groups = static_cast<int>(groups_u64);
    const auto* masks = reinterpret_cast<const uint32_t*>(workspace);
    const auto* offsets = masks + 2 * groups;
    uint64_t exact = exact_hint;
    cudaError_t status = cudaSuccess;
    if (!exact) {
        uint32_t live_chunks = 0;
        status = cudaMemcpyAsync(
            &live_chunks, offsets + groups, sizeof(live_chunks),
            cudaMemcpyDeviceToHost, stream);
        if (status != cudaSuccess) return static_cast<int>(status);
        status = cudaStreamSynchronize(stream);
        if (status != cudaSuccess) return static_cast<int>(status);
        exact = payload_offset +
            static_cast<uint64_t>(live_chunks) * kZc32ChunkBytes;
    } else {
        const uint64_t maximum = int8dfk_sm100_zc32_max_encoded_bytes(nbytes);
        if (exact < payload_offset || exact > maximum ||
                (exact - payload_offset) % kZc32ChunkBytes != 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }
    if (output_capacity < exact) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    status = cudaMemcpyAsync(output + kZc32HeaderBytes, masks,
                             groups_u64 * sizeof(uint32_t),
                             cudaMemcpyDeviceToDevice, stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    status = cudaMemcpyAsync(output + kZc32HeaderBytes +
                                 groups_u64 * sizeof(uint32_t),
                             offsets, (groups_u64 + 1) * sizeof(uint32_t),
                             cudaMemcpyDeviceToDevice, stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    const uint64_t metadata_end = kZc32HeaderBytes +
        groups_u64 * sizeof(uint32_t) +
        (groups_u64 + 1) * sizeof(uint32_t);
    if (payload_offset > metadata_end) {
        status = cudaMemsetAsync(output + metadata_end, 0,
                                 payload_offset - metadata_end, stream);
        if (status != cudaSuccess) return static_cast<int>(status);
    }
    zc32_pack_kernel<<<groups, 256, 0, stream>>>(
        input, nbytes, masks, offsets, output, payload_offset, groups);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_zc32_pack_analyzed(
    uint64_t stream_value, const uint8_t* input, uint64_t nbytes,
    uint8_t* output, uint64_t output_capacity,
    const void* workspace, uint64_t workspace_bytes) {
    return zc32_pack_analyzed_impl(
        stream_value, input, nbytes, output, output_capacity,
        workspace, workspace_bytes, 0);
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_zc32_pack_analyzed_exact(
    uint64_t stream_value, const uint8_t* input, uint64_t nbytes,
    uint8_t* output, uint64_t output_capacity,
    const void* workspace, uint64_t workspace_bytes,
    uint64_t encoded_nbytes) {
    return zc32_pack_analyzed_impl(
        stream_value, input, nbytes, output, output_capacity,
        workspace, workspace_bytes, encoded_nbytes);
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_zc32_encode(
        uint64_t stream_value, const uint8_t* input, uint64_t nbytes,
        uint8_t* output, uint64_t output_capacity,
        void* workspace, uint64_t workspace_bytes) {
    if (!output || (nbytes && !input)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const uint64_t maximum = int8dfk_sm100_zc32_max_encoded_bytes(nbytes);
    if (!maximum || output_capacity < maximum) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    const uint64_t groups_u64 = zc32_group_count(nbytes);
    const uint64_t payload_offset = zc32_payload_offset(nbytes);
    if (groups_u64 == 0) {
        zc32_empty_header_kernel<<<1, 1, 0, stream>>>(output, payload_offset);
        return static_cast<int>(cudaPeekAtLastError());
    }
    if (!workspace || groups_u64 > static_cast<uint64_t>(INT32_MAX)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const uint64_t required_workspace =
        int8dfk_sm100_zc32_encode_workspace_bytes(nbytes);
    if (!required_workspace || workspace_bytes < required_workspace) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int groups = static_cast<int>(groups_u64);
    auto* masks = reinterpret_cast<uint32_t*>(workspace);
    auto* counts = masks + groups;
    auto* offsets = counts + groups;
    const uint64_t arrays = (3 * groups_u64 + 1) * sizeof(uint32_t);
    const uint64_t temporary_offset = align_up_u64(arrays, 256);
    auto* scan_temporary = reinterpret_cast<uint8_t*>(workspace) + temporary_offset;
    size_t scan_bytes = static_cast<size_t>(workspace_bytes - temporary_offset);

    zc32_analyze_kernel<<<groups, 256, 0, stream>>>(
        input, nbytes, masks, counts, groups);
    cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    status = cub::DeviceScan::ExclusiveSum(
        scan_temporary, scan_bytes, counts, offsets, groups, stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    zc32_finish_offsets_kernel<<<1, 1, 0, stream>>>(counts, offsets, groups);
    status = cudaPeekAtLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    status = cudaMemcpyAsync(output + kZc32HeaderBytes, masks,
                             groups_u64 * sizeof(uint32_t),
                             cudaMemcpyDeviceToDevice, stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    status = cudaMemcpyAsync(output + kZc32HeaderBytes +
                                 groups_u64 * sizeof(uint32_t),
                             offsets, (groups_u64 + 1) * sizeof(uint32_t),
                             cudaMemcpyDeviceToDevice, stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    // The alignment gap is part of the encoded byte stream and therefore must
    // not inherit allocator contents.  Zeroing at most 31 bytes makes repeated
    // encodes and the transition byte-parity check deterministic.
    const uint64_t metadata_end = kZc32HeaderBytes +
        groups_u64 * sizeof(uint32_t) +
        (groups_u64 + 1) * sizeof(uint32_t);
    if (payload_offset > metadata_end) {
        status = cudaMemsetAsync(output + metadata_end, 0,
                                 payload_offset - metadata_end, stream);
        if (status != cudaSuccess) return static_cast<int>(status);
    }
    zc32_pack_kernel<<<groups, 256, 0, stream>>>(
        input, nbytes, masks, offsets, output, payload_offset, groups);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_zc32_decode(
        uint64_t stream_value, const uint8_t* encoded,
        uint64_t encoded_nbytes, uint8_t* output, uint64_t output_nbytes,
        int mode) {
    if (!encoded || (output_nbytes && !output) || mode < 0 || mode > 2) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const uint64_t groups_u64 = zc32_group_count(output_nbytes);
    const uint64_t payload_offset = zc32_payload_offset(output_nbytes);
    if (groups_u64 > static_cast<uint64_t>(INT32_MAX) ||
            encoded_nbytes < payload_offset) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (groups_u64 == 0) return static_cast<int>(cudaSuccess);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    const int groups = static_cast<int>(groups_u64);
    const auto* masks = reinterpret_cast<const uint32_t*>(
        encoded + kZc32HeaderBytes);
    const auto* offsets = reinterpret_cast<const uint32_t*>(
        encoded + kZc32HeaderBytes + groups_u64 * sizeof(uint32_t));
    const auto* payload = encoded + payload_offset;
    const unsigned blocks = static_cast<unsigned>((groups_u64 + 7) / 8);
    if (mode == 0) {
        zc32_decode_v1_kernel<<<blocks, 256, 0, stream>>>(
            masks, offsets, payload, output, output_nbytes, groups);
    } else {
        const int skip_zero = mode == 2 ? 1 : 0;
        if (skip_zero) {
            const cudaError_t status = cudaMemsetAsync(
                output, 0, output_nbytes, stream);
            if (status != cudaSuccess) return static_cast<int>(status);
        }
        zc32_decode_v4_kernel<<<blocks, 256, 0, stream>>>(
            masks, offsets, payload, output, output_nbytes, groups, skip_zero);
    }
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_pack_dm_triangle(uint64_t stream_value,
                                  const double* dm, double* dm_triangle,
                                  int nao, int nspin) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const int64_t total = static_cast<int64_t>(nspin) * nao * (nao + 1) / 2;
    const unsigned blocks = static_cast<unsigned>(
        std::min<int64_t>((total + threads - 1) / threads, 65535));
    pack_dm_triangle_kernel<<<blocks, threads, 0, stream>>>(
        dm, dm_triangle, nao, nspin);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_expand_j_triangle(uint64_t stream_value,
                                   const double* j_triangle, double* vj,
                                   int nao, int nspin) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const int64_t total = static_cast<int64_t>(nspin) * nao * nao;
    const unsigned blocks = static_cast<unsigned>(
        std::min<int64_t>((total + threads - 1) / threads, 65535));
    expand_j_triangle_kernel<<<blocks, threads, 0, stream>>>(
        j_triangle, vj, nao, nspin);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_transpose_int3c_mnp_to_pmn(
        uint64_t stream_value, const double* source_mnp,
        double* destination_pmn, int64_t mu0, int64_t mu_count,
        int64_t naux, int64_t nao) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    const dim3 threads(32, 8);
    const dim3 blocks(static_cast<unsigned>((naux + 31) / 32),
                      static_cast<unsigned>((mu_count * nao + 31) / 32));
    transpose_int3c_mnp_to_pmn_kernel<<<blocks, threads, 0, stream>>>(
        source_mnp, destination_pmn, mu0, mu_count, naux, nao);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_symmetrize_int3c_upper(
        uint64_t stream_value, double* int3c, int64_t naux, int64_t nao,
        int shell_size) {
    if (!int3c || naux <= 0 || nao <= 0 || shell_size <= 0 ||
            nao % shell_size) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const int64_t total = naux * nao * nao;
    const int64_t wanted = (total + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
    symmetrize_int3c_upper_kernel<<<blocks, threads, 0, stream>>>(
        int3c, naux, nao, shell_size);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_scatter_int3c_block(
        uint64_t stream_value, const double* source, double* destination,
        const int* ao_order, int64_t naux, int64_t nao,
        int i0, int j0, int ni, int nj, int mirror) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const int64_t total = naux * static_cast<int64_t>(ni) * nj;
    const int64_t wanted = (total + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
    scatter_int3c_block_kernel<<<blocks, threads, 0, stream>>>(
        source, destination, ao_order, naux, nao,
        i0, j0, ni, nj, mirror);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_dense_j(uint64_t stream_value,
                         const double* b_mu_p_r, const double* dm,
                         double* gamma, double* vj,
                         int naux, int nao, int nspin) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    dense_j_gamma_kernel<<<dim3(static_cast<unsigned>(naux),
                                static_cast<unsigned>(nspin)),
                           threads, 0, stream>>>(
        b_mu_p_r, dm, gamma, naux, nao, nspin);
    cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    const int64_t total = static_cast<int64_t>(nspin) * nao * nao;
    const int64_t wanted = (total + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
    dense_j_output_kernel<<<blocks, threads, 0, stream>>>(
        b_mu_p_r, gamma, vj, naux, nao, nspin);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_reduce_j_gamma(uint64_t stream_value,
                                const double* partial_mu_p, double* gamma,
                                int naux, int nao) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    constexpr int threads = 256;
    const unsigned blocks = static_cast<unsigned>(
        std::min<int64_t>((static_cast<int64_t>(naux) + threads - 1) / threads,
                          65535));
    dense_j_partial_reduce_kernel<<<blocks, threads, 0, stream>>>(
        partial_mu_p, gamma, naux, nao);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_arch(void) {
    return 100;
}
