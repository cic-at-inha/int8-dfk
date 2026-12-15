// Runtime-extent AOT G2 for the fused64 grade.  The kernel body is the existing
// tcgen05 implementation, compiled into libint8dfk_sm100 rather than loaded as
// a legacy side DSO or generated at runtime.
#define INT8DFK_NATIVE_AOT 1
#define G2_NSL 5
#define G2_TLO 1
#define G2_BK 64
#define G2_NST 3
#define G2_NZ_TMA 1
#define G2_WS 1
#define G2_DETERMINISTIC 1
#define G2_NFOLD 1

#include "tcgen05_g2_fused.cuh"

#include <cuda_runtime_api.h>
#include <stdint.h>

#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g2_fused64(
        uint64_t stream_value, const int8_t* codes, const double* base,
        double* output, int nao, int naop, int kp, int split_k,
        int triangle, int tile_map, const uint8_t* nonzero_mask,
        const uint8_t* output_tile_mask, int zero_output) {
    if (!codes || !base || !output || nao <= 0 || naop < nao ||
            (naop % 128) != 0 || kp <= 0 || (kp % 64) != 0 ||
            split_k <= 0 || split_k > kp / 64 ||
            (triangle != 0 && triangle != 1) ||
            (tile_map != 0 && tile_map != 1) ||
            (zero_output != 0 && zero_output != 1)) {
        return -8;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    if (zero_output) {
        const cudaError_t status = cudaMemsetAsync(
            output, 0, static_cast<size_t>(nao) * nao * sizeof(double),
            stream);
        if (status != cudaSuccess) return static_cast<int>(status);
    }
    return G2Runner<0>::run(
        stream, codes, base, output, nao, naop, kp, split_k,
        triangle, tile_map, nonzero_mask, output_tile_mask);
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g2_fused64_mask(
        uint64_t stream_value, const int8_t* codes, uint8_t* mask,
        int naop, int kp) {
    if (!codes || !mask || naop <= 0 || (naop % 64) != 0 ||
            kp <= 0 || (kp % 64) != 0) {
        return -8;
    }
    return nz_mask_build_run(
        reinterpret_cast<cudaStream_t>(stream_value), codes, mask, 5,
        naop, kp);
}

#else

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g2_fused64(
        uint64_t, const int8_t*, const double*, double*, int, int, int, int,
        int, int, const uint8_t*, const uint8_t*, int) {
    return -1;
}
extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g2_fused64_mask(
        uint64_t, const int8_t*, uint8_t*, int, int) {
    return -1;
}

#endif
