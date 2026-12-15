// Native AOT fused64 G1 vertical slice.  Grade and runner choices are compile
// time variants; molecule extents and output strides remain runtime arguments.
// There is deliberately no environment lookup or JIT fallback in this DSO.
#define INT8DFK_NATIVE_AOT 1
#define G1_KDIG 5
#define G1_CUT 4
#define G1_MASTER64 1
#define G1_NSL 5
#define G1_KC_PIPE 3
#define G1_EPI_WIDE 1

#include "tcgen05_g1_fused.cuh"

#include <cuda_runtime_api.h>
#include <stdint.h>
#include <string>

#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g1_fused64_ws3(
        uint64_t stream_value, const int8_t* a_codes,
        const int8_t* b_codes, const double* a_scales,
        const double* b_scales, const double* weights,
        int8_t* output_codes, const double* output_base,
        int n_i_pad, int n_i_real, int nao, int naux, int nocc,
        int kp, int njp, int naop, int output_kp, int packed) {
    if (!a_codes || !b_codes || !a_scales || !b_scales || !weights ||
            !output_codes || !output_base || n_i_pad <= 0 ||
            (n_i_pad % 128) != 0 || n_i_real <= 0 ||
            n_i_real > n_i_pad || nao <= 0 || naux <= 0 || nocc <= 0 ||
            nocc > njp || naop < nao || (naop % 128) != 0 ||
            output_kp < naux * nocc || (output_kp % 128) != 0 ||
            (packed != 1 && packed != 4)) {
        return -8;
    }
    CodesOut output{output_codes, output_base,
                    static_cast<int64_t>(naop) * output_kp,
                    output_kp, nocc, nao, n_i_real, packed};
    ScatterOut scatter{nullptr, 0, 0, 0, 0};
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
    if (kp == 128 && njp == 64) {
        return g1_kc_ws3_run<128, 64, 64, 2, 64>(
            stream, a_codes, b_codes, a_scales, b_scales, weights,
            n_i_pad, n_i_real, nao, naux, nocc, scatter, output,
            nullptr, nullptr, nullptr);
    }
    if (kp == 256 && njp == 64) {
        return g1_kc_ws3_run<256, 64, 64, 2, 64>(
            stream, a_codes, b_codes, a_scales, b_scales, weights,
            n_i_pad, n_i_real, nao, naux, nocc, scatter, output,
            nullptr, nullptr, nullptr);
    }
    if (kp == 384 && njp == 80) {
        return g1_kc_ws3_run<384, 80, 80, 2, 64>(
            stream, a_codes, b_codes, a_scales, b_scales, weights,
            n_i_pad, n_i_real, nao, naux, nocc, scatter, output,
            nullptr, nullptr, nullptr);
    }
    // A manifest miss is an explicit error; production never invokes nvcc or
    // another backend here.
    return -9;
}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g1_fused64_supported(int kp, int njp) {
    return ((kp == 128 && njp == 64) ||
            (kp == 256 && njp == 64) ||
            (kp == 384 && njp == 80)) ? 1 : 0;
}

extern "C" const char* int8dfk_sm100_g1_tridir_manifest_json(void);
extern "C" const char* int8dfk_sm100_g1_tridir_profile_id(void);

// The TRIDIR set and profile ID are generated from the public shape policy, so
// splice both in rather than restating either one here and letting them drift.
extern "C" __attribute__((visibility("default")))
const char* int8dfk_sm100_int8_manifest_json(void) {
    static std::string document;
    if (document.empty()) {
        document =
            std::string("{\"schema\":1,\"aot_profile_id\":\"") +
            int8dfk_sm100_g1_tridir_profile_id() +
            "\",\"runtime_compile\":false,"
                        "\"g1\":[{\"grade\":\"fused64\",\"runner\":\"ws3\","
                        "\"kp\":128,\"njp\":64,\"njp_mma\":64,\"nst\":2,"
                        "\"bkc\":64},{\"grade\":\"fused64\",\"runner\":\"ws3\","
                        "\"kp\":256,\"njp\":64,\"njp_mma\":64,\"nst\":2,"
                        "\"bkc\":64},{\"grade\":\"fused64\",\"runner\":\"ws3\","
                        "\"kp\":384,\"njp\":80,\"njp_mma\":80,\"nst\":2,"
                        "\"bkc\":64}],\"g1_tridir\":" +
            int8dfk_sm100_g1_tridir_manifest_json() +
            ",\"g2\":[{\"grade\":\"fused64\",\"runtime_extents\":true,"
            "\"nsl\":5,\"tlo\":1,\"bk\":64,\"nst\":3}]}";
    }
    return document.c_str();
}

#else

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g1_fused64_ws3(
        uint64_t, const int8_t*, const int8_t*, const double*, const double*,
        const double*, int8_t*, const double*, int, int, int, int, int,
        int, int, int, int, int) {
    return -1;
}
extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g1_fused64_supported(int, int) { return 0; }
extern "C" __attribute__((visibility("default")))
const char* int8dfk_sm100_int8_manifest_json(void) { return "{}"; }

#endif
