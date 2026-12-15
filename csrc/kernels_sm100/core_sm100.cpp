#include "int8dfk.h"
#include "int8dfk_config.hpp"
#include "int8dfk_issue_pool.hpp"
#include "int8dfk_kernel_shape.hpp"
#include "int8dfk_lblock_batch.hpp"
#include "int8dfk_precision.hpp"
#include "int8dfk_radix.hpp"
#include "int8dfk_setup.hpp"

#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cusolverDn.h>
#include <chrono>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

extern "C" int int8dfk_sm100_prepack_b(
    uint64_t stream, const double* b, double* b_mu_p_r,
    int64_t naux, int64_t nao);
extern "C" int int8dfk_sm100_pack_b_triangle(
    uint64_t stream, const double* b, double* b_triangle,
    int64_t naux, int64_t nao);
extern "C" int int8dfk_sm100_expand_b_triangle(
    uint64_t stream, const double* b_triangle, double* b_mu_p_r,
    int64_t naux, int64_t nao);
extern "C" int int8dfk_sm100_quantize_b_digits(
    uint64_t stream, const double* b, int8_t* digits, double* scales,
    const double* symw, int64_t naux, int64_t nao);
extern "C" int int8dfk_sm100_symmetric_rank1_scale(
    uint64_t stream, const double* source, double* row_scale, double* c,
    double* u, double* w, double* scales, int64_t naux, int64_t nao,
    int sweeps, int triangle_layout, const int* pair_rank,
    int64_t solve_pair_count);
extern "C" int int8dfk_sm100_symscale_apply_2d(
    uint64_t stream, const double* input, const double* w, double* output,
    int64_t nspin, int64_t nao);
extern "C" int int8dfk_sm100_symscale_apply_rows(
    uint64_t stream, const double* input, const double* w, double* output,
    int64_t nspin, int64_t nao, int64_t columns);
extern "C" int int8dfk_sm100_pack_density_factor(
    uint64_t stream, const double* vectors, const double* values,
    double* coefficients, int64_t nao, int64_t stride, int64_t first,
    int64_t rank);
extern "C" int int8dfk_sm100_aux_c2s_spans(
    uint64_t stream, const double* transform, int* spans,
    int64_t naux, int64_t naux_cart);
// Legacy's Cartesian-to-spherical transform, transcribed in native/src/c2s.cu.
// `(n, ncart, stride) -> (n, nsph, stride)`, `count = n * stride`.  l <= 1 is a
// no-op in the kernel because cart == sph there; the caller copies instead.
extern "C" int int8dfk_sm100_cart2sph(
    uint64_t stream, const double* cart, double* sph, int stride,
    int64_t count, int ang);
extern "C" int int8dfk_sm100_scatter_sparse_f64(
    uint64_t stream, const uint64_t* indices, const double* values,
    double* destination, int64_t count);
extern "C" int int8dfk_sm100_permute_rows(
    uint64_t stream, const double* source, double* destination,
    const int* permutation, int64_t rows, int64_t stride);
extern "C" int int8dfk_sm100_aux_c2s_apply(
    uint64_t stream, const double* cartesian, const double* transform,
    const int* spans, double* out, int64_t cart_pair, int64_t naux);
extern "C" int int8dfk_sm100_aux_c2s_apply_left(
    uint64_t stream, const double* transform, const double* input,
    const int* spans, double* out, int64_t rows, int64_t columns,
    int64_t naux);
extern "C" int int8dfk_sm100_metric_transform_legacy(
    uint64_t stream, const double* source, const int* sorted_to_original,
    const double* row_scale, double* destination,
    int64_t naux_cart, int64_t naux);
extern "C" int int8dfk_sm100_symmetrize_lower_to_upper(
    uint64_t stream, double* matrix, int64_t size);

extern "C" int int8dfk_sm100_i8_dsplit_rows(
    uint64_t stream, const double* A, int64_t lda, int64_t n_rows, int64_t K,
    int64_t Kpad, int ndig, int lower_only, int8_t* digits,
    int64_t plane_stride, double* scale);
extern "C" int int8dfk_sm100_i8_accumulate(
    uint64_t stream, const int* G, int64_t ldg, int64_t naux, int64_t used,
    double weight, int first, int last, const double* sA, const double* sB,
    double* X, int64_t ldx);
extern "C" int int8dfk_sm100_prepare_g1_rowmax_triangle(
    uint64_t stream, const double* triangle, const double* symw, double* rowmax,
    int naux, int nao, const int* pair_rank, int64_t solve_pair_count);
extern "C" int int8dfk_sm100_quantize_b_digits_symmetric_triangle(
    uint64_t stream, const double* triangle, int8_t* digits, double* scales,
    const double* symw, int64_t naux, int64_t nao, const int* pair_rank,
    int64_t solve_pair_count);
extern "C" int int8dfk_sm100_scatter_int3c_block_triangle(
    uint64_t stream, const double* source, double* destination,
    const int* ao_order, const int* pair_rank, int64_t naux, int64_t nao,
    int64_t solve_pair_count, int i0, int j0, int ni, int nj, int mirror);
// Pair-block onepass setup (`int8_scf/pairblock_gen.py` transcription).
extern "C" int int8dfk_sm100_pb_scatter_stage(
    uint64_t stream, const double* source, double* stage,
    const int* block_map, int64_t naux, int64_t slot_base,
    int64_t block_elements);
extern "C" int int8dfk_sm100_pb_blkmax(
    uint64_t stream, const double* stage, const int* slot_rank,
    const int* pair_index, const double* symw, double* cprov_row,
    int64_t naux, int64_t nao, int64_t used);
extern "C" int int8dfk_sm100_pb_quantize(
    uint64_t stream, const double* stage, const int* slot_rank,
    const int* pair_index, const double* symw, const double* cprov_row,
    int8_t* digits, int64_t naux, int64_t nao, int64_t used,
    int64_t triangle_elements, int64_t pair_base);
extern "C" int int8dfk_sm100_pb_finalize_scales(
    uint64_t stream, const double* cprov, double* cl, double* scales,
    int64_t nseg, int64_t naux, int64_t nao);
extern "C" int int8dfk_sm100_pb_renorm_block(
    uint64_t stream, int8_t* digits, int64_t pair_count, int64_t row_stride,
    int digit_count, const int* blkid, int64_t pair_base, const double* cprov,
    const double* cl, int64_t naux, int64_t l_begin, int64_t l_end);
extern "C" int int8dfk_sm100_pb_finalize(
    uint64_t stream, int8_t* digits, const int* blkid, const double* cprov,
    double* cl, double* scales, int64_t nseg, int64_t naux, int64_t nao,
    int64_t solve_pair_count, int64_t triangle_elements, int digit_count);
// ---------------------------------------------------------------------------
// Pinned host blocks -- THP + parallel pre-fault, ported from legacy
// `int8_scf/setup_tri.py::_RegisteredPinnedOwner` / `_populate_parallel`.
//

//    (register alone is 25.5 GB/s, 35-53 with THP), and faults parallelise
//    (2-4 threads saturate).  3.75 GB went 1363 ms -> 342 ms (4.0x), which moved
//    the whole stream-tier setup by -15% with non-overlapping ranges.

//    a silent no-op -- that flag is why the old "hugepages do not pay" verdict
//    was measured under a disabled feature.  `prctl` clears it without privilege.
//    System policy is `madvise`, so clearing it only lets THP attach to regions
//    that ask for it (the CUDA pool and the C++ heap are untouched).

//    immediately, so this path must not be used to allocate more than the caller
//    already budgeted -- it changes *how* the same bytes are pinned, never how
//    many.
namespace {

constexpr int kPrSetThpDisable = 41;
constexpr int kMadvPopulateWrite = 23;   // Linux 5.14+
constexpr int kMadvHugepage = 14;
// Below this the mmap+register detour costs more than it saves; legacy draws the
// same line by only handing `registered-huge` to the multi-GB tri store.
constexpr uint64_t kPinnedHugeThreshold = 64ull << 20;

std::mutex& pinned_registry_mutex() {
    static std::mutex mutex;
    return mutex;
}


//    the THP path and `cudaHostAlloc` allocate the same bytes and differ only in
//    how long they take.  The ledger separates them so a measurement can say
//    which one it measured.
struct PinnedAllocLedger {
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> bytes{0};
    std::atomic<uint64_t> total_ns{0};
    std::atomic<uint64_t> populate_ns{0};
    std::atomic<uint64_t> register_ns{0};
    std::atomic<uint64_t> hostalloc_ns{0};
    std::atomic<uint64_t> fallback_calls{0};
    std::atomic<uint64_t> hostalloc_bytes{0};
    std::atomic<uint64_t> registered_bytes{0};
    std::atomic<uint64_t> registered_huge_bytes{0};
    std::atomic<uint64_t> write_combined_bytes{0};
    std::atomic<uint64_t> thp_bytes{0};
    std::atomic<uint64_t> plain_bytes{0};
};

uint64_t elapsed_ns(std::chrono::steady_clock::time_point begin) {
    return static_cast<uint64_t>(std::chrono::duration_cast<
        std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begin)
                                     .count());
}

// Only blocks that came from mmap live here; anything else falls through to
// `cudaFreeHost`, so the call sites keep their raw pointers and their types.
std::unordered_map<void*, size_t>& pinned_registry() {
    static std::unordered_map<void*, size_t> registry;
    return registry;
}

void pinned_thp_enable_once() {
    static std::once_flag once;
    std::call_once(once, [] { (void)prctl(kPrSetThpDisable, 0, 0, 0, 0); });
}

void pinned_populate_parallel(char* base, size_t bytes, int threads) {
    // 2 MB alignment keeps every worker on a THP boundary; a worker per 64 MB
    // stops tiny blocks from paying thread setup.  Failure is silent on purpose
    // -- registration then faults the pages in itself, slower but correct.
    constexpr size_t step = 2ull << 20;
    const int wanted = std::max(1, threads);
    const int workers = static_cast<int>(std::max<size_t>(
        1, std::min<size_t>(static_cast<size_t>(wanted),
                            std::max<size_t>(1, bytes / (64ull << 20)))));
    std::vector<size_t> bounds;
    bounds.reserve(static_cast<size_t>(workers) + 1);
    for (int i = 0; i < workers; ++i) {
        bounds.push_back((bytes * static_cast<size_t>(i) /
                          static_cast<size_t>(workers)) / step * step);
    }
    bounds.push_back(bytes);
    const auto populate = [base](size_t lo, size_t hi) {
        if (hi > lo) (void)madvise(base + lo, hi - lo, kMadvPopulateWrite);
    };
    if (workers == 1) {
        populate(0, bytes);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(workers));
    for (int i = 0; i < workers; ++i) {
        pool.emplace_back(populate, bounds[static_cast<size_t>(i)],
                          bounds[static_cast<size_t>(i) + 1]);
    }
    for (auto& worker : pool) worker.join();
}

// Returns a cudaError_t so call sites keep using `cuda_check`.  The mode names
// are the public INT8_TRIL_PIN_ALLOC enum; consuming it here keeps native and
// legacy A/B arms honest instead of silently routing every value through THP.
cudaError_t pinned_host_alloc(void** out, size_t bytes,
                              const std::string& mode, bool thp_enabled,
                              int threads, PinnedAllocLedger* ledger) {
    const auto total_begin = std::chrono::steady_clock::now();
    if (ledger) {
        ledger->calls.fetch_add(1, std::memory_order_relaxed);
        ledger->bytes.fetch_add(bytes, std::memory_order_relaxed);
    }
    const auto finish = [&](cudaError_t status) {
        if (ledger) {
            ledger->total_ns.fetch_add(elapsed_ns(total_begin),
                                       std::memory_order_relaxed);
        }
        return status;
    };
    const auto host_alloc = [&](unsigned int flags, bool fallback) {
        const auto begin = std::chrono::steady_clock::now();
        const cudaError_t status = cudaHostAlloc(out, bytes, flags);
        if (ledger) {
            ledger->hostalloc_ns.fetch_add(elapsed_ns(begin),
                                           std::memory_order_relaxed);
            if (status == cudaSuccess) {
                auto& actual_bytes = flags & cudaHostAllocWriteCombined
                    ? ledger->write_combined_bytes
                    : ledger->hostalloc_bytes;
                actual_bytes.fetch_add(bytes, std::memory_order_relaxed);
                ledger->plain_bytes.fetch_add(bytes, std::memory_order_relaxed);
            }
            if (fallback) {
                ledger->fallback_calls.fetch_add(1,
                                                 std::memory_order_relaxed);
            }
        }
        return finish(status);
    };
    *out = nullptr;
    if (mode == "cuda-host-alloc") {
        return host_alloc(cudaHostAllocPortable, false);
    }
    if (mode == "write-combined") {
        return host_alloc(cudaHostAllocPortable | cudaHostAllocWriteCombined,
                          false);
    }
    if (mode != "registered" && mode != "registered-huge") {
        return finish(cudaErrorInvalidValue);
    }
    // Preserve the established small-block cutoff.  The large streaming
    // payloads under study are above it; tiny metadata avoids an mmap/register
    // detour whose fixed cost is larger than its page-fault saving.
    if (bytes < kPinnedHugeThreshold) {
        return host_alloc(cudaHostAllocPortable, false);
    }
    void* mapping = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping == MAP_FAILED) {
        return host_alloc(cudaHostAllocPortable, true);
    }
    const bool huge = mode == "registered-huge";
    if (huge) (void)madvise(mapping, bytes, kMadvHugepage);
    if (huge && thp_enabled) {
        pinned_thp_enable_once();           // before faults -- THP is decided there
        const auto begin = std::chrono::steady_clock::now();
        pinned_populate_parallel(static_cast<char*>(mapping), bytes, threads);
        if (ledger) {
            ledger->populate_ns.fetch_add(elapsed_ns(begin),
                                          std::memory_order_relaxed);
        }
    }
    const auto register_begin = std::chrono::steady_clock::now();
    const cudaError_t status =
        cudaHostRegister(mapping, bytes, cudaHostRegisterPortable);
    if (ledger) {
        ledger->register_ns.fetch_add(elapsed_ns(register_begin),
                                     std::memory_order_relaxed);
    }
    if (status != cudaSuccess) {
        (void)munmap(mapping, bytes);
        (void)cudaGetLastError();
        return host_alloc(cudaHostAllocPortable, true);
    }
    bool tracked = false;
    try {
        std::lock_guard<std::mutex> guard(pinned_registry_mutex());
        tracked = pinned_registry().emplace(mapping, bytes).second;
    } catch (...) {
        // Do not let an allocation failure in the ownership registry escape
        // through a CUDA-style API (or terminate the pair-group worker).
    }
    if (!tracked) {
        (void)cudaHostUnregister(mapping);
        (void)munmap(mapping, bytes);
        (void)cudaGetLastError();
        return host_alloc(cudaHostAllocPortable, true);
    }
    if (ledger) {
        (huge ? ledger->registered_huge_bytes : ledger->registered_bytes)
            .fetch_add(bytes, std::memory_order_relaxed);
        (huge && thp_enabled ? ledger->thp_bytes : ledger->plain_bytes)
            .fetch_add(bytes, std::memory_order_relaxed);
    }
    *out = mapping;
    return finish(cudaSuccess);
}

cudaError_t pinned_host_free(void* pointer) {
    if (!pointer) return cudaSuccess;
    size_t bytes = 0;
    {
        std::lock_guard<std::mutex> guard(pinned_registry_mutex());
        auto found = pinned_registry().find(pointer);
        if (found == pinned_registry().end()) return cudaFreeHost(pointer);
        bytes = found->second;
        pinned_registry().erase(found);
    }
    const cudaError_t status = cudaHostUnregister(pointer);
    (void)munmap(pointer, bytes);
    return status;
}

}  // namespace

extern "C" int int8dfk_sm100_pb_rowmax_from_digits(
    uint64_t stream, const int8_t* digits, const double* cl,
    const int* row_offsets, const int* columns, const int* pair_rank,
    double* rowmax, int64_t naux, int64_t nao, int64_t triangle_elements,
    int64_t row_stride_override, int64_t l_begin, int64_t l_count,
    int accumulate);
extern "C" int int8dfk_sm100_g1_b_ell_gather(
    uint64_t stream, const int8_t* planes_transposed,
    const int* coefficient_indices, int8_t* b_ell, int64_t nao, int64_t njp,
    int64_t kp, int64_t b_nu);
extern "C" int int8dfk_sm100_quantize_b_digits_symmetric(
    uint64_t stream, const double* b, int8_t* digits, double* scales,
    const double* symw, int64_t naux, int64_t nao);
extern "C" int int8dfk_sm100_prepare_g1_a(
    uint64_t stream, const double* input, int8_t* digits,
    double* scales, double* rowmax, int naux, int nao,
    int n_i_pad, int kp, const double* symw);
extern "C" int int8dfk_sm100_prepare_g1_rowmax(
    uint64_t stream, const double* input, const double* symw, double* rowmax,
    int naux, int nao);
extern "C" int int8dfk_sm100_prepare_g1_dense_tridir_maps(
    uint64_t stream, int* pair_ids, int* coefficient_indices,
    int nao, int kp, const int* pair_rank);
extern "C" int int8dfk_sm100_prepare_g1_screened_tridir_maps(
    uint64_t stream, const int* row_offsets, const int* columns,
    int* pair_ids, int* coefficient_indices, int nao, int kp,
    const int* pair_rank);
extern "C" int int8dfk_sm100_scale_occupied_columns(
    uint64_t stream, const double* input, const double* occupations,
    double* output, int64_t nao, int64_t columns, int64_t live);
extern "C" int int8dfk_sm100_gather_scale_occupied_columns(
    uint64_t stream, const double* input, const double* occupations,
    const int* selected, double* output, int64_t nao, int64_t input_columns,
    int64_t output_stride, int64_t live);
extern "C" int int8dfk_sm100_prepare_g1_b_base(
    uint64_t stream, const double* coefficient, int8_t* digits,
    double* scales, const double* rowmax, double* base,
    double* maximum_norm, int nao, int nocc, int coefficient_stride,
    int njp, int kp,
    int naop, double multiplier, const double* occupations);
extern "C" int int8dfk_sm100_prepare_g1_b_base_transposed(
    uint64_t stream, const double* coefficient, int8_t* digits,
    double* scales, const double* rowmax, double* base,
    double* maximum_norm, int nao, int nocc, int coefficient_stride,
    int njp, int kp,
    int naop, double multiplier, const double* occupations);
extern "C" int int8dfk_sm100_g1_fused64_ws3(
    uint64_t stream, const int8_t* a_codes, const int8_t* b_codes,
    const double* a_scales, const double* b_scales,
    const double* weights, int8_t* output_codes,
    const double* output_base, int n_i_pad, int n_i_real, int nao,
    int naux, int nocc, int kp, int njp, int naop, int output_kp,
    int packed);
extern "C" int int8dfk_sm100_g1_fused64_supported(int kp, int njp);
extern "C" int int8dfk_sm100_g1_fused64_tridir_b_ws3(
    uint64_t stream, const int8_t* triangle, const int* pair_ids,
    const int8_t* coefficient_codes_transposed,
    const int* coefficient_indices, const int* kc_off,
    const double* a_scales_mu_p,
    const double* b_scales, const double* weights,
    int8_t* output_codes, const double* output_base,
    int nao, int naux, int nocc, int kp, int njp,
    int naop, int output_kp, int b_direct, int64_t tri_npair,
    int l_begin, int l_block, int b_nu_extent);
extern "C" int int8dfk_sm100_g2_fused64(
    uint64_t stream, const int8_t* codes, const double* base,
    double* output, int nao, int naop, int kp, int split_k,
    int triangle, int tile_map, const uint8_t* nonzero_mask,
    const uint8_t* output_tile_mask, int zero_output);
extern "C" int int8dfk_sm100_g2_fused64_mask(
    uint64_t stream, const int8_t* codes, uint8_t* mask, int naop, int kp);
extern "C" int int8dfk_sm100_transpose_digit_scales(
    uint64_t stream, const double* scales_p_mu, double* scales_mu_p,
    int64_t naux, int64_t nao, int l_block);
extern "C" int int8dfk_sm100_untranspose_digit_scales(
    uint64_t stream, const double* scales_mu_p, double* scales_p_mu,
    int64_t naux, int64_t nao, int l_block);
extern "C" int int8dfk_sm100_gather_digit_lblock(
    uint64_t stream, const int8_t* digits, int8_t* block_digits,
    int64_t pair_count, int64_t row_stride, int64_t l_begin,
    int64_t span, int planes);
extern "C" int int8dfk_sm100_scatter_digit_lblock(
    uint64_t stream, const int8_t* block_digits, int8_t* digits,
    int64_t pair_count, int64_t row_stride, int64_t l_begin,
    int64_t span, int planes);
extern "C" int int8dfk_sm100_digit_j_output_block(
    uint64_t stream, const int8_t* block_digits, const double* block_scales,
    const double* gamma_block, double* vj, int l_valid, int span, int nao,
    const int* pair_rank, int64_t solve_pair_count, int accumulate);
extern "C" int int8dfk_sm100_gather_digit_scale_block(
    uint64_t stream, const double* scales_mu_p,
    double* block_scales_mu_p, int64_t naux, int64_t nao,
    int l_begin, int l_block);
extern "C" int int8dfk_sm100_expand_b_digits(
    uint64_t stream, const int8_t* digits, const double* scales,
    double* b_mu_p_r, int64_t naux, int64_t nao);
extern "C" int int8dfk_sm100_digit_j(
    uint64_t stream, const int8_t* digits, const double* scales,
    const double* dm, double* partial, double* gamma, double* vj,
    int naux, int nao, int nspin, int l_block, int scale_block,
    const int* pair_rank, int64_t solve_pair_count);
extern "C" int int8dfk_sm100_gamma_from_g1_codes(
    uint64_t stream, const int8_t* codes, const double* weights,
    double* partials, double* gamma, int nao, int naop, int ncol,
    int naux, int output_kp);
extern "C" int int8dfk_sm100_prepare_gamma_weights(
    uint64_t stream, const double* output_base,
    const double* coefficient, double* weights, int nao, int nocc,
    int ncol, int coefficient_stride, double multiplier);
extern "C" int int8dfk_sm100_digit_j_output(
    uint64_t stream, const int8_t* digits, const double* scales,
    const double* gamma, double* vj, int naux, int nao, int nspin,
    int l_block, int scale_block,
    const int* pair_rank, int64_t solve_pair_count);
extern "C" uint64_t int8dfk_sm100_zc32_max_encoded_bytes(uint64_t nbytes);
extern "C" uint64_t int8dfk_sm100_zc32_encode_workspace_bytes(uint64_t nbytes);
extern "C" int int8dfk_sm100_zc32_analyze(
    uint64_t stream, const uint8_t* input, uint64_t nbytes,
    void* workspace, uint64_t workspace_bytes,
    uint64_t* encoded_nbytes_host);
// Async first pass used by the pair-group setup pipeline.  Unlike the legacy
// analyze ABI this leaves the live-chunk count on device, so two adjacent
// pieces can be analysed before one host-side stream drain.
extern "C" int int8dfk_sm100_zc32_analyze_async(
    uint64_t stream, const uint8_t* input, uint64_t nbytes,
    void* workspace, uint64_t workspace_bytes,
    uint32_t* live_chunks_device);
extern "C" int int8dfk_sm100_zc32_pack_analyzed(
    uint64_t stream, const uint8_t* input, uint64_t nbytes,
    uint8_t* output, uint64_t output_capacity,
    const void* workspace, uint64_t workspace_bytes);
extern "C" int int8dfk_sm100_zc32_pack_analyzed_exact(
    uint64_t stream, const uint8_t* input, uint64_t nbytes,
    uint8_t* output, uint64_t output_capacity,
    const void* workspace, uint64_t workspace_bytes,
    uint64_t encoded_nbytes);
extern "C" int int8dfk_sm100_zc32_encode(
    uint64_t stream, const uint8_t* input, uint64_t nbytes,
    uint8_t* output, uint64_t output_capacity,
    void* workspace, uint64_t workspace_bytes);
extern "C" int int8dfk_sm100_zc32_decode(
    uint64_t stream, const uint8_t* encoded, uint64_t encoded_nbytes,
    uint8_t* output, uint64_t output_nbytes, int mode);
extern "C" int int8dfk_sm100_storage_ablation_scatter_fp64(
    uint64_t stream, const double* stage, const int* slot_rank, double* tile,
    int64_t used, int64_t naux, int64_t tile_begin, int64_t tile_pairs,
    int64_t common_span);
extern "C" int int8dfk_sm100_storage_ablation_compare_bytes(
    uint64_t stream, const uint8_t* expected, const uint8_t* decoded,
    uint64_t nbytes, uint32_t* mismatch);
extern "C" int int8dfk_sm100_pack_dm_triangle(
    uint64_t stream, const double* dm, double* dm_triangle,
    int nao, int nspin);
extern "C" int int8dfk_sm100_expand_j_triangle(
    uint64_t stream, const double* j_triangle, double* vj,
    int nao, int nspin);
extern "C" int int8dfk_sm100_transpose_int3c_mnp_to_pmn(
    uint64_t stream, const double* source_mnp, double* destination_pmn,
    int64_t mu0, int64_t mu_count, int64_t naux, int64_t nao);
extern "C" int int8dfk_sm100_symmetrize_int3c_upper(
    uint64_t stream, double* int3c, int64_t naux, int64_t nao,
    int shell_size);
extern "C" int int8dfk_sm100_scatter_int3c_block(
    uint64_t stream, const double* source, double* destination,
    const int* ao_order, int64_t naux, int64_t nao,
    int i0, int j0, int ni, int nj, int mirror);
extern "C" int int8dfk_sm100_metric_2c(
    uint64_t stream, int lp, int lq,
    const int* bra_shells, int nbra, const int* ket_shells, int nket,
    const int* atm, const int* bas, const double* env, const int* ao_loc,
    int aux_cart_base, int naux_cart,
    double* workspace, int64_t workspace_stride, double* output,
    int normalize_spherical, int mirror);
extern "C" int int8dfk_sm100_metric_2c_exact(
    uint64_t stream, int lp, int lq,
    const int* bra_shells, int nbra, const int* ket_shells, int nket,
    const int* atm, const int* bas, const double* env, const int* ao_loc,
    int aux_cart_base, int naux_cart, double* output,
    int normalize_spherical, int mirror);
extern "C" int int8dfk_sm100_dense_j(
    uint64_t stream, const double* b_mu_p_r, const double* dm,
    double* gamma, double* vj, int naux, int nao, int nspin);
extern "C" int int8dfk_sm100_reduce_j_gamma(
    uint64_t stream, const double* partial_mu_p, double* gamma,
    int naux, int nao);
extern "C" int int8dfk_sm100_arch(void);
extern "C" const char* int8dfk_sm100_int8_manifest_json(void);
extern "C" int int8dfk_sm100_g1_tridir_b_ws3_supported(
    int kp, int njp, int b_direct);
extern "C" int int8dfk_sm100_g1_tridir_b_ws3_max_njp(
    int kp, int b_direct);
extern "C" const char* int8dfk_sm100_g1_tridir_manifest_json(void);

namespace {

// The production resident/storage pipeline is still the sealed five-plane
// implementation.  Precision grades above five are under development and do
// not yet own the L-block storage paths below, so keep their physical plane
// count explicit instead of leaving the historical symbol undefined.
constexpr int kResidentDigitCount = 5;

thread_local std::string g_last_error;

struct StatusError : std::runtime_error {
    int32_t status;
    StatusError(int32_t code, const std::string& message)
        : std::runtime_error(message), status(code) {}
};

[[noreturn]] void invalid(const std::string& message) {
    throw StatusError(INT8DFK_STATUS_INVALID_ARGUMENT, message);
}

[[noreturn]] void invalid_state(const std::string& message) {
    throw StatusError(INT8DFK_STATUS_INVALID_STATE, message);
}

[[noreturn]] void unsupported(const std::string& message) {
    throw StatusError(INT8DFK_STATUS_UNSUPPORTED, message);
}

void cuda_check(cudaError_t error, const char* operation) {
    if (error == cudaSuccess) return;
    std::ostringstream out;
    out << operation << ": " << cudaGetErrorName(error) << " ("
        << cudaGetErrorString(error) << ')';
    const int32_t status = error == cudaErrorMemoryAllocation
        ? INT8DFK_STATUS_OUT_OF_MEMORY : INT8DFK_STATUS_CUDA_ERROR;
    throw StatusError(status, out.str());
}

void cublas_check(cublasStatus_t status, const char* operation) {
    if (status == CUBLAS_STATUS_SUCCESS) return;
    std::ostringstream out;
    out << operation << ": cuBLAS status " << static_cast<int>(status);
    throw StatusError(INT8DFK_STATUS_INTERNAL, out.str());
}

uint64_t checked_mul(uint64_t left, uint64_t right, const char* label) {
    if (right != 0 && left > std::numeric_limits<uint64_t>::max() / right) {
        invalid(std::string(label) + " size overflows uint64");
    }
    return left * right;
}

uint64_t checked_add(uint64_t left, uint64_t right, const char* label) {
    if (left > std::numeric_limits<uint64_t>::max() - right) {
        invalid(std::string(label) + " size overflows uint64");
    }
    return left + right;
}

uint64_t align_up_bytes(uint64_t value, uint64_t alignment,
                        const char* label) {
    if (!alignment) invalid(std::string(label) + " alignment is zero");
    const uint64_t remainder = value % alignment;
    return remainder ? checked_add(value, alignment - remainder, label) : value;
}

void cusolver_check(cusolverStatus_t status, const char* operation) {
    if (status == CUSOLVER_STATUS_SUCCESS) return;
    std::ostringstream out;
    out << operation << ": cuSOLVER status " << static_cast<int>(status);
    throw StatusError(INT8DFK_STATUS_INTERNAL, out.str());
}

template <typename T>
void require_v1(const T* value, const char* label) {
    if (value == nullptr) invalid(std::string(label) + " is null");
    if (value->abi_version != INT8DFK_ABI_VERSION) {
        std::ostringstream out;
        out << label << ".abi_version=" << value->abi_version
            << ", library ABI=" << INT8DFK_ABI_VERSION;
        invalid(out.str());
    }
    if (value->struct_size < sizeof(T)) {
        std::ostringstream out;
        out << label << ".struct_size=" << value->struct_size
            << ", required >= " << sizeof(T);
        invalid(out.str());
    }
}

// A double that reached the report through an aborted build can be NaN, and
// `nan`/`inf` are not JSON -- `json.loads` then fails on the whole document, so
// one undefined probe value would make every other field unreadable.  Emit
// `null` instead: undefined is what it means, and every JSON reader accepts it.
struct JsonNumber {
    double value;
};

std::ostream& operator<<(std::ostream& out, JsonNumber number) {
    if (std::isfinite(number.value)) return out << number.value;
    return out << "null";
}

std::string json_escape(const std::string& input) {
    std::ostringstream out;
    for (const unsigned char c : input) {
        switch (c) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(c) << std::dec;
                } else {
                    out << static_cast<char>(c);
                }
        }
    }
    return out.str();
}

const int8dfk::generated::ConfigMeta* find_meta(const std::string& name) {
    const auto& table = int8dfk::generated::kConfigMeta;
    const auto it = std::find_if(table.begin(), table.end(), [&](const auto& row) {
        return name == row.name;
    });
    return it == table.end() ? nullptr : &*it;
}

bool allowed_enum(const char* allowed, const std::string& value) {
    std::istringstream in(allowed);
    std::string token;
    while (std::getline(in, token, '|')) {
        if ((token == "<empty>" && value.empty()) || token == value) return true;
    }
    return false;
}

void validate_config_value(const int8dfk::generated::ConfigMeta& meta,
                           const std::string& value, bool production) {
    if (production && std::string(meta.availability) != "production"
            && value != meta.default_value) {
        invalid(std::string(meta.name) +
                " is development-only in a production context");
    }
    const std::string type(meta.type);
    if (type == "tombstone") {
        if (value != "0") {
            invalid("INT8_ARTIFACT is removed; tombstone value 0 is the only valid value");
        }
    } else if (type == "enum") {
        if (!allowed_enum(meta.allowed, value)) {
            invalid(std::string(meta.name) + "=" + value +
                    ": allowed values are " + meta.allowed);
        }
    } else if (type == "bool") {
        if (value != "0" && value != "1") {
            invalid(std::string(meta.name) + " must be 0 or 1");
        }
    } else if (type == "int") {
        if (value.empty() && std::strstr(meta.allowed, "<empty>") != nullptr) return;
        char* end = nullptr;
        errno = 0;
        (void)std::strtoll(value.c_str(), &end, 10);
        if (errno || end == value.c_str() || *end != '\0') {
            invalid(std::string(meta.name) + " must be an integer");
        }
    } else if (type == "float") {
        if (value.empty() && std::strstr(meta.allowed, "<empty>") != nullptr) return;
        char* end = nullptr;
        errno = 0;
        const double number = std::strtod(value.c_str(), &end);
        if (errno || end == value.c_str() || *end != '\0' || !std::isfinite(number)) {
            invalid(std::string(meta.name) + " must be a finite float");
        }
    }
}

uint64_t fnv1a(uint64_t hash, const char* data, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        hash ^= static_cast<unsigned char>(data[i]);
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

struct ConfigValue {
    std::string value;
    std::string source;
    // `mutable` so a consumption can be recorded through a `const` context.
    // Every real read site takes `const int8dfk_context*`.
    mutable uint64_t reads = 0;
};

struct EventSlot {
    cudaEvent_t ready = nullptr;

    // stream, but the direct-digit J runs on the decode stream when J and K
    // overlap.  Without this the J kernel could read `symscale_dm` while it was
    // still being written -- a race whose symptom was that `G1_SCREEN=0` and
    // `G1_SCREEN=1` stopped agreeing, with values that moved between runs.
    cudaEvent_t inputs = nullptr;
    cudaEvent_t decoded = nullptr;
    cudaEvent_t j_done = nullptr;
    cudaEvent_t done = nullptr;
    bool active = false;
    bool transient_allocation = false;
};

struct DiskBounceSlot {
    void* data = nullptr;
    uint64_t bytes = 0;
    cudaEvent_t copied = nullptr;
    bool active = false;
};

// Receipt-only I/O microscope.  The existing payload/call counters describe
// what was transferred, while these counters separate time spent inside the
// filesystem calls from host-side waiting for a bounded bounce slot.  The
// service totals intentionally sum concurrent worker time; `disk_read_wait_*`
// below records the exposed/critical-path wait separately.
struct DiskIoAccounting {
    std::atomic<uint64_t> read_service_ns{0};
    std::atomic<uint64_t> read_service_bytes{0};
    std::atomic<uint64_t> write_service_ns{0};
    std::atomic<uint64_t> write_service_bytes{0};
};

void record_disk_io(DiskIoAccounting* accounting, bool write,
                    uint64_t bytes,
                    std::chrono::steady_clock::time_point begin) {
    if (!accounting) return;
    const uint64_t elapsed = elapsed_ns(begin);
    if (write) {
        accounting->write_service_ns.fetch_add(elapsed,
                                                std::memory_order_relaxed);
        accounting->write_service_bytes.fetch_add(bytes,
                                                   std::memory_order_relaxed);
    } else {
        accounting->read_service_ns.fetch_add(elapsed,
                                               std::memory_order_relaxed);
        accounting->read_service_bytes.fetch_add(bytes,
                                                  std::memory_order_relaxed);
    }
}

class DiskIoPool {
  public:
    explicit DiskIoPool(int thread_count) {
        if (thread_count <= 0) invalid("disk I/O pool requires at least one thread");
        workers_.reserve(static_cast<size_t>(thread_count));
        try {
            for (int index = 0; index < thread_count; ++index) {
                workers_.emplace_back([this]() { worker_loop(); });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    DiskIoPool(const DiskIoPool&) = delete;
    DiskIoPool& operator=(const DiskIoPool&) = delete;

    ~DiskIoPool() noexcept { shutdown(); }

    std::future<void> submit(std::function<void()> function) {
        auto task = std::make_shared<std::packaged_task<void()>>(
            std::move(function));
        std::future<void> result = task->get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopping_) invalid_state("disk I/O pool is stopping");
            jobs_.emplace_back([task]() { (*task)(); });
        }
        ready_.notify_one();
        return result;
    }

    int thread_count() const noexcept {
        return static_cast<int>(workers_.size());
    }

  private:
    void worker_loop() noexcept {
        while (true) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock, [this]() { return stopping_ || !jobs_.empty(); });
                if (stopping_ && jobs_.empty()) return;
                job = std::move(jobs_.front());
                jobs_.pop_front();
            }
            job();
        }
    }

    void shutdown() noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
        workers_.clear();
    }

    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::function<void()>> jobs_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;
};

std::atomic<uint64_t> g_disk_file_sequence{0};

enum ContextState : uint32_t { STATE_CREATED = 1, STATE_BUILT = 2 };
enum DenseBuildSource : uint32_t {
    DENSE_SOURCE_NONE = 0,
    DENSE_SOURCE_HOST = 1,
    DENSE_SOURCE_DEVICE = 2,
    DENSE_SOURCE_MIXED = 3,
    DENSE_SOURCE_NATIVE = 4,
};

using GintInitFn = void (*)(void**, double, int*, int*, int*, int,
                            int*, int, int*, int, double*);
using GintDeleteFn = void (*)(void**);
using GintFillFn = int (*)(cudaStream_t, void*, double*, int, int*, int*,
                           int*, int*, int, int, int, double);
using GintFillBatchFn = int (*)(cudaStream_t, void*, double* const*,
                                const int*, const int*, const int*, int, int,
                                const int*, const int*, int, const int*, int,
                                double);
using GintBpcacheGuardVersionFn = int (*)();

int g_library_anchor = 0;

template <typename Function>
Function load_function(void* library, const char* name) {
    dlerror();
    void* symbol = dlsym(library, name);
    const char* error = dlerror();
    if (error || !symbol) {
        throw StatusError(INT8DFK_STATUS_UNSUPPORTED,
                          std::string("native dependency is missing ") + name +
                          (error ? std::string(": ") + error : ""));
    }
    static_assert(sizeof(Function) == sizeof(symbol),
                  "POSIX function and object pointers must have equal size");
    Function function = nullptr;
    std::memcpy(&function, &symbol, sizeof(function));
    return function;
}

}  // namespace

// Emit a pre-encoded JSON object list; the elements are produced by
// `record_aot_miss` and are already valid JSON.
std::string join_json(const std::vector<std::string>& items) {
    std::string out = "[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) out += ",";
        out += items[i];
    }
    out += "]";
    return out;
}

struct int8dfk_context {
    std::recursive_mutex mutex;
    int device = 0;
    int multiprocessor_count = 0;
    bool production = false;
    ContextState state = STATE_CREATED;
    std::unordered_map<std::string, ConfigValue> config;
    int8dfk::precision::Grade precision = int8dfk::precision::grade(5);

    // Opt-in byte snapshots for parity diagnostics.  They are disabled for
    // every production context unless the diagnostic C entry point is called
    // before build, so a large metric never becomes accidental residency.
    uint32_t debug_capture_flags = 0;
    // Storage-only ablation hook.  Bulk payloads never leave VRAM: bounded
    // FP64 solves are scattered into a compact pair-tile/L-block buffer,
    // encoded and decoded by production ZC32, and byte-compared on device.
    // Only aggregate counters and the final mismatch scalar reach the host.
    bool storage_ablation_enabled = false;
    uint64_t storage_ablation_tile_budget = 0;
    int64_t storage_ablation_pair_tile = 0;
    int64_t storage_ablation_total_pairs = 0;
    int64_t storage_ablation_naux = 0;
    int64_t storage_ablation_tile_begin = 0;
    int64_t storage_ablation_tile_pairs = 0;
    int64_t storage_ablation_tile_filled = 0;
    int64_t storage_ablation_expected_rank = 0;
    int storage_ablation_span = 0;
    double* storage_ablation_raw = nullptr;
    uint8_t* storage_ablation_encoded = nullptr;
    uint8_t* storage_ablation_decoded = nullptr;
    void* storage_ablation_workspace = nullptr;
    uint32_t* storage_ablation_mismatch_device = nullptr;
    uint64_t storage_ablation_raw_capacity = 0;
    uint64_t storage_ablation_frame_capacity = 0;
    uint64_t storage_ablation_encoded_capacity = 0;
    uint64_t storage_ablation_workspace_capacity = 0;
    uint64_t storage_ablation_raw_physical_bytes = 0;
    uint64_t storage_ablation_zc32_payload_bytes = 0;
    uint64_t storage_ablation_zc32_metadata_bytes = 0;
    uint64_t storage_ablation_zc32_padding_bytes = 0;
    uint64_t storage_ablation_zc32_aligned_bytes = 0;
    uint64_t storage_ablation_chunks = 0;
    uint64_t storage_ablation_zero_chunks = 0;
    uint64_t storage_ablation_tiles = 0;
    bool storage_ablation_byte_exact = true;
    double* debug_cprov = nullptr;
    double* debug_rhs = nullptr;
    double* debug_solved = nullptr;
    double* debug_last_ao_cart = nullptr;
    double* debug_last_ao_j = nullptr;
    int8_t* debug_provisional_digits = nullptr;
    double* debug_g1_coefficient = nullptr;
    int8_t* debug_g1_b_codes = nullptr;
    double* debug_g1_b_scales = nullptr;
    int8_t* debug_g1_output_codes = nullptr;
    double* debug_g1_output_base = nullptr;
    double* debug_g1_gamma = nullptr;
    int* debug_slot_ranks = nullptr;
    uint64_t debug_cprov_bytes = 0;
    uint64_t debug_solved_bytes = 0;
    uint64_t debug_slot_rank_bytes = 0;
    uint64_t debug_last_ao_cart_bytes = 0;
    uint64_t debug_last_ao_j_bytes = 0;
    uint64_t debug_provisional_digit_bytes = 0;
    uint64_t debug_g1_coefficient_bytes = 0;
    uint64_t debug_g1_b_code_bytes = 0;
    uint64_t debug_g1_b_scale_bytes = 0;
    uint64_t debug_g1_output_code_bytes = 0;
    uint64_t debug_g1_output_base_bytes = 0;
    uint64_t debug_g1_gamma_bytes = 0;

    cudaMemPool_t memory_pool = nullptr;
    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaStream_t decode_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cusolverDnHandle_t cusolver = nullptr;
    // Setup phase timings.  The report had none, so `setup` was attributed by
    // arithmetic rather than measurement -- which is exactly how the earlier
    // "int3c2e dominates" reading went wrong.  Four CUDA event pairs cost
    // microseconds and make the split observable.
    // Scratch for factorizing an untagged density into the tagged path's
    // coefficient layout.  Allocated on first use and kept: the untagged call
    // happens once per SCF, but per-call alloc/free would serialise with the
    // pool.
    // Persistent `w` of the rank-1 diagonal similarity, plus the per-call
    // scratch its boundary transform needs.
    double* symscale_w = nullptr;
    int64_t symscale_w_nao = 0;
    double* symscale_dm = nullptr;
    double* symscale_coeff = nullptr;
    // Both scratches are sized `nspin * nao^2`, and one context serves RHF and
    // UHF calls in either order.  Allocating on first use without recording the
    // size overflowed them by a whole `nao^2` block whenever an RHF call came
    // first -- a heap corruption whose visible symptom was whatever allocation
    // happened to sit behind them (`A11`: the resident ZC32 blob, which then
    // decoded to a J outside the span of B).
    uint64_t symscale_scratch_bytes = 0;
    double* density_factor = nullptr;
    double* density_vectors = nullptr;
    double* density_values = nullptr;
    double* density_workspace = nullptr;
    int* density_info = nullptr;
    int density_workspace_elements = 0;


    double setup_phase_ms[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    const char* last_metric_solve = "fp64-trsm";
    int metric_i8_ndig = 0;
    int metric_i8_mts = 0;
    int metric_i8_terms = 0;
    int metric_i8_planes = 0;
    uint64_t metric_i8_gemm_calls = 0;
    double metric_i8_prepare_ms = 0.0;
    // Host wall clock for the two C++ sections that never touch a CUDA event:
    // descriptor/basis preprocessing and the whole `build_gint` call.  Legacy's
    // setup is host-bound (`setup-host-bound-verdict`), so a device-only split
    // would have attributed this to the wrong side.
    // [0] basis/descriptor preprocessing, [1] whole build_gint, [2] pair-list
    // construction, [3] libgint basis-cache init, [4] the int3c2e block loop,
    // [5] the native MD Schwarz (ab|ab) evaluation.


    double setup_host_ms[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    // Detailed host-preprocess microscope.  Unlike setup_host_ms[0], these are
    // non-overlapping leaves inside make_gint_host_plan plus the legacy dense
    // auxiliary-transform scan in core.cpp.  Kept separate so optimization
    // work can prove which source of exposed host time actually moved.
    double setup_preprocess_ms[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    // Host allocations which sit between the native plan and libgint init.
    // Keep these outside setup_host_ms so the established bucket indices stay
    // stable while large hidden allocations remain attributable.
    double setup_host_detail_ms[1] = {0.0};
    // L-block resources are independent of the first density/MO shape, so
    // prepare them during build rather than charging the first get_jk call.
    double setup_lblock_ring_ms = 0.0;
    // One caller/decode/done event slot is shape-independent and is likewise
    // prewarmed during build; additional slots remain demand-driven for true
    // concurrent callers.
    double setup_event_pool_ms = 0.0;
    bool setup_resources_eager = true;
    double setup_trim_ms = 0.0;
    uint64_t setup_trim_calls = 0;
    void* nvcomp_library = nullptr;
    void* gint_library = nullptr;
    GintInitFn gint_init = nullptr;
    GintDeleteFn gint_delete = nullptr;
    GintFillFn gint_fill = nullptr;
    GintFillBatchFn gint_fill_batch = nullptr;
    void* pinned_arena = nullptr;
    size_t pinned_arena_bytes = 0;
    // Per-context accounting for the large host-backed stream payload.  The
    // old process-global THP/plain byte counters could prove placement but not
    // distinguish page population, CUDA registration, or an allocation
    // fallback.  These atomics are also safe for pair-group's worker thread.
    PinnedAllocLedger pinned_alloc_ledger;
    std::vector<EventSlot> events;
    int disk_fd = -1;
    std::string disk_path;
    // The legacy whole-payload disk tier remains a single file.  Native
    // block-framed storage may stripe complete frames round-robin over several
    // ephemeral files so GPFS can schedule independent allocation targets.
    // `disk_fd`/`disk_path` alias shard zero for the existing public receipt.
    std::vector<int> lblock_disk_fds;
    std::vector<std::string> lblock_disk_paths;
    std::vector<uint32_t> lblock_disk_shards;
    std::vector<uint64_t> lblock_disk_file_bytes_by_shard;
    std::vector<uint64_t> lblock_disk_preallocated_bytes_by_shard;
    bool disk_unlinked = false;
    bool disk_odirect = false;
    bool disk_crc_enabled = false;
    uint32_t disk_crc32 = 0;
    uint64_t disk_payload_bytes = 0;
    uint64_t disk_file_bytes = 0;
    uint64_t disk_chunk_bytes = 0;


    uint64_t disk_stripe_bytes = 0;
    uint64_t disk_write_stripe_bytes = 0;
    uint64_t disk_digit_bytes = 0;
    uint64_t disk_digit_offset = 0;
    uint64_t disk_scale_bytes = 0;
    std::vector<DiskBounceSlot> disk_slots;


    struct PendingLblockRead {
        std::vector<std::future<void>> stripes;
        int64_t block = -1;
        uint64_t exact_bytes = 0;
        std::chrono::steady_clock::time_point submitted_at{};
        // I/O and CRC/accounting may be completed at the public store-ready
        // boundary before the first SCF consumes this bounce.  Keep that
        // state distinct from an in-flight read so wait_ready() does not turn
        // a setup prefetch into a duplicate runtime read.
        bool ready = false;
        // The first completed disk frame can be read while the setup writer
        // finishes its tail.  Keep the origin explicit so the report proves
        // that the first SCF consumed that setup-side prefetch.
        bool setup_prefetch = false;
    };
    std::vector<PendingLblockRead> lblock_disk_pending;


    std::vector<std::vector<std::future<void>>> lblock_disk_write_pending;
    // With write overlap enabled, the final frame and fsync continue after
    // build_gint returns.  Runtime reads use a separate bounce slot, so the
    // completed prefix can feed the first SCF without racing the tail writer.
    std::future<void> lblock_disk_finalize;
    std::exception_ptr lblock_disk_finalize_error;
    std::vector<DiskBounceSlot> lblock_disk_write_tail_slots;
    int64_t lblock_disk_write_block = -1;
    int64_t lblock_disk_finalize_block = -1;
    std::vector<int64_t> lblock_disk_finalize_blocks;
    bool lblock_disk_setup_scf_pipeline = false;
    std::atomic<uint64_t> lblock_disk_tail_write_ns{0};
    std::atomic<uint64_t> lblock_disk_tail_fsync_ns{0};
    std::atomic<bool> lblock_disk_finalize_done{false};


    uint64_t lblock_disk_max_io_bytes = 0;
    uint64_t lblock_disk_slot_bytes = 0;
    std::unique_ptr<DiskIoPool> disk_io_pool;
    int disk_io_threads = 0;
    bool disk_write_overlap = false;
    // O_DIRECT stripes must stay below a preallocated EOF or many filesystems
    // serialize them behind an exclusive extending-write lock.  The extent is
    // estimated from the first frame and trimmed to the exact payload at
    // finalize; unsupported filesystems fall back to the old append path.
    bool lblock_disk_preallocation_enabled = true;
    bool lblock_disk_preallocation_used = false;
    uint64_t lblock_disk_preallocated_bytes = 0;
    // Pair-group provisional piece spill file.  This is deliberately separate
    // from the final L-block disk file: provisional frames disappear after
    // setup assembly and must not make a host-pinned final stream look like a
    // persistent disk tier in the report.
    int pgroup_disk_fd = -1;
    std::string pgroup_disk_path;
    bool pgroup_disk_unlinked = false;
    bool pgroup_disk_odirect = false;
    DiskBounceSlot pgroup_disk_slot;

    std::unique_ptr<DiskIoPool> pgroup_disk_io_pool;
    uint64_t pgroup_disk_stripe_bytes = 0;
    int pgroup_disk_io_threads = 0;

    bool pgroup_disk_punch = false;
    uint64_t pgroup_disk_punched_bytes = 0;
    uint64_t pgroup_disk_file_bytes = 0;
    uint64_t pgroup_disk_write_bytes = 0;
    uint64_t pgroup_disk_read_bytes = 0;
    bool memory_pool_trim_pending = false;

    const double* dense_b = nullptr;
    double* dense_b_owned = nullptr;  // context-owned [P,mu,nu]
    double* dense_b_mu_p_r = nullptr; // context-owned [mu,P,r] GEMM layout
    double* dense_b_triangle = nullptr; // context-owned lossless [P,mu>=nu]
    int8_t* dense_b_digits = nullptr; // context-owned [digit,pair,P]
    double* dense_b_digit_scales = nullptr; // context-owned [P,mu]
    // TRIDIR scales are block-major [L-block,mu,L].  Full blocks use the
    // common L span; the final block uses align128(l_valid), so the aggregate
    // extent is only align128(naux).
    double* dense_b_digit_scales_direct = nullptr;
    uint64_t dense_b_digit_scales_direct_bytes = 0;
    int dense_b_digit_scales_direct_block = 0;
    int8_t* g1_a_codes = nullptr; // context-owned [5,n_i_pad,kp]
    double* g1_a_scales = nullptr; // context-owned [n_i_pad]
    double* g1_rowmax = nullptr; // context-owned max_P ||B[P,mu,:]||_2
    double* g1_weights = nullptr; // context-owned [256^-digit]
    int* g1_pair_ids = nullptr; // context-owned screened TRIDIR [mu,kp]
    int* g1_coefficient_indices = nullptr; // context-owned screened BDIR [mu,kp]
    int* g1_kc_off = nullptr; // context-owned per-128-row-block trip counts
    // The row-block prefix is indexed with `blocks_per_mu` in its stride.
    // A compact final L frame therefore needs its own prefix table whenever
    // its execution span is shorter than the common span.
    int* g1_kc_off_tail = nullptr;
    // Host-side screen handed from the native setup path to G1 map preparation.
    // Only a build that produced the tensor itself may set it: the screened
    // columns are exact-zero *because libgint never filled them*, so a
    // caller-supplied dense tensor must keep the analytic dense map.
    int8dfk::native::AoPairScreen pending_screen;
    double g1_screen_density = 1.0;
    uint64_t g1_screen_columns = 0;
    double g1_screen_kc_fraction = 1.0;
    uint64_t g1_a_persistent_bytes = 0;
    int g1_kp = 0;
    // Logical screened row width before mandatory 128/AOT rounding.  Dense
    // maps set this to nao.  Reporting it beside g1_kp makes KP waste directly
    // auditable for an arbitrary molecule.
    int g1_kp_live = 0;
    // The A column extent (`g1_kp`) may be narrower than the AO range once
    // the screened map compacts it (legacy's `W_max`); the coefficient digit
    // plane stays nu-indexed, so it keeps its own `pad128(nao)` extent.
    int g1_b_nu = 0;
    // Maximum/common G1_LBLK width after the balanced/pad128 setup rule.
    // Zero means the unblocked path.  A final frame may execute at a smaller
    // 128-aligned period recorded in `lblock_raw_spans`.
    int g1_l_block = 0;
    int g1_n_i_pad = 0;
    bool g1_tridir = false;
    bool g1_b_direct = false;


    struct HostSegment { uint8_t* pointer = nullptr; uint64_t bytes = 0; };
    std::vector<std::vector<HostSegment>> lblock_host;


    std::vector<uint8_t*> lblock_device;
    bool lblock_resident = false;
    std::vector<uint64_t> lblock_bytes;
    std::vector<int32_t> lblock_raw_spans;
    std::vector<uint64_t> lblock_raw_bytes;
    uint64_t lblock_host_bytes = 0;
    // Host-budget stream tier: blocks that exceed the pinned budget live as
    // individually decodable, 4096-aligned frames in the disk file.  Keeping
    // the L-block framing is what avoids ever materialising the full raw digit
    // tensor for physical NAO>4096 inputs.
    std::vector<uint64_t> lblock_disk_offsets;
    std::vector<uint64_t> lblock_disk_io_bytes;
    std::vector<uint32_t> lblock_disk_crc32;
    // Per-logical-frame receipt.  These counters are updated only by the
    // consumer-side rendezvous, never by disk workers, so report_locked can
    // snapshot them without adding synchronization to the I/O hot path.
    struct LBlockFrameReadReceipt {
        uint64_t verified_read_calls = 0;
        uint64_t setup_prefetch_read_calls = 0;
        uint64_t demand_submit_calls = 0;
        uint64_t wrong_block_recoveries = 0;
        uint64_t runtime_prefetch_hit_calls = 0;
        uint64_t setup_prefetch_hit_calls = 0;
        uint64_t runtime_prefetch_lead_ns = 0;
        uint64_t runtime_prefetch_lead_min_ns = UINT64_MAX;
        uint64_t runtime_prefetch_lead_max_ns = 0;
        uint64_t encoded_read_bytes = 0;
        uint64_t io_read_bytes = 0;
        uint64_t wait_calls = 0;
        uint64_t rendezvous_wait_ns = 0;
        uint64_t rendezvous_wait_max_ns = 0;
    };
    std::vector<LBlockFrameReadReceipt> lblock_frame_read_receipts;
    // Setup writer ownership is a shared stripe pool, independent of disk
    // shard count.  A frame can use several bounces; the primary slot is kept
    // for legacy diagnostics while the mask/owners below are authoritative for
    // write completion and the setup->SCF finalizer boundary.
    std::vector<uint32_t> lblock_disk_write_slots;
    std::vector<uint64_t> lblock_disk_write_slot_masks;
    std::vector<int64_t> lblock_disk_write_slot_owners;
    size_t lblock_disk_next_write_slot = 0;
    uint64_t lblock_disk_bytes = 0;          // exact encoded bytes on disk
    uint64_t lblock_raw_block_bytes = 0;
    uint64_t lblock_max_encoded_bytes = 0;
    int64_t lblock_span = 0;
    int64_t lblock_count = 0;
    int64_t lblock_pair_count = 0;
    int64_t lblock_naux = 0;


    int lblock_nbuf = 0;
    int lblock_nbuf_requested = 0;
    int lblock_nbuf_base = 0;
    std::string lblock_nbuf_auto_stop = "not_requested";
    std::vector<int8_t*> lblock_ring_raw;
    std::vector<uint8_t*> lblock_ring_comp;
    std::vector<cudaStream_t> lblock_ring_decode;
    std::vector<cudaEvent_t> lblock_ring_ready;
    std::vector<cudaEvent_t> lblock_ring_done;
    std::vector<cudaEvent_t> lblock_ring_copied;
    uint64_t lblock_issue = 0;
    uint64_t lblock_use = 0;
    uint64_t lblock_stage_calls = 0;
    uint64_t lblock_disk_demand_submits = 0;
    uint64_t lblock_disk_wrong_block_recoveries = 0;
    uint64_t lblock_disk_runtime_prefetch_hits = 0;
    uint64_t lblock_ring_bytes = 0;
    // One streamed L payload can feed every spin/occupied-column consumer in
    // the call.  These counters make the optimization auditable without
    // inferring it from wall time or from a tier name.
    uint64_t lblock_consumer_batch_calls = 0;
    uint64_t lblock_consumer_batch_consumers = 0;
    uint64_t lblock_consumer_batch_live_columns = 0;
    uint64_t lblock_consumer_batch_njp_columns = 0;
    uint64_t lblock_consumer_batch_transfer_passes_saved = 0;
    uint64_t lblock_consumer_batch_stage_calls_saved = 0;
    uint64_t lblock_consumer_batch_upload_bytes_saved = 0;
    uint64_t lblock_consumer_batch_scratch_high_water_bytes = 0;
    uint64_t lblock_consumer_batch_state_high_water_bytes = 0;
    std::string lblock_consumer_batch_last_status = "not_evaluated";


    std::vector<uint8_t*> pgroup_piece_host;
    std::vector<uint8_t*> pgroup_piece_device;
    std::vector<uint64_t> pgroup_piece_bytes;
    std::vector<uint64_t> pgroup_piece_disk_offsets;
    std::vector<uint64_t> pgroup_piece_disk_io_bytes;
    std::vector<int64_t> pgroup_pair_begin;
    int64_t pgroup_count = 0;
    int64_t pgroup_max_pairs = 0;
    int64_t pgroup_span = 0;
    int64_t pgroup_blocks = 0;
    uint64_t pgroup_piece_total_bytes = 0;
    uint64_t pgroup_piece_device_bytes = 0;
    uint64_t pgroup_piece_host_bytes = 0;
    uint64_t pgroup_piece_disk_bytes = 0;
    uint64_t pgroup_piece_device_budget = 0;
    uint64_t pgroup_piece_host_budget = 0;
    uint64_t pgroup_piece_device_high_water = 0;
    uint64_t pgroup_async_host_jobs = 0;
    uint64_t pgroup_async_disk_jobs = 0;
    uint64_t pgroup_async_slot_wait_ns = 0;
    std::string pgroup_piece_policy = "legacy-host";


    bool pgroup_piece_pinned = true;
    int8_t* dense_b_digits_host = nullptr; // pinned host stream payload
    double* dense_b_digit_scales_host = nullptr; // pinned host stream scales
    uint64_t dense_b_digits_host_bytes = 0;
    uint64_t dense_b_digit_scales_host_bytes = 0;
    uint64_t dense_b_digits_raw_bytes = 0;
    uint64_t dense_b_digits_encoded_bytes = 0;
    uint64_t dense_b_digits_device_bytes = 0;
    bool dense_b_digits_zc32 = false;
    double* dense_jk_scratch = nullptr; // stream-ordered reusable gamma/work
    uint64_t dense_jk_scratch_bytes = 0;
    // Maximum useful size of the small reusable J/tagged workspace.  Large
    // production AOT calls retain their own direct scratch, so allocating this
    // second buffer during setup only raises both setup and SCF high-water
    // marks.  Materialize it on the first call that can actually use it.
    uint64_t dense_jk_scratch_capacity_bytes = 0;
    double* dense_direct_scratch = nullptr; // retained until tagged-MO transition
    uint64_t dense_direct_scratch_bytes = 0;
    DenseBuildSource dense_build_source = DENSE_SOURCE_NONE;
    bool dense_raw_factorized = false;
    std::string raw_input_layout = "none";
    uint64_t setup_temporary_high_water_bytes = 0;
    int64_t naux = 0;
    int64_t nao = 0;
    int molecule_charge = 0;
    int molecule_spin = 0;
    int molecule_nelectron = -1;

    uint64_t build_count = 0;
    uint64_t jk_calls = 0;
    uint64_t reconfigure_count = 0;
    std::atomic<uint64_t> failure_count{0};
    uint64_t kernel_launches = 0;
    uint64_t scratch_high_water_bytes = 0;
    uint64_t persistent_bytes = 0;
    uint64_t tagged_mo_calls = 0;
    uint64_t tagged_fast_k_calls = 0;
    uint64_t native_occupation_calls = 0;
    uint64_t direct_dm_k_calls = 0;
    uint64_t transient_scratch_calls = 0;
    uint64_t transient_scratch_high_water_bytes = 0;
    uint64_t triangle_expand_calls = 0;
    uint64_t triangle_expand_bytes = 0;
    uint64_t digit_quantize_launches = 0;
    uint64_t aot_g1_builds = 0;
    uint64_t aot_g1_calls = 0;
    uint64_t aot_g2_calls = 0;
    uint64_t aot_manifest_misses = 0;
    // The baked grid comes from the public, molecule-independent profile.
    // Misses are observations only: they make out-of-profile execution loud
    // and auditable, but must never be fed back into the package profile from
    // an evaluation molecule set.
    std::vector<std::string> aot_manifest_miss_keys;
    void record_aot_miss(const char* reason, int64_t nao, int64_t naux,
                         int nocc, int kp, int njp) {
        ++aot_manifest_misses;
        std::ostringstream key;
        key << "{\"reason\":\"" << reason << "\",\"nao\":" << nao
            << ",\"naux\":" << naux << ",\"nocc\":" << nocc
            << ",\"kp\":" << kp << ",\"njp\":" << njp << "}";
        const std::string encoded = key.str();
        for (const auto& seen : aot_manifest_miss_keys) {
            if (seen == encoded) return;
        }
        if (aot_manifest_miss_keys.size() < 256) {
            aot_manifest_miss_keys.push_back(encoded);
        }
    }
    uint64_t g2_auto_split_calls = 0;
    uint64_t g2_nzskip_calls = 0;
    uint64_t j_k_overlap_calls = 0;
    int last_g2_split_k[2] = {0, 0};
    uint64_t digit_decode_calls = 0;
    uint64_t digit_decode_bytes = 0;
    uint64_t digit_upload_calls = 0;
    uint64_t digit_upload_bytes = 0;
    uint64_t zc32_encode_calls = 0;
    uint64_t zc32_decode_calls = 0;
    uint64_t disk_write_calls = 0;
    uint64_t disk_write_bytes = 0;
    uint64_t disk_read_calls = 0;
    uint64_t disk_read_bytes = 0;
    uint64_t disk_read_chunks = 0;
    uint64_t disk_read_jobs = 0;
    uint64_t disk_write_chunks = 0;
    uint64_t disk_write_jobs = 0;
    uint64_t disk_write_finalize_async_starts = 0;
    uint64_t disk_write_finalize_sync_fallbacks = 0;
    uint64_t disk_setup_prefetch_calls = 0;
    uint64_t disk_setup_prefetch_hits = 0;
    uint64_t disk_read_wait_ns = 0;
    uint64_t disk_read_wait_max_ns = 0;
    uint64_t disk_read_wait_calls = 0;
    uint64_t disk_write_slot_wait_ns = 0;
    uint64_t disk_write_d2h_ns = 0;
    uint64_t disk_writer_pool_slots = 0;
    uint64_t disk_writer_pool_bytes = 0;
    uint64_t disk_preallocate_calls = 0;
    uint64_t disk_preallocate_fallbacks = 0;
    uint64_t disk_preallocate_ns = 0;
    uint64_t disk_write_finalize_consumer_wait_ns = 0;
    DiskIoAccounting disk_io;
    bool lblock_store_async_engaged = false;
    uint64_t lblock_store_async_slots = 0;
    uint64_t lblock_store_async_jobs = 0;
    uint64_t lblock_store_async_slot_wait_ns = 0;
    uint64_t raw_stream_builds = 0;
    uint64_t raw_stream_chunks = 0;
    uint64_t density_factor_calls = 0;
    uint64_t gint_builds = 0;
    uint64_t gint_launches = 0;


    uint64_t gint_fill_calls = 0;
    uint64_t gint_batch_calls = 0;
    int gint_issue_threads = 1;
    uint64_t native_metric_launches = 0;
    uint64_t native_screening_builds = 0;
    uint64_t native_basis_builds = 0;
    uint64_t screening_pairs_total = 0;
    // Columns the metric solve actually ran over, and the full packed triangle
    // it would have run over before the compaction.  Reporting both is the only
    // way a probe can tell whether `INT8_TRSM_COMPACT` engaged.
    uint64_t solve_pair_count = 0;
    uint64_t solve_pair_total = 0;
    // Retained past the build: the digit planes are compacted with the solve,
    // so `get_jk` needs both directions -- `solve_pair_rank` to skip a screened
    // pair and `solve_pair_index` to recover (mu, nu) for a surviving column.
    int* solve_pair_rank = nullptr;
    int* solve_pair_index = nullptr;
    uint64_t screening_pairs_kept = 0;


    double probe_rowmax_max = 0.0;
    double probe_rowmax_sum = 0.0;
    double probe_scale_max = 0.0;
    double probe_scale_sum = 0.0;
    double probe_symw_max = 0.0;
    double probe_symw_min = 0.0;
    std::string dense_storage_tier = "none";
    std::string last_j_kernel = "none";
    // Where the J auxiliary vector came from.  "codes" is legacy's production
    // formulation (gamma as a byproduct of K, `J_GAMMA_FROM_TRI=0`);
    // "triangle" is the second sweep over stored digits.  The storage tier
    // stays in `last_j_kernel`, so the two facts do not collide.
    const char* last_j_gamma = "none";
    std::string last_k_kernel = "none";
    // Which kernel actually ran, at which shape.  `dispatch_manifest` lists the
    // *baked* set; that is not the same question and cannot catch a shape
    // divergence from legacy, which is exactly what went unnoticed (kp derived
    // as pad128(nao) instead of W_max, six digit planes instead of five).
    // Bounded so a long SCF cannot grow it without limit.
    struct LaunchRecord {
        std::string kernel;
        int kp = 0;
        int njp = 0;
        int naop = 0;
        int output_kp = 0;
        int planes = 0;
        int split_k = 0;
        int nao_live = 0;
        int kp_live = 0;
        int nocc_live = 0;
        int ncol = 0;
        int l_valid = 0;
        int l_span = 0;
    };
    static constexpr size_t kLaunchLedgerLimit = 256;
    std::deque<LaunchRecord> launch_ledger;
    uint64_t launch_ledger_dropped = 0;

    void record_launch(const char* kernel, int kp, int njp, int naop,
                       int output_kp, int planes, int split_k, int nao_live,
                       int kp_live, int nocc_live, int ncol, int l_valid,
                       int l_span) {
        if (launch_ledger.size() >= kLaunchLedgerLimit) {
            launch_ledger.pop_front();
            ++launch_ledger_dropped;
        }
        launch_ledger.push_back(LaunchRecord{
            kernel, kp, njp, naop, output_kp, planes, split_k, nao_live,
            kp_live, nocc_live, ncol, l_valid, l_span});
    }

    int8dfk::native::KCallShapePlan last_k_shape_plan;
    bool last_k_shape_plan_valid = false;

    int8dfk_context() = default;
    int8dfk_context(const int8dfk_context&) = delete;
    int8dfk_context& operator=(const int8dfk_context&) = delete;

    ~int8dfk_context() noexcept {
        try {
            if (device >= 0) (void)cudaSetDevice(device);
            for (auto& event : events) {
                if (event.active && event.done) (void)cudaEventSynchronize(event.done);
            }
            for (auto& event : events) {
                if (event.ready) (void)cudaEventDestroy(event.ready);
                if (event.inputs) (void)cudaEventDestroy(event.inputs);
                if (event.decoded) (void)cudaEventDestroy(event.decoded);
                if (event.j_done) (void)cudaEventDestroy(event.j_done);
                if (event.done) (void)cudaEventDestroy(event.done);
            }
            // The async disk finalizer owns the setup write bounce and fd.
            // Join it before stopping the pool or releasing either resource.
            if (lblock_disk_finalize.valid()) {
                try {
                    lblock_disk_finalize.get();
                } catch (...) {
                    // Destruction is noexcept; a foreground consumer reports
                    // the same stored-I/O failure when one exists.
                }
            }
            disk_io_pool.reset();
            for (auto& slot : lblock_disk_write_tail_slots) {
                if (slot.copied) (void)cudaEventDestroy(slot.copied);
                if (slot.data) {
                    (void)cudaHostUnregister(slot.data);
                    std::free(slot.data);
                    slot.data = nullptr;
                }
            }
            lblock_disk_write_tail_slots.clear();
            for (auto& slot : disk_slots) {
                if (slot.active && slot.copied) {
                    (void)cudaEventSynchronize(slot.copied);
                }
                if (slot.copied) (void)cudaEventDestroy(slot.copied);
                if (slot.data) {
                    (void)cudaHostUnregister(slot.data);
                    std::free(slot.data);
                }
            }
            if (!lblock_disk_fds.empty()) {
                for (int fd : lblock_disk_fds) {
                    if (fd >= 0) (void)::close(fd);
                }
            } else if (disk_fd >= 0) {
                (void)::close(disk_fd);
            }
            if (storage_ablation_raw) (void)cudaFree(storage_ablation_raw);
            if (storage_ablation_encoded) (void)cudaFree(storage_ablation_encoded);
            if (storage_ablation_decoded) (void)cudaFree(storage_ablation_decoded);
            if (storage_ablation_workspace) (void)cudaFree(storage_ablation_workspace);
            if (storage_ablation_mismatch_device) {
                (void)cudaFree(storage_ablation_mismatch_device);
            }
            storage_ablation_raw = nullptr;
            storage_ablation_encoded = nullptr;
            storage_ablation_decoded = nullptr;
            storage_ablation_workspace = nullptr;
            storage_ablation_mismatch_device = nullptr;
            if (pgroup_disk_slot.data) {
                (void)cudaHostUnregister(pgroup_disk_slot.data);
                std::free(pgroup_disk_slot.data);
                pgroup_disk_slot.data = nullptr;
            }
            if (pgroup_disk_fd >= 0) (void)::close(pgroup_disk_fd);
            if (!pgroup_disk_unlinked && !pgroup_disk_path.empty()) {
                (void)::unlink(pgroup_disk_path.c_str());
            }
            if (dense_b_mu_p_r) (void)cudaFree(dense_b_mu_p_r);
            if (dense_b_triangle) (void)cudaFree(dense_b_triangle);
            if (dense_b_digits) (void)cudaFree(dense_b_digits);
            if (dense_b_digit_scales) (void)cudaFree(dense_b_digit_scales);
            if (dense_b_digit_scales_direct) {
                (void)cudaFree(dense_b_digit_scales_direct);
            }
            if (g1_a_codes) (void)cudaFree(g1_a_codes);
            if (g1_a_scales) (void)cudaFree(g1_a_scales);
            if (g1_rowmax) (void)cudaFree(g1_rowmax);
            if (g1_weights) (void)cudaFree(g1_weights);
            if (g1_pair_ids) (void)cudaFree(g1_pair_ids);
            if (g1_kc_off) {
                (void)cudaFree(g1_kc_off);
                g1_kc_off = nullptr;
            }
            if (g1_kc_off_tail) {
                (void)cudaFree(g1_kc_off_tail);
                g1_kc_off_tail = nullptr;
            }
            if (g1_coefficient_indices) {
                (void)cudaFree(g1_coefficient_indices);
            }
            if (dense_b_digits_host) (void)pinned_host_free(dense_b_digits_host);
            if (dense_b_digit_scales_host) {
                (void)pinned_host_free(dense_b_digit_scales_host);
            }
            if (dense_b_owned) (void)cudaFree(dense_b_owned);
            if (dense_jk_scratch) (void)cudaFree(dense_jk_scratch);
            if (dense_direct_scratch) (void)cudaFree(dense_direct_scratch);
            if (solve_pair_rank) (void)cudaFree(solve_pair_rank);
            if (solve_pair_index) (void)cudaFree(solve_pair_index);
            solve_pair_rank = nullptr;
            solve_pair_index = nullptr;
            if (symscale_w) (void)cudaFree(symscale_w);
            symscale_w = nullptr;
            symscale_w_nao = 0;
            if (debug_cprov) (void)cudaFree(debug_cprov);
            if (debug_rhs) (void)cudaFree(debug_rhs);
            if (debug_solved) (void)cudaFree(debug_solved);
            if (debug_slot_ranks) (void)cudaFree(debug_slot_ranks);
            if (debug_last_ao_cart) (void)cudaFree(debug_last_ao_cart);
            if (debug_last_ao_j) (void)cudaFree(debug_last_ao_j);
            if (debug_provisional_digits) {
                (void)cudaFree(debug_provisional_digits);
            }
            if (debug_g1_coefficient) (void)cudaFree(debug_g1_coefficient);
            if (debug_g1_b_codes) (void)cudaFree(debug_g1_b_codes);
            if (debug_g1_b_scales) (void)cudaFree(debug_g1_b_scales);
            if (debug_g1_output_codes) (void)cudaFree(debug_g1_output_codes);
            if (debug_g1_output_base) (void)cudaFree(debug_g1_output_base);
            if (debug_g1_gamma) (void)cudaFree(debug_g1_gamma);
            debug_cprov = nullptr;
            debug_rhs = nullptr;
            debug_solved = nullptr;
            debug_slot_ranks = nullptr;
            debug_last_ao_cart = nullptr;
            debug_last_ao_j = nullptr;
            debug_provisional_digits = nullptr;
            debug_g1_coefficient = nullptr;
            debug_g1_b_codes = nullptr;
            debug_g1_b_scales = nullptr;
            debug_g1_output_codes = nullptr;
            debug_g1_output_base = nullptr;
            debug_g1_gamma = nullptr;
            if (symscale_dm) (void)cudaFree(symscale_dm);
            if (symscale_coeff) (void)cudaFree(symscale_coeff);
            symscale_dm = nullptr;
            symscale_coeff = nullptr;
            symscale_scratch_bytes = 0;
            if (density_factor) (void)cudaFree(density_factor);
            if (density_vectors) (void)cudaFree(density_vectors);
            if (density_values) (void)cudaFree(density_values);
            if (density_workspace) (void)cudaFree(density_workspace);
            if (density_info) (void)cudaFree(density_info);
            if (cusolver) (void)cusolverDnDestroy(cusolver);
            if (cublas) (void)cublasDestroy(cublas);
            for (auto* slot : lblock_ring_raw) if (slot) (void)cudaFree(slot);
            for (auto* slot : lblock_ring_comp) if (slot) (void)cudaFree(slot);
            for (auto s : lblock_ring_decode) if (s) (void)cudaStreamDestroy(s);
            for (auto e : lblock_ring_ready) if (e) (void)cudaEventDestroy(e);
            for (auto e : lblock_ring_done) if (e) (void)cudaEventDestroy(e);
            for (auto e : lblock_ring_copied) if (e) (void)cudaEventDestroy(e);
            for (auto& segments : lblock_host) {
                for (auto& segment : segments) {
                    if (segment.pointer) (void)pinned_host_free(segment.pointer);
                }
            }
            for (auto* slot : lblock_device) if (slot) (void)cudaFree(slot);
            for (auto* p : pgroup_piece_host) {
                if (!p) continue;
                if (pgroup_piece_pinned) (void)pinned_host_free(p);
                else std::free(p);
            }
            for (auto* p : pgroup_piece_device) if (p) (void)cudaFree(p);
            pgroup_piece_host.clear();
            pgroup_piece_device.clear();
            pgroup_piece_bytes.clear();
            pgroup_piece_disk_offsets.clear();
            pgroup_piece_disk_io_bytes.clear();
            pgroup_pair_begin.clear();
            pgroup_count = 0;
            pgroup_piece_total_bytes = 0;
            lblock_device.clear();
            lblock_ring_raw.clear();
            lblock_ring_comp.clear();
            lblock_ring_decode.clear();
            lblock_ring_ready.clear();
            lblock_ring_done.clear();
            lblock_ring_copied.clear();
            lblock_host.clear();
            lblock_disk_offsets.clear();
            lblock_disk_io_bytes.clear();
            lblock_disk_crc32.clear();
            lblock_disk_write_slots.clear();
            lblock_disk_write_slot_masks.clear();
            lblock_disk_write_slot_owners.clear();
            lblock_disk_next_write_slot = 0;
            if (decode_stream) (void)cudaStreamDestroy(decode_stream);
            if (copy_stream) (void)cudaStreamDestroy(copy_stream);
            if (compute_stream) (void)cudaStreamDestroy(compute_stream);
            if (pinned_arena) (void)cudaFreeHost(pinned_arena);
            if (memory_pool) (void)cudaMemPoolDestroy(memory_pool);
            if (gint_library) (void)dlclose(gint_library);
            if (nvcomp_library) (void)dlclose(nvcomp_library);
        } catch (...) {
            // C ABI destruction is noexcept and never depends on interpreter teardown.
        }
    }

    void init_defaults() {
        for (const auto& row : int8dfk::generated::kConfigMeta) {
            config.emplace(row.name, ConfigValue{row.default_value, "default", 0});
        }
    }

    void init_precision_grade() {
        const auto it = config_find("INT8_KDIG");
        if (it == config.end()) invalid("native config is missing INT8_KDIG");
        char* end = nullptr;
        errno = 0;
        const long parsed = std::strtol(it->second.value.c_str(), &end, 10);
        if (errno || end == it->second.value.c_str() || *end != '\0' ||
                !int8dfk::precision::supported(static_cast<int>(parsed))) {
            invalid("INT8_KDIG must be one of 5, 6, or 7");
        }
        precision = int8dfk::precision::grade(static_cast<int>(parsed));
    }

    void ensure_cublas_handle() {
        if (cublas) return;
        cublas_check(cublasCreate(&cublas), "cublasCreate");
        cublas_check(cublasSetStream(cublas, compute_stream), "cublasSetStream");
        // Match the process handle used by the legacy graph.  In particular,
        // wide FP64 TRSM changes implementation under PEDANTIC_MATH.
        cublas_check(cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH),
                     "cublasSetMathMode(legacy default)");
        cublas_check(cublasSetAtomicsMode(cublas, CUBLAS_ATOMICS_NOT_ALLOWED),
                     "cublasSetAtomicsMode(deterministic)");
    }

    void ensure_cusolver_handle() {
        if (cusolver) return;
        cusolver_check(cusolverDnCreate(&cusolver), "cusolverDnCreate");
        cusolver_check(cusolverDnSetStream(cusolver, compute_stream),
                       "cusolverDnSetStream");
    }

    void ensure_setup_math_handles() {
        ensure_cublas_handle();
        ensure_cusolver_handle();
    }

    void release_idle_math_handles() {
        // Setup has an explicit stream boundary before commit.  Keep the guard
        // here as well because a resident-scale free can be the final queued
        // operation.  Production AOT J/K uses neither library; generic calls
        // recreate only the handle they actually need.
        cuda_check(cudaStreamSynchronize(compute_stream),
                   "cudaStreamSynchronize(release setup math handles)");
        if (cusolver) {
            cusolver_check(cusolverDnDestroy(cusolver), "cusolverDnDestroy");
            cusolver = nullptr;
        }
        if (cublas) {
            cublas_check(cublasDestroy(cublas), "cublasDestroy");
            cublas = nullptr;
        }
    }

    void init_resources() {
        cuda_check(cudaSetDevice(device), "cudaSetDevice");
        int major = 0, minor = 0;
        cuda_check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device),
                   "cudaDeviceGetAttribute(major)");
        cuda_check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device),
                   "cudaDeviceGetAttribute(minor)");
        cuda_check(cudaDeviceGetAttribute(
                       &multiprocessor_count, cudaDevAttrMultiProcessorCount,
                       device),
                   "cudaDeviceGetAttribute(multiprocessor count)");
        if (major != 10 || minor != 0 || int8dfk_sm100_arch() != 100) {
            std::ostringstream out;
            out << "libint8dfk is B200 sm_100a-only; device " << device
                << " reports sm_" << major << minor;
            unsupported(out.str());
        }
        if (multiprocessor_count <= 0) {
            invalid_state("CUDA device reports no multiprocessors");
        }

        cudaMemPoolProps props{};
        props.allocType = cudaMemAllocationTypePinned;
        props.handleTypes = cudaMemHandleTypeNone;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = device;
        cuda_check(cudaMemPoolCreate(&memory_pool, &props), "cudaMemPoolCreate");
        uint64_t threshold = std::numeric_limits<uint64_t>::max();
        cuda_check(cudaMemPoolSetAttribute(memory_pool, cudaMemPoolAttrReleaseThreshold,
                                           &threshold),
                   "cudaMemPoolSetAttribute(release threshold)");
        cuda_check(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking),
                   "cudaStreamCreate(compute)");
        cuda_check(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking),
                   "cudaStreamCreate(copy)");
        cuda_check(cudaStreamCreateWithFlags(&decode_stream, cudaStreamNonBlocking),
                   "cudaStreamCreate(decode)");
        ensure_setup_math_handles();

        // nvCOMP has codec-scoped managers rather than one universal handle.  Keep the
        // shared object open for the context lifetime so later storage managers have a
        // stable native owner and never depend on Python module teardown.
        nvcomp_library = dlopen("libnvcomp.so.5", RTLD_LAZY | RTLD_LOCAL);
        if (!nvcomp_library) nvcomp_library = dlopen("libnvcomp.so", RTLD_LAZY | RTLD_LOCAL);

        pinned_arena_bytes = 64 * 1024;
        cuda_check(cudaHostAlloc(&pinned_arena, pinned_arena_bytes,
                                 cudaHostAllocPortable),
                   "cudaHostAlloc(pinned arena)");
    }


    // accumulation chain**.  The G2 MMA is `SM100_MMA_S8_SS<..., int32_t>` with
    // `UMMA::Saturate::False`, so a single accumulator runs `output_kp/split_k`
    // elements and **wraps mod 2^32** rather than saturating.  The repo already
    // knows the bound and applies it on the MP2 path that shares this kernel --
    // `fused_kbuild/mp2_zsyrk_g2.py:29-37`, `_INT32_SAFE = 131072` with a 2x
    // margin -- but the K path's native rule was pure occupancy and had no
    // accuracy term at all.
    //
    // Legacy's empty `G2_SPLIT_K` means a fixed **16**
    // (`fused_kbuild/fp64grade_e2e.py:335`), which keeps every chain in the
    // 27-molecule set under the bound.  Native's rule was choosing 1 or 2 --
    // chains 2.8x to 12.5x past it.  Measured at c45h92: K relative gap against
    // legacy `2.264e-09` on the automatic value, `3.704e-11` with split_k
    // pinned to 16 *or* 48 (identical, so it is the chain length and not the
    // atomic order).
    static int int32_safe_g2_split_k(int output_kp) {
        // `128^2 * L < 2^31` gives `L < 131072`; halve it for margin, exactly
        // as `_safe_split_k` does.
        constexpr int64_t kInt32SafeChain = 131072 / 2;
        return static_cast<int>(
            (static_cast<int64_t>(output_kp) + kInt32SafeChain - 1) /
            kInt32SafeChain);
    }

    int automatic_g2_split_k(int output_nao, int output_kp) const {
        // An empty G2_SPLIT_K must mean the same thing on both backends.

        // native-only wave heuristic selected 2--4 on large molecules and
        // therefore changed both the int32 accumulation chain and the launch
        // geometry.  Keep the method/report counter for ABI continuity, but
        // make its production baseline the canonical legacy value.  Extents
        // beyond legacy's validated range may still raise the split to the
        // shared int32-safety floor.
        (void)output_nao;
        const int max_split = output_kp / 64;
        if (max_split <= 0) {
            invalid_state("automatic G2 split-k received an empty extent");
        }
        const int selected = std::max(16, int32_safe_g2_split_k(output_kp));
        return std::min(selected, max_split);
    }

    void ensure_gint_api() {
        if (gint_library) return;
        Dl_info info{};
        std::string sibling;
        if (dladdr(&g_library_anchor, &info) && info.dli_fname) {
            const std::string self(info.dli_fname);
            const size_t slash = self.find_last_of('/');
            sibling = (slash == std::string::npos ? std::string(".") :
                       self.substr(0, slash)) + "/libgint.so";
        }
        void* library = sibling.empty()
            ? nullptr : dlopen(sibling.c_str(), RTLD_NOW | RTLD_LOCAL);
        std::string first_error;
        if (!library) {
            const char* error = dlerror();
            if (error) first_error = error;
            library = dlopen("libgint.so", RTLD_NOW | RTLD_LOCAL);
        }
        if (!library) {
            const char* error = dlerror();
            std::ostringstream out;
            out << "AOT companion libgint.so could not be loaded";
            if (!sibling.empty()) out << " from " << sibling;
            if (!first_error.empty()) out << " (" << first_error << ')';
            if (error) out << ": " << error;
            unsupported(out.str());
        }
        try {
            GintInitFn init = load_function<GintInitFn>(
                library, "GINTinit_basis_prod");
            GintDeleteFn cleanup = load_function<GintDeleteFn>(
                library, "GINTdel_basis_prod");
            GintFillFn fill = load_function<GintFillFn>(
                library, "GINTfill_int3c2e");
            GintBpcacheGuardVersionFn guard_version =
                load_function<GintBpcacheGuardVersionFn>(
                    library, "GINTbpcache_guard_version");
            if (guard_version() != 2) {
                unsupported("AOT companion libgint.so has an unsafe or "
                            "unknown BasisProdCache guard version");
            }
            // The batch ABI is an optional acceleration path so an older
            // companion library remains usable.  The regular entry point is
            // still mandatory and is used as the fallback below.
            GintFillBatchFn batch = nullptr;
            dlerror();
            void* batch_symbol = dlsym(library, "GINTfill_int3c2e_batch");
            const char* batch_error = dlerror();
            if (!batch_error && batch_symbol) {
                static_assert(sizeof(GintFillBatchFn) == sizeof(batch_symbol),
                              "POSIX function and object pointers must have equal size");
                std::memcpy(&batch, &batch_symbol, sizeof(batch));
            }
            gint_init = init;
            gint_delete = cleanup;
            gint_fill = fill;
            gint_fill_batch = batch;
            gint_library = library;
        } catch (...) {
            (void)dlclose(library);
            throw;
        }
    }


    void apply_config(const int8dfk_config_v1* cfg, bool reconfigure) {
        if (cfg == nullptr) return;
        require_v1(cfg, "config");
        const bool next_production = (cfg->flags & INT8DFK_CONFIG_PRODUCTION) != 0;
        if (cfg->entry_count && cfg->entries == nullptr) {
            invalid("config.entries is null while entry_count is nonzero");
        }
        if (reconfigure && next_production != production) {
            invalid("production mode is create-only");
        }
        if (reconfigure && cfg->device_ordinal != device) {
            invalid("device_ordinal is create-only");
        }
        struct PendingConfig {
            std::string name;
            std::string value;
            std::string source;
        };
        std::unordered_set<std::string> seen;
        std::vector<PendingConfig> pending;
        pending.reserve(static_cast<size_t>(cfg->entry_count));
        for (uint64_t i = 0; i < cfg->entry_count; ++i) {
            const auto& entry = cfg->entries[i];
            if (entry.struct_size < sizeof(entry)) invalid("config entry struct_size is too small");
            if (!entry.name || !entry.value) invalid("config entry name/value is null");
            const std::string name(entry.name);
            const std::string value(entry.value);
            if (!seen.insert(name).second) invalid("duplicate config entry: " + name);
            const auto* meta = find_meta(name);
            if (!meta) invalid("unknown config entry: " + name);
            validate_config_value(*meta, value, next_production);
            const auto current = config.find(name);
            if (reconfigure && current != config.end() && current->second.value != value
                    && std::string(meta->reconfigure) != "idle-only") {
                invalid(name + " is " + meta->reconfigure + " and cannot be reconfigured");
            }
            pending.push_back(PendingConfig{
                name, value, entry.source ? entry.source : "c_abi"});
        }
        // Reconfigure is transactional: an invalid entry later in the request must
        // not leave valid earlier entries committed behind an error status.
        for (const auto& update : pending) {
            config[update.name] = ConfigValue{update.value, update.source, 0};
        }
        if (!reconfigure) {
            production = next_production;
            device = cfg->device_ordinal;
            if (device < 0) invalid("device_ordinal must be >= 0");
        } else {
            ++reconfigure_count;
        }
    }

    // Records an *actual* consumption of one knob and returns its entry.
    //
    // This replaces `mark_phase`, which bumped every knob of a phase at once
    // and was called once for "setup" and once for "get_jk".  One build plus
    // one JK call therefore marked every setup/core/g4x/engine knob as read,
    // so `unread_explicit` -- whose entire job is to catch "you set it and
    // nobody consumed it" -- could never report anything on this backend.  It
    // was hiding that only ~25 of the 155 declared knobs reach C++ at all.
    std::unordered_map<std::string, ConfigValue>::const_iterator
    config_find(const char* name) const {
        const auto it = config.find(name);
        if (it != config.end()) ++it->second.reads;
        return it;
    }

    void trim_setup_pool(const char* label) {
        const auto trim_it = config_find("INT8_NATIVE_SETUP_TRIM");
        if (trim_it == config.end()) {
            throw StatusError(INT8DFK_STATUS_INVALID_ARGUMENT,
                              "native config is missing INT8_NATIVE_SETUP_TRIM");
        }
        if (trim_it->second.value != "1" || !memory_pool) return;
        const auto begin = std::chrono::steady_clock::now();
        cuda_check(cudaMemPoolTrimTo(memory_pool, 0), label);
        setup_trim_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - begin).count();
        ++setup_trim_calls;
    }

    uint64_t config_digest() const {
        uint64_t hash = UINT64_C(1469598103934665603);
        for (const auto& row : int8dfk::generated::kConfigMeta) {
            if (!row.affects_digest) continue;
            const auto it = config.find(row.name);
            if (it == config.end()) continue;
            hash = fnv1a(hash, row.name, std::strlen(row.name));
            hash = fnv1a(hash, "=", 1);
            hash = fnv1a(hash, it->second.value.data(), it->second.value.size());
            hash = fnv1a(hash, "\n", 1);
        }
        return hash;
    }

    uint64_t pending_count_locked(bool trim_completed = true) {
        uint64_t count = 0;
        for (auto& event : events) {
            if (!event.active) continue;
            const cudaError_t status = cudaEventQuery(event.done);
            if (status == cudaSuccess) {
                event.active = false;
                memory_pool_trim_pending |= event.transient_allocation;
                event.transient_allocation = false;
            } else if (status == cudaErrorNotReady) {
                ++count;
            } else {
                cuda_check(status, "cudaEventQuery");
            }
        }
        if (trim_completed && memory_pool_trim_pending && memory_pool) {
            cuda_check(cudaMemPoolTrimTo(memory_pool, 0),
                       "cudaMemPoolTrimTo(completed transient JK)");
            memory_pool_trim_pending = false;
        }
        return count;
    }

    EventSlot& acquire_event_locked() {
        // Completed async allocations are immediately reusable by the next JK.
        // Preserve the trim request until an idle observation (report/metrics,
        // reset, or destroy) instead of returning pages to the driver here.
        (void)pending_count_locked(false);
        for (auto& event : events) {
            if (!event.active) return event;
        }
        if (events.size() >= 1024) {
            throw StatusError(INT8DFK_STATUS_BUSY,
                              "too many in-flight get_jk calls for one context");
        }
        EventSlot slot;
        cuda_check(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming),
                   "cudaEventCreate(ready)");
        cuda_check(cudaEventCreateWithFlags(&slot.inputs, cudaEventDisableTiming),
                   "cudaEventCreate(symscale inputs)");
        try {
            cuda_check(cudaEventCreateWithFlags(&slot.decoded, cudaEventDisableTiming),
                       "cudaEventCreate(decoded)");
            cuda_check(cudaEventCreateWithFlags(&slot.j_done, cudaEventDisableTiming),
                       "cudaEventCreate(j_done)");
            cuda_check(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming),
                       "cudaEventCreate(done)");
        } catch (...) {
            (void)cudaEventDestroy(slot.ready);
            if (slot.decoded) (void)cudaEventDestroy(slot.decoded);
            if (slot.j_done) (void)cudaEventDestroy(slot.j_done);
            throw;
        }
        events.push_back(slot);
        return events.back();
    }

    void wait_all_locked() {
        for (auto& event : events) {
            if (event.active) {
                cuda_check(cudaEventSynchronize(event.done), "cudaEventSynchronize(context)");
                event.active = false;
                memory_pool_trim_pending |= event.transient_allocation;
                event.transient_allocation = false;
            }
        }
        if (memory_pool_trim_pending && memory_pool) {
            cuda_check(cudaMemPoolTrimTo(memory_pool, 0),
                       "cudaMemPoolTrimTo(waited transient JK)");
            memory_pool_trim_pending = false;
        }
    }

    std::string report_locked() {
        const uint64_t pending = pending_count_locked();
        uint64_t pool_reserved_current = 0;
        uint64_t pool_reserved_high = 0;
        uint64_t pool_used_current = 0;
        uint64_t pool_used_high = 0;
        if (memory_pool) {
            cuda_check(cudaMemPoolGetAttribute(
                           memory_pool, cudaMemPoolAttrReservedMemCurrent,
                           &pool_reserved_current),
                       "cudaMemPoolGetAttribute(reserved current)");
            cuda_check(cudaMemPoolGetAttribute(
                           memory_pool, cudaMemPoolAttrReservedMemHigh,
                           &pool_reserved_high),
                       "cudaMemPoolGetAttribute(reserved high)");
            cuda_check(cudaMemPoolGetAttribute(
                           memory_pool, cudaMemPoolAttrUsedMemCurrent,
                           &pool_used_current),
                       "cudaMemPoolGetAttribute(used current)");
            cuda_check(cudaMemPoolGetAttribute(
                           memory_pool, cudaMemPoolAttrUsedMemHigh,
                           &pool_used_high),
                       "cudaMemPoolGetAttribute(used high)");
        }
        const bool triangle_storage = dense_b_triangle != nullptr;
        const uint64_t lblock_execution_rows = std::accumulate(
            lblock_raw_spans.begin(), lblock_raw_spans.end(), UINT64_C(0));
        const uint64_t lblock_common_rows = lblock_span > 0 && lblock_count > 0
            ? static_cast<uint64_t>(lblock_span) *
                  static_cast<uint64_t>(lblock_count)
            : 0;


        const bool device_digit_storage = dense_b_digits != nullptr ||
            (lblock_count > 0 && lblock_resident);
        const uint64_t lblock_pinned_bytes =
            lblock_host_bytes >= lblock_disk_bytes
                ? lblock_host_bytes - lblock_disk_bytes : 0;
        const bool host_digit_storage = dense_b_digits_host != nullptr ||
            dense_b_digit_scales_host != nullptr ||
            (lblock_count > 0 && !lblock_resident && lblock_pinned_bytes > 0);
        const bool disk_storage = disk_fd >= 0;
        const size_t disk_file_count = lblock_disk_fds.empty()
            ? (disk_storage ? 1 : 0) : lblock_disk_fds.size();
        const bool external_digit_storage = host_digit_storage || disk_storage;
        const bool hybrid_digit_storage = device_digit_storage &&
            external_digit_storage;
        const bool full_device_digit_storage = device_digit_storage &&
            (lblock_resident
                 ? lblock_count > 0
                 : dense_b_digits_device_bytes == dense_b_digits_encoded_bytes) &&
            !external_digit_storage;
        const bool digit_storage = device_digit_storage || external_digit_storage;
        const char* build_source = dense_build_source == DENSE_SOURCE_HOST ? "host" :
            dense_build_source == DENSE_SOURCE_DEVICE ? "device" :
            dense_build_source == DENSE_SOURCE_MIXED ? "mixed" :
            dense_build_source == DENSE_SOURCE_NATIVE ? "native" : "none";
        const auto pin_mode_it = config.find("INT8_TRIL_PIN_ALLOC");
        const std::string pin_mode_requested = pin_mode_it == config.end()
            ? "unknown" : pin_mode_it->second.value;
        constexpr double kNsToMs = 1.0e-6;
        const char* dispatch_manifest = int8dfk_sm100_int8_manifest_json();
        const auto closure_aot_mode = config.find("G1_AOT");
        const bool closure_aot_kernel_pack = dispatch_manifest != nullptr &&
            closure_aot_mode != config.end() && closure_aot_mode->second.value != "0" &&
            aot_g1_calls > 0 && aot_g2_calls > 0;
        const bool closure_native_storage_pipeline = digit_storage || triangle_storage;
        const bool closure_repeated_state = state == STATE_BUILT && build_count > 0 &&
            jk_calls > 1;
        const bool closure_native_occupation_ownership = native_occupation_calls > 0;
        const bool production_closure = closure_aot_kernel_pack &&
            closure_native_storage_pipeline && closure_repeated_state &&
            closure_native_occupation_ownership;
        const std::string digit_suffix = "int8x" +
            std::to_string(precision.digits);
        const std::string resident_format = g1_tridir && digit_storage
            ? "ao-lower-triangle-base256-signed-byte-" + digit_suffix +
                  "+f64-symmetric-aux-scale"
            : digit_storage
                ? "ao-lower-triangle-base256-signed-byte-" + digit_suffix +
                      "+f64-row-scale"
                : triangle_storage ? "ao-lower-triangle-f64"
                : dense_b ? "dense-plus-mu-p-r-f64" : "none";
        std::ostringstream out;
        out << "{\"abi_version\":" << INT8DFK_ABI_VERSION
            << ",\"schema_sha256\":\"" << int8dfk::generated::kSchemaSha256 << "\""
            << ",\"backend\":\"native-dense-vertical\""
            << ",\"aot_only\":true,\"production_closure\":"
            << (production_closure ? "true" : "false")
            << ",\"closure_gates\":{\"aot_kernel_pack\":"
            << (closure_aot_kernel_pack ? "true" : "false")
            << ",\"native_storage_pipeline\":"
            << (closure_native_storage_pipeline ? "true" : "false")
            << ",\"repeated_state\":"
            << (closure_repeated_state ? "true" : "false")
            << ",\"native_occupation_ownership\":"
            << (closure_native_occupation_ownership ? "true" : "false")
            << "},\"cutover_blockers\":["
            << (closure_aot_kernel_pack ? "" : "\"native-int8-kernel-pack\"")
            << ((!closure_aot_kernel_pack && !closure_native_storage_pipeline) ? "," : "")
            << (closure_native_storage_pipeline ? "" : "\"native-blockwise-storage-pipeline\"")
            << (((!closure_aot_kernel_pack || !closure_native_storage_pipeline) &&
                 !closure_repeated_state) ? "," : "")
            << (closure_repeated_state ? "" : "\"native-incremental-state\"")
            << (((!closure_aot_kernel_pack || !closure_native_storage_pipeline ||
                 !closure_repeated_state) && !closure_native_occupation_ownership) ? "," : "")
            << (closure_native_occupation_ownership ? "" :
                "\"native-occupation-ownership\"") << "]"
            << ",\"device\":" << device
            << ",\"architecture\":\"sm_100a\""
            << ",\"multiprocessors\":" << multiprocessor_count
            << ",\"precision_grade\":{\"digits\":" << precision.digits
            << ",\"g1_cut\":" << precision.g1_cut
            << ",\"output_digits\":" << precision.output_digits
            << ",\"g2_tlo\":" << precision.g2_tlo
            << ",\"master_bits\":" << precision.master_bits << "}"
            << ",\"state\":\"" << (state == STATE_BUILT ? "built" : "created") << "\""
            << ",\"config_digest_fnv64\":\"" << std::hex << config_digest() << std::dec << "\""
            << ",\"shape\":{\"nao\":" << nao << ",\"naux\":" << naux << "}"
            << ",\"storage_ablation\":{\"enabled\":"
            << (storage_ablation_enabled ? "true" : "false")
            << ",\"device_only\":true"
            << ",\"pair_tile\":" << storage_ablation_pair_tile
            << ",\"tiles\":" << storage_ablation_tiles
            << ",\"raw_logical_bytes\":"
            << checked_mul(
                   checked_mul(static_cast<uint64_t>(
                                   std::max<int64_t>(storage_ablation_total_pairs, 0)),
                               static_cast<uint64_t>(
                                   std::max<int64_t>(storage_ablation_naux, 0)),
                               "storage ablation report values"),
                   sizeof(double), "storage ablation report logical bytes")
            << ",\"raw_physical_bytes\":"
            << storage_ablation_raw_physical_bytes
            << ",\"zc32_payload_bytes\":"
            << storage_ablation_zc32_payload_bytes
            << ",\"zc32_metadata_bytes\":"
            << storage_ablation_zc32_metadata_bytes
            << ",\"zc32_padding_bytes\":"
            << storage_ablation_zc32_padding_bytes
            << ",\"zc32_aligned_bytes\":"
            << storage_ablation_zc32_aligned_bytes
            << ",\"chunks\":" << storage_ablation_chunks
            << ",\"zero_chunks\":" << storage_ablation_zero_chunks
            << ",\"byte_exact\":"
            << (storage_ablation_byte_exact ? "true" : "false") << "}"
            << ",\"metrics\":{\"build_count\":" << build_count
            << ",\"jk_calls\":" << jk_calls
            << ",\"reconfigure_count\":" << reconfigure_count
            << ",\"failure_count\":"
            << failure_count.load(std::memory_order_relaxed)
            << ",\"kernel_launches\":" << kernel_launches
            << ",\"scratch_high_water_bytes\":" << scratch_high_water_bytes
            << ",\"pending_events\":" << pending
            << ",\"tagged_mo_calls\":" << tagged_mo_calls
            << ",\"tagged_fast_k_calls\":" << tagged_fast_k_calls
            << ",\"native_occupation_calls\":" << native_occupation_calls
            << ",\"direct_dm_k_calls\":" << direct_dm_k_calls
            << ",\"transient_scratch_calls\":" << transient_scratch_calls
            << ",\"triangle_expand_calls\":" << triangle_expand_calls
            << ",\"digit_quantize_launches\":" << digit_quantize_launches
            << ",\"aot_g1_builds\":" << aot_g1_builds
            << ",\"aot_g1_calls\":" << aot_g1_calls
            << ",\"aot_g2_calls\":" << aot_g2_calls
            << ",\"aot_manifest_misses\":" << aot_manifest_misses
            << ",\"aot_manifest_miss_keys\":" << join_json(aot_manifest_miss_keys)
            << ",\"g2_auto_split_calls\":" << g2_auto_split_calls
            << ",\"g2_nzskip_calls\":" << g2_nzskip_calls
            << ",\"j_k_overlap_calls\":" << j_k_overlap_calls
            << ",\"digit_decode_calls\":" << digit_decode_calls
            << ",\"digit_upload_calls\":" << digit_upload_calls
            << ",\"zc32_encode_calls\":" << zc32_encode_calls
            << ",\"zc32_decode_calls\":" << zc32_decode_calls
            << ",\"pgroup_count\":" << pgroup_count
            << ",\"pgroup_max_pairs\":" << pgroup_max_pairs
            << ",\"pgroup_piece_policy\":\""
            << json_escape(pgroup_piece_policy) << "\""
            << ",\"pgroup_piece_device_budget_bytes\":"
            << pgroup_piece_device_budget
            << ",\"pgroup_piece_host_budget_bytes\":"
            << pgroup_piece_host_budget
            << ",\"pgroup_piece_device_bytes\":"
            << pgroup_piece_device_bytes
            << ",\"pgroup_piece_host_bytes\":"
            << pgroup_piece_host_bytes
            << ",\"pgroup_piece_disk_bytes\":"
            << pgroup_piece_disk_bytes
            << ",\"pgroup_piece_device_high_water_bytes\":"
            << pgroup_piece_device_high_water
            << ",\"pgroup_async_host_jobs\":" << pgroup_async_host_jobs
            << ",\"pgroup_async_disk_jobs\":" << pgroup_async_disk_jobs
            << ",\"pgroup_async_slot_wait_ms\":" << JsonNumber{
                   static_cast<double>(pgroup_async_slot_wait_ns) * kNsToMs}
            << ",\"pgroup_piece_disk_write_bytes\":"
            << pgroup_disk_write_bytes
            << ",\"pgroup_piece_disk_read_bytes\":"
            << pgroup_disk_read_bytes
            << ",\"pgroup_piece_disk_punched_bytes\":"
            << pgroup_disk_punched_bytes
            << ",\"lblock_count\":" << lblock_count
            << ",\"lblock_span\":" << lblock_span
            << ",\"lblock_execution_rows\":" << lblock_execution_rows
            << ",\"lblock_common_rows\":" << lblock_common_rows
            << ",\"lblock_tail_rows_removed\":"
            << (lblock_common_rows >= lblock_execution_rows
                    ? lblock_common_rows - lblock_execution_rows : 0)
            << ",\"lblock_nbuf\":" << lblock_nbuf
            << ",\"lblock_nbuf_requested\":" << lblock_nbuf_requested
            << ",\"lblock_nbuf_base\":" << lblock_nbuf_base
            << ",\"lblock_nbuf_auto_stop\":\""
            << json_escape(lblock_nbuf_auto_stop) << "\""
            << ",\"lblock_stage_calls\":" << lblock_stage_calls
            << ",\"lblock_disk_demand_submits\":"
            << lblock_disk_demand_submits
            << ",\"lblock_disk_wrong_block_recoveries\":"
            << lblock_disk_wrong_block_recoveries
            << ",\"lblock_disk_runtime_prefetch_hits\":"
            << lblock_disk_runtime_prefetch_hits
            << ",\"lblock_consumer_batch_calls\":"
            << lblock_consumer_batch_calls
            << ",\"lblock_consumer_batch_consumers\":"
            << lblock_consumer_batch_consumers
            << ",\"lblock_consumer_batch_live_columns\":"
            << lblock_consumer_batch_live_columns
            << ",\"lblock_consumer_batch_njp_columns\":"
            << lblock_consumer_batch_njp_columns
            << ",\"lblock_consumer_batch_transfer_passes_saved\":"
            << lblock_consumer_batch_transfer_passes_saved
            << ",\"lblock_consumer_batch_stage_calls_saved\":"
            << lblock_consumer_batch_stage_calls_saved
            << ",\"lblock_consumer_batch_upload_bytes_saved\":"
            << lblock_consumer_batch_upload_bytes_saved
            << ",\"lblock_consumer_batch_last_status\":\""
            << lblock_consumer_batch_last_status << "\""
            << ",\"lblock_host_bytes\":" << lblock_host_bytes
            << ",\"lblock_ring_bytes\":" << lblock_ring_bytes
            << ",\"lblock_store_async_jobs\":"
            << lblock_store_async_jobs
            << ",\"lblock_store_async_slots\":"
            << lblock_store_async_slots
            << ",\"lblock_store_async_slot_wait_ms\":" << JsonNumber{
                   static_cast<double>(lblock_store_async_slot_wait_ns) *
                       kNsToMs}
            << ",\"disk_write_calls\":" << disk_write_calls
            << ",\"disk_read_calls\":" << disk_read_calls
            << ",\"disk_write_chunks\":" << disk_write_chunks
            << ",\"disk_write_jobs\":" << disk_write_jobs
            << ",\"disk_write_finalize_async_starts\":"
            << disk_write_finalize_async_starts
            << ",\"disk_write_finalize_sync_fallbacks\":"
            << disk_write_finalize_sync_fallbacks
            << ",\"disk_write_finalize_done\":"
            << (lblock_disk_finalize_done.load(std::memory_order_acquire)
                    ? "true" : "false")
            << ",\"disk_write_tail_ms\":" << JsonNumber{
                   static_cast<double>(lblock_disk_tail_write_ns.load(
                       std::memory_order_relaxed)) * kNsToMs}
            << ",\"disk_fsync_tail_ms\":" << JsonNumber{
                   static_cast<double>(lblock_disk_tail_fsync_ns.load(
                       std::memory_order_relaxed)) * kNsToMs}
            << ",\"disk_write_finalize_consumer_wait_ms\":" << JsonNumber{
                   static_cast<double>(
                       disk_write_finalize_consumer_wait_ns) * kNsToMs}
            << ",\"disk_setup_prefetch_calls\":"
            << disk_setup_prefetch_calls
            << ",\"disk_setup_prefetch_hits\":"
            << disk_setup_prefetch_hits
            << ",\"disk_read_wait_ms\":" << JsonNumber{
                   static_cast<double>(disk_read_wait_ns) * kNsToMs}
            << ",\"disk_read_wait_max_ms\":" << JsonNumber{
                   static_cast<double>(disk_read_wait_max_ns) * kNsToMs}
            << ",\"disk_read_wait_calls\":" << disk_read_wait_calls
            << ",\"disk_read_service_ms\":" << JsonNumber{
                   static_cast<double>(disk_io.read_service_ns.load(
                       std::memory_order_relaxed)) * kNsToMs}
            << ",\"disk_read_service_bytes\":"
            << disk_io.read_service_bytes.load(std::memory_order_relaxed)
            << ",\"disk_write_service_ms\":" << JsonNumber{
                   static_cast<double>(disk_io.write_service_ns.load(
                       std::memory_order_relaxed)) * kNsToMs}
            << ",\"disk_write_service_bytes\":"
            << disk_io.write_service_bytes.load(std::memory_order_relaxed)
            << ",\"disk_write_slot_wait_ms\":" << JsonNumber{
                   static_cast<double>(disk_write_slot_wait_ns) * kNsToMs}
            << ",\"disk_write_d2h_ms\":" << JsonNumber{
                   static_cast<double>(disk_write_d2h_ns) * kNsToMs}
            << ",\"disk_writer_pool_slots\":" << disk_writer_pool_slots
            << ",\"disk_writer_pool_bytes\":" << disk_writer_pool_bytes
            << ",\"disk_preallocate_calls\":" << disk_preallocate_calls
            << ",\"disk_preallocate_fallbacks\":"
            << disk_preallocate_fallbacks
            << ",\"disk_preallocate_ms\":" << JsonNumber{
                   static_cast<double>(disk_preallocate_ns) * kNsToMs}
            << ",\"disk_preallocated_peak_bytes\":"
            << lblock_disk_preallocated_bytes
            << ",\"disk_read_chunks\":" << disk_read_chunks
            << ",\"disk_read_jobs\":" << disk_read_jobs
            << ",\"density_factor_calls\":" << density_factor_calls
            << ",\"gint_builds\":" << gint_builds
            << ",\"metric_solve\":\"" << last_metric_solve << "\""
            << ",\"metric_i8_ndig\":" << metric_i8_ndig
            << ",\"metric_i8_mts\":" << metric_i8_mts
            << ",\"metric_i8_terms\":" << metric_i8_terms
            << ",\"metric_i8_planes\":" << metric_i8_planes
            << ",\"metric_i8_gemm_calls\":" << metric_i8_gemm_calls
            << ",\"metric_i8_prepare_ms\":" << JsonNumber{metric_i8_prepare_ms}
            << ",\"setup_phase_ms\":{\"integrals\":" << JsonNumber{setup_phase_ms[0]}
            << ",\"potrf\":" << JsonNumber{setup_phase_ms[1]}
            << ",\"trsm\":" << JsonNumber{setup_phase_ms[2]}
            << ",\"prepack\":" << JsonNumber{setup_phase_ms[3]}
            << ",\"int3c2e_memset\":" << JsonNumber{setup_phase_ms[4]}
            << ",\"int3c2e_fill\":" << JsonNumber{setup_phase_ms[5]}
            << ",\"int3c2e_c2s\":" << JsonNumber{setup_phase_ms[6]}
            << ",\"int3c2e_scatter\":" << JsonNumber{setup_phase_ms[7]}
            << ",\"int3c2e_flush_gap\":" << JsonNumber{setup_phase_ms[8]}
            << ",\"host_preprocess\":" << JsonNumber{setup_host_ms[0]}
            << ",\"host_build_gint\":" << JsonNumber{setup_host_ms[1]}
            << ",\"host_screening\":" << JsonNumber{setup_host_ms[2]}
            << ",\"host_gint_init\":" << JsonNumber{setup_host_ms[3]}
            << ",\"host_int3c2e_blocks\":" << JsonNumber{setup_host_ms[4]}
            << ",\"host_md_schwarz\":" << JsonNumber{setup_host_ms[5]}
            << ",\"host_fill_issue\":" << JsonNumber{setup_host_ms[6]}
            << ",\"host_flush_issue\":" << JsonNumber{setup_host_ms[7]} << "}"
            << ",\"setup_preprocess_ms\":{\"plan_validate_loc\":"
            << JsonNumber{setup_preprocess_ms[0]}
            << ",\"plan_descriptors\":" << JsonNumber{setup_preprocess_ms[1]}
            << ",\"plan_segment_sort\":" << JsonNumber{setup_preprocess_ms[2]}
            << ",\"plan_layout\":" << JsonNumber{setup_preprocess_ms[3]}
            << ",\"plan_ao_transform\":" << JsonNumber{setup_preprocess_ms[4]}
            << ",\"plan_aux_transform\":" << JsonNumber{setup_preprocess_ms[5]}
            << ",\"aux_transform_scan\":" << JsonNumber{setup_preprocess_ms[6]}
            << "}"
            << ",\"setup_host_detail_ms\":{\"q_cond_storage_alloc\":"
            << JsonNumber{setup_host_detail_ms[0]}
            << "},\"setup_lblock_ring_ms\":"
            << JsonNumber{setup_lblock_ring_ms}
            << ",\"setup_event_pool_ms\":"
            << JsonNumber{setup_event_pool_ms}
            << ",\"setup_resources_eager\":"
            << (setup_resources_eager ? "true" : "false")
            << ",\"setup_trim_ms\":" << JsonNumber{setup_trim_ms}
            << ",\"setup_trim_calls\":" << setup_trim_calls
            << ",\"gint_launches\":" << gint_launches
            << ",\"gint_fill_calls\":" << gint_fill_calls
            << ",\"gint_batch_calls\":" << gint_batch_calls
            << ",\"gint_issue_threads\":" << gint_issue_threads
            << ",\"native_metric_launches\":" << native_metric_launches
            << ",\"native_screening_builds\":" << native_screening_builds
            << ",\"native_basis_builds\":" << native_basis_builds
            << ",\"screening_pairs_total\":" << screening_pairs_total
            << ",\"screening_pairs_kept\":" << screening_pairs_kept
            << ",\"solve_pair_count\":" << solve_pair_count
            << ",\"solve_pair_total\":" << solve_pair_total
            << ",\"probe\":{\"rowmax_max\":" << JsonNumber{probe_rowmax_max}
            << ",\"rowmax_sum\":" << JsonNumber{probe_rowmax_sum}
            << ",\"scale_max\":" << JsonNumber{probe_scale_max}
            << ",\"scale_sum\":" << JsonNumber{probe_scale_sum}
            << ",\"symw_max\":" << JsonNumber{probe_symw_max}
            << ",\"symw_min\":" << JsonNumber{probe_symw_min} << "}}"
            << ",\"streams\":{\"caller_link\":\"events-only\",\"compute\":true,"
               "\"copy\":true,\"decode\":true}"
            << ",\"storage\":{\"tier\":\""
            << json_escape(dense_storage_tier)
            << "\","
               "\"caller_owned\":false,\"build_source\":\""
            << build_source
            << "\",\"setup_input\":\""
            << (dense_build_source == DENSE_SOURCE_NONE ? "none" :
                dense_raw_factorized ? "raw-integrals" : "orthonormal-dense")
            << "\",\"factorization\":\""
            << (dense_build_source == DENSE_SOURCE_NONE ? "none" :
                dense_raw_factorized
                    ? (std::strcmp(last_metric_solve, "fp64-trsm") == 0
                           ? "cusolver-potrf+cublas-trsm"
                           : "cusolver-potrf+trtri+int8-digit-gemm")
                    : "caller")
            << "\",\"resident_layouts\":"
            << (dense_b ? 2 : (full_device_digit_storage || triangle_storage ? 1 : 0))
            << ",\"resident_format\":\"" << resident_format
            << "\",\"resident_digit_planes\":"
            << (digit_storage ? precision.digits : 0)
            << ",\"storage_location\":\""
            << (device_digit_storage && host_digit_storage && disk_storage
                    ? "hybrid-device+host-pinned+disk" :
                hybrid_digit_storage && disk_storage ? "hybrid-device+disk" :
                host_digit_storage && disk_storage ? "host-pinned+disk" :
                disk_storage ? "disk" :
                hybrid_digit_storage ? "hybrid-device+host-pinned" :
                host_digit_storage ? "host-pinned" :
                (device_digit_storage || triangle_storage || dense_b)
                    ? "device" : "none") << "\""
            << ",\"secondary_codec\":\""
            << (dense_b_digits_zc32 ? "ZC32" : "none") << "\""
            << ",\"digit_raw_bytes\":" << dense_b_digits_raw_bytes
            << ",\"digit_row_stride\":"
            << (digit_storage && naux > 0
                    ? int8dfk::native::align_kernel_width(
                          static_cast<int>(naux),
                          int8dfk::native::kKernelAoAlignment,
                          "reported digit row stride exceeds int32")
                    : 0)
            << ",\"digit_encoded_bytes\":" << dense_b_digits_encoded_bytes
            << ",\"digit_device_bytes\":"
            << (dense_b_digits_device_bytes +
                (lblock_resident ? lblock_host_bytes : 0))
            << ",\"digit_host_bytes\":"
            << (dense_b_digits_host_bytes +
                (lblock_count > 0 && !lblock_resident
                     ? lblock_pinned_bytes : 0))
            << ",\"digit_disk_offset\":" << disk_digit_offset
            << ",\"digit_disk_bytes\":" << disk_digit_bytes
            << ",\"scale_host_bytes\":" << dense_b_digit_scales_host_bytes
            << ",\"pinned_alloc_mode_requested\":\""
            << json_escape(pin_mode_requested) << "\""
            << ",\"pinned_alloc_calls\":"
            << pinned_alloc_ledger.calls.load(std::memory_order_relaxed)
            << ",\"pinned_alloc_bytes\":"
            << pinned_alloc_ledger.bytes.load(std::memory_order_relaxed)
            << ",\"pinned_alloc_ms\":" << JsonNumber{
                   static_cast<double>(pinned_alloc_ledger.total_ns.load(
                       std::memory_order_relaxed)) * kNsToMs}
            << ",\"pinned_populate_ms\":" << JsonNumber{
                   static_cast<double>(pinned_alloc_ledger.populate_ns.load(
                       std::memory_order_relaxed)) * kNsToMs}
            << ",\"pinned_register_ms\":" << JsonNumber{
                   static_cast<double>(pinned_alloc_ledger.register_ns.load(
                       std::memory_order_relaxed)) * kNsToMs}
            << ",\"pinned_hostalloc_ms\":" << JsonNumber{
                   static_cast<double>(pinned_alloc_ledger.hostalloc_ns.load(
                       std::memory_order_relaxed)) * kNsToMs}
            << ",\"pinned_fallback_calls\":"
            << pinned_alloc_ledger.fallback_calls.load(
                   std::memory_order_relaxed)
            << ",\"pinned_hostalloc_bytes\":"
            << pinned_alloc_ledger.hostalloc_bytes.load(
                   std::memory_order_relaxed)
            << ",\"pinned_registered_bytes\":"
            << pinned_alloc_ledger.registered_bytes.load(
                   std::memory_order_relaxed)
            << ",\"pinned_registered_huge_bytes\":"
            << pinned_alloc_ledger.registered_huge_bytes.load(
                   std::memory_order_relaxed)
            << ",\"pinned_write_combined_bytes\":"
            << pinned_alloc_ledger.write_combined_bytes.load(
                   std::memory_order_relaxed)
            << ",\"pinned_thp_bytes\":"
            << pinned_alloc_ledger.thp_bytes.load(std::memory_order_relaxed)
            << ",\"pinned_plain_bytes\":"
            << pinned_alloc_ledger.plain_bytes.load(std::memory_order_relaxed)
            << ",\"scale_disk_bytes\":" << disk_scale_bytes
            << ",\"disk_payload_bytes\":" << disk_payload_bytes
            << ",\"disk_file_bytes\":" << disk_file_bytes
            << ",\"disk_chunk_bytes\":" << disk_chunk_bytes
            << ",\"disk_read_stripe_bytes\":" << disk_stripe_bytes
            << ",\"disk_write_stripe_bytes\":"
            << disk_write_stripe_bytes
            << ",\"disk_io_threads\":" << disk_io_threads
            << ",\"disk_shards\":" << disk_file_count
            << ",\"disk_write_overlap\":"
            << (disk_write_overlap ? "true" : "false")
            << ",\"lblock_store_async\":"
            << (lblock_store_async_engaged ? "true" : "false")
            << ",\"disk_setup_scf_pipeline\":"
            << (lblock_disk_setup_scf_pipeline ? "true" : "false")
            << ",\"disk_preallocation\":"
            << (lblock_disk_preallocation_used ? "true" : "false")
            << ",\"disk_path\":\""
            << (disk_storage
                ? (disk_unlinked ? "<unlinked>" : json_escape(disk_path))
                : "none") << "\""
            << ",\"disk_odirect\":" << (disk_odirect ? "true" : "false")
            << ",\"disk_crc\":" << (disk_crc_enabled ? "true" : "false")
            << ",\"digit_compression_ratio\":"
            << (dense_b_digits_encoded_bytes
                ? static_cast<double>(dense_b_digits_raw_bytes) /
                    static_cast<double>(dense_b_digits_encoded_bytes) : 1.0)
            << ",\"raw_input_layout\":\""
            << json_escape(raw_input_layout)
            << "\",\"raw_stream_builds\":" << raw_stream_builds
            << ",\"raw_stream_chunks\":" << raw_stream_chunks
            << ",\"integral_evaluator\":\""
            << (gint_builds ? "vendored-libgint" :
                raw_stream_builds ? "host-chunk-provider" : "caller-tensor")
            << "\",\"metric_evaluator\":\""
            << (gint_builds ? "native-sm100-md" : "caller-tensor")
            << "\",\"screening_evaluator\":\""
            << (gint_builds ? "native-md-schwarz" : "caller")
            << "\",\"basis_preprocessor\":\""
            << (native_basis_builds ? "native-cpp-segment-sort" :
                gint_builds ? "python-host-plan" : "caller")
            << "\""
            << ",\"lblock_frame_receipt_version\":2"
            << ",\"lblock_frames\":[";
        for (size_t index = 0; index < lblock_bytes.size(); ++index) {
            if (index) out << ",";
            const bool disk_frame =
                index < lblock_disk_offsets.size() &&
                lblock_disk_offsets[index] !=
                    std::numeric_limits<uint64_t>::max();
            const char* placement = lblock_resident ? "device" :
                disk_frame ? "disk" : "host-pinned";
            const uint64_t begin = lblock_span > 0
                ? static_cast<uint64_t>(lblock_span) * index : 0;
            const uint64_t valid = begin < static_cast<uint64_t>(
                    std::max<int64_t>(lblock_naux, 0))
                ? std::min<uint64_t>(
                    static_cast<uint64_t>(std::max<int64_t>(lblock_span, 0)),
                    static_cast<uint64_t>(lblock_naux) - begin)
                : 0;
            const int32_t raw_span = index < lblock_raw_spans.size()
                ? lblock_raw_spans[index] : 0;
            const uint64_t raw_bytes = index < lblock_raw_bytes.size()
                ? lblock_raw_bytes[index] : 0;
            const uint64_t io_bytes = disk_frame &&
                    index < lblock_disk_io_bytes.size()
                ? lblock_disk_io_bytes[index] : 0;
            const LBlockFrameReadReceipt empty_receipt;
            const LBlockFrameReadReceipt& receipt =
                index < lblock_frame_read_receipts.size()
                    ? lblock_frame_read_receipts[index] : empty_receipt;
            out << "{\"index\":" << index
                << ",\"l_begin\":" << begin
                << ",\"l_valid\":" << valid
                << ",\"execution_span\":" << raw_span
                << ",\"raw_bytes\":" << raw_bytes
                << ",\"placement\":\"" << placement << "\""
                << ",\"encoded_bytes\":" << lblock_bytes[index]
                << ",\"io_bytes\":" << io_bytes
                << ",\"disk_offset\":";
            if (disk_frame) out << lblock_disk_offsets[index];
            else out << "null";
            out << ",\"disk_shard\":";
            if (disk_frame && index < lblock_disk_shards.size()) {
                out << lblock_disk_shards[index];
            } else {
                out << "null";
            }
            out << ",\"verified_read_calls\":"
                << receipt.verified_read_calls
                << ",\"setup_prefetch_read_calls\":"
                << receipt.setup_prefetch_read_calls
                << ",\"demand_submit_calls\":"
                << receipt.demand_submit_calls
                << ",\"wrong_block_recoveries\":"
                << receipt.wrong_block_recoveries
                << ",\"runtime_prefetch_hit_calls\":"
                << receipt.runtime_prefetch_hit_calls
                << ",\"setup_prefetch_hit_calls\":"
                << receipt.setup_prefetch_hit_calls
                << ",\"runtime_prefetch_lead_avg_ms\":";
            if (receipt.runtime_prefetch_hit_calls) {
                out << JsonNumber{
                    static_cast<double>(receipt.runtime_prefetch_lead_ns) *
                    kNsToMs /
                    static_cast<double>(receipt.runtime_prefetch_hit_calls)};
            } else {
                out << "null";
            }
            out << ",\"runtime_prefetch_lead_min_ms\":";
            if (receipt.runtime_prefetch_hit_calls) {
                out << JsonNumber{
                    static_cast<double>(receipt.runtime_prefetch_lead_min_ns) *
                    kNsToMs};
            } else {
                out << "null";
            }
            out << ",\"runtime_prefetch_lead_max_ms\":";
            if (receipt.runtime_prefetch_hit_calls) {
                out << JsonNumber{
                    static_cast<double>(receipt.runtime_prefetch_lead_max_ns) *
                    kNsToMs};
            } else {
                out << "null";
            }
            out
                << ",\"encoded_read_bytes\":"
                << receipt.encoded_read_bytes
                << ",\"io_read_bytes\":" << receipt.io_read_bytes
                << ",\"rendezvous_wait_calls\":" << receipt.wait_calls
                << ",\"rendezvous_wait_ms\":" << JsonNumber{
                    static_cast<double>(receipt.rendezvous_wait_ns) * kNsToMs}
                << ",\"rendezvous_wait_max_ms\":" << JsonNumber{
                    static_cast<double>(receipt.rendezvous_wait_max_ns) *
                        kNsToMs}
                << "}";
        }
        out << "]"
            << ",\"runtime_compile\":false}"
            << ",\"kernel_selection\":{\"architecture\":\"sm_100a\","
               "\"extent\":\"runtime\",\"aot_g1_ready\":"
            << ((g1_a_codes || g1_tridir) ? "true" : "false")
            << ",\"aot_g1_kp\":" << g1_kp
            << ",\"aot_g1_kp_live\":" << g1_kp_live
            << ",\"nao\":" << nao
            << ",\"naop\":"
            << (nao > 0
                    ? int8dfk::native::make_ao_shape_plan(
                          static_cast<int>(nao)).nao.selected
                    : 0)
            << ",\"aot_g1_kp_aligned\":"
            << (g1_kp_live > 0
                    ? int8dfk::native::align_kernel_width(
                          g1_kp_live,
                          g1_tridir
                              ? int8dfk::native::kKernelKpAlignment
                              : int8dfk::native::kKernelDenseKpAlignment,
                          "reported G1 KP alignment exceeds int32")
                    : 0)
            << ",\"aot_g1_kp_dispatch_padding\":"
            << (g1_kp_live > 0
                    ? g1_kp - int8dfk::native::align_kernel_width(
                          g1_kp_live,
                          g1_tridir
                              ? int8dfk::native::kKernelKpAlignment
                              : int8dfk::native::kKernelDenseKpAlignment,
                          "reported G1 KP alignment exceeds int32")
                    : 0)
            << ",\"g1_b_nu\":" << (g1_b_nu ? g1_b_nu : g1_kp)
            << ",\"g1_l_block\":" << g1_l_block
            << ",\"g2_split_k\":[" << last_g2_split_k[0] << ","
            << last_g2_split_k[1] << "]"
            << ",\"aot_g1_layout\":\""
            << (g1_tridir ? (g1_screen_columns
                                 ? (g1_b_direct
                                        ? "screened-triangle-direct-bdir"
                                        : "screened-triangle-direct-bell")
                                 : (g1_b_direct
                                        ? "resident-triangle-direct-bdir"
                                        : "resident-triangle-direct-bell")) :
                g1_a_codes ? "full-row" : "none") << "\""
            << ",\"g1_screen\":{\"applied\":"
            << (g1_screen_columns ? "true" : "false")
            << ",\"pair_density\":" << g1_screen_density
            << ",\"columns\":" << g1_screen_columns
            << ",\"kc_fraction\":" << g1_screen_kc_fraction << "}"
            << ",\"j_gamma\":\"" << last_j_gamma << "\""
            << ",\"j\":\""
            << json_escape(last_j_kernel)
            << "\","
               "\"k_direct\":\""
            << (device_digit_storage && host_digit_storage && disk_storage &&
                    dense_b_digits_zc32
                    ? "hybrid_pinned_disk_zc32_read_direct_2gemm_v1" :
                hybrid_digit_storage && disk_storage && dense_b_digits_zc32
                    ? "hybrid_disk_zc32_read_direct_2gemm_v1" :
                host_digit_storage && disk_storage && dense_b_digits_zc32
                    ? "pinned_disk_zc32_read_direct_2gemm_v1" :
                disk_storage && dense_b_digits_zc32
                    ? "disk_zc32_read_direct_2gemm_v1" :
                hybrid_digit_storage && dense_b_digits_zc32
                    ? "hybrid_zc32_upload_direct_2gemm_v1" :
                host_digit_storage && dense_b_digits_zc32
                    ? "pinned_zc32_upload_direct_2gemm_v1" :
                host_digit_storage ? "pinned_digit_upload_direct_2gemm_v1" :
                dense_b_digits_zc32 ? "zc32_digit_decode_direct_2gemm_v1" :
                digit_storage ? "digit_decode_direct_2gemm_v1" :
                triangle_storage ? "triangle_expand_direct_2gemm_v4" :
                "dense_df_single_prepack_2gemm_v3")
            << "\",\"k_tagged\":\""
            << (g1_tridir
                    ? (g1_b_direct
                        ? "aot_fused64_tridir_b_ws3_g2_deterministic_v2"
                        : "aot_fused64_tridir_ws3_g2_deterministic_v2") :
                g1_a_codes ? "aot_fused64_ws3_g1_g2_deterministic_v1" :
                device_digit_storage && host_digit_storage && disk_storage &&
                    dense_b_digits_zc32
                    ? "hybrid_pinned_disk_zc32_read_tagged_2gemm_v1" :
                hybrid_digit_storage && disk_storage && dense_b_digits_zc32
                    ? "hybrid_disk_zc32_read_tagged_2gemm_v1" :
                host_digit_storage && disk_storage && dense_b_digits_zc32
                    ? "pinned_disk_zc32_read_tagged_2gemm_v1" :
                disk_storage && dense_b_digits_zc32
                    ? "disk_zc32_read_tagged_2gemm_v1" :
                hybrid_digit_storage && dense_b_digits_zc32
                    ? "hybrid_zc32_upload_tagged_2gemm_v1" :
                host_digit_storage && dense_b_digits_zc32
                    ? "pinned_zc32_upload_tagged_2gemm_v1" :
                host_digit_storage ? "pinned_digit_upload_tagged_2gemm_v1" :
                dense_b_digits_zc32 ? "zc32_digit_decode_tagged_2gemm_v1" :
                digit_storage ? "digit_decode_tagged_occ_2gemm_v1" :
                triangle_storage ? "triangle_expand_tagged_occ_2gemm_v2" :
                "dense_df_tagged_occ_2gemm_v1")
            << "\",\"last_k\":\""
            << json_escape(last_k_kernel) << "\"}";
        out << ",\"width_plan\":{\"version\":5,\"available\":"
            << (last_k_shape_plan_valid ? "true" : "false");
        if (last_k_shape_plan_valid) {
            const auto& plan = last_k_shape_plan;
            out << ",\"spin_count\":" << plan.spin_count
                << ",\"occupied\":[" << plan.occupied[0] << ","
                << plan.occupied[1] << "]"
                << ",\"nao_live\":" << plan.nao
                << ",\"naop\":" << plan.naop
                << ",\"b_nu\":" << plan.b_nu
                << ",\"chunk_capacity\":" << plan.chunk_capacity
                << ",\"l_span\":" << plan.l_span
                << ",\"consumer_count\":" << plan.consumers.size()
                << ",\"total_nocc_live\":" << plan.total_nocc
                << ",\"total_ncol\":" << plan.total_ncol
                << ",\"total_njp\":" << plan.total_njp
                << ",\"max_nocc_live\":" << plan.max_nocc
                << ",\"max_ncol\":" << plan.max_ncol
                << ",\"max_njp\":" << plan.max_njp
                << ",\"max_output_kp\":" << plan.max_output_kp
                << ",\"consumers\":[";
            bool first_consumer = true;
            for (const auto& consumer : plan.consumers) {
                if (!first_consumer) out << ',';
                first_consumer = false;
                out << "{\"spin\":" << consumer.spin
                    << ",\"chunk_base\":" << consumer.chunk_base
                    << ",\"nocc_live\":" << consumer.nocc
                    << ",\"ncol\":" << consumer.ncol
                    << ",\"njp\":" << consumer.njp
                    << ",\"l_span\":" << consumer.l_span
                    << ",\"output_kp\":" << consumer.output_kp
                    << ",\"last_chunk\":"
                    << (consumer.last_chunk ? "true" : "false") << "}";
            }
            out << "]";
        }
        out << "}"
            << ",\"transfer_plan\":{\"version\":1"
            << ",\"external_lblock_payload\":"
            << ((lblock_count > 0 && !lblock_resident)
                    ? "true" : "false")
            << ",\"consumer_count\":"
            << (last_k_shape_plan_valid
                    ? last_k_shape_plan.consumers.size() : 0)
            << ",\"payload_passes\":";
        if (!last_k_shape_plan_valid || lblock_count <= 0 || lblock_resident) {
            out << 0;
        } else if (last_k_shape_plan.consumers.size() <= 1 ||
                   lblock_consumer_batch_last_status == "active") {
            out << 1;
        } else {
            out << last_k_shape_plan.consumers.size();
        }
        out << ",\"p1\":"
            << ((!last_k_shape_plan_valid || lblock_count <= 0 ||
                 lblock_resident || last_k_shape_plan.consumers.size() <= 1 ||
                 lblock_consumer_batch_last_status == "active")
                    ? "true" : "false")
            << ",\"batch_requested\":"
            << (config.at("INT8_NATIVE_LBLOCK_BATCH_CONSUMERS").value == "1"
                    ? "true" : "false")
            << ",\"batch_status\":\""
            << json_escape(lblock_consumer_batch_last_status) << "\""
            << ",\"b_direct\":" << (g1_b_direct ? "true" : "false")
            << "}"
            << ",\"memory\":{\"private_cuda_pool\":true,"
               "\"pinned_arena_bytes\":" << pinned_arena_bytes
            << ",\"persistent_bytes\":" << persistent_bytes
            << ",\"persistent_scratch_bytes\":" << dense_jk_scratch_bytes
            << ",\"persistent_scratch_capacity_bytes\":"
            << dense_jk_scratch_capacity_bytes
            << ",\"dynamic_direct_scratch_bytes\":" << dense_direct_scratch_bytes
            << ",\"pool_reserved_current_bytes\":" << pool_reserved_current
            << ",\"pool_reserved_high_bytes\":" << pool_reserved_high
            << ",\"pool_used_current_bytes\":" << pool_used_current
            << ",\"pool_used_high_bytes\":" << pool_used_high
            << ",\"setup_temporary_high_water_bytes\":"
            << setup_temporary_high_water_bytes
            << ",\"transient_scratch_high_water_bytes\":"
            << transient_scratch_high_water_bytes
            << ",\"triangle_expand_bytes\":" << triangle_expand_bytes
            << ",\"digit_decode_bytes\":" << digit_decode_bytes
            << ",\"host_pinned_storage_bytes\":"


            << (dense_b_digits_host_bytes + dense_b_digit_scales_host_bytes +
                (lblock_resident ? 0 : lblock_pinned_bytes))
            << ",\"digit_raw_storage_bytes\":" << dense_b_digits_raw_bytes
            << ",\"digit_encoded_storage_bytes\":"
            << dense_b_digits_encoded_bytes
            << ",\"digit_device_storage_bytes\":"
            << (dense_b_digits_device_bytes +
                (lblock_resident ? lblock_host_bytes : 0))
            << ",\"digit_direct_scale_bytes\":"
            << dense_b_digit_scales_direct_bytes
            << ",\"aot_g1_persistent_bytes\":" << g1_a_persistent_bytes
            << ",\"lblock_consumer_batch_scratch_high_water_bytes\":"
            << lblock_consumer_batch_scratch_high_water_bytes
            << ",\"lblock_consumer_batch_state_high_water_bytes\":"
            << lblock_consumer_batch_state_high_water_bytes
            << ",\"disk_bounce_bytes\":"
            << std::accumulate(
                   disk_slots.begin(), disk_slots.end(), uint64_t{0},
                   [](uint64_t total, const DiskBounceSlot& slot) {
                       return total + slot.bytes;
                   }) + std::accumulate(
                   lblock_disk_write_tail_slots.begin(),
                   lblock_disk_write_tail_slots.end(), uint64_t{0},
                   [](uint64_t total, const DiskBounceSlot& slot) {
                       return total + slot.bytes;
                   })
            << ",\"disk_payload_bytes\":" << disk_payload_bytes
            << ",\"digit_upload_bytes\":" << digit_upload_bytes
            << ",\"scratch_high_water_bytes\":" << scratch_high_water_bytes
            << ",\"pgroup_piece_device_high_water_bytes\":"
            << pgroup_piece_device_high_water
            << ",\"pgroup_piece_host_bytes\":"
            << pgroup_piece_host_bytes
            << ",\"pgroup_piece_disk_bytes\":"
            << pgroup_piece_disk_bytes << "}"
            << ",\"resources\":{\"cublaslt\":false,\"cublas\":"
            << (cublas ? "true" : "false") << ",\"cusolver\":"
            << (cusolver ? "true" : "false") << ","
               "\"nvcomp_library\":" << (nvcomp_library ? "true" : "false")
            << ",\"libgint\":" << (gint_library ? "true" : "false")
            << ",\"disk_reader\":" << (disk_storage ? "true" : "false")
            << ",\"disk_writer\":" << (disk_write_calls ? "true" : "false")
            << ",\"disk_io_pool\":" << (disk_io_pool ? "true" : "false")
            << "}"
            << ",\"transfer\":{\"caller_to_compute\":\"cudaEvent\","
               "\"compute_to_caller\":\"cudaEvent\",\"device_syncs\":0,"
               "\"host_digit_upload_calls\":" << digit_upload_calls
            << ",\"host_digit_upload_bytes\":" << digit_upload_bytes
            << ",\"disk_read_calls\":" << disk_read_calls
            << ",\"disk_read_bytes\":" << disk_read_bytes
            << ",\"disk_write_calls\":" << disk_write_calls
            << ",\"disk_write_bytes\":" << disk_write_bytes
            << ",\"disk_read_jobs\":" << disk_read_jobs
            << ",\"disk_write_jobs\":" << disk_write_jobs
            << ",\"disk_read_service_bytes\":"
            << disk_io.read_service_bytes.load(std::memory_order_relaxed)
            << ",\"disk_write_service_bytes\":"
            << disk_io.write_service_bytes.load(std::memory_order_relaxed)
            << "}"
            << ",\"dispatch_manifest\":"
            << (dispatch_manifest ? dispatch_manifest : "{}")
            << ",\"incremental\":{\"state\":\"disabled-in-dense-vertical\","
               "\"events\":[]}"
            << ",\"config\":[";
        bool first = true;
        for (const auto& row : int8dfk::generated::kConfigMeta) {
            const auto& value = config.at(row.name);
            if (!first) out << ',';
            first = false;
            out << "{\"name\":\"" << json_escape(row.name)
                << "\",\"value\":\"" << json_escape(value.value)
                << "\",\"source\":\"" << json_escape(value.source)
                << "\",\"phase\":\"" << json_escape(row.phase)
                << "\",\"reads\":" << value.reads
                << ",\"kernel_consumer\":\"" << json_escape(row.native_consumer) << "\"}";
        }
        out << "],\"launch_ledger\":[";
        first = true;
        for (const auto& row : launch_ledger) {
            if (!first) out << ',';
            first = false;
            out << "{\"kernel\":\"" << json_escape(row.kernel)
                << "\",\"kp\":" << row.kp
                << ",\"njp\":" << row.njp
                << ",\"naop\":" << row.naop
                << ",\"output_kp\":" << row.output_kp
                << ",\"planes\":" << row.planes
                << ",\"split_k\":" << row.split_k
                << ",\"nao_live\":" << row.nao_live
                << ",\"kp_live\":" << row.kp_live
                << ",\"nocc_live\":" << row.nocc_live
                << ",\"ncol\":" << row.ncol
                << ",\"l_valid\":" << row.l_valid
                << ",\"l_span\":" << row.l_span << "}";
        }
        out << "],\"launch_ledger_dropped\":" << launch_ledger_dropped
            << ",\"unread_explicit\":[";
        first = true;
        for (const auto& row : int8dfk::generated::kConfigMeta) {
            const auto& value = config.at(row.name);
            if (value.source != "default" && value.reads == 0) {
                if (!first) out << ',';
                first = false;
                out << "\"" << json_escape(row.name) << "\"";
            }
        }
        out << "]}";
        return out.str();
    }
};

namespace {

uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t size) {
    static const auto tables = [] {
        std::array<std::array<uint32_t, 256>, 8> result{};
        for (uint32_t value = 0; value < 256; ++value) {
            uint32_t entry = value;
            for (int bit = 0; bit < 8; ++bit) {
                entry = (entry >> 1) ^ (UINT32_C(0xedb88320) &
                    static_cast<uint32_t>(-
                        static_cast<int32_t>(entry & 1u)));
            }
            result[0][value] = entry;
        }
        for (size_t slice = 1; slice < result.size(); ++slice) {
            for (size_t value = 0; value < result[slice].size(); ++value) {
                const uint32_t previous = result[slice - 1][value];
                result[slice][value] = result[0][previous & 0xffu] ^
                    (previous >> 8);
            }
        }
        return result;
    }();
    crc = ~crc;
    while (size >= sizeof(uint64_t)) {
        uint64_t word = 0;
        std::memcpy(&word, data, sizeof(word));
        word ^= crc;
        crc = tables[7][word & 0xffu] ^
            tables[6][(word >> 8) & 0xffu] ^
            tables[5][(word >> 16) & 0xffu] ^
            tables[4][(word >> 24) & 0xffu] ^
            tables[3][(word >> 32) & 0xffu] ^
            tables[2][(word >> 40) & 0xffu] ^
            tables[1][(word >> 48) & 0xffu] ^
            tables[0][word >> 56];
        data += sizeof(word);
        size -= sizeof(word);
    }
    while (size--) {
        crc = tables[0][(crc ^ *data++) & 0xffu] ^ (crc >> 8);
    }
    return ~crc;
}

[[noreturn]] void disk_failure(const char* operation) {
    const int saved = errno;
    std::ostringstream out;
    out << operation << ": errno " << saved << " (" << std::strerror(saved) << ')';
    throw StatusError(INT8DFK_STATUS_INTERNAL, out.str());
}

void pwrite_all(int fd, const void* data, size_t size, off_t offset,
                const char* operation) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    size_t complete = 0;
    while (complete < size) {
        const ssize_t result = ::pwrite(fd, bytes + complete, size - complete,
                                        offset + static_cast<off_t>(complete));
        if (result < 0 && errno == EINTR) continue;
        if (result <= 0) disk_failure(operation);
        complete += static_cast<size_t>(result);
    }
}

void pread_all(int fd, void* data, size_t size, off_t offset,
               const char* operation) {
    auto* bytes = static_cast<uint8_t*>(data);
    size_t complete = 0;
    while (complete < size) {
        const ssize_t result = ::pread(fd, bytes + complete, size - complete,
                                       offset + static_cast<off_t>(complete));
        if (result < 0 && errno == EINTR) continue;
        if (result <= 0) disk_failure(operation);
        complete += static_cast<size_t>(result);
    }
}


constexpr uint64_t kDiskMinStripeBytes = 8ull << 20;


uint64_t disk_stripe_plan(uint64_t io_bytes, uint64_t stripe_bytes,
                          int threads, uint64_t* out_units) {
    constexpr uint64_t kDirectAlignment = 4096;
    const uint64_t units = io_bytes / kDirectAlignment;
    if (!units || io_bytes % kDirectAlignment != 0) {
        invalid_state("native disk I/O is not 4096-byte aligned");
    }
    uint64_t count = stripe_bytes
        ? (io_bytes + stripe_bytes - 1) / stripe_bytes : 1;

    const uint64_t by_floor = std::max<uint64_t>(1, io_bytes / kDiskMinStripeBytes);
    count = std::min(count, by_floor);

    const uint64_t worker_count = static_cast<uint64_t>(std::max(threads, 1));
    if (worker_count > 1 && io_bytes / worker_count >= kDiskMinStripeBytes) {
        count = std::max(count, worker_count);
    }
    count = std::max<uint64_t>(1, std::min<uint64_t>(count, units));
    *out_units = units;
    return count;
}


uint64_t submit_disk_stripes(DiskIoPool* pool, int fd, void* data,
                             uint64_t file_offset, uint64_t stripe_count,
                             uint64_t units, bool write, const char* what,
                             std::vector<std::future<void>>* out,
                             DiskIoAccounting* accounting = nullptr) {
    out->reserve(out->size() + static_cast<size_t>(stripe_count));
    for (uint64_t stripe = 0; stripe < stripe_count; ++stripe) {
        const uint64_t first_unit = units * stripe / stripe_count;
        const uint64_t final_unit = units * (stripe + 1) / stripe_count;
        const uint64_t stripe_offset = first_unit * 4096;
        const uint64_t stripe_bytes = (final_unit - first_unit) * 4096;
        if (!stripe_bytes) continue;
        out->push_back(pool->submit(
            [fd, data, stripe_offset, stripe_bytes, file_offset, write,
             what, accounting]() {
                const auto begin = std::chrono::steady_clock::now();
                uint8_t* cursor = static_cast<uint8_t*>(data) + stripe_offset;
                try {
                    if (write) {
                        pwrite_all(fd, cursor,
                                   static_cast<size_t>(stripe_bytes),
                                   static_cast<off_t>(file_offset + stripe_offset),
                                   what);
                    } else {
                        pread_all(fd, cursor,
                                  static_cast<size_t>(stripe_bytes),
                                  static_cast<off_t>(file_offset + stripe_offset),
                                  what);
                    }
                } catch (...) {
                    record_disk_io(accounting, write, stripe_bytes, begin);
                    throw;
                }
                record_disk_io(accounting, write, stripe_bytes, begin);
            }));
    }
    return stripe_count;
}

void wait_disk_stripes(std::vector<std::future<void>>* stripes) {
    std::exception_ptr first_error;
    for (auto& stripe : *stripes) {
        try {
            if (stripe.valid()) stripe.get();
        } catch (...) {
            if (!first_error) first_error = std::current_exception();
        }
    }
    stripes->clear();
    if (first_error) std::rethrow_exception(first_error);
}

uint64_t run_disk_stripes(DiskIoPool* pool, int fd, void* data,
                          uint64_t io_bytes, uint64_t file_offset,
                          uint64_t stripe_count, uint64_t units, bool write,
                          const char* what,
                          DiskIoAccounting* accounting = nullptr) {
    if (!pool || stripe_count <= 1) {
        const auto begin = std::chrono::steady_clock::now();
        try {
            if (write) {
                pwrite_all(fd, data, static_cast<size_t>(io_bytes),
                           static_cast<off_t>(file_offset), what);
            } else {
                pread_all(fd, data, static_cast<size_t>(io_bytes),
                          static_cast<off_t>(file_offset), what);
            }
        } catch (...) {
            record_disk_io(accounting, write, io_bytes, begin);
            throw;
        }
        record_disk_io(accounting, write, io_bytes, begin);
        return 1;
    }
    std::vector<std::future<void>> stripes;
    const uint64_t submitted = submit_disk_stripes(
        pool, fd, data, file_offset, stripe_count, units, write, what,
        &stripes, accounting);
    wait_disk_stripes(&stripes);
    return submitted;
}

void validate_molecule(const int8dfk_molecule_v1* molecule, const char* label) {
    require_v1(molecule, label);
    const uint32_t known_flags = INT8DFK_MOL_ROHF | INT8DFK_MOL_HAS_NELECTRON;
    if (molecule->flags & ~known_flags) {
        invalid(std::string(label) + " has unknown molecule flags");
    }
    if ((molecule->flags & INT8DFK_MOL_ROHF) != 0) {
        unsupported("ROHF is outside the v1 contract; use RHF or UHF explicitly");
    }
    if (molecule->atm_rows && !molecule->atm) invalid(std::string(label) + ".atm is null");
    if (molecule->bas_rows && !molecule->bas) invalid(std::string(label) + ".bas is null");
    if (molecule->env_count && !molecule->env) invalid(std::string(label) + ".env is null");
    if ((molecule->flags & INT8DFK_MOL_HAS_NELECTRON) &&
            molecule->reserved[0] > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        invalid(std::string(label) + ".nelectron exceeds int32 range");
    }
}

size_t dtype_size(uint32_t dtype) {
    switch (dtype) {
        case INT8DFK_DTYPE_F32: return 4;
        case INT8DFK_DTYPE_F64: return 8;
        case INT8DFK_DTYPE_I8: return 1;
        case INT8DFK_DTYPE_I32: return 4;
        case INT8DFK_DTYPE_I64: return 8;
        case INT8DFK_DTYPE_U8: return 1;
        default: invalid("unknown tensor dtype");
    }
}

void validate_tensor_header(const int8dfk_tensor_v1& tensor, const char* label,
                            int device, bool optional = false,
                            bool allow_host = false,
                            bool allow_strided_host = false) {
    if (optional && tensor.data == 0) return;
    require_v1(&tensor, label);
    if (tensor.data == 0) invalid(std::string(label) + ".data is null");
    const uint32_t known_flags = INT8DFK_TENSOR_DEVICE |
        INT8DFK_TENSOR_READONLY | INT8DFK_TENSOR_HOST;
    if (tensor.flags & ~known_flags) {
        invalid(std::string(label) + " has unknown tensor flags");
    }
    const bool on_device = (tensor.flags & INT8DFK_TENSOR_DEVICE) != 0;
    const bool on_host = (tensor.flags & INT8DFK_TENSOR_HOST) != 0;
    if (on_device == on_host || (on_host && !allow_host)) {
        invalid(std::string(label) +
                (allow_host ? " must select exactly one host/device location"
                            : " must be a CUDA device tensor"));
    }
    if (on_device && tensor.device_ordinal != device) {
        invalid(std::string(label) + " is on a different CUDA device");
    }
    if (on_host && tensor.device_ordinal != -1) {
        invalid(std::string(label) + ".device_ordinal must be -1 for host memory");
    }
    if (tensor.ndim == 0 || tensor.ndim > INT8DFK_MAX_NDIM) {
        invalid(std::string(label) + ".ndim is outside 1..4");
    }
    (void)dtype_size(tensor.dtype);
    for (uint32_t i = 0; i < tensor.ndim; ++i) {
        if (tensor.shape[i] <= 0) invalid(std::string(label) + " has a non-positive shape");
    }
    int64_t expected = static_cast<int64_t>(dtype_size(tensor.dtype));
    bool all_zero = true;
    for (uint32_t i = 0; i < tensor.ndim; ++i) all_zero &= tensor.strides[i] == 0;
    if (!all_zero) {
        bool contiguous = true;
        for (int i = static_cast<int>(tensor.ndim) - 1; i >= 0; --i) {
            if (tensor.strides[i] <= 0) {
                invalid(std::string(label) + " has a non-positive byte stride");
            }
            contiguous &= tensor.strides[i] == expected;
            expected *= tensor.shape[i];
        }
        if (!contiguous && !(on_host && allow_strided_host)) {
            invalid(std::string(label) + " must be C-contiguous (byte strides)");
        }
    }
    if (on_device) {
        cudaPointerAttributes attr{};
        const cudaError_t pointer_status = cudaPointerGetAttributes(
            &attr, reinterpret_cast<const void*>(tensor.data));
        if (pointer_status != cudaSuccess) {
            (void)cudaGetLastError();
            cuda_check(pointer_status,
                       (std::string("cudaPointerGetAttributes(") + label + ")").c_str());
        }
        if (attr.type != cudaMemoryTypeDevice && attr.type != cudaMemoryTypeManaged) {
            invalid(std::string(label) + " pointer is not device/managed memory");
        }
        if (attr.device != device) {
            invalid(std::string(label) + " pointer belongs to another device");
        }
    }
}


// stream in the reference shim -- which this context never sees, so nothing

// runs consumed a partially copied tensor and K came out 4e-3..9e-3 wrong.  It
// is deterministic within a process and varies across processes, both the AOT
// and the decode arm inherit it, and compute-sanitizer hides it (memcheck and
// initcheck both serialise enough to close the window).
//
// The build entries are documented as synchronous, and the "no device-wide
// sync" rule applies to `int8dfk_get_jk` only, so a device synchronize here is
// both correct for *any* caller stream and free of that constraint.  Host
// tensors need nothing: their copy is issued by us.
void order_after_caller_stream(const int8dfk_tensor_v1& tensor,
                               const char* label) {
    if (tensor.data == 0) return;
    if ((tensor.flags & INT8DFK_TENSOR_DEVICE) == 0) return;
    cuda_check(cudaDeviceSynchronize(),
               (std::string("cudaDeviceSynchronize(") + label + ")").c_str());
}

struct DenseBuildShape {
    int64_t naux = 0;
    int64_t nao = 0;
    int nelectron = -1;
    uint64_t nao2 = 0;
    uint64_t pair_count = 0;
    // The metric solve runs over the packed AO lower triangle instead of the
    // dense square whenever the dense buffer would be a throwaway intermediate.
    // Only `npair` right-hand sides are independent: the other half is the
    // symmetric duplicate, and the screened-out pairs are zero.
    bool triangle_solve = false;
    // Legacy solves only the screening survivors; solving the whole triangle
    // is what made native's setup scale as nao^1.11 against legacy's nao^0.60.
    // `solve_pair_count == pair_count` and a null rank table select the old
    // uncompacted behaviour exactly.
    uint64_t solve_pair_count = 0;
    uint64_t solve_bytes = 0;
    uint64_t packed_bytes = 0;
    uint64_t triangle_bytes = 0;
    uint64_t digit_bytes = 0;
    uint64_t digit_row_stride = 0;
    uint64_t digit_scale_bytes = 0;
    uint64_t compressed_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t persistent_bytes = 0;
    bool keep_dense_j_layout = false;
};

// `int8_scf/setup_layout.py::_MUELL_DENSE_THR`.  Above this survivor density
// legacy discards the compact MUELL map and contracts the dense/full domain.
// Native may keep its memory-saving analytic TRIDIR representation, but it
// must make the same domain decision.  Keep this cutover in both the width
// probe and the map builder below; otherwise the first can narrow kp for a map
// the second correctly declines to build.
constexpr double kLegacyMuellDenseThreshold = 0.9;

// A digit/compressed storage tier cannot be served from the dense fp64 layout,
// so an explicit tier request has to override the size heuristic below.  Legacy
// runs every tier at every size; native used to reject benzene on devcomp with
// "requires a DF tensor larger than 64 MiB", which is a coverage divergence, not
// a decision the caller asked for.
bool native_compressed_storage_requested(int8dfk_context* context);

DenseBuildShape dense_build_shape(const int8dfk_molecule_v1* molecule,
                                  const int8dfk_tensor_v1& tensor,
                                  const char* label,
                                  int digit_count,
                                  bool force_digit_layout = false,
                                  bool dense_pair_fallback = false) {
    DenseBuildShape shape;
    shape.naux = tensor.shape[0];
    shape.nao = tensor.shape[1];
    shape.nelectron = (molecule->flags & INT8DFK_MOL_HAS_NELECTRON)
        ? static_cast<int>(molecule->reserved[0]) : -1;
    if (shape.naux > std::numeric_limits<int>::max() ||
            shape.nao > std::numeric_limits<int>::max()) {
        unsupported(std::string(label) + " dimensions exceed cuBLAS int32 limits");
    }
    shape.nao2 = checked_mul(static_cast<uint64_t>(shape.nao),
                             static_cast<uint64_t>(shape.nao), "dense nao^2");
    const uint64_t pnao = checked_mul(static_cast<uint64_t>(shape.naux),
                                      static_cast<uint64_t>(shape.nao),
                                      "dense naux*nao");
    if (shape.nao2 > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
            pnao > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        unsupported(std::string(label) +
                    " flattened dimensions exceed cuBLAS int32 limits");
    }
    if (shape.nelectron >= 0) {
        if (static_cast<int64_t>(shape.nelectron) > 2 * shape.nao) {
            invalid("molecule.nelectron exceeds the AO occupation capacity");
        }
        const int64_t spin = static_cast<int64_t>(molecule->spin);
        if (std::abs(spin) > shape.nelectron ||
                ((static_cast<int64_t>(shape.nelectron) + spin) & 1) != 0) {
            invalid("molecule nelectron/spin does not define integer alpha/beta occupations");
        }
    }
    const uint64_t packed_elements = checked_mul(
        static_cast<uint64_t>(shape.naux), shape.nao2, "dense B elements");
    shape.packed_bytes = checked_mul(packed_elements, sizeof(double),
                                     "dense B bytes");
    const uint64_t pair_count = checked_mul(
        static_cast<uint64_t>(shape.nao),
        static_cast<uint64_t>(shape.nao + 1), "dense triangular AO pairs") / 2;
    shape.pair_count = pair_count;
    shape.solve_pair_count = pair_count;
    shape.triangle_bytes = checked_mul(
        checked_mul(static_cast<uint64_t>(shape.naux), pair_count,
                    "dense triangular B elements"),
        sizeof(double), "dense triangular B bytes");
    // Uncompacted by default so every build path -- dense, raw, raw-stream and
    // gint -- has a valid solve extent even when it never considers compaction.
    shape.solve_bytes = shape.triangle_bytes;
    // The raw triangle row needs 128-byte sector alignment, not a whole final
    // common L-block.  Keep exactly one align128 tail; stream/disk frames and
    // resident AOT wrappers consume this same physical stride.
    const auto digit_storage =
        int8dfk::native::make_digit_triangle_storage_plan(
            shape.naux, pair_count, digit_count);
    shape.digit_row_stride = digit_storage.row_stride;
    shape.digit_bytes = digit_storage.raw_bytes;
    shape.digit_scale_bytes = checked_mul(
        pnao, sizeof(double), "dense digit scale bytes");
    shape.compressed_bytes = checked_add(
        shape.digit_bytes, shape.digit_scale_bytes,
        "dense compressed resident bytes");
    // Two cuBLAS GEMMs remain fastest for small J tensors, while retaining a
    // second full layout is the dominant resource regression for real systems.
    // This shape dispatch is AOT-only and is reported for every context.
    constexpr uint64_t kDenseJLayoutLimit = UINT64_C(64) * 1024 * 1024;
    // An explicit dense-pipeline request and the small-tensor size cutover keep
    // two fp64 GEMMs.  A dense *screen* is different: legacy's MUELL builder
    // drops its compact map above 0.9 but still quantises the full digit tensor
    // and runs fused64.  Treating that case as fp64 made ferrocene retain two
    // dense B layouts (~1.27 GB) and made K-only slower than legacy.  Native's
    // TRIDIR analytic/full-map arm represents that same dense digit domain, so
    // screen density must not force the fp64 storage path.
    shape.keep_dense_j_layout = dense_pair_fallback ||
        (!force_digit_layout && shape.packed_bytes <= kDenseJLayoutLimit);
    const uint64_t max_gamma_elements = checked_mul(
        2, static_cast<uint64_t>(shape.naux), "dense UHF gamma elements");
    int max_occupied = 0;
    if (shape.nelectron >= 0) {
        const int64_t nelectron = shape.nelectron;
        const int64_t spin = molecule->spin;
        max_occupied = static_cast<int>(std::max(
            (nelectron + spin) / 2, (nelectron - spin) / 2));
    }
    const uint64_t tagged_elements = checked_mul(
        checked_mul(static_cast<uint64_t>(shape.naux),
                    static_cast<uint64_t>(shape.nao),
                    "dense tagged naux*nao"),
        static_cast<uint64_t>(max_occupied), "dense tagged occupied scratch");
    // One context accepts both RHF and stacked UHF calls.  Size the persistent
    // direct-J workspace for two spins so UHF never silently promotes this
    // routine workspace to a retained dynamic allocation, and so AOT J can use
    // it independently while the K arm owns its larger workspace.
    uint64_t j_partial_elements = checked_mul(
        checked_mul(2, static_cast<uint64_t>(shape.naux),
                    "dense two-spin J partial scratch"),
        static_cast<uint64_t>(shape.nao), "dense J partial scratch");
    if (!shape.keep_dense_j_layout) {
        j_partial_elements = std::max(
            j_partial_elements,
            checked_mul(4, pair_count, "two-spin triangular J scratch"));
    }
    const uint64_t resident_tagged_elements = shape.keep_dense_j_layout
        ? tagged_elements : 0;
    const uint64_t scratch_elements = checked_add(
        max_gamma_elements, std::max(resident_tagged_elements, j_partial_elements),
        "dense persistent scratch elements");
    shape.scratch_bytes = checked_mul(scratch_elements, sizeof(double),
                                      "dense scratch bytes");
    // Runtime scratch is deliberately excluded: it is lazily materialized on
    // the first path that fits this capacity.  In particular, the production
    // AOT JK arm needs a much larger retained buffer and never touches this
    // small workspace.
    shape.persistent_bytes = shape.keep_dense_j_layout
        ? shape.packed_bytes : shape.compressed_bytes;
    if (shape.keep_dense_j_layout) {
        shape.persistent_bytes = checked_add(shape.persistent_bytes,
                                             shape.packed_bytes,
                                             "dense small-shape J layout bytes");
    }
    return shape;
}

struct DenseBuildBuffers {
    double* owned = nullptr;
    double* packed = nullptr;
    int8_t* digits = nullptr;
    double* scales = nullptr;
    double* direct_scales = nullptr;
    uint64_t direct_scale_bytes = 0;
    int8_t* g1_a_codes = nullptr;
    double* g1_a_scales = nullptr;
    double* g1_rowmax = nullptr;
    double* g1_weights = nullptr;
    int* g1_pair_ids = nullptr;
    int* g1_coefficient_indices = nullptr;
    int* g1_kc_off = nullptr;
    int* g1_kc_off_tail = nullptr;
    int* solve_pair_rank = nullptr;
    int* solve_pair_index = nullptr;  // compacted rank -> packed pair
    uint64_t g1_persistent_bytes = 0;
    int g1_kp = 0;
    int g1_kp_live = 0;
    // The A column extent (`g1_kp`) may be narrower than the AO range once
    // the screened map compacts it (legacy's `W_max`); the coefficient digit
    // plane stays nu-indexed, so it keeps its own `pad128(nao)` extent.
    int g1_b_nu = 0;
    int g1_l_block = 0;
    int g1_n_i_pad = 0;
    bool g1_tridir = false;
    bool g1_b_direct = false;
    double* scratch = nullptr;
};

void discard_dense_buffers(int8dfk_context* context,
                           DenseBuildBuffers* buffers) noexcept {
    if (!buffers) return;
    if (buffers->solve_pair_index) {
        (void)cudaFreeAsync(buffers->solve_pair_index, context->compute_stream);
        buffers->solve_pair_index = nullptr;
    }
    if (buffers->solve_pair_rank) {
        (void)cudaFreeAsync(buffers->solve_pair_rank, context->compute_stream);
        buffers->solve_pair_rank = nullptr;
    }
    if (buffers->scratch) {
        (void)cudaFreeAsync(buffers->scratch, context->compute_stream);
        buffers->scratch = nullptr;
    }
    if (buffers->packed) {
        (void)cudaFreeAsync(buffers->packed, context->compute_stream);
        buffers->packed = nullptr;
    }
    if (buffers->digits) {
        (void)cudaFreeAsync(buffers->digits, context->compute_stream);
        buffers->digits = nullptr;
    }
    if (buffers->scales) {
        (void)cudaFreeAsync(buffers->scales, context->compute_stream);
        buffers->scales = nullptr;
    }
    if (buffers->direct_scales) {
        (void)cudaFreeAsync(buffers->direct_scales, context->compute_stream);
        buffers->direct_scales = nullptr;
    }
    buffers->direct_scale_bytes = 0;
    if (buffers->g1_a_codes) {
        (void)cudaFreeAsync(buffers->g1_a_codes, context->compute_stream);
        buffers->g1_a_codes = nullptr;
    }
    if (buffers->g1_a_scales) {
        (void)cudaFreeAsync(buffers->g1_a_scales, context->compute_stream);
        buffers->g1_a_scales = nullptr;
    }
    if (buffers->g1_rowmax) {
        (void)cudaFreeAsync(buffers->g1_rowmax, context->compute_stream);
        buffers->g1_rowmax = nullptr;
    }
    if (buffers->g1_weights) {
        (void)cudaFreeAsync(buffers->g1_weights, context->compute_stream);
        buffers->g1_weights = nullptr;
    }
    if (buffers->g1_pair_ids) {
        (void)cudaFreeAsync(buffers->g1_pair_ids, context->compute_stream);
        buffers->g1_pair_ids = nullptr;
    }
    if (buffers->g1_coefficient_indices) {
        (void)cudaFreeAsync(buffers->g1_coefficient_indices,
                            context->compute_stream);
        buffers->g1_coefficient_indices = nullptr;
    }
    if (buffers->g1_kc_off) {
        (void)cudaFreeAsync(buffers->g1_kc_off, context->compute_stream);
        buffers->g1_kc_off = nullptr;
    }
    if (buffers->g1_kc_off_tail) {
        (void)cudaFreeAsync(buffers->g1_kc_off_tail,
                            context->compute_stream);
        buffers->g1_kc_off_tail = nullptr;
    }
    if (buffers->owned) {
        (void)cudaFreeAsync(buffers->owned, context->compute_stream);
        buffers->owned = nullptr;
    }
    (void)cudaStreamSynchronize(context->compute_stream);
}

void allocate_dense_source(int8dfk_context* context,
                           const DenseBuildShape& shape,
                           DenseBuildBuffers* buffers) {
    if (!buffers || buffers->owned) invalid_state("dense source is already allocated");
    const uint64_t bytes = shape.triangle_solve ? shape.solve_bytes
                                                : shape.packed_bytes;
    cuda_check(cudaMallocFromPoolAsync(reinterpret_cast<void**>(&buffers->owned),
                                       bytes, context->memory_pool,
                                       context->compute_stream),
               "cudaMallocFromPoolAsync(B resident)");
}

void allocate_dense_resident(int8dfk_context* context,
                             const DenseBuildShape& shape,
                             DenseBuildBuffers* buffers,


                             uint64_t digit_bytes_override = 0) {
    if (!buffers || buffers->packed || buffers->digits || buffers->scales ||
            buffers->direct_scales || buffers->scratch) {
        invalid_state("dense resident destinations are already allocated");
    }
    try {
        if (shape.keep_dense_j_layout) {
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&buffers->packed),
                           shape.packed_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(B prepack)");
        } else {
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&buffers->digits),
                           digit_bytes_override ? digit_bytes_override
                                                : shape.digit_bytes,
                           context->memory_pool, context->compute_stream),
                       "cudaMallocFromPoolAsync(B resident digits)");
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&buffers->scales),
                           shape.digit_scale_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(B resident digit scales)");
        }
    } catch (...) {
        if (buffers->scratch) {
            (void)cudaFreeAsync(buffers->scratch, context->compute_stream);
            buffers->scratch = nullptr;
        }
        if (buffers->packed) {
            (void)cudaFreeAsync(buffers->packed, context->compute_stream);
            buffers->packed = nullptr;
        }
        if (buffers->digits) {
            (void)cudaFreeAsync(buffers->digits, context->compute_stream);
            buffers->digits = nullptr;
        }
        if (buffers->scales) {
            (void)cudaFreeAsync(buffers->scales, context->compute_stream);
            buffers->scales = nullptr;
        }
        if (buffers->direct_scales) {
            (void)cudaFreeAsync(buffers->direct_scales,
                                context->compute_stream);
            buffers->direct_scales = nullptr;
        }
        throw;
    }
}

DenseBuildBuffers allocate_dense_buffers(int8dfk_context* context,
                                         const DenseBuildShape& shape) {
    DenseBuildBuffers buffers;
    try {
        allocate_dense_source(context, shape, &buffers);
        allocate_dense_resident(context, shape, &buffers);
    } catch (...) {
        discard_dense_buffers(context, &buffers);
        throw;
    }
    return buffers;
}

int config_integer(const int8dfk_context* context, const char* name) {
    const auto it = context->config_find(name);
    if (it == context->config.end()) {
        invalid(std::string("native config is missing ") + name);
    }
    char* end = nullptr;
    errno = 0;
    const long long value = std::strtoll(it->second.value.c_str(), &end, 10);
    if (errno || end == it->second.value.c_str() || *end != '\0' ||
            value < std::numeric_limits<int>::min() ||
            value > std::numeric_limits<int>::max()) {
        invalid(std::string(name) + " must be an int32 value");
    }
    return static_cast<int>(value);
}

int balanced_g1_l_block(int64_t naux, int requested) {
    if (requested <= 0) return 0;
    if (naux <= 0) invalid("G1_LBLK requires a positive auxiliary extent");
    try {
        return int8dfk::native::make_lblock_shape_plan(naux, requested).span;
    } catch (const std::overflow_error&) {
        unsupported("G1_LBLK effective width exceeds int32");
    }
}

void prepare_dense_g1_a(int8dfk_context* context,
                        const DenseBuildShape& shape,
                        DenseBuildBuffers& buffers,
                        // Pair-block builds have no fp64 tensor to scan;
                        // `rowmaxP` arrives precomputed from the digit planes
                        // (same quantity, deterministic by construction).
                        const double* pairblock_rowmax = nullptr,
                        // The pair-block tail already uploads this CSR for
                        // rowmax/assembly.  Reuse it for the G1 maps instead of
                        // issuing the same pageable H2D a second time.
                        const int* pairblock_screen_rows = nullptr,
                        const int* pairblock_screen_columns = nullptr) {
    // This used to hang off `G1_JIT_AOT_ONLY`, which means "never invoke nvcc"

    // Its default of 0 therefore left the native default configuration running
    // the cuBLAS decode arm and never touching its own AOT kernels, which
    // measured 1.5..4.0x worse per SCF cycle than legacy.  `G1_AOT` states the
    // intent directly.
    const auto requested = context->config_find("G1_AOT");
    if (requested == context->config.end()) {
        invalid("native config is missing G1_AOT");
    }
    const std::string& aot_mode = requested->second.value;
    if (aot_mode == "0") return;
    const bool aot_required = aot_mode == "1";
    const auto tri_direct_it = context->config_find("G1_TRI_DIRECT");
    const auto b_direct_it = context->config_find("G1_B_DIRECT");
    if (tri_direct_it == context->config.end() ||
            b_direct_it == context->config.end()) {
        invalid("native config is missing G1_TRI_DIRECT/G1_B_DIRECT");
    }
    const bool tridir = !shape.keep_dense_j_layout &&
        tri_direct_it->second.value == "1";
    if (tridir) {
        buffers.g1_l_block = balanced_g1_l_block(
            shape.naux, config_integer(context, "G1_LBLK"));
    }
    // BDIR is a pipeline choice, independent of where the persistent A digits
    // live.  Legacy obeys G1_B_DIRECT=0 even for devcomp/stream, gathering the
    // small MO-derived `b_ell` after the A triangle has been staged.  Native
    // used to substitute BDIR=1 for external tiers; values stayed equal, but
    // runner and memory pipeline did not.  Both variants are baked, so consume
    // the same knob directly.
    buffers.g1_b_direct = tridir && b_direct_it->second.value == "1";
    const int b_direct_probe = buffers.g1_b_direct ? 1 : 0;
    // The mu-major scale rows and pair-major triangle rows both use the common
    // minimal align128(naux) storage pitch.  L-block scheduling may choose a
    // wider common period, but that period must never become a tensor stride;
    // only the final 128-row storage tail is zero padding.
    //
    // kp is the digit-split A-column extent.  Legacy derives it from the AO
    // width for *both* layouts (`KEngine.__init__: pad128(nao)`).  The native
    // dense slice used to keep the one historical test shape at 384, which
    // changed benzene's production key from (128,64) to (384,80).
    const auto ao_shape = int8dfk::native::make_ao_shape_plan(
        static_cast<int>(shape.nao));
    int kp = ao_shape.nao.selected;
    int kp_live = static_cast<int>(shape.nao);
    // The coefficient digit plane is nu-indexed, so it always spans the AO
    // range even when the A extent below shrinks.

    //    A stride itself (`kp`), so splitting the two widths
    //    there shrinks its B plane instead of leaving it alone -- water/sto-3g
    //    stopped converging at -72.2 the first time this was unconditional.
    //    Zero means "no split", and every read site falls back to `kp`.
    buffers.g1_b_nu = tridir ? ao_shape.b_nu.selected : 0;

    //    count, so its baseline has to stay the un-narrowed kp.  Measuring the
    //    ratio against a narrowed kp would raise it mechanically (same numerator,
    //    smaller denominator) and could flip the screened branch off *after* the
    //    width was already narrowed for it -- which lands on the analytic map at
    //    a width that cannot address nu.  One baseline, both decisions.
    const int kp_dense = kp;
    // ⭐ Compacted-width parity with legacy.  Legacy runs the G1 kernel at
    // `W_max = bucket_w(pad128(max_mu k_eff))` -- the widest surviving row of


    // **2.50x** (c40h2, 640 -> 256).  The kernel templates were otherwise
    // identical between the arms (NJP_MMA 80 / NST 2 / BKC 64 / njp), so this
    // width was the single remaining structural difference in G1.
    //

    //    rank map both address columns by nu and need `kp >= nao`.  The
    //    predicate below therefore mirrors the one that selects the screened
    //    branch further down -- if the two ever disagree the maps would be
    //    truncated silently.

    //    kp was baked for.  A missing bake is not a slow path here, it drops the
    //    whole call to the cuBLAS decode arm, which is far worse than a wide A.
    const auto kp_compact_probe = context->config_find("G1_KP_COMPACT");
    const bool kp_compact_enabled =
        kp_compact_probe != context->config.end() &&
        kp_compact_probe->second.value != "0";
    if (tridir && kp_compact_enabled) {
        const auto screen_probe = context->config_find("G1_SCREEN");
        const auto& screen_for_width = context->pending_screen;
        const bool screened_maps =
            screen_probe != context->config.end() &&
            screen_probe->second.value == "1" && !screen_for_width.empty() &&
            screen_for_width.nao == static_cast<int>(shape.nao) &&
            screen_for_width.density <= kLegacyMuellDenseThreshold &&
            static_cast<int64_t>(screen_for_width.row_offsets.size()) ==
                static_cast<int64_t>(shape.nao) + 1;

        //    below still bails out to the analytic map when the screen saves too
        //    few trips to pay for compaction (`kc_fraction > G1_SCREEN_MAX_KC`)
        //    and no pair rank forces the map.  The analytic map numbers columns
        //    by nu, so a narrowed kp there silently truncates the AO range --
        //    the first build of this parity landed exactly that and the closed
        //    shell stopped converging.  Replay the same test here.
        bool screened_maps_built = screened_maps;
        if (screened_maps) {
            const auto max_kc_probe = context->config_find("G1_SCREEN_MAX_KC");
            const int64_t naux_pad_probe =
                int8dfk::native::align_kernel_width(
                    static_cast<int>(shape.naux),
                    int8dfk::native::kKernelAoAlignment,
                    "G1 auxiliary row width exceeds int32");
            const std::vector<int32_t> kc_probe =
                int8dfk::native::screened_kc_offsets(
                    screen_for_width, static_cast<int>(naux_pad_probe / 128), 64);
            const double kc_fraction_probe =
                static_cast<double>(kc_probe.back()) /
                (static_cast<double>(kc_probe.size() - 1) *
                 static_cast<double>(kp_dense / 64));
            const double max_kc_probe_value =
                max_kc_probe == context->config.end()
                    ? 0.0
                    : std::strtod(max_kc_probe->second.value.c_str(), nullptr);
            if (kc_fraction_probe > max_kc_probe_value &&
                    !buffers.solve_pair_rank && buffers.g1_b_direct) {
                screened_maps_built = false;
            }
        }
        if (screened_maps_built) {
            int64_t widest = 0;
            for (int64_t mu = 0; mu < static_cast<int64_t>(shape.nao); ++mu) {
                widest = std::max<int64_t>(
                    widest,
                    screen_for_width.row_offsets[static_cast<size_t>(mu) + 1] -
                    screen_for_width.row_offsets[static_cast<size_t>(mu)]);
            }
            kp_live = static_cast<int>(std::max<int64_t>(widest, 1));
            // v2 gives every KP and both layouts the same NJP chunk ladder.
            // Selection therefore depends only on the screened width, never
            // on a molecule/electron-count prediction.  Open shells and ranks
            // above the largest NJP key use the same Gram-additive chunk loop
            // as every other input.
            std::vector<int> common_supported_kps;
            for (int candidate = int8dfk::native::kKernelKpAlignment;
                 candidate <= kp;
                 candidate += int8dfk::native::kKernelKpAlignment) {
                if (int8dfk_sm100_g1_tridir_b_ws3_max_njp(candidate, 0) > 0 &&
                        int8dfk_sm100_g1_tridir_b_ws3_max_njp(
                            candidate, 1) > 0) {
                    common_supported_kps.push_back(candidate);
                }
            }
            const auto kp_shape = int8dfk::native::make_kp_shape_plan(
                static_cast<int>(shape.nao), kp_live, true,
                common_supported_kps);
            if (kp_shape.supported) {
                kp = kp_shape.kp.selected;
            }
        }
    }
    // A shape outside the baked set is not an error unless the caller asked for
    // AOT explicitly: the decode arm is correct, just slower.  The miss key is
    // recorded either way, so falling back is visible in the metrics rather
    // than a silent performance collapse.  Evaluation misses do not extend the
    // public profile; changing that policy requires a new version.
    if (tridir) {
        const bool kp_present =
            int8dfk_sm100_g1_tridir_b_ws3_max_njp(
                kp, b_direct_probe) > 0;
        if (!kp_present) {
            context->record_aot_miss("kp", shape.nao, shape.naux, 0, kp, 0);
            if (!aot_required) return;
            std::ostringstream out;
            out << "native fused64 AOT manifest miss: nao=" << shape.nao
                << " needs kp=" << kp << ", which is not in the baked set";
            unsupported(out.str());
        }
    } else {
        // Dense NJP is chosen at get_jk time from the occupied width, exactly as
        // in legacy.  At build time only prove that this kp has at least one
        // baked dense variant.  Dense variants are allowed to use non-64 widths
        // (the historical 384x80 key), hence the 16-column scan.
        int first_njp = 0;
        for (int njp = 16; njp <= 1024; njp += 16) {
            if (int8dfk_sm100_g1_fused64_supported(kp, njp)) {
                first_njp = njp;
                break;
            }
        }
        if (shape.nao <= kp && first_njp != 0) {
            // The A artifact is independent of NJP; the exact occupied key is
            // checked before launch once the caller supplies the density tag.
        } else {
            context->record_aot_miss(
                "kp-dense", shape.nao, shape.naux, 0, kp, first_njp);
            if (!aot_required) return;
            std::ostringstream out;
            out << "native fused64 dense AOT manifest miss: nao=" << shape.nao
                << " needs kp=" << kp
                << ", which is not in the baked dense set";
            unsupported(out.str());
        }
    }
    const uint64_t n_i = checked_mul(
        static_cast<uint64_t>(shape.naux), static_cast<uint64_t>(shape.nao),
        "G1 A rows");
    const int n_i_pad = int8dfk::native::align_kernel_width(
        static_cast<int>(n_i), int8dfk::native::kKernelAoAlignment,
        "native fused64 G1 padded rows exceed int32");
    const uint64_t rowmax_bytes = checked_mul(
        static_cast<uint64_t>(shape.nao), sizeof(double),
        "G1 rowmax bytes");
    constexpr uint64_t weight_bytes = 5 * sizeof(double);
    cuda_check(cudaMallocFromPoolAsync(
                   reinterpret_cast<void**>(&buffers.g1_rowmax), rowmax_bytes,
                   context->memory_pool, context->compute_stream),
               "cudaMallocFromPoolAsync(G1 rowmax)");
    cuda_check(cudaMallocFromPoolAsync(
                   reinterpret_cast<void**>(&buffers.g1_weights), weight_bytes,
                   context->memory_pool, context->compute_stream),
               "cudaMallocFromPoolAsync(G1 weights)");
    static constexpr double weights[5] = {
        1.0, 1.0 / 256.0, 1.0 / (256.0 * 256.0),
        1.0 / (256.0 * 256.0 * 256.0),
        1.0 / (256.0 * 256.0 * 256.0 * 256.0)};
    cuda_check(cudaMemcpyAsync(buffers.g1_weights, weights, weight_bytes,
                               cudaMemcpyHostToDevice,
                               context->compute_stream),
               "cudaMemcpyAsync(G1 weights)");
    uint64_t artifact_bytes = 0;
    int tail_l_span = 0;
    if (tridir && buffers.g1_l_block > 0) {
        const int64_t final_begin =
            ((shape.naux - 1) / buffers.g1_l_block) *
            static_cast<int64_t>(buffers.g1_l_block);
        const int tail_valid = static_cast<int>(shape.naux - final_begin);
        tail_l_span = int8dfk::native::align_kernel_width(
            tail_valid, int8dfk::native::kKernelAoAlignment,
            "G1 final L-block span exceeds int32");
        if (tail_l_span == buffers.g1_l_block) tail_l_span = 0;
    }
    if (tridir) {
        const int rowmax_status = pairblock_rowmax
            ? static_cast<int>(cudaMemcpyAsync(
                  buffers.g1_rowmax, pairblock_rowmax,
                  static_cast<size_t>(shape.nao) * sizeof(double),
                  cudaMemcpyDeviceToDevice, context->compute_stream))
            : shape.triangle_solve
            ? int8dfk_sm100_prepare_g1_rowmax_triangle(
                reinterpret_cast<uint64_t>(context->compute_stream),
                buffers.owned, context->symscale_w, buffers.g1_rowmax,
                static_cast<int>(shape.naux), static_cast<int>(shape.nao),
                buffers.solve_pair_rank,
                static_cast<int64_t>(shape.solve_pair_count))
            : int8dfk_sm100_prepare_g1_rowmax(
                reinterpret_cast<uint64_t>(context->compute_stream),
                buffers.owned, context->symscale_w, buffers.g1_rowmax,
                static_cast<int>(shape.naux), static_cast<int>(shape.nao));
        cuda_check(static_cast<cudaError_t>(rowmax_status),
                   "sm100 prepare G1 TRIDIR rowmax");
        buffers.g1_tridir = true;
        // With no screen the pair/coefficient maps are analytic and the AOT
        // gather derives them, which avoids two persistent [nao,kp] int32
        // tables.  A screen replaces them with mu's compacted survivor list and
        // adds `kc_off`; `kc_off` is what actually removes work, since kp is
        // only a stride.  Same 0.9 density cut-off and same `max(.,1)` empty-mu
        // correction as `int8_scf/setup_layout.py::_muell_prepare`.
        const auto screen_it = context->config_find("G1_SCREEN");
        const auto screen_max_kc_it = context->config_find("G1_SCREEN_MAX_KC");
        if (screen_it == context->config.end() ||
                screen_max_kc_it == context->config.end()) {
            invalid("native config is missing G1_SCREEN/G1_SCREEN_MAX_KC");
        }
        const auto& screen = context->pending_screen;

        // fallback numbers columns by the packed triangle index, which no
        // longer addresses anything.  When the screen cannot supply one, the
        // dense map kernel writes the same numbering through `pair_rank`.
        const int* const rank_map = buffers.solve_pair_rank;
        if (screen_it->second.value == "1" && !screen.empty() &&
                screen.nao == static_cast<int>(shape.nao) &&
                screen.density <= kLegacyMuellDenseThreshold) {
            const int64_t naux_pad = int8dfk::native::align_kernel_width(
                static_cast<int>(shape.naux),
                int8dfk::native::kKernelAoAlignment,
                "G1 auxiliary row width exceeds int32");
            const int64_t full_blocks_per_mu = naux_pad / 128;
            const std::vector<int32_t> full_kc_off =
                int8dfk::native::screened_kc_offsets(
                    screen, static_cast<int>(full_blocks_per_mu), 64);
            // Compaction is not free: it turns the coefficient gather from a
            // unit-stride walk into a gathered one, and the two [nao,kp] index

            // that overhead outweighs the trip saving on dense molecules
            // (c60 at kc 0.760 is 1.030x *slower*), so the cut-off is a
            // measurement, not the legacy 0.9 density constant.  See
            // `G1_SCREEN_MAX_KC` in `knobs.py` for the full table.
            const double kc_fraction =
                static_cast<double>(full_kc_off.back()) /
                (static_cast<double>(full_kc_off.size() - 1) *
                 static_cast<double>(kp_dense / 64));
            const double max_kc = std::strtod(
                screen_max_kc_it->second.value.c_str(), nullptr);
            if (kc_fraction > max_kc && !rank_map &&
                    buffers.g1_b_direct) {
                context->g1_screen_density = screen.density;
                context->g1_screen_kc_fraction = kc_fraction;
                buffers.g1_kp = kp;
                buffers.g1_kp_live = static_cast<int>(shape.nao);
                buffers.g1_n_i_pad = n_i_pad;
                buffers.g1_persistent_bytes = checked_add(
                    rowmax_bytes, weight_bytes, "G1 bound persistent bytes");
                return;
            }
            int64_t widest_screen_row = 0;
            for (int64_t mu = 0; mu < static_cast<int64_t>(shape.nao); ++mu) {
                widest_screen_row = std::max<int64_t>(
                    widest_screen_row,
                    screen.row_offsets[static_cast<size_t>(mu) + 1] -
                        screen.row_offsets[static_cast<size_t>(mu)]);
            }
            kp_live = static_cast<int>(
                std::max<int64_t>(widest_screen_row, 1));
            // The kernel resets its row-block index for every L block.  Its
            // prefix table must therefore describe one common block width,
            // not the full auxiliary extent.  Trip counts repeat for all L
            // blocks of a given mu, so this changes only the table shape, not
            // the screen or its measured density.
            const int64_t blocks_per_mu = buffers.g1_l_block > 0
                ? buffers.g1_l_block / 128 : full_blocks_per_mu;
            const std::vector<int32_t> kc_off =
                blocks_per_mu == full_blocks_per_mu
                    ? full_kc_off
                    : int8dfk::native::screened_kc_offsets(
                          screen, static_cast<int>(blocks_per_mu), 64);
            const std::vector<int32_t> tail_kc_off = tail_l_span > 0
                ? int8dfk::native::screened_kc_offsets(
                      screen, tail_l_span / 128, 64)
                : std::vector<int32_t>{};
            const uint64_t map_elements = checked_mul(
                static_cast<uint64_t>(shape.nao), static_cast<uint64_t>(kp),
                "G1 screened map elements");
            const uint64_t map_bytes = checked_mul(
                map_elements, sizeof(int), "G1 screened map bytes");
            const uint64_t kc_bytes = checked_mul(
                static_cast<uint64_t>(kc_off.size()), sizeof(int32_t),
                "G1 screened kc bytes");
            const uint64_t tail_kc_bytes = checked_mul(
                static_cast<uint64_t>(tail_kc_off.size()), sizeof(int32_t),
                "G1 screened tail kc bytes");
            const uint64_t row_bytes = checked_mul(
                static_cast<uint64_t>(screen.row_offsets.size()),
                sizeof(int32_t), "G1 screen row offset bytes");
            const uint64_t column_bytes = checked_mul(
                static_cast<uint64_t>(screen.columns.size()), sizeof(int32_t),
                "G1 screen column bytes");
            if ((pairblock_screen_rows == nullptr) !=
                    (pairblock_screen_columns == nullptr)) {
                invalid("pair-block screen device CSR is incomplete");
            }
            int* row_offsets_device =
                const_cast<int*>(pairblock_screen_rows);
            int* columns_device =
                const_cast<int*>(pairblock_screen_columns);
            const bool own_screen_device = row_offsets_device == nullptr;
            try {
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&buffers.g1_pair_ids),
                               map_bytes, context->memory_pool,
                               context->compute_stream),
                           "cudaMallocFromPoolAsync(G1 screened pair ids)");
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(
                                   &buffers.g1_coefficient_indices),
                               map_bytes, context->memory_pool,
                               context->compute_stream),
                           "cudaMallocFromPoolAsync(G1 screened coefficients)");
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&buffers.g1_kc_off),
                               kc_bytes, context->memory_pool,
                               context->compute_stream),
                           "cudaMallocFromPoolAsync(G1 screened kc offsets)");
                if (tail_kc_bytes) {
                    cuda_check(cudaMallocFromPoolAsync(
                                   reinterpret_cast<void**>(
                                       &buffers.g1_kc_off_tail),
                                   tail_kc_bytes, context->memory_pool,
                                   context->compute_stream),
                               "cudaMallocFromPoolAsync(G1 screened tail kc offsets)");
                }
                if (own_screen_device) {
                    cuda_check(cudaMallocFromPoolAsync(
                                   reinterpret_cast<void**>(&row_offsets_device),
                                   row_bytes, context->memory_pool,
                                   context->compute_stream),
                               "cudaMallocFromPoolAsync(G1 screen row offsets)");
                    cuda_check(cudaMallocFromPoolAsync(
                                   reinterpret_cast<void**>(&columns_device),
                                   column_bytes, context->memory_pool,
                                   context->compute_stream),
                               "cudaMallocFromPoolAsync(G1 screen columns)");
                    cuda_check(cudaMemcpyAsync(
                                   row_offsets_device, screen.row_offsets.data(),
                                   row_bytes, cudaMemcpyHostToDevice,
                                   context->compute_stream),
                               "cudaMemcpyAsync(G1 screen row offsets)");
                    cuda_check(cudaMemcpyAsync(
                                   columns_device, screen.columns.data(),
                                   column_bytes, cudaMemcpyHostToDevice,
                                   context->compute_stream),
                               "cudaMemcpyAsync(G1 screen columns)");
                }
                cuda_check(cudaMemcpyAsync(
                               buffers.g1_kc_off, kc_off.data(), kc_bytes,
                               cudaMemcpyHostToDevice, context->compute_stream),
                           "cudaMemcpyAsync(G1 screened kc offsets)");
                if (tail_kc_bytes) {
                    cuda_check(cudaMemcpyAsync(
                                   buffers.g1_kc_off_tail,
                                   tail_kc_off.data(), tail_kc_bytes,
                                   cudaMemcpyHostToDevice,
                                   context->compute_stream),
                               "cudaMemcpyAsync(G1 screened tail kc offsets)");
                }
                const int map_status =
                    int8dfk_sm100_prepare_g1_screened_tridir_maps(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        row_offsets_device, columns_device, buffers.g1_pair_ids,
                        buffers.g1_coefficient_indices,
                        static_cast<int>(shape.nao), kp, rank_map);
                cuda_check(static_cast<cudaError_t>(map_status),
                           "sm100 prepare G1 screened TRIDIR maps");
                // The host vectors die with this scope, so the uploads must
                // complete before it exits.
                cuda_check(cudaStreamSynchronize(context->compute_stream),
                           "cudaStreamSynchronize(G1 screened maps)");
            } catch (...) {
                if (own_screen_device && row_offsets_device) {
                    (void)cudaFreeAsync(row_offsets_device,
                                        context->compute_stream);
                }
                if (own_screen_device && columns_device) {
                    (void)cudaFreeAsync(columns_device, context->compute_stream);
                }
                throw;
            }
            if (own_screen_device) {
                cuda_check(cudaFreeAsync(row_offsets_device,
                                         context->compute_stream),
                           "cudaFreeAsync(G1 screen row offsets)");
                cuda_check(cudaFreeAsync(columns_device,
                                         context->compute_stream),
                           "cudaFreeAsync(G1 screen columns)");
            }
            artifact_bytes = checked_add(
                checked_add(map_bytes, map_bytes, "G1 screened map pair"),
                checked_add(kc_bytes, tail_kc_bytes,
                            "G1 screened kc artifacts"),
                "G1 screened map artifacts");
            context->g1_screen_density = screen.density;
            context->g1_screen_columns =
                static_cast<uint64_t>(screen.columns.size());
            context->g1_screen_kc_fraction = kc_fraction;
        } else if (rank_map || !buffers.g1_b_direct) {
            // No usable screen with either compacted planes or the non-BDIR
            // runner.  Compacted A digits need `pair_ids`; non-BDIR needs
            // `coefficient_indices` to materialise legacy's per-mu `B_ell`.
            // The dispatch deliberately accepts all three map arguments or
            // none, so materialise the complete dense identity map and its
            // full-width trip table in both cases.  Passing bare K-major
            // coefficient codes to the TMA runner used to contract only the
            // first apparent AO tile on caller-supplied dense tensors.
            const uint64_t map_bytes = checked_mul(
                checked_mul(static_cast<uint64_t>(shape.nao),
                            static_cast<uint64_t>(kp),
                            "G1 dense map elements"),
                sizeof(int), "G1 dense map bytes");
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&buffers.g1_pair_ids),
                           map_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(G1 dense pair ids)");
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(
                               &buffers.g1_coefficient_indices),
                           map_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(G1 dense coefficients)");
            const int map_status = int8dfk_sm100_prepare_g1_dense_tridir_maps(
                reinterpret_cast<uint64_t>(context->compute_stream),
                buffers.g1_pair_ids, buffers.g1_coefficient_indices,
                static_cast<int>(shape.nao), kp, rank_map);
            cuda_check(static_cast<cudaError_t>(map_status),
                       "sm100 prepare G1 dense TRIDIR maps");
            // The dispatch takes all three maps or none, so the trip table has
            // to exist too -- here with every mu at its full `nao` width, which
            // is what the analytic map implied.
            const int64_t naux_pad = int8dfk::native::align_kernel_width(
                static_cast<int>(shape.naux),
                int8dfk::native::kKernelAoAlignment,
                "G1 auxiliary row width exceeds int32");
            const int64_t blocks_per_mu = buffers.g1_l_block > 0
                ? buffers.g1_l_block / 128 : naux_pad / 128;
            const int64_t chunks_per_mu =
                int8dfk::native::align_kernel_width(
                    static_cast<int>(shape.nao),
                    int8dfk::native::kKernelKpAlignment,
                    "G1 dense row chunk width exceeds int32") /
                int8dfk::native::kKernelKpAlignment;
            std::vector<int32_t> full_kc(
                static_cast<size_t>(shape.nao * blocks_per_mu) + 1, 0);
            for (size_t entry = 1; entry < full_kc.size(); ++entry) {
                full_kc[entry] =
                    static_cast<int32_t>(entry * chunks_per_mu);
            }
            std::vector<int32_t> tail_kc;
            if (tail_l_span > 0) {
                const int64_t tail_blocks_per_mu = tail_l_span / 128;
                tail_kc.assign(
                    static_cast<size_t>(shape.nao * tail_blocks_per_mu) + 1,
                    0);
                for (size_t entry = 1; entry < tail_kc.size(); ++entry) {
                    tail_kc[entry] =
                        static_cast<int32_t>(entry * chunks_per_mu);
                }
            }
            const uint64_t kc_bytes = checked_mul(
                static_cast<uint64_t>(full_kc.size()), sizeof(int32_t),
                "G1 dense kc bytes");
            const uint64_t tail_kc_bytes = checked_mul(
                static_cast<uint64_t>(tail_kc.size()), sizeof(int32_t),
                "G1 dense tail kc bytes");
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&buffers.g1_kc_off),
                           kc_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(G1 dense kc offsets)");
            cuda_check(cudaMemcpyAsync(
                           buffers.g1_kc_off, full_kc.data(), kc_bytes,
                           cudaMemcpyHostToDevice, context->compute_stream),
                       "cudaMemcpyAsync(G1 dense kc offsets)");
            if (tail_kc_bytes) {
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(
                                   &buffers.g1_kc_off_tail),
                               tail_kc_bytes, context->memory_pool,
                               context->compute_stream),
                           "cudaMallocFromPoolAsync(G1 dense tail kc offsets)");
                cuda_check(cudaMemcpyAsync(
                               buffers.g1_kc_off_tail, tail_kc.data(),
                               tail_kc_bytes, cudaMemcpyHostToDevice,
                               context->compute_stream),
                           "cudaMemcpyAsync(G1 dense tail kc offsets)");
            }
            cuda_check(cudaStreamSynchronize(context->compute_stream),
                       "cudaStreamSynchronize(G1 dense kc offsets)");
            artifact_bytes = checked_add(
                checked_add(map_bytes, map_bytes, "G1 dense map pair"),
                checked_add(kc_bytes, tail_kc_bytes,
                            "G1 dense kc artifacts"),
                "G1 dense map artifacts");
        }
    } else {
        if (pairblock_rowmax) {
            // The dense (non-TRIDIR) A-code arm reads the fp64 tensor the
            // pair-block build never materialises.
            invalid("pair-block gint build requires the TRIDIR G1 arm");
        }
        const uint64_t code_bytes = checked_mul(
            checked_mul(5, static_cast<uint64_t>(n_i_pad),
                        "G1 A digit rows"),
            kp,
            "G1 A digit bytes");
        const uint64_t scale_bytes = checked_mul(
            static_cast<uint64_t>(n_i_pad), sizeof(double),
            "G1 A scale bytes");
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&buffers.g1_a_codes), code_bytes,
                       context->memory_pool, context->compute_stream),
                   "cudaMallocFromPoolAsync(G1 A codes)");
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&buffers.g1_a_scales), scale_bytes,
                       context->memory_pool, context->compute_stream),
                   "cudaMallocFromPoolAsync(G1 A scales)");
        const int status = int8dfk_sm100_prepare_g1_a(
            reinterpret_cast<uint64_t>(context->compute_stream), buffers.owned,
            buffers.g1_a_codes, buffers.g1_a_scales, buffers.g1_rowmax,
            static_cast<int>(shape.naux), static_cast<int>(shape.nao),
            n_i_pad, kp, context->symscale_w);
        cuda_check(static_cast<cudaError_t>(status), "sm100 prepare G1 A");
        artifact_bytes = checked_add(code_bytes, scale_bytes,
                                     "G1 dense A artifacts");
    }


    if (buffers.g1_rowmax) {
        std::vector<double> host_rowmax(static_cast<size_t>(shape.nao));
        cuda_check(cudaMemcpyAsync(
                       host_rowmax.data(), buffers.g1_rowmax,
                       host_rowmax.size() * sizeof(double),
                       cudaMemcpyDeviceToHost, context->compute_stream),
                   "cudaMemcpyAsync(probe rowmax)");
        std::vector<double> host_scales(
            static_cast<size_t>(shape.naux) * shape.nao);
        const bool scales_ready = buffers.scales != nullptr;
        if (scales_ready) {
            cuda_check(cudaMemcpyAsync(
                           host_scales.data(), buffers.scales,
                           host_scales.size() * sizeof(double),
                           cudaMemcpyDeviceToHost, context->compute_stream),
                       "cudaMemcpyAsync(probe scales)");
        }
        std::vector<double> host_w(static_cast<size_t>(shape.nao));
        if (context->symscale_w) {
            cuda_check(cudaMemcpyAsync(
                           host_w.data(), context->symscale_w,
                           host_w.size() * sizeof(double),
                           cudaMemcpyDeviceToHost, context->compute_stream),
                       "cudaMemcpyAsync(probe symw)");
        }
        cuda_check(cudaStreamSynchronize(context->compute_stream),
                   "cudaStreamSynchronize(probe)");
        for (double value : host_rowmax) {
            context->probe_rowmax_max =
                std::max(context->probe_rowmax_max, value);
            context->probe_rowmax_sum += value;
        }
        if (scales_ready) {
            for (double value : host_scales) {
                context->probe_scale_max =
                    std::max(context->probe_scale_max, value);
                context->probe_scale_sum += value;
            }
        }
        if (context->symscale_w) {
            context->probe_symw_min = host_w.empty() ? 0.0 : host_w[0];
            for (double value : host_w) {
                context->probe_symw_max =
                    std::max(context->probe_symw_max, value);
                context->probe_symw_min =
                    std::min(context->probe_symw_min, value);
            }
        }
    }
    buffers.g1_kp = kp;
    buffers.g1_kp_live = kp_live;
    buffers.g1_n_i_pad = n_i_pad;
    buffers.g1_persistent_bytes = checked_add(
        artifact_bytes,
        checked_add(rowmax_bytes, weight_bytes, "G1 bound persistent bytes"),
        "G1 total persistent bytes");
}

void allocate_direct_scale_layout(int8dfk_context* context,
                                  const DenseBuildShape& shape,
                                  DenseBuildBuffers& buffers,
                                  bool allow_compressed = false) {
    if (buffers.direct_scales || shape.keep_dense_j_layout) return;
    const auto tri_direct = context->config_find("G1_TRI_DIRECT");
    if (tri_direct == context->config.end()) {
        invalid("native config is missing G1_TRI_DIRECT");
    }
    if (tri_direct->second.value != "1") return;
    const auto compressed = context->config_find("INT8_TRIL_NVCOMP");
    if (compressed == context->config.end()) {
        invalid("native config is missing INT8_TRIL_NVCOMP");
    }
    // Whole-blob compressed tiers build this layout transiently after decode.
    // The L-block ring can retain it: scales are tiny beside the digit payload
    // and are invariant across calls, so rebuilding them defeats streaming.
    if (compressed->second.value != "0" && !allow_compressed) return;
    // Variable final-frame storage is still block-major, but its aggregate
    // row extent is exactly align128(naux): every preceding boundary and the
    // final compact span are both 128-aligned.
    const uint64_t scale_extent = static_cast<uint64_t>(
        int8dfk::native::align_kernel_width(
            static_cast<int>(shape.naux),
            int8dfk::native::kKernelAoAlignment,
            "direct scale row width exceeds int32"));
    buffers.direct_scale_bytes = checked_mul(
        checked_mul(scale_extent, static_cast<uint64_t>(shape.nao),
                    "direct scale elements"),
        sizeof(double), "direct scale bytes");
    cuda_check(cudaMallocFromPoolAsync(
                   reinterpret_cast<void**>(&buffers.direct_scales),
                   buffers.direct_scale_bytes, context->memory_pool,
                   context->compute_stream),
               "cudaMallocFromPoolAsync(blocked direct digit scales)");
}

void prepack_dense_b(int8dfk_context* context, const DenseBuildShape& shape,
                     DenseBuildBuffers& buffers) {
    // The rank-1 similarity has to exist before anything reads the tensor:
    // the G1 a-priori bound is taken on `A~`, not on `A`.
    //
    // The gate is digit storage, not `triangle_solve`.  Legacy forces
    // `INT8_SYMSCALE` on in CORE (`int8_scf/params.py:76-80`), so it runs the
    // preconditioner whatever the caller handed over; keying it off the
    // triangle path made the caller-supplied-B entry points quantise a
    // different tensor from production, which is a divergence in its own right
    // and also stops the injection ladder from isolating a single stage.
    if (!shape.keep_dense_j_layout) {
        const int64_t nao = shape.nao;
        const int64_t naux = shape.naux;
        if (context->symscale_w && context->symscale_w_nao < nao) {
            cuda_check(cudaFree(context->symscale_w),
                       "cudaFree(symmetric rank-1 w resize)");
            context->symscale_w = nullptr;
        }
        if (!context->symscale_w) {
            cuda_check(cudaMalloc(
                           reinterpret_cast<void**>(&context->symscale_w),
                           static_cast<size_t>(nao) * sizeof(double)),
                       "cudaMalloc(symmetric rank-1 w)");
            context->symscale_w_nao = nao;
        }
        double* row_scale = nullptr;
        double* c = nullptr;
        double* u = nullptr;
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&row_scale),
                       static_cast<size_t>(naux * nao) * sizeof(double),
                       context->memory_pool, context->compute_stream),
                   "cudaMallocFromPoolAsync(symmetric rank-1 row scale)");
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&c),
                       static_cast<size_t>(naux) * sizeof(double),
                       context->memory_pool, context->compute_stream),
                   "cudaMallocFromPoolAsync(symmetric rank-1 c)");
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&u),
                       static_cast<size_t>(nao) * sizeof(double),
                       context->memory_pool, context->compute_stream),
                   "cudaMallocFromPoolAsync(symmetric rank-1 u)");
        // Four alternating sweeps, the count legacy fixed at
        // `int8_scf/gpu_setup.py:399`.
        const int scale_status = int8dfk_sm100_symmetric_rank1_scale(
            reinterpret_cast<uint64_t>(context->compute_stream), buffers.owned,
            row_scale, c, u, context->symscale_w, buffers.scales, naux, nao, 4,
            shape.triangle_solve ? 1 : 0, buffers.solve_pair_rank,
            static_cast<int64_t>(shape.solve_pair_count));
        cuda_check(static_cast<cudaError_t>(scale_status),
                   "sm100 symmetric rank-1 scale");
        cuda_check(cudaFreeAsync(u, context->compute_stream),
                   "cudaFreeAsync(symmetric rank-1 u)");
        cuda_check(cudaFreeAsync(c, context->compute_stream),
                   "cudaFreeAsync(symmetric rank-1 c)");
        cuda_check(cudaFreeAsync(row_scale, context->compute_stream),
                   "cudaFreeAsync(symmetric rank-1 row scale)");
    } else if (context->symscale_w) {
        // The dense-J layout stores fp64 `B` verbatim, so nothing scaled it and
        // the boundary undo must stay off.  Keep the invariant local rather than
        // relying on `int8dfk_context_reset` having run first.
        cuda_check(cudaFree(context->symscale_w),
                   "cudaFree(symmetric rank-1 w, dense J layout)");
        context->symscale_w = nullptr;
        context->symscale_w_nao = 0;
    }
    prepare_dense_g1_a(context, shape, buffers);
    allocate_direct_scale_layout(context, shape, buffers);
    if (shape.keep_dense_j_layout) {
        const int prepack_status = int8dfk_sm100_prepack_b(
            reinterpret_cast<uint64_t>(context->compute_stream), buffers.owned,
            buffers.packed, shape.naux, shape.nao);
        cuda_check(static_cast<cudaError_t>(prepack_status), "sm100 prepack B");
    } else {
        const int pack_status = shape.triangle_solve

            // needs (mu, nu) back.  Handing it `solve_pair_rank` reads -1 for
            // every screened pair and indexes `symw` out of bounds -- caught by

            ? int8dfk_sm100_quantize_b_digits_symmetric_triangle(
                reinterpret_cast<uint64_t>(context->compute_stream),
                buffers.owned, buffers.digits, buffers.scales,
                context->symscale_w, shape.naux, shape.nao,
                buffers.solve_pair_index,
                static_cast<int64_t>(shape.solve_pair_count))
            : buffers.g1_tridir
            ? int8dfk_sm100_quantize_b_digits_symmetric(
                reinterpret_cast<uint64_t>(context->compute_stream),
                buffers.owned, buffers.digits, buffers.scales,
                context->symscale_w, shape.naux, shape.nao)
            : int8dfk_sm100_quantize_b_digits(
                reinterpret_cast<uint64_t>(context->compute_stream),
                buffers.owned, buffers.digits, buffers.scales,
                context->symscale_w, shape.naux, shape.nao);
        cuda_check(static_cast<cudaError_t>(pack_status),
                   "sm100 quantize B resident digits");
        if (buffers.direct_scales) {
            const int transpose_status = int8dfk_sm100_transpose_digit_scales(
                reinterpret_cast<uint64_t>(context->compute_stream),
                buffers.scales, buffers.direct_scales, shape.naux,
                shape.nao, buffers.g1_l_block);
            cuda_check(static_cast<cudaError_t>(transpose_status),
                       "sm100 transpose direct digit scales");
        }
    }
}

void release_dense_source(int8dfk_context* context,
                          DenseBuildBuffers* buffers) {
    if (!buffers->owned) return;
    cuda_check(cudaFreeAsync(buffers->owned, context->compute_stream),
               "cudaFreeAsync(B setup staging)");
    buffers->owned = nullptr;
}

DenseBuildSource tensor_build_source(const int8dfk_tensor_v1& first,
                                     const int8dfk_tensor_v1* second = nullptr) {
    const bool first_host = (first.flags & INT8DFK_TENSOR_HOST) != 0;
    if (!second) return first_host ? DENSE_SOURCE_HOST : DENSE_SOURCE_DEVICE;
    const bool second_host = (second->flags & INT8DFK_TENSOR_HOST) != 0;
    if (first_host == second_host) {
        return first_host ? DENSE_SOURCE_HOST : DENSE_SOURCE_DEVICE;
    }
    return DENSE_SOURCE_MIXED;
}

struct Zc32BuildBlob {
    uint8_t* allocation = nullptr;
    uint64_t capacity = 0;
    uint64_t encoded_bytes = 0;
};

Zc32BuildBlob encode_zc32_digits(int8dfk_context* context,
                                 const int8_t* digits,
                                 uint64_t raw_bytes) {
    Zc32BuildBlob blob;
    void* workspace = nullptr;
    const uint64_t workspace_bytes =
        int8dfk_sm100_zc32_encode_workspace_bytes(raw_bytes);
    const uint64_t maximum = int8dfk_sm100_zc32_max_encoded_bytes(raw_bytes);
    if (!maximum || (raw_bytes && !workspace_bytes)) {
        unsupported("native ZC32 size exceeds the AOT codec limits");
    }
    try {
        if (workspace_bytes) {
            cuda_check(cudaMallocFromPoolAsync(
                           &workspace, workspace_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(ZC32 encode workspace)");
        }
        uint64_t exact = 0;
        const int analyze_status = int8dfk_sm100_zc32_analyze(
            reinterpret_cast<uint64_t>(context->compute_stream),
            reinterpret_cast<const uint8_t*>(digits), raw_bytes,
            workspace, workspace_bytes, &exact);
        cuda_check(static_cast<cudaError_t>(analyze_status),
                   "sm100 ZC32 analyze digits");
        if (exact < 32 || exact > maximum) {
            invalid_state("native ZC32 analyzer produced an invalid size");
        }
        blob.capacity = exact;
        blob.encoded_bytes = exact;
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&blob.allocation),
                       blob.capacity, context->memory_pool,
                       context->compute_stream),
                   "cudaMallocFromPoolAsync(ZC32 exact encoded digits)");
        const int pack_status = int8dfk_sm100_zc32_pack_analyzed_exact(
            reinterpret_cast<uint64_t>(context->compute_stream),
            reinterpret_cast<const uint8_t*>(digits), raw_bytes,
            blob.allocation, blob.capacity, workspace, workspace_bytes, exact);
        cuda_check(static_cast<cudaError_t>(pack_status),
                   "sm100 ZC32 pack digits");
        uint64_t header[2] = {0, 0};
        cuda_check(cudaMemcpyAsync(header, blob.allocation, sizeof(header),
                                   cudaMemcpyDeviceToHost,
                                   context->compute_stream),
                   "cudaMemcpyAsync(ZC32 header)");
        // Exact encoded size is data-dependent.  Synchronize only the setup
        // stream; this also closes every producer of the raw digit payload.
        cuda_check(cudaStreamSynchronize(context->compute_stream),
                   "cudaStreamSynchronize(ZC32 encode)");
        if (header[0] != raw_bytes || header[1] < 32 ||
                header[1] > blob.capacity) {
            invalid_state("native ZC32 encoder produced an invalid header");
        }
        if (workspace) {
            cuda_check(cudaFreeAsync(workspace, context->compute_stream),
                       "cudaFreeAsync(ZC32 encode workspace)");
            workspace = nullptr;
        }
        return blob;
    } catch (...) {
        (void)cudaStreamSynchronize(context->compute_stream);
        if (workspace) (void)cudaFree(workspace);
        if (blob.allocation) (void)cudaFree(blob.allocation);
        blob.allocation = nullptr;
        throw;
    }
}

uint64_t zc32_group_count_host(uint64_t raw_bytes) {
    return (raw_bytes + UINT64_C(1023)) / UINT64_C(1024);
}

uint64_t zc32_metadata_bytes_host(uint64_t raw_bytes) {
    const uint64_t groups = zc32_group_count_host(raw_bytes);
    return checked_add(
        UINT64_C(16),
        checked_add(checked_mul(groups, UINT64_C(4), "ZC32 mask bytes"),
                    checked_mul(groups + 1, UINT64_C(4),
                                "ZC32 offset bytes"),
                    "ZC32 table bytes"),
        "ZC32 metadata bytes");
}

void release_storage_ablation_device(int8dfk_context* context) noexcept {
    if (!context) return;
    (void)cudaStreamSynchronize(context->compute_stream);
    if (context->storage_ablation_raw) {
        (void)cudaFree(context->storage_ablation_raw);
    }
    if (context->storage_ablation_encoded) {
        (void)cudaFree(context->storage_ablation_encoded);
    }
    if (context->storage_ablation_decoded) {
        (void)cudaFree(context->storage_ablation_decoded);
    }
    if (context->storage_ablation_workspace) {
        (void)cudaFree(context->storage_ablation_workspace);
    }
    if (context->storage_ablation_mismatch_device) {
        (void)cudaFree(context->storage_ablation_mismatch_device);
    }
    context->storage_ablation_raw = nullptr;
    context->storage_ablation_encoded = nullptr;
    context->storage_ablation_decoded = nullptr;
    context->storage_ablation_workspace = nullptr;
    context->storage_ablation_mismatch_device = nullptr;
    context->storage_ablation_raw_capacity = 0;
    context->storage_ablation_frame_capacity = 0;
    context->storage_ablation_encoded_capacity = 0;
    context->storage_ablation_workspace_capacity = 0;
}

void initialize_storage_ablation_device(
        int8dfk_context* context, const DenseBuildShape& shape) {
    if (!context || !context->storage_ablation_enabled) return;
    if (!shape.triangle_solve || shape.solve_pair_count <= 0 ||
            shape.naux <= 0) {
        invalid("storage ablation requires a screened triangular build");
    }
    if (context->storage_ablation_raw || context->storage_ablation_encoded ||
            context->storage_ablation_decoded ||
            context->storage_ablation_workspace) {
        invalid_state("storage ablation device buffers are already active");
    }
    const int span = int8dfk::native::make_lblock_shape_plan(
        shape.naux, config_integer(context, "G1_LBLK")).span;
    const uint64_t physical_rows = static_cast<uint64_t>(
        int8dfk::native::compact_lblock_rows_unchecked(shape.naux));
    const uint64_t bytes_per_pair = checked_mul(
        physical_rows, sizeof(double),
        "storage ablation FP64 physical bytes per pair");
    const uint64_t budget = std::max<uint64_t>(
        context->storage_ablation_tile_budget, bytes_per_pair);
    const int64_t pair_tile = static_cast<int64_t>(std::min<uint64_t>(
        static_cast<uint64_t>(shape.solve_pair_count), budget / bytes_per_pair));
    if (pair_tile <= 0) invalid_state("storage ablation pair tile is empty");
    const uint64_t raw_capacity = checked_mul(
        static_cast<uint64_t>(pair_tile), bytes_per_pair,
        "storage ablation FP64 tile bytes");
    const uint64_t frame_capacity = checked_mul(
        checked_mul(static_cast<uint64_t>(pair_tile),
                    static_cast<uint64_t>(span),
                    "storage ablation FP64 frame elements"),
        sizeof(double), "storage ablation FP64 frame bytes");
    const uint64_t encoded_capacity =
        int8dfk_sm100_zc32_max_encoded_bytes(frame_capacity);
    const uint64_t workspace_capacity =
        int8dfk_sm100_zc32_encode_workspace_bytes(frame_capacity);
    if (!encoded_capacity || !workspace_capacity) {
        unsupported("storage ablation tile exceeds the native ZC32 limits");
    }
    try {
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&context->storage_ablation_raw),
                       raw_capacity, context->memory_pool,
                       context->compute_stream),
                   "cudaMallocFromPoolAsync(storage ablation FP64 tile)");
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(
                           &context->storage_ablation_encoded),
                       encoded_capacity, context->memory_pool,
                       context->compute_stream),
                   "cudaMallocFromPoolAsync(storage ablation encoded)");
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(
                           &context->storage_ablation_decoded),
                       frame_capacity, context->memory_pool,
                       context->compute_stream),
                   "cudaMallocFromPoolAsync(storage ablation decoded)");
        cuda_check(cudaMallocFromPoolAsync(
                       &context->storage_ablation_workspace,
                       workspace_capacity, context->memory_pool,
                       context->compute_stream),
                   "cudaMallocFromPoolAsync(storage ablation workspace)");
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(
                           &context->storage_ablation_mismatch_device),
                       sizeof(uint32_t), context->memory_pool,
                       context->compute_stream),
                   "cudaMallocFromPoolAsync(storage ablation mismatch)");
        cuda_check(cudaMemsetAsync(context->storage_ablation_raw, 0,
                                   raw_capacity, context->compute_stream),
                   "cudaMemsetAsync(storage ablation FP64 tile)");
    } catch (...) {
        release_storage_ablation_device(context);
        throw;
    }
    context->storage_ablation_pair_tile = pair_tile;
    context->storage_ablation_total_pairs = shape.solve_pair_count;
    context->storage_ablation_naux = shape.naux;
    context->storage_ablation_tile_begin = 0;
    context->storage_ablation_tile_pairs = std::min<int64_t>(
        pair_tile, shape.solve_pair_count);
    context->storage_ablation_tile_filled = 0;
    context->storage_ablation_expected_rank = 0;
    context->storage_ablation_span = span;
    context->storage_ablation_raw_capacity = raw_capacity;
    context->storage_ablation_frame_capacity = frame_capacity;
    context->storage_ablation_encoded_capacity = encoded_capacity;
    context->storage_ablation_workspace_capacity = workspace_capacity;
    context->storage_ablation_raw_physical_bytes = 0;
    context->storage_ablation_zc32_payload_bytes = 0;
    context->storage_ablation_zc32_metadata_bytes = 0;
    context->storage_ablation_zc32_padding_bytes = 0;
    context->storage_ablation_zc32_aligned_bytes = 0;
    context->storage_ablation_chunks = 0;
    context->storage_ablation_zero_chunks = 0;
    context->storage_ablation_tiles = 0;
    context->storage_ablation_byte_exact = true;
}

void process_storage_ablation_tile(int8dfk_context* context) {
    if (!context || !context->storage_ablation_enabled) return;
    const int64_t tile_pairs = context->storage_ablation_tile_pairs;
    if (tile_pairs <= 0 ||
            context->storage_ablation_tile_filled != tile_pairs) {
        invalid_state("storage ablation FP64 tile is incomplete");
    }
    const int64_t naux = context->storage_ablation_naux;
    const int span = context->storage_ablation_span;
    const int64_t blocks = int8dfk::native::lblock_count_for_span(
        naux, span);
    for (int64_t block = 0; block < blocks; ++block) {
        const int64_t l_begin = block * static_cast<int64_t>(span);
        const int64_t execution_span =
            int8dfk::native::lblock_execution_span_unchecked(
                naux, span, block);
        const uint64_t raw_bytes = checked_mul(
            checked_mul(static_cast<uint64_t>(tile_pairs),
                        static_cast<uint64_t>(execution_span),
                        "storage ablation frame elements"),
            sizeof(double), "storage ablation frame bytes");
        const uint64_t source_offset = checked_mul(
            checked_mul(static_cast<uint64_t>(tile_pairs),
                        static_cast<uint64_t>(l_begin),
                        "storage ablation frame row offset"),
            sizeof(double), "storage ablation frame byte offset");
        const auto* source = reinterpret_cast<const uint8_t*>(
            context->storage_ablation_raw) + source_offset;
        uint64_t exact = 0;
        const int analyze_status = int8dfk_sm100_zc32_analyze(
            reinterpret_cast<uint64_t>(context->compute_stream), source,
            raw_bytes, context->storage_ablation_workspace,
            context->storage_ablation_workspace_capacity, &exact);
        cuda_check(static_cast<cudaError_t>(analyze_status),
                   "sm100 ZC32 analyze storage ablation FP64");
        const uint64_t maximum =
            int8dfk_sm100_zc32_max_encoded_bytes(raw_bytes);
        if (exact < 32 || exact > maximum ||
                exact > context->storage_ablation_encoded_capacity) {
            invalid_state("storage ablation ZC32 analyzer returned bad size");
        }
        const int pack_status = int8dfk_sm100_zc32_pack_analyzed_exact(
            reinterpret_cast<uint64_t>(context->compute_stream), source,
            raw_bytes, context->storage_ablation_encoded,
            context->storage_ablation_encoded_capacity,
            context->storage_ablation_workspace,
            context->storage_ablation_workspace_capacity, exact);
        cuda_check(static_cast<cudaError_t>(pack_status),
                   "sm100 ZC32 pack storage ablation FP64");
        cuda_check(cudaMemsetAsync(
                       context->storage_ablation_mismatch_device, 0,
                       sizeof(uint32_t), context->compute_stream),
                   "cudaMemsetAsync(storage ablation mismatch)");
        const int decode_status = int8dfk_sm100_zc32_decode(
            reinterpret_cast<uint64_t>(context->compute_stream),
            context->storage_ablation_encoded, exact,
            context->storage_ablation_decoded, raw_bytes, 1);
        cuda_check(static_cast<cudaError_t>(decode_status),
                   "sm100 ZC32 decode storage ablation FP64");
        const int compare_status = int8dfk_sm100_storage_ablation_compare_bytes(
            reinterpret_cast<uint64_t>(context->compute_stream), source,
            context->storage_ablation_decoded, raw_bytes,
            context->storage_ablation_mismatch_device);
        cuda_check(static_cast<cudaError_t>(compare_status),
                   "sm100 byte compare storage ablation FP64");
        uint32_t mismatch = 0;
        cuda_check(cudaMemcpyAsync(
                       &mismatch,
                       context->storage_ablation_mismatch_device,
                       sizeof(mismatch), cudaMemcpyDeviceToHost,
                       context->compute_stream),
                   "cudaMemcpyAsync(storage ablation mismatch scalar)");
        cuda_check(cudaStreamSynchronize(context->compute_stream),
                   "cudaStreamSynchronize(storage ablation FP64 frame)");
        const uint64_t groups = zc32_group_count_host(raw_bytes);
        const uint64_t metadata = zc32_metadata_bytes_host(raw_bytes);
        const uint64_t payload_offset = checked_add(
            metadata, UINT64_C(31),
            "storage ablation ZC32 metadata alignment") & ~UINT64_C(31);
        if (exact < payload_offset || (exact - payload_offset) % 32) {
            invalid_state("storage ablation ZC32 frame extent is malformed");
        }
        const uint64_t live_chunks = (exact - payload_offset) / 32;
        const uint64_t chunks = (raw_bytes + 31) / 32;
        if (live_chunks > chunks) {
            invalid_state("storage ablation live chunks exceed raw chunks");
        }
        context->storage_ablation_raw_physical_bytes = checked_add(
            context->storage_ablation_raw_physical_bytes, raw_bytes,
            "storage ablation raw total");
        context->storage_ablation_zc32_payload_bytes = checked_add(
            context->storage_ablation_zc32_payload_bytes,
            checked_mul(live_chunks, UINT64_C(32),
                        "storage ablation payload bytes"),
            "storage ablation payload total");
        context->storage_ablation_zc32_metadata_bytes = checked_add(
            context->storage_ablation_zc32_metadata_bytes, metadata,
            "storage ablation metadata total");
        context->storage_ablation_zc32_padding_bytes = checked_add(
            context->storage_ablation_zc32_padding_bytes,
            payload_offset - metadata, "storage ablation padding total");
        context->storage_ablation_zc32_aligned_bytes = checked_add(
            context->storage_ablation_zc32_aligned_bytes, exact,
            "storage ablation encoded total");
        context->storage_ablation_chunks = checked_add(
            context->storage_ablation_chunks, chunks,
            "storage ablation chunk total");
        context->storage_ablation_zero_chunks = checked_add(
            context->storage_ablation_zero_chunks, chunks - live_chunks,
            "storage ablation zero chunk total");
        context->storage_ablation_byte_exact =
            context->storage_ablation_byte_exact && mismatch == 0;
        ++context->zc32_encode_calls;
        ++context->zc32_decode_calls;
        (void)groups;
    }
    ++context->storage_ablation_tiles;
    context->storage_ablation_tile_begin += tile_pairs;
    const int64_t remaining = context->storage_ablation_total_pairs -
        context->storage_ablation_tile_begin;
    context->storage_ablation_tile_pairs = std::min<int64_t>(
        context->storage_ablation_pair_tile, std::max<int64_t>(remaining, 0));
    context->storage_ablation_tile_filled = 0;
    if (remaining > 0) {
        cuda_check(cudaMemsetAsync(
                       context->storage_ablation_raw, 0,
                       context->storage_ablation_raw_capacity,
                       context->compute_stream),
                   "cudaMemsetAsync(storage ablation next FP64 tile)");
    }
}

void consume_storage_ablation_segment(
        int8dfk_context* context, const double* stage,
        const int* slot_rank_device, const std::vector<int32_t>& slot_rank_host,
        int64_t slot_begin, int64_t used) {
    if (!context || !context->storage_ablation_enabled) return;
    if (!stage || !slot_rank_device || used <= 0 || slot_begin < 0 ||
            slot_begin > static_cast<int64_t>(slot_rank_host.size()) - used) {
        invalid_state("storage ablation received a malformed setup segment");
    }
    int64_t rank_lo = context->storage_ablation_total_pairs;
    int64_t rank_hi = -1;
    for (int64_t row = 0; row < used; ++row) {
        const int64_t rank = slot_rank_host[
            static_cast<size_t>(slot_begin + row)];
        rank_lo = std::min(rank_lo, rank);
        rank_hi = std::max(rank_hi, rank);
    }
    if (rank_lo != context->storage_ablation_expected_rank ||
            rank_hi - rank_lo + 1 != used) {
        invalid_state("storage ablation setup segments are not rank-contiguous");
    }
    int64_t cursor = rank_lo;
    const int64_t segment_end = rank_hi + 1;
    while (cursor < segment_end) {
        const int64_t tile_end = context->storage_ablation_tile_begin +
            context->storage_ablation_tile_pairs;
        const int64_t take_end = std::min(segment_end, tile_end);
        const int scatter_status = int8dfk_sm100_storage_ablation_scatter_fp64(
            reinterpret_cast<uint64_t>(context->compute_stream), stage,
            slot_rank_device + slot_begin,
            context->storage_ablation_raw, used,
            context->storage_ablation_naux,
            context->storage_ablation_tile_begin,
            context->storage_ablation_tile_pairs,
            context->storage_ablation_span);
        cuda_check(static_cast<cudaError_t>(scatter_status),
                   "sm100 scatter storage ablation FP64 tile");
        context->storage_ablation_tile_filled += take_end - cursor;
        context->storage_ablation_expected_rank += take_end - cursor;
        cursor = take_end;
        if (context->storage_ablation_tile_filled ==
                context->storage_ablation_tile_pairs) {
            process_storage_ablation_tile(context);
        }
    }
}

int config_positive_int(const int8dfk_context* context, const char* name) {
    const auto it = context->config_find(name);
    if (it == context->config.end()) {
        invalid(std::string("native config is missing ") + name);
    }
    char* end = nullptr;
    errno = 0;
    const long long value = std::strtoll(it->second.value.c_str(), &end, 10);
    if (errno || end == it->second.value.c_str() || *end != '\0' ||
            value <= 0 || value > std::numeric_limits<int>::max()) {
        invalid(std::string(name) + " must be a positive int32 value");
    }
    return static_cast<int>(value);
}


uint64_t native_disk_stripe_bytes(const int8dfk_context* context) {
    const auto it = context->config_find("INT8_NATIVE_DISK_STRIPE_MB");
    int stripe_mb = 0;
    if (it != context->config.end() && !it->second.value.empty()) {
        stripe_mb = std::atoi(it->second.value.c_str());
    }
    if (stripe_mb <= 0) {
        stripe_mb = config_positive_int(context, "INT8_TRIL_DISK_CHUNK_MB");
    }
    if (stripe_mb <= 0) invalid("native disk stripe size must be positive");
    return checked_mul(static_cast<uint64_t>(stripe_mb),
                       UINT64_C(1024) * 1024, "native disk stripe bytes");
}

uint64_t native_disk_write_stripe_bytes(const int8dfk_context* context) {
    const auto it = context->config_find(
        "INT8_NATIVE_DISK_WRITE_STRIPE_MB");
    int stripe_mb = 0;
    if (it != context->config.end() && !it->second.value.empty()) {
        stripe_mb = std::atoi(it->second.value.c_str());
    }
    if (stripe_mb <= 0) {
        return native_disk_stripe_bytes(context);
    }
    return checked_mul(static_cast<uint64_t>(stripe_mb),
                       UINT64_C(1024) * 1024,
                       "native disk write stripe bytes");
}

void initialize_disk_storage(int8dfk_context* context,
                             const Zc32BuildBlob& encoded_digits,
                             uint64_t disk_digit_offset,
                             const double* device_scales,
                             uint64_t disk_digit_bytes,
                             uint64_t disk_scale_bytes) {
    constexpr uint64_t kDirectAlignment = 4096;
    const uint64_t payload_bytes = checked_add(
        disk_digit_bytes, disk_scale_bytes, "disk payload bytes");
    if (!payload_bytes) invalid_state("disk tier has an empty payload");
    const int requested_slots = config_positive_int(
        context, "INT8_TRIL_DISK_NBUF");
    const int requested_threads = config_positive_int(
        context, "INT8_TRIL_DISK_THREADS");
    const int chunk_mb = config_positive_int(
        context, "INT8_TRIL_DISK_CHUNK_MB");
    const uint64_t chunk_bytes = checked_mul(
        static_cast<uint64_t>(chunk_mb), UINT64_C(1024) * 1024,
        "disk chunk bytes");
    if (chunk_bytes % kDirectAlignment != 0) {
        invalid("INT8_TRIL_DISK_CHUNK_MB must yield a 4096-byte aligned chunk");
    }
    const auto config_value = [&](const char* name) -> const std::string& {
        const auto it = context->config_find(name);
        if (it == context->config.end()) {
            invalid(std::string("native config is missing ") + name);
        }
        return it->second.value;
    };
    const bool odirect = config_value("INT8_TRIL_DISK_ODIRECT") == "1";
    const bool keep = config_value("INT8_TRIL_DISK_KEEP") == "1";
    const bool crc_enabled = config_value("INT8_TRIL_DISK_CRC") == "1";
    const bool write_overlap =
        config_value("INT8_TRIL_DISK_WOVERLAP") == "1";
    std::string directory = config_value("INT8_TRIL_DISK_DIR");
    while (directory.size() > 1 && directory.back() == '/') directory.pop_back();
    if (directory.empty()) invalid("INT8_TRIL_DISK_DIR must not be empty");

    const uint64_t file_bytes = align_up_bytes(
        payload_bytes, kDirectAlignment, "disk file bytes");
    const uint64_t chunk_count = (file_bytes + chunk_bytes - 1) / chunk_bytes;
    const int slot_count = static_cast<int>(std::min<uint64_t>(
        static_cast<uint64_t>(requested_slots), chunk_count));
    int fd = -1;
    std::string path;
    int flags = O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC;
#ifdef O_DIRECT
    if (odirect) flags |= O_DIRECT;
#else
    if (odirect) unsupported("O_DIRECT is unavailable on this Linux build");
#endif
    for (int attempt = 0; attempt < 32 && fd < 0; ++attempt) {
        const uint64_t sequence = g_disk_file_sequence.fetch_add(
            1, std::memory_order_relaxed);
        path = directory + "/int8dfk-" + std::to_string(::getpid()) + "-" +
            std::to_string(sequence) + ".zc32";
        fd = ::open(path.c_str(), flags, S_IRUSR | S_IWUSR);
        if (fd < 0 && errno != EEXIST) disk_failure("open(native disk tier)");
    }
    if (fd < 0) disk_failure("open(native disk tier unique path)");

    std::vector<DiskBounceSlot> slots;
    std::unique_ptr<DiskIoPool> io_pool;
    std::vector<std::future<void>> pending_writes;
    uint64_t write_jobs = 0;
    try {
        if (::ftruncate(fd, static_cast<off_t>(file_bytes)) != 0) {
            disk_failure("ftruncate(native disk tier)");
        }
        if (!keep && ::unlink(path.c_str()) != 0) {
            disk_failure("unlink(native disk tier)");
        }
        slots.reserve(slot_count);
        for (int index = 0; index < slot_count; ++index) {
            DiskBounceSlot slot;
            void* allocation = nullptr;
            const int allocation_status = ::posix_memalign(
                &allocation, kDirectAlignment, static_cast<size_t>(chunk_bytes));
            if (allocation_status != 0 || !allocation) {
                errno = allocation_status ? allocation_status : ENOMEM;
                disk_failure("posix_memalign(native disk bounce)");
            }
            slot.data = allocation;
            slot.bytes = chunk_bytes;
            cuda_check(cudaHostRegister(slot.data, slot.bytes,
                                        cudaHostRegisterPortable),
                       "cudaHostRegister(native disk bounce)");
            try {
                cuda_check(cudaEventCreateWithFlags(
                               &slot.copied, cudaEventDisableTiming),
                           "cudaEventCreate(native disk bounce)");
            } catch (...) {
                (void)cudaHostUnregister(slot.data);
                std::free(slot.data);
                slot.data = nullptr;
                throw;
            }
            try {
                slots.push_back(slot);
            } catch (...) {
                if (slot.copied) (void)cudaEventDestroy(slot.copied);
                (void)cudaHostUnregister(slot.data);
                std::free(slot.data);
                throw;
            }
        }
        io_pool = std::make_unique<DiskIoPool>(requested_threads);
        pending_writes.resize(slots.size());

        uint32_t crc = 0;
        for (uint64_t offset = 0, chunk_index = 0;
                offset < payload_bytes;
                offset += chunk_bytes, ++chunk_index) {
            const size_t slot_index = static_cast<size_t>(
                chunk_index % slots.size());
            DiskBounceSlot& slot = slots[slot_index];
            if (pending_writes[slot_index].valid()) {
                pending_writes[slot_index].get();
            }
            const uint64_t valid = std::min(chunk_bytes, payload_bytes - offset);
            const uint64_t io_bytes = std::min(chunk_bytes, file_bytes - offset);
            std::memset(slot.data, 0, static_cast<size_t>(io_bytes));
            uint64_t logical = offset;
            uint64_t destination_offset = 0;
            uint64_t remaining = valid;
            if (logical < disk_digit_bytes) {
                const uint64_t part = std::min(
                    remaining, disk_digit_bytes - logical);
                cuda_check(cudaMemcpyAsync(
                               slot.data,
                               encoded_digits.allocation + disk_digit_offset + logical,
                               part, cudaMemcpyDeviceToHost,
                               context->compute_stream),
                           "cudaMemcpyAsync(ZC32 disk digit chunk)");
                logical += part;
                destination_offset += part;
                remaining -= part;
            }
            if (remaining) {
                const uint64_t scale_offset = logical - disk_digit_bytes;
                cuda_check(cudaMemcpyAsync(
                               static_cast<uint8_t*>(slot.data) + destination_offset,
                               reinterpret_cast<const uint8_t*>(device_scales) +
                                   scale_offset,
                               remaining, cudaMemcpyDeviceToHost,
                               context->compute_stream),
                           "cudaMemcpyAsync(ZC32 disk scale chunk)");
            }
            cuda_check(cudaStreamSynchronize(context->compute_stream),
                       "cudaStreamSynchronize(ZC32 disk write chunk)");
            if (crc_enabled) {
                crc = crc32_update(crc,
                    static_cast<const uint8_t*>(slot.data),
                    static_cast<size_t>(valid));
            }
            if (write_overlap) {
                pending_writes[slot_index] = io_pool->submit(
                    [fd, data = slot.data, io_bytes, offset]() {
                        pwrite_all(fd, data, static_cast<size_t>(io_bytes),
                                   static_cast<off_t>(offset),
                                   "pwrite(native disk tier)");
                    });
                ++write_jobs;
            } else {
                pwrite_all(fd, slot.data, static_cast<size_t>(io_bytes),
                           static_cast<off_t>(offset),
                           "pwrite(native disk tier)");
            }
        }
        for (auto& pending : pending_writes) {
            if (pending.valid()) pending.get();
        }
        if (::fsync(fd) != 0) disk_failure("fsync(native disk tier)");

        // Publish only through no-throw moves/swaps.  In particular, copying
        // `path` after assigning disk_fd used to leave context with a closed
        // fd when std::string allocation failed and the local catch closed it.
        context->disk_path.swap(path);
        context->disk_fd = fd;
        context->disk_unlinked = !keep;
        context->disk_odirect = odirect;
        context->disk_crc_enabled = crc_enabled;
        context->disk_crc32 = crc;
        context->disk_payload_bytes = payload_bytes;
        context->disk_file_bytes = file_bytes;
        context->disk_chunk_bytes = chunk_bytes;
        context->disk_digit_bytes = disk_digit_bytes;
        context->disk_digit_offset = disk_digit_offset;
        context->disk_scale_bytes = disk_scale_bytes;
        context->disk_slots = std::move(slots);
        context->disk_io_pool = std::move(io_pool);
        context->disk_io_threads = requested_threads;
        context->disk_write_overlap = write_overlap;
        ++context->disk_write_calls;
        context->disk_write_bytes += payload_bytes;
        context->disk_write_chunks += chunk_count;
        context->disk_write_jobs += write_jobs;
        fd = -1;
    } catch (...) {
        io_pool.reset();
        for (auto& slot : slots) {
            if (slot.copied) (void)cudaEventDestroy(slot.copied);
            if (slot.data) {
                (void)cudaHostUnregister(slot.data);
                std::free(slot.data);
            }
        }
        if (fd >= 0) (void)::close(fd);
        if (keep && !path.empty()) (void)::unlink(path.c_str());
        throw;
    }
}

void stage_disk_storage(int8dfk_context* context,
                        uint8_t* encoded_destination,
                        double* scale_destination) {
    if (context->disk_fd < 0 || context->disk_slots.empty() ||
            !context->disk_io_pool) {
        invalid_state("native disk storage is not initialized");
    }
    if (context->disk_digit_bytes && !encoded_destination) {
        invalid_state("native disk digit destination is null");
    }
    if (context->disk_scale_bytes && !scale_destination) {
        invalid_state("native disk scale destination is null");
    }
    uint32_t crc = 0;
    const uint64_t payload_bytes = context->disk_payload_bytes;
    const uint64_t chunk_bytes = context->disk_chunk_bytes;
    const uint64_t chunk_count =
        (context->disk_file_bytes + chunk_bytes - 1) / chunk_bytes;
    struct PendingRead {
        std::vector<std::future<void>> stripes;
        uint64_t offset = 0;
        uint64_t valid = 0;
        uint64_t io_bytes = 0;
    };
    std::vector<PendingRead> pending(context->disk_slots.size());
    uint64_t submitted_jobs = 0;

    const auto submit_read = [&](uint64_t chunk_index, size_t slot_index) {
        DiskBounceSlot& slot = context->disk_slots[slot_index];
        PendingRead& read = pending[slot_index];
        read.offset = chunk_index * chunk_bytes;
        read.valid = std::min(chunk_bytes, payload_bytes - read.offset);
        read.io_bytes = std::min(
            chunk_bytes, context->disk_file_bytes - read.offset);
        const uint64_t alignment = 4096;
        const uint64_t units = read.io_bytes / alignment;
        const uint64_t stripe_count = std::min<uint64_t>(
            static_cast<uint64_t>(context->disk_io_threads), units);
        if (!stripe_count || read.io_bytes % alignment != 0) {
            invalid_state("native disk read stripe is not 4096-byte aligned");
        }
        std::shared_future<void> reusable = context->disk_io_pool->submit(
            [context, copied = slot.copied]() {
                cuda_check(cudaSetDevice(context->device),
                           "cudaSetDevice(native disk reader)");
                cuda_check(cudaEventSynchronize(copied),
                           "cudaEventSynchronize(native disk bounce reuse)");
            }).share();
        read.stripes.clear();
        read.stripes.reserve(static_cast<size_t>(stripe_count));
        for (uint64_t stripe = 0; stripe < stripe_count; ++stripe) {
            const uint64_t first_unit = units * stripe / stripe_count;
            const uint64_t final_unit = units * (stripe + 1) / stripe_count;
            const uint64_t stripe_offset = first_unit * alignment;
            const uint64_t stripe_bytes =
                (final_unit - first_unit) * alignment;
            read.stripes.push_back(context->disk_io_pool->submit(
                [context, reusable, data = slot.data, stripe_offset,
                 stripe_bytes, file_offset = read.offset]() {
                    reusable.get();
                    pread_all(
                        context->disk_fd,
                        static_cast<uint8_t*>(data) + stripe_offset,
                        static_cast<size_t>(stripe_bytes),
                        static_cast<off_t>(file_offset + stripe_offset),
                        "pread(native disk tier stripe)");
                }));
            ++submitted_jobs;
        }
    };
    const auto finish_read = [](PendingRead& read) {
        std::exception_ptr first_error;
        for (auto& stripe : read.stripes) {
            try {
                if (stripe.valid()) stripe.get();
            } catch (...) {
                if (!first_error) first_error = std::current_exception();
            }
        }
        read.stripes.clear();
        if (first_error) std::rethrow_exception(first_error);
    };
    const auto drain_reads = [&]() noexcept {
        for (auto& read : pending) {
            for (auto& stripe : read.stripes) {
                try {
                    if (stripe.valid()) stripe.get();
                } catch (...) {
                }
            }
            read.stripes.clear();
        }
    };

    try {
        const uint64_t seeded = std::min<uint64_t>(
            chunk_count, context->disk_slots.size());
        for (uint64_t chunk_index = 0; chunk_index < seeded; ++chunk_index) {
            submit_read(chunk_index, static_cast<size_t>(chunk_index));
        }
        for (uint64_t chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
            const size_t slot_index = static_cast<size_t>(
                chunk_index % context->disk_slots.size());
            DiskBounceSlot& slot = context->disk_slots[slot_index];
            PendingRead& read = pending[slot_index];
            finish_read(read);
            slot.active = false;
            if (context->disk_crc_enabled) {
                crc = crc32_update(
                    crc, static_cast<const uint8_t*>(slot.data),
                    static_cast<size_t>(read.valid));
            }
            uint64_t logical = read.offset;
            uint64_t source_offset = 0;
            uint64_t remaining = read.valid;
            if (logical < context->disk_digit_bytes) {
                const uint64_t part = std::min(
                    remaining, context->disk_digit_bytes - logical);
                cuda_check(cudaMemcpyAsync(
                               encoded_destination +
                                   context->disk_digit_offset + logical,
                               slot.data, part, cudaMemcpyHostToDevice,
                               context->decode_stream),
                           "cudaMemcpyAsync(disk ZC32 digit chunk)");
                logical += part;
                source_offset += part;
                remaining -= part;
            }
            if (remaining) {
                const uint64_t scale_offset =
                    logical - context->disk_digit_bytes;
                cuda_check(cudaMemcpyAsync(
                               reinterpret_cast<uint8_t*>(scale_destination) +
                                   scale_offset,
                               static_cast<const uint8_t*>(slot.data) +
                                   source_offset,
                               remaining, cudaMemcpyHostToDevice,
                               context->decode_stream),
                           "cudaMemcpyAsync(disk ZC32 scale chunk)");
            }
            cuda_check(cudaEventRecord(slot.copied, context->decode_stream),
                       "cudaEventRecord(native disk bounce copied)");
            slot.active = true;
            const uint64_t next_chunk =
                chunk_index + context->disk_slots.size();
            if (next_chunk < chunk_count) {
                submit_read(next_chunk, slot_index);
            }
        }
    } catch (...) {
        drain_reads();
        throw;
    }
    if (context->disk_crc_enabled && crc != context->disk_crc32) {
        throw StatusError(INT8DFK_STATUS_INTERNAL,
                          "native disk tier CRC32 mismatch");
    }
    ++context->disk_read_calls;
    context->disk_read_bytes += payload_bytes;
    context->disk_read_chunks += chunk_count;
    context->disk_read_jobs += submitted_jobs;
}

constexpr uint64_t kNoLblockDiskOffset = UINT64_MAX;


void drain_lblock_disk_reads(int8dfk_context* context) noexcept {
    if (!context) return;
    for (auto& pending : context->lblock_disk_pending) {
        for (auto& stripe : pending.stripes) {
            try {
                if (stripe.valid()) stripe.get();
            } catch (...) {
            }
        }
        pending.stripes.clear();
        pending.block = -1;
        pending.exact_bytes = 0;
        pending.ready = false;
        pending.setup_prefetch = false;
    }
}

void release_lblock_disk_write_tail_slots(int8dfk_context* context) noexcept {
    if (!context) return;
    for (auto& slot : context->lblock_disk_write_tail_slots) {
        if (slot.active && slot.copied) (void)cudaEventSynchronize(slot.copied);
        if (slot.copied) (void)cudaEventDestroy(slot.copied);
        if (slot.data) {
            (void)cudaHostUnregister(slot.data);
            std::free(slot.data);
        }
        slot = {};
    }
    context->lblock_disk_write_tail_slots.clear();
}

void wait_lblock_disk_writes(
        std::vector<std::vector<std::future<void>>>* pending) {
    std::exception_ptr first_error;
    for (auto& slot : *pending) {
        try {
            wait_disk_stripes(&slot);
        } catch (...) {
            if (!first_error) first_error = std::current_exception();
        }
    }
    pending->clear();
    if (first_error) std::rethrow_exception(first_error);
}

bool lblock_frame_is_finalizing(const int8dfk_context* context,
                                int64_t block) {
    if (!context) return false;
    return std::find(context->lblock_disk_finalize_blocks.begin(),
                     context->lblock_disk_finalize_blocks.end(), block) !=
        context->lblock_disk_finalize_blocks.end();
}

// Reap the setup-side write/fsync future.  A non-blocking call lets early SCF
// blocks release the old writer bounce as soon as the tail naturally finishes;
// the final disk block uses the blocking form and therefore cannot observe a
// partial frame.  The first error is sticky so a retry never proceeds with a
// context whose persistent store failed to finish.
bool reap_lblock_disk_finalization(int8dfk_context* context, bool blocking,
                                   bool count_consumer_wait) {
    if (!context) return true;
    if (context->lblock_disk_finalize.valid()) {
        const bool ready = context->lblock_disk_finalize.wait_for(
            std::chrono::seconds(0)) == std::future_status::ready;
        if (!ready && !blocking) return false;
        const auto wait_begin = std::chrono::steady_clock::now();
        try {
            context->lblock_disk_finalize.get();
        } catch (...) {
            if (!context->lblock_disk_finalize_error) {
                context->lblock_disk_finalize_error =
                    std::current_exception();
            }
        }
        if (!ready && count_consumer_wait) {
            context->disk_write_finalize_consumer_wait_ns +=
                static_cast<uint64_t>(std::chrono::duration_cast<
                    std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - wait_begin).count());
        }
        release_lblock_disk_write_tail_slots(context);
        context->lblock_disk_finalize_blocks.clear();
    }
    if (context->lblock_disk_finalize_error) {
        std::rethrow_exception(context->lblock_disk_finalize_error);
    }
    return true;
}

void discard_lblock_disk_storage(int8dfk_context* context) noexcept {
    if (!context) return;

    try {
        (void)reap_lblock_disk_finalization(
            context, /*blocking=*/true, /*count_consumer_wait=*/false);
    } catch (...) {
    }
    try {
        wait_lblock_disk_writes(&context->lblock_disk_write_pending);
    } catch (...) {
    }
    drain_lblock_disk_reads(context);
    context->lblock_disk_pending.clear();
    context->disk_io_pool.reset();
    release_lblock_disk_write_tail_slots(context);
    for (auto& slot : context->disk_slots) {
        if (slot.active && slot.copied) (void)cudaEventSynchronize(slot.copied);
        if (slot.copied) (void)cudaEventDestroy(slot.copied);
        if (slot.data) {
            (void)cudaHostUnregister(slot.data);
            std::free(slot.data);
        }
    }
    context->disk_slots.clear();
    if (!context->lblock_disk_fds.empty()) {
        for (int fd : context->lblock_disk_fds) {
            if (fd >= 0) (void)::close(fd);
        }
    } else if (context->disk_fd >= 0) {
        (void)::close(context->disk_fd);
    }
    if (!context->disk_unlinked) {
        if (!context->lblock_disk_paths.empty()) {
            for (const auto& path : context->lblock_disk_paths) {
                if (!path.empty()) (void)::unlink(path.c_str());
            }
        } else if (!context->disk_path.empty()) {
            (void)::unlink(context->disk_path.c_str());
        }
    }
    context->disk_fd = -1;
    context->disk_path.clear();
    context->lblock_disk_fds.clear();
    context->lblock_disk_paths.clear();
    context->lblock_disk_shards.clear();
    context->lblock_disk_write_slots.clear();
    context->lblock_disk_write_slot_masks.clear();
    context->lblock_disk_write_slot_owners.clear();
    context->lblock_disk_next_write_slot = 0;
    context->lblock_disk_file_bytes_by_shard.clear();
    context->lblock_disk_preallocated_bytes_by_shard.clear();
    context->disk_unlinked = false;
    context->disk_odirect = false;
    context->disk_crc_enabled = false;
    context->disk_crc32 = 0;
    context->disk_payload_bytes = 0;
    context->disk_file_bytes = 0;
    context->disk_chunk_bytes = 0;
    context->disk_writer_pool_slots = 0;
    context->disk_writer_pool_bytes = 0;
    context->disk_digit_bytes = 0;
    context->disk_digit_offset = 0;
    context->disk_scale_bytes = 0;
    context->disk_io_threads = 0;
    context->disk_stripe_bytes = 0;
    context->disk_write_stripe_bytes = 0;
    context->disk_write_overlap = false;
    context->lblock_disk_write_block = -1;
    context->lblock_disk_finalize_block = -1;
    context->lblock_disk_finalize_blocks.clear();
    context->lblock_disk_setup_scf_pipeline = false;
    context->lblock_disk_finalize_error = nullptr;
    context->lblock_disk_preallocation_enabled = true;
    context->lblock_disk_preallocation_used = false;
    context->lblock_disk_preallocated_bytes = 0;
    context->lblock_disk_tail_write_ns.store(0, std::memory_order_relaxed);
    context->lblock_disk_tail_fsync_ns.store(0, std::memory_order_relaxed);
    context->lblock_disk_finalize_done.store(false,
                                             std::memory_order_relaxed);
    context->disk_read_wait_ns = 0;
    context->disk_read_wait_max_ns = 0;
    context->disk_read_wait_calls = 0;
    context->disk_io.read_service_ns.store(0, std::memory_order_relaxed);
    context->disk_io.read_service_bytes.store(0,
                                               std::memory_order_relaxed);
    context->disk_io.write_service_ns.store(0, std::memory_order_relaxed);
    context->disk_io.write_service_bytes.store(0,
                                                std::memory_order_relaxed);
}

// Roll back the L-block payload only while a native build is still before its
// final commit.  Pair-group assembly publishes directly into the context so
// later G1/direct-scale work can consume it; that is intentionally earlier
// than commit_dense_build.  Consequently an exception in that intervening
// work must not leave a half-built payload for a direct retry to overwrite.
// This is noexcept because it runs while preserving the original failure.
void rollback_uncommitted_lblock_storage(int8dfk_context* context) noexcept {
    if (!context) return;
    (void)cudaStreamSynchronize(context->compute_stream);
    (void)cudaStreamSynchronize(context->copy_stream);
    for (auto& segments : context->lblock_host) {
        for (auto& segment : segments) {
            if (segment.pointer) (void)pinned_host_free(segment.pointer);
            segment.pointer = nullptr;
        }
        segments.clear();
    }
    for (auto*& payload : context->lblock_device) {
        if (payload) (void)cudaFree(payload);
        payload = nullptr;
    }
    for (auto* slot : context->lblock_ring_raw) if (slot) (void)cudaFree(slot);
    for (auto* slot : context->lblock_ring_comp) if (slot) (void)cudaFree(slot);
    for (auto stream : context->lblock_ring_decode) {
        if (stream) (void)cudaStreamDestroy(stream);
    }
    for (auto event : context->lblock_ring_ready) {
        if (event) (void)cudaEventDestroy(event);
    }
    for (auto event : context->lblock_ring_done) {
        if (event) (void)cudaEventDestroy(event);
    }
    for (auto event : context->lblock_ring_copied) {
        if (event) (void)cudaEventDestroy(event);
    }
    // This owns/reaps the asynchronous finalizer before closing its fds or
    // releasing registered bounces, unlike a hand-written partial cleanup.
    discard_lblock_disk_storage(context);
    context->lblock_host.clear();
    context->lblock_device.clear();
    context->lblock_bytes.clear();
    context->lblock_raw_spans.clear();
    context->lblock_raw_bytes.clear();
    context->lblock_disk_offsets.clear();
    context->lblock_disk_io_bytes.clear();
    context->lblock_disk_crc32.clear();
    context->lblock_frame_read_receipts.clear();
    context->lblock_disk_write_slots.clear();
    context->lblock_disk_write_slot_masks.clear();
    context->lblock_disk_write_slot_owners.clear();
    context->lblock_disk_next_write_slot = 0;
    context->lblock_ring_raw.clear();
    context->lblock_ring_comp.clear();
    context->lblock_ring_decode.clear();
    context->lblock_ring_ready.clear();
    context->lblock_ring_done.clear();
    context->lblock_ring_copied.clear();
    context->lblock_host_bytes = 0;
    context->lblock_disk_bytes = 0;
    context->lblock_raw_block_bytes = 0;
    context->lblock_max_encoded_bytes = 0;
    context->lblock_span = 0;
    context->lblock_count = 0;
    context->lblock_pair_count = 0;
    context->lblock_naux = 0;
    context->lblock_resident = false;
    context->lblock_nbuf = 0;
    context->lblock_nbuf_requested = 0;
    context->lblock_nbuf_base = 0;
    context->lblock_nbuf_auto_stop = "not_requested";
    context->lblock_issue = 0;
    context->lblock_use = 0;
    context->lblock_ring_bytes = 0;
}

// Pair-group provisional pieces use a separate, short-lived spill file.  The
// final L-block disk tier has per-block metadata and a read ring; provisional
// pieces only need an aligned append/read record while the global scale is
// being materialised.  Keeping this file separate means a stream build that
// spills only provisional pieces still reports host-pinned final storage.
constexpr uint64_t kNoPgroupDiskOffset = UINT64_MAX;

void discard_pgroup_piece_disk(int8dfk_context* context) noexcept {
    if (!context) return;


    context->pgroup_disk_io_pool.reset();
    context->pgroup_disk_stripe_bytes = 0;
    context->pgroup_disk_io_threads = 0;
    context->pgroup_disk_punch = false;
    if (context->pgroup_disk_slot.data) {
        (void)cudaHostUnregister(context->pgroup_disk_slot.data);
        std::free(context->pgroup_disk_slot.data);
    }
    context->pgroup_disk_slot = {};
    if (context->pgroup_disk_fd >= 0) (void)::close(context->pgroup_disk_fd);
    if (!context->pgroup_disk_unlinked && !context->pgroup_disk_path.empty()) {
        (void)::unlink(context->pgroup_disk_path.c_str());
    }
    context->pgroup_disk_fd = -1;
    context->pgroup_disk_path.clear();
    context->pgroup_disk_unlinked = false;
    context->pgroup_disk_odirect = false;
    context->pgroup_disk_file_bytes = 0;
}

// Phase-1 pair-group pieces publish incrementally into the context, before
// they can be assembled into final L-block storage.  This rollback is safe to
// call after any partial phase-1 failure and after assembly's own cleanup: all
// owners are nulled/disarmed on transfer, so retry never overwrites stale
// host/device pieces or a provisional spill file.
void rollback_provisional_pgroup_storage(int8dfk_context* context) noexcept {
    if (!context) return;
    (void)cudaStreamSynchronize(context->compute_stream);
    (void)cudaStreamSynchronize(context->copy_stream);
    for (auto*& piece : context->pgroup_piece_host) {
        if (!piece) continue;
        if (context->pgroup_piece_pinned) (void)pinned_host_free(piece);
        else std::free(piece);
        piece = nullptr;
    }
    for (auto*& piece : context->pgroup_piece_device) {
        if (piece) (void)cudaFree(piece);
        piece = nullptr;
    }
    discard_pgroup_piece_disk(context);
    context->pgroup_piece_host.clear();
    context->pgroup_piece_device.clear();
    context->pgroup_piece_bytes.clear();
    context->pgroup_piece_disk_offsets.clear();
    context->pgroup_piece_disk_io_bytes.clear();
    context->pgroup_pair_begin.clear();
    context->pgroup_count = 0;
    context->pgroup_max_pairs = 0;
    context->pgroup_span = 0;
    context->pgroup_blocks = 0;
    context->pgroup_piece_total_bytes = 0;
    context->pgroup_piece_host_bytes = 0;
    context->pgroup_piece_device_bytes = 0;
    context->pgroup_piece_disk_bytes = 0;
    context->pgroup_piece_device_high_water = 0;
    context->pgroup_piece_device_budget = 0;
    context->pgroup_piece_host_budget = 0;
    context->pgroup_disk_write_bytes = 0;
    context->pgroup_disk_read_bytes = 0;
    context->pgroup_disk_punched_bytes = 0;
    context->pgroup_async_host_jobs = 0;
    context->pgroup_async_disk_jobs = 0;
    context->pgroup_async_slot_wait_ns = 0;
    context->pgroup_piece_policy = "legacy-host";
    context->pgroup_piece_pinned = true;
}

uint64_t pgroup_config_gb(int8dfk_context* context, const char* name,
                          bool* automatic) {
    const auto it = context->config_find(name);
    if (it == context->config.end()) {
        invalid(std::string("native config is missing ") + name);
    }
    const std::string& value = it->second.value;
    if (automatic) *automatic = value.empty() || value == "auto";
    if (value.empty() || value == "auto") return 0;
    char* end = nullptr;
    errno = 0;
    const double gb = std::strtod(value.c_str(), &end);
    if (errno || end == value.c_str() || *end != '\0' ||
            !std::isfinite(gb) || gb < 0.0 ||
            gb > static_cast<double>(UINT64_MAX) / 1.0e9) {
        invalid(std::string(name) + " must be auto or a non-negative finite GB value");
    }
    return static_cast<uint64_t>(gb * 1.0e9);
}

uint64_t pgroup_read_u64_file(const char* path, bool* present) {
    if (present) *present = false;
    std::FILE* file = std::fopen(path, "r");
    if (!file) return 0;
    char buffer[128] = {};
    const bool read = std::fgets(buffer, sizeof(buffer), file) != nullptr;
    std::fclose(file);
    if (!read) return 0;
    if (std::strncmp(buffer, "max", 3) == 0) return 0;
    char* end = nullptr;
    errno = 0;
    const unsigned long long value = std::strtoull(buffer, &end, 10);
    if (errno || end == buffer) return 0;
    if (present) *present = true;
    return static_cast<uint64_t>(value);
}

uint64_t pgroup_auto_host_room(int8dfk_context* context,
                               uint64_t final_host_reserve) {
    const auto guard = context->config_find("INT8_HOSTMEM_GUARD");
    const auto reserve_it = context->config_find("INT8_HOSTMEM_RESERVE_GB");
    if (guard == context->config.end() || reserve_it == context->config.end() ||
            guard->second.value != "1") {
        return UINT64_MAX;
    }
    char* end = nullptr;
    errno = 0;
    const double reserve_gb = std::strtod(
        reserve_it->second.value.c_str(), &end);
    if (errno || end == reserve_it->second.value.c_str() || *end != '\0' ||
            !std::isfinite(reserve_gb) || reserve_gb < 0.0 ||
            reserve_gb > static_cast<double>(UINT64_MAX) / 1.0e9) {
        invalid("INT8_HOSTMEM_RESERVE_GB must be a non-negative finite GB value");
    }
    bool max_present = false;
    bool current_present = false;
    const uint64_t maximum = pgroup_read_u64_file(
        "/sys/fs/cgroup/memory.max", &max_present);
    const uint64_t current = pgroup_read_u64_file(
        "/sys/fs/cgroup/memory.current", &current_present);
    if (!max_present || !current_present) return UINT64_MAX;
    const uint64_t reserve = static_cast<uint64_t>(reserve_gb * 1.0e9);
    const uint64_t protected_bytes = checked_add(
        reserve, final_host_reserve, "pair-group host spill reserve");
    if (current >= maximum || maximum - current <= protected_bytes) return 0;
    return maximum - current - protected_bytes;
}

void initialize_pgroup_piece_disk(int8dfk_context* context,
                                  uint64_t maximum_encoded_bytes) {
    constexpr uint64_t kDirectAlignment = 4096;
    if (!context || context->pgroup_disk_fd >= 0) return;
    const auto config_value = [&](const char* name) -> const std::string& {
        const auto it = context->config_find(name);
        if (it == context->config.end()) {
            invalid(std::string("native config is missing ") + name);
        }
        return it->second.value;
    };
    const bool odirect = config_value("INT8_TRIL_DISK_ODIRECT") == "1";
    const bool keep = config_value("INT8_TRIL_DISK_KEEP") == "1";
    std::string directory = config_value("INT8_TRIL_DISK_DIR");
    while (directory.size() > 1 && directory.back() == '/') directory.pop_back();
    if (directory.empty()) invalid("INT8_TRIL_DISK_DIR must not be empty");
    const uint64_t bounce_bytes = align_up_bytes(
        maximum_encoded_bytes, kDirectAlignment,
        "pair-group disk bounce bytes");
    if (!bounce_bytes || bounce_bytes > SIZE_MAX) {
        invalid("pair-group disk bounce exceeds host address space");
    }
    // Validate all worker geometry before acquiring/publishing any temporary
    // disk resource.  Pool construction itself can throw (thread/vector
    // allocation), so it remains a local owner until the final transfer.
    const int threads = config_positive_int(context, "INT8_TRIL_DISK_THREADS");
    const uint64_t stripe_bytes = native_disk_stripe_bytes(context);
    if (stripe_bytes % kDirectAlignment != 0) {
        invalid("native disk stripe size must be 4096-byte aligned");
    }
    int flags = O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC;
#ifdef O_DIRECT
    if (odirect) flags |= O_DIRECT;
#else
    if (odirect) unsupported("O_DIRECT is unavailable on this Linux build");
#endif
    int fd = -1;
    std::string path;
    std::unique_ptr<DiskIoPool> io_pool;
    for (int attempt = 0; attempt < 32 && fd < 0; ++attempt) {
        const uint64_t sequence = g_disk_file_sequence.fetch_add(
            1, std::memory_order_relaxed);
        path = directory + "/int8dfk-pgroup-" + std::to_string(::getpid()) +
            "-" + std::to_string(sequence) + ".zc32";
        fd = ::open(path.c_str(), flags, S_IRUSR | S_IWUSR);
        if (fd < 0 && errno != EEXIST) disk_failure("open(pair-group disk tier)");
    }
    if (fd < 0) disk_failure("open(pair-group disk tier unique path)");
    void* allocation = nullptr;
    bool registered = false;
    try {
        if (!keep && ::unlink(path.c_str()) != 0) {
            disk_failure("unlink(pair-group disk tier)");
        }
        const int status = ::posix_memalign(
            &allocation, kDirectAlignment, static_cast<size_t>(bounce_bytes));
        if (status != 0 || !allocation) {
            errno = status ? status : ENOMEM;
            disk_failure("posix_memalign(pair-group disk bounce)");
        }
        cuda_check(cudaHostRegister(allocation, bounce_bytes,
                                    cudaHostRegisterPortable),
                   "cudaHostRegister(pair-group disk bounce)");
        registered = true;
        // Keep the registered bounce, fd, path, and worker pool local until
        // this succeeds.  In particular, a pool-start failure after host
        // registration must not leave dangling context-owned pointers for an
        // outer rollback to free again.
        io_pool = std::make_unique<DiskIoPool>(threads);

        // No-throw ownership transfer.  `swap` avoids a path allocation after
        // fd publication; unique_ptr/vector/scalar moves below are noexcept.
        context->pgroup_disk_path.swap(path);
        context->pgroup_disk_fd = fd;
        context->pgroup_disk_unlinked = !keep;
        context->pgroup_disk_odirect = odirect;
        context->pgroup_disk_slot.data = allocation;
        context->pgroup_disk_slot.bytes = bounce_bytes;
        context->pgroup_disk_file_bytes = 0;


        context->pgroup_disk_io_pool = std::move(io_pool);
        context->pgroup_disk_io_threads = threads;
        context->pgroup_disk_stripe_bytes = stripe_bytes;
        context->pgroup_disk_punch = !keep;
        context->pgroup_disk_punched_bytes = 0;
        fd = -1;
        allocation = nullptr;
        registered = false;
    } catch (...) {
        if (registered && allocation) (void)cudaHostUnregister(allocation);
        if (allocation) std::free(allocation);
        if (fd >= 0) (void)::close(fd);
        if (!path.empty()) (void)::unlink(path.c_str());
        throw;
    }
}

void write_pgroup_piece_disk(int8dfk_context* context, size_t index,
                             const uint8_t* encoded, uint64_t exact_bytes,
                             cudaStream_t transfer_stream = nullptr) {
    constexpr uint64_t kDirectAlignment = 4096;
    if (!context || context->pgroup_disk_fd < 0 ||
            !context->pgroup_disk_slot.data ||
            exact_bytes > context->pgroup_disk_slot.bytes) {
        invalid_state("pair-group disk writer is not initialized");
    }
    const uint64_t io_bytes = align_up_bytes(
        exact_bytes, kDirectAlignment, "pair-group disk frame bytes");
    if (io_bytes > context->pgroup_disk_slot.bytes) {
        invalid_state("pair-group disk frame exceeds bounce buffer");
    }
    auto* data = static_cast<uint8_t*>(context->pgroup_disk_slot.data);
    if (io_bytes > exact_bytes) {
        std::memset(data + exact_bytes, 0,
                    static_cast<size_t>(io_bytes - exact_bytes));
    }
    if (!transfer_stream) transfer_stream = context->compute_stream;
    cuda_check(cudaMemcpyAsync(data, encoded, exact_bytes,
                               cudaMemcpyDeviceToHost,
                               transfer_stream),
               "cudaMemcpyAsync(pair-group disk piece)");
    cuda_check(cudaStreamSynchronize(transfer_stream),
               "cudaStreamSynchronize(pair-group disk piece)");
    const uint64_t offset = context->pgroup_disk_file_bytes;
    uint64_t units = 0;
    const uint64_t stripe_count = disk_stripe_plan(
        io_bytes, context->pgroup_disk_stripe_bytes,
        context->pgroup_disk_io_threads, &units);
    (void)run_disk_stripes(
        context->pgroup_disk_io_pool.get(), context->pgroup_disk_fd, data,
        io_bytes, offset, stripe_count, units, /*write=*/true,
        "pwrite(pair-group disk piece)", &context->disk_io);
    context->pgroup_piece_disk_offsets[index] = offset;
    context->pgroup_piece_disk_io_bytes[index] = io_bytes;
    context->pgroup_disk_file_bytes = checked_add(
        context->pgroup_disk_file_bytes, io_bytes,
        "pair-group disk file bytes");
    context->pgroup_disk_write_bytes = checked_add(
        context->pgroup_disk_write_bytes, exact_bytes,
        "pair-group disk payload bytes");
}

void read_pgroup_piece_disk(int8dfk_context* context, size_t index,
                            uint64_t exact_bytes) {
    if (!context || context->pgroup_disk_fd < 0 ||
            !context->pgroup_disk_slot.data ||
            index >= context->pgroup_piece_disk_offsets.size()) {
        invalid_state("pair-group disk reader is not initialized");
    }
    const uint64_t offset = context->pgroup_piece_disk_offsets[index];
    const uint64_t io_bytes = context->pgroup_piece_disk_io_bytes[index];
    if (offset == kNoPgroupDiskOffset || !io_bytes ||
            io_bytes > context->pgroup_disk_slot.bytes ||
            exact_bytes > io_bytes) {
        invalid_state("pair-group disk piece metadata is invalid");
    }
    uint64_t units = 0;
    const uint64_t stripe_count = disk_stripe_plan(
        io_bytes, context->pgroup_disk_stripe_bytes,
        context->pgroup_disk_io_threads, &units);
    (void)run_disk_stripes(
        context->pgroup_disk_io_pool.get(), context->pgroup_disk_fd,
        context->pgroup_disk_slot.data, io_bytes, offset, stripe_count, units,
        /*write=*/false, "pread(pair-group disk piece)", &context->disk_io);
    context->pgroup_disk_read_bytes = checked_add(
        context->pgroup_disk_read_bytes, exact_bytes,
        "pair-group disk read bytes");


    if (context->pgroup_disk_punch) {
#if defined(FALLOC_FL_PUNCH_HOLE) && defined(FALLOC_FL_KEEP_SIZE)
        if (::fallocate(context->pgroup_disk_fd,
                        FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                        static_cast<off_t>(offset),
                        static_cast<off_t>(io_bytes)) != 0) {

            context->pgroup_disk_punch = false;
        } else {
            context->pgroup_disk_punched_bytes += io_bytes;

            context->pgroup_piece_disk_offsets[index] = kNoPgroupDiskOffset;
        }
#else
        context->pgroup_disk_punch = false;
#endif
    }
}

void initialize_lblock_disk_storage(int8dfk_context* context,
                                    uint64_t maximum_encoded_bytes) {
    constexpr uint64_t kDirectAlignment = 4096;
    (void)maximum_encoded_bytes;  // writer memory is stripe-bounded, not frame-bounded
    if (!context || context->disk_fd >= 0 || !context->disk_slots.empty() ||
            !context->lblock_disk_fds.empty()) {
        invalid_state("native L-block disk storage is already initialized");
    }
    const uint64_t bounce_bytes = align_up_bytes(
        native_disk_write_stripe_bytes(context), kDirectAlignment,
        "L-block disk writer stripe bounce bytes");
    if (!bounce_bytes || bounce_bytes > SIZE_MAX) {
        invalid("native L-block disk bounce exceeds host address space");
    }
    const auto config_value = [&](const char* name) -> const std::string& {
        const auto it = context->config_find(name);
        if (it == context->config.end()) {
            invalid(std::string("native config is missing ") + name);
        }
        return it->second.value;
    };
    const bool odirect = config_value("INT8_TRIL_DISK_ODIRECT") == "1";
    const bool keep = config_value("INT8_TRIL_DISK_KEEP") == "1";
    const bool crc_enabled = config_value("INT8_TRIL_DISK_CRC") == "1";
    const int requested_shards = config_positive_int(
        context, "INT8_NATIVE_DISK_SHARDS");
    if (requested_shards > 8) {
        invalid("INT8_NATIVE_DISK_SHARDS must be between 1 and 8");
    }
    // A retained file is a public, inspectable single-path artifact.  Keep
    // that contract; sharding is an optimization for the default open+unlink
    // scratch store only.
    const int shard_count = keep ? 1 : requested_shards;
    const int pool_depth = config_positive_int(
        context, "INT8_NATIVE_DISK_WRITE_POOL_NBUF");
    if (pool_depth > 8) {
        invalid("INT8_NATIVE_DISK_WRITE_POOL_NBUF must be between 1 and 8");
    }
    std::string directory = config_value("INT8_TRIL_DISK_DIR");
    while (directory.size() > 1 && directory.back() == '/') directory.pop_back();
    if (directory.empty()) invalid("INT8_TRIL_DISK_DIR must not be empty");

    std::vector<int> fds;
    std::vector<std::string> paths;
    std::vector<DiskBounceSlot> slots;
    std::unique_ptr<DiskIoPool> io_pool;
    int flags = O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC;
#ifdef O_DIRECT
    if (odirect) flags |= O_DIRECT;
#else
    if (odirect) unsupported("O_DIRECT is unavailable on this Linux build");
#endif
    try {
        fds.reserve(static_cast<size_t>(shard_count));
        paths.reserve(static_cast<size_t>(shard_count));
        slots.reserve(static_cast<size_t>(pool_depth));
        for (int shard = 0; shard < shard_count; ++shard) {
            int fd = -1;
            std::string path;
            for (int attempt = 0; attempt < 32 && fd < 0; ++attempt) {
                const uint64_t sequence = g_disk_file_sequence.fetch_add(
                    1, std::memory_order_relaxed);
                path = directory + "/int8dfk-lblock-" +
                    std::to_string(::getpid()) + "-" +
                    std::to_string(sequence) + ".zc32";
                fd = ::open(path.c_str(), flags, S_IRUSR | S_IWUSR);
                if (fd < 0 && errno != EEXIST) {
                    disk_failure("open(native L-block disk tier)");
                }
            }
            if (fd < 0) {
                disk_failure("open(native L-block disk tier unique path)");
            }
            fds.push_back(fd);
            paths.push_back(std::move(path));
            if (!keep && ::unlink(paths.back().c_str()) != 0) {
                disk_failure("unlink(native L-block disk tier)");
            }

        }
        // Writer bounces are intentionally not tied to files.  A shard is an
        // offset namespace; a pool slot is a bounded D2H/pwrite ownership
        // token.  This prevents shard_count × maximum_frame pinned RSS.
        for (int pool_slot = 0; pool_slot < pool_depth; ++pool_slot) {
            DiskBounceSlot slot;
            void* allocation = nullptr;
            const int allocation_status = ::posix_memalign(
                &allocation, kDirectAlignment,
                static_cast<size_t>(bounce_bytes));
            if (allocation_status != 0 || !allocation) {
                errno = allocation_status ? allocation_status : ENOMEM;
                disk_failure("posix_memalign(native L-block disk bounce)");
            }
            slot.data = allocation;
            slot.bytes = bounce_bytes;
            bool registered = false;
            try {
                cuda_check(cudaHostRegister(slot.data, slot.bytes,
                                            cudaHostRegisterPortable),
                           "cudaHostRegister(native L-block disk bounce)");
                registered = true;
                cuda_check(cudaEventCreateWithFlags(&slot.copied,
                                                    cudaEventDisableTiming),
                           "cudaEventCreate(native L-block disk bounce)");
            } catch (...) {
                if (slot.copied) (void)cudaEventDestroy(slot.copied);
                if (registered) (void)cudaHostUnregister(slot.data);
                std::free(slot.data);
                throw;
            }
            slots.push_back(slot);
            slot.data = nullptr;
            slot.copied = nullptr;
        }


        const int threads = config_positive_int(
            context, "INT8_TRIL_DISK_THREADS");
        const uint64_t stripe_bytes = native_disk_stripe_bytes(context);
        const uint64_t write_stripe_bytes =
            native_disk_write_stripe_bytes(context);
        if (stripe_bytes % kDirectAlignment != 0 ||
                write_stripe_bytes % kDirectAlignment != 0) {
            invalid("native disk stripe size must be 4096-byte aligned");
        }
        io_pool = std::make_unique<DiskIoPool>(threads);
        std::vector<std::vector<std::future<void>>> write_pending(
            static_cast<size_t>(pool_depth));
        std::vector<uint64_t> file_bytes(
            static_cast<size_t>(shard_count), 0);
        std::vector<uint64_t> preallocated_bytes(
            static_cast<size_t>(shard_count), 0);
        std::vector<uint32_t> block_shards(
            context->lblock_disk_offsets.size(), UINT32_MAX);
        std::vector<uint32_t> block_slots(
            context->lblock_disk_offsets.size(), UINT32_MAX);
        std::vector<uint64_t> block_slot_masks(
            context->lblock_disk_offsets.size(), 0);
        std::vector<int64_t> slot_owners(
            static_cast<size_t>(pool_depth), -1);
        std::string primary_path = paths.front();

        // Publish only after every allocation/open/pool construction succeeds.
        context->lblock_disk_fds = std::move(fds);
        context->lblock_disk_paths = std::move(paths);
        context->disk_slots = std::move(slots);
        context->disk_fd = context->lblock_disk_fds.front();
        context->disk_path = std::move(primary_path);
        context->disk_unlinked = !keep;
        context->disk_odirect = odirect;
        context->disk_crc_enabled = crc_enabled;
        context->disk_chunk_bytes = bounce_bytes;
        context->lblock_disk_slot_bytes = bounce_bytes;
        context->disk_writer_pool_slots = static_cast<uint64_t>(pool_depth);
        context->disk_writer_pool_bytes = checked_mul(
            static_cast<uint64_t>(pool_depth), bounce_bytes,
            "native L-block disk writer pool bytes");
        context->lblock_disk_max_io_bytes = 0;
        context->disk_io_pool = std::move(io_pool);
        context->disk_io_threads = threads;
        context->disk_stripe_bytes = stripe_bytes;
        context->disk_write_stripe_bytes = write_stripe_bytes;
        context->disk_write_overlap =
            config_value("INT8_TRIL_DISK_WOVERLAP") == "1";
        context->lblock_disk_write_pending = std::move(write_pending);
        context->lblock_disk_file_bytes_by_shard = std::move(file_bytes);
        context->lblock_disk_preallocated_bytes_by_shard =
            std::move(preallocated_bytes);
        context->lblock_disk_shards = std::move(block_shards);
        context->lblock_disk_write_slots = std::move(block_slots);
        context->lblock_disk_write_slot_masks = std::move(block_slot_masks);
        context->lblock_disk_write_slot_owners = std::move(slot_owners);
        context->lblock_disk_next_write_slot = 0;
    } catch (...) {
        io_pool.reset();
        for (auto& slot : slots) {
            if (slot.copied) (void)cudaEventDestroy(slot.copied);
            if (slot.data) {
                (void)cudaHostUnregister(slot.data);
                std::free(slot.data);
            }
        }
        for (int fd : fds) {
            if (fd >= 0) (void)::close(fd);
        }
        for (const auto& path : paths) {
            if (!path.empty()) (void)::unlink(path.c_str());
        }
        context->disk_path.clear();
        throw;
    }
}

void ensure_lblock_disk_preallocated(int8dfk_context* context, int64_t block,
                                     uint64_t io_bytes, size_t shard) {
    if (!context || !context->lblock_disk_preallocation_enabled ||
            block < 0 || !io_bytes ||
            shard >= context->lblock_disk_fds.size() ||
            shard >= context->lblock_disk_file_bytes_by_shard.size() ||
            shard >= context->lblock_disk_preallocated_bytes_by_shard.size() ||
            context->lblock_disk_fds[shard] < 0) {
        return;
    }
    const uint64_t file_bytes =
        context->lblock_disk_file_bytes_by_shard[shard];
    uint64_t& preallocated =
        context->lblock_disk_preallocated_bytes_by_shard[shard];
    const uint64_t required = checked_add(
        file_bytes, io_bytes,
        "L-block required preallocation bytes");
    if (required <= preallocated) return;

    // L blocks have the same raw shape and very similar ZC32 density.  The
    // current frame therefore gives a close whole-suffix estimate while still
    // keeping small tests small and mixed host/disk tiers proportional to just
    // their disk suffix.  A later larger frame simply extends the estimate.
    const uint64_t count = static_cast<uint64_t>(
        context->lblock_disk_offsets.size());
    const uint64_t current = static_cast<uint64_t>(block);
    const uint64_t shard_count = static_cast<uint64_t>(
        context->lblock_disk_fds.size());
    const uint64_t remaining = current < count
        ? 1 + (count - 1 - current) / shard_count : 1;
    const uint64_t estimated = checked_add(
        file_bytes,
        checked_mul(io_bytes, remaining,
                    "L-block estimated preallocation tail"),
        "L-block estimated preallocation bytes");
    uint64_t target = std::max(required, estimated);
    if (target > static_cast<uint64_t>(
            std::numeric_limits<off_t>::max())) {
        invalid("native L-block preallocation exceeds off_t range");
    }
    const auto allocate_to = [&](uint64_t end) {
        const auto begin = std::chrono::steady_clock::now();
        int result = 0;
        do {
            result = ::posix_fallocate(
                context->lblock_disk_fds[shard],
                static_cast<off_t>(preallocated),
                static_cast<off_t>(end - preallocated));
            ++context->disk_preallocate_calls;
        } while (result == EINTR);
        context->disk_preallocate_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - begin).count());
        return result;
    };

    int result = allocate_to(target);
    if (result == ENOSPC && target > required) {
        // The estimate is only a performance window.  Never reject an input
        // whose exact next frame still fits merely because the ahead window
        // does not.
        target = required;
        result = allocate_to(target);
    }
    if (result == 0) {
        context->lblock_disk_preallocation_used = true;
        context->lblock_disk_preallocated_bytes = checked_add(
            context->lblock_disk_preallocated_bytes, target - preallocated,
            "L-block aggregate preallocated bytes");
        preallocated = target;
        return;
    }
    if (result == EOPNOTSUPP || result == ENOSYS || result == EINVAL) {
        context->lblock_disk_preallocation_enabled = false;
        ++context->disk_preallocate_fallbacks;
        return;
    }
    errno = result;
    disk_failure("posix_fallocate(native L-block disk tier)");
}

void write_lblock_disk_frame(int8dfk_context* context, int64_t block,
                             const uint8_t* encoded, uint64_t exact_bytes,
                             cudaStream_t transfer_stream) {
    constexpr uint64_t kDirectAlignment = 4096;
    if (!context || context->disk_fd < 0 || context->disk_slots.empty() ||
            context->lblock_disk_fds.empty() ||
            context->lblock_disk_write_pending.size() != context->disk_slots.size() ||
            context->lblock_disk_write_slot_owners.size() !=
                context->disk_slots.size() ||
            block < 0 || static_cast<size_t>(block) >=
                context->lblock_disk_offsets.size() ||
            static_cast<size_t>(block) >=
                context->lblock_disk_write_slot_masks.size()) {
        invalid_state("native L-block disk writer is not initialized");
    }
    const uint64_t io_bytes = align_up_bytes(
        exact_bytes, kDirectAlignment, "L-block disk frame bytes");
    const size_t shard = static_cast<size_t>(block) %
        context->lblock_disk_fds.size();
    if (!exact_bytes) {
        invalid_state("native L-block disk writer has no stripe bounce");
    }
    // Start the potentially blocking extent reservation before the first D2H;
    // it is joined before the first pwrite and never accumulates unbounded
    // futures (one local plan per active writer invocation).
    auto preallocate = std::async(std::launch::async, [=]() {
        ensure_lblock_disk_preallocated(context, block, io_bytes, shard);
    });
    const auto d2h_begin = std::chrono::steady_clock::now();
    if (!transfer_stream) transfer_stream = context->compute_stream;
    const uint64_t offset =
        context->lblock_disk_file_bytes_by_shard[shard];
    uint64_t submitted = 0;
    uint32_t crc = 0;
    uint64_t slot_mask = 0;
    uint32_t primary_slot = UINT32_MAX;
    for (uint64_t cursor = 0; cursor < io_bytes;) {
        // Rotate the bounded pool across a frame's stripes.  A D2H is still
        // ordered on its CUDA stream, but pwrite for slot N now runs while
        // slot N+1 receives the next D2H.  Do not reuse a bounce until every
        // submitted stripe that references it has completed.
        const size_t slot_index = context->lblock_disk_next_write_slot;
        context->lblock_disk_next_write_slot =
            (slot_index + 1) % context->disk_slots.size();
        DiskBounceSlot& slot = context->disk_slots[slot_index];
        auto& pending_writes = context->lblock_disk_write_pending[slot_index];
        if (!slot.bytes) {
            invalid_state("native L-block disk writer has no stripe bounce");
        }
        const auto slot_wait_begin = std::chrono::steady_clock::now();
        wait_disk_stripes(&pending_writes);
        context->disk_write_slot_wait_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - slot_wait_begin).count());
        context->lblock_disk_write_slot_owners[slot_index] = -1;
        const uint64_t io_take = std::min<uint64_t>(slot.bytes, io_bytes - cursor);
        const uint64_t exact_take = cursor < exact_bytes
            ? std::min<uint64_t>(io_take, exact_bytes - cursor) : 0;
        cuda_check(cudaMemcpyAsync(slot.data, encoded + cursor, exact_take,
                                   cudaMemcpyDeviceToHost, transfer_stream),
                   "cudaMemcpyAsync(L-block ZC32 disk stripe)");
        cuda_check(cudaStreamSynchronize(transfer_stream),
                   "cudaStreamSynchronize(L-block ZC32 disk stripe)");
        if (io_take > exact_take) {
            std::memset(static_cast<uint8_t*>(slot.data) + exact_take, 0,
                        static_cast<size_t>(io_take - exact_take));
        }
        if (cursor == 0) preallocate.get();
        uint64_t units = 0;
        const uint64_t stripe_count = disk_stripe_plan(
            io_take, context->disk_write_stripe_bytes,
            context->disk_io_threads, &units);
        if (context->disk_write_overlap && context->disk_io_pool) {
            submitted += submit_disk_stripes(
                context->disk_io_pool.get(), context->lblock_disk_fds[shard],
                slot.data, offset + cursor, stripe_count, units, /*write=*/true,
                "pwrite(native L-block disk stripe)", &pending_writes,
                &context->disk_io);
            // The slot is an ownership token until the next rotation reaches
            // it.  Record every participating slot so finalization and the
            // first-SCF prefetch can distinguish a completed prefix from the
            // true asynchronous tail.
            slot_mask |= UINT64_C(1) << slot_index;
            context->lblock_disk_write_slot_owners[slot_index] = block;
            if (primary_slot == UINT32_MAX) {
                primary_slot = static_cast<uint32_t>(slot_index);
            }
        } else {
            submitted += run_disk_stripes(
                context->disk_io_pool.get(), context->lblock_disk_fds[shard],
                slot.data, io_take, offset + cursor, stripe_count, units,
                /*write=*/true, "pwrite(native L-block disk stripe)",
                &context->disk_io);
        }
        if (context->disk_crc_enabled && exact_take) {
            crc = crc32_update(crc, static_cast<const uint8_t*>(slot.data),
                               static_cast<size_t>(exact_take));
        }
        cursor += io_take;
    }
    context->disk_write_d2h_ns += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - d2h_begin).count());
    context->disk_write_jobs += submitted ? submitted - 1 : 0;
    const size_t index = static_cast<size_t>(block);
    context->lblock_disk_max_io_bytes =
        std::max(context->lblock_disk_max_io_bytes, io_bytes);
    context->lblock_disk_offsets[index] = offset;
    context->lblock_disk_io_bytes[index] = io_bytes;
    context->lblock_disk_shards[index] = static_cast<uint32_t>(shard);
    context->lblock_disk_write_slots[index] = primary_slot;
    context->lblock_disk_write_slot_masks[index] = slot_mask;
    if (context->disk_crc_enabled) {
        context->lblock_disk_crc32[index] = crc;
    }
    context->disk_payload_bytes = checked_add(
        context->disk_payload_bytes, exact_bytes,
        "L-block disk payload bytes");
    context->disk_digit_bytes = checked_add(
        context->disk_digit_bytes, exact_bytes,
        "L-block disk digit bytes");
    context->disk_file_bytes = checked_add(
        context->disk_file_bytes, io_bytes,
        "L-block disk file bytes");
    context->lblock_disk_file_bytes_by_shard[shard] = checked_add(
        context->lblock_disk_file_bytes_by_shard[shard], io_bytes,
        "L-block disk shard file bytes");
    context->disk_write_bytes += exact_bytes;
    ++context->disk_write_chunks;
    ++context->disk_write_jobs;
    context->lblock_disk_write_block = block;
}

bool lblock_frame_is_disk(const int8dfk_context* context, int64_t block);
void submit_lblock_disk_read(int8dfk_context* context, int64_t block,
                             size_t slot_index, bool setup_prefetch = false);

// Replace the large codec-bound setup bounce with an exact-size runtime read
// bounce while the final write still owns the former allocation.  Publishing
// the replacement only after every CUDA resource succeeds makes failure a
// clean request to retain the synchronous boundary.
bool install_lblock_runtime_read_slot(int8dfk_context* context,
                                      uint64_t wanted) {
    if (!context || !wanted || context->disk_slots.empty() ||
            !context->lblock_disk_write_tail_slots.empty()) {
        return false;
    }
    std::vector<DiskBounceSlot> runtime_slots;
    try {
        runtime_slots.reserve(1);
    } catch (...) {
        return false;
    }
    DiskBounceSlot replacement;
    void* allocation = nullptr;
    const int status = ::posix_memalign(
        &allocation, 4096, static_cast<size_t>(wanted));
    if (status != 0 || !allocation) return false;
    replacement.data = allocation;
    replacement.bytes = wanted;
    if (cudaHostRegister(replacement.data, replacement.bytes,
                         cudaHostRegisterPortable) != cudaSuccess) {
        std::free(replacement.data);
        return false;
    }
    if (cudaEventCreateWithFlags(&replacement.copied,
                                 cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaHostUnregister(replacement.data);
        std::free(replacement.data);
        return false;
    }
    runtime_slots.push_back(replacement);
    replacement = {};
    context->lblock_disk_write_tail_slots = std::move(context->disk_slots);
    context->disk_slots = std::move(runtime_slots);
    context->lblock_disk_slot_bytes = wanted;
    context->disk_chunk_bytes = wanted;
    return true;
}

void finalize_lblock_disk_files(const std::vector<int>& fds,
                                const std::vector<uint64_t>& final_bytes,
                                bool trim, bool durable) {
    if (fds.size() != final_bytes.size()) {
        invalid_state("native L-block disk shard metadata is inconsistent");
    }
    for (size_t shard = 0; shard < fds.size(); ++shard) {
        if (trim && ::ftruncate(
                fds[shard], static_cast<off_t>(final_bytes[shard])) != 0) {
            disk_failure("ftruncate(native L-block disk shard final size)");
        }
    }
    if (durable) {
        for (int fd : fds) {
            if (::fsync(fd) != 0) {
                disk_failure("fsync(native L-block disk tier)");
            }
        }
    }
}

void finish_lblock_disk_storage(int8dfk_context* context) {
    if (!context || context->disk_fd < 0 ||
            context->lblock_disk_fds.empty()) return;
    // Setup bounces use the codec upper bound.  Runtime needs only the largest
    // actual frame, so replace the entire writer-shard set with one exact read
    // slot; lblock_ring_prepare grows it to the requested runtime depth later.
    const uint64_t wanted = context->lblock_disk_max_io_bytes;
    // The first SCF consumes block zero first.  A frame may now own several
    // writer bounces, so join only the block-zero-owned subset before
    // publishing the runtime read slot.  A slot whose current owner is later
    // has already completed block zero and must remain in the async tail.
    if (lblock_frame_is_disk(context, 0) &&
            !context->lblock_disk_write_slot_masks.empty()) {
        if (context->lblock_disk_write_slot_owners.size() !=
                context->lblock_disk_write_pending.size()) {
            invalid_state("native L-block writer slot ownership is inconsistent");
        }
        const uint64_t first_mask = context->lblock_disk_write_slot_masks[0];
        for (size_t slot = 0; slot < context->lblock_disk_write_pending.size();
             ++slot) {
            if ((first_mask & (UINT64_C(1) << slot)) == 0 ||
                    context->lblock_disk_write_slot_owners[slot] != 0) {
                continue;
            }
            wait_disk_stripes(&context->lblock_disk_write_pending[slot]);
            context->lblock_disk_write_slot_owners[slot] = -1;
        }
    }
    const bool has_pending = std::any_of(
        context->lblock_disk_write_pending.begin(),
        context->lblock_disk_write_pending.end(),
        [](const auto& slot) { return !slot.empty(); });

    std::vector<int64_t> finalize_blocks;
    if (has_pending) {
        finalize_blocks.reserve(context->lblock_disk_write_pending.size());
        for (size_t slot = 0;
             slot < context->lblock_disk_write_pending.size(); ++slot) {
            if (context->lblock_disk_write_pending[slot].empty()) continue;
            const int64_t owner = context->lblock_disk_write_slot_owners[slot];
            if (owner < 0 || static_cast<size_t>(owner) >=
                    context->lblock_disk_write_slot_masks.size()) {
                invalid_state("native L-block pending writer has no frame owner");
            }
            if (std::find(finalize_blocks.begin(), finalize_blocks.end(), owner) ==
                    finalize_blocks.end()) {
                finalize_blocks.push_back(owner);
            }
        }
    }

    std::shared_ptr<std::vector<std::vector<std::future<void>>>> tail_writes;
    std::vector<int> final_fds;
    std::vector<uint64_t> final_sizes;
    bool can_pipeline = false;
    if (context->disk_write_overlap && context->disk_unlinked && has_pending &&
            context->lblock_disk_write_block >= 0 && wanted) {
        // Allocate every throwing owner before moving setup bounces away from
        // the foreground context.  A failure simply preserves the synchronous
        // boundary below.
        try {
            tail_writes = std::make_shared<
                std::vector<std::vector<std::future<void>>>>();
            final_fds = context->lblock_disk_fds;
            final_sizes = context->lblock_disk_file_bytes_by_shard;
            can_pipeline = install_lblock_runtime_read_slot(context, wanted);
        } catch (...) {
            can_pipeline = false;
        }
    }

    if (can_pipeline) {
        tail_writes->swap(context->lblock_disk_write_pending);
        context->lblock_disk_finalize_block =
            context->lblock_disk_write_block;
        context->lblock_disk_finalize_blocks = std::move(finalize_blocks);
        context->lblock_disk_finalize_done.store(
            false, std::memory_order_relaxed);
        try {
            context->lblock_disk_finalize = std::async(
                std::launch::async,
                [context, fds = std::move(final_fds),
                 final_bytes = std::move(final_sizes),
                 trim = context->lblock_disk_preallocation_used,
                 durable = !context->disk_unlinked,
                 tail_writes]() {
                    try {
                        const auto write_begin =
                            std::chrono::steady_clock::now();
                        wait_lblock_disk_writes(tail_writes.get());
                        context->lblock_disk_tail_write_ns.store(
                            static_cast<uint64_t>(std::chrono::duration_cast<
                                std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() -
                                    write_begin).count()),
                            std::memory_order_relaxed);
                        const auto fsync_begin =
                            std::chrono::steady_clock::now();
                        finalize_lblock_disk_files(
                            fds, final_bytes, trim, durable);
                        context->lblock_disk_tail_fsync_ns.store(
                            static_cast<uint64_t>(std::chrono::duration_cast<
                                std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() -
                                    fsync_begin).count()),
                            std::memory_order_relaxed);
                        context->lblock_disk_finalize_done.store(
                            true, std::memory_order_release);
                    } catch (...) {
                        context->lblock_disk_finalize_done.store(
                            true, std::memory_order_release);
                        throw;
                    }
                });
            context->lblock_disk_setup_scf_pipeline = true;
            ++context->disk_write_finalize_async_starts;

            // With N writer slots, the last N frames may still be in flight.
            // Prefetch block zero only when its shard's latest write is not one
            // of them; reads of any tail frame rendezvous in the reader below.
            if (!lblock_frame_is_finalizing(context, 0) &&
                    lblock_frame_is_disk(context, 0)) {
                submit_lblock_disk_read(
                    context, 0, 0, /*setup_prefetch=*/true);
                ++context->disk_setup_prefetch_calls;
            }
            ++context->disk_write_calls;
            return;
        } catch (...) {
            ++context->disk_write_finalize_sync_fallbacks;
            if (context->lblock_disk_finalize.valid()) {
                (void)reap_lblock_disk_finalization(
                    context, /*blocking=*/true,
                    /*count_consumer_wait=*/false);
            } else {
                wait_lblock_disk_writes(tail_writes.get());
                finalize_lblock_disk_files(
                    context->lblock_disk_fds,
                    context->lblock_disk_file_bytes_by_shard,
                    context->lblock_disk_preallocation_used,
                    !context->disk_unlinked);
                release_lblock_disk_write_tail_slots(context);
                context->lblock_disk_finalize_blocks.clear();
            }
            drain_lblock_disk_reads(context);
            context->lblock_disk_setup_scf_pipeline = false;
            context->lblock_disk_finalize_block = -1;
            ++context->disk_write_calls;
            return;
        }
    }

    // KEEP=1, WOVERLAP=0, or replacement-allocation failure: preserve a fully
    // completed boundary and the historical inspectable-file contract.
    wait_lblock_disk_writes(&context->lblock_disk_write_pending);
    finalize_lblock_disk_files(
        context->lblock_disk_fds,
        context->lblock_disk_file_bytes_by_shard,
        context->lblock_disk_preallocation_used,
        !context->disk_unlinked);
    ++context->disk_write_calls;
    context->lblock_disk_finalize_blocks.clear();
    if (wanted && (context->disk_slots.size() != 1 ||
                   wanted < context->lblock_disk_slot_bytes) &&
            install_lblock_runtime_read_slot(context, wanted)) {
        release_lblock_disk_write_tail_slots(context);
    }
}

bool lblock_frame_is_disk(const int8dfk_context* context, int64_t block) {
    return context && block >= 0 &&
        static_cast<size_t>(block) < context->lblock_disk_offsets.size() &&
        context->lblock_disk_offsets[static_cast<size_t>(block)] !=
            kNoLblockDiskOffset;
}

int lblock_frame_valid_rows(const int8dfk_context* context, int64_t block) {
    if (!context || block < 0 || block >= context->lblock_count ||
            context->lblock_span <= 0 || context->lblock_naux <= 0) {
        invalid_state("native L-block frame shape is unavailable");
    }
    const int64_t begin = block * context->lblock_span;
    return static_cast<int>(std::min<int64_t>(
        context->lblock_span, context->lblock_naux - begin));
}

int lblock_frame_execution_span(const int8dfk_context* context,
                                int64_t block) {
    if (!context || block < 0 ||
            static_cast<size_t>(block) >= context->lblock_raw_spans.size()) {
        invalid_state("native L-block execution-span metadata is missing");
    }
    const int span = context->lblock_raw_spans[static_cast<size_t>(block)];
    const int expected = int8dfk::native::align_kernel_width(
        lblock_frame_valid_rows(context, block),
        int8dfk::native::kKernelAoAlignment,
        "native L-block execution span exceeds int32");
    if (span != expected || span > context->lblock_span) {
        invalid_state("native L-block execution span is malformed");
    }
    return span;
}

uint64_t lblock_frame_raw_bytes(const int8dfk_context* context,
                                int64_t block) {
    if (!context || block < 0 ||
            static_cast<size_t>(block) >= context->lblock_raw_bytes.size()) {
        invalid_state("native L-block raw-byte metadata is missing");
    }
    const uint64_t bytes = context->lblock_raw_bytes[
        static_cast<size_t>(block)];
    const uint64_t expected = checked_mul(
        checked_mul(static_cast<uint64_t>(kResidentDigitCount),
                    static_cast<uint64_t>(context->lblock_pair_count),
                    "native L-block raw plane-pairs"),
        static_cast<uint64_t>(lblock_frame_execution_span(context, block)),
        "native L-block raw frame bytes");
    if (bytes != expected || bytes > context->lblock_raw_block_bytes) {
        invalid_state("native L-block raw-byte extent is malformed");
    }
    return bytes;
}


void submit_lblock_disk_read(int8dfk_context* context, int64_t block,
                             size_t slot_index, bool setup_prefetch) {
    if (!lblock_frame_is_disk(context, block) ||
            slot_index >= context->disk_slots.size()) {
        invalid_state("native L-block disk frame is unavailable");
    }
    // Prefix frames are immutable and complete before the tail writes start.
    // With sharding, one latest frame per writer bounce can remain in flight;
    // any of them is a consumer-side rendezvous that propagates I/O failures.
    if (lblock_frame_is_finalizing(context, block)) {
        (void)reap_lblock_disk_finalization(
            context, /*blocking=*/true, /*count_consumer_wait=*/true);
    } else if (context->lblock_disk_setup_scf_pipeline && !setup_prefetch) {
        (void)reap_lblock_disk_finalization(
            context, /*blocking=*/false, /*count_consumer_wait=*/false);
    }
    if (context->lblock_disk_pending.size() < context->disk_slots.size()) {
        context->lblock_disk_pending.resize(context->disk_slots.size());
    }
    DiskBounceSlot& slot = context->disk_slots[slot_index];
    auto& pending = context->lblock_disk_pending[slot_index];
    if (!pending.stripes.empty() || pending.block >= 0 || pending.ready) {
        invalid_state("native L-block disk read is already in flight");
    }
    const size_t index = static_cast<size_t>(block);
    const uint64_t io_bytes = context->lblock_disk_io_bytes[index];
    const uint64_t exact_bytes = context->lblock_bytes[index];
    if (!io_bytes || !slot.data || io_bytes > slot.bytes) {
        invalid_state("native L-block disk read exceeds its bounce buffer");
    }
    const uint64_t file_offset = context->lblock_disk_offsets[index];
    if (index >= context->lblock_disk_shards.size()) {
        invalid_state("native L-block disk shard metadata is missing");
    }
    const size_t shard = context->lblock_disk_shards[index];
    if (shard >= context->lblock_disk_fds.size() ||
            context->lblock_disk_fds[shard] < 0) {
        invalid_state("native L-block disk shard is unavailable");
    }
    const int fd = context->lblock_disk_fds[shard];
    pending.block = block;
    pending.exact_bytes = exact_bytes;
    pending.submitted_at = std::chrono::steady_clock::now();
    pending.ready = false;
    pending.setup_prefetch = setup_prefetch;
    uint64_t units = 0;
    const uint64_t stripe_count = disk_stripe_plan(
        io_bytes, context->disk_stripe_bytes, context->disk_io_threads, &units);
    if (stripe_count <= 1 || !context->disk_io_pool) {
        if (slot.active) {
            cuda_check(cudaEventSynchronize(slot.copied),
                       "cudaEventSynchronize(L-block disk bounce reuse)");
            slot.active = false;
        }
        const auto begin = std::chrono::steady_clock::now();
        try {
            pread_all(fd, slot.data, static_cast<size_t>(io_bytes),
                      static_cast<off_t>(file_offset),
                      "pread(native L-block disk frame)");
        } catch (...) {
            record_disk_io(&context->disk_io, /*write=*/false, io_bytes, begin);
            throw;
        }
        record_disk_io(&context->disk_io, /*write=*/false, io_bytes, begin);
        ++context->disk_read_chunks;
        ++context->disk_read_jobs;
        return;
    }
    std::shared_future<void> reusable = context->disk_io_pool->submit(
        [context, copied = slot.copied, wait = slot.active]() {
            if (!wait || !copied) return;
            cuda_check(cudaSetDevice(context->device),
                       "cudaSetDevice(L-block disk reader)");
            cuda_check(cudaEventSynchronize(copied),
                       "cudaEventSynchronize(L-block disk bounce reuse)");
        }).share();
    slot.active = false;
    pending.stripes.reserve(static_cast<size_t>(stripe_count));
    for (uint64_t stripe = 0; stripe < stripe_count; ++stripe) {
        const uint64_t first_unit = units * stripe / stripe_count;
        const uint64_t final_unit = units * (stripe + 1) / stripe_count;
        const uint64_t stripe_offset = first_unit * 4096;
        const uint64_t stripe_bytes = (final_unit - first_unit) * 4096;
        if (!stripe_bytes) continue;
        pending.stripes.push_back(context->disk_io_pool->submit(
            [reusable, data = slot.data, stripe_offset, stripe_bytes,
             file_offset, fd, context]() {
                reusable.get();
                const auto begin = std::chrono::steady_clock::now();
                try {
                    pread_all(fd, static_cast<uint8_t*>(data) + stripe_offset,
                              static_cast<size_t>(stripe_bytes),
                              static_cast<off_t>(file_offset + stripe_offset),
                              "pread(native L-block disk stripe)");
                } catch (...) {
                    record_disk_io(&context->disk_io, /*write=*/false,
                                   stripe_bytes, begin);
                    throw;
                }
                record_disk_io(&context->disk_io, /*write=*/false,
                               stripe_bytes, begin);
            }));
        ++context->disk_read_chunks;
        ++context->disk_read_jobs;
    }
}

void wait_lblock_disk_read(int8dfk_context* context, size_t slot_index,
                           bool retain_setup_prefetch = false) {
    if (slot_index >= context->lblock_disk_pending.size()) return;
    auto& pending = context->lblock_disk_pending[slot_index];
    if (pending.ready) {
        if (retain_setup_prefetch && pending.setup_prefetch) return;
        pending.block = -1;
        pending.exact_bytes = 0;
        pending.submitted_at = {};
        pending.ready = false;
        pending.setup_prefetch = false;
        return;
    }
    const int64_t pending_block = pending.block;
    const auto wait_begin = std::chrono::steady_clock::now();
    std::exception_ptr first_error;
    for (auto& stripe : pending.stripes) {
        try {
            if (stripe.valid()) stripe.get();
        } catch (...) {
            if (!first_error) first_error = std::current_exception();
        }
    }
    pending.stripes.clear();
    if (pending_block >= 0) {
        const uint64_t wait_ns = elapsed_ns(wait_begin);
        context->disk_read_wait_ns += wait_ns;
        context->disk_read_wait_max_ns = std::max(
            context->disk_read_wait_max_ns, wait_ns);
        ++context->disk_read_wait_calls;
        const size_t index = static_cast<size_t>(pending_block);
        if (index < context->lblock_frame_read_receipts.size()) {
            auto& receipt = context->lblock_frame_read_receipts[index];
            ++receipt.wait_calls;
            receipt.rendezvous_wait_ns += wait_ns;
            receipt.rendezvous_wait_max_ns = std::max(
                receipt.rendezvous_wait_max_ns, wait_ns);
        }
    }
    if (first_error) {
        pending.block = -1;
        pending.exact_bytes = 0;
        pending.submitted_at = {};
        pending.ready = false;
        pending.setup_prefetch = false;
        std::rethrow_exception(first_error);
    }
    if (pending.block < 0) return;
    if (context->disk_crc_enabled) {
        const uint32_t crc = crc32_update(
            0, static_cast<const uint8_t*>(
                   context->disk_slots[slot_index].data),
            static_cast<size_t>(pending.exact_bytes));
        if (crc != context->lblock_disk_crc32[
                       static_cast<size_t>(pending.block)]) {
            pending.block = -1;
            pending.exact_bytes = 0;
            pending.submitted_at = {};
            pending.ready = false;
            pending.setup_prefetch = false;
            throw StatusError(INT8DFK_STATUS_INTERNAL,
                              "native L-block disk CRC32 mismatch");
        }
    }
    ++context->disk_read_calls;
    context->disk_read_bytes += pending.exact_bytes;
    const size_t receipt_index = static_cast<size_t>(pending.block);
    if (receipt_index < context->lblock_frame_read_receipts.size()) {
        auto& receipt = context->lblock_frame_read_receipts[receipt_index];
        ++receipt.verified_read_calls;
        if (pending.setup_prefetch) ++receipt.setup_prefetch_read_calls;
        receipt.encoded_read_bytes += pending.exact_bytes;
        if (receipt_index < context->lblock_disk_io_bytes.size()) {
            receipt.io_read_bytes +=
                context->lblock_disk_io_bytes[receipt_index];
        }
    }
    if (retain_setup_prefetch && pending.setup_prefetch) {
        pending.ready = true;
        return;
    }
    pending.block = -1;
    pending.exact_bytes = 0;
    pending.submitted_at = {};
    pending.ready = false;
    pending.setup_prefetch = false;
}

void read_lblock_disk_frame(int8dfk_context* context, int64_t block,
                            size_t slot_index) {
    submit_lblock_disk_read(context, block, slot_index);
    wait_lblock_disk_read(context, slot_index);
}

bool native_compressed_storage_requested(int8dfk_context* context) {
    auto enabled = [&](const char* name) {
        const auto it = context->config_find(name);
        if (it == context->config.end()) {
            invalid(std::string("native config is missing ") + name);
        }
        return it->second.value == "1";
    };
    auto text = [&](const char* name) -> const std::string& {
        const auto it = context->config_find(name);
        if (it == context->config.end()) {
            invalid(std::string("native config is missing ") + name);
        }
        return it->second.value;
    };
    if (!enabled("INT8_TRIL_NVCOMP")) return false;
    return enabled("INT8_TRIL_DEVCOMP") || enabled("G1_LBLK_HOST") ||
           !text("INT8_TRIL_VRAM_GB").empty() || !text("INT8_VRAM_GB").empty() ||
           !text("INT8_TRIL_HOST_GB").empty();
}


//


bool pgroup_incremental_selected(int8dfk_context* context,
                                 const DenseBuildShape& shape,
                                 int* span_out, bool* resident_out) {
    if (span_out) *span_out = 0;
    if (resident_out) *resident_out = false;
    auto enabled = [&](const char* name) {
        const auto it = context->config_find(name);
        return it != context->config.end() && it->second.value == "1";
    };
    auto text = [&](const char* name) -> std::string {
        const auto it = context->config_find(name);
        return it == context->config.end() ? std::string() : it->second.value;
    };


    const auto pgroup_it = context->config_find("INT8_NATIVE_PGROUP_SETUP");
    if (pgroup_it == context->config.end() ||
            pgroup_it->second.value != "1") {
        return false;
    }
    if (!enabled("INT8_NATIVE_LBLOCK_STREAM")) return false;
    if (shape.keep_dense_j_layout) return false;
    if (!enabled("INT8_TRIL_NVCOMP")) return false;
    const bool devcomp = enabled("INT8_TRIL_DEVCOMP");
    const bool host_stream = enabled("G1_LBLK_HOST");
    if (!devcomp && !host_stream) return false;
    // INT8_VRAM_GB is the Python frontier/planner receipt and is deliberately
    // emitted by resolve_resources().  It must not suppress the bounded
    // pair-group path; only the native device-split knob is incompatible with
    // the L-block ring.
    if (!text("INT8_TRIL_VRAM_GB").empty()) return false;
    // A host budget no longer forces the whole-blob path.  Pair-group pieces
    // are reassembled into independent L-block frames; frames beyond the
    // pinned budget can therefore be written to disk without a full raw digit
    // allocation.  This is required for physical NAO>4096 stream/disk builds.
    if (text("G1_AOT") == "0") return false;
    if (text("G1_TRI_DIRECT") != "1") return false;
    if (shape.solve_pair_count == 0) return false;


    if (context->debug_capture_flags) return false;
    const int span = balanced_g1_l_block(
        shape.naux, config_integer(context, "G1_LBLK"));
    if (span <= 0 || (span % int8dfk::native::kKernelAoAlignment) != 0 ||
            shape.digit_row_stride != static_cast<uint64_t>(
                int8dfk::native::compact_lblock_rows_unchecked(shape.naux))) {
        return false;
    }
    if (span_out) *span_out = span;
    if (resident_out) *resident_out = devcomp;
    return true;
}

// The ZC32 header stores the payload offset before the live 32-byte chunks.
// Keep this tiny arithmetic helper next to the async analyzer path so the
// host never has to rediscover the size by draining the producer stream.
uint64_t zc32_exact_bytes_from_live(uint64_t raw_bytes, uint32_t live_chunks) {
    constexpr uint64_t kGroup = 1024;
    constexpr uint64_t kChunk = 32;
    const uint64_t groups = (raw_bytes + kGroup - 1) / kGroup;
    const uint64_t metadata = 16 + 4 * groups + 4 * (groups + 1);
    const uint64_t payload = ((metadata + kChunk - 1) / kChunk) * kChunk;
    return payload + static_cast<uint64_t>(live_chunks) * kChunk;
}

// Queue a small batch of ZC32 analyses before resolving any exact size.  The old
// per-piece ABI performs a D2H copy plus `cudaStreamSynchronize` inside
// `analyze`; with tens of L blocks that turns the pair-group flush into a
// serial host/GPU barrier.  This path keeps a small raw/workspace slot batch,
// drains their four-byte counts once, and then reuses the
// existing device/host/disk placement logic.  It is lossless and does not
// change the codec format or piece order.
void pgroup_flush_pieces_adaptive_batched(
        int8dfk_context* context, const DenseBuildShape& shape,
        const int8_t* group_digits, int64_t group_index,
        int64_t group_pairs, int span, int8_t* piece_raw,
        uint64_t piece_raw_bytes, void* workspace, uint64_t workspace_bytes,
        uint8_t* piece_encoded, uint64_t piece_capacity,
        const std::string& pin_mode, bool thp_enabled, int pop_threads) {
    // Two analyzer slots amortise the host count drain without retaining a
    // second full digit tensor.  The encoded staging remains a two-slot copy
    // ring; slots 0/2 and 1/3 therefore share one output half only after its
    // previous asynchronous D2H has completed.
    constexpr int kAnalyzeSlots = 2;
    const int64_t row_stride = static_cast<int64_t>(shape.digit_row_stride);
    const int64_t count = int8dfk::native::lblock_count_for_span(
        shape.naux, span);
    const uint64_t bytes = checked_mul(
        checked_mul(static_cast<uint64_t>(kResidentDigitCount),
                    static_cast<uint64_t>(group_pairs),
                    "pair-group plane pairs"),
        static_cast<uint64_t>(span), "pair-group piece bytes");
    if (bytes > piece_raw_bytes) {
        invalid_state("native adaptive pair-group piece exceeds gather scratch");
    }
    const auto frame_span = [&](int64_t block) {
        const int64_t value =
            int8dfk::native::lblock_execution_span_unchecked(
                shape.naux, span, block);
        if (value <= 0 || value > span ||
                value % int8dfk::native::kKernelAoAlignment != 0) {
            invalid_state("native adaptive pair-group frame span is invalid");
        }
        return static_cast<int>(value);
    };
    const auto frame_bytes = [&](int64_t block) {
        return checked_mul(
            checked_mul(static_cast<uint64_t>(kResidentDigitCount),
                        static_cast<uint64_t>(group_pairs),
                        "adaptive pair-group frame plane pairs"),
            static_cast<uint64_t>(frame_span(block)),
            "adaptive pair-group frame bytes");
    };

    struct AdaptivePieceCopyState {
        cudaStream_t stream = nullptr;
        cudaEvent_t ready[2] = {};
        ~AdaptivePieceCopyState() {
            if (stream) (void)cudaStreamSynchronize(stream);
            for (int slot = 0; slot < 2; ++slot) {
                if (ready[slot]) (void)cudaEventDestroy(ready[slot]);
            }
        }
    } copy_state;
    copy_state.stream = context->copy_stream;
    for (int slot = 0; slot < 2; ++slot) {
        cuda_check(cudaEventCreateWithFlags(&copy_state.ready[slot],
                                            cudaEventDisableTiming),
                   "cudaEventCreate(adaptive batched piece ready)");
    }
    // Production adaptive host placement.  The producer retains the fast
    // device-first decision and only reserves host budget here; the bounded
    // worker owns the expensive page-lock/register plus D2H.  A pin failure is
    // resolved by this same single worker through the temporary disk fallback,
    // so context/disk mutation remains serialized and no unpublished pointer
    // escapes on an exception.
    struct HostJob {
        int slot;
        uint64_t exact;
        size_t index;
        bool try_host;
        bool reserved_host;
    };
    std::deque<HostJob> host_jobs;
    std::mutex host_mutex;
    std::condition_variable host_ready;
    std::condition_variable host_drained;
    bool host_done = false;
    bool slot_busy[2] = {false, false};
    uint64_t host_reserved = 0;
    std::exception_ptr host_error;
    const auto encoded_slot = [&](int slot) -> uint8_t* {
        return piece_encoded + static_cast<uint64_t>(slot) * piece_capacity;
    };
    const auto acquire_encoded_slot = [&](int slot, bool reserved_host,
                                          uint64_t exact) {
        const auto begin = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lock(host_mutex);
        host_drained.wait(lock, [&]() {
            return !slot_busy[slot] || static_cast<bool>(host_error);
        });
        context->pgroup_async_slot_wait_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - begin).count());
        if (host_error) {
            if (reserved_host) host_reserved -= std::min(host_reserved, exact);
            std::rethrow_exception(host_error);
        }
        slot_busy[slot] = true;
    };
    const auto enqueue_host_copy = [&](const HostJob& job) {
        cuda_check(cudaEventRecord(copy_state.ready[job.slot],
                                   context->compute_stream),
                   "cudaEventRecord(adaptive batched piece packed)");
        {
            std::lock_guard<std::mutex> lock(host_mutex);
            host_jobs.push_back(job);
        }
        host_ready.notify_one();
    };
    // Allocate every producer-side CUDA prerequisite before launching a
    // joinable worker.  Otherwise a throwing allocation here would unwind
    // past `std::thread` and call `std::terminate` before the drain guard.
    uint32_t* live_device = nullptr;
    cuda_check(cudaMallocFromPoolAsync(
                   reinterpret_cast<void**>(&live_device),
                   kAnalyzeSlots * sizeof(uint32_t), context->memory_pool,
                   context->compute_stream),
               "cudaMallocFromPoolAsync(pair-group async ZC32 counts)");

    std::thread host_worker;
    try {
    host_worker = std::thread([&]() {
        try {
            cuda_check(cudaSetDevice(context->device),
                       "cudaSetDevice(adaptive batched host worker)");
            for (;;) {
                HostJob job{};
                {
                    std::unique_lock<std::mutex> lock(host_mutex);
                    host_ready.wait(lock, [&]() {
                        return host_done || !host_jobs.empty();
                    });
                    if (host_jobs.empty()) break;
                    job = host_jobs.front();
                    host_jobs.pop_front();
                }
                uint8_t* host_piece = nullptr;
                try {
                cudaError_t status = cudaSuccess;
                if (job.try_host && context->pgroup_piece_pinned) {
                    status = pinned_host_alloc(
                        reinterpret_cast<void**>(&host_piece),
                        static_cast<size_t>(job.exact), pin_mode, thp_enabled,
                        pop_threads, &context->pinned_alloc_ledger);
                } else if (job.try_host) {
                    host_piece = static_cast<uint8_t*>(
                        std::malloc(static_cast<size_t>(job.exact)));
                    if (!host_piece) status = cudaErrorMemoryAllocation;
                }
                if (job.try_host && status == cudaSuccess) {
                    cuda_check(cudaStreamWaitEvent(copy_state.stream,
                                                   copy_state.ready[job.slot], 0),
                               "cudaStreamWaitEvent(adaptive batched host D2H)");
                    cuda_check(cudaMemcpyAsync(host_piece, encoded_slot(job.slot),
                                               job.exact, cudaMemcpyDeviceToHost,
                                               copy_state.stream),
                               "cudaMemcpyAsync(adaptive batched host piece)");
                    cuda_check(cudaStreamSynchronize(copy_state.stream),
                               "cudaStreamSynchronize(adaptive batched host D2H)");
                    std::lock_guard<std::mutex> lock(host_mutex);
                    context->pgroup_piece_host[job.index] = host_piece;
                    host_piece = nullptr;  // published after successful transfer
                    if (job.reserved_host) {
                        host_reserved -= std::min(host_reserved, job.exact);
                    }
                    context->pgroup_piece_host_bytes = checked_add(
                        context->pgroup_piece_host_bytes, job.exact,
                        "adaptive batched pair-group host bytes");
                    context->pgroup_piece_total_bytes = checked_add(
                        context->pgroup_piece_total_bytes, job.exact,
                        "adaptive batched pair-group piece total bytes");
                    ++context->pgroup_async_host_jobs;
                } else {
                    if (host_piece) {
                        if (context->pgroup_piece_pinned) (void)pinned_host_free(host_piece);
                        else std::free(host_piece);
                        host_piece = nullptr;
                    }
                    if (job.try_host) (void)cudaGetLastError();
                    // Host allocation is a placement failure, not a build
                    // failure: preserve the device-first → bounded-host →
                    // temporary-disk policy from the producer path.
                    initialize_pgroup_piece_disk(context, piece_capacity);
                    cuda_check(cudaStreamWaitEvent(copy_state.stream,
                                                   copy_state.ready[job.slot], 0),
                               "cudaStreamWaitEvent(adaptive batched disk fallback)");
                    write_pgroup_piece_disk(context, job.index,
                                            encoded_slot(job.slot), job.exact,
                                            copy_state.stream);
                    std::lock_guard<std::mutex> lock(host_mutex);
                    if (job.reserved_host) {
                        host_reserved -= std::min(host_reserved, job.exact);
                    }
                    context->pgroup_piece_disk_bytes = checked_add(
                        context->pgroup_piece_disk_bytes, job.exact,
                        "adaptive batched pair-group disk bytes");
                    context->pgroup_piece_total_bytes = checked_add(
                        context->pgroup_piece_total_bytes, job.exact,
                        "adaptive batched pair-group piece total bytes");
                    ++context->pgroup_async_disk_jobs;
                }
                {
                    std::lock_guard<std::mutex> lock(host_mutex);
                    slot_busy[job.slot] = false;
                }
                host_drained.notify_all();
                } catch (...) {
                    if (host_piece) {
                        if (context->pgroup_piece_pinned) (void)pinned_host_free(host_piece);
                        else std::free(host_piece);
                    }
                    {
                        std::lock_guard<std::mutex> lock(host_mutex);
                        if (job.reserved_host) {
                            host_reserved -= std::min(host_reserved, job.exact);
                        }
                        slot_busy[job.slot] = false;
                    }
                    host_drained.notify_all();
                    throw;
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(host_mutex);
            if (!host_error) host_error = std::current_exception();
            host_reserved = 0;
            host_jobs.clear();
            slot_busy[0] = false;
            slot_busy[1] = false;
            host_drained.notify_all();
        }
    });
    } catch (...) {
        (void)cudaFree(live_device);
        throw;
    }
    const auto join_host_worker = [&]() {
        {
            std::lock_guard<std::mutex> lock(host_mutex);
            host_done = true;
        }
        host_ready.notify_all();
        if (host_worker.joinable()) host_worker.join();
        std::exception_ptr error;
        {
            std::lock_guard<std::mutex> lock(host_mutex);
            error = host_error;
        }
        if (error) std::rethrow_exception(error);
    };

    auto* live_host = reinterpret_cast<uint32_t*>(context->pinned_arena);
    const uint64_t raw_stride = (piece_raw_bytes + 255) & ~UINT64_C(255);
    const uint64_t workspace_stride =
        (workspace_bytes + 255) & ~UINT64_C(255);
    const auto raw_slot = [&](int slot) -> int8_t* {
        return reinterpret_cast<int8_t*>(
            reinterpret_cast<uint8_t*>(piece_raw) +
            static_cast<uint64_t>(slot) * raw_stride);
    };
    const auto workspace_slot = [&](int slot) -> void* {
        return reinterpret_cast<void*>(
            reinterpret_cast<uint8_t*>(workspace) +
            static_cast<uint64_t>(slot) * workspace_stride);
    };
    const auto process_piece = [&](int64_t block, int slot,
                                   uint64_t raw_bytes, uint64_t exact) {
        {
            std::lock_guard<std::mutex> lock(host_mutex);
            if (host_error) std::rethrow_exception(host_error);
        }
        const int copy_slot = slot & 1;
        const size_t index = static_cast<size_t>(
            block * context->pgroup_count + group_index);
        if (exact < 32 || exact > piece_capacity) {
            invalid_state("native adaptive ZC32 analyzer produced an invalid piece size");
        }
        context->pgroup_piece_bytes[index] = exact;
        int8_t* raw = raw_slot(slot);
        void* piece_workspace = workspace_slot(slot);

        // Device first.  The exact size is known after the paired analyzer,
        // so the persistent allocation remains tight and the codec writes
        // directly into its final piece.
        if (context->pgroup_piece_device_bytes <=
                context->pgroup_piece_device_budget &&
                exact <= context->pgroup_piece_device_budget -
                    context->pgroup_piece_device_bytes) {
            uint8_t* device_piece = nullptr;
            const cudaError_t allocation = cudaMallocFromPoolAsync(
                reinterpret_cast<void**>(&device_piece),
                static_cast<size_t>(exact), context->memory_pool,
                context->compute_stream);
            if (allocation == cudaSuccess) {
                // The codec can fail after allocation.  Keep the unpublished
                // device owner live until both packing and accounting have
                // succeeded, then deliberately transfer it to the context.
                struct DevicePieceRollback {
                    uint8_t* pointer;
                    cudaStream_t stream;
                    ~DevicePieceRollback() {
                        if (pointer) (void)cudaFreeAsync(pointer, stream);
                    }
                    void release() noexcept { pointer = nullptr; }
                } device_piece_rollback{device_piece, context->compute_stream};
                const int pack_status = int8dfk_sm100_zc32_pack_analyzed_exact(
                    reinterpret_cast<uint64_t>(context->compute_stream),
                    reinterpret_cast<const uint8_t*>(raw), raw_bytes,
                    device_piece,
                    exact, piece_workspace, workspace_bytes, exact);
                cuda_check(static_cast<cudaError_t>(pack_status),
                           "sm100 ZC32 pack adaptive batched device piece");
                {
                    std::lock_guard<std::mutex> lock(host_mutex);
                    const uint64_t next_device_bytes = checked_add(
                        context->pgroup_piece_device_bytes, exact,
                        "adaptive batched pair-group device bytes");
                    const uint64_t next_total_bytes = checked_add(
                        context->pgroup_piece_total_bytes, exact,
                        "adaptive batched pair-group piece total bytes");
                    context->pgroup_piece_device[index] = device_piece;
                    context->pgroup_piece_device_bytes = next_device_bytes;
                    context->pgroup_piece_device_high_water = std::max(
                        context->pgroup_piece_device_high_water,
                        next_device_bytes);
                    context->pgroup_piece_total_bytes = next_total_bytes;
                }
                device_piece_rollback.release();
                ++context->zc32_encode_calls;
                return;
            }
            (void)cudaGetLastError();
        }

        bool host_budget_ok = false;
        {
            std::lock_guard<std::mutex> lock(host_mutex);
            host_budget_ok = context->pgroup_piece_host_bytes <=
                    context->pgroup_piece_host_budget &&
                host_reserved <= context->pgroup_piece_host_budget -
                    context->pgroup_piece_host_bytes &&
                exact <= context->pgroup_piece_host_budget -
                    context->pgroup_piece_host_bytes - host_reserved;
            if (host_budget_ok) {
                host_reserved = checked_add(host_reserved, exact,
                                            "adaptive batched host reservation");
            }
        }
        // All non-device pieces use the same two-slot worker.  This makes
        // temporary-disk accounting and storage initialization serial even
        // when a host allocation falls back while the producer advances.
        bool acquired = false;
        try {
            acquire_encoded_slot(copy_slot, host_budget_ok, exact);
            acquired = true;
            const int pack_status = int8dfk_sm100_zc32_pack_analyzed_exact(
                reinterpret_cast<uint64_t>(context->compute_stream),
                reinterpret_cast<const uint8_t*>(raw), raw_bytes,
                encoded_slot(copy_slot), piece_capacity, piece_workspace,
                workspace_bytes, exact);
            cuda_check(static_cast<cudaError_t>(pack_status),
                       "sm100 ZC32 pack adaptive batched host piece");
            enqueue_host_copy({copy_slot, exact, index, host_budget_ok,
                               host_budget_ok});
            ++context->zc32_encode_calls;
            return;
        } catch (...) {
            if (acquired) {
                std::lock_guard<std::mutex> lock(host_mutex);
                slot_busy[copy_slot] = false;
                if (host_budget_ok) {
                    host_reserved -= std::min(host_reserved, exact);
                }
                host_drained.notify_all();
            }
            throw;
        }
    };

    try {
        for (int64_t first = 0; first < count; first += kAnalyzeSlots) {
            const int batch = static_cast<int>(std::min<int64_t>(
                kAnalyzeSlots, count - first));
            for (int j = 0; j < batch; ++j) {
                const int slot = (static_cast<int>(first) + j) % kAnalyzeSlots;
                const int64_t block = first + j;
                const int execution_span = frame_span(block);
                const uint64_t raw_bytes = frame_bytes(block);
                const int gather_status = int8dfk_sm100_gather_digit_lblock(
                    reinterpret_cast<uint64_t>(context->compute_stream),
                    group_digits, raw_slot(slot), group_pairs, row_stride,
                    block * span, execution_span, kResidentDigitCount);
                cuda_check(static_cast<cudaError_t>(gather_status),
                           "sm100 gather adaptive batched pair-group piece");
                const int analyze_status = int8dfk_sm100_zc32_analyze_async(
                    reinterpret_cast<uint64_t>(context->compute_stream),
                    reinterpret_cast<const uint8_t*>(raw_slot(slot)), raw_bytes,
                    workspace_slot(slot), workspace_bytes,
                    live_device + slot);
                cuda_check(static_cast<cudaError_t>(analyze_status),
                           "sm100 async ZC32 analyze pair-group piece");
            }
            cuda_check(cudaMemcpyAsync(live_host, live_device,
                                       static_cast<size_t>(batch) * sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost,
                                       context->compute_stream),
                       "cudaMemcpyAsync(async ZC32 counts)");
            cuda_check(cudaStreamSynchronize(context->compute_stream),
                       "cudaStreamSynchronize(async ZC32 count batch)");
            for (int j = 0; j < batch; ++j) {
                const int slot = (static_cast<int>(first) + j) % kAnalyzeSlots;
                const int64_t block = first + j;
                const uint64_t raw_bytes = frame_bytes(block);
                process_piece(
                    block, slot, raw_bytes,
                    zc32_exact_bytes_from_live(raw_bytes, live_host[j]));
            }
        }
        join_host_worker();
    } catch (...) {
        try {
            join_host_worker();
        } catch (...) {
            // Preserve the producer failure; a worker-only failure is
            // rethrown by the successful-drain path above.
        }
        (void)cudaStreamSynchronize(context->compute_stream);
        (void)cudaStreamSynchronize(copy_state.stream);
        (void)cudaFree(live_device);
        throw;
    }
    cuda_check(cudaFreeAsync(live_device, context->compute_stream),
               "cudaFreeAsync(async ZC32 counts)");
}

// Adaptive provisional-piece placement.  The legacy host-only worker below is
// retained as an explicit A/B arm; production `auto` first keeps compressed
// pieces in VRAM, then consumes the bounded host budget, and finally spills a
// piece to the short-lived O_DIRECT disk file.  The final L-block tier is
// independent: stream still ends in pinned host frames, while devcomp ends in
// device frames.
void pgroup_flush_pieces_adaptive(
        int8dfk_context* context, const DenseBuildShape& shape,
        const int8_t* group_digits, int64_t group_index,
        int64_t group_pairs, int span, bool /*resident*/,
        int8_t* piece_raw, uint64_t piece_raw_bytes,
        void* workspace, uint64_t workspace_bytes,
        uint8_t* piece_encoded, uint64_t piece_capacity,
        const std::string& pin_mode, bool thp_enabled, int pop_threads) {
    const int64_t row_stride = static_cast<int64_t>(shape.digit_row_stride);
    const int64_t count = int8dfk::native::lblock_count_for_span(
        shape.naux, span);
    const uint64_t bytes = checked_mul(
        checked_mul(static_cast<uint64_t>(kResidentDigitCount),
                    static_cast<uint64_t>(group_pairs),
                    "pair-group plane pairs"),
        static_cast<uint64_t>(span), "pair-group piece bytes");
    if (bytes > piece_raw_bytes) {
        invalid_state("native adaptive pair-group piece exceeds gather scratch");
    }
    // The paired analyzer is now the production adaptive arm.  Keep the
    // original implementation below as a source-level fallback/reference for
    // bisecting codec regressions, but do not pay one stream drain per piece.
    pgroup_flush_pieces_adaptive_batched(
        context, shape, group_digits, group_index, group_pairs, span,
        piece_raw, piece_raw_bytes, workspace, workspace_bytes, piece_encoded,
        piece_capacity, pin_mode, thp_enabled, pop_threads);
    return;
    // Host/disk fallbacks use the two encoded staging halves as a small
    // producer/consumer ring.  The old adaptive arm copied each host piece on
    // the compute stream and synchronised immediately, so the next gather and
    // analyse could not overlap PCIe.  A copy-stream event protects a half
    // before reuse; only the last in-flight copy is drained on return.
    struct AdaptivePieceCopyState {
        cudaStream_t stream = nullptr;
        cudaEvent_t ready[2] = {};
        cudaEvent_t done[2] = {};
        bool pending[2] = {false, false};
        ~AdaptivePieceCopyState() {
            if (stream) (void)cudaStreamSynchronize(stream);
            for (int slot = 0; slot < 2; ++slot) {
                if (ready[slot]) (void)cudaEventDestroy(ready[slot]);
                if (done[slot]) (void)cudaEventDestroy(done[slot]);
            }
        }
    } copy_state;
    copy_state.stream = context->copy_stream;
    for (int slot = 0; slot < 2; ++slot) {
        cuda_check(cudaEventCreateWithFlags(&copy_state.ready[slot],
                                            cudaEventDisableTiming),
                   "cudaEventCreate(adaptive piece ready)");
        cuda_check(cudaEventCreateWithFlags(&copy_state.done[slot],
                                            cudaEventDisableTiming),
                   "cudaEventCreate(adaptive piece done)");
    }
    const auto encoded_slot = [&](int slot) -> uint8_t* {
        return piece_encoded + static_cast<uint64_t>(slot) * piece_capacity;
    };
    const auto wait_encoded_slot = [&](int slot) {
        if (!copy_state.pending[slot]) return;
        cuda_check(cudaStreamWaitEvent(context->compute_stream,
                                       copy_state.done[slot], 0),
                   "cudaStreamWaitEvent(adaptive piece staging reuse)");
        copy_state.pending[slot] = false;
    };
    const auto enqueue_host_copy = [&](int slot, uint8_t* host_piece,
                                       uint64_t exact) {
        cuda_check(cudaEventRecord(copy_state.ready[slot],
                                   context->compute_stream),
                   "cudaEventRecord(adaptive piece packed)");
        cuda_check(cudaStreamWaitEvent(copy_state.stream,
                                       copy_state.ready[slot], 0),
                   "cudaStreamWaitEvent(adaptive piece D2H)");
        cuda_check(cudaMemcpyAsync(
                       host_piece, encoded_slot(slot), exact,
                       cudaMemcpyDeviceToHost, copy_state.stream),
                   "cudaMemcpyAsync(adaptive pair-group host piece)");
        cuda_check(cudaEventRecord(copy_state.done[slot], copy_state.stream),
                   "cudaEventRecord(adaptive piece copied)");
        copy_state.pending[slot] = true;
    };
    for (int64_t block = 0; block < count; ++block) {
        const int slot = static_cast<int>(block & 1);
        const int execution_span = static_cast<int>(
            int8dfk::native::lblock_execution_span_unchecked(
                shape.naux, span, block));
        const uint64_t frame_bytes = checked_mul(
            checked_mul(static_cast<uint64_t>(kResidentDigitCount),
                        static_cast<uint64_t>(group_pairs),
                        "adaptive pair-group frame plane pairs"),
            static_cast<uint64_t>(execution_span),
            "adaptive pair-group frame bytes");
        const size_t index = static_cast<size_t>(
            block * context->pgroup_count + group_index);
        const int gather_status = int8dfk_sm100_gather_digit_lblock(
            reinterpret_cast<uint64_t>(context->compute_stream),
            group_digits, piece_raw, group_pairs, row_stride,
            block * span, execution_span, kResidentDigitCount);
        cuda_check(static_cast<cudaError_t>(gather_status),
                   "sm100 gather adaptive pair-group piece");
        uint64_t exact = 0;
        const int analyze_status = int8dfk_sm100_zc32_analyze(
            reinterpret_cast<uint64_t>(context->compute_stream),
            reinterpret_cast<const uint8_t*>(piece_raw), frame_bytes,
            workspace, workspace_bytes, &exact);
        cuda_check(static_cast<cudaError_t>(analyze_status),
                   "sm100 ZC32 analyze adaptive pair-group piece");
        if (exact < 32 || exact > piece_capacity) {
            invalid_state("native adaptive ZC32 analyzer produced an invalid piece size");
        }
        context->pgroup_piece_bytes[index] = exact;

        // Device first.  The exact size is known after analyze, so the
        // persistent allocation is exact and the codec can pack directly into
        // it; no second encoded staging copy is needed for this tier.
        if (context->pgroup_piece_device_bytes <=
                context->pgroup_piece_device_budget &&
                exact <= context->pgroup_piece_device_budget -
                    context->pgroup_piece_device_bytes) {
            uint8_t* device_piece = nullptr;
            // Exact size is known after analyze.  Use the context pool rather
            // than a synchronous cudaMalloc per piece; the latter inserts a
            // host/device allocation barrier and becomes visible when a huge
            // molecule produces many pair-group pieces.
            const cudaError_t allocation = cudaMallocFromPoolAsync(
                reinterpret_cast<void**>(&device_piece),
                static_cast<size_t>(exact), context->memory_pool,
                context->compute_stream);
            if (allocation == cudaSuccess) {
                const int pack_status = int8dfk_sm100_zc32_pack_analyzed_exact(
                    reinterpret_cast<uint64_t>(context->compute_stream),
                    reinterpret_cast<const uint8_t*>(piece_raw), frame_bytes,
                    device_piece, exact, workspace, workspace_bytes, exact);
                cuda_check(static_cast<cudaError_t>(pack_status),
                           "sm100 ZC32 pack adaptive device piece");
                context->pgroup_piece_device[index] = device_piece;
                context->pgroup_piece_device_bytes = checked_add(
                    context->pgroup_piece_device_bytes, exact,
                    "adaptive pair-group device bytes");
                context->pgroup_piece_device_high_water = std::max(
                    context->pgroup_piece_device_high_water,
                    context->pgroup_piece_device_bytes);
                context->pgroup_piece_total_bytes = checked_add(
                    context->pgroup_piece_total_bytes, exact,
                    "adaptive pair-group piece total bytes");
                ++context->zc32_encode_calls;
                continue;
            }
            // A transient allocation failure is not fatal: the same piece can
            // use the host/disk fallback.  Clear the sticky CUDA error before
            // issuing the next allocation/copy.
            (void)cudaGetLastError();
        }

        const bool host_budget_ok = context->pgroup_piece_host_bytes <=
                context->pgroup_piece_host_budget &&
            exact <= context->pgroup_piece_host_budget -
                context->pgroup_piece_host_bytes;
        if (host_budget_ok) {
            uint8_t* host_piece = nullptr;
            cudaError_t allocation = cudaSuccess;
            if (context->pgroup_piece_pinned) {
                allocation = pinned_host_alloc(
                    reinterpret_cast<void**>(&host_piece),
                    static_cast<size_t>(exact), pin_mode, thp_enabled,
                    pop_threads,
                    &context->pinned_alloc_ledger);
            } else {
                host_piece = static_cast<uint8_t*>(
                    std::malloc(static_cast<size_t>(exact)));
                if (!host_piece) allocation = cudaErrorMemoryAllocation;
            }
            if (allocation == cudaSuccess) {
                // Publish ownership before any CUDA operation can throw, so
                // the context reset path can reclaim an unpublished piece.
                context->pgroup_piece_host[index] = host_piece;
                wait_encoded_slot(slot);
                const int pack_status = int8dfk_sm100_zc32_pack_analyzed_exact(
                    reinterpret_cast<uint64_t>(context->compute_stream),
                    reinterpret_cast<const uint8_t*>(piece_raw), frame_bytes,
                    encoded_slot(slot), piece_capacity, workspace,
                    workspace_bytes, exact);
                cuda_check(static_cast<cudaError_t>(pack_status),
                           "sm100 ZC32 pack adaptive host piece");
                enqueue_host_copy(slot, host_piece, exact);
                context->pgroup_piece_host_bytes = checked_add(
                    context->pgroup_piece_host_bytes, exact,
                    "adaptive pair-group host bytes");
                context->pgroup_piece_total_bytes = checked_add(
                    context->pgroup_piece_total_bytes, exact,
                    "adaptive pair-group piece total bytes");
                ++context->zc32_encode_calls;
                continue;
            }
            if (host_piece) {
                if (context->pgroup_piece_pinned) {
                    (void)pinned_host_free(host_piece);
                } else {
                    std::free(host_piece);
                }
            }
            (void)cudaGetLastError();
        }

        // Last resort: the provisional record is aligned and written to the
        // temporary disk tier.  Its bounce buffer is only one maximum piece,
        // so this path remains bounded even when the molecule is enormous.
        initialize_pgroup_piece_disk(context, piece_capacity);
        wait_encoded_slot(slot);
        const int pack_status = int8dfk_sm100_zc32_pack_analyzed_exact(
            reinterpret_cast<uint64_t>(context->compute_stream),
            reinterpret_cast<const uint8_t*>(piece_raw), frame_bytes,
            encoded_slot(slot), piece_capacity, workspace, workspace_bytes,
            exact);
        cuda_check(static_cast<cudaError_t>(pack_status),
                   "sm100 ZC32 pack adaptive disk piece");
        write_pgroup_piece_disk(context, index, encoded_slot(slot), exact);
        context->pgroup_piece_disk_bytes = checked_add(
            context->pgroup_piece_disk_bytes, exact,
            "adaptive pair-group disk bytes");
        context->pgroup_piece_total_bytes = checked_add(
            context->pgroup_piece_total_bytes, exact,
            "adaptive pair-group piece total bytes");
        ++context->zc32_encode_calls;
    }
}


void pgroup_flush_pieces(int8dfk_context* context,
                         const DenseBuildShape& shape,
                         const int8_t* group_digits, int64_t group_index,
                         int64_t group_pairs, int span, bool /*resident*/,
                         int8_t* piece_raw, uint64_t piece_raw_bytes,
                         void* workspace, uint64_t workspace_bytes,
                         uint8_t* piece_encoded, uint64_t piece_capacity,
                         const std::string& pin_mode, bool thp_enabled,
                         int pop_threads) {
    if (context->pgroup_piece_policy != "legacy-host") {
        pgroup_flush_pieces_adaptive(
            context, shape, group_digits, group_index, group_pairs, span,
            false, piece_raw, piece_raw_bytes, workspace, workspace_bytes,
            piece_encoded, piece_capacity, pin_mode, thp_enabled,
            pop_threads);
        return;
    }
    const int64_t row_stride = static_cast<int64_t>(shape.digit_row_stride);
    const int64_t count = int8dfk::native::lblock_count_for_span(
        shape.naux, span);
    const uint64_t bytes = checked_mul(
        checked_mul(static_cast<uint64_t>(kResidentDigitCount),
                    static_cast<uint64_t>(group_pairs), "pair-group plane pairs"),
        static_cast<uint64_t>(span), "pair-group piece bytes");
    if (bytes > piece_raw_bytes) {
        invalid_state("native pair-group piece exceeds its gather scratch");
    }


    struct PieceJob { int slot; uint64_t bytes; size_t index; };
    std::deque<PieceJob> queue;
    std::mutex queue_mutex;
    std::condition_variable job_ready;
    std::condition_variable slot_ready;
    bool flush_done = false;
    bool slot_busy[2] = {false, false};
    std::string worker_error;
    cudaEvent_t packed[2] = {};
    struct PackedEventOwner {
        cudaEvent_t* events;
        ~PackedEventOwner() {
            for (int half = 0; half < 2; ++half) {
                if (events[half]) (void)cudaEventDestroy(events[half]);
            }
        }
    } packed_event_owner{packed};
    for (int half = 0; half < 2; ++half) {
        cuda_check(cudaEventCreateWithFlags(&packed[half],
                                            cudaEventDisableTiming),
                   "cudaEventCreate(pair-group piece packed)");
    }
    std::thread worker([&]() {
        for (;;) {
            PieceJob job{};
            {
                std::unique_lock<std::mutex> lock(queue_mutex);
                job_ready.wait(lock, [&]() {
                    return flush_done || !queue.empty();
                });
                if (queue.empty()) return;
                job = queue.front();
                queue.pop_front();
            }
            uint8_t* host_piece = nullptr;
            cudaError_t status = cudaSuccess;
            if (context->pgroup_piece_pinned) {
                status = pinned_host_alloc(
                    reinterpret_cast<void**>(&host_piece),
                    static_cast<size_t>(job.bytes), pin_mode, thp_enabled,
                    pop_threads, &context->pinned_alloc_ledger);
            } else {
                host_piece = static_cast<uint8_t*>(
                    std::malloc(static_cast<size_t>(job.bytes)));
                if (!host_piece) status = cudaErrorMemoryAllocation;
            }
            if (status == cudaSuccess) {
                status = cudaStreamWaitEvent(context->copy_stream,
                                             packed[job.slot], 0);
            }
            if (status == cudaSuccess) {
                status = cudaMemcpyAsync(
                    host_piece,
                    piece_encoded +
                        static_cast<uint64_t>(job.slot) * piece_capacity,
                    job.bytes, cudaMemcpyDeviceToHost, context->copy_stream);
            }
            if (status == cudaSuccess) {
                status = cudaStreamSynchronize(context->copy_stream);
            }
            // The pointer becomes context-owned only after the transfer has
            // completed and it is published in `pgroup_piece_host`.  A failed
            // event wait/copy/synchronization therefore still leaves it owned
            // by this worker.  Releasing it here is also important for the
            // registered path: `cudaFreeHost` is not a valid deallocator for
            // its mmap-backed mappings.
            if (status != cudaSuccess && host_piece) {
                if (context->pgroup_piece_pinned) {
                    (void)pinned_host_free(host_piece);
                } else {
                    std::free(host_piece);
                }
                host_piece = nullptr;
            }
            {
                std::lock_guard<std::mutex> lock(queue_mutex);
                if (status != cudaSuccess) {
                    if (worker_error.empty()) {
                        worker_error = cudaGetErrorString(status);
                    }
                } else {
                    context->pgroup_piece_host[job.index] = host_piece;
                }
                slot_busy[job.slot] = false;
            }
            slot_ready.notify_all();
        }
    });
    auto join_worker = [&]() {
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            flush_done = true;
        }
        job_ready.notify_all();
        if (worker.joinable()) worker.join();
    };
    try {
    for (int64_t block = 0; block < count; ++block) {
        const int slot = static_cast<int>(block & 1);
        const int execution_span = static_cast<int>(
            int8dfk::native::lblock_execution_span_unchecked(
                shape.naux, span, block));
        const uint64_t frame_bytes = checked_mul(
            checked_mul(static_cast<uint64_t>(kResidentDigitCount),
                        static_cast<uint64_t>(group_pairs),
                        "pair-group frame plane pairs"),
            static_cast<uint64_t>(execution_span),
            "pair-group frame bytes");
        {
            std::unique_lock<std::mutex> lock(queue_mutex);
            slot_ready.wait(lock, [&]() {
                return !slot_busy[slot] || !worker_error.empty();
            });
            if (!worker_error.empty()) {
                throw StatusError(INT8DFK_STATUS_INTERNAL, worker_error);
            }
            slot_busy[slot] = true;
        }
        const int gather_status = int8dfk_sm100_gather_digit_lblock(
            reinterpret_cast<uint64_t>(context->compute_stream),
            group_digits, piece_raw, group_pairs, row_stride,
            block * span, execution_span, kResidentDigitCount);
        cuda_check(static_cast<cudaError_t>(gather_status),
                   "sm100 gather pair-group piece");
        uint64_t exact = 0;
        const int analyze_status = int8dfk_sm100_zc32_analyze(
            reinterpret_cast<uint64_t>(context->compute_stream),
            reinterpret_cast<const uint8_t*>(piece_raw), frame_bytes,
            workspace, workspace_bytes, &exact);
        cuda_check(static_cast<cudaError_t>(analyze_status),
                   "sm100 ZC32 analyze pair-group piece");
        if (exact < 32 || exact > piece_capacity) {
            invalid_state("native ZC32 analyzer produced an invalid piece size");
        }
        const int pack_status = int8dfk_sm100_zc32_pack_analyzed_exact(
            reinterpret_cast<uint64_t>(context->compute_stream),
            reinterpret_cast<const uint8_t*>(piece_raw), frame_bytes,
            piece_encoded + static_cast<uint64_t>(slot) * piece_capacity,
            piece_capacity, workspace, workspace_bytes, exact);
        cuda_check(static_cast<cudaError_t>(pack_status),
                   "sm100 ZC32 pack pair-group piece");
        cuda_check(cudaEventRecord(packed[slot], context->compute_stream),
                   "cudaEventRecord(pair-group piece packed)");
        const size_t index = static_cast<size_t>(
            block * context->pgroup_count + group_index);
        context->pgroup_piece_bytes[index] = exact;


        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            queue.push_back(PieceJob{slot, exact, index});
        }
        job_ready.notify_one();
        context->pgroup_piece_total_bytes = checked_add(
            context->pgroup_piece_total_bytes, exact,
            "pair-group piece total bytes");
        ++context->zc32_encode_calls;
    }
    } catch (...) {
        join_worker();
        throw;
    }
    join_worker();
    if (!worker_error.empty()) {
        throw StatusError(INT8DFK_STATUS_INTERNAL, worker_error);
    }
}

void build_lblock_stream_storage(int8dfk_context* context,
                                 const DenseBuildShape& shape,
                                 const int8_t* raw_digits,
                                 int span, bool resident) {
    const int64_t row_stride = static_cast<int64_t>(shape.digit_row_stride);
    const int64_t pair_count = static_cast<int64_t>(shape.solve_pair_count);
    if (span <= 0 || (span % int8dfk::native::kKernelAoAlignment) != 0 ||
            row_stride != int8dfk::native::compact_lblock_rows_unchecked(
                shape.naux) || pair_count <= 0) {
        invalid_state("native L-block streaming has inconsistent compact rows");
    }
    const int64_t count = int8dfk::native::lblock_count_for_span(
        shape.naux, span);
    const uint64_t raw_block_bytes = checked_mul(
        checked_mul(static_cast<uint64_t>(kResidentDigitCount),
                    static_cast<uint64_t>(pair_count), "L-block plane pairs"),
        static_cast<uint64_t>(span), "L-block raw bytes");
    const uint64_t maximum =
        int8dfk_sm100_zc32_max_encoded_bytes(raw_block_bytes);
    const uint64_t workspace_bytes =
        int8dfk_sm100_zc32_encode_workspace_bytes(raw_block_bytes);
    if (!maximum || !workspace_bytes) {
        unsupported("native ZC32 L-block size exceeds the AOT codec limits");
    }
    const auto thp_probe = context->config_find("INT8_TRIL_THP");
    const auto pop_probe = context->config_find("INT8_TRIL_POP_THREADS");
    const auto pin_probe = context->config_find("INT8_TRIL_PIN_ALLOC");
    const bool thp_enabled = thp_probe != context->config.end() &&
        thp_probe->second.value == "1";
    const int pop_threads = pop_probe == context->config.end()
        ? 4 : std::atoi(pop_probe->second.value.c_str());
    const std::string pin_mode = pin_probe == context->config.end()
        ? "registered-huge" : pin_probe->second.value;
    uint64_t host_budget_bytes = UINT64_MAX;
    bool host_budget_requested = false;
    const auto host_budget_it =
        context->config_find("INT8_TRIL_HOST_GB");
    if (!resident && host_budget_it != context->config.end() &&
            !host_budget_it->second.value.empty()) {
        const std::string& value = host_budget_it->second.value;
        char* end = nullptr;
        errno = 0;
        const double gb = std::strtod(value.c_str(), &end);
        if (errno || end == value.c_str() || *end != '\0' ||
                !std::isfinite(gb) || gb < 0.0 ||
                gb > static_cast<double>(UINT64_MAX) / 1.0e9) {
            invalid("native L-block host budget must be a non-negative "
                    "finite GB value");
        }
        host_budget_requested = true;
        host_budget_bytes = static_cast<uint64_t>(gb * 1.0e9);
    }

    int8_t* block_raw = nullptr;
    void* workspace = nullptr;
    uint8_t* block_encoded = nullptr;
    context->lblock_resident = resident;
    context->lblock_host.assign(resident ? 0 : static_cast<size_t>(count),
                                {});
    context->lblock_device.assign(resident ? static_cast<size_t>(count) : 0, nullptr);
    context->lblock_bytes.assign(static_cast<size_t>(count), 0);
    context->lblock_raw_spans.assign(static_cast<size_t>(count), 0);
    context->lblock_raw_bytes.assign(static_cast<size_t>(count), 0);
    context->lblock_disk_offsets.assign(
        static_cast<size_t>(count), kNoLblockDiskOffset);
    context->lblock_disk_io_bytes.assign(static_cast<size_t>(count), 0);
    context->lblock_disk_crc32.assign(static_cast<size_t>(count), 0);
    context->lblock_frame_read_receipts.assign(
        static_cast<size_t>(count), {});
    context->lblock_disk_bytes = 0;
    try {
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&block_raw), raw_block_bytes,
                       context->memory_pool, context->compute_stream),
                   "cudaMallocFromPoolAsync(L-block gather scratch)");
        cuda_check(cudaMallocFromPoolAsync(
                       &workspace, workspace_bytes, context->memory_pool,
                       context->compute_stream),
                   "cudaMallocFromPoolAsync(L-block encode workspace)");
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&block_encoded), maximum,
                       context->memory_pool, context->compute_stream),
                   "cudaMallocFromPoolAsync(L-block encode output)");
        uint64_t total = 0;
        uint64_t pinned_total = 0;
        uint64_t disk_total = 0;
        for (int64_t block = 0; block < count; ++block) {
            const int64_t l_begin = block * static_cast<int64_t>(span);
            const int valid = static_cast<int>(std::min<int64_t>(
                span, shape.naux - l_begin));
            const int execution_span = int8dfk::native::align_kernel_width(
                valid, int8dfk::native::kKernelAoAlignment,
                "L-block execution span exceeds int32");
            const uint64_t frame_raw_bytes = checked_mul(
                checked_mul(static_cast<uint64_t>(kResidentDigitCount),
                            static_cast<uint64_t>(pair_count),
                            "L-block frame plane pairs"),
                static_cast<uint64_t>(execution_span),
                "L-block frame raw bytes");
            context->lblock_raw_spans[static_cast<size_t>(block)] =
                execution_span;
            context->lblock_raw_bytes[static_cast<size_t>(block)] =
                frame_raw_bytes;
            const int gather_status = int8dfk_sm100_gather_digit_lblock(
                reinterpret_cast<uint64_t>(context->compute_stream),
                raw_digits, block_raw, pair_count, row_stride,
                l_begin, execution_span, kResidentDigitCount);
            cuda_check(static_cast<cudaError_t>(gather_status),
                       "sm100 gather digit L-block");
            uint64_t exact = 0;
            const int analyze_status = int8dfk_sm100_zc32_analyze(
                reinterpret_cast<uint64_t>(context->compute_stream),
                reinterpret_cast<const uint8_t*>(block_raw), frame_raw_bytes,
                workspace, workspace_bytes, &exact);
            cuda_check(static_cast<cudaError_t>(analyze_status),
                       "sm100 ZC32 analyze L-block");
            if (exact < 32 || exact > maximum) {
                invalid_state("native ZC32 analyzer produced an invalid L-block size");
            }
            const int pack_status = int8dfk_sm100_zc32_pack_analyzed_exact(
                reinterpret_cast<uint64_t>(context->compute_stream),
                reinterpret_cast<const uint8_t*>(block_raw), frame_raw_bytes,
                block_encoded, maximum, workspace, workspace_bytes, exact);
            cuda_check(static_cast<cudaError_t>(pack_status),
                       "sm100 ZC32 pack L-block");
            context->lblock_bytes[static_cast<size_t>(block)] = exact;
            if (resident) {
                uint8_t* device_block = nullptr;
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&device_block), exact,
                               context->memory_pool, context->compute_stream),
                           "cudaMallocFromPoolAsync(L-block ZC32 device payload)");
                context->lblock_device[static_cast<size_t>(block)] = device_block;
                cuda_check(cudaMemcpyAsync(device_block, block_encoded, exact,
                                           cudaMemcpyDeviceToDevice,
                                           context->compute_stream),
                           "cudaMemcpyAsync(L-block ZC32 to device storage)");
            } else if (host_budget_requested &&
                       (pinned_total > host_budget_bytes ||
                        exact > host_budget_bytes - pinned_total)) {
                if (context->disk_fd < 0) {
                    initialize_lblock_disk_storage(context, maximum);
                }
                write_lblock_disk_frame(
                    context, block, block_encoded, exact,
                    context->compute_stream);
                disk_total = checked_add(
                    disk_total, exact, "L-block disk total bytes");
            } else {
                uint8_t* host_block = nullptr;
                cuda_check(pinned_host_alloc(
                               reinterpret_cast<void**>(&host_block),
                               exact, pin_mode, thp_enabled, pop_threads,
                               &context->pinned_alloc_ledger),
                           "pinned_host_alloc(L-block ZC32 payload)");
                context->lblock_host[static_cast<size_t>(block)] =
                    {{host_block, exact}};
                cuda_check(cudaMemcpyAsync(host_block, block_encoded, exact,
                                           cudaMemcpyDeviceToHost,
                                           context->compute_stream),
                           "cudaMemcpyAsync(L-block ZC32 to pinned storage)");
                pinned_total = checked_add(
                    pinned_total, exact, "L-block pinned total bytes");
            }
            cuda_check(cudaStreamSynchronize(context->compute_stream),
                       "cudaStreamSynchronize(L-block ZC32 encode)");
            total = checked_add(total, exact, "L-block ZC32 total bytes");
            context->lblock_max_encoded_bytes =
                std::max(context->lblock_max_encoded_bytes, exact);
            ++context->zc32_encode_calls;
        }
        context->lblock_host_bytes = total;
        context->lblock_disk_bytes = disk_total;
        context->lblock_raw_block_bytes = raw_block_bytes;
        context->lblock_span = span;
        context->lblock_count = count;
        context->lblock_pair_count = pair_count;
        context->lblock_naux = shape.naux;
        if (disk_total) finish_lblock_disk_storage(context);
        // Keep scratch release in the transaction.  cudaFreeAsync and the
        // stream drain can fail too; leaving them after the try used to skip
        // the local/context cleanup path on precisely that failure.
        cuda_check(cudaFreeAsync(block_encoded, context->compute_stream),
                   "cudaFreeAsync(L-block encode output)");
        block_encoded = nullptr;
        cuda_check(cudaFreeAsync(workspace, context->compute_stream),
                   "cudaFreeAsync(L-block encode workspace)");
        workspace = nullptr;
        cuda_check(cudaFreeAsync(block_raw, context->compute_stream),
                   "cudaFreeAsync(L-block gather scratch)");
        block_raw = nullptr;
        cuda_check(cudaStreamSynchronize(context->compute_stream),
                   "cudaStreamSynchronize(L-block scratch release)");
    } catch (...) {
        (void)cudaStreamSynchronize(context->compute_stream);
        if (block_encoded) (void)cudaFree(block_encoded);
        if (workspace) (void)cudaFree(workspace);
        if (block_raw) (void)cudaFree(block_raw);
        // This covers a completed frame publication followed by a failed
        // scratch-release drain as well as ordinary build failures.
        rollback_uncommitted_lblock_storage(context);
        discard_pgroup_piece_disk(context);
        throw;
    }
}


void build_lblock_storage_from_pgroups(
        int8dfk_context* context, const DenseBuildShape& shape,
        const int* blkid_device, const double* cprov, const double* cl,
        int span, bool resident, const int* screen_rows,
        const int* screen_columns, const int* pair_rank, double* rowmax,
        uint64_t* temporary_high_water, const int8_t* raw_tail,
        int64_t tail_group) {
    const int64_t pair_count = static_cast<int64_t>(shape.solve_pair_count);
    const int64_t count = int8dfk::native::lblock_count_for_span(
        shape.naux, span);
    const int64_t groups = context->pgroup_count;
    if (groups <= 0 || span <= 0 || pair_count <= 0) {
        invalid_state("native pair-group assembly has no plan");
    }
    const auto mode_it = context->config_find("INT8_ZC32_KERNEL");
    if (mode_it == context->config.end()) {
        invalid("native config is missing INT8_ZC32_KERNEL");
    }
    const int zc32_mode = mode_it->second.value == "v1" ? 0 :
        mode_it->second.value == "v4" ? 1 : 2;
    const uint64_t raw_block_bytes = checked_mul(
        checked_mul(static_cast<uint64_t>(kResidentDigitCount),
                    static_cast<uint64_t>(pair_count), "L-block plane pairs"),
        static_cast<uint64_t>(span), "L-block raw bytes");
    const uint64_t piece_raw_bytes = checked_mul(
        checked_mul(static_cast<uint64_t>(kResidentDigitCount),
                    static_cast<uint64_t>(context->pgroup_max_pairs),
                    "pair-group piece plane pairs"),
        static_cast<uint64_t>(span), "pair-group piece bytes");
    const uint64_t maximum =
        int8dfk_sm100_zc32_max_encoded_bytes(raw_block_bytes);
    const uint64_t workspace_bytes =
        int8dfk_sm100_zc32_encode_workspace_bytes(raw_block_bytes);
    if (!maximum || !workspace_bytes) {
        unsupported("native ZC32 L-block size exceeds the AOT codec limits");
    }
    uint64_t staging_bytes = 0;
    for (size_t index = 0; index < context->pgroup_piece_bytes.size(); ++index) {
        // Device-resident provisional pieces decode in place and need no H2D
        // staging.  Host and temporary-disk pieces share the existing
        // double-buffered copy path.
        if (index < context->pgroup_piece_device.size() &&
                context->pgroup_piece_device[index]) {
            continue;
        }
        staging_bytes = std::max(staging_bytes,
                                 context->pgroup_piece_bytes[index]);
    }
    const auto thp_probe = context->config_find("INT8_TRIL_THP");
    const auto pop_probe = context->config_find("INT8_TRIL_POP_THREADS");
    const auto pin_probe = context->config_find("INT8_TRIL_PIN_ALLOC");
    const bool thp_enabled = thp_probe != context->config.end() &&
        thp_probe->second.value == "1";
    const int pop_threads = pop_probe == context->config.end()
        ? 4 : std::atoi(pop_probe->second.value.c_str());
    const std::string pin_mode = pin_probe == context->config.end()
        ? "registered-huge" : pin_probe->second.value;
    const auto store_async_probe = context->config_find(
        "INT8_NATIVE_LBLOCK_STORE_ASYNC");
    const bool store_async = !resident &&
        store_async_probe != context->config.end() &&
        store_async_probe->second.value == "1";
    int store_nbuf = 1;
    if (store_async) {
        const auto store_nbuf_it = context->config_find(
            "INT8_NATIVE_LBLOCK_STORE_NBUF");
        if (store_nbuf_it == context->config.end()) {
            invalid("native config is missing INT8_NATIVE_LBLOCK_STORE_NBUF");
        }
        store_nbuf = std::atoi(store_nbuf_it->second.value.c_str());
        if (store_nbuf < 1 || store_nbuf > 8) {
            invalid("INT8_NATIVE_LBLOCK_STORE_NBUF must be between 1 and 8");
        }
    }

    uint64_t host_budget_bytes = UINT64_MAX;
    bool host_budget_requested = false;
    const auto host_budget_it = context->config_find("INT8_TRIL_HOST_GB");
    if (!resident && host_budget_it != context->config.end() &&
            !host_budget_it->second.value.empty()) {
        const std::string& value = host_budget_it->second.value;
        char* end = nullptr;
        errno = 0;
        const double gb = std::strtod(value.c_str(), &end);
        if (errno || end == value.c_str() || *end != '\0' ||
                !std::isfinite(gb) || gb < 0.0 ||
                gb > static_cast<double>(UINT64_MAX) / 1.0e9) {
            invalid("native pair-group host budget must be a non-negative "
                    "finite GB value");
        }
        host_budget_requested = true;
        host_budget_bytes = static_cast<uint64_t>(gb * 1.0e9);
    }

    cudaEvent_t stage_ready[2] = {};
    cudaEvent_t stage_used[2] = {};
    std::vector<cudaEvent_t> store_packed(
        static_cast<size_t>(store_nbuf), nullptr);
    cudaStream_t store_stream = nullptr;
    int8_t* block_raw = nullptr;
    int8_t* piece_raw = nullptr;
    uint8_t* staging = nullptr;
    void* workspace = nullptr;
    uint8_t* block_encoded = nullptr;
    // Pointers removed from `pgroup_piece_host` remain owned here until their
    // final L-block segment vector is published.  This closes the exception
    // window between reuse extraction and a failed renorm/encode/copy.
    std::vector<int8dfk_context::HostSegment> pending_host;
    struct StoreJob {
        int slot = 0;
        int64_t block = -1;
        uint64_t exact = 0;
        bool disk = false;
        std::vector<int8dfk_context::HostSegment> reusable;
        StoreJob() = default;
        StoreJob(const StoreJob&) = delete;
        StoreJob& operator=(const StoreJob&) = delete;
        StoreJob(StoreJob&& other) noexcept
            : slot(other.slot), block(other.block), exact(other.exact),
              disk(other.disk) {
            reusable.swap(other.reusable);
        }
        StoreJob& operator=(StoreJob&& other) noexcept {
            if (this != &other) {
                release_owned_segments();
                slot = other.slot;
                block = other.block;
                exact = other.exact;
                disk = other.disk;
                reusable.swap(other.reusable);
            }
            return *this;
        }
        ~StoreJob() { release_owned_segments(); }
        void release_owned_segments() noexcept {
            for (auto& segment : reusable) {
                if (segment.pointer) {
                    (void)pinned_host_free(segment.pointer);
                    segment.pointer = nullptr;
                }
            }
            reusable.clear();
        }
        void disarm_owned_segments() noexcept {
            for (auto& segment : reusable) segment.pointer = nullptr;
            reusable.clear();
        }
    };
    std::deque<StoreJob> store_queue;
    std::mutex store_mutex;
    std::condition_variable store_ready;
    std::condition_variable store_slot_ready;
    bool store_done = false;
    std::vector<uint8_t> store_slot_busy(
        static_cast<size_t>(store_nbuf), 0);
    std::exception_ptr store_error;
    std::thread store_worker;
    const auto stop_store_worker = [&]() noexcept {
        if (!store_worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(store_mutex);
            store_done = true;
        }
        store_ready.notify_all();
        store_slot_ready.notify_all();
        store_worker.join();
        // A failed worker can leave jobs it never dequeued.  StoreJob owns
        // their pinned segments, so swapping the queue into this local makes
        // shutdown release every abandoned owner before the outer catch can
        // discard the pgroup vectors.
        std::deque<StoreJob> abandoned;
        {
            std::lock_guard<std::mutex> lock(store_mutex);
            abandoned.swap(store_queue);
            std::fill(store_slot_busy.begin(), store_slot_busy.end(), 0);
        }
    };
    context->lblock_resident = resident;
    context->lblock_host.assign(resident ? 0 : static_cast<size_t>(count),
                                {});
    context->lblock_device.assign(resident ? static_cast<size_t>(count) : 0, nullptr);
    context->lblock_bytes.assign(static_cast<size_t>(count), 0);
    context->lblock_raw_spans.assign(static_cast<size_t>(count), 0);
    context->lblock_raw_bytes.assign(static_cast<size_t>(count), 0);
    context->lblock_disk_offsets.assign(
        static_cast<size_t>(count), kNoLblockDiskOffset);
    context->lblock_disk_io_bytes.assign(static_cast<size_t>(count), 0);
    context->lblock_disk_crc32.assign(static_cast<size_t>(count), 0);
    context->lblock_frame_read_receipts.assign(
        static_cast<size_t>(count), {});
    context->lblock_disk_bytes = 0;
    try {
        for (int half = 0; half < 2; ++half) {
            cuda_check(cudaEventCreateWithFlags(&stage_ready[half],
                                                cudaEventDisableTiming),
                       "cudaEventCreate(pair-group staging ready)");
            cuda_check(cudaEventCreateWithFlags(&stage_used[half],
                                                cudaEventDisableTiming),
                       "cudaEventCreate(pair-group staging used)");

            cuda_check(cudaEventRecord(stage_used[half],
                                       context->compute_stream),
                       "cudaEventRecord(pair-group staging prime)");
        }
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&block_raw), raw_block_bytes,
                       context->memory_pool, context->compute_stream),
                   "cudaMallocFromPoolAsync(pair-group block assembly)");
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&piece_raw), piece_raw_bytes,
                       context->memory_pool, context->compute_stream),
                   "cudaMallocFromPoolAsync(pair-group piece decode)");
        if (staging_bytes) {


            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&staging),
                           checked_mul(2, staging_bytes,
                                       "pair-group H2D staging bytes"),
                           context->memory_pool, context->compute_stream),
                       "cudaMallocFromPoolAsync(pair-group piece H2D staging)");
        }
        cuda_check(cudaMallocFromPoolAsync(
                       &workspace, workspace_bytes, context->memory_pool,
                       context->compute_stream),
                   "cudaMallocFromPoolAsync(L-block encode workspace)");
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&block_encoded),
                       checked_mul(static_cast<uint64_t>(store_nbuf), maximum,
                                   "pair-group L-block encode output slots"),
                       context->memory_pool, context->compute_stream),
                   "cudaMallocFromPoolAsync(L-block encode output)");
        if (store_async) {
            cuda_check(cudaStreamCreateWithFlags(
                           &store_stream, cudaStreamNonBlocking),
                       "cudaStreamCreate(L-block store worker)");
            for (int slot = 0; slot < store_nbuf; ++slot) {
                cuda_check(cudaEventCreateWithFlags(
                               &store_packed[slot], cudaEventDisableTiming),
                           "cudaEventCreate(L-block store packed)");
            }
        }
        if (temporary_high_water) {
            uint64_t live = checked_add(raw_block_bytes, piece_raw_bytes,
                                        "pair-group assembly temporary");
            live = checked_add(live, staging_bytes,
                               "pair-group assembly temporary");
            live = checked_add(live, workspace_bytes,
                               "pair-group assembly temporary");
            live = checked_add(
                live,
                checked_mul(static_cast<uint64_t>(store_nbuf), maximum,
                            "L-block encode output high water"),
                               "pair-group assembly temporary");

            *temporary_high_water = std::max(*temporary_high_water, live);
        }
        cuda_check(cudaMemsetAsync(rowmax, 0,
                                   static_cast<size_t>(shape.nao) *
                                       sizeof(double),
                                   context->compute_stream),
                   "cudaMemsetAsync(pair-block rowmax accumulator)");
        uint64_t total = 0;
        uint64_t pinned_total = 0;
        uint64_t disk_total = 0;
        if (store_async) {
            context->lblock_store_async_engaged = true;
            context->lblock_store_async_slots =
                static_cast<uint64_t>(store_nbuf);
            store_worker = std::thread([&]() {
                try {
                    cuda_check(cudaSetDevice(context->device),
                               "cudaSetDevice(L-block store worker)");
                } catch (...) {
                    std::lock_guard<std::mutex> lock(store_mutex);
                    store_error = std::current_exception();
                    store_slot_ready.notify_all();
                    return;
                }
                for (;;) {
                    StoreJob job;
                    {
                        std::unique_lock<std::mutex> lock(store_mutex);
                        store_ready.wait(lock, [&]() {
                            return store_done || !store_queue.empty();
                        });
                        if (store_queue.empty()) return;
                        job = std::move(store_queue.front());
                        store_queue.pop_front();
                    }
                    bool skip = false;
                    {
                        std::lock_guard<std::mutex> lock(store_mutex);
                        skip = static_cast<bool>(store_error);
                    }
                    if (!skip) {
                        try {
                            const uint8_t* encoded = block_encoded +
                                static_cast<uint64_t>(job.slot) * maximum;
                            if (job.disk) {
                                if (context->disk_fd < 0) {
                                    initialize_lblock_disk_storage(
                                        context, maximum);
                                }
                                cuda_check(cudaStreamWaitEvent(
                                               store_stream,
                                               store_packed[job.slot], 0),
                                           "cudaStreamWaitEvent(L-block disk store)");
                                write_lblock_disk_frame(
                                    context, job.block, encoded, job.exact,
                                    store_stream);
                                job.release_owned_segments();
                            } else {
                                std::vector<int8dfk_context::HostSegment>
                                    placed;
                                uint64_t offset = 0;
                                for (auto& segment : job.reusable) {
                                    if (offset >= job.exact) {
                                        (void)pinned_host_free(
                                            segment.pointer);
                                        segment.pointer = nullptr;
                                        continue;
                                    }
                                    const uint64_t take = std::min<uint64_t>(
                                        segment.bytes, job.exact - offset);
                                    placed.push_back(
                                        {segment.pointer, take});
                                    offset += take;
                                }
                                if (offset < job.exact) {
                                    const uint64_t tail_bytes =
                                        job.exact - offset;
                                    // Reserve a null RAII owner before the
                                    // allocation.  If allocation or the
                                    // following `placed` growth throws, the
                                    // job destructor still owns the tail.
                                    job.reusable.push_back(
                                        {nullptr, tail_bytes});
                                    auto& tail_owner = job.reusable.back();
                                    cuda_check(pinned_host_alloc(
                                                   reinterpret_cast<void**>(
                                                       &tail_owner.pointer),
                                                   tail_bytes,
                                                   pin_mode, thp_enabled,
                                                   pop_threads,
                                                   &context->pinned_alloc_ledger),
                                               "pinned_host_alloc(async "
                                               "L-block ZC32 tail)");
                                    placed.push_back(
                                        {tail_owner.pointer, tail_bytes});
                                }
                                cuda_check(cudaStreamWaitEvent(
                                               store_stream,
                                               store_packed[job.slot], 0),
                                           "cudaStreamWaitEvent(L-block "
                                           "pinned store)");
                                uint64_t written = 0;
                                for (const auto& segment : placed) {
                                    cuda_check(cudaMemcpyAsync(
                                                   segment.pointer,
                                                   encoded + written,
                                                   segment.bytes,
                                                   cudaMemcpyDeviceToHost,
                                                   store_stream),
                                               "cudaMemcpyAsync(async "
                                               "L-block pinned store)");
                                    written += segment.bytes;
                                }
                                if (written != job.exact) {
                                    invalid_state(
                                        "async L-block placement is short");
                                }
                                cuda_check(cudaStreamSynchronize(store_stream),
                                           "cudaStreamSynchronize(async "
                                           "L-block pinned store)");
                                context->lblock_host[
                                    static_cast<size_t>(job.block)] =
                                        std::move(placed);
                                job.disarm_owned_segments();
                            }
                        } catch (...) {
                            // A queued D2H may still address a segment that is
                            // owned by this job.  Quiesce before reclaiming it.
                            if (store_stream) {
                                (void)cudaStreamSynchronize(store_stream);
                            }
                            job.release_owned_segments();
                            std::lock_guard<std::mutex> lock(store_mutex);
                            if (!store_error) {
                                store_error = std::current_exception();
                            }
                        }
                    } else {
                        job.release_owned_segments();
                    }
                    {
                        std::lock_guard<std::mutex> lock(store_mutex);
                        store_slot_busy[job.slot] = false;
                    }
                    store_slot_ready.notify_all();
                }
            });
        }
        for (int64_t block = 0; block < count; ++block) {
            const int64_t l_begin = block * static_cast<int64_t>(span);
            const int valid = static_cast<int>(std::min<int64_t>(
                span, shape.naux - l_begin));
            const int execution_span = int8dfk::native::align_kernel_width(
                valid, int8dfk::native::kKernelAoAlignment,
                "pair-group L-block execution span exceeds int32");
            const uint64_t frame_raw_bytes = checked_mul(
                checked_mul(static_cast<uint64_t>(kResidentDigitCount),
                            static_cast<uint64_t>(pair_count),
                            "pair-group frame plane pairs"),
                static_cast<uint64_t>(execution_span),
                "pair-group frame raw bytes");
            context->lblock_raw_spans[static_cast<size_t>(block)] =
                execution_span;
            context->lblock_raw_bytes[static_cast<size_t>(block)] =
                frame_raw_bytes;
            const int store_slot = static_cast<int>(
                block % static_cast<int64_t>(store_nbuf));
            if (store_async) {
                const auto wait_begin = std::chrono::steady_clock::now();
                std::exception_ptr pending_error;
                {
                    std::unique_lock<std::mutex> lock(store_mutex);
                    store_slot_ready.wait(lock, [&]() {
                        return !store_slot_busy[store_slot] || store_error;
                    });
                    pending_error = store_error;
                }
                context->lblock_store_async_slot_wait_ns +=
                    static_cast<uint64_t>(std::chrono::duration_cast<
                        std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() -
                            wait_begin).count());
                if (pending_error) std::rethrow_exception(pending_error);
            }

            cuda_check(cudaMemsetAsync(block_raw, 0, frame_raw_bytes,
                                       context->compute_stream),
                       "cudaMemsetAsync(pair-group block assembly)");
            const auto scatter_group = [&](const int8_t* source,
                                           int64_t source_span,
                                           int64_t group_pairs,
                                           int64_t pair_begin,
                                           const char* label) {
                for (int plane = 0; plane < kResidentDigitCount; ++plane) {
                    const int8_t* plane_source = source +
                        static_cast<int64_t>(plane) * group_pairs *
                            source_span;
                    int8_t* plane_destination = block_raw +
                        (static_cast<int64_t>(plane) * pair_count +
                         pair_begin) * execution_span;
                    if (source_span == execution_span) {
                        cuda_check(cudaMemcpyAsync(
                                       plane_destination, plane_source,
                                       static_cast<size_t>(group_pairs) *
                                           execution_span,
                                       cudaMemcpyDeviceToDevice,
                                       context->compute_stream),
                                   label);
                    } else {
                        cuda_check(cudaMemcpy2DAsync(
                                       plane_destination, execution_span,
                                       plane_source, source_span,
                                       execution_span,
                                       static_cast<size_t>(group_pairs),
                                       cudaMemcpyDeviceToDevice,
                                       context->compute_stream),
                                   label);
                    }
                }
            };
            pending_host.clear();
            for (int64_t group = 0; group < groups; ++group) {
                const size_t index =
                    static_cast<size_t>(block * groups + group);
                const uint64_t bytes = context->pgroup_piece_bytes[index];
                const int64_t begin = context->pgroup_pair_begin[
                    static_cast<size_t>(group)];
                const int64_t group_pairs = context->pgroup_pair_begin[
                    static_cast<size_t>(group) + 1] - begin;
                const uint64_t decoded = checked_mul(
                    checked_mul(static_cast<uint64_t>(kResidentDigitCount),
                                static_cast<uint64_t>(group_pairs),
                                "pair-group piece plane pairs"),
                    static_cast<uint64_t>(execution_span),
                    "pair-group piece bytes");
                if (raw_tail && group == tail_group) {


                    const int gather_status = int8dfk_sm100_gather_digit_lblock(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        raw_tail, piece_raw, group_pairs,
                        static_cast<int64_t>(shape.digit_row_stride),
                        l_begin, execution_span, kResidentDigitCount);
                    cuda_check(static_cast<cudaError_t>(gather_status),
                               "sm100 gather pair-group raw tail");
                    scatter_group(piece_raw, execution_span, group_pairs,
                                  begin,
                                  "cudaMemcpyAsync(pair-group tail scatter)");
                    continue;
                }
                if (context->pgroup_piece_device[index]) {
                    // GPU-piece tier: the provisional compressed payload never
                    // leaves VRAM.  Decode directly from its exact allocation,
                    // scatter into the full L-block, then release it on the
                    // same stream after the scatter has consumed it.
                    const int decode_status = int8dfk_sm100_zc32_decode(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        context->pgroup_piece_device[index], bytes,
                        reinterpret_cast<uint8_t*>(piece_raw), decoded,
                        zc32_mode);
                    cuda_check(static_cast<cudaError_t>(decode_status),
                               "sm100 ZC32 decode device pair-group piece");
                    ++context->zc32_decode_calls;
                    scatter_group(
                        piece_raw, execution_span, group_pairs, begin,
                        "cudaMemcpyAsync(device pair-group scatter)");
                    cuda_check(cudaFreeAsync(
                                   context->pgroup_piece_device[index],
                                   context->compute_stream),
                               "cudaFreeAsync(device pair-group piece)");
                    context->pgroup_piece_device[index] = nullptr;
                    context->pgroup_piece_device_bytes -= std::min(
                        context->pgroup_piece_device_bytes, bytes);
                    context->pgroup_piece_total_bytes -= std::min(
                        context->pgroup_piece_total_bytes, bytes);
                    continue;
                }
                bool disk_piece = false;
                const uint8_t* host_piece_source =
                    context->pgroup_piece_host[index];
                if (index < context->pgroup_piece_disk_offsets.size() &&
                        context->pgroup_piece_disk_offsets[index] !=
                            kNoPgroupDiskOffset) {
                    // The temporary disk tier has one registered bounce slot;
                    // finish the previous DMA before reusing it for the next
                    // record.  This is only the out-of-core fallback, so the
                    // boundedness guarantee is more important than overlap.
                    cuda_check(cudaStreamSynchronize(context->copy_stream),
                               "cudaStreamSynchronize(pair-group disk H2D reuse)");
                    read_pgroup_piece_disk(context, index, bytes);
                    host_piece_source = static_cast<const uint8_t*>(
                        context->pgroup_disk_slot.data);
                    disk_piece = true;
                }


                const int half = static_cast<int>(group & 1);
                uint8_t* const slot = staging +
                    static_cast<int64_t>(half) * staging_bytes;
                cuda_check(cudaStreamWaitEvent(context->copy_stream,
                                               stage_used[half], 0),
                           "cudaStreamWaitEvent(pair-group staging reuse)");
                cuda_check(cudaMemcpyAsync(
                               slot, host_piece_source,
                               bytes, cudaMemcpyHostToDevice,
                               context->copy_stream),
                           "cudaMemcpyAsync(pair-group piece H2D)");
                cuda_check(cudaEventRecord(stage_ready[half],
                                           context->copy_stream),
                           "cudaEventRecord(pair-group staging ready)");
                cuda_check(cudaStreamWaitEvent(context->compute_stream,
                                               stage_ready[half], 0),
                           "cudaStreamWaitEvent(pair-group decode <- H2D)");
                const uint8_t* source = slot;
                const int decode_status = int8dfk_sm100_zc32_decode(
                    reinterpret_cast<uint64_t>(context->compute_stream),
                    source, bytes, reinterpret_cast<uint8_t*>(piece_raw),
                    decoded, zc32_mode);
                cuda_check(static_cast<cudaError_t>(decode_status),
                           "sm100 ZC32 decode pair-group piece");
                ++context->zc32_decode_calls;
                scatter_group(piece_raw, execution_span, group_pairs, begin,
                              "cudaMemcpyAsync(pair-group piece scatter)");
                cuda_check(cudaEventRecord(stage_used[half],
                                           context->compute_stream),
                           "cudaEventRecord(pair-group staging used)");


                if (resident) {
                    cuda_check(cudaStreamSynchronize(context->compute_stream),
                               "cudaStreamSynchronize(pair-group piece consume)");
                }
                if (resident) {

                    if (context->pgroup_piece_pinned) {
                        (void)pinned_host_free(
                            context->pgroup_piece_host[index]);
                    } else {
                        std::free(context->pgroup_piece_host[index]);
                    }
                    context->pgroup_piece_host[index] = nullptr;
                } else if (context->pgroup_piece_host[index]) {
                    if (context->pgroup_piece_pinned) {


                        pending_host.push_back(
                            {context->pgroup_piece_host[index], bytes});
                    } else {
                        std::free(context->pgroup_piece_host[index]);
                    }
                    context->pgroup_piece_host[index] = nullptr;
                }
                if (disk_piece) {
                    context->pgroup_piece_disk_bytes -= std::min(
                        context->pgroup_piece_disk_bytes, bytes);
                }
                context->pgroup_piece_total_bytes -= std::min(
                    context->pgroup_piece_total_bytes, bytes);
            }
            const int64_t l_end = std::min<int64_t>(shape.naux,
                                                    l_begin + execution_span);
            if (l_end > l_begin) {
                const int renorm_status = int8dfk_sm100_pb_renorm_block(
                    reinterpret_cast<uint64_t>(context->compute_stream),
                    block_raw, pair_count, execution_span,
                    kResidentDigitCount,
                    blkid_device, 0, cprov, cl, shape.naux, l_begin, l_end);
                cuda_check(static_cast<cudaError_t>(renorm_status),
                           "sm100 pair-block renormalise L-block");
                const int rowmax_status = int8dfk_sm100_pb_rowmax_from_digits(
                    reinterpret_cast<uint64_t>(context->compute_stream),
                    block_raw, cl, screen_rows, screen_columns, pair_rank,
                    rowmax, shape.naux, shape.nao,
                    static_cast<int64_t>(pair_count) * execution_span,
                    execution_span, l_begin,
                    l_end - l_begin, 1);
                cuda_check(static_cast<cudaError_t>(rowmax_status),
                           "sm100 pair-block rowmax L-block");
            }
            uint64_t exact = 0;
            const int analyze_status = int8dfk_sm100_zc32_analyze(
                reinterpret_cast<uint64_t>(context->compute_stream),
                reinterpret_cast<const uint8_t*>(block_raw), frame_raw_bytes,
                workspace, workspace_bytes, &exact);
            cuda_check(static_cast<cudaError_t>(analyze_status),
                       "sm100 ZC32 analyze L-block");
            if (exact < 32 || exact > maximum) {
                invalid_state("native ZC32 analyzer produced an invalid L-block size");
            }
            const int pack_status = int8dfk_sm100_zc32_pack_analyzed_exact(
                reinterpret_cast<uint64_t>(context->compute_stream),
                reinterpret_cast<const uint8_t*>(block_raw), frame_raw_bytes,
                block_encoded +
                    static_cast<uint64_t>(store_async ? store_slot : 0) *
                        maximum,
                maximum, workspace, workspace_bytes, exact);
            cuda_check(static_cast<cudaError_t>(pack_status),
                       "sm100 ZC32 pack L-block");
            if (store_async) {
                cuda_check(cudaEventRecord(store_packed[store_slot],
                                           context->compute_stream),
                           "cudaEventRecord(L-block store packed)");
            }
            context->lblock_bytes[static_cast<size_t>(block)] = exact;
            if (resident) {
                uint8_t* device_block = nullptr;
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&device_block), exact,
                               context->memory_pool, context->compute_stream),
                           "cudaMallocFromPoolAsync(L-block ZC32 device payload)");
                context->lblock_device[static_cast<size_t>(block)] = device_block;
                cuda_check(cudaMemcpyAsync(device_block, block_encoded, exact,
                                           cudaMemcpyDeviceToDevice,
                                           context->compute_stream),
                           "cudaMemcpyAsync(L-block ZC32 to device storage)");
            } else {
                const bool disk_target = host_budget_requested &&
                    (pinned_total > host_budget_bytes ||
                     exact > host_budget_bytes - pinned_total);
                if (disk_target) {
                    disk_total = checked_add(
                        disk_total, exact, "pair-group disk total bytes");
                } else {
                    pinned_total = checked_add(
                        pinned_total, exact,
                        "pair-group pinned total bytes");
                }
                if (store_async) {
                    // Move the raw pinned owners out before the potentially
                    // allocating deque insertion.  StoreJob's destructor then
                    // releases them if queue growth throws, rather than
                    // leaving `pending_host` as an untracked owner.
                    StoreJob job;
                    job.slot = store_slot;
                    job.block = block;
                    job.exact = exact;
                    job.disk = disk_target;
                    job.reusable.swap(pending_host);
                    {
                        std::lock_guard<std::mutex> lock(store_mutex);
                        store_queue.push_back(std::move(job));
                        // Only a successfully enqueued job owns this slot.
                        store_slot_busy[store_slot] = true;
                    }
                    ++context->lblock_store_async_jobs;
                    store_ready.notify_one();
                } else if (disk_target) {
                    if (context->disk_fd < 0) {
                        initialize_lblock_disk_storage(context, maximum);
                    }
                    write_lblock_disk_frame(
                        context, block, block_encoded, exact,
                        context->compute_stream);
                    // These are provisional piece allocations reused by the
                    // pinned tier.  A disk frame has already copied the final
                    // encoded bytes, so its pieces can be released immediately.
                    for (auto& segment : pending_host) {
                        if (segment.pointer) {
                            if (context->pgroup_piece_pinned) {
                                (void)pinned_host_free(segment.pointer);
                            } else {
                                std::free(segment.pointer);
                            }
                            segment.pointer = nullptr;
                        }
                    }
                    pending_host.clear();
                } else {
                    std::vector<int8dfk_context::HostSegment> placed;
                    uint64_t offset = 0;
                    for (auto& segment : pending_host) {
                        if (offset >= exact) {
                            continue;
                        }
                        const uint64_t take =
                            std::min<uint64_t>(segment.bytes, exact - offset);
                        placed.push_back({segment.pointer, take});
                        offset += take;
                    }
                    if (offset < exact) {
                        const uint64_t tail_bytes = exact - offset;
                        // `pending_host` remains the sole owner through all
                        // allocations, D2H submissions and publication.  Add
                        // the null owner before allocating the tail so neither
                        // a failed pin nor a failed `placed` growth leaks it.
                        pending_host.push_back({nullptr, tail_bytes});
                        auto& tail_owner = pending_host.back();
                        cuda_check(pinned_host_alloc(
                                       reinterpret_cast<void**>(&tail_owner.pointer),
                                       tail_bytes, pin_mode, thp_enabled,
                                       pop_threads,
                                       &context->pinned_alloc_ledger),
                                   "pinned_host_alloc(L-block ZC32 tail)");
                        placed.push_back({tail_owner.pointer, tail_bytes});
                    }
                    uint64_t written = 0;
                    for (const auto& segment : placed) {
                        cuda_check(cudaMemcpyAsync(
                                       segment.pointer,
                                       block_encoded + written,
                                       segment.bytes, cudaMemcpyDeviceToHost,
                                       context->compute_stream),
                                   "cudaMemcpyAsync(L-block ZC32 to pinned "
                                   "storage)");
                        written += segment.bytes;
                    }
                    context->lblock_host[static_cast<size_t>(block)] =
                        std::move(placed);
                    // Only the segment pointers consumed by the published
                    // exact frame transfer out.  Any surplus provisional
                    // segment is still owned here and can now be reclaimed.
                    uint64_t published = 0;
                    for (auto& segment : pending_host) {
                        if (!segment.pointer) continue;
                        if (published < exact) {
                            published += std::min<uint64_t>(
                                segment.bytes, exact - published);
                            segment.pointer = nullptr;
                        } else {
                            (void)pinned_host_free(segment.pointer);
                            segment.pointer = nullptr;
                        }
                    }
                    pending_host.clear();
                }
            }
            if (!store_async) {
                cuda_check(cudaStreamSynchronize(context->compute_stream),
                           "cudaStreamSynchronize(L-block ZC32 encode)");
            }
            total = checked_add(total, exact, "L-block ZC32 total bytes");
            context->lblock_max_encoded_bytes =
                std::max(context->lblock_max_encoded_bytes, exact);
            ++context->zc32_encode_calls;
        }
        stop_store_worker();
        if (store_error) std::rethrow_exception(store_error);
        context->lblock_host_bytes = total;
        context->lblock_disk_bytes = disk_total;
        context->lblock_raw_block_bytes = raw_block_bytes;
        context->lblock_span = span;
        context->lblock_count = count;
        context->lblock_pair_count = pair_count;
        context->lblock_naux = shape.naux;
        if (disk_total) finish_lblock_disk_storage(context);

        // The success epilogue remains inside this try: every cudaFreeAsync
        // and stream drain can surface an error after final L-block storage
        // was published.  Null each local immediately after its successful
        // enqueue so the catch owns exactly the still-live resources.
        cuda_check(cudaFreeAsync(block_encoded, context->compute_stream),
                   "cudaFreeAsync(L-block encode output)");
        block_encoded = nullptr;
        cuda_check(cudaFreeAsync(workspace, context->compute_stream),
                   "cudaFreeAsync(L-block encode workspace)");
        workspace = nullptr;
        if (staging) {
            cuda_check(cudaFreeAsync(staging, context->compute_stream),
                       "cudaFreeAsync(pair-group piece H2D staging)");
            staging = nullptr;
        }
        cuda_check(cudaFreeAsync(piece_raw, context->compute_stream),
                   "cudaFreeAsync(pair-group piece decode)");
        piece_raw = nullptr;
        cuda_check(cudaFreeAsync(block_raw, context->compute_stream),
                   "cudaFreeAsync(pair-group block assembly)");
        block_raw = nullptr;
        cuda_check(cudaStreamSynchronize(context->compute_stream),
                   "cudaStreamSynchronize(pair-group assembly release)");
        cuda_check(cudaStreamSynchronize(context->copy_stream),
                   "cudaStreamSynchronize(pair-group staging release)");
        if (store_stream) {
            cuda_check(cudaStreamSynchronize(store_stream),
                       "cudaStreamSynchronize(L-block store release)");
        }
        for (int half = 0; half < 2; ++half) {
            (void)cudaEventDestroy(stage_ready[half]);
            stage_ready[half] = nullptr;
            (void)cudaEventDestroy(stage_used[half]);
            stage_used[half] = nullptr;
        }
        for (auto& packed : store_packed) {
            if (packed) (void)cudaEventDestroy(packed);
            packed = nullptr;
        }
        if (store_stream) {
            (void)cudaStreamDestroy(store_stream);
            store_stream = nullptr;
        }
        discard_pgroup_piece_disk(context);
        context->pgroup_piece_host.clear();
        context->pgroup_piece_device.clear();
        context->pgroup_piece_bytes.clear();
        context->pgroup_piece_disk_offsets.clear();
        context->pgroup_piece_disk_io_bytes.clear();
    } catch (...) {
        stop_store_worker();
        (void)cudaStreamSynchronize(context->compute_stream);
        (void)cudaStreamSynchronize(context->copy_stream);
        if (store_stream) (void)cudaStreamSynchronize(store_stream);
        for (auto& segment : pending_host) {
            if (segment.pointer) (void)pinned_host_free(segment.pointer);
        }
        pending_host.clear();
        for (int half = 0; half < 2; ++half) {
            if (stage_ready[half]) (void)cudaEventDestroy(stage_ready[half]);
            if (stage_used[half]) (void)cudaEventDestroy(stage_used[half]);
        }
        for (auto& packed : store_packed) {
            if (packed) (void)cudaEventDestroy(packed);
        }
        if (store_stream) (void)cudaStreamDestroy(store_stream);
        if (block_encoded) (void)cudaFreeAsync(block_encoded, context->compute_stream);
        if (workspace) (void)cudaFreeAsync(workspace, context->compute_stream);
        if (staging) (void)cudaFreeAsync(staging, context->compute_stream);
        if (piece_raw) (void)cudaFreeAsync(piece_raw, context->compute_stream);
        if (block_raw) (void)cudaFreeAsync(block_raw, context->compute_stream);
        (void)cudaStreamSynchronize(context->compute_stream);
        // Both helpers are idempotent.  They reclaim final L-block storage
        // and any phase-1 tail that has not yet transferred into it, including
        // disk finalizer/bounce resources, before a direct retry starts.
        rollback_uncommitted_lblock_storage(context);
        rollback_provisional_pgroup_storage(context);
        throw;
    }
}


void lblock_ring_prepare(int8dfk_context* context) {
    if (context->lblock_nbuf) return;
    if (context->lblock_count <= 0 ||
            context->lblock_raw_spans.size() !=
                static_cast<size_t>(context->lblock_count) ||
            context->lblock_raw_bytes.size() !=
                static_cast<size_t>(context->lblock_count)) {
        invalid_state("native L-block variable-frame plan is incomplete");
    }


    const auto lblock_nbuf_it =
        context->config_find("INT8_NATIVE_LBLOCK_NBUF");
    const int requested =
        lblock_nbuf_it != context->config.end() &&
                std::atoi(lblock_nbuf_it->second.value.c_str()) > 0
            ? std::atoi(lblock_nbuf_it->second.value.c_str())
            : config_positive_int(context, "INT8_TRIL_NVCOMP_NBUF");
    const int base_nbuf = std::max(
        1, std::min<int>(requested, static_cast<int>(context->lblock_count)));
    int nbuf = base_nbuf;
    context->lblock_nbuf_requested = requested;
    context->lblock_nbuf_base = base_nbuf;
    const auto auto_it = context->config_find("INT8_NATIVE_LBLOCK_NBUF_AUTO");
    const bool auto_depth = auto_it != context->config.end() &&
        auto_it->second.value == "1";
    if (auto_depth) {
        const int maximum = std::max(
            base_nbuf, std::min<int>(
                config_positive_int(context, "INT8_NATIVE_LBLOCK_NBUF_MAX"),
                static_cast<int>(context->lblock_count)));
        const auto reserve_it = context->config_find(
            "INT8_NATIVE_LBLOCK_NBUF_RESERVE_GB");
        char* end = nullptr;
        errno = 0;
        const double reserve_gb = reserve_it == context->config.end() ? 1.0 :
            std::strtod(reserve_it->second.value.c_str(), &end);
        if (errno || end == reserve_it->second.value.c_str() || *end != '\0' ||
                !std::isfinite(reserve_gb) || reserve_gb < 0.0) {
            invalid("INT8_NATIVE_LBLOCK_NBUF_RESERVE_GB must be non-negative");
        }
        size_t free_bytes = 0, total_bytes = 0;
        cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes),
                   "cudaMemGetInfo(native L-block ring auto)");
        const uint64_t slot_bytes = checked_add(
            context->lblock_raw_block_bytes,
            context->lblock_resident ? 0 : context->lblock_max_encoded_bytes,
            "native L-block ring auto slot bytes");
        if (reserve_gb > static_cast<double>(std::numeric_limits<uint64_t>::max()) /
                1.0e9) {
            invalid("INT8_NATIVE_LBLOCK_NBUF_RESERVE_GB is too large");
        }
        const uint64_t reserve_bytes =
            static_cast<uint64_t>(reserve_gb * 1.0e9);
        // The base depth is mandatory but it still consumes actual free VRAM.
        // Optional slots are permitted only from what remains after charging
        // every mandatory slot and preserving the configured reserve.
        const uint64_t base_ring_bytes = checked_mul(
            static_cast<uint64_t>(base_nbuf), slot_bytes,
            "native L-block ring auto base bytes");
        uint64_t optional_free = static_cast<uint64_t>(free_bytes);
        optional_free = optional_free > base_ring_bytes
            ? optional_free - base_ring_bytes : 0;
        while (nbuf < maximum && optional_free > reserve_bytes &&
               slot_bytes <= optional_free - reserve_bytes) {
            ++nbuf;
            optional_free -= slot_bytes;
        }
        context->lblock_nbuf_auto_stop = nbuf == maximum ? "max" : "reserve";
    }
    context->lblock_ring_raw.assign(static_cast<size_t>(nbuf), nullptr);
    context->lblock_ring_comp.assign(static_cast<size_t>(nbuf), nullptr);
    context->lblock_ring_decode.assign(static_cast<size_t>(nbuf), nullptr);
    context->lblock_ring_ready.assign(static_cast<size_t>(nbuf), nullptr);
    context->lblock_ring_done.assign(static_cast<size_t>(nbuf), nullptr);
    context->lblock_ring_copied.assign(static_cast<size_t>(nbuf), nullptr);
    const size_t disk_slots_initial = context->disk_slots.size();
    const auto release_slot = [&](int slot) noexcept {
        if (context->lblock_ring_raw[slot]) (void)cudaFree(context->lblock_ring_raw[slot]);
        if (context->lblock_ring_comp[slot]) (void)cudaFree(context->lblock_ring_comp[slot]);
        if (context->lblock_ring_decode[slot]) (void)cudaStreamDestroy(context->lblock_ring_decode[slot]);
        if (context->lblock_ring_ready[slot]) (void)cudaEventDestroy(context->lblock_ring_ready[slot]);
        if (context->lblock_ring_done[slot]) (void)cudaEventDestroy(context->lblock_ring_done[slot]);
        if (context->lblock_ring_copied[slot]) (void)cudaEventDestroy(context->lblock_ring_copied[slot]);
        context->lblock_ring_raw[slot] = nullptr;
        context->lblock_ring_comp[slot] = nullptr;
        context->lblock_ring_decode[slot] = nullptr;
        context->lblock_ring_ready[slot] = nullptr;
        context->lblock_ring_done[slot] = nullptr;
        context->lblock_ring_copied[slot] = nullptr;
    };
    const auto release_added_disk_slots = [&]() noexcept {
        while (context->disk_slots.size() > disk_slots_initial) {
            DiskBounceSlot slot = context->disk_slots.back();
            context->disk_slots.pop_back();
            if (slot.copied) (void)cudaEventDestroy(slot.copied);
            if (slot.data) {
                (void)cudaHostUnregister(slot.data);
                std::free(slot.data);
            }
        }
        context->lblock_disk_pending.resize(disk_slots_initial);
    };
    const auto rollback_ring_prepare = [&]() noexcept {
        for (size_t slot = 0; slot < context->lblock_ring_raw.size(); ++slot) {
            release_slot(static_cast<int>(slot));
        }
        context->lblock_ring_raw.clear();
        context->lblock_ring_comp.clear();
        context->lblock_ring_decode.clear();
        context->lblock_ring_ready.clear();
        context->lblock_ring_done.clear();
        context->lblock_ring_copied.clear();
        release_added_disk_slots();
        context->lblock_nbuf = 0;
        context->lblock_issue = 0;
        context->lblock_use = 0;
        context->lblock_ring_bytes = 0;
    };
    if (context->lblock_disk_bytes) {
        if (context->disk_fd < 0 || context->disk_slots.empty() ||
                !context->disk_chunk_bytes) {
            invalid_state("native L-block disk ring has no bounce storage");
        }
        context->lblock_disk_pending.resize(
            std::max<size_t>(context->disk_slots.size(),
                             static_cast<size_t>(nbuf)));
        while (context->disk_slots.size() < static_cast<size_t>(nbuf)) {
            DiskBounceSlot disk_slot;
            bool disk_slot_registered = false;
            void* allocation = nullptr;
            try {
                const int status = ::posix_memalign(
                    &allocation, 4096,
                    static_cast<size_t>(context->disk_chunk_bytes));
                if (status != 0 || !allocation) {
                    errno = status ? status : ENOMEM;
                    disk_failure("posix_memalign(L-block runtime bounce)");
                }
                disk_slot.data = allocation;
                disk_slot.bytes = context->disk_chunk_bytes;
                cuda_check(cudaHostRegister(disk_slot.data, disk_slot.bytes,
                                            cudaHostRegisterPortable),
                           "cudaHostRegister(L-block runtime bounce)");
                disk_slot_registered = true;
                cuda_check(cudaEventCreateWithFlags(
                               &disk_slot.copied, cudaEventDisableTiming),
                           "cudaEventCreate(L-block runtime bounce)");
                context->disk_slots.push_back(disk_slot);
                disk_slot.data = nullptr;
                disk_slot.copied = nullptr;
                disk_slot_registered = false;
            } catch (...) {
                if (disk_slot.copied) {
                    (void)cudaEventDestroy(disk_slot.copied);
                }
                if (disk_slot.data) {
                    if (disk_slot_registered) {
                        (void)cudaHostUnregister(disk_slot.data);
                    }
                    std::free(disk_slot.data);
                }
                // A runtime bounce is an optional auto-depth resource.  Keep
                // the last fully constructed depth when an added registered
                // slot fails, exactly as for an added CUDA ring slot.
                if (auto_depth && context->disk_slots.size() >=
                        static_cast<size_t>(base_nbuf)) {
                    (void)cudaGetLastError();
                    nbuf = static_cast<int>(context->disk_slots.size());
                    context->lblock_nbuf_auto_stop = "allocation_failed";
                    context->lblock_ring_raw.resize(static_cast<size_t>(nbuf));
                    context->lblock_ring_comp.resize(static_cast<size_t>(nbuf));
                    context->lblock_ring_decode.resize(static_cast<size_t>(nbuf));
                    context->lblock_ring_ready.resize(static_cast<size_t>(nbuf));
                    context->lblock_ring_done.resize(static_cast<size_t>(nbuf));
                    context->lblock_ring_copied.resize(static_cast<size_t>(nbuf));
                    context->lblock_disk_pending.resize(static_cast<size_t>(nbuf));
                    break;
                }
                rollback_ring_prepare();
                throw;
            }
        }
    }
    for (int slot = 0; slot < nbuf; ++slot) {
        try {
            cuda_check(cudaMalloc(reinterpret_cast<void**>(&context->lblock_ring_raw[slot]),
                                  context->lblock_raw_block_bytes),
                       "cudaMalloc(L-block ring raw slot)");
            if (!context->lblock_resident) {
                cuda_check(cudaMalloc(reinterpret_cast<void**>(&context->lblock_ring_comp[slot]),
                                      context->lblock_max_encoded_bytes),
                           "cudaMalloc(L-block ring compressed slot)");
            }
            cuda_check(cudaStreamCreateWithFlags(&context->lblock_ring_decode[slot],
                                                 cudaStreamNonBlocking),
                       "cudaStreamCreate(L-block decode)");
            cuda_check(cudaEventCreateWithFlags(&context->lblock_ring_ready[slot], cudaEventDisableTiming),
                       "cudaEventCreate(L-block ready)");
            cuda_check(cudaEventCreateWithFlags(&context->lblock_ring_done[slot], cudaEventDisableTiming),
                       "cudaEventCreate(L-block done)");
            cuda_check(cudaEventCreateWithFlags(&context->lblock_ring_copied[slot], cudaEventDisableTiming),
                       "cudaEventCreate(L-block copied)");
        } catch (...) {
            release_slot(slot);
            if (!auto_depth || slot < base_nbuf) {
                rollback_ring_prepare();
                throw;
            }
            (void)cudaGetLastError();
            nbuf = slot;
            context->lblock_nbuf_auto_stop = "allocation_failed";
            context->lblock_ring_raw.resize(static_cast<size_t>(nbuf));
            context->lblock_ring_comp.resize(static_cast<size_t>(nbuf));
            context->lblock_ring_decode.resize(static_cast<size_t>(nbuf));
            context->lblock_ring_ready.resize(static_cast<size_t>(nbuf));
            context->lblock_ring_done.resize(static_cast<size_t>(nbuf));
            context->lblock_ring_copied.resize(static_cast<size_t>(nbuf));
            break;
        }
    }
    // Auto-depth may have been reduced by a CUDA allocation failure after the
    // runtime disk bounces were grown optimistically.  No read has been
    // submitted during ring construction, so release the unused registered
    // tails immediately and keep disk-ring ownership equal to effective NBUF.
    if (auto_depth && context->disk_slots.size() > static_cast<size_t>(nbuf)) {
        while (context->disk_slots.size() > static_cast<size_t>(nbuf) &&
                context->disk_slots.size() > disk_slots_initial) {
            DiskBounceSlot slot = context->disk_slots.back();
            context->disk_slots.pop_back();
            if (slot.copied) (void)cudaEventDestroy(slot.copied);
            if (slot.data) {
                (void)cudaHostUnregister(slot.data);
                std::free(slot.data);
            }
        }
        context->lblock_disk_pending.resize(static_cast<size_t>(nbuf));
    }
    context->lblock_nbuf = nbuf;
    context->lblock_issue = 0;
    context->lblock_use = 0;
    context->lblock_ring_bytes = checked_mul(
        static_cast<uint64_t>(nbuf),
        checked_add(context->lblock_raw_block_bytes,
                    context->lblock_resident
                        ? 0 : context->lblock_max_encoded_bytes,
                    "L-block ring slot bytes"),
        "L-block ring bytes");
    context->persistent_bytes = checked_add(
        context->persistent_bytes, context->lblock_ring_bytes,
        "L-block ring persistent bytes");
}


void materialize_lblock_digits(int8dfk_context* context, int8_t** out_digits) {
    const auto mode_it = context->config_find("INT8_ZC32_KERNEL");
    if (mode_it == context->config.end()) {
        invalid("native config is missing INT8_ZC32_KERNEL");
    }
    const int zc32_mode = mode_it->second.value == "v1" ? 0 :
        mode_it->second.value == "v4" ? 1 : 2;
    const int64_t span = context->lblock_span;
    const int64_t count = context->lblock_count;
    // Storage was compacted to one mandatory align128(naux) tail.  The old
    // fallback rebuilt it at `span * count`, silently promoting a scheduling
    // period back into every pair-row stride.  For a 513-row tensor scheduled
    // as 384+256 that meant allocating 640 rows but scattering as if 768 rows
    // existed.  Derive this consumer from the same shape primitive as setup.
    const int64_t row_stride =
        int8dfk::native::compact_lblock_rows_unchecked(
            context->lblock_naux);
    const auto materialized_shape =
        int8dfk::native::make_digit_triangle_storage_plan(
            context->lblock_naux,
            static_cast<uint64_t>(context->lblock_pair_count),
            kResidentDigitCount);
    if (row_stride <= 0 || materialized_shape.row_stride !=
            static_cast<uint64_t>(row_stride) ||
            materialized_shape.raw_bytes !=
            context->dense_b_digits_raw_bytes) {
        invalid_state(
            "L-block materialization disagrees with compact digit storage");
    }
    cudaStream_t stream = context->decode_stream;
    int8_t* full = nullptr;
    uint8_t* compressed = nullptr;
    int8_t* block = nullptr;
    try {
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&full),
                       context->dense_b_digits_raw_bytes,
                       context->memory_pool, stream),
                   "cudaMallocFromPoolAsync(L-block materialized digits)");
        cuda_check(cudaMemsetAsync(full, 0,
                                   context->dense_b_digits_raw_bytes, stream),
                   "cudaMemsetAsync(L-block materialized digits)");
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&compressed),
                       context->lblock_max_encoded_bytes,
                       context->memory_pool, stream),
                   "cudaMallocFromPoolAsync(L-block materialize staging)");
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&block),
                       context->lblock_raw_block_bytes,
                       context->memory_pool, stream),
                   "cudaMallocFromPoolAsync(L-block materialize decode)");
        for (int64_t index = 0; index < count; ++index) {
            const int execution_span = lblock_frame_execution_span(
                context, index);
            const uint64_t raw_bytes = lblock_frame_raw_bytes(context, index);
            const uint64_t bytes =
                context->lblock_bytes[static_cast<size_t>(index)];
            const uint8_t* source =
                context->lblock_resident
                    ? context->lblock_device[static_cast<size_t>(index)]
                    : compressed;
            if (!context->lblock_resident) {
                if (lblock_frame_is_disk(context, index)) {


                    if (!context->disk_slots.empty()) {
                        drain_lblock_disk_reads(context);
                        for (auto& ring_slot : context->disk_slots) {
                            if (ring_slot.active && ring_slot.copied) {
                                cuda_check(cudaEventSynchronize(ring_slot.copied),
                                           "cudaEventSynchronize(L-block materialize quiesce)");
                            }
                            ring_slot.active = false;
                        }
                    }
                    DiskBounceSlot& slot = context->disk_slots.front();
                    read_lblock_disk_frame(context, index, 0);
                    cuda_check(cudaMemcpyAsync(
                                   compressed, slot.data, bytes,
                                   cudaMemcpyHostToDevice, stream),
                               "cudaMemcpyAsync(L-block disk materialize H2D)");
                    cuda_check(cudaEventRecord(slot.copied, stream),
                               "cudaEventRecord(L-block disk materialize copied)");
                    slot.active = true;
                } else {
                    uint64_t offset = 0;
                    for (const auto& segment :
                             context->lblock_host[static_cast<size_t>(index)]) {
                        cuda_check(cudaMemcpyAsync(
                                       compressed + offset, segment.pointer,
                                       segment.bytes, cudaMemcpyHostToDevice,
                                       stream),
                                   "cudaMemcpyAsync(L-block materialize H2D)");
                        offset += segment.bytes;
                    }
                }
            }
            const int decode_status = int8dfk_sm100_zc32_decode(
                reinterpret_cast<uint64_t>(stream), source, bytes,
                reinterpret_cast<uint8_t*>(block),
                raw_bytes, zc32_mode);
            cuda_check(static_cast<cudaError_t>(decode_status),
                       "sm100 ZC32 decode L-block (materialize)");
            ++context->zc32_decode_calls;
            const int scatter_status = int8dfk_sm100_scatter_digit_lblock(
                reinterpret_cast<uint64_t>(stream), block, full,
                context->lblock_pair_count, row_stride, index * span,
                execution_span, kResidentDigitCount);
            cuda_check(static_cast<cudaError_t>(scatter_status),
                       "sm100 scatter digit L-block");
        }
    } catch (...) {
        (void)cudaStreamSynchronize(stream);
        if (block) (void)cudaFree(block);
        if (compressed) (void)cudaFree(compressed);
        if (full) (void)cudaFree(full);
        throw;
    }
    cuda_check(cudaFreeAsync(block, stream),
               "cudaFreeAsync(L-block materialize decode)");
    cuda_check(cudaFreeAsync(compressed, stream),
               "cudaFreeAsync(L-block materialize staging)");
    *out_digits = full;
}

void lblock_ring_stage(int8dfk_context* context) {
    const auto mode_it = context->config_find("INT8_ZC32_KERNEL");
    if (mode_it == context->config.end()) {
        invalid("native config is missing INT8_ZC32_KERNEL");
    }
    const int zc32_mode = mode_it->second.value == "v1" ? 0 :
        mode_it->second.value == "v4" ? 1 : 2;
    const int nbuf = context->lblock_nbuf;
    const int64_t block = static_cast<int64_t>(
        context->lblock_issue % static_cast<uint64_t>(context->lblock_count));
    const int slot = static_cast<int>(
        context->lblock_issue % static_cast<uint64_t>(nbuf));
    const uint64_t bytes = context->lblock_bytes[static_cast<size_t>(block)];
    const uint64_t raw_bytes = lblock_frame_raw_bytes(context, block);
    cudaStream_t decode = context->lblock_ring_decode[slot];
    const uint8_t* source = nullptr;
    if (context->lblock_resident) {

        source = context->lblock_device[static_cast<size_t>(block)];
        cuda_check(cudaStreamWaitEvent(decode,
                                       context->lblock_ring_done[slot], 0),
                   "cudaStreamWaitEvent(L-block decode <- compute)");
    } else {
        const bool disk_frame = lblock_frame_is_disk(context, block);
        DiskBounceSlot* disk_slot = nullptr;
        if (disk_frame) {
            if (static_cast<size_t>(slot) >= context->disk_slots.size()) {
                invalid_state("native L-block disk ring slot is missing");
            }
            disk_slot = &context->disk_slots[static_cast<size_t>(slot)];
            auto& pending = context->lblock_disk_pending[
                static_cast<size_t>(slot)];
            bool demand_submit = false;
            bool wrong_block_recovery = false;


            if (pending.block != block) {

                wrong_block_recovery = pending.block >= 0;
                wait_lblock_disk_read(context, static_cast<size_t>(slot));
                submit_lblock_disk_read(context, block,
                                        static_cast<size_t>(slot));
                demand_submit = true;
                ++context->lblock_disk_demand_submits;
                if (wrong_block_recovery) {
                    ++context->lblock_disk_wrong_block_recoveries;
                }
                const size_t block_index = static_cast<size_t>(block);
                if (block_index <
                        context->lblock_frame_read_receipts.size()) {
                    auto& receipt =
                        context->lblock_frame_read_receipts[block_index];
                    ++receipt.demand_submit_calls;
                    if (wrong_block_recovery) {
                        ++receipt.wrong_block_recoveries;
                    }
                }
            }
            // A true prefetch hit has a measurable lead A_i.  Demand recovery
            // has A_i=0 by definition and is kept in its own counter above.
            auto& staged_pending = context->lblock_disk_pending[
                static_cast<size_t>(slot)];
            if (!demand_submit && staged_pending.block == block) {
                const size_t block_index = static_cast<size_t>(block);
                auto* receipt = block_index <
                        context->lblock_frame_read_receipts.size()
                    ? &context->lblock_frame_read_receipts[block_index]
                    : nullptr;
                if (staged_pending.setup_prefetch) {
                    ++context->disk_setup_prefetch_hits;
                    if (receipt) ++receipt->setup_prefetch_hit_calls;
                } else {
                    ++context->lblock_disk_runtime_prefetch_hits;
                    if (receipt) {
                        ++receipt->runtime_prefetch_hit_calls;
                        const auto now = std::chrono::steady_clock::now();
                        const uint64_t lead_ns = staged_pending.submitted_at ==
                                std::chrono::steady_clock::time_point{}
                            ? 0 : static_cast<uint64_t>(
                                std::chrono::duration_cast<
                                    std::chrono::nanoseconds>(
                                    now - staged_pending.submitted_at).count());
                        receipt->runtime_prefetch_lead_ns += lead_ns;
                        receipt->runtime_prefetch_lead_min_ns = std::min(
                            receipt->runtime_prefetch_lead_min_ns, lead_ns);
                        receipt->runtime_prefetch_lead_max_ns = std::max(
                            receipt->runtime_prefetch_lead_max_ns, lead_ns);
                    }
                }
            }
            wait_lblock_disk_read(context, static_cast<size_t>(slot));
            disk_slot->active = false;
        }
        cuda_check(cudaStreamWaitEvent(context->copy_stream,
                                       context->lblock_ring_done[slot], 0),
                   "cudaStreamWaitEvent(L-block copy <- compute)");
        uint64_t offset = 0;
        if (disk_frame) {
            cuda_check(cudaMemcpyAsync(
                           context->lblock_ring_comp[slot], disk_slot->data,
                           bytes,
                           cudaMemcpyHostToDevice, context->copy_stream),
                       "cudaMemcpyAsync(L-block disk ZC32 H2D)");
            cuda_check(cudaEventRecord(disk_slot->copied,
                                       context->copy_stream),
                       "cudaEventRecord(L-block disk H2D)");
            disk_slot->active = true;
        } else {
            for (const auto& segment :
                     context->lblock_host[static_cast<size_t>(block)]) {
                cuda_check(cudaMemcpyAsync(
                               context->lblock_ring_comp[slot] + offset,
                               segment.pointer, segment.bytes,
                               cudaMemcpyHostToDevice, context->copy_stream),
                           "cudaMemcpyAsync(L-block ZC32 H2D)");
                offset += segment.bytes;
            }
        }
        cuda_check(cudaEventRecord(context->lblock_ring_copied[slot],
                                   context->copy_stream),
                   "cudaEventRecord(L-block copied)");


        if (context->lblock_count > 0 && !context->disk_slots.empty()) {
            const size_t ring_slot = static_cast<size_t>(slot);
            const int64_t next_block = static_cast<int64_t>(
                (context->lblock_issue + static_cast<uint64_t>(nbuf)) %
                static_cast<uint64_t>(context->lblock_count));


            if (next_block != block &&
                    lblock_frame_is_disk(context, next_block) &&
                    ring_slot < context->disk_slots.size() &&
                    ring_slot < context->lblock_disk_pending.size() &&
                    context->lblock_disk_pending[ring_slot].stripes.empty() &&
                    context->lblock_disk_pending[ring_slot].block < 0 &&
                    !context->lblock_disk_pending[ring_slot].ready) {
                submit_lblock_disk_read(context, next_block, ring_slot);
            }
        }
        cuda_check(cudaStreamWaitEvent(decode,
                                       context->lblock_ring_copied[slot], 0),
                   "cudaStreamWaitEvent(L-block decode <- copy)");
        source = context->lblock_ring_comp[slot];
        ++context->digit_upload_calls;
        context->digit_upload_bytes = std::max(
            context->digit_upload_bytes, bytes);
    }
    const int status = int8dfk_sm100_zc32_decode(
        reinterpret_cast<uint64_t>(decode), source, bytes,
        reinterpret_cast<uint8_t*>(context->lblock_ring_raw[slot]),
        raw_bytes, zc32_mode);
    cuda_check(static_cast<cudaError_t>(status), "sm100 ZC32 decode L-block");
    cuda_check(cudaEventRecord(context->lblock_ring_ready[slot], decode),
               "cudaEventRecord(L-block ready)");
    ++context->lblock_issue;
    ++context->lblock_stage_calls;
    ++context->zc32_decode_calls;
}

void commit_dense_build(int8dfk_context* context, const DenseBuildShape& shape,
                        const int8dfk_molecule_v1* molecule,
                        DenseBuildBuffers* buffers, DenseBuildSource source,
                        bool raw_factorized, uint64_t temporary_bytes,
                        std::string raw_input_layout) {
    // Pair-group assembly reaches this function with final L-block storage
    // already published; ordinary stream setup publishes it from inside this
    // function.  Either way, no exception before the final ownership transfer
    // may leave that storage behind while the context is still STATE_CREATED.
    struct LblockCommitRollback {
        int8dfk_context* context;
        bool armed;
        ~LblockCommitRollback() {
            if (armed) rollback_uncommitted_lblock_storage(context);
        }
        void arm() noexcept { armed = true; }
        void disarm() noexcept { armed = false; }
    } lblock_commit_rollback{context, context && context->lblock_count != 0};
    auto config_enabled = [&](const char* name) {
        const auto it = context->config_find(name);
        if (it == context->config.end()) {
            invalid(std::string("native config is missing ") + name);
        }
        return it->second.value == "1";
    };
    // Tier knobs describe digit storage and are inert only for the explicit or
    // small-shape fp64 fallback.  A dense AO-pair screen still has a full digit
    // layout (the analytic TRIDIR map), just as legacy's dense fused64 arm does.
    const bool digit_layout = !shape.keep_dense_j_layout;
    const bool compressed_requested =
        config_enabled("INT8_TRIL_NVCOMP") && digit_layout;
    const bool devcomp_requested =
        config_enabled("INT8_TRIL_DEVCOMP") && digit_layout;
    const bool host_stream_requested =
        config_enabled("G1_LBLK_HOST") && digit_layout;
    const auto blockpack_it = context->config_find("INT8_PB_BLOCKPACK");
    if (blockpack_it == context->config.end()) {
        invalid("native config is missing INT8_PB_BLOCKPACK");
    }
    const bool blockpack_requested = blockpack_it->second.value == "1";
    // Native compressed storage is always assembled as independently decodable
    // L-block frames, the semantic counterpart of legacy BLOCKPACK.  Consume
    // and enforce the shared knob instead of accepting a devcomp/stream request
    // that only the Python backend obeys.  The schema default remains one for
    // old development contexts; an explicit one on an uncompressed digit
    // layout is contradictory and therefore rejected.
    if (digit_layout && compressed_requested && !blockpack_requested) {
        invalid("native compressed storage requires INT8_PB_BLOCKPACK=1");
    }
    if (digit_layout && !compressed_requested && blockpack_requested
            && blockpack_it->second.source != "default") {
        invalid("native uncompressed storage requires INT8_PB_BLOCKPACK=0");
    }
    auto config_text = [&](const char* name) -> const std::string& {
        const auto it = context->config_find(name);
        if (it == context->config.end()) {
            invalid(std::string("native config is missing ") + name);
        }
        return it->second.value;
    };
    const std::string& explicit_vram_gb = config_text("INT8_TRIL_VRAM_GB");
    const std::string& global_vram_gb = config_text("INT8_VRAM_GB");


    const bool vram_budget_requested = digit_layout && !explicit_vram_gb.empty();
    const auto parse_budget_gb = [](const std::string& text, const char* what) {
        char* end = nullptr;
        errno = 0;
        const double gib = std::strtod(text.c_str(), &end);
        if (errno || end == text.c_str() || *end != '\0' ||
                !std::isfinite(gib) || gib < 0.0 ||
                gib > static_cast<double>(UINT64_MAX) / 1.0e9) {
            invalid(what);
        }
        return static_cast<uint64_t>(gib * 1.0e9);
    };
    uint64_t vram_budget_bytes = 0;
    if (vram_budget_requested) {
        vram_budget_bytes = parse_budget_gb(
            explicit_vram_gb,
            "native storage VRAM budget must be a non-negative finite GB value");
    }
    if (digit_layout && !global_vram_gb.empty()) {
        (void)parse_budget_gb(
            global_vram_gb,
            "INT8_VRAM_GB must be a non-negative finite GB value");
    }
    const std::string& host_gb = config_text("INT8_TRIL_HOST_GB");
    const bool host_budget_requested = digit_layout && !host_gb.empty();
    uint64_t host_budget_bytes = 0;
    if (host_budget_requested) {
        char* end = nullptr;
        errno = 0;
        const double gib = std::strtod(host_gb.c_str(), &end);
        if (errno || end == host_gb.c_str() || *end != '\0' ||
                !std::isfinite(gib) || gib < 0.0 ||
                gib > static_cast<double>(UINT64_MAX) / 1.0e9) {
            invalid("native storage host budget must be a non-negative finite GB value");
        }
        host_budget_bytes = static_cast<uint64_t>(gib * 1.0e9);
    }
    const auto codec_it = context->config_find("INT8_TRIL_NVCOMP_ALGO");
    if (codec_it == context->config.end()) {
        invalid("native config is missing INT8_TRIL_NVCOMP_ALGO");
    }
    if (devcomp_requested && host_stream_requested) {
        invalid("native storage cannot select devcomp and host stream together");
    }
    if ((devcomp_requested || host_stream_requested || vram_budget_requested ||
            host_budget_requested) &&
            !compressed_requested) {
        invalid("native devcomp/host/hybrid storage requires INT8_TRIL_NVCOMP=1");
    }
    if (compressed_requested && !devcomp_requested && !host_stream_requested &&
            !vram_budget_requested && !host_budget_requested) {
        invalid("INT8_TRIL_NVCOMP=1 requires an explicit native devcomp, host stream, or VRAM-budget tier");
    }
    if (compressed_requested && codec_it->second.value != "ZC32") {
        unsupported("native compressed storage currently supports only the AOT ZC32 codec");
    }

    //    the same frames and spills only the suffix beyond the pinned budget;
    //    reverting it to whole-blob compression would first allocate the full
    //    raw digits and OOM on physical NAO>4096 inputs.
    const auto lblock_knob = context->config_find("INT8_NATIVE_LBLOCK_STREAM");


    const bool lblock_shape_selected = compressed_requested &&
        (host_stream_requested || devcomp_requested) &&
        (!host_budget_requested || host_stream_requested) &&
        !shape.keep_dense_j_layout &&
        buffers->g1_tridir && buffers->g1_l_block > 0 &&
        shape.solve_pair_count > 0 &&
        (buffers->g1_l_block %
            int8dfk::native::kKernelAoAlignment) == 0 &&
        shape.digit_row_stride == static_cast<uint64_t>(
            int8dfk::native::compact_lblock_rows_unchecked(shape.naux)) &&
        lblock_knob != context->config.end() &&
        lblock_knob->second.value == "1";


    if (lblock_shape_selected && vram_budget_requested && host_budget_requested) {
        invalid("native L-block disk streaming does not support a device split; "
                "unset INT8_TRIL_VRAM_GB or set INT8_NATIVE_LBLOCK_STREAM=0");
    }
    const bool lblock_stream_selected =
        lblock_shape_selected && !vram_budget_requested;
    // Arm before any selected-path validation or builder call.  This also
    // makes the outer pair-group rollback deliberately idempotent if commit
    // fails after phase-2 publication.
    if (lblock_stream_selected) lblock_commit_rollback.arm();


    if (context->lblock_count > 0 && !lblock_stream_selected) {
        invalid_state("native pair-group storage does not match the committed tier");
    }
    Zc32BuildBlob encoded_digits;
    uint64_t device_digit_bytes = 0;
    uint64_t host_digit_bytes = 0;
    uint64_t pinned_digit_bytes = 0;
    uint64_t disk_digit_bytes = 0;
    bool device_scales = false;
    bool pinned_scales = false;
    bool disk_scales = false;
    bool host_storage = false;
    bool disk_storage = false;
    // Whole-blob stream/disk resources are not part of DenseBuildBuffers.
    // Keep them locally owned until the same final no-throw transfer as the
    // buffer pointers.  The L-block disk store is deliberately excluded: its
    // outer assembly transaction owns that independently.
    int8_t* whole_blob_host_digits = nullptr;
    double* whole_blob_host_scales = nullptr;
    struct WholeBlobExternalRollback {
        int8dfk_context* context;
        int8_t*& host_digits;
        double*& host_scales;
        bool disk_published = false;
        bool committed = false;
        ~WholeBlobExternalRollback() {
            if (committed) return;
            if (host_scales) (void)pinned_host_free(host_scales);
            if (host_digits) (void)pinned_host_free(host_digits);
            if (disk_published) discard_lblock_disk_storage(context);
        }
        void disarm() noexcept { committed = true; }
    } whole_blob_rollback{context, whole_blob_host_digits,
                          whole_blob_host_scales};
    if (lblock_stream_selected) {


        const bool lblock_resident = devcomp_requested;
        try {
            // Scales are immutable and only naux*nao doubles.  Keeping the
            // final block-major form avoids a scale H2D, two allocations, a
            // transpose and one gather per L block on every JK call.  It also
            // lowers the call peak: one persistent blocked plane replaces the
            // simultaneous transient p-major + blocked planes.
            allocate_direct_scale_layout(context, shape, *buffers, true);
            if (!buffers->direct_scales) {
                invalid_state("native L-block direct scales are missing");
            }
            const int transpose_status =
                int8dfk_sm100_transpose_digit_scales(
                    reinterpret_cast<uint64_t>(context->compute_stream),
                    buffers->scales, buffers->direct_scales, shape.naux,
                    shape.nao, buffers->g1_l_block);
            cuda_check(static_cast<cudaError_t>(transpose_status),
                       "sm100 transpose L-block direct digit scales");
            if (context->lblock_count == 0) {
                build_lblock_stream_storage(context, shape, buffers->digits,
                                            buffers->g1_l_block, lblock_resident);


                temporary_bytes = std::max(
                    temporary_bytes,
                    checked_add(shape.digit_bytes,
                                checked_mul(2, context->lblock_raw_block_bytes,
                                            "L-block encode scratch bytes"),
                                "L-block encode temporary bytes"));
            }
            if (buffers->digits) {
                cuda_check(cudaFreeAsync(buffers->digits,
                                         context->compute_stream),
                           "cudaFreeAsync(raw digits after L-block encode)");
                buffers->digits = nullptr;
            }
            cuda_check(cudaStreamSynchronize(context->compute_stream),
                       "cudaStreamSynchronize(L-block stream scales)");
        } catch (...) {
            (void)cudaStreamSynchronize(context->compute_stream);
            throw;
        }
        cuda_check(cudaFreeAsync(buffers->scales, context->compute_stream),
                   "cudaFreeAsync(redundant L-block p-major scales)");
        buffers->scales = nullptr;
        cuda_check(cudaStreamSynchronize(context->compute_stream),
                   "cudaStreamSynchronize(L-block tier frees)");
        context->trim_setup_pool("cudaMemPoolTrimTo(L-block tier)");
    } else if (compressed_requested) {
        uint8_t* exact_device_digits = nullptr;
        try {
            encoded_digits = encode_zc32_digits(
                context, buffers->digits, shape.digit_bytes);
            ++context->zc32_encode_calls;
            temporary_bytes = std::max(
                temporary_bytes,
                checked_add(shape.digit_bytes, encoded_digits.capacity,
                            "ZC32 setup temporary bytes"));
            // Encoding is synchronous at this boundary and the compressed
            // blob is now the sole source of truth.  Keeping the raw ~75 GB
            // c120 payload alive while allocating the exact-size device tier
            // made the peak raw + encoder-capacity + final-copy and failed
            // under otherwise sufficient free memory.  End the raw lifetime
            // before tier placement; stream-order plus the trim makes the
            // released block reusable for the final payload immediately.
            cuda_check(cudaFreeAsync(buffers->digits, context->compute_stream),
                       "cudaFreeAsync(raw digits after ZC32 encode)");
            buffers->digits = nullptr;
            cuda_check(cudaStreamSynchronize(context->compute_stream),
                       "cudaStreamSynchronize(raw digit release)");
            context->trim_setup_pool("cudaMemPoolTrimTo(raw digit release)");
            const uint64_t device_budget = vram_budget_requested
                ? vram_budget_bytes
                : devcomp_requested ? UINT64_MAX : 0;
            device_digit_bytes = std::min(
                encoded_digits.encoded_bytes, device_budget);
            const uint64_t remaining_budget = device_budget == UINT64_MAX
                ? UINT64_MAX : device_budget - device_digit_bytes;
            device_scales = remaining_budget >= shape.digit_scale_bytes;
            host_digit_bytes = encoded_digits.encoded_bytes - device_digit_bytes;
            const uint64_t nondevice_bytes = checked_add(
                host_digit_bytes,
                device_scales ? 0 : shape.digit_scale_bytes,
                "ZC32 non-device storage bytes");
            const uint64_t pinned_budget = host_budget_requested
                ? host_budget_bytes : UINT64_MAX;
            pinned_digit_bytes = std::min(host_digit_bytes, pinned_budget);
            const uint64_t remaining_pinned_budget = pinned_budget == UINT64_MAX
                ? UINT64_MAX : pinned_budget - pinned_digit_bytes;
            pinned_scales = !device_scales &&
                remaining_pinned_budget >= shape.digit_scale_bytes;
            disk_digit_bytes = host_digit_bytes - pinned_digit_bytes;
            disk_scales = !device_scales && !pinned_scales;
            disk_storage = disk_digit_bytes != 0 || disk_scales;
            host_storage = nondevice_bytes != 0;

            // The payload and its scale plane are one persistent pinned store.
            // Route both through the selected allocator.  The old scale path
            // called cudaHostAlloc directly, so registered-huge A/Bs silently
            // left part of the store on the baseline allocator and the ledger
            // under-reported both bytes and time.
            const auto thp_probe = context->config_find("INT8_TRIL_THP");
            const auto pop_probe =
                context->config_find("INT8_TRIL_POP_THREADS");
            const auto pin_probe =
                context->config_find("INT8_TRIL_PIN_ALLOC");
            const bool thp_enabled =
                thp_probe != context->config.end() &&
                thp_probe->second.value == "1";
            const int pop_threads =
                pop_probe == context->config.end()
                    ? 4
                    : std::atoi(pop_probe->second.value.c_str());
            const std::string pin_mode =
                pin_probe == context->config.end()
                    ? "registered-huge" : pin_probe->second.value;

            if (device_digit_bytes) {
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&exact_device_digits),
                               device_digit_bytes, context->memory_pool,
                               context->compute_stream),
                           "cudaMallocFromPoolAsync(ZC32 device tier)");
                cuda_check(cudaMemcpyAsync(
                               exact_device_digits, encoded_digits.allocation,
                               device_digit_bytes, cudaMemcpyDeviceToDevice,
                               context->compute_stream),
                           "cudaMemcpyAsync(ZC32 device tier)");
            }
            if (pinned_digit_bytes) {
                // ⭐ The stream tier's setup penalty over devcomp was this
                //    allocation faulting in serially (§A32).  Same knobs as the
                //    legacy arm so the two are driven identically.
                cuda_check(pinned_host_alloc(
                               reinterpret_cast<void**>(&whole_blob_host_digits),
                               pinned_digit_bytes, pin_mode, thp_enabled,
                               pop_threads, &context->pinned_alloc_ledger),
                           "pinned_host_alloc(B ZC32 stream payload)");
                cuda_check(cudaMemcpyAsync(
                               whole_blob_host_digits,
                               encoded_digits.allocation + device_digit_bytes,
                               pinned_digit_bytes, cudaMemcpyDeviceToHost,
                               context->compute_stream),
                           "cudaMemcpyAsync(B ZC32 suffix to pinned storage)");
            }
            if (pinned_scales) {
                cuda_check(pinned_host_alloc(
                               reinterpret_cast<void**>(&whole_blob_host_scales),
                               shape.digit_scale_bytes, pin_mode, thp_enabled,
                               pop_threads, &context->pinned_alloc_ledger),
                           "pinned_host_alloc(B digit stream scales)");
                cuda_check(cudaMemcpyAsync(
                               whole_blob_host_scales, buffers->scales,
                               shape.digit_scale_bytes,
                               cudaMemcpyDeviceToHost, context->compute_stream),
                           "cudaMemcpyAsync(B scales to pinned stream storage)");
            }
            if (disk_storage) {
                initialize_disk_storage(
                    context, encoded_digits,
                    device_digit_bytes + pinned_digit_bytes,
                    buffers->scales, disk_digit_bytes,
                    disk_scales ? shape.digit_scale_bytes : 0);
                whole_blob_rollback.disk_published = true;
            } else if (host_storage) {
                cuda_check(cudaStreamSynchronize(context->compute_stream),
                           "cudaStreamSynchronize(B ZC32 host tier)");
            }
        } catch (...) {
            (void)cudaStreamSynchronize(context->compute_stream);
            if (exact_device_digits) (void)cudaFree(exact_device_digits);
            if (encoded_digits.allocation) {
                (void)cudaFree(encoded_digits.allocation);
                encoded_digits.allocation = nullptr;
            }
            throw;
        }
        cuda_check(cudaFreeAsync(encoded_digits.allocation,
                                 context->compute_stream),
                   "cudaFreeAsync(ZC32 staging payload)");
        encoded_digits.allocation = nullptr;
        buffers->digits = reinterpret_cast<int8_t*>(exact_device_digits);
        exact_device_digits = nullptr;
        if (buffers->direct_scales) {
            cuda_check(cudaFreeAsync(buffers->direct_scales,
                                     context->compute_stream),
                       "cudaFreeAsync(direct scales after ZC32 encode)");
            buffers->direct_scales = nullptr;
        }
        if (!device_scales) {
            cuda_check(cudaFreeAsync(buffers->scales, context->compute_stream),
                       "cudaFreeAsync(scales after pinned offload)");
            buffers->scales = nullptr;
        }
        // The pool's release threshold is UINT64_MAX, so the raw digits and
        // the encode staging blob just freed above stay *reserved* -- and two
        // separate ~digit_bytes reservations cannot be stitched into the one
        // contiguous piece the first K call asks for.  At c120 that held
        // 143.7 GB while `cudaMallocFromPoolAsync(dynamic direct-K scratch)`
        // needed a fresh ~71 GB against 8.5 GB of OS-free memory.  Returning
        // the freed blocks here is what lets the compressed tiers run the
        // molecule their build now survives.
        cuda_check(cudaStreamSynchronize(context->compute_stream),
                   "cudaStreamSynchronize(ZC32 tier frees)");
        context->trim_setup_pool("cudaMemPoolTrimTo(ZC32 tier)");
    }
    // The resident TRIDIR hot path consumes only the padded mu-major scale
    // plane.  Keeping the original p-major plane as well costs naux*nao
    // doubles forever even though it is only needed by the rare full-decode
    // fallback.  Reconstruct that plane transiently from the direct layout on
    // demand instead of charging every production SCF call for both layouts.
    if (!compressed_requested && digit_layout && buffers->direct_scales &&
            buffers->scales) {
        cuda_check(cudaFreeAsync(buffers->scales, context->compute_stream),
                   "cudaFreeAsync(redundant resident p-major scales)");
        buffers->scales = nullptr;
    }
    // The ring shape is already fully known once L-block storage is
    // published: its depth depends only on the storage tier, free VRAM and
    // the configured reserve, not on the first density/MO request.  Building
    // it here closes a real setup-boundary hole: previously the first
    // get_jk() paid cudaMalloc/stream/event/registered-bounce creation and the
    // setup peak receipt omitted those bytes.  The commit rollback guard is
    // still armed, so a failed ring allocation releases the uncommitted tier.
    const auto resources_eager_it =
        context->config_find("INT8_NATIVE_RESOURCES_EAGER");
    if (resources_eager_it == context->config.end()) {
        invalid("native config is missing INT8_NATIVE_RESOURCES_EAGER");
    }
    context->setup_resources_eager = resources_eager_it->second.value == "1";
    if (context->setup_resources_eager && lblock_stream_selected &&
            context->lblock_count > 0 && context->lblock_nbuf == 0) {
        const auto ring_begin = std::chrono::steady_clock::now();
        lblock_ring_prepare(context);
        context->setup_lblock_ring_ms +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - ring_begin).count();
    }
    // Do every operation that can throw before publishing buffer-owned
    // pointers into the context.  The caller's exception cleanup owns
    // `buffers`; publishing first would leave dangling context pointers if a
    // later accounting, synchronization, or string operation failed.
    const uint64_t next_setup_temporary_high_water_bytes = std::max(
        context->setup_temporary_high_water_bytes, temporary_bytes);
    uint64_t resident_persistent_bytes = shape.persistent_bytes;
    if (!shape.keep_dense_j_layout && !buffers->scales) {
        if (resident_persistent_bytes < shape.digit_scale_bytes) {
            invalid_state("resident scale accounting underflow");
        }
        resident_persistent_bytes -= shape.digit_scale_bytes;
    }
    uint64_t next_persistent_bytes = compressed_requested
        ? checked_add(
              device_digit_bytes,
              buffers->direct_scales
                  ? buffers->direct_scale_bytes
                  : device_scales ? shape.digit_scale_bytes : 0,
              "ZC32 device persistent bytes")
        : checked_add(resident_persistent_bytes,
                      buffers->direct_scales
                          ? buffers->direct_scale_bytes : 0,
                      "direct digit scale persistent bytes");
    if (lblock_stream_selected && context->lblock_resident) {

        next_persistent_bytes = checked_add(
            next_persistent_bytes, context->lblock_host_bytes,
            "L-block device payload persistent bytes");
    }
    if (context->lblock_ring_bytes) {
        next_persistent_bytes = checked_add(
            next_persistent_bytes, context->lblock_ring_bytes,
            "L-block ring persistent bytes");
    }
    next_persistent_bytes = checked_add(
        next_persistent_bytes, buffers->g1_persistent_bytes,
        "native AOT G1 persistent bytes");
    std::string next_dense_storage_tier = shape.keep_dense_j_layout
        ? "resident-dense"
        : lblock_stream_selected
            ? (context->lblock_resident
                   ? "devcomp-zc32-int8x5"
                   : context->lblock_disk_bytes &&
                             context->lblock_disk_bytes <
                                 context->lblock_host_bytes
                       ? "pinned-disk-lblock-zc32-int8x5"
                   : context->lblock_disk_bytes
                       ? "disk-lblock-zc32-int8x5"
                       : "pinned-stream-zc32-int8x5")
        : compressed_requested && disk_storage && device_digit_bytes &&
                (pinned_digit_bytes || pinned_scales)
            ? "hybrid-pinned-disk-zc32-int8x5"
        : compressed_requested && disk_storage && device_digit_bytes
            ? "hybrid-disk-zc32-int8x5"
        : compressed_requested && disk_storage &&
                (pinned_digit_bytes || pinned_scales)
            ? "pinned-disk-zc32-int8x5"
        : compressed_requested && disk_storage ? "disk-zc32-int8x5"
        : compressed_requested && !host_storage ? "devcomp-zc32-int8x5"
        : compressed_requested && device_digit_bytes == 0 && !device_scales
            ? "pinned-stream-zc32-int8x5"
        : compressed_requested ? "hybrid-zc32-int8x5"
                               : "resident-triangle-int8x5";

    // The first JK request always needs one event slot, regardless of its
    // density rank or storage tier.  Creating its five CUDA events lazily in
    // get_jk made a small but real first-call cost disappear from setup.  Seed
    // one slot now; concurrent callers can still grow the pool on demand.
    if (context->setup_resources_eager) {
        const auto event_pool_begin = std::chrono::steady_clock::now();
        (void)context->acquire_event_locked();
        context->setup_event_pool_ms +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - event_pool_begin).count();
    }

    // These may synchronize/destroy CUDA resources and therefore throw.  They
    // intentionally precede the ownership transfer below.
    context->release_idle_math_handles();
    context->trim_setup_pool("cudaMemPoolTrimTo(committed resident state)");

    // ── no-throw ownership transfer: context now owns every published pointer.
    context->dense_b_digits_host = whole_blob_host_digits;
    context->dense_b_digit_scales_host = whole_blob_host_scales;
    context->dense_b_digits_host_bytes = pinned_digit_bytes;
    context->dense_b_digit_scales_host_bytes =
        pinned_scales ? shape.digit_scale_bytes : 0;
    whole_blob_host_digits = nullptr;
    whole_blob_host_scales = nullptr;
    whole_blob_rollback.disarm();
    context->dense_b = shape.keep_dense_j_layout ? buffers->owned : nullptr;
    context->dense_b_owned = shape.keep_dense_j_layout ? buffers->owned : nullptr;
    context->dense_b_mu_p_r = shape.keep_dense_j_layout ? buffers->packed : nullptr;
    context->dense_b_triangle = nullptr;
    context->dense_b_digits = shape.keep_dense_j_layout ? nullptr : buffers->digits;
    context->dense_b_digit_scales = shape.keep_dense_j_layout ? nullptr : buffers->scales;
    context->dense_b_digit_scales_direct = shape.keep_dense_j_layout
        ? nullptr : buffers->direct_scales;
    context->dense_b_digit_scales_direct_bytes = shape.keep_dense_j_layout
        ? 0 : buffers->direct_scale_bytes;
    context->dense_b_digit_scales_direct_block =
        context->dense_b_digit_scales_direct ? buffers->g1_l_block : 0;
    context->g1_a_codes = buffers->g1_a_codes;
    context->g1_a_scales = buffers->g1_a_scales;
    context->g1_rowmax = buffers->g1_rowmax;
    context->g1_weights = buffers->g1_weights;
    context->g1_pair_ids = buffers->g1_pair_ids;
    context->g1_coefficient_indices = buffers->g1_coefficient_indices;
    context->g1_kc_off = buffers->g1_kc_off;
    context->g1_kc_off_tail = buffers->g1_kc_off_tail;
    context->g1_a_persistent_bytes = buffers->g1_persistent_bytes;
    context->g1_kp = buffers->g1_kp;
    context->g1_kp_live = buffers->g1_kp_live;
    context->g1_b_nu = buffers->g1_b_nu;
    context->g1_l_block = buffers->g1_l_block;
    context->g1_b_direct = buffers->g1_b_direct;
    context->g1_n_i_pad = buffers->g1_n_i_pad;
    context->g1_tridir = buffers->g1_tridir;
    context->dense_b_digits_raw_bytes = shape.keep_dense_j_layout
        ? 0 : shape.digit_bytes;
    context->dense_b_digits_encoded_bytes = shape.keep_dense_j_layout
        ? 0 : lblock_stream_selected ? context->lblock_host_bytes
        : compressed_requested ? encoded_digits.encoded_bytes
                               : shape.digit_bytes;
    context->dense_b_digits_device_bytes = shape.keep_dense_j_layout
        ? 0 : compressed_requested ? device_digit_bytes : shape.digit_bytes;
    context->dense_b_digits_zc32 = compressed_requested;
    context->dense_jk_scratch = nullptr;
    context->dense_jk_scratch_bytes = 0;
    context->dense_jk_scratch_capacity_bytes = shape.scratch_bytes;
    context->dense_build_source = source;
    context->dense_raw_factorized = raw_factorized;
    context->setup_temporary_high_water_bytes =
        next_setup_temporary_high_water_bytes;
    context->persistent_bytes = next_persistent_bytes;
    context->dense_storage_tier = std::move(next_dense_storage_tier);
    context->raw_input_layout.swap(raw_input_layout);
    context->naux = shape.naux;
    context->nao = shape.nao;
    context->molecule_charge = molecule->charge;
    context->molecule_spin = molecule->spin;
    context->molecule_nelectron = shape.nelectron;
    context->state = STATE_BUILT;
    ++context->build_count;
    if (buffers->g1_a_codes || buffers->g1_tridir) {
        ++context->aot_g1_builds;
    }
    if (!shape.keep_dense_j_layout) context->digit_quantize_launches += 2;
    buffers->owned = nullptr;
    buffers->packed = nullptr;
    buffers->digits = nullptr;
    buffers->scales = nullptr;
    buffers->direct_scales = nullptr;
    buffers->direct_scale_bytes = 0;
    buffers->g1_a_codes = nullptr;
    buffers->g1_a_scales = nullptr;
    buffers->g1_rowmax = nullptr;
    buffers->g1_weights = nullptr;
    buffers->g1_pair_ids = nullptr;
    buffers->g1_coefficient_indices = nullptr;
    buffers->g1_kc_off = nullptr;
    buffers->g1_kc_off_tail = nullptr;
    // The compaction maps outlive the build: `get_jk` reads them on every call.
    if (context->solve_pair_rank) {
        (void)cudaFree(context->solve_pair_rank);
        context->solve_pair_rank = nullptr;
    }
    if (context->solve_pair_index) {
        (void)cudaFree(context->solve_pair_index);
        context->solve_pair_index = nullptr;
    }
    context->solve_pair_rank = buffers->solve_pair_rank;
    context->solve_pair_index = buffers->solve_pair_index;
    buffers->solve_pair_rank = nullptr;
    buffers->solve_pair_index = nullptr;
    buffers->scratch = nullptr;
    // Final no-throw boundary: L-block storage now belongs to STATE_BUILT.
    lblock_commit_rollback.disarm();
}

/* Transform a populated raw (P|mu nu) allocation in-place into the resident
 * orthonormal DF tier.  Keeping this operation separate from input ingestion
 * lets host chunk providers fill buffers->owned directly: streamed setup then
 * needs one full raw allocation, rather than a staging allocation followed by
 * a second full device-to-device snapshot.  The caller retains transactional
 * ownership of DenseBuildBuffers until it commits the returned result. */
// Factorize an untagged density into the coefficient matrix the tagged K path
// already consumes, so the first SCF call runs the *same* pipeline as every
// later one.
//

// whose scratch is `naux * nao^2` doubles (81 GB at azadirachtin, and a
// transient prepack of the same size alongside it when B is compressed).  The
// first SCF cycle is always untagged, so every run paid it: measured `+0.77 s`
// at c40h82 and `+2.18` at azadirachtin against legacy, which has no second
// pipeline at all -- `int8_scf/scf_loop.py:822-842` factorizes with `eigh` and
// streams the result through the same kernels.
//
// Returns the rank, or -1 when the density is not positive semidefinite to
// within `tolerance` (the direct path stays for that case: reproducing legacy's
// negative-eigenvalue arm needs a subtracting K, which the AOT G2 has no mode
// for).
int factorize_density_to_coefficients(int8dfk_context* context,
                                      const double* dm_spin, int nao,
                                      double* coefficients, int stride) {
    context->ensure_cusolver_handle();
    const int64_t elements = static_cast<int64_t>(nao) * nao;
    if (!context->density_vectors) {
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&context->density_vectors),
                       static_cast<size_t>(elements) * sizeof(double),
                       context->memory_pool, context->compute_stream),
                   "cudaMallocFromPoolAsync(density eigenvectors)");
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&context->density_values),
                       static_cast<size_t>(nao) * sizeof(double),
                       context->memory_pool, context->compute_stream),
                   "cudaMallocFromPoolAsync(density eigenvalues)");
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&context->density_info),
                       sizeof(int), context->memory_pool,
                       context->compute_stream),
                   "cudaMallocFromPoolAsync(density syevd info)");
    }
    cuda_check(cudaMemcpyAsync(context->density_vectors, dm_spin,
                               static_cast<size_t>(elements) * sizeof(double),
                               cudaMemcpyDeviceToDevice,
                               context->compute_stream),
               "cudaMemcpyAsync(density copy for syevd)");
    int workspace_elements = 0;
    cusolver_check(cusolverDnDsyevd_bufferSize(
                       context->cusolver, CUSOLVER_EIG_MODE_VECTOR,
                       CUBLAS_FILL_MODE_LOWER, nao, context->density_vectors,
                       nao, context->density_values, &workspace_elements),
                   "cusolverDnDsyevd_bufferSize");
    if (workspace_elements > context->density_workspace_elements) {
        if (context->density_workspace) {
            cuda_check(cudaFreeAsync(context->density_workspace,
                                     context->compute_stream),
                       "cudaFreeAsync(density syevd workspace)");
            context->density_workspace = nullptr;
        }
        cuda_check(cudaMallocFromPoolAsync(
                       reinterpret_cast<void**>(&context->density_workspace),
                       static_cast<size_t>(workspace_elements) * sizeof(double),
                       context->memory_pool, context->compute_stream),
                   "cudaMallocFromPoolAsync(density syevd workspace)");
        context->density_workspace_elements = workspace_elements;
    }
    cusolver_check(cusolverDnDsyevd(
                       context->cusolver, CUSOLVER_EIG_MODE_VECTOR,
                       CUBLAS_FILL_MODE_LOWER, nao, context->density_vectors,
                       nao, context->density_values,
                       context->density_workspace, workspace_elements,
                       context->density_info),
                   "cusolverDnDsyevd(untagged density)");
    std::vector<double> values(static_cast<size_t>(nao));
    int info = 0;
    cuda_check(cudaMemcpyAsync(values.data(), context->density_values,
                               static_cast<size_t>(nao) * sizeof(double),
                               cudaMemcpyDeviceToHost, context->compute_stream),
               "cudaMemcpyAsync(density eigenvalues)");
    cuda_check(cudaMemcpyAsync(&info, context->density_info, sizeof(int),
                               cudaMemcpyDeviceToHost, context->compute_stream),
               "cudaMemcpyAsync(density syevd info)");
    cuda_check(cudaStreamSynchronize(context->compute_stream),
               "cudaStreamSynchronize(density factorization)");
    if (info != 0) return -1;
    // Ascending order, so the positive block is the tail.  The tolerance is
    // relative to the largest eigenvalue: a converged density is PSD and its
    // negative eigenvalues are round-off.
    const double largest = values.back();


    if (std::isnan(largest)) return -1;
    if (largest <= 0.0) {

        if (values.front() < 0.0 && largest < 0.0) return -1;
        return 0;
    }
    const double tolerance = largest * 1e-12;
    if (values.front() < -tolerance) return -1;
    int first = 0;
    while (first < nao && values[static_cast<size_t>(first)] <= tolerance) {
        ++first;
    }
    const int rank = nao - first;
    if (rank < 0 || rank > stride) return -1;
    if (rank == 0) return 0;
    const int pack_status = int8dfk_sm100_pack_density_factor(
        reinterpret_cast<uint64_t>(context->compute_stream),
        context->density_vectors, context->density_values, coefficients,
        nao, stride, first, rank);
    cuda_check(static_cast<cudaError_t>(pack_status),
               "sm100 pack density factor");
    return rank;
}

uint64_t factorize_raw_buffers(int8dfk_context* context,
                               const DenseBuildShape& shape,
                               const int8dfk_tensor_v1& metric_input,
                               DenseBuildBuffers* buffers) {
    const uint64_t metric_elements = checked_mul(
        static_cast<uint64_t>(shape.naux),
        static_cast<uint64_t>(shape.naux), "raw metric elements");
    const uint64_t metric_bytes = checked_mul(
        metric_elements, sizeof(double), "raw metric bytes");
    double* metric = nullptr;
    double* workspace = nullptr;
    int* info = nullptr;
    auto discard_temporaries = [&]() noexcept {
        if (info) {
            (void)cudaFreeAsync(info, context->compute_stream);
            info = nullptr;
        }
        if (workspace) {
            (void)cudaFreeAsync(workspace, context->compute_stream);
            workspace = nullptr;
        }
        if (metric) {
            (void)cudaFreeAsync(metric, context->compute_stream);
            metric = nullptr;
        }
    };
    auto release_temporaries = [&]() {
        if (info) {
            cuda_check(cudaFreeAsync(info, context->compute_stream),
                       "cudaFreeAsync(POTRF info)");
            info = nullptr;
        }
        if (workspace) {
            cuda_check(cudaFreeAsync(workspace, context->compute_stream),
                       "cudaFreeAsync(POTRF workspace)");
            workspace = nullptr;
        }
        if (metric) {
            cuda_check(cudaFreeAsync(metric, context->compute_stream),
                       "cudaFreeAsync(raw metric)");
            metric = nullptr;
        }
    };
    try {
        cuda_check(cudaMallocFromPoolAsync(reinterpret_cast<void**>(&metric),
                                           metric_bytes, context->memory_pool,
                                           context->compute_stream),
                   "cudaMallocFromPoolAsync(raw metric)");
        int lwork = 0;
        cusolver_check(cusolverDnDpotrf_bufferSize(
            context->cusolver, CUBLAS_FILL_MODE_LOWER,
            static_cast<int>(shape.naux), metric,
            static_cast<int>(shape.naux), &lwork),
            "cusolverDnDpotrf_bufferSize");
        if (lwork < 0) {
            throw StatusError(INT8DFK_STATUS_INTERNAL,
                              "cuSOLVER returned a negative POTRF workspace size");
        }
        const uint64_t workspace_bytes = checked_mul(
            static_cast<uint64_t>(lwork), sizeof(double),
            "raw POTRF workspace bytes");
        if (workspace_bytes) {
            cuda_check(cudaMallocFromPoolAsync(reinterpret_cast<void**>(&workspace),
                                               workspace_bytes,
                                               context->memory_pool,
                                               context->compute_stream),
                       "cudaMallocFromPoolAsync(POTRF workspace)");
        }
        cuda_check(cudaMallocFromPoolAsync(reinterpret_cast<void**>(&info),
                                           sizeof(int), context->memory_pool,
                                           context->compute_stream),
                   "cudaMallocFromPoolAsync(POTRF info)");
        const uint64_t temporary_bytes = checked_add(
            checked_add(metric_bytes, workspace_bytes,
                        "raw setup temporary bytes"),
            sizeof(int), "raw setup temporary bytes");

        const cudaMemcpyKind metric_copy_kind =
            (metric_input.flags & INT8DFK_TENSOR_DEVICE)
            ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
        cuda_check(cudaMemcpyAsync(
            metric, reinterpret_cast<const void*>(metric_input.data), metric_bytes,
            metric_copy_kind, context->compute_stream),
            "cudaMemcpyAsync(raw metric)");
        cudaEvent_t phase[6] = {};
        for (auto& event : phase) {
            cuda_check(cudaEventCreate(&event), "cudaEventCreate(setup phase)");
        }
        auto destroy_phase_events = [&]() noexcept {
            for (auto& event : phase) {
                if (event) (void)cudaEventDestroy(event);
                event = nullptr;
            }
        };
        cuda_check(cudaEventRecord(phase[0], context->compute_stream),
                   "cudaEventRecord(potrf begin)");
        cusolver_check(cusolverDnDpotrf(
            context->cusolver, CUBLAS_FILL_MODE_LOWER,
            static_cast<int>(shape.naux), metric,
            static_cast<int>(shape.naux), workspace, lwork, info),
            "cusolverDnDpotrf");
        // Row-major V[P,M] is column-major V^T[M,P].  Right-side solve by
        // L^T therefore leaves row-major B=L^-1 V in the same allocation.
        cuda_check(cudaEventRecord(phase[1], context->compute_stream),
                   "cudaEventRecord(potrf end)");
        // Validate POTRF before any quantisation kernel sees its output.
        // BASE-256 fails closed on non-finite/overflowing digits; allowing a
        // known non-SPD factor to reach prepack would deliberately trigger a
        // device trap and poison an otherwise reusable context.
        int* host_info = static_cast<int*>(context->pinned_arena);
        cuda_check(cudaMemcpyAsync(host_info, info, sizeof(int),
                                   cudaMemcpyDeviceToHost,
                                   context->compute_stream),
                   "cudaMemcpyAsync(POTRF info)");
        cuda_check(cudaStreamSynchronize(context->compute_stream),
                   "cudaStreamSynchronize(raw POTRF)");
        if (*host_info < 0) {
            destroy_phase_events();
            std::ostringstream out;
            out << "cusolverDnDpotrf reported invalid argument " << -*host_info;
            throw StatusError(INT8DFK_STATUS_INTERNAL, out.str());
        }
        if (*host_info > 0) {
            destroy_phase_events();
            std::ostringstream out;
            out << "raw_build.metric is not positive definite (POTRF info="
                << *host_info << ')';
            invalid(out.str());
        }
        cuda_check(cudaEventRecord(phase[2], context->compute_stream),
                   "cudaEventRecord(trsm begin)");
        const double one = 1.0;
        // Row-major V[P, M] is column-major V^T[M, P], so a right-side solve
        // by L^T leaves row-major B = L^-1 V in place.  M is the surviving
        // pair count on the triangle path -- legacy solves exactly this set
        // (`pairblock_gen.py::iter_pair_blocks`); at c40h82 that is 157,763 of
        // the 470,935 packed pairs, against 940,900 for the dense square whose
        // other half is only the symmetric duplicate.
        const int solve_columns = static_cast<int>(
            shape.triangle_solve ? shape.solve_pair_count : shape.nao2);
        cublas_check(cublasDtrsm(
            context->cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
            CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
            solve_columns, static_cast<int>(shape.naux),
            &one, metric, static_cast<int>(shape.naux), buffers->owned,
            solve_columns),
            "cublasDtrsm(raw metric)");
        cuda_check(cudaEventRecord(phase[3], context->compute_stream),
                   "cudaEventRecord(trsm end)");
        cuda_check(cudaEventRecord(phase[4], context->compute_stream),
                   "cudaEventRecord(prepack begin)");
        prepack_dense_b(context, shape, *buffers);
        cuda_check(cudaEventRecord(phase[5], context->compute_stream),
                   "cudaEventRecord(prepack end)");
        if (!shape.keep_dense_j_layout) {
            release_dense_source(context, buffers);
        }
        release_temporaries();
        cuda_check(cudaStreamSynchronize(context->compute_stream),
                   "cudaStreamSynchronize(raw DF build)");
        {
            float elapsed = 0.0f;
            const int pairs[3][2] = {{0, 1}, {2, 3}, {4, 5}};
            for (int index = 0; index < 3; ++index) {
                if (cudaEventElapsedTime(&elapsed, phase[pairs[index][0]],
                                         phase[pairs[index][1]]) == cudaSuccess) {
                    context->setup_phase_ms[index + 1] += elapsed;
                }
            }
            destroy_phase_events();
        }
        context->trim_setup_pool("cudaMemPoolTrimTo(raw setup)");
        return shape.keep_dense_j_layout ? temporary_bytes :
            checked_add(temporary_bytes, shape.packed_bytes,
                        "raw setup staging bytes");
    } catch (...) {
        discard_temporaries();
        throw;
    }
}

int32_t fail(int8dfk_context* context, const StatusError& error) noexcept {
    g_last_error = error.what();
    if (context) context->failure_count.fetch_add(1, std::memory_order_relaxed);
    return error.status;
}

int32_t fail_unknown(int8dfk_context* context, const char* where) noexcept {
    g_last_error = std::string(where) + ": unknown C++ exception";
    if (context) context->failure_count.fetch_add(1, std::memory_order_relaxed);
    return INT8DFK_STATUS_INTERNAL;
}

}  // namespace

extern "C" INT8DFK_API uint32_t int8dfk_abi_version(void) {
    return INT8DFK_ABI_VERSION;
}

extern "C" INT8DFK_API const char* int8dfk_schema_sha256(void) {
    return int8dfk::generated::kSchemaSha256;
}

extern "C" INT8DFK_API const char* int8dfk_last_error(void) {
    return g_last_error.c_str();
}

extern "C" INT8DFK_API int32_t int8dfk_context_create(
        const int8dfk_config_v1* config, int8dfk_context** out_context) {
    g_last_error.clear();
    if (!out_context) {
        g_last_error = "out_context is null";
        return INT8DFK_STATUS_INVALID_ARGUMENT;
    }
    *out_context = nullptr;
    try {
        auto context = std::make_unique<int8dfk_context>();
        context->init_defaults();
        context->apply_config(config, false);
        context->init_precision_grade();
        context->init_resources();
        *out_context = context.release();
        return INT8DFK_STATUS_OK;
    } catch (const StatusError& error) {
        return fail(nullptr, error);
    } catch (const std::bad_alloc&) {
        g_last_error = "host allocation failed while creating context";
        return INT8DFK_STATUS_OUT_OF_MEMORY;
    } catch (...) {
        return fail_unknown(nullptr, "int8dfk_context_create");
    }
}

extern "C" INT8DFK_API int32_t int8dfk_context_configure(
        int8dfk_context* context, const int8dfk_config_v1* config) {
    g_last_error.clear();
    if (!context) {
        g_last_error = "context is null";
        return INT8DFK_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        if (context->pending_count_locked() != 0) {
            throw StatusError(INT8DFK_STATUS_BUSY,
                              "context has in-flight work; configure is idle-only");
        }
        context->apply_config(config, true);
        return INT8DFK_STATUS_OK;
    } catch (const StatusError& error) {
        return fail(context, error);
    } catch (...) {
        return fail_unknown(context, "int8dfk_context_configure");
    }
}

extern "C" INT8DFK_API int32_t int8dfk_context_build(
        int8dfk_context* context, const int8dfk_molecule_v1* molecule,
        const int8dfk_molecule_v1* aux_molecule, const int8dfk_build_v1* build) {
    g_last_error.clear();
    if (!context) {
        g_last_error = "context is null";
        return INT8DFK_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        if (context->state != STATE_CREATED) invalid_state("context is already built; reset first");
        if (context->pending_count_locked() != 0) {
            throw StatusError(INT8DFK_STATUS_BUSY, "context has in-flight work");
        }
        context->ensure_setup_math_handles();
        // A caller-supplied tensor carries no screening provenance, so the G1
        // map stays analytic-dense no matter what a previous build left behind.
        context->pending_screen = int8dfk::native::AoPairScreen{};
        validate_molecule(molecule, "molecule");
        validate_molecule(aux_molecule, "aux_molecule");
        require_v1(build, "build");
        if (build->flags != INT8DFK_BUILD_DENSE_DF) {
            unsupported("v1 native vertical slice requires BUILD_DENSE_DF; "
                        "native libgint setup has not been selected");
        }
        validate_tensor_header(build->df_tensor, "build.df_tensor", context->device,
                               false, true);
        if (build->df_tensor.dtype != INT8DFK_DTYPE_F64 ||
                build->df_tensor.ndim != 3) {
            invalid("build.df_tensor must be f64 [naux,nao,nao]");
        }
        if (build->df_tensor.shape[1] != build->df_tensor.shape[2]) {
            invalid("build.df_tensor AO dimensions must be square");
        }
        order_after_caller_stream(build->df_tensor, "build.df_tensor");
        if (build->permutation.data || build->sym_scale.data) {
            unsupported("dense vertical slice does not yet accept permutation/sym_scale descriptors");
        }
        const DenseBuildShape shape = dense_build_shape(
            molecule, build->df_tensor, "dense", context->precision.digits,
            native_compressed_storage_requested(context));
        DenseBuildBuffers buffers = allocate_dense_buffers(context, shape);
        try {
            const cudaMemcpyKind copy_kind =
                (build->df_tensor.flags & INT8DFK_TENSOR_DEVICE)
                ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
            cuda_check(cudaMemcpyAsync(
                buffers.owned, reinterpret_cast<const void*>(build->df_tensor.data),
                shape.packed_bytes,
                copy_kind, context->compute_stream), "cudaMemcpyAsync(B resident)");
            prepack_dense_b(context, shape, buffers);
            if (!shape.keep_dense_j_layout) {
                release_dense_source(context, &buffers);
            }
            // Build is a setup boundary.  Completing this one stream makes the
            // persistent layout immediately valid without a device-wide sync.
            cuda_check(cudaStreamSynchronize(context->compute_stream),
                       "cudaStreamSynchronize(B prepack)");
            context->trim_setup_pool("cudaMemPoolTrimTo(dense setup)");
            // Construct all metadata while `buffers` is still covered by this
            // cleanup scope.  Passing a literal directly to the by-value
            // commit parameter would construct its std::string after this
            // try block, where an allocation failure leaked the buffers.
            std::string raw_input_layout = "orthonormal-dense";
            commit_dense_build(context, shape, molecule, &buffers,
                               tensor_build_source(build->df_tensor), false,
                               shape.keep_dense_j_layout ? 0 : shape.packed_bytes,
                               std::move(raw_input_layout));
        } catch (...) {
            discard_dense_buffers(context, &buffers);
            throw;
        }
        return INT8DFK_STATUS_OK;
    } catch (const StatusError& error) {
        return fail(context, error);
    } catch (...) {
        return fail_unknown(context, "int8dfk_context_build");
    }
}

extern "C" INT8DFK_API int32_t int8dfk_context_build_raw(
        int8dfk_context* context, const int8dfk_molecule_v1* molecule,
        const int8dfk_molecule_v1* aux_molecule,
        const int8dfk_raw_build_v1* build) {
    g_last_error.clear();
    if (!context) {
        g_last_error = "context is null";
        return INT8DFK_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        if (context->state != STATE_CREATED) invalid_state("context is already built; reset first");
        if (context->pending_count_locked() != 0) {
            throw StatusError(INT8DFK_STATUS_BUSY, "context has in-flight work");
        }
        context->ensure_setup_math_handles();
        context->pending_screen = int8dfk::native::AoPairScreen{};
        validate_molecule(molecule, "molecule");
        validate_molecule(aux_molecule, "aux_molecule");
        require_v1(build, "raw_build");
        if (build->flags != INT8DFK_BUILD_RAW_DF) {
            invalid("raw_build.flags must select exactly BUILD_RAW_DF");
        }
        validate_tensor_header(build->int3c, "raw_build.int3c", context->device,
                               false, true, true);
        validate_tensor_header(build->metric, "raw_build.metric", context->device,
                               false, true);
        if (build->int3c.dtype != INT8DFK_DTYPE_F64 ||
                build->int3c.ndim != 3 ||
                build->int3c.shape[1] != build->int3c.shape[2]) {
            invalid("raw_build.int3c must be f64 [naux,nao,nao]");
        }
        if (build->metric.dtype != INT8DFK_DTYPE_F64 ||
                build->metric.ndim != 2 ||
                build->metric.shape[0] != build->int3c.shape[0] ||
                build->metric.shape[1] != build->int3c.shape[0]) {
            invalid("raw_build.metric must be f64 [naux,naux]");
        }
        order_after_caller_stream(build->int3c, "raw_build.int3c");
        order_after_caller_stream(build->metric, "raw_build.metric");
        const DenseBuildShape shape = dense_build_shape(
            molecule, build->int3c, "raw DF", context->precision.digits,
            native_compressed_storage_requested(context));
        const bool int3c_host = (build->int3c.flags & INT8DFK_TENSOR_HOST) != 0;
        bool int3c_zero_strides = true;
        for (uint32_t i = 0; i < build->int3c.ndim; ++i) {
            int3c_zero_strides &= build->int3c.strides[i] == 0;
        }
        const int64_t scalar_bytes = static_cast<int64_t>(sizeof(double));
        const bool int3c_contiguous = int3c_zero_strides ||
            (build->int3c.strides[2] == scalar_bytes &&
             build->int3c.strides[1] == shape.nao * scalar_bytes &&
             build->int3c.strides[0] == shape.nao * shape.nao * scalar_bytes);
        // NumPy transpose(2,0,1) over PySCF's contiguous [mu,nu,P] result is a
        // zero-copy logical [P,mu,nu] view with this exact stride pattern.
        const bool int3c_host_mnp_view = int3c_host && !int3c_contiguous &&
            build->int3c.strides[0] == scalar_bytes &&
            build->int3c.strides[2] == shape.naux * scalar_bytes &&
            build->int3c.strides[1] == shape.nao * shape.naux * scalar_bytes;
        // PySCF currently returns Fortran-contiguous [mu,nu,P].  Its logical
        // transpose has contiguous P planes with Fortran AO order.  Copying
        // those bytes into C-order [P,mu,nu] transposes each AO plane, which is
        // bit-preserving because int3c2e(P,mu,nu) is AO-symmetric by contract.
        const bool int3c_host_symmetric_planes = int3c_host && !int3c_contiguous &&
            build->int3c.strides[0] == shape.nao * shape.nao * scalar_bytes &&
            build->int3c.strides[1] == scalar_bytes &&
            build->int3c.strides[2] == shape.nao * scalar_bytes;
        if (!int3c_contiguous && !int3c_host_mnp_view &&
                !int3c_host_symmetric_planes) {
            invalid("raw_build.int3c host strides must be contiguous [P,mu,nu] "
                    "or a supported PySCF [mu,nu,P] transpose view");
        }
        DenseBuildBuffers buffers = allocate_dense_buffers(context, shape);
        double* int3c_staging = nullptr;
        uint64_t int3c_staging_bytes = 0;
        try {
            int64_t int3c_chunk_mu = 0;
            if (int3c_host_mnp_view) {
                constexpr uint64_t kTransposeStagingLimit = UINT64_C(64) * 1024 * 1024;
                const uint64_t bytes_per_mu = checked_mul(
                    checked_mul(static_cast<uint64_t>(shape.nao),
                                static_cast<uint64_t>(shape.naux),
                                "raw int3c transpose elements per mu"),
                    sizeof(double), "raw int3c transpose bytes per mu");
                int3c_chunk_mu = static_cast<int64_t>(std::max<uint64_t>(
                    1, std::min<uint64_t>(static_cast<uint64_t>(shape.nao),
                        kTransposeStagingLimit / std::max<uint64_t>(1, bytes_per_mu))));
                int3c_staging_bytes = checked_mul(
                    static_cast<uint64_t>(int3c_chunk_mu), bytes_per_mu,
                    "raw int3c transpose staging bytes");
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&int3c_staging),
                               int3c_staging_bytes, context->memory_pool,
                               context->compute_stream),
                               "cudaMallocFromPoolAsync(raw int3c transpose staging)");
            }
            if (int3c_host_mnp_view) {
                const auto* source = reinterpret_cast<const unsigned char*>(
                    build->int3c.data);
                const uint64_t bytes_per_mu = checked_mul(
                    checked_mul(static_cast<uint64_t>(shape.nao),
                                static_cast<uint64_t>(shape.naux),
                                "raw int3c chunk elements per mu"),
                    sizeof(double), "raw int3c chunk bytes per mu");
                for (int64_t mu0 = 0; mu0 < shape.nao; mu0 += int3c_chunk_mu) {
                    const int64_t count = std::min<int64_t>(
                        int3c_chunk_mu, shape.nao - mu0);
                    const uint64_t copy_bytes = checked_mul(
                        static_cast<uint64_t>(count), bytes_per_mu,
                        "raw int3c chunk copy bytes");
                    cuda_check(cudaMemcpyAsync(
                        int3c_staging,
                        source + static_cast<uint64_t>(mu0) * bytes_per_mu,
                        copy_bytes, cudaMemcpyHostToDevice,
                        context->compute_stream),
                        "cudaMemcpyAsync(raw int3c [mu,nu,P] chunk)");
                    const int transpose_status =
                        int8dfk_sm100_transpose_int3c_mnp_to_pmn(
                            reinterpret_cast<uint64_t>(context->compute_stream),
                            int3c_staging, buffers.owned, mu0, count,
                            shape.naux, shape.nao);
                    cuda_check(static_cast<cudaError_t>(transpose_status),
                               "sm100 transpose raw int3c [mu,nu,P]");
                }
                cuda_check(cudaFreeAsync(int3c_staging, context->compute_stream),
                           "cudaFreeAsync(raw int3c transpose staging)");
                int3c_staging = nullptr;
            } else {
                const cudaMemcpyKind int3c_copy_kind =
                    (build->int3c.flags & INT8DFK_TENSOR_DEVICE)
                    ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
                cuda_check(cudaMemcpyAsync(
                    buffers.owned, reinterpret_cast<const void*>(build->int3c.data),
                    shape.packed_bytes, int3c_copy_kind, context->compute_stream),
                    "cudaMemcpyAsync(raw int3c)");
            }
            const uint64_t factor_temporary = factorize_raw_buffers(
                context, shape, build->metric, &buffers);
            const uint64_t ingestion_temporary = checked_add(
                int3c_staging_bytes,
                shape.keep_dense_j_layout ? 0 : shape.packed_bytes,
                "raw ingestion temporary bytes");
            std::string raw_input_layout = int3c_host_mnp_view
                ? "host-mnp-transpose-view"
                : int3c_host_symmetric_planes
                    ? "host-pyscf-symmetric-planes"
                    : int3c_host ? "host-contiguous" : "device-contiguous";
            commit_dense_build(context, shape, molecule, &buffers,
                               tensor_build_source(build->int3c, &build->metric),
                               true, std::max(factor_temporary,
                                              ingestion_temporary),
                               std::move(raw_input_layout));
        } catch (...) {
            if (int3c_staging) {
                (void)cudaFreeAsync(int3c_staging, context->compute_stream);
                int3c_staging = nullptr;
            }
            discard_dense_buffers(context, &buffers);
            throw;
        }
        return INT8DFK_STATUS_OK;
    } catch (const StatusError& error) {
        return fail(context, error);
    } catch (...) {
        return fail_unknown(context, "int8dfk_context_build_raw");
    }
}

extern "C" INT8DFK_API int32_t int8dfk_context_build_raw_stream(
        int8dfk_context* context, const int8dfk_molecule_v1* molecule,
        const int8dfk_molecule_v1* aux_molecule,
        const int8dfk_raw_stream_build_v1* build) {
    g_last_error.clear();
    if (!context) {
        g_last_error = "context is null";
        return INT8DFK_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        if (context->state != STATE_CREATED) {
            invalid_state("context is already built; reset first");
        }
        if (context->pending_count_locked() != 0) {
            throw StatusError(INT8DFK_STATUS_BUSY, "context has in-flight work");
        }
        context->ensure_setup_math_handles();
        context->pending_screen = int8dfk::native::AoPairScreen{};
        validate_molecule(molecule, "molecule");
        validate_molecule(aux_molecule, "aux_molecule");
        require_v1(build, "raw_stream_build");
        if (build->flags != INT8DFK_BUILD_RAW_DF) {
            invalid("raw_stream_build.flags must select exactly BUILD_RAW_DF");
        }
        if (!build->provider) invalid("raw_stream_build.provider is null");
        if (build->naux <= 0 || build->nao <= 0 || build->max_chunk_aux <= 0) {
            invalid("raw_stream_build dimensions/chunk size must be positive");
        }
        if (build->max_chunk_aux > build->naux) {
            invalid("raw_stream_build.max_chunk_aux exceeds naux");
        }
        validate_tensor_header(build->metric, "raw_stream_build.metric",
                               context->device, false, true);
        if (build->metric.dtype != INT8DFK_DTYPE_F64 ||
                build->metric.ndim != 2 ||
                build->metric.shape[0] != build->naux ||
                build->metric.shape[1] != build->naux) {
            invalid("raw_stream_build.metric must be f64 [naux,naux]");
        }
        order_after_caller_stream(build->metric, "raw_stream_build.metric");

        int8dfk_tensor_v1 raw_desc{};
        raw_desc.abi_version = INT8DFK_ABI_VERSION;
        raw_desc.struct_size = sizeof(raw_desc);
        raw_desc.flags = INT8DFK_TENSOR_DEVICE | INT8DFK_TENSOR_READONLY;
        raw_desc.dtype = INT8DFK_DTYPE_F64;
        raw_desc.device_ordinal = context->device;
        raw_desc.ndim = 3;
        raw_desc.shape[0] = build->naux;
        raw_desc.shape[1] = build->nao;
        raw_desc.shape[2] = build->nao;
        const DenseBuildShape shape = dense_build_shape(
            molecule, raw_desc, "raw streamed DF", context->precision.digits,
            native_compressed_storage_requested(context));
        DenseBuildBuffers buffers = allocate_dense_buffers(context, shape);
        uint64_t chunks = 0;
        try {
            int64_t offset = 0;
            while (offset < shape.naux) {
                const int64_t requested = std::min<int64_t>(
                    build->max_chunk_aux, shape.naux - offset);
                int8dfk_tensor_v1 chunk{};
                const int32_t provider_status = build->provider(
                    build->user_data, offset, requested, &chunk);
                if (provider_status != 0) {
                    std::ostringstream out;
                    out << "raw chunk provider failed at auxiliary offset " << offset
                        << " with status " << provider_status;
                    invalid(out.str());
                }
                validate_tensor_header(chunk, "raw_stream chunk", context->device,
                                       false, true, true);
                if ((chunk.flags & INT8DFK_TENSOR_HOST) == 0 ||
                        chunk.dtype != INT8DFK_DTYPE_F64 || chunk.ndim != 3 ||
                        chunk.shape[0] <= 0 || chunk.shape[0] > requested ||
                        chunk.shape[1] != shape.nao || chunk.shape[2] != shape.nao) {
                    invalid("raw stream provider must return host f64 "
                            "[1..max_aux,nao,nao]");
                }
                bool zero_strides = true;
                for (uint32_t i = 0; i < chunk.ndim; ++i) {
                    zero_strides &= chunk.strides[i] == 0;
                }
                const int64_t item = static_cast<int64_t>(sizeof(double));
                const bool contiguous = zero_strides ||
                    (chunk.strides[2] == item &&
                     chunk.strides[1] == shape.nao * item &&
                     chunk.strides[0] == shape.nao * shape.nao * item);
                const bool symmetric_fortran_planes =
                    chunk.strides[0] == shape.nao * shape.nao * item &&
                    chunk.strides[1] == item &&
                    chunk.strides[2] == shape.nao * item;
                if (!contiguous && !symmetric_fortran_planes) {
                    invalid("raw stream chunk must be C-contiguous or PySCF "
                            "symmetric Fortran AO planes");
                }
                const uint64_t chunk_elements = checked_mul(
                    static_cast<uint64_t>(chunk.shape[0]), shape.nao2,
                    "raw stream chunk elements");
                const uint64_t chunk_bytes = checked_mul(
                    chunk_elements, sizeof(double), "raw stream chunk bytes");
                double* destination = buffers.owned +
                    checked_mul(static_cast<uint64_t>(offset), shape.nao2,
                                "raw stream destination offset");
                cuda_check(cudaMemcpyAsync(
                    destination, reinterpret_cast<const void*>(chunk.data), chunk_bytes,
                    cudaMemcpyHostToDevice, context->compute_stream),
                    "cudaMemcpyAsync(raw stream chunk)");
                // The callback may release/reuse this host allocation on its next
                // invocation.  Complete only the private setup stream here; no
                // device-wide synchronization is introduced.
                cuda_check(cudaStreamSynchronize(context->compute_stream),
                           "cudaStreamSynchronize(raw stream chunk ownership)");
                offset += chunk.shape[0];
                ++chunks;
            }
            const uint64_t temporary_bytes = factorize_raw_buffers(
                context, shape, build->metric, &buffers);
            std::string raw_input_layout = "host-chunk-provider";
            commit_dense_build(context, shape, molecule, &buffers,
                               DENSE_SOURCE_HOST, true, temporary_bytes,
                               std::move(raw_input_layout));
        } catch (...) {
            discard_dense_buffers(context, &buffers);
            throw;
        }
        ++context->raw_stream_builds;
        context->raw_stream_chunks += chunks;
        return INT8DFK_STATUS_OK;
    } catch (const StatusError& error) {
        return fail(context, error);
    } catch (...) {
        return fail_unknown(context, "int8dfk_context_build_raw_stream");
    }
}

extern "C" INT8DFK_API int32_t int8dfk_context_build_gint(
        int8dfk_context* context, const int8dfk_molecule_v1* molecule,
        const int8dfk_molecule_v1* aux_molecule,
        const int8dfk_gint_build_v1* build) {
    const auto build_gint_begin = std::chrono::steady_clock::now();
    g_last_error.clear();
    if (!context) {
        g_last_error = "context is null";
        return INT8DFK_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        if (context->state != STATE_CREATED) {
            invalid_state("context is already built; reset first");
        }
        if (context->pending_count_locked() != 0) {
            throw StatusError(INT8DFK_STATUS_BUSY, "context has in-flight work");
        }
        context->ensure_setup_math_handles();
        validate_molecule(molecule, "molecule");
        validate_molecule(aux_molecule, "aux_molecule");
        require_v1(build, "gint_build");
        if (build->flags != INT8DFK_BUILD_GINT_DF) {
            invalid("gint_build.flags must select exactly BUILD_GINT_DF");
        }
        if (!std::isfinite(build->screening_cutoff) ||
                build->screening_cutoff <= 0.0 ||
                build->screening_cutoff >= 1.0) {
            invalid("gint_build.screening_cutoff must be finite and between 0 and 1");
        }
        if (build->nao <= 0 || build->naux <= 0) {
            invalid("gint_build nao/naux must be positive");
        }
        if (build->nao > std::numeric_limits<int>::max() ||
                build->naux > std::numeric_limits<int>::max()) {
            unsupported("gint_build dimensions exceed int32 library limits");
        }

        int8dfk::native::GintHostPlan native_host_plan;
        int8dfk_gint_build_v1 native_build{};
        const bool native_basis_preprocessing =
            build->group_shell_offsets.data == 0;
        bool compact_native_transforms = false;
        if (native_basis_preprocessing) {
            if (build->total_atm.data != 0 || build->total_bas.data != 0 ||
                    build->total_env.data != 0 || build->ao_loc.data != 0 ||
                    build->ao_order.data != 0 || build->ao_transform.data != 0 ||
                    build->aux_transform.data != 0) {
                invalid("gint_build native basis mode requires all host plan tensors empty");
            }
            auto config_group_size = [&](const char* name, int fallback) {
                const auto it = context->config_find(name);
                if (it == context->config.end()) {
                    invalid(std::string("native config is missing ") + name);
                }
                char* end = nullptr;
                errno = 0;
                const long long parsed = std::strtoll(
                    it->second.value.c_str(), &end, 10);
                if (errno || end == it->second.value.c_str() || *end != '\0' ||
                        parsed > std::numeric_limits<int>::max()) {
                    invalid(std::string(name) + " is not a native int32 group size");
                }
                if (parsed == 0) return fallback;
                if (parsed < 0) {
                    invalid(std::string(name) + " must be nonnegative");
                }
                return static_cast<int>(parsed);
            };
            try {
                const auto compact_transform_it =
                    context->config_find("INT8_PB_COMPACT_TRANSFORMS");
                if (compact_transform_it == context->config.end()) {
                    invalid("native config is missing "
                            "INT8_PB_COMPACT_TRANSFORMS");
                }
                const auto host_plan_async_it =
                    context->config_find("INT8_NATIVE_HOST_PLAN_ASYNC");
                if (host_plan_async_it == context->config.end()) {
                    invalid("native config is missing "
                            "INT8_NATIVE_HOST_PLAN_ASYNC");
                }
                native_host_plan = int8dfk::native::make_gint_host_plan(
                    *molecule, *aux_molecule,
                    config_group_size("INT8_PB_GROUP_SIZE", 128),
                    config_group_size("INT8_PB_GROUP_SIZE_AUX", 1024),
                    nullptr, compact_transform_it->second.value != "1",
                    host_plan_async_it->second.value == "1");
                compact_native_transforms =
                    native_host_plan.compact_transforms;
                for (size_t phase = 0;
                        phase < native_host_plan.profile_ms.size(); ++phase) {
                    context->setup_preprocess_ms[phase] +=
                        native_host_plan.profile_ms[phase];
                }
                if (native_host_plan.nao != build->nao ||
                        native_host_plan.naux != build->naux) {
                    invalid("gint_build nao/naux do not match native molecule preprocessing");
                }
                int8dfk::native::bind_gint_host_plan(
                    native_host_plan, *build, &native_build);
                build = &native_build;
            } catch (const int8dfk::native::GintPlanError& error) {
                throw StatusError(error.status, error.what());
            }
        }
        if (build->nao_cart <= 0 || build->naux_cart <= 0 ||
                build->ao_pair_types <= 0 || build->aux_types <= 0) {
            invalid("gint_build Cartesian dimensions/type counts must be positive");
        }
        if (build->nao_cart > std::numeric_limits<int>::max() ||
                build->naux_cart > std::numeric_limits<int>::max() ||
                build->ao_pair_types > std::numeric_limits<int>::max() ||
                build->aux_types > std::numeric_limits<int>::max()) {
            unsupported("gint_build dimensions exceed int32 library limits");
        }
        auto host_tensor = [&](const int8dfk_tensor_v1& tensor,
                               const char* label, uint32_t dtype,
                               uint32_t ndim) {
            validate_tensor_header(tensor, label, context->device, false, true);
            if ((tensor.flags & INT8DFK_TENSOR_HOST) == 0 ||
                    tensor.dtype != dtype || tensor.ndim != ndim) {
                std::ostringstream out;
                out << label << " must be a C-contiguous host tensor with dtype "
                    << dtype << " and rank " << ndim;
                invalid(out.str());
            }
        };
        host_tensor(build->total_atm, "gint_build.total_atm", INT8DFK_DTYPE_I32, 2);
        host_tensor(build->total_bas, "gint_build.total_bas", INT8DFK_DTYPE_I32, 2);
        host_tensor(build->total_env, "gint_build.total_env", INT8DFK_DTYPE_F64, 1);
        host_tensor(build->ao_loc, "gint_build.ao_loc", INT8DFK_DTYPE_I32, 1);
        host_tensor(build->group_shell_offsets,
                    "gint_build.group_shell_offsets", INT8DFK_DTYPE_I32, 1);
        host_tensor(build->ao_order, "gint_build.ao_order",
                    INT8DFK_DTYPE_I32, 1);
        if (compact_native_transforms) {
            auto compact_transform_tensor = [&](const int8dfk_tensor_v1& tensor,
                                                const char* label) {
                require_v1(&tensor, label);
                if (tensor.data != 0 ||
                        tensor.flags != (INT8DFK_TENSOR_HOST |
                                         INT8DFK_TENSOR_READONLY) ||
                        tensor.dtype != INT8DFK_DTYPE_F64 ||
                        tensor.device_ordinal != -1 || tensor.ndim != 2) {
                    invalid(std::string(label) +
                            " must be an internal null-data host f64 matrix");
                }
            };
            compact_transform_tensor(
                build->ao_transform, "gint_build.ao_transform");
            compact_transform_tensor(
                build->aux_transform, "gint_build.aux_transform");
        } else {
            host_tensor(build->ao_transform, "gint_build.ao_transform",
                        INT8DFK_DTYPE_F64, 2);
            host_tensor(build->aux_transform, "gint_build.aux_transform",
                        INT8DFK_DTYPE_F64, 2);
        }

        auto reserved_empty = [](const int8dfk_tensor_v1& tensor,
                                 const char* label) {
            if (tensor.data != 0) {
                invalid(std::string(label) +
                        " is reserved; native screening metadata must be empty");
            }
        };
        reserved_empty(build->bas_pair2shls, "gint_build.bas_pair2shls");
        reserved_empty(build->bas_pairs_locs, "gint_build.bas_pairs_locs");
        reserved_empty(build->ao_i_offsets, "gint_build.ao_i_offsets");
        reserved_empty(build->ao_j_offsets, "gint_build.ao_j_offsets");
        reserved_empty(build->ao_i_sizes, "gint_build.ao_i_sizes");
        reserved_empty(build->ao_j_sizes, "gint_build.ao_j_sizes");
        reserved_empty(build->ao_i_sph_offsets,
                       "gint_build.ao_i_sph_offsets");
        reserved_empty(build->ao_j_sph_offsets,
                       "gint_build.ao_j_sph_offsets");
        reserved_empty(build->ao_i_sph_sizes,
                       "gint_build.ao_i_sph_sizes");
        reserved_empty(build->ao_j_sph_sizes,
                       "gint_build.ao_j_sph_sizes");
        reserved_empty(build->aux_offsets, "gint_build.aux_offsets");

        const long double group_root =
            (std::sqrt(1.0L + 8.0L * build->ao_pair_types) - 1.0L) / 2.0L;
        const int64_t ao_group_count = static_cast<int64_t>(group_root);
        if (ao_group_count <= 0 ||
                ao_group_count * (ao_group_count + 1) / 2 !=
                    build->ao_pair_types) {
            invalid("gint_build.ao_pair_types is not a triangular group count");
        }
        const int64_t total_types = build->ao_pair_types + build->aux_types;
        if (total_types <= 0 || total_types > std::numeric_limits<int>::max()) {
            unsupported("gint_build total contraction-product types exceed int32");
        }
        if (build->total_atm.shape[1] != 6 ||
                build->total_bas.shape[1] != 8 ||
                build->total_atm.shape[0] <
                    static_cast<int64_t>(molecule->atm_rows) ||
                build->total_atm.shape[0] > std::numeric_limits<int>::max() ||
                build->total_bas.shape[0] > std::numeric_limits<int>::max() ||
                build->ao_loc.shape[0] != build->total_bas.shape[0] + 1 ||
                build->group_shell_offsets.shape[0] !=
                    ao_group_count + build->aux_types + 2 ||
                build->ao_order.shape[0] != build->nao ||
                build->ao_transform.shape[0] != build->nao_cart ||
                build->ao_transform.shape[1] != build->nao ||
                build->aux_transform.shape[0] != build->naux_cart ||
                build->aux_transform.shape[1] != build->naux) {
            invalid("gint_build tensor shapes are inconsistent with dimensions");
        }
        constexpr int kAtmSlots = 6;
        constexpr int kBasSlots = 8;
        constexpr int kAtomOf = 0;
        constexpr int kAngularOf = 1;
        constexpr int kNprimOf = 2;
        constexpr int kNctrOf = 3;
        constexpr int kPtrExp = 5;
        constexpr int kPtrCoeff = 6;
        constexpr int kPtrCoord = 1;
        const auto* ao_loc = reinterpret_cast<const int*>(build->ao_loc.data);
        const auto* group_shell_offsets = reinterpret_cast<const int*>(
            build->group_shell_offsets.data);
        const auto* ao_order = reinterpret_cast<const int*>(build->ao_order.data);
        const auto* total_atm = reinterpret_cast<const int*>(
            build->total_atm.data);
        const auto* total_bas = reinterpret_cast<const int*>(
            build->total_bas.data);
        const auto* total_env = reinterpret_cast<const double*>(
            build->total_env.data);
        const int total_nbas = static_cast<int>(build->total_bas.shape[0]);
        const int64_t total_cart = build->nao_cart + 1 + build->naux_cart;
        if (total_cart > std::numeric_limits<int>::max()) {
            unsupported("gint_build total Cartesian AO count exceeds int32");
        }
        if (ao_loc[0] != 0 || ao_loc[build->total_bas.shape[0]] != total_cart) {
            invalid("gint_build.ao_loc endpoints do not match Cartesian dimensions");
        }
        for (int64_t i = 0; i < build->total_bas.shape[0]; ++i) {
            if (ao_loc[i] > ao_loc[i + 1]) {
                invalid("gint_build.ao_loc must be monotonic");
            }
        }

        if (group_shell_offsets[0] != 0) {
            invalid("gint_build.group_shell_offsets must start at AO shell 0");
        }
        for (int64_t group = 0; group < ao_group_count; ++group) {
            if (group_shell_offsets[group] >= group_shell_offsets[group + 1]) {
                invalid("gint_build.group_shell_offsets must be monotonic");
            }
        }
        const int fake_shell = group_shell_offsets[ao_group_count];
        const auto* aux_group_shell_offsets =
            group_shell_offsets + ao_group_count + 1;
        if (fake_shell <= 0 || fake_shell >= total_nbas ||
                aux_group_shell_offsets[0] != fake_shell + 1 ||
                aux_group_shell_offsets[build->aux_types] != total_nbas) {
            invalid("gint_build.group_shell_offsets endpoints do not match basis sections");
        }
        for (int64_t group = 0; group < build->aux_types; ++group) {
            if (aux_group_shell_offsets[group] >=
                    aux_group_shell_offsets[group + 1]) {
                invalid("gint_build.group_shell_offsets must be monotonic");
            }
        }
        if (ao_loc[fake_shell] != build->nao_cart ||
                ao_loc[fake_shell + 1] != build->nao_cart + 1) {
            invalid("gint_build fake shell is not the unit Cartesian separator");
        }

        std::vector<int> ao_cart_group_offsets(
            static_cast<size_t>(ao_group_count + 1));
        // Angular momentum per AO group -- uniform inside a group, checked
        // below.  The c2s kernel dispatches on it.
        std::vector<int> ao_group_angular(static_cast<size_t>(ao_group_count));
        std::vector<int> ao_sph_group_offsets(
            static_cast<size_t>(ao_group_count + 1));
        // Spherical AO extent per AO shell, indexed by the global shell id the
        // screened pair list uses.  Filled in the group walk below, which is
        // the only place `nao_shell` is derived.
        std::vector<int8dfk::native::ShellAoRange> shell_ao_ranges(
            static_cast<size_t>(fake_shell));
        ao_sph_group_offsets[0] = 0;
        int previous_ao_angular = -1;
        for (int64_t group = 0; group < ao_group_count; ++group) {
            const int shell0 = group_shell_offsets[group];
            const int shell1 = group_shell_offsets[group + 1];
            ao_cart_group_offsets[static_cast<size_t>(group)] = ao_loc[shell0];
            const int angular = total_bas[
                shell0 * kBasSlots + kAngularOf];
            const int nprim = total_bas[shell0 * kBasSlots + kNprimOf];
            if (angular < 0 || angular > 4) {
                unsupported("vendored libgint supports AO angular momentum 0..4");
            }
            if (angular < previous_ao_angular || nprim <= 0) {
                invalid("gint_build AO groups must be sorted by angular momentum");
            }
            previous_ao_angular = angular;
            ao_group_angular[static_cast<size_t>(group)] = angular;
            const int ncart_shell = (angular + 1) * (angular + 2) / 2;
            const int nao_shell = molecule->cart ? ncart_shell : 2 * angular + 1;
            for (int shell = shell0; shell < shell1; ++shell) {
                const int* row = total_bas + shell * kBasSlots;
                if (row[kAngularOf] != angular || row[kNprimOf] != nprim ||
                        row[kNctrOf] != 1 ||
                        ao_loc[shell + 1] - ao_loc[shell] != ncart_shell) {
                    invalid("gint_build AO groups must be segmented and uniform");
                }
            }
            for (int shell = shell0; shell < shell1; ++shell) {
                auto& range = shell_ao_ranges[static_cast<size_t>(shell)];
                range.sph_offset = static_cast<int32_t>(
                    ao_sph_group_offsets[group] + (shell - shell0) * nao_shell);
                range.sph_size = static_cast<int32_t>(nao_shell);
            }
            const int64_t next_sph =
                static_cast<int64_t>(ao_sph_group_offsets[group]) +
                static_cast<int64_t>(shell1 - shell0) * nao_shell;
            if (next_sph > std::numeric_limits<int>::max()) {
                unsupported("gint_build transformed AO offsets exceed int32");
            }
            ao_sph_group_offsets[static_cast<size_t>(group + 1)] =
                static_cast<int>(next_sph);
        }
        ao_cart_group_offsets[static_cast<size_t>(ao_group_count)] =
            ao_loc[fake_shell];
        if (ao_cart_group_offsets.back() != build->nao_cart ||
                ao_sph_group_offsets.back() != build->nao) {
            invalid("gint_build AO group dimensions do not match nao");
        }

        std::vector<unsigned char> order_seen(static_cast<size_t>(build->nao), 0);
        for (int64_t i = 0; i < build->nao; ++i) {
            if (ao_order[i] < 0 || ao_order[i] >= build->nao ||
                    order_seen[static_cast<size_t>(ao_order[i])]++) {
                invalid("gint_build.ao_order must be a permutation of 0..nao-1");
            }
        }

        std::vector<int> aux_offsets_storage(
            static_cast<size_t>(build->aux_types + 1));
        const int aux_cart_base = static_cast<int>(build->nao_cart) + 1;
        for (int64_t group = 0; group <= build->aux_types; ++group) {
            aux_offsets_storage[static_cast<size_t>(group)] =
                ao_loc[aux_group_shell_offsets[group]] - aux_cart_base;
        }
        if (aux_offsets_storage.front() != 0 ||
                aux_offsets_storage.back() != build->naux_cart) {
            invalid("gint_build auxiliary group dimensions do not match naux_cart");
        }

        // Native FP64 McMurchie-Davidson Schwarz matrix; PySCF's
        // `CVHFnr_int2e_q_cond` is no longer in the closure.  Validated against
        // it on the molecule set: never drops a pair PySCF keeps, and where the
        // two differ the closed form sides with this evaluator (libcint's own
        // primitive screening truncates those pairs).
        const uint64_t q_cond_elements = checked_mul(
            static_cast<uint64_t>(fake_shell),
            static_cast<uint64_t>(fake_shell),
            "native shell screening matrix");
        // schwarz_q_cond writes both triangles of every element.  Value-
        // initializing this potentially hundreds-of-MiB matrix first added a
        // full host memory pass before the actual evaluator touched it; that
        // pass was hidden inside setup_host_ms[0] and never contributed to the
        // q_cond timer.  Use uninitialized storage and keep the allocation
        // receipt explicit instead.
        const auto q_cond_storage_begin = std::chrono::steady_clock::now();
        std::unique_ptr<double[]> q_cond(new double[
            static_cast<size_t>(q_cond_elements)]);
        context->setup_host_detail_ms[0] +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - q_cond_storage_begin)
                .count();
        {
            const auto schwarz_begin = std::chrono::steady_clock::now();
            const auto status = int8dfk::native::schwarz_q_cond(
                total_atm, static_cast<int>(molecule->atm_rows), total_bas,
                fake_shell, total_env, q_cond.get());
            if (status != int8dfk::native::QCondStatus::kOk) {
                unsupported(
                    status == int8dfk::native::QCondStatus::kUnsupportedAngular
                        ? "native Schwarz screening supports angular momentum "
                          "up to l=6"
                        : status ==
                              int8dfk::native::QCondStatus::kUnsupportedContraction
                        ? "native Schwarz screening requires segmented shells "
                          "(nctr == 1)"
                        : "native Schwarz screening received invalid basis "
                          "descriptors");
            }
            context->setup_host_ms[5] +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - schwarz_begin).count();
        }

        std::vector<int> pair_bra;
        std::vector<int> pair_ket;
        std::vector<int> pair_locs_storage;
        std::vector<int> i_offsets_storage;
        std::vector<int> j_offsets_storage;
        std::vector<int> i_sizes_storage;
        std::vector<int> j_sizes_storage;
        std::vector<int> i_sph_offsets_storage;
        std::vector<int> j_sph_offsets_storage;
        std::vector<int> i_sph_sizes_storage;
        std::vector<int> j_sph_sizes_storage;
        std::vector<int> i_angular_storage;
        std::vector<int> j_angular_storage;
        pair_locs_storage.reserve(static_cast<size_t>(total_types + 1));
        i_offsets_storage.reserve(static_cast<size_t>(build->ao_pair_types));
        j_offsets_storage.reserve(static_cast<size_t>(build->ao_pair_types));
        i_sizes_storage.reserve(static_cast<size_t>(build->ao_pair_types));
        j_sizes_storage.reserve(static_cast<size_t>(build->ao_pair_types));
        i_sph_offsets_storage.reserve(static_cast<size_t>(build->ao_pair_types));
        j_sph_offsets_storage.reserve(static_cast<size_t>(build->ao_pair_types));
        i_sph_sizes_storage.reserve(static_cast<size_t>(build->ao_pair_types));
        j_sph_sizes_storage.reserve(static_cast<size_t>(build->ao_pair_types));
        pair_locs_storage.push_back(0);
        uint64_t screening_total = 0;
        uint64_t screening_kept = 0;
        auto finish_pair_type = [&]() {
            if (pair_bra.size() >
                    static_cast<size_t>(std::numeric_limits<int>::max())) {
                unsupported("native shell-pair list exceeds int32");
            }
            pair_locs_storage.push_back(static_cast<int>(pair_bra.size()));
        };
        for (int64_t p = 0; p < ao_group_count; ++p) {
            const int p0 = group_shell_offsets[p];
            const int p1 = group_shell_offsets[p + 1];
            for (int64_t q = 0; q <= p; ++q) {
                const int q0 = group_shell_offsets[q];
                const int q1 = group_shell_offsets[q + 1];
                i_offsets_storage.push_back(ao_cart_group_offsets[p]);
                j_offsets_storage.push_back(ao_cart_group_offsets[q]);
                i_sizes_storage.push_back(
                    ao_cart_group_offsets[p + 1] - ao_cart_group_offsets[p]);
                j_sizes_storage.push_back(
                    ao_cart_group_offsets[q + 1] - ao_cart_group_offsets[q]);
                i_angular_storage.push_back(ao_group_angular[p]);
                j_angular_storage.push_back(ao_group_angular[q]);
                i_sph_offsets_storage.push_back(ao_sph_group_offsets[p]);
                j_sph_offsets_storage.push_back(ao_sph_group_offsets[q]);
                i_sph_sizes_storage.push_back(
                    ao_sph_group_offsets[p + 1] - ao_sph_group_offsets[p]);
                j_sph_sizes_storage.push_back(
                    ao_sph_group_offsets[q + 1] - ao_sph_group_offsets[q]);
                // Inside a diagonal group the tile holds both (i, j) and
                // (j, i), so enumerating all of them integrates every
                // off-diagonal shell pair twice.  Legacy drops the upper
                // triangle (`g4x/df/int3c2e.py:1648`, reached with
                // `diag_block_with_triu=False` from
                // `int8_scf/pairblock_gen.py:253`), and this slice already has
                // what makes that safe: `symmetrize_int3c_upper` runs on every
                // diagonal Cartesian block and mirrors the missing shell-block
                // half into the empty one.  It deliberately preserves both
                // halves inside each diagonal shell square, as legacy does.
                // Values are unchanged; what changes is that the shell-pair
                // total stops exceeding the triangle (36,505 against 30,381 at
                // c40h82) and becomes comparable with legacy's.
                const bool diagonal_group = p == q;
                for (int i = p0; i < p1; ++i) {
                    for (int j = q0; j < q1; ++j) {
                        if (diagonal_group && i < j) continue;
                        ++screening_total;
                        if (q_cond[static_cast<size_t>(i) * fake_shell + j] >
                                build->screening_cutoff) {
                            pair_bra.push_back(i);
                            pair_ket.push_back(j);
                            ++screening_kept;
                        }
                    }
                }
                finish_pair_type();
            }
        }
        // The auxiliary entries appended below share the list but are not AO
        // pairs, so the screen boundary has to be taken here.
        const int64_t ao_pair_count = static_cast<int64_t>(pair_bra.size());
        for (int64_t group = 0; group < build->aux_types; ++group) {
            for (int shell = aux_group_shell_offsets[group];
                    shell < aux_group_shell_offsets[group + 1]; ++shell) {
                pair_bra.push_back(shell);
                pair_ket.push_back(fake_shell);
            }
            finish_pair_type();
        }
        // The G1 gather consumes this; it is exact because libgint never fills
        // a screened shell pair and the destination is zeroed first.
        const auto screen_begin = std::chrono::steady_clock::now();
        context->pending_screen = int8dfk::native::screen_ao_pairs(
            static_cast<int>(build->nao), ao_order, shell_ao_ranges.data(),
            static_cast<int>(shell_ao_ranges.size()), pair_bra.data(),
            pair_ket.data(), pair_locs_storage.data(),
            static_cast<int>(build->ao_pair_types), ao_pair_count);
        context->setup_host_ms[2] +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - screen_begin).count();
        if (static_cast<int64_t>(pair_locs_storage.size()) != total_types + 1 ||
                static_cast<int64_t>(i_offsets_storage.size()) !=
                    build->ao_pair_types) {
            invalid("native shell-pair type construction lost a group");
        }
        const int64_t pair_count = static_cast<int64_t>(pair_bra.size());
        std::vector<int> pair_shells_storage;
        pair_shells_storage.reserve(static_cast<size_t>(2 * pair_count));
        pair_shells_storage.insert(
            pair_shells_storage.end(), pair_bra.begin(), pair_bra.end());
        pair_shells_storage.insert(
            pair_shells_storage.end(), pair_ket.begin(), pair_ket.end());

        // Per auxiliary group: angular momentum, shell count and the
        // spherical offset the c2s kernel writes at.  legacy transforms the
        // auxiliary axis group by group with the same kernel.
        std::vector<int> aux_group_angular(
            static_cast<size_t>(build->aux_types));
        std::vector<int> aux_group_shells(static_cast<size_t>(build->aux_types));
        std::vector<int> aux_sph_offsets_storage(
            static_cast<size_t>(build->aux_types) + 1, 0);
        int previous_aux_angular = -1;
        for (int64_t group = 0; group < build->aux_types; ++group) {
            const int type = static_cast<int>(build->ao_pair_types + group);
            const int begin = pair_locs_storage[type];
            const int end = pair_locs_storage[type + 1];
            if (begin == end) {
                invalid("gint_build auxiliary contraction groups must be nonempty");
            }
            int expected_offset = aux_offsets_storage[group];
            const int first_shell = pair_shells_storage[begin];
            const int angular = total_bas[first_shell * kBasSlots + kAngularOf];
            if (angular < 0 || angular > 6) {
                unsupported("native AOT metric supports auxiliary angular momentum 0..6");
            }
            if (angular < previous_aux_angular) {
                invalid("gint_build auxiliary groups must be sorted by angular momentum");
            }
            previous_aux_angular = angular;
            const int ncart_shell = (angular + 1) * (angular + 2) / 2;
            aux_group_angular[static_cast<size_t>(group)] = angular;
            aux_group_shells[static_cast<size_t>(group)] = end - begin;
            aux_sph_offsets_storage[static_cast<size_t>(group) + 1] =
                aux_sph_offsets_storage[static_cast<size_t>(group)] +
                (end - begin) *
                    (aux_molecule->cart ? ncart_shell : 2 * angular + 1);
            for (int pair = begin; pair < end; ++pair) {
                const int shell = pair_shells_storage[pair];
                const int* row = total_bas + shell * kBasSlots;
                if (row[kAngularOf] != angular || row[kNctrOf] != 1 ||
                        row[kNprimOf] <= 0) {
                    invalid("gint_build native metric requires segmented, uniform auxiliary groups");
                }
                if (ao_loc[shell] - aux_cart_base != expected_offset ||
                        ao_loc[shell + 1] - ao_loc[shell] != ncart_shell) {
                    invalid("gint_build auxiliary shell order/offsets are inconsistent");
                }
                const int atom = row[kAtomOf];
                if (atom < 0 || atom >= build->total_atm.shape[0]) {
                    invalid("gint_build auxiliary shell has an invalid atom index");
                }
                const int coordinate = total_atm[atom * kAtmSlots + kPtrCoord];
                const int nprim = row[kNprimOf];
                if (coordinate < 0 ||
                        static_cast<int64_t>(coordinate) + 3 >
                            build->total_env.shape[0] ||
                        row[kPtrExp] < 0 ||
                        static_cast<int64_t>(row[kPtrExp]) + nprim >
                            build->total_env.shape[0] ||
                        row[kPtrCoeff] < 0 ||
                        static_cast<int64_t>(row[kPtrCoeff]) + nprim >
                            build->total_env.shape[0]) {
                    invalid("gint_build auxiliary shell points outside total_env");
                }
                expected_offset += ncart_shell;
            }
            if (expected_offset != aux_offsets_storage[group + 1]) {
                invalid("gint_build auxiliary group size does not match aux_offsets");
            }
        }

        const int* pair_locs = pair_locs_storage.data();
        std::vector<int> aux_sph_permutation;
        std::vector<double> aux_metric_row_scale;
        if (compact_native_transforms) {
            const auto& indices = native_host_plan.metric_transform_indices;
            const auto& values = native_host_plan.metric_transform_values;
            if (indices.empty() || indices.size() != values.size() ||
                    indices.size() > static_cast<size_t>(
                        std::numeric_limits<int64_t>::max())) {
                invalid("native compact metric transform is empty or inconsistent");
            }
            const uint64_t transform_elements = checked_mul(
                static_cast<uint64_t>(build->naux_cart),
                static_cast<uint64_t>(build->naux),
                "native compact metric transform elements");
            for (size_t item = 0; item < indices.size(); ++item) {
                if (indices[item] >= transform_elements ||
                        (item && indices[item] <= indices[item - 1])) {
                    invalid("native compact metric transform indices are not "
                            "unique, ordered, and in range");
                }
            }
        } else {
            // Split the auxiliary permutation out of `aux_transform`.  The
            // matrix is block diagonal per sorted shell but its columns address
            // original PySCF indices, so external/legacy descriptors retain the
            // matrix-derived permutation contract.
            aux_sph_permutation.assign(
                static_cast<size_t>(build->naux), -1);
            const auto aux_transform_scan_begin =
                std::chrono::steady_clock::now();
            const double* transform =
                reinterpret_cast<const double*>(build->aux_transform.data);
            const int64_t naux = build->naux;
            for (int64_t group = 0; group < build->aux_types; ++group) {
                const int angular = aux_group_angular[static_cast<size_t>(group)];
                const int shells = aux_group_shells[static_cast<size_t>(group)];
                const int ncart_shell = (angular + 1) * (angular + 2) / 2;
                const int nsph_shell =
                    aux_molecule->cart ? ncart_shell : 2 * angular + 1;
                for (int shell = 0; shell < shells; ++shell) {
                    const int64_t cart0 =
                        aux_offsets_storage[static_cast<size_t>(group)] +
                        static_cast<int64_t>(shell) * ncart_shell;
                    int64_t first = -1;
                    for (int64_t row = cart0; row < cart0 + ncart_shell; ++row) {
                        const double* line = transform + row * naux;
                        for (int64_t column = 0; column < naux; ++column) {
                            if (line[column] != 0.0) {
                                if (first < 0 || column < first) first = column;
                                break;
                            }
                        }
                    }
                    if (first < 0 || first + nsph_shell > naux) {
                        invalid("gint_build auxiliary transform has an empty shell block");
                    }
                    const int64_t sorted0 =
                        aux_sph_offsets_storage[static_cast<size_t>(group)] +
                        static_cast<int64_t>(shell) * nsph_shell;
                    for (int m = 0; m < nsph_shell; ++m) {
                        aux_sph_permutation[static_cast<size_t>(sorted0 + m)] =
                            static_cast<int>(first + m);
                    }
                }
            }
            for (int64_t index = 0; index < naux; ++index) {
                if (aux_sph_permutation[static_cast<size_t>(index)] < 0) {
                    invalid("gint_build auxiliary permutation is incomplete");
                }
            }
            context->setup_preprocess_ms[6] +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() -
                    aux_transform_scan_begin).count();

            // g4x evaluates an unnormalised Cartesian metric and lets ordinary
            // PySCF C2S apply the s/p constants inside its two DGEMMs.
            aux_metric_row_scale.assign(
                static_cast<size_t>(build->naux_cart), 1.0);
            if (!aux_molecule->cart) {
                constexpr double kSNormalization = 0.28209479177387814347;
                constexpr double kPNormalization = 0.48860251190291992159;
                for (int64_t group = 0; group < build->aux_types; ++group) {
                    const int angular =
                        aux_group_angular[static_cast<size_t>(group)];
                    const double scale = angular == 0 ? kSNormalization
                        : angular == 1 ? kPNormalization : 1.0;
                    std::fill(
                        aux_metric_row_scale.begin() +
                            aux_offsets_storage[static_cast<size_t>(group)],
                        aux_metric_row_scale.begin() +
                            aux_offsets_storage[static_cast<size_t>(group + 1)],
                        scale);
                }
            }
        }

        const int* pair_shells = pair_shells_storage.data();
        const int* i_offsets = i_offsets_storage.data();
        const int* j_offsets = j_offsets_storage.data();
        const int* i_sizes = i_sizes_storage.data();
        const int* j_sizes = j_sizes_storage.data();
        const int* i_sph_offsets = i_sph_offsets_storage.data();
        const int* j_sph_offsets = j_sph_offsets_storage.data();
        const int* i_sph_sizes = i_sph_sizes_storage.data();
        const int* j_sph_sizes = j_sph_sizes_storage.data();
        const int* i_angular = i_angular_storage.data();
        const int* j_angular = j_angular_storage.data();
        const int* aux_offsets = aux_offsets_storage.data();

        int8dfk_tensor_v1 raw_desc{};
        raw_desc.abi_version = INT8DFK_ABI_VERSION;
        raw_desc.struct_size = sizeof(raw_desc);
        raw_desc.flags = INT8DFK_TENSOR_DEVICE | INT8DFK_TENSOR_READONLY;
        raw_desc.dtype = INT8DFK_DTYPE_F64;
        raw_desc.device_ordinal = context->device;
        raw_desc.ndim = 3;
        raw_desc.shape[0] = build->naux;
        raw_desc.shape[1] = build->nao;
        raw_desc.shape[2] = build->nao;
        const auto muell_it = context->config_find("G1_MUELL");
        if (muell_it == context->config.end()) {
            invalid("native config is missing G1_MUELL");
        }
        // Explicitly disabling MUELL still requests the old dense pipeline.
        // A >0.9 survivor density only disables *compaction* in legacy; its
        // runner remains digit-domain fused64, so it is not an fp64 fallback.
        const bool dense_pair_fallback = muell_it->second.value != "1";
        DenseBuildShape shape = dense_build_shape(
            molecule, raw_desc, "libgint DF", context->precision.digits,
            native_compressed_storage_requested(context), dense_pair_fallback);
        uint64_t max_cart_pair = 0;
        uint64_t max_ao_temporary_elements = 0;
        uint64_t max_local_elements = 0;
        for (int64_t cp = 0; cp < build->ao_pair_types; ++cp) {
            const uint64_t cart_pair = checked_mul(
                static_cast<uint64_t>(i_sizes[cp]),
                static_cast<uint64_t>(j_sizes[cp]),
                "libgint Cartesian AO-pair block");
            if (cart_pair > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                unsupported("libgint Cartesian AO-pair block exceeds cuBLAS int32");
            }
            max_cart_pair = std::max(max_cart_pair, cart_pair);
            max_ao_temporary_elements = std::max(
                max_ao_temporary_elements,
                checked_mul(
                    checked_mul(static_cast<uint64_t>(build->naux),
                                static_cast<uint64_t>(i_sizes[cp]),
                                "libgint AO block temporary"),
                    static_cast<uint64_t>(j_sph_sizes[cp]),
                    "libgint AO block temporary"));
            max_local_elements = std::max(
                max_local_elements,
                checked_mul(
                    checked_mul(static_cast<uint64_t>(build->naux),
                                static_cast<uint64_t>(i_sph_sizes[cp]),
                                "libgint transformed AO block"),
                    static_cast<uint64_t>(j_sph_sizes[cp]),
                    "libgint transformed AO block"));
        }
        const uint64_t cart_elements = checked_mul(
            static_cast<uint64_t>(build->naux_cart), max_cart_pair,
            "libgint Cartesian block elements");
        const uint64_t aux_cart_elements = checked_mul(
            static_cast<uint64_t>(build->naux), max_cart_pair,
            "libgint auxiliary-transformed block elements");


        if (cart_elements > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            unsupported("libgint 3c2e Cartesian block element count exceeds int32 "
                        "(lower INT8_PB_GROUP_SIZE)");
        }
        (void)aux_cart_elements;
        const uint64_t cart_bytes = checked_mul(
            cart_elements, sizeof(double), "libgint Cartesian block bytes");
        const uint64_t aux_cart_bytes = checked_mul(
            aux_cart_elements, sizeof(double),
            "libgint auxiliary-transformed block bytes");
        const uint64_t ao_temporary_bytes = checked_mul(
            max_ao_temporary_elements, sizeof(double),
            "libgint AO block temporary bytes");
        const uint64_t local_bytes = checked_mul(
            max_local_elements, sizeof(double),
            "libgint transformed AO block bytes");
        const uint64_t aux_transform_elements = checked_mul(
            static_cast<uint64_t>(build->naux_cart),
            static_cast<uint64_t>(build->naux), "libgint aux transform elements");
        const uint64_t aux_transform_bytes = checked_mul(
            aux_transform_elements, sizeof(double), "libgint aux transform bytes");
        const uint64_t aux_metric_row_scale_bytes = checked_mul(
            static_cast<uint64_t>(build->naux_cart), sizeof(double),
            "libgint metric transform row-scale bytes");
        const uint64_t aux_permutation_bytes = checked_mul(
            static_cast<uint64_t>(build->naux), sizeof(int),
            "libgint auxiliary permutation bytes");
        const uint64_t compact_metric_entries = compact_native_transforms
            ? static_cast<uint64_t>(
                native_host_plan.metric_transform_indices.size())
            : 0;
        const uint64_t compact_metric_index_bytes = checked_mul(
            compact_metric_entries, sizeof(uint64_t),
            "native compact metric index bytes");
        const uint64_t compact_metric_value_bytes = checked_mul(
            compact_metric_entries, sizeof(double),
            "native compact metric value bytes");
        const uint64_t metric_transform_metadata_bytes =
            compact_native_transforms
            ? checked_add(compact_metric_index_bytes,
                          compact_metric_value_bytes,
                          "native compact metric metadata bytes")
            : checked_add(aux_metric_row_scale_bytes, aux_permutation_bytes,
                          "legacy metric metadata bytes");
        const uint64_t ao_order_bytes = checked_mul(
            static_cast<uint64_t>(build->nao), sizeof(int),
            "libgint AO order bytes");
        const uint64_t metric_cart_elements = checked_mul(
            static_cast<uint64_t>(build->naux_cart),
            static_cast<uint64_t>(build->naux_cart),
            "libgint Cartesian metric elements");


        const uint64_t metric_temporary_elements = checked_mul(
            static_cast<uint64_t>(build->naux),
            static_cast<uint64_t>(build->naux_cart),
            "libgint metric transform elements");
        const uint64_t metric_native_elements = checked_mul(
            static_cast<uint64_t>(build->naux),
            static_cast<uint64_t>(build->naux),
            "libgint native metric elements");
        const uint64_t metric_cart_bytes = checked_mul(
            metric_cart_elements, sizeof(double),
            "libgint Cartesian metric bytes");
        const uint64_t metric_temporary_bytes = checked_mul(
            metric_temporary_elements, sizeof(double),
            "libgint metric transform bytes");
        const uint64_t metric_native_bytes = checked_mul(
            metric_native_elements, sizeof(double),
            "libgint native metric bytes");
        const uint64_t metric_atm_bytes = checked_mul(
            checked_mul(static_cast<uint64_t>(build->total_atm.shape[0]),
                        static_cast<uint64_t>(build->total_atm.shape[1]),
                        "native metric atom elements"),
            sizeof(int), "native metric atom bytes");
        const uint64_t metric_bas_bytes = checked_mul(
            checked_mul(static_cast<uint64_t>(build->total_bas.shape[0]),
                        static_cast<uint64_t>(build->total_bas.shape[1]),
                        "native metric basis elements"),
            sizeof(int), "native metric basis bytes");
        const uint64_t metric_env_bytes = checked_mul(
            static_cast<uint64_t>(build->total_env.shape[0]), sizeof(double),
            "native metric environment bytes");
        const uint64_t metric_ao_loc_bytes = checked_mul(
            static_cast<uint64_t>(build->ao_loc.shape[0]), sizeof(int),
            "native metric AO-location bytes");
        const uint64_t metric_pair_shell_bytes = checked_mul(
            static_cast<uint64_t>(pair_count), sizeof(int),
            "native metric shell-list bytes");
        uint64_t metric_descriptor_bytes = checked_add(
            metric_atm_bytes, metric_bas_bytes,
            "native metric descriptor bytes");
        metric_descriptor_bytes = checked_add(
            metric_descriptor_bytes, metric_env_bytes,
            "native metric descriptor bytes");
        metric_descriptor_bytes = checked_add(
            metric_descriptor_bytes, metric_ao_loc_bytes,
            "native metric descriptor bytes");
        metric_descriptor_bytes = checked_add(
            metric_descriptor_bytes, metric_pair_shell_bytes,
            "native metric descriptor bytes");

        context->ensure_gint_api();
        cuda_check(cudaSetDevice(context->device), "cudaSetDevice(libgint build)");
        void* basis_cache = nullptr;
        double* cart_raw = nullptr;
        double* aux_transform_device = nullptr;
        double* aux_metric_row_scale_device = nullptr;
        double* compact_metric_values_device = nullptr;
        uint64_t* compact_metric_indices_device = nullptr;
        double* metric_cart = nullptr;
        double* metric_temporary = nullptr;
        double* metric_native = nullptr;
        int* ao_order_device = nullptr;
        int* metric_atm = nullptr;
        int* metric_bas = nullptr;
        double* metric_env = nullptr;
        int* metric_ao_loc = nullptr;
        int* metric_pair_shells = nullptr;
        int* aux_permutation_device = nullptr;
        double* aux_sorted = nullptr;
        // Pair-block onepass state.  The stage holds one flush segment of
        // solved columns -- the only fp64 the build keeps in flight.
        double* pb_stage = nullptr;


        int8_t* i8_a = nullptr;
        int8_t* i8_b = nullptr;
        int* i8_g = nullptr;
        double* i8_sa = nullptr;
        double* i8_sb = nullptr;
        double* i8_work = nullptr;
        void* i8_trtri_workspace = nullptr;
        int* i8_trtri_info = nullptr;
        bool i8_metric_active = false;
        int64_t i8_mp = 0;
        int64_t i8_kpad = 0;
        int i8_ndig = 0;
        struct I8Plane { double weight; std::vector<std::pair<int, int>> terms; };
        std::vector<I8Plane> i8_plan;
        double* pb_cprov = nullptr;
        double* pb_cl = nullptr;
        double* pb_rowmax = nullptr;
        int* pb_screen_rows_device = nullptr;
        int* pb_screen_columns_device = nullptr;
        void* pb_screen_host_storage = nullptr;
        int* pb_screen_rows_host = nullptr;
        int* pb_screen_columns_host = nullptr;
        int* pb_block_map_device = nullptr;
        int* pb_slot_rank_device = nullptr;
        int* pb_blkid_device = nullptr;
        double* pb_potrf_workspace = nullptr;
        int* pb_potrf_info = nullptr;
        std::vector<std::array<cudaEvent_t, 4>> pb_flush_events;


        std::vector<std::array<cudaEvent_t, 5>> pb_loop_events;


        const bool loop_phase_split =
            (context->debug_capture_flags &
             static_cast<uint32_t>(INT8DFK_DEBUG_CAPTURE_SETUP_PHASES)) != 0u;
        DenseBuildBuffers buffers;
        auto release = [&](double*& pointer, const char* operation) {
            if (!pointer) return;
            cuda_check(cudaFreeAsync(pointer, context->compute_stream), operation);
            pointer = nullptr;
        };
        auto release_order = [&](const char* operation) {
            if (!ao_order_device) return;
            cuda_check(cudaFreeAsync(ao_order_device, context->compute_stream), operation);
            ao_order_device = nullptr;
        };
        auto release_int = [&](int*& pointer, const char* operation) {
            if (!pointer) return;
            cuda_check(cudaFreeAsync(pointer, context->compute_stream), operation);
            pointer = nullptr;
        };
        auto release_u64 = [&](uint64_t*& pointer, const char* operation) {
            if (!pointer) return;
            cuda_check(cudaFreeAsync(pointer, context->compute_stream), operation);
            pointer = nullptr;
        };
        auto cleanup = [&]() noexcept {
            (void)cudaStreamSynchronize(context->compute_stream);
            release_storage_ablation_device(context);
            if (basis_cache && context->gint_delete) {
                context->gint_delete(&basis_cache);
            }
            if (aux_sorted) (void)cudaFree(aux_sorted);
            if (aux_permutation_device) (void)cudaFree(aux_permutation_device);
            if (ao_order_device) (void)cudaFree(ao_order_device);
            if (metric_pair_shells) (void)cudaFree(metric_pair_shells);
            if (metric_ao_loc) (void)cudaFree(metric_ao_loc);
            if (metric_env) (void)cudaFree(metric_env);
            if (metric_bas) (void)cudaFree(metric_bas);
            if (metric_atm) (void)cudaFree(metric_atm);
            if (metric_native) (void)cudaFree(metric_native);
            if (metric_temporary) (void)cudaFree(metric_temporary);
            if (metric_cart) (void)cudaFree(metric_cart);
            if (compact_metric_indices_device) {
                (void)cudaFree(compact_metric_indices_device);
            }
            if (compact_metric_values_device) {
                (void)cudaFree(compact_metric_values_device);
            }
            if (aux_metric_row_scale_device) (void)cudaFree(aux_metric_row_scale_device);
            if (aux_transform_device) (void)cudaFree(aux_transform_device);
            if (cart_raw) (void)cudaFree(cart_raw);
            aux_sorted = nullptr;
            aux_permutation_device = nullptr;
            ao_order_device = nullptr;
            metric_pair_shells = nullptr;
            metric_ao_loc = nullptr;
            metric_env = nullptr;
            metric_bas = nullptr;
            metric_atm = nullptr;
            metric_native = nullptr;
            metric_temporary = nullptr;
            metric_cart = nullptr;
            compact_metric_indices_device = nullptr;
            compact_metric_values_device = nullptr;
            aux_metric_row_scale_device = nullptr;
            aux_transform_device = nullptr;
            cart_raw = nullptr;
            if (pb_potrf_info) (void)cudaFree(pb_potrf_info);
            if (pb_potrf_workspace) (void)cudaFree(pb_potrf_workspace);
            if (pb_blkid_device) (void)cudaFree(pb_blkid_device);
            if (pb_slot_rank_device) (void)cudaFree(pb_slot_rank_device);
            if (pb_block_map_device) (void)cudaFree(pb_block_map_device);
            if (pb_screen_columns_device) (void)cudaFree(pb_screen_columns_device);
            if (pb_screen_rows_device) (void)cudaFree(pb_screen_rows_device);
            if (pb_screen_host_storage) {
                (void)pinned_host_free(pb_screen_host_storage);
            }
            if (pb_rowmax) (void)cudaFree(pb_rowmax);
            if (pb_cl) (void)cudaFree(pb_cl);
            if (pb_cprov) (void)cudaFree(pb_cprov);
            if (pb_stage) (void)cudaFree(pb_stage);
            if (i8_a) (void)cudaFree(i8_a);
            if (i8_b) (void)cudaFree(i8_b);
            if (i8_g) (void)cudaFree(i8_g);
            if (i8_sa) (void)cudaFree(i8_sa);
            if (i8_sb) (void)cudaFree(i8_sb);
            if (i8_work) (void)cudaFree(i8_work);
            if (i8_trtri_workspace) (void)cudaFree(i8_trtri_workspace);
            if (i8_trtri_info) (void)cudaFree(i8_trtri_info);
            i8_a = nullptr; i8_b = nullptr; i8_g = nullptr; i8_sa = nullptr;
            i8_sb = nullptr; i8_work = nullptr; i8_trtri_workspace = nullptr;
            i8_trtri_info = nullptr;
            pb_potrf_info = nullptr;
            pb_potrf_workspace = nullptr;
            pb_blkid_device = nullptr;
            pb_slot_rank_device = nullptr;
            pb_block_map_device = nullptr;
            pb_screen_columns_device = nullptr;
            pb_screen_rows_device = nullptr;
            pb_screen_host_storage = nullptr;
            pb_screen_columns_host = nullptr;
            pb_screen_rows_host = nullptr;
            pb_rowmax = nullptr;
            pb_cl = nullptr;
            pb_cprov = nullptr;
            pb_stage = nullptr;
            for (auto& events : pb_flush_events) {
                for (auto& event : events) {
                    if (event) (void)cudaEventDestroy(event);
                }
            }
            pb_flush_events.clear();
        };
        uint64_t gint_launches = 0;
        uint64_t gint_fill_calls = 0;
        uint64_t gint_batch_calls = 0;
        uint64_t native_metric_launches = 0;
        uint64_t integral_temporary_high_water = 0;
        // Pair-group assembly publishes its L-block payload before the rest
        // of this native build is committed.  Keep that publish transactional
        // through the subsequent G1/direct-scale preparation.
        bool lblock_storage_uncommitted = false;
        try {
            context->setup_host_ms[0] +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - build_gint_begin).count();
            const auto gint_init_begin = std::chrono::steady_clock::now();
            context->gint_init(
                &basis_cache, 1.0,
                const_cast<int*>(ao_loc),
                const_cast<int*>(pair_shells),
                const_cast<int*>(pair_locs), static_cast<int>(total_types),
                reinterpret_cast<int*>(build->total_atm.data),
                static_cast<int>(build->total_atm.shape[0]),
                reinterpret_cast<int*>(build->total_bas.data),
                static_cast<int>(build->total_bas.shape[0]),
                reinterpret_cast<double*>(build->total_env.data));
            if (!basis_cache) {
                throw StatusError(INT8DFK_STATUS_INTERNAL,
                                  "GINTinit_basis_prod returned a null cache");
            }
            context->setup_host_ms[3] +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - gint_init_begin).count();
            const auto blocks_begin = std::chrono::steady_clock::now();
            // Device time for the whole int3c2e sweep: libgint fill, the
            // Cartesian-to-spherical batched GEMMs and the scatter.  The host
            // loop only issues them, so its wall clock is the launch cost and
            // the queue drains later at the factorize sync -- which is why this
            // block was the last unattributed part of setup.
            cudaEvent_t integral_begin = nullptr;
            cudaEvent_t integral_end = nullptr;
            cuda_check(cudaEventCreate(&integral_begin),
                       "cudaEventCreate(int3c2e begin)");
            cuda_check(cudaEventCreate(&integral_end),
                       "cudaEventCreate(int3c2e end)");
            cuda_check(cudaEventRecord(integral_begin, context->compute_stream),
                       "cudaEventRecord(int3c2e begin)");
            // The dense `[naux, nao, nao]` staging is a pure intermediate on
            // the digit path: written by the scatter, read once by the
            // quantiser, then released.  Keeping it forced the metric solve
            // over `nao^2` right-hand sides when only `npair` are independent.
            // The small-shape arm keeps `B` in the dense J layout, so it stays.
            {
                const auto tri_direct_it =
                    context->config_find("G1_TRI_DIRECT");
                shape.triangle_solve = !shape.keep_dense_j_layout &&
                    tri_direct_it != context->config.end() &&
                    tri_direct_it->second.value == "1";
            }
            // Solve only the screening survivors, the way legacy does.  The
            // digit planes keep the full triangle -- the compaction stops at
            // the fp64/digit boundary so the AOT G1 gather, `digit_j` and the
            // storage tiers are untouched.
            // The rank table outlives the compaction scope: the pair-block
            // slot maps below are built from it on the host.
            std::vector<int32_t> pb_pair_rank_host;
            if (shape.triangle_solve) {
                const auto compact_it = context->config_find("INT8_TRSM_COMPACT");
                const auto rho_it =
                    context->config_find("INT8_TRSM_COMPACT_MAX_RHO");
                if (compact_it == context->config.end() ||
                        rho_it == context->config.end()) {
                    invalid("native config is missing INT8_TRSM_COMPACT/"
                            "INT8_TRSM_COMPACT_MAX_RHO");
                }
                const auto& screen = context->pending_screen;
                const double max_rho = std::atof(rho_it->second.value.c_str());
                if (compact_it->second.value == "1" && !screen.empty() &&
                        screen.nao == static_cast<int>(shape.nao) &&
                        screen.density < max_rho) {
                    int64_t kept = 0;
                    std::vector<int32_t> inverse;
                    inverse.reserve(static_cast<size_t>(shape.pair_count / 2));
                    pb_pair_rank_host =
                        int8dfk::native::triangle_compaction(screen, &kept,
                                                             &inverse);
                    const std::vector<int32_t>& rank = pb_pair_rank_host;
                    if (kept > 0 &&
                            static_cast<uint64_t>(kept) < shape.pair_count) {
                        const uint64_t rank_bytes = checked_mul(
                            shape.pair_count, sizeof(int32_t),
                            "solve pair rank bytes");
                        cuda_check(cudaMallocFromPoolAsync(
                                       reinterpret_cast<void**>(
                                           &buffers.solve_pair_rank),
                                       rank_bytes, context->memory_pool,
                                       context->compute_stream),
                                   "cudaMallocFromPoolAsync(solve pair rank)");
                        cuda_check(cudaMemcpyAsync(
                                       buffers.solve_pair_rank, rank.data(),
                                       rank_bytes, cudaMemcpyHostToDevice,
                                       context->compute_stream),
                                   "cudaMemcpyAsync(solve pair rank)");
                        // The host vector dies with this scope.
                        cuda_check(cudaStreamSynchronize(
                                       context->compute_stream),
                                   "cudaStreamSynchronize(solve pair rank)");
                        const uint64_t index_bytes = checked_mul(
                            static_cast<uint64_t>(kept), sizeof(int32_t),
                            "solve pair index bytes");
                        cuda_check(cudaMallocFromPoolAsync(
                                       reinterpret_cast<void**>(
                                           &buffers.solve_pair_index),
                                       index_bytes, context->memory_pool,
                                       context->compute_stream),
                                   "cudaMallocFromPoolAsync(solve pair index)");
                        cuda_check(cudaMemcpyAsync(
                                       buffers.solve_pair_index, inverse.data(),
                                       index_bytes, cudaMemcpyHostToDevice,
                                       context->compute_stream),
                                   "cudaMemcpyAsync(solve pair index)");
                        cuda_check(cudaStreamSynchronize(
                                       context->compute_stream),
                                   "cudaStreamSynchronize(solve pair index)");
                        shape.solve_pair_count = static_cast<uint64_t>(kept);
                        shape.solve_bytes = checked_mul(
                            checked_mul(static_cast<uint64_t>(shape.naux),
                                        shape.solve_pair_count,
                                        "compacted solve elements"),
                            sizeof(double), "compacted solve bytes");

                        // the full triangle was the setup VRAM wall: at c90 the
                        // solve is 56.6 GB and the uncompacted planes 118.1 GB,

                        // and up simply could not build.
                        const auto compact_digit_storage =
                            int8dfk::native::make_digit_triangle_storage_plan(
                                shape.naux, shape.solve_pair_count,
                                kResidentDigitCount);
                        if (compact_digit_storage.row_stride !=
                                shape.digit_row_stride) {
                            invalid_state(
                                "pair compaction changed the digit row stride");
                        }
                        shape.digit_bytes = compact_digit_storage.raw_bytes;
                        shape.compressed_bytes = checked_add(
                            shape.digit_bytes, shape.digit_scale_bytes,
                            "compacted compressed resident bytes");
                        // `persistent_bytes` was derived before screening.  If
                        // it keeps the full-triangle value the report can claim
                        // 21 GB resident while the private pool actually holds

                        // payload is exactly this compressed layout.
                        shape.persistent_bytes = shape.compressed_bytes;
                    }
                }
            }
            context->solve_pair_count = shape.solve_pair_count;
            context->solve_pair_total = shape.pair_count;
            // The screen CSR is consumed only at the pair-block tail, after a
            // long queue of integral/TRSM work.  Passing the pageable vector
            // storage to cudaMemcpyAsync there makes the runtime stage it
            // synchronously and wait for the queued work (20--100 ms on the
            // quiet gly30/water009 traces).  Stage the few MiB while the stream
            // is already drained by compaction so the tail copies stay truly
            // asynchronous.
            if (buffers.solve_pair_rank) {
                const auto& screen = context->pending_screen;
                const uint64_t rows_bytes = checked_mul(
                    static_cast<uint64_t>(screen.row_offsets.size()),
                    sizeof(int32_t), "pair-block screen row bytes");
                const uint64_t columns_bytes = checked_mul(
                    static_cast<uint64_t>(screen.columns.size()),
                    sizeof(int32_t), "pair-block screen column bytes");
                const uint64_t host_bytes = checked_add(
                    rows_bytes, columns_bytes,
                    "pair-block screen pinned staging bytes");
                if (rows_bytes == 0 || columns_bytes == 0) {
                    invalid("compacted screen CSR is empty");
                }
                cuda_check(pinned_host_alloc(
                               &pb_screen_host_storage,
                               static_cast<size_t>(host_bytes),
                               "cuda-host-alloc", false, 1,
                               &context->pinned_alloc_ledger),
                           "pinned_host_alloc(pair-block screen CSR)");
                pb_screen_rows_host =
                    static_cast<int*>(pb_screen_host_storage);
                pb_screen_columns_host = reinterpret_cast<int*>(
                    static_cast<char*>(pb_screen_host_storage) +
                    rows_bytes);
                std::memcpy(pb_screen_rows_host, screen.row_offsets.data(),
                            static_cast<size_t>(rows_bytes));
                std::memcpy(pb_screen_columns_host, screen.columns.data(),
                            static_cast<size_t>(columns_bytes));
            }
            // ⭐ Pair-block onepass route: the digit path never materialises
            // the full fp64 tensor.  The metric is factorised *before* the
            // integral loop, each flush segment (a run of shell-pair blocks)
            // is solved and quantised in place, and the provisional digits
            // are renormalised to the global per-l scale at the end -- the
            // transcription of legacy production
            // (`INT8_SETUP_PAIRBLOCK=1` + `INT8_SCALE_MODE=onepass`,
            // `int8_scf/pairblock_gen.py`).  Solving the whole triangle
            // through one dense staging tensor was both the value divergence
            // (a different quantisation formulation from the arm we compare

            // legacy's 52.4).  The dense-J arm keeps the monolithic flow.
            const bool pairblock = shape.triangle_solve;
            std::vector<int64_t> pb_map_offset;
            std::vector<int64_t> pb_slot_base;
            std::vector<int64_t> pb_block_slots;
            std::vector<int32_t> pb_seg_of;
            std::vector<int32_t> pb_scale_of;
            std::vector<uint8_t> pb_flush_after;
            std::vector<int64_t> pb_seg_start;
            std::vector<int64_t> pb_seg_slots;
            std::vector<int32_t> pb_block_map_host;
            std::vector<int32_t> pb_slot_rank_host;
            std::vector<int32_t> pb_blkid_host;
            std::vector<double> pb_symw_host;

            bool pgroup_active = false;
            bool pgroup_resident = false;
            int pgroup_span = 0;
            uint64_t pgroup_digit_bytes = 0;
            int64_t pgroup_cursor = 0;
            std::vector<int64_t> pgroup_seg_end;
            int8_t* pgroup_piece_raw = nullptr;
            void* pgroup_workspace = nullptr;
            uint8_t* pgroup_piece_encoded = nullptr;
            uint64_t pgroup_piece_raw_bytes = 0;
            uint64_t pgroup_workspace_bytes = 0;
            uint64_t pgroup_piece_capacity = 0;
            uint64_t pgroup_final_raw_block_bytes = 0;
            uint64_t pgroup_final_encoded_capacity = 0;
            const auto pgroup_thp_probe = context->config_find("INT8_TRIL_THP");
            const auto pgroup_pop_probe =
                context->config_find("INT8_TRIL_POP_THREADS");
            const auto pgroup_pin_probe =
                context->config_find("INT8_TRIL_PIN_ALLOC");
            const bool pgroup_thp_enabled =
                pgroup_thp_probe != context->config.end() &&
                pgroup_thp_probe->second.value == "1";
            const int pgroup_pop_threads =
                pgroup_pop_probe == context->config.end()
                    ? 4 : std::atoi(pgroup_pop_probe->second.value.c_str());
            const std::string pgroup_pin_mode =
                pgroup_pin_probe == context->config.end()
                    ? "registered-huge" : pgroup_pin_probe->second.value;


            const auto pgroup_tail_probe =
                context->config_find("INT8_PB_TAIL_FUSION");
            const bool pgroup_tail_fusion =
                pgroup_tail_probe != context->config.end() &&
                pgroup_tail_probe->second.value == "1";
            int64_t pb_cap = 0;
            int64_t pb_nscale = 0;
            uint64_t pb_stage_bytes = 0;
            if (pairblock) {
                // Legacy's Schwarz-shaped `w` (`schwarz_symw`): per-AO max of
                // the surviving shell pairs' Q, geometric-mean normalised,
                // square-rooted.  Zero integral generations -- the absolute
                // scale is absorbed by the exact per-segment `c`, so only the
                // shape touches digit efficiency.
                std::vector<double> qmax(static_cast<size_t>(shape.nao), 0.0);
                for (int64_t entry = 0; entry < ao_pair_count; ++entry) {
                    const int shell_i = pair_bra[static_cast<size_t>(entry)];
                    const int shell_j = pair_ket[static_cast<size_t>(entry)];
                    // `cupyx.scatter_max` is the legacy implementation of
                    // `schwarz_symw`.  Despite its f64 destination it routes
                    // the update value through a float atomic, so every q_cond
                    // maximum is rounded to binary32 first (the resulting f64
                    // hex values have their low 29 mantissa bits clear).  That
                    // rounding is observable in every w and therefore in the
                    // lower digit planes.  Preserve the established dataflow;
                    // the absolute q scale is absorbed by the one-pass c_l.
                    const double q = static_cast<double>(static_cast<float>(
                        q_cond[static_cast<size_t>(shell_i) * fake_shell +
                               shell_j]));
                    for (const int shell : {shell_i, shell_j}) {
                        const auto& range =
                            shell_ao_ranges[static_cast<size_t>(shell)];
                        for (int a = 0; a < range.sph_size; ++a) {
                            double& slot = qmax[static_cast<size_t>(
                                ao_order[range.sph_offset + a])];
                            slot = std::max(slot, q);
                        }
                    }
                }
                double log_sum = 0.0;
                for (double& value : qmax) {
                    value = std::max(value, 1e-300);
                    log_sum += std::log(value);
                }
                const double geometric_mean =
                    std::exp(log_sum / static_cast<double>(shape.nao));
                pb_symw_host.resize(static_cast<size_t>(shape.nao));
                for (int64_t mu = 0; mu < shape.nao; ++mu) {
                    pb_symw_host[static_cast<size_t>(mu)] = std::sqrt(
                        qmax[static_cast<size_t>(mu)] / geometric_mean);
                }
                // Host slot maps.  `pair_rank` is a packed-triangle-index
                // compaction, so a shell-pair block is *not* a contiguous
                // rank range; each block gets stage slots in its own scan
                // order and the quantiser writes the digits at the global
                // rank, which keeps the plane layout (and the G2 nz-skip
                // metadata derived from it) byte-identical to the old flow.
                const int64_t block_count = build->ao_pair_types;
                pb_map_offset.assign(static_cast<size_t>(block_count) + 1, 0);
                pb_slot_base.assign(static_cast<size_t>(block_count), 0);
                pb_block_slots.assign(static_cast<size_t>(block_count), 0);
                pb_seg_of.assign(static_cast<size_t>(block_count), 0);
                pb_scale_of.assign(static_cast<size_t>(block_count), -1);
                pb_flush_after.assign(static_cast<size_t>(block_count), 0);
                const bool have_rank = !pb_pair_rank_host.empty() &&
                    shape.solve_pair_count < shape.pair_count;
                pb_slot_rank_host.reserve(
                    static_cast<size_t>(shape.solve_pair_count));
                for (int64_t cp = 0; cp < block_count; ++cp) {
                    const int ni = i_sph_sizes[cp];
                    const int nj = j_sph_sizes[cp];
                    const int i0 = i_sph_offsets[cp];
                    const int j0 = j_sph_offsets[cp];
                    const bool diagonal = i_offsets[cp] == j_offsets[cp];
                    pb_map_offset[static_cast<size_t>(cp)] =
                        static_cast<int64_t>(pb_block_map_host.size());
                    int64_t slots = 0;
                    const int64_t block_elements =
                        static_cast<int64_t>(ni) * nj;
                    for (int64_t local = 0; local < block_elements; ++local) {
                        const int j = static_cast<int>(local / ni);
                        const int i = static_cast<int>(
                            local - static_cast<int64_t>(j) * ni);
                        const int64_t original_i = ao_order[i0 + i];
                        const int64_t original_j = ao_order[j0 + j];
                        if (diagonal && original_i < original_j) {
                            // VHFOpt was built with `diag_block_with_triu=False`:
                            // its surviving diagonal-group pairs satisfy
                            // cderi_row >= cderi_col in original AO order.  The
                            // opposite orientation is mathematically symmetric,
                            // but after two AO C2S passes (d-d and above) it has
                            // a different fp64 reduction graph.  Retain the same
                            // lower-triangle orientation as legacy and skip its
                            // mirrored duplicate.
                            pb_block_map_host.push_back(-2);
                            continue;
                        }
                        const int64_t hi = original_i > original_j
                            ? original_i : original_j;
                        const int64_t lo = original_i > original_j
                            ? original_j : original_i;
                        const int64_t pair = hi * (hi + 1) / 2 + lo;
                        const int32_t rank = have_rank
                            ? pb_pair_rank_host[static_cast<size_t>(pair)]
                            : static_cast<int32_t>(pair);
                        if (rank < 0) {
                            // Screened: must carry exactly 0 (`__trap`
                            // otherwise, same contract as the old scatter).
                            pb_block_map_host.push_back(-1);
                            continue;
                        }
                        pb_block_map_host.push_back(
                            static_cast<int32_t>(slots));
                        pb_slot_rank_host.push_back(rank);
                        ++slots;
                    }
                    pb_block_slots[static_cast<size_t>(cp)] = slots;
                }
                pb_map_offset[static_cast<size_t>(block_count)] =
                    static_cast<int64_t>(pb_block_map_host.size());
                if (pb_slot_rank_host.size() !=
                        static_cast<size_t>(shape.solve_pair_count)) {
                    invalid("pair-block slot map does not cover the solve set");
                }
                // `INT8_PB_TRSM_COLS`: flush at this many solved columns so the
                // TRSM fills the device (`setup-trsm-column-batching`); a wider
                // single block sets the floor, exactly like legacy's
                // `cap = max(max_cols, widest)`.


                const int64_t requested_flush_columns =
                    config_integer(context, "INT8_PB_TRSM_COLS");
                if (requested_flush_columns < 0) {
                    invalid("INT8_PB_TRSM_COLS must be nonnegative");
                }
                int64_t widest = 0;
                for (const int64_t slots : pb_block_slots) {
                    widest = std::max(widest, slots);
                }


                const bool flush_every_block = requested_flush_columns == 0;
                pb_cap = std::max<int64_t>(requested_flush_columns, widest);
                pb_stage_bytes = checked_mul(
                    checked_mul(static_cast<uint64_t>(pb_cap),
                                static_cast<uint64_t>(shape.naux),
                                "pair-block stage elements"),
                    sizeof(double), "pair-block stage bytes");
                int64_t used = 0;
                int64_t cursor = 0;
                int64_t last_block_with_slots = -1;
                pb_seg_start.push_back(0);
                for (int64_t cp = 0; cp < block_count; ++cp) {
                    const int64_t slots =
                        pb_block_slots[static_cast<size_t>(cp)];
                    if (used && (flush_every_block || used + slots > pb_cap)) {
                        pb_seg_slots.push_back(used);
                        pb_flush_after[static_cast<size_t>(
                            last_block_with_slots)] = 1;
                        pb_seg_start.push_back(cursor);
                        used = 0;
                    }
                    pb_seg_of[static_cast<size_t>(cp)] =
                        static_cast<int32_t>(pb_seg_slots.size());
                    pb_slot_base[static_cast<size_t>(cp)] = used;
                    used += slots;
                    cursor += slots;
                    if (slots) last_block_with_slots = cp;
                }
                if (used) {
                    pb_seg_slots.push_back(used);
                    pb_flush_after[static_cast<size_t>(
                        last_block_with_slots)] = 1;
                }
                pb_blkid_host.assign(
                    static_cast<size_t>(shape.solve_pair_count), 0);
                int64_t slot = 0;
                for (int64_t cp = 0; cp < block_count; ++cp) {
                    const int64_t slots =
                        pb_block_slots[static_cast<size_t>(cp)];
                    if (slots) {
                        pb_scale_of[static_cast<size_t>(cp)] =
                            static_cast<int32_t>(pb_nscale++);
                    }
                    const int32_t scale =
                        pb_scale_of[static_cast<size_t>(cp)];
                    for (int64_t s = 0; s < slots; ++s, ++slot) {
                        pb_blkid_host[static_cast<size_t>(
                            pb_slot_rank_host[static_cast<size_t>(slot)])] =
                            scale;
                    }
                }
            } else {
                allocate_dense_source(context, shape, &buffers);
                cuda_check(cudaMemsetAsync(
                               buffers.owned, 0, shape.packed_bytes,
                               context->compute_stream),
                           "cudaMemsetAsync(libgint transformed raw)");
            }
            cuda_check(cudaMallocFromPoolAsync(reinterpret_cast<void**>(&cart_raw),
                                               cart_bytes, context->memory_pool,
                                               context->compute_stream),
                       "cudaMallocFromPoolAsync(libgint Cartesian raw)");
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&aux_transform_device),
                           aux_transform_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(libgint aux transform)");
            // The block pipeline is strictly ordered on compute_stream:
            //
            //   cart_raw --aux C2S--> aux_sorted --j C2S--> ... --i C2S--> ...
            //
            // Once the auxiliary transforms have been issued, no later stage
            // reads cart_raw.  Ping-pong the two AO transforms between the
            // already-live cart_raw and aux_sorted slabs instead of retaining
            // two more max-block fp64 slabs.  cart_raw is the larger buffer
            // (naux_cart >= naux), so both spherical intermediates fit.
            if (ao_temporary_bytes > cart_bytes || local_bytes > cart_bytes) {
                invalid_state("libgint AO transform exceeds Cartesian ping-pong "
                              "storage");
            }
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&ao_order_device),
                           ao_order_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(libgint AO order)");
            if (compact_native_transforms) {
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(
                                   &compact_metric_indices_device),
                               compact_metric_index_bytes,
                               context->memory_pool, context->compute_stream),
                           "cudaMallocFromPoolAsync(compact metric indices)");
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(
                                   &compact_metric_values_device),
                               compact_metric_value_bytes,
                               context->memory_pool, context->compute_stream),
                           "cudaMallocFromPoolAsync(compact metric values)");
                cuda_check(cudaMemcpyAsync(
                    compact_metric_indices_device,
                    native_host_plan.metric_transform_indices.data(),
                    compact_metric_index_bytes, cudaMemcpyHostToDevice,
                    context->compute_stream),
                    "cudaMemcpyAsync(compact metric indices)");
                cuda_check(cudaMemcpyAsync(
                    compact_metric_values_device,
                    native_host_plan.metric_transform_values.data(),
                    compact_metric_value_bytes, cudaMemcpyHostToDevice,
                    context->compute_stream),
                    "cudaMemcpyAsync(compact metric values)");
            } else {
                cuda_check(cudaMemcpyAsync(
                    aux_transform_device,
                    reinterpret_cast<const void*>(build->aux_transform.data),
                    aux_transform_bytes, cudaMemcpyHostToDevice,
                    context->compute_stream),
                    "cudaMemcpyAsync(libgint aux transform)");
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(
                                   &aux_metric_row_scale_device),
                               aux_metric_row_scale_bytes,
                               context->memory_pool, context->compute_stream),
                           "cudaMallocFromPoolAsync(metric transform row scales)");
                cuda_check(cudaMemcpyAsync(
                    aux_metric_row_scale_device, aux_metric_row_scale.data(),
                    aux_metric_row_scale_bytes, cudaMemcpyHostToDevice,
                    context->compute_stream),
                    "cudaMemcpyAsync(metric transform row scales)");
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(
                                   &aux_permutation_device),
                               aux_permutation_bytes, context->memory_pool,
                               context->compute_stream),
                           "cudaMallocFromPoolAsync(auxiliary permutation)");
                cuda_check(cudaMemcpyAsync(
                    aux_permutation_device, aux_sph_permutation.data(),
                    aux_permutation_bytes, cudaMemcpyHostToDevice,
                    context->compute_stream),
                    "cudaMemcpyAsync(auxiliary permutation)");
            }
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&aux_sorted),
                           aux_cart_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(auxiliary sorted block)");
            cuda_check(cudaMemcpyAsync(
                ao_order_device,
                reinterpret_cast<const void*>(build->ao_order.data),
                ao_order_bytes, cudaMemcpyHostToDevice,
                context->compute_stream), "cudaMemcpyAsync(libgint AO order)");

            const int ncart = static_cast<int>(build->nao_cart);
            const int naux_cart = static_cast<int>(build->naux_cart);
            const int norb_cart = ncart + naux_cart + 1;
            // The 2-centre metric phase.  It depends only on the
            // auxiliary transforms prepared above -- never on the
            // 3-centre loop -- so the pair-block route runs it *before*
            // the loop (legacy's order: `L` must exist to solve each
            // flush) while the dense-J arm keeps it after, unchanged.
            auto run_native_metric_phase = [&]() {
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&metric_cart),
                           metric_cart_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(libgint Cartesian metric)");
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&metric_temporary),
                           metric_temporary_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(libgint metric transform)");
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&metric_native),
                           metric_native_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(libgint native metric)");
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&metric_atm),
                           metric_atm_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(native metric atoms)");
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&metric_bas),
                           metric_bas_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(native metric basis)");
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&metric_env),
                           metric_env_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(native metric environment)");
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&metric_ao_loc),
                           metric_ao_loc_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(native metric AO locations)");
            cuda_check(cudaMallocFromPoolAsync(
                           reinterpret_cast<void**>(&metric_pair_shells),
                           metric_pair_shell_bytes, context->memory_pool,
                           context->compute_stream),
                       "cudaMallocFromPoolAsync(native metric shell list)");
            cuda_check(cudaMemcpyAsync(
                metric_atm, reinterpret_cast<const void*>(build->total_atm.data),
                metric_atm_bytes, cudaMemcpyHostToDevice,
                context->compute_stream), "cudaMemcpyAsync(native metric atoms)");
            cuda_check(cudaMemcpyAsync(
                metric_bas, reinterpret_cast<const void*>(build->total_bas.data),
                metric_bas_bytes, cudaMemcpyHostToDevice,
                context->compute_stream), "cudaMemcpyAsync(native metric basis)");
            cuda_check(cudaMemcpyAsync(
                metric_env, reinterpret_cast<const void*>(build->total_env.data),
                metric_env_bytes, cudaMemcpyHostToDevice,
                context->compute_stream), "cudaMemcpyAsync(native metric environment)");
            cuda_check(cudaMemcpyAsync(
                metric_ao_loc, reinterpret_cast<const void*>(build->ao_loc.data),
                metric_ao_loc_bytes, cudaMemcpyHostToDevice,
                context->compute_stream),
                "cudaMemcpyAsync(native metric AO locations)");
            cuda_check(cudaMemcpyAsync(
                metric_pair_shells,
                reinterpret_cast<const void*>(pair_shells),
                metric_pair_shell_bytes, cudaMemcpyHostToDevice,
                context->compute_stream),
                "cudaMemcpyAsync(native metric shell list)");
            cuda_check(cudaMemsetAsync(metric_cart, 0, metric_cart_bytes,
                                       context->compute_stream),
                       "cudaMemsetAsync(native Cartesian metric)");
            for (int k = 0; k < build->aux_types; ++k) {
                const int type_k = static_cast<int>(build->ao_pair_types) + k;
                const int begin_k = pair_locs[type_k];
                const int count_k = pair_locs[type_k + 1] - begin_k;
                const int shell_k = pair_shells[begin_k];
                const int angular_k = total_bas[
                    shell_k * kBasSlots + kAngularOf];
                // Legacy launches both directions independently.  Its metric
                // is consequently asymmetric at the last bit, and g4x POTRF
                // deliberately consumes the independently evaluated lower
                // triangle.  Mirroring k<=l silently changes that input.
                for (int l = 0; l < build->aux_types; ++l) {
                    const int type_l = static_cast<int>(build->ao_pair_types) + l;
                    const int begin_l = pair_locs[type_l];
                    const int count_l = pair_locs[type_l + 1] - begin_l;
                    const int shell_l = pair_shells[begin_l];
                    const int angular_l = total_bas[
                        shell_l * kBasSlots + kAngularOf];
                    const int status = int8dfk_sm100_metric_2c_exact(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        angular_k, angular_l,
                        metric_pair_shells + begin_k, count_k,
                        metric_pair_shells + begin_l, count_l,
                        metric_atm, metric_bas, metric_env, metric_ao_loc,
                        aux_cart_base, naux_cart, metric_cart,
                        0, 0);
                    if (status != 0) {
                        std::ostringstream out;
                        out << "AOT native metric failed for auxiliary types "
                            << k << " and " << l << " with status " << status;
                        throw StatusError(INT8DFK_STATUS_CUDA_ERROR, out.str());
                    }
                    ++native_metric_launches;
                }
            }
            // Rebuild legacy's ordinary-C2S, sorted-column transform in
            // `metric_temporary`, then execute exactly the left-associated
            // expression `(T^T M_cart) T`.  Row-major storage is viewed by
            // cuBLAS as the transposed column-major matrices; these parameter
            // tuples were checked bit-for-bit against CuPy's two `@` calls.
            {
                if (compact_native_transforms) {
                    cuda_check(cudaMemsetAsync(
                                   metric_temporary, 0,
                                   metric_temporary_bytes,
                                   context->compute_stream),
                               "cudaMemsetAsync(compact metric transform)");
                    const int transform_status =
                        int8dfk_sm100_scatter_sparse_f64(
                            reinterpret_cast<uint64_t>(
                                context->compute_stream),
                            compact_metric_indices_device,
                            compact_metric_values_device,
                            metric_temporary,
                            static_cast<int64_t>(compact_metric_entries));
                    cuda_check(static_cast<cudaError_t>(transform_status),
                               "sm100 compact metric transform");
                    release_u64(
                        compact_metric_indices_device,
                        "cudaFreeAsync(compact metric indices)");
                    release(
                        compact_metric_values_device,
                        "cudaFreeAsync(compact metric values)");
                } else {
                    const int transform_status =
                        int8dfk_sm100_metric_transform_legacy(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        aux_transform_device, aux_permutation_device,
                        aux_metric_row_scale_device, metric_temporary,
                        naux_cart, build->naux);
                    cuda_check(static_cast<cudaError_t>(transform_status),
                               "sm100 legacy metric transform");
                }
                const double one = 1.0;
                const double zero = 0.0;
                // Use the 64-bit cuBLAS ABI only when one of the backing
                // matrices actually crosses the audited 2^31-element limit.
                // The dimensions and leading dimensions are int-sized here;
                // the wide ABI is needed for the large allocation contract,
                // not for every ordinary metric setup.
                const uint64_t i32_element_limit = 2147483647ULL;
                const bool metric_gemm64 =
                    metric_cart_elements > i32_element_limit ||
                    metric_temporary_elements > i32_element_limit ||
                    metric_native_elements > i32_element_limit;
                if (metric_gemm64) {
                    cublas_check(cublasDgemm_64(
                        context->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                        static_cast<int64_t>(naux_cart),
                        static_cast<int64_t>(build->naux),
                        static_cast<int64_t>(naux_cart),
                        &one, metric_cart, static_cast<int64_t>(naux_cart),
                        metric_temporary, static_cast<int64_t>(build->naux),
                        &zero, aux_transform_device, static_cast<int64_t>(naux_cart)),
                        "cublasDgemm_64(legacy metric left transform)");
                    cublas_check(cublasDgemm_64(
                        context->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        static_cast<int64_t>(build->naux),
                        static_cast<int64_t>(build->naux),
                        static_cast<int64_t>(naux_cart),
                        &one, metric_temporary, static_cast<int64_t>(build->naux),
                        aux_transform_device, static_cast<int64_t>(naux_cart),
                        &zero, metric_native, static_cast<int64_t>(build->naux)),
                        "cublasDgemm_64(legacy metric right transform)");
                } else {
                    cublas_check(cublasDgemm(
                        context->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                        naux_cart, build->naux, naux_cart,
                        &one, metric_cart, naux_cart,
                        metric_temporary, build->naux,
                        &zero, aux_transform_device, naux_cart),
                        "cublasDgemm(legacy metric left transform)");
                    cublas_check(cublasDgemm(
                        context->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        build->naux, build->naux, naux_cart,
                        &one, metric_temporary, build->naux,
                        aux_transform_device, naux_cart,
                        &zero, metric_native, build->naux),
                        "cublasDgemm(legacy metric right transform)");
                }
            }
            native_metric_launches += 3;
            release_int(aux_permutation_device,
                        "cudaFreeAsync(auxiliary permutation)");
            release(aux_metric_row_scale_device,
                    "cudaFreeAsync(metric transform row scales)");
            uint64_t metric_phase_temporary = checked_add(
                metric_cart_bytes, metric_temporary_bytes,
                "libgint metric phase temporary bytes");
            metric_phase_temporary = checked_add(
                metric_phase_temporary, metric_native_bytes,
                "libgint metric phase temporary bytes");
            metric_phase_temporary = checked_add(
                metric_phase_temporary, aux_transform_bytes,
                "libgint metric phase temporary bytes");
            metric_phase_temporary = checked_add(
                metric_phase_temporary, metric_descriptor_bytes,
                "libgint metric phase temporary bytes");
            metric_phase_temporary = checked_add(
                metric_phase_temporary, metric_transform_metadata_bytes,
                "libgint metric phase temporary bytes");
            metric_phase_temporary = checked_add(
                metric_phase_temporary, cart_bytes,
                "libgint metric phase temporary bytes");
            metric_phase_temporary = checked_add(
                metric_phase_temporary, aux_cart_bytes,
                "libgint metric phase temporary bytes");
            metric_phase_temporary = checked_add(
                metric_phase_temporary, ao_order_bytes,
                "libgint metric phase temporary bytes");
            metric_phase_temporary = checked_add(
                metric_phase_temporary,
                // Pair-block runs this before anything else is resident; the
                // dense arms run it with the staging tensor still alive.
                pairblock ? 0
                          : shape.keep_dense_j_layout ? 0 : shape.packed_bytes,
                "libgint metric phase temporary high water");
            integral_temporary_high_water = std::max(
                integral_temporary_high_water, metric_phase_temporary);
            release(metric_cart, "cudaFreeAsync(libgint Cartesian metric)");
            release(metric_temporary,
                    "cudaFreeAsync(libgint metric transform temporary)");
            release_int(metric_pair_shells,
                        "cudaFreeAsync(native metric shell list)");
            release_int(metric_ao_loc,
                        "cudaFreeAsync(native metric AO locations)");
            release(metric_env,
                    "cudaFreeAsync(native metric environment)");
            release_int(metric_bas, "cudaFreeAsync(native metric basis)");
            release_int(metric_atm, "cudaFreeAsync(native metric atoms)");
            release(aux_transform_device,
                    "cudaFreeAsync(libgint auxiliary transform)");
            };
            if (pairblock) {
                // Metric + POTRF first -- legacy's order.  Having `L` up
                // front is what lets each flush solve just its own columns;
                // §A22's "the axes are orthogonal" was wrong precisely here.
                run_native_metric_phase();
                {
                    int lwork = 0;
                    cusolver_check(cusolverDnDpotrf_bufferSize(
                        context->cusolver, CUBLAS_FILL_MODE_UPPER,
                        static_cast<int>(shape.naux), metric_native,
                        static_cast<int>(shape.naux), &lwork),
                        "cusolverDnDpotrf_bufferSize");
                    if (lwork < 0) {
                        throw StatusError(
                            INT8DFK_STATUS_INTERNAL,
                            "cuSOLVER returned a negative POTRF workspace size");
                    }
                    const uint64_t workspace_bytes = checked_mul(
                        static_cast<uint64_t>(lwork), sizeof(double),
                        "pair-block POTRF workspace bytes");
                    if (workspace_bytes) {
                        cuda_check(cudaMallocFromPoolAsync(
                                       reinterpret_cast<void**>(
                                           &pb_potrf_workspace),
                                       workspace_bytes, context->memory_pool,
                                       context->compute_stream),
                                   "cudaMallocFromPoolAsync(pair-block POTRF workspace)");
                    }
                    cuda_check(cudaMallocFromPoolAsync(
                                   reinterpret_cast<void**>(&pb_potrf_info),
                                   sizeof(int), context->memory_pool,
                                   context->compute_stream),
                               "cudaMallocFromPoolAsync(pair-block POTRF info)");
                    cudaEvent_t potrf_phase[2] = {};
                    for (auto& event : potrf_phase) {
                        cuda_check(cudaEventCreate(&event),
                                   "cudaEventCreate(pair-block potrf)");
                    }
                    cuda_check(cudaEventRecord(potrf_phase[0],
                                               context->compute_stream),
                               "cudaEventRecord(potrf begin)");
                    // In place: the metric buffer is ours and nothing reads
                    // the unfactorised form again.
                    // Exact legacy call graph (`g4x.lib.cusolver.cholesky`):
                    // the C-order metric is seen transposed by cuSolver and
                    // factorised with UPPER, which consumes the row-major
                    // lower triangle.  LOWER is mathematically equivalent
                    // but selects a different cuSolver algorithm; on this
                    // ill-conditioned metric its factor differs by 8e-11.
                    cusolver_check(cusolverDnDpotrf(
                        context->cusolver, CUBLAS_FILL_MODE_UPPER,
                        static_cast<int>(shape.naux), metric_native,
                        static_cast<int>(shape.naux), pb_potrf_workspace,
                        lwork, pb_potrf_info),
                        "cusolverDnDpotrf");
                    // UPPER leaves U in column-major memory, i.e. U^T=L in
                    // the row-major lower triangle.  Legacy then `_tril`s and
                    // makes an F-order copy.  Copying that row lower into row
                    // upper produces the identical column-major L in place,
                    // ready for the batched LOWER TRSM below.
                    const int factor_layout_status =
                        int8dfk_sm100_symmetrize_lower_to_upper(
                            reinterpret_cast<uint64_t>(
                                context->compute_stream),
                            metric_native, shape.naux);
                    cuda_check(static_cast<cudaError_t>(factor_layout_status),
                               "sm100 legacy POTRF factor layout");
                    ++native_metric_launches;
                    cuda_check(cudaEventRecord(potrf_phase[1],
                                               context->compute_stream),
                               "cudaEventRecord(potrf end)");
                    int* host_info = static_cast<int*>(context->pinned_arena);
                    cuda_check(cudaMemcpyAsync(host_info, pb_potrf_info,
                                               sizeof(int),
                                               cudaMemcpyDeviceToHost,
                                               context->compute_stream),
                               "cudaMemcpyAsync(POTRF info)");
                    cuda_check(cudaStreamSynchronize(context->compute_stream),
                               "cudaStreamSynchronize(pair-block POTRF)");
                    float elapsed = 0.0f;
                    if (cudaEventElapsedTime(&elapsed, potrf_phase[0],
                                             potrf_phase[1]) == cudaSuccess) {
                        context->setup_phase_ms[1] += elapsed;
                    }
                    for (auto& event : potrf_phase) {
                        (void)cudaEventDestroy(event);
                    }
                    release_int(pb_potrf_info,
                                "cudaFreeAsync(pair-block POTRF info)");
                    release(pb_potrf_workspace,
                            "cudaFreeAsync(pair-block POTRF workspace)");
                    if (*host_info < 0) {
                        std::ostringstream out;
                        out << "cusolverDnDpotrf reported invalid argument "
                            << -*host_info;
                        throw StatusError(INT8DFK_STATUS_INTERNAL, out.str());
                    }
                    if (*host_info > 0) {
                        std::ostringstream out;
                        out << "gint_build.metric is not positive definite "
                               "(POTRF info=" << *host_info << ')';
                        invalid(out.str());
                    }


                    {
                        const auto i8_it = context->config_find("INT8_PB_METRIC_INT8");
                        const int i8_mode = i8_it != context->config.end()
                            ? std::atoi(i8_it->second.value.c_str()) : 0;
                        if (i8_mode < 0 || i8_mode > 2) {
                            invalid("INT8_PB_METRIC_INT8 must be 0, 1 or 2");
                        }
                        i8_metric_active = i8_mode >= 1;
                    }
                    if (i8_metric_active) {
                        i8_ndig = config_integer(context, "INT8_PB_METRIC_NDIG");
                        const int i8_mts = config_integer(context, "INT8_PB_METRIC_MTS");
                        if (i8_ndig < 2 || i8_ndig > 6) {
                            invalid("INT8_PB_METRIC_NDIG must be in [2, 6]");
                        }
                        if (i8_mts < 0) invalid("INT8_PB_METRIC_MTS must be nonnegative");
                        if (pb_cap <= 0) invalid_state("int8 metric solve requires a flush cap");
                        i8_mp = int8dfk::native::align_kernel_width(
                            static_cast<int>(shape.naux), 8,
                            "INT8 metric M width exceeds int32");
                        i8_kpad = int8dfk::native::align_kernel_width(
                            static_cast<int>(shape.naux),
                            int8dfk::native::kKernelAoAlignment,
                            "INT8 metric K width exceeds int32");


                        const int64_t cap = std::max<int64_t>(
                            1, (INT64_C(1) << 31) /
                                   std::max<int64_t>(1, shape.naux * INT64_C(16384)));
                        i8_plan.clear();
                        int i8_terms = 0;
                        for (int g = 0; g <= std::min(i8_mts, 2 * i8_ndig - 2); ++g) {
                            std::vector<std::pair<int, int>> terms;
                            for (int u = 0; u < i8_ndig; ++u) {
                                const int t = g - u;
                                if (t >= 0 && t < i8_ndig) terms.emplace_back(t, u);
                            }
                            const double w = std::pow(256.0, -static_cast<double>(g));
                            for (size_t c0 = 0; c0 < terms.size();
                                 c0 += static_cast<size_t>(cap)) {
                                I8Plane plane;
                                plane.weight = w;
                                plane.terms.assign(
                                    terms.begin() + static_cast<std::ptrdiff_t>(c0),
                                    terms.begin() + static_cast<std::ptrdiff_t>(
                                        std::min(terms.size(), c0 + static_cast<size_t>(cap))));
                                i8_terms += static_cast<int>(plane.terms.size());
                                i8_plan.push_back(std::move(plane));
                            }
                        }
                        context->metric_i8_ndig = i8_ndig;
                        context->metric_i8_mts = i8_mts;
                        context->metric_i8_terms = i8_terms;
                        context->metric_i8_planes = static_cast<int>(i8_plan.size());
                        cudaEvent_t i8_prep[2] = {};
                        for (auto& event : i8_prep) {
                            cuda_check(cudaEventCreate(&event),
                                       "cudaEventCreate(int8 metric prepare)");
                        }
                        cuda_check(cudaEventRecord(i8_prep[0], context->compute_stream),
                                   "cudaEventRecord(int8 metric prepare begin)");

                        cuda_check(cudaMallocFromPoolAsync(
                                       reinterpret_cast<void**>(&i8_work),
                                       metric_native_bytes, context->memory_pool,
                                       context->compute_stream),
                                   "cudaMallocFromPoolAsync(int8 metric trtri work)");
                        cuda_check(cudaMemcpyAsync(i8_work, metric_native,
                                                   metric_native_bytes,
                                                   cudaMemcpyDeviceToDevice,
                                                   context->compute_stream),
                                   "cudaMemcpyAsync(int8 metric trtri work)");
                        size_t trtri_device_bytes = 0;
                        size_t trtri_host_bytes = 0;
                        cusolver_check(cusolverDnXtrtri_bufferSize(
                            context->cusolver, CUBLAS_FILL_MODE_UPPER,
                            CUBLAS_DIAG_NON_UNIT, static_cast<int64_t>(shape.naux),
                            CUDA_R_64F, i8_work, static_cast<int64_t>(shape.naux),
                            &trtri_device_bytes, &trtri_host_bytes),
                            "cusolverDnXtrtri_bufferSize");
                        if (trtri_device_bytes) {
                            cuda_check(cudaMallocFromPoolAsync(
                                           &i8_trtri_workspace, trtri_device_bytes,
                                           context->memory_pool, context->compute_stream),
                                       "cudaMallocFromPoolAsync(int8 metric trtri workspace)");
                        }
                        std::vector<char> trtri_host(trtri_host_bytes ? trtri_host_bytes : 1);
                        cuda_check(cudaMallocFromPoolAsync(
                                       reinterpret_cast<void**>(&i8_trtri_info), sizeof(int),
                                       context->memory_pool, context->compute_stream),
                                   "cudaMallocFromPoolAsync(int8 metric trtri info)");
                        cusolver_check(cusolverDnXtrtri(
                            context->cusolver, CUBLAS_FILL_MODE_UPPER,
                            CUBLAS_DIAG_NON_UNIT, static_cast<int64_t>(shape.naux),
                            CUDA_R_64F, i8_work, static_cast<int64_t>(shape.naux),
                            i8_trtri_workspace, trtri_device_bytes,
                            trtri_host.data(), trtri_host_bytes, i8_trtri_info),
                            "cusolverDnXtrtri");
                        int* trtri_host_info = static_cast<int*>(context->pinned_arena);
                        cuda_check(cudaMemcpyAsync(trtri_host_info, i8_trtri_info,
                                                   sizeof(int), cudaMemcpyDeviceToHost,
                                                   context->compute_stream),
                                   "cudaMemcpyAsync(int8 metric trtri info)");
                        cuda_check(cudaStreamSynchronize(context->compute_stream),
                                   "cudaStreamSynchronize(int8 metric trtri)");
                        if (*trtri_host_info != 0) {
                            std::ostringstream out;
                            out << "cusolverDnXtrtri failed (info=" << *trtri_host_info << ')';
                            throw StatusError(INT8DFK_STATUS_INTERNAL, out.str());
                        }
                        release_int(i8_trtri_info, "cudaFreeAsync(int8 metric trtri info)");
                        if (i8_trtri_workspace) {
                            cuda_check(cudaFreeAsync(i8_trtri_workspace, context->compute_stream),
                                       "cudaFreeAsync(int8 metric trtri workspace)");
                            i8_trtri_workspace = nullptr;
                        }

                        const uint64_t a_plane = checked_mul(
                            static_cast<uint64_t>(i8_mp), static_cast<uint64_t>(i8_kpad),
                            "int8 metric A plane elements");
                        const uint64_t a_bytes = checked_mul(
                            a_plane, static_cast<uint64_t>(i8_ndig), "int8 metric A bytes");
                        cuda_check(cudaMallocFromPoolAsync(
                                       reinterpret_cast<void**>(&i8_a), a_bytes,
                                       context->memory_pool, context->compute_stream),
                                   "cudaMallocFromPoolAsync(int8 metric A planes)");
                        cuda_check(cudaMemsetAsync(i8_a, 0, a_bytes, context->compute_stream),
                                   "cudaMemsetAsync(int8 metric A planes)");
                        cuda_check(cudaMallocFromPoolAsync(
                                       reinterpret_cast<void**>(&i8_sa),
                                       static_cast<size_t>(i8_mp) * sizeof(double),
                                       context->memory_pool, context->compute_stream),
                                   "cudaMallocFromPoolAsync(int8 metric A scales)");

                        cuda_check(cudaMemsetAsync(i8_sa, 0,
                                                   static_cast<size_t>(i8_mp) * sizeof(double),
                                                   context->compute_stream),
                                   "cudaMemsetAsync(int8 metric A scales)");
                        cuda_check(static_cast<cudaError_t>(int8dfk_sm100_i8_dsplit_rows(
                            reinterpret_cast<uint64_t>(context->compute_stream),
                            i8_work, shape.naux, shape.naux, shape.naux, i8_kpad,
                            i8_ndig, 1, i8_a, static_cast<int64_t>(a_plane), i8_sa)),
                            "sm100 int8 metric L^-1 digit split");
                        release(i8_work, "cudaFreeAsync(int8 metric trtri work)");

                        const uint64_t b_plane = checked_mul(
                            static_cast<uint64_t>(pb_cap), static_cast<uint64_t>(i8_kpad),
                            "int8 metric B plane elements");
                        const uint64_t b_bytes = checked_mul(
                            b_plane, static_cast<uint64_t>(i8_ndig), "int8 metric B bytes");
                        cuda_check(cudaMallocFromPoolAsync(
                                       reinterpret_cast<void**>(&i8_b), b_bytes,
                                       context->memory_pool, context->compute_stream),
                                   "cudaMallocFromPoolAsync(int8 metric B planes)");
                        cuda_check(cudaMemsetAsync(i8_b, 0, b_bytes, context->compute_stream),
                                   "cudaMemsetAsync(int8 metric B planes)");
                        cuda_check(cudaMallocFromPoolAsync(
                                       reinterpret_cast<void**>(&i8_sb),
                                       static_cast<size_t>(pb_cap) * sizeof(double),
                                       context->memory_pool, context->compute_stream),
                                   "cudaMallocFromPoolAsync(int8 metric B scales)");
                        const uint64_t g_bytes = checked_mul(
                            checked_mul(static_cast<uint64_t>(i8_mp),
                                        static_cast<uint64_t>(pb_cap),
                                        "int8 metric G elements"),
                            sizeof(int), "int8 metric G bytes");
                        cuda_check(cudaMallocFromPoolAsync(
                                       reinterpret_cast<void**>(&i8_g), g_bytes,
                                       context->memory_pool, context->compute_stream),
                                   "cudaMallocFromPoolAsync(int8 metric G plane)");
                        cuda_check(cudaEventRecord(i8_prep[1], context->compute_stream),
                                   "cudaEventRecord(int8 metric prepare end)");
                        cuda_check(cudaEventSynchronize(i8_prep[1]),
                                   "cudaEventSynchronize(int8 metric prepare)");
                        float prep_ms = 0.0f;
                        if (cudaEventElapsedTime(&prep_ms, i8_prep[0], i8_prep[1]) == cudaSuccess) {
                            context->metric_i8_prepare_ms += prep_ms;
                        }
                        for (auto& event : i8_prep) (void)cudaEventDestroy(event);

                        release(metric_native, "cudaFreeAsync(libgint native metric)");
                        context->last_metric_solve = "int8-digit-gemm";
                    } else {
                        context->last_metric_solve = "fp64-trsm";
                    }
                }


                if (pairblock &&
                        pgroup_incremental_selected(context, shape,
                                                    &pgroup_span,
                                                    &pgroup_resident)) {
                    const int64_t segments =
                        static_cast<int64_t>(pb_seg_slots.size());
                    std::vector<int64_t> seg_end(
                        static_cast<size_t>(std::max<int64_t>(segments, 1)), 0);


                    bool contiguous = segments > 0;
                    if (contiguous) {
                        std::vector<int64_t> lo(
                            static_cast<size_t>(segments),
                            static_cast<int64_t>(shape.solve_pair_count));
                        std::vector<int64_t> hi(static_cast<size_t>(segments), -1);
                        std::vector<int64_t> counted(
                            static_cast<size_t>(segments), 0);
                        int64_t slot = 0;
                        for (int64_t cp = 0; cp < build->ao_pair_types; ++cp) {
                            const int64_t slots =
                                pb_block_slots[static_cast<size_t>(cp)];
                            const size_t seg = static_cast<size_t>(
                                pb_seg_of[static_cast<size_t>(cp)]);
                            for (int64_t s = 0; s < slots; ++s, ++slot) {
                                const int64_t rank = pb_slot_rank_host[
                                    static_cast<size_t>(slot)];
                                lo[seg] = std::min(lo[seg], rank);
                                hi[seg] = std::max(hi[seg], rank);
                                ++counted[seg];
                            }
                        }
                        int64_t expected = 0;
                        for (int64_t seg = 0; seg < segments; ++seg) {
                            const size_t index = static_cast<size_t>(seg);
                            if (counted[index] <= 0 || lo[index] != expected ||
                                    hi[index] - lo[index] + 1 != counted[index]) {
                                contiguous = false;
                                break;
                            }
                            seg_end[index] = hi[index] + 1;
                            expected = seg_end[index];
                        }
                        if (expected !=
                                static_cast<int64_t>(shape.solve_pair_count)) {
                            contiguous = false;
                        }
                    }
                    if (contiguous) {
                        const auto budget_it =
                            context->config_find("INT8_NATIVE_PGROUP_GB");
                        const double budget_gb = budget_it ==
                                context->config.end() || budget_it->second.value.empty()
                            ? 80.0 : std::atof(budget_it->second.value.c_str());
                        const uint64_t per_pair = checked_mul(
                            shape.digit_row_stride,
                            static_cast<uint64_t>(kResidentDigitCount),
                            "pair-group bytes per pair");
                        const uint64_t budget = static_cast<uint64_t>(
                            std::max(0.25, budget_gb) * 1.0e9);
                        const int64_t cap_pairs = static_cast<int64_t>(
                            std::max<uint64_t>(1, budget / per_pair));
                        const int64_t total_pairs =
                            static_cast<int64_t>(shape.solve_pair_count);

                        int64_t wanted = std::max<int64_t>(
                            1, (total_pairs + cap_pairs - 1) / cap_pairs);
                        // The production default is speed-first within the

                        // tensor of 32--80 GB is fastest as one group: tail
                        // fusion then avoids every provisional decode and the
                        // stream peak remains below resident (c80--c120).  On
                        // medium tensors that overlap is proportionally larger

                        // balanced groups from 1 up to 32 GB.  Above 80 GB the
                        // cap naturally restores multiple groups.  An explicit
                        // budget remains an exact request and bypasses this
                        // default-only medium split.
                        constexpr uint64_t kAdaptiveSplitFloorBytes =
                            UINT64_C(1000000000);
                        constexpr uint64_t kSpeedFirstSingleGroupFloorBytes =
                            UINT64_C(32000000000);
                        const uint64_t total_group_bytes = checked_mul(
                            per_pair, static_cast<uint64_t>(total_pairs),
                            "pair-group total digit bytes");
                        const bool default_budget =
                            budget_it == context->config.end() ||
                            budget_it->second.source == "default";
                        if (default_budget && total_pairs > 1 &&
                                total_group_bytes >= kAdaptiveSplitFloorBytes &&
                                total_group_bytes <
                                    kSpeedFirstSingleGroupFloorBytes) {
                            wanted = 2;
                        }
                        const int64_t target =
                            (total_pairs + wanted - 1) / wanted;
                        std::vector<int64_t> begins;
                        begins.push_back(0);
                        pgroup_seg_end.clear();
                        int64_t start = 0;
                        for (int64_t seg = 0; seg < segments; ++seg) {
                            const int64_t end = seg_end[static_cast<size_t>(seg)];
                            const bool last = seg + 1 == segments;
                            if (end > start && (end - start >= target || last)) {
                                begins.push_back(end);
                                pgroup_seg_end.push_back(seg + 1);
                                start = end;
                            }
                        }
                        int64_t maximum = 0;
                        for (size_t g = 0; g + 1 < begins.size(); ++g) {
                            maximum = std::max(maximum, begins[g + 1] - begins[g]);
                        }
                        context->pgroup_pair_begin = begins;
                        context->pgroup_count =
                            static_cast<int64_t>(pgroup_seg_end.size());
                        context->pgroup_max_pairs = maximum;
                        context->pgroup_span = pgroup_span;
                        context->pgroup_blocks =
                            int8dfk::native::lblock_count_for_span(
                                shape.naux, pgroup_span);
                        const size_t pieces = static_cast<size_t>(
                            context->pgroup_blocks * context->pgroup_count);
                        const auto pin_it =
                            context->config_find("INT8_NATIVE_PGROUP_PINNED");
                        context->pgroup_piece_pinned =
                            pin_it != context->config.end() &&
                            pin_it->second.value == "1";
                        context->pgroup_piece_bytes.assign(pieces, 0);
                        context->pgroup_piece_host.assign(pieces, nullptr);
                        context->pgroup_piece_device.assign(pieces, nullptr);
                        context->pgroup_piece_disk_offsets.assign(
                            pieces, kNoPgroupDiskOffset);
                        context->pgroup_piece_disk_io_bytes.assign(pieces, 0);
                        context->pgroup_piece_total_bytes = 0;
                        context->pgroup_piece_device_bytes = 0;
                        context->pgroup_piece_host_bytes = 0;
                        context->pgroup_piece_disk_bytes = 0;
                        context->pgroup_piece_device_high_water = 0;
                        context->pgroup_async_host_jobs = 0;
                        context->pgroup_async_disk_jobs = 0;
                        context->pgroup_async_slot_wait_ns = 0;
                        context->pgroup_piece_device_budget = 0;
                        context->pgroup_piece_host_budget = 0;
                        context->pgroup_piece_policy = "legacy-host";
                        context->pgroup_disk_write_bytes = 0;
                        context->pgroup_disk_read_bytes = 0;
                        pgroup_digit_bytes = checked_mul(
                            checked_mul(shape.digit_row_stride,
                                        static_cast<uint64_t>(maximum),
                                        "pair-group digit elements"),
                            kResidentDigitCount, "pair-group digit bytes");
                        pgroup_active = context->pgroup_count > 0 && maximum > 0;
                    }
                    if (!pgroup_active) {
                        context->pgroup_count = 0;
                        context->pgroup_pair_begin.clear();
                        context->pgroup_piece_bytes.clear();
                        context->pgroup_piece_host.clear();
                        context->pgroup_piece_device.clear();
                        context->pgroup_piece_disk_offsets.clear();
                        context->pgroup_piece_disk_io_bytes.clear();
                    }
                }
                // The digit planes are the build's residency; everything else
                // in flight is one flush segment.
                allocate_dense_resident(context, shape, &buffers,
                                        pgroup_active ? pgroup_digit_bytes : 0);
                if (pgroup_active) {
                    pgroup_piece_raw_bytes = checked_mul(
                        checked_mul(
                            static_cast<uint64_t>(kResidentDigitCount),
                            static_cast<uint64_t>(context->pgroup_max_pairs),
                            "pair-group piece plane pairs"),
                        static_cast<uint64_t>(pgroup_span),
                        "pair-group piece bytes");
                    pgroup_piece_capacity = int8dfk_sm100_zc32_max_encoded_bytes(
                        pgroup_piece_raw_bytes);
                    pgroup_final_raw_block_bytes = checked_mul(
                        checked_mul(
                            static_cast<uint64_t>(kResidentDigitCount),
                            static_cast<uint64_t>(shape.solve_pair_count),
                            "pair-group final L-block plane pairs"),
                        static_cast<uint64_t>(pgroup_span),
                        "pair-group final L-block bytes");
                    pgroup_final_encoded_capacity =
                        int8dfk_sm100_zc32_max_encoded_bytes(
                            pgroup_final_raw_block_bytes);
                    pgroup_workspace_bytes =
                        int8dfk_sm100_zc32_encode_workspace_bytes(
                            pgroup_piece_raw_bytes);
                    if (!pgroup_piece_capacity || !pgroup_final_encoded_capacity ||
                            !pgroup_workspace_bytes) {
                        unsupported("native ZC32 pair-group piece exceeds the "
                                    "AOT codec limits");
                    }
                    // Two raw/workspace slots let the asynchronous ZC32
                    // analyzer drain a small batch before the host resolves
                    // exact sizes.  These are provisional pieces, not copies
                    // of the full digit tensor, and are reclaimed below.
                    const uint64_t pgroup_analyze_slots = 2;
                    const uint64_t pgroup_piece_raw_stride =
                        (pgroup_piece_raw_bytes + 255) & ~UINT64_C(255);
                    const uint64_t pgroup_workspace_stride =
                        (pgroup_workspace_bytes + 255) & ~UINT64_C(255);
                    cuda_check(cudaMallocFromPoolAsync(
                                   reinterpret_cast<void**>(&pgroup_piece_raw),
                                   checked_mul(pgroup_piece_raw_stride,
                                               pgroup_analyze_slots,
                                               "pair-group gather pipeline bytes"),
                                   context->memory_pool,
                                   context->compute_stream),
                               "cudaMallocFromPoolAsync(pair-group gather)");
                    cuda_check(cudaMallocFromPoolAsync(
                                   &pgroup_workspace,
                                   checked_mul(pgroup_workspace_stride,
                                               pgroup_analyze_slots,
                                               "pair-group workspace pipeline bytes"),
                                   context->memory_pool,
                                   context->compute_stream),
                               "cudaMallocFromPoolAsync(pair-group workspace)");

                    cuda_check(cudaMallocFromPoolAsync(
                                   reinterpret_cast<void**>(
                                       &pgroup_piece_encoded),
                                   checked_mul(2, pgroup_piece_capacity,
                                               "pair-group encoded bytes"),
                                   context->memory_pool,
                                   context->compute_stream),
                               "cudaMallocFromPoolAsync(pair-group encoded)");
                    // The adaptive piece policy is deliberately computed only
                    // after the fixed group/gather/codec scratch exists.  Its
                    // auto device budget therefore measures real free VRAM,
                    // while the raw full-tensor and final-L-block reserves keep
                    // the temporary cache below the resident envelope.
                    bool device_budget_auto = false;
                    const uint64_t explicit_device_budget =
                        pgroup_config_gb(context,
                                         "INT8_NATIVE_PGROUP_DEVICE_GB",
                                         &device_budget_auto);
                    if (device_budget_auto) {
                        size_t free_bytes = 0;
                        size_t total_bytes = 0;
                        cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes),
                                   "cudaMemGetInfo(pair-group device budget)");
                        const uint64_t assembly_reserve = checked_add(
                            checked_add(
                                checked_add(
                                    pgroup_final_raw_block_bytes,
                                    pgroup_piece_raw_bytes,
                                    "pair-group decode reserve"),
                                pgroup_workspace_bytes,
                                "pair-group codec reserve"),
                            checked_add(
                                pgroup_piece_capacity,
                                pgroup_final_encoded_capacity,
                                "pair-group encoded reserve"),
                            "pair-group assembly reserve");
                        const uint64_t safety = std::max<uint64_t>(
                            UINT64_C(1000000000),
                            static_cast<uint64_t>(free_bytes) / 20);
                        const uint64_t protected_bytes = checked_add(
                            assembly_reserve, safety,
                            "pair-group device safety reserve");
                        const uint64_t free_after_reserve =
                            static_cast<uint64_t>(free_bytes) > protected_bytes
                                ? static_cast<uint64_t>(free_bytes) - protected_bytes
                                : 0;
                        context->pgroup_piece_device_budget = std::min<uint64_t>(
                            shape.digit_bytes, free_after_reserve);
                    } else {
                        context->pgroup_piece_device_budget =
                            explicit_device_budget;
                    }
                    bool host_budget_auto = false;
                    const uint64_t explicit_host_budget =
                        pgroup_config_gb(context,
                                         "INT8_NATIVE_PGROUP_HOST_GB",
                                         &host_budget_auto);
                    if (host_budget_auto) {
                        const uint64_t final_raw_reserve = checked_mul(
                            pgroup_final_encoded_capacity,
                            static_cast<uint64_t>(context->pgroup_blocks),
                            "pair-group final host reserve");
                        context->pgroup_piece_host_budget =
                            pgroup_auto_host_room(context, final_raw_reserve);
                    } else {
                        context->pgroup_piece_host_budget = explicit_host_budget;
                    }
                    const auto pgroup_async_it =
                        context->config_find("INT8_NATIVE_PGROUP_ASYNC");
                    if (pgroup_async_it == context->config.end()) {
                        invalid("native config is missing INT8_NATIVE_PGROUP_ASYNC");
                    }
                    context->pgroup_piece_policy =
                        pgroup_async_it->second.value == "1"
                            ? "adaptive-device-host-disk"
                            : "legacy-host";
                }
                if (context->symscale_w &&
                        context->symscale_w_nao < shape.nao) {
                    cuda_check(cudaFree(context->symscale_w),
                               "cudaFree(symmetric rank-1 w resize)");
                    context->symscale_w = nullptr;
                }
                if (!context->symscale_w) {
                    cuda_check(cudaMalloc(
                                   reinterpret_cast<void**>(
                                       &context->symscale_w),
                                   static_cast<size_t>(shape.nao) *
                                       sizeof(double)),
                               "cudaMalloc(symmetric rank-1 w)");
                    context->symscale_w_nao = shape.nao;
                }
                cuda_check(cudaMemcpyAsync(
                               context->symscale_w, pb_symw_host.data(),
                               static_cast<size_t>(shape.nao) * sizeof(double),
                               cudaMemcpyHostToDevice,
                               context->compute_stream),
                           "cudaMemcpyAsync(pair-block Schwarz w)");
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&pb_stage),
                               pb_stage_bytes, context->memory_pool,
                               context->compute_stream),
                           "cudaMallocFromPoolAsync(pair-block stage)");
                const uint64_t cprov_bytes = checked_mul(
                    checked_mul(static_cast<uint64_t>(pb_nscale ? pb_nscale : 1),
                                static_cast<uint64_t>(shape.naux),
                                "pair-block provisional scale elements"),
                    sizeof(double), "pair-block provisional scale bytes");
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&pb_cprov),
                               cprov_bytes, context->memory_pool,
                               context->compute_stream),
                           "cudaMallocFromPoolAsync(pair-block provisional scales)");
                cuda_check(cudaMemsetAsync(pb_cprov, 0, cprov_bytes,
                                           context->compute_stream),
                           "cudaMemsetAsync(pair-block provisional scales)");
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&pb_cl),
                               static_cast<uint64_t>(shape.naux) *
                                   sizeof(double),
                               context->memory_pool, context->compute_stream),
                           "cudaMallocFromPoolAsync(pair-block global scale)");
                const uint64_t map_bytes = checked_mul(
                    static_cast<uint64_t>(pb_block_map_host.size()),
                    sizeof(int32_t), "pair-block map bytes");
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&pb_block_map_device),
                               map_bytes, context->memory_pool,
                               context->compute_stream),
                           "cudaMallocFromPoolAsync(pair-block map)");
                cuda_check(cudaMemcpyAsync(
                               pb_block_map_device, pb_block_map_host.data(),
                               map_bytes, cudaMemcpyHostToDevice,
                               context->compute_stream),
                           "cudaMemcpyAsync(pair-block map)");
                const uint64_t rank_bytes = checked_mul(
                    static_cast<uint64_t>(shape.solve_pair_count),
                    sizeof(int32_t), "pair-block slot rank bytes");
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&pb_slot_rank_device),
                               rank_bytes, context->memory_pool,
                               context->compute_stream),
                           "cudaMallocFromPoolAsync(pair-block slot ranks)");
                cuda_check(cudaMemcpyAsync(
                               pb_slot_rank_device, pb_slot_rank_host.data(),
                               rank_bytes, cudaMemcpyHostToDevice,
                               context->compute_stream),
                           "cudaMemcpyAsync(pair-block slot ranks)");
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&pb_blkid_device),
                               rank_bytes, context->memory_pool,
                               context->compute_stream),
                           "cudaMallocFromPoolAsync(pair-block segment ids)");
                cuda_check(cudaMemcpyAsync(
                               pb_blkid_device, pb_blkid_host.data(),
                               rank_bytes, cudaMemcpyHostToDevice,
                               context->compute_stream),
                           "cudaMemcpyAsync(pair-block segment ids)");
                if (context->debug_capture_flags & 4u) {
                    context->debug_solved_bytes = checked_mul(
                        checked_mul(static_cast<uint64_t>(shape.solve_pair_count),
                                    static_cast<uint64_t>(shape.naux),
                                    "debug solved elements"),
                        sizeof(double), "debug solved bytes");
                    context->debug_slot_rank_bytes = rank_bytes;
                    cuda_check(cudaMalloc(
                                   reinterpret_cast<void**>(
                                       &context->debug_solved),
                                   context->debug_solved_bytes),
                               "cudaMalloc(debug solved blocks)");
                    cuda_check(cudaMalloc(
                                   reinterpret_cast<void**>(
                                       &context->debug_rhs),
                                   context->debug_solved_bytes),
                               "cudaMalloc(debug pair-block RHS)");
                    cuda_check(cudaMalloc(
                                   reinterpret_cast<void**>(
                                       &context->debug_slot_ranks),
                                   context->debug_slot_rank_bytes),
                               "cudaMalloc(debug solved slot ranks)");
                    cuda_check(cudaMemcpyAsync(
                                   context->debug_slot_ranks,
                                   pb_slot_rank_host.data(), rank_bytes,
                                   cudaMemcpyHostToDevice,
                                   context->compute_stream),
                                   "cudaMemcpyAsync(debug solved slot ranks)");
                }
                if (context->storage_ablation_enabled) {
                    if (i8_metric_active) {
                        invalid("storage ablation requires the FP64 metric solve");
                    }
                    initialize_storage_ablation_device(context, shape);
                }
            }
            auto pb_flush = [&](int64_t seg) {
                const int64_t used =
                    pb_seg_slots[static_cast<size_t>(seg)];
                if (!used) return;
                std::array<cudaEvent_t, 4> events{};
                // Per-flush CUDA events are useful for the optional phase
                // microscope, but creating four driver objects for every
                // flush is itself a measurable part of the normal GINT
                // setup path (c90: ~1.9 s in host_flush_issue).  Production
                // only needs the aggregate integral bracket below; retain
                // the detailed TRSM/quantise/gap split behind the existing
                // debug capture flag.
                if (loop_phase_split) {
                    for (auto& event : events) {
                        cuda_check(cudaEventCreate(&event),
                                   "cudaEventCreate(pair-block flush)");
                    }
                    cuda_check(cudaEventRecord(events[0], context->compute_stream),
                               "cudaEventRecord(flush trsm begin)");
                }
                if (context->debug_capture_flags & 4u) {
                    const uint64_t rhs_offset = checked_mul(
                        static_cast<uint64_t>(
                            pb_seg_start[static_cast<size_t>(seg)]),
                        static_cast<uint64_t>(shape.naux),
                        "debug RHS offset elements");
                    const uint64_t rhs_elements = checked_mul(
                        static_cast<uint64_t>(used),
                        static_cast<uint64_t>(shape.naux),
                        "debug RHS segment elements");
                    cuda_check(cudaMemcpyAsync(
                                   context->debug_rhs + rhs_offset,
                                   pb_stage,
                                   checked_mul(rhs_elements, sizeof(double),
                                               "debug RHS segment bytes"),
                                   cudaMemcpyDeviceToDevice,
                                   context->compute_stream),
                               "cudaMemcpyAsync(debug pair-block RHS)");
                }
                if (i8_metric_active) {


                    const uint64_t b_plane = static_cast<uint64_t>(pb_cap) *
                        static_cast<uint64_t>(i8_kpad);
                    cuda_check(static_cast<cudaError_t>(int8dfk_sm100_i8_dsplit_rows(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        pb_stage, shape.naux, used, shape.naux, i8_kpad, i8_ndig, 0,
                        i8_b, static_cast<int64_t>(b_plane), i8_sb)),
                        "sm100 int8 metric RHS digit split");
                    const uint64_t a_plane = static_cast<uint64_t>(i8_mp) *
                        static_cast<uint64_t>(i8_kpad);
                    const int32_t alpha_i = 1;
                    for (size_t j = 0; j < i8_plan.size(); ++j) {
                        const I8Plane& plane = i8_plan[j];
                        for (size_t i = 0; i < plane.terms.size(); ++i) {
                            const int32_t beta_i = i ? 1 : 0;
                            const int8_t* a_s = i8_a +
                                static_cast<uint64_t>(plane.terms[i].first) * a_plane;
                            const int8_t* b_u = i8_b +
                                static_cast<uint64_t>(plane.terms[i].second) * b_plane;


                            cublas_check(cublasGemmEx(
                                context->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                static_cast<int>(i8_mp), static_cast<int>(used),
                                static_cast<int>(i8_kpad), &alpha_i,
                                a_s, CUDA_R_8I, static_cast<int>(i8_kpad),
                                b_u, CUDA_R_8I, static_cast<int>(i8_kpad), &beta_i,
                                i8_g, CUDA_R_32I, static_cast<int>(i8_mp),
                                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT),
                                "cublasGemmEx(int8 metric solve)");
                            ++context->metric_i8_gemm_calls;
                        }
                        cuda_check(static_cast<cudaError_t>(int8dfk_sm100_i8_accumulate(
                            reinterpret_cast<uint64_t>(context->compute_stream),
                            i8_g, i8_mp, shape.naux, used, plane.weight,
                            j == 0 ? 1 : 0, j + 1 == i8_plan.size() ? 1 : 0,
                            i8_sa, i8_sb, pb_stage, shape.naux)),
                            "sm100 int8 metric accumulate");
                    }
                } else {
                    const double one = 1.0;
                    // Same call shape as legacy's `solve_triangular(L, F)`:
                    // column-major `(naux, used)`, left side, lower, no
                    // transpose.
                    cublas_check(cublasDtrsm(
                        context->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                        CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                        static_cast<int>(shape.naux), static_cast<int>(used),
                        &one, metric_native, static_cast<int>(shape.naux),
                        pb_stage, static_cast<int>(shape.naux)),
                        "cublasDtrsm(pair-block flush)");
                }
                if (context->debug_capture_flags & 4u) {
                    const uint64_t solved_offset = checked_mul(
                        static_cast<uint64_t>(
                            pb_seg_start[static_cast<size_t>(seg)]),
                        static_cast<uint64_t>(shape.naux),
                        "debug solved offset elements");
                    const uint64_t solved_elements = checked_mul(
                        static_cast<uint64_t>(used),
                        static_cast<uint64_t>(shape.naux),
                        "debug solved segment elements");
                    cuda_check(cudaMemcpyAsync(
                                   context->debug_solved + solved_offset,
                                   pb_stage,
                                   checked_mul(solved_elements, sizeof(double),
                                               "debug solved segment bytes"),
                                   cudaMemcpyDeviceToDevice,
                                   context->compute_stream),
                               "cudaMemcpyAsync(debug solved segment)");
                }
                if (context->storage_ablation_enabled) {
                    consume_storage_ablation_segment(
                        context, pb_stage, pb_slot_rank_device,
                        pb_slot_rank_host,
                        pb_seg_start[static_cast<size_t>(seg)], used);
                }
                if (loop_phase_split) {
                    cuda_check(cudaEventRecord(events[1], context->compute_stream),
                               "cudaEventRecord(flush trsm end)");
                    cuda_check(cudaEventRecord(events[2], context->compute_stream),
                               "cudaEventRecord(flush quantise begin)");
                }
                // TRSM batching changes only the call width.  Legacy still
                // computes its provisional onepass scale and digit split once
                // per AO pair block (`quant_pass` sees each yielded X slice
                // separately).  Treating the whole 8192-column flush as one
                // scale segment changes the first quantisation error before
                // renormalisation, even though the final global c_l is the
                // same.  Walk the block-local contiguous slices here so the
                // cprov/blkid graph is exactly legacy's.
                int64_t block_launches = 0;
                // The incremental pair-group buffer is allocated at the
                // widest group, but each group's digit planes must use that
                // group's *actual* pair stride.  The L-block gather/assembly
                // APIs receive `group_pairs` and therefore advance from digit
                // plane t to t+1 by `group_pairs * digit_row_stride`.
                //
                // Using `pgroup_max_pairs` here happened to work while there
                // was only one group.  As soon as raw digits exceeded the
                // group budget (8 GB by default), a shorter group -- normally
                // the tail -- was gathered with a different plane stride and
                // planes 1..4 came from the wrong addresses.  Resident data
                // stayed exact, while devcomp/stream K drifted by ~1e-3.
                int64_t pgroup_pairs = 0;
                if (pgroup_active) {
                    if (pgroup_cursor < 0 ||
                            pgroup_cursor >= context->pgroup_count) {
                        invalid_state("native pair-group cursor is outside its plan");
                    }
                    pgroup_pairs = context->pgroup_pair_begin[
                        static_cast<size_t>(pgroup_cursor) + 1] -
                        context->pgroup_pair_begin[
                            static_cast<size_t>(pgroup_cursor)];
                    if (pgroup_pairs <= 0 ||
                            pgroup_pairs > context->pgroup_max_pairs) {
                        invalid_state("native pair-group width is invalid");
                    }
                }
                for (int64_t cp = 0; cp < build->ao_pair_types; ++cp) {
                    if (pb_seg_of[static_cast<size_t>(cp)] != seg) continue;
                    const int64_t block_used =
                        pb_block_slots[static_cast<size_t>(cp)];
                    if (!block_used) continue;
                    const int64_t base =
                        pb_slot_base[static_cast<size_t>(cp)];
                    const int32_t scale =
                        pb_scale_of[static_cast<size_t>(cp)];
                    const double* stage_block =
                        pb_stage + base * shape.naux;
                    const int* rank_block = pb_slot_rank_device +
                        pb_seg_start[static_cast<size_t>(seg)] + base;
                    double* cprov_row =
                        pb_cprov + static_cast<int64_t>(scale) * shape.naux;
                    const int blkmax_status = int8dfk_sm100_pb_blkmax(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        stage_block, rank_block, buffers.solve_pair_index,
                        context->symscale_w, cprov_row, shape.naux, shape.nao,
                        block_used);
                    cuda_check(static_cast<cudaError_t>(blkmax_status),
                               "sm100 pair-block block scale");
                    const int quantize_status = int8dfk_sm100_pb_quantize(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        stage_block, rank_block, buffers.solve_pair_index,
                        context->symscale_w, cprov_row, buffers.digits,
                        shape.naux, shape.nao, block_used,
                        static_cast<int64_t>(
                            shape.digit_row_stride *
                            (pgroup_active
                                 ? static_cast<uint64_t>(pgroup_pairs)
                                 : shape.solve_pair_count)),
                        pgroup_active
                            ? context->pgroup_pair_begin[
                                  static_cast<size_t>(pgroup_cursor)]
                            : 0);
                    cuda_check(static_cast<cudaError_t>(quantize_status),
                               "sm100 pair-block quantise");
                    ++block_launches;
                }
                if (loop_phase_split) {
                    cuda_check(cudaEventRecord(events[3], context->compute_stream),
                               "cudaEventRecord(flush quantise end)");
                    pb_flush_events.push_back(events);
                }
                gint_launches += 1 + 3 * block_launches;
            };


            int aux_identity_groups = 0;
            while (aux_identity_groups < build->aux_types &&
                   aux_group_angular[static_cast<size_t>(aux_identity_groups)] <= 1) {
                ++aux_identity_groups;
            }
            const int64_t aux_identity_rows =
                aux_offsets_storage[static_cast<size_t>(aux_identity_groups)];
            if (aux_identity_rows !=
                    aux_sph_offsets_storage[static_cast<size_t>(aux_identity_groups)]) {
                invalid_state("native aux identity prefix is not layout-identical");
            }
            // `split_group_offsets` may cut one (angular momentum, primitive
            // count) run into several adjacent auxiliary groups to cap the
            // transform tile.  libgint's contraction descriptor is identical
            // across those cuts and its pair/primitive arrays are contiguous,
            // so issue one fill over the whole run.  This removes redundant
            // host dispatches and kernel launches without changing the
            // Cartesian output layout (the run occupies one contiguous row
            // interval).  Runs with different angular momentum or primitive
            // count remain separate because they need distinct EnvVars.
            struct GintAuxRun {
                int first = 0;
                int last = 0;  // exclusive
            };
            std::vector<GintAuxRun> aux_fill_runs;
            aux_fill_runs.reserve(static_cast<size_t>(build->aux_types));
            for (int first = 0; first < build->aux_types;) {
                const int first_shell = aux_group_shell_offsets[first];
                const int angular = aux_group_angular[static_cast<size_t>(first)];
                const int nprim = total_bas[first_shell * kBasSlots + kNprimOf];
                int last = first + 1;
                while (last < build->aux_types &&
                       aux_group_angular[static_cast<size_t>(last)] == angular &&
                       total_bas[aux_group_shell_offsets[last] * kBasSlots +
                                kNprimOf] == nprim) {
                    ++last;
                }
                aux_fill_runs.push_back({first, last});
                first = last;
            }
            const int requested_issue_threads =
                config_integer(context, "INT8_GINT_ISSUE_THREADS");
            if (requested_issue_threads < 1 || requested_issue_threads > 32) {
                invalid("INT8_GINT_ISSUE_THREADS must be in [1,32]");
            }
            const int issue_threads = std::max(
                1, std::min(requested_issue_threads,
                            static_cast<int>(build->aux_types)));
            const auto batch_probe = context->config_find("INT8_GINT_BATCH");
            const bool gint_batch_enabled =
                batch_probe != context->config.end() &&
                batch_probe->second.value == "1";
            // The batch ABI enqueues one ordered descriptor list on the
            // compute stream.  Combining it with multiple host issuers would
            // either race that list or quietly serialize one of the requested
            // knobs.  Reject the combination until a receipt-bearing parallel
            // batch implementation exists.
            if (gint_batch_enabled && requested_issue_threads > 1) {
                invalid("INT8_GINT_BATCH=1 is incompatible with "
                        "INT8_GINT_ISSUE_THREADS>1");
            }
            int8dfk::HostIssuePool gint_issue_pool(issue_threads,
                                                   context->device);
            context->gint_issue_threads = issue_threads;
            std::vector<int> fill_status(static_cast<size_t>(build->aux_types),
                                         0);
            // Reuse the batch descriptor storage across AO-pair blocks.  The
            // run topology is molecule-wide; allocating four vectors inside
            // every block made the new ABI pay an avoidable allocator cost in
            // the very host section it is meant to shorten.
            std::vector<double*> batch_outputs;
            std::vector<int> batch_k_offsets;
            std::vector<int> batch_kl_counts;
            std::vector<int> batch_cp_kl_ids;
            batch_outputs.reserve(aux_fill_runs.size());
            batch_k_offsets.reserve(aux_fill_runs.size());
            batch_kl_counts.reserve(aux_fill_runs.size());
            batch_cp_kl_ids.reserve(aux_fill_runs.size());
            for (int cp = 0; cp < build->ao_pair_types; ++cp) {
                std::array<cudaEvent_t, 5> loop_events{};
                if (loop_phase_split) {
                    for (auto& event : loop_events) {
                        cuda_check(cudaEventCreate(&event),
                                   "cudaEventCreate(int3c2e loop phase)");
                    }
                    cuda_check(cudaEventRecord(loop_events[0],
                                               context->compute_stream),
                               "cudaEventRecord(int3c2e block begin)");
                }
                const int ni_cart = i_sizes[cp];
                const int nj_cart = j_sizes[cp];
                const int ni_sph = i_sph_sizes[cp];
                const int nj_sph = j_sph_sizes[cp];
                const int cart_pair = static_cast<int>(checked_mul(
                    static_cast<uint64_t>(ni_cart),
                    static_cast<uint64_t>(nj_cart),
                    "libgint Cartesian AO-pair block"));
                const bool diagonal = i_offsets[cp] == j_offsets[cp];
                if (diagonal && (ni_cart != nj_cart || ni_sph != nj_sph ||
                                 i_sph_offsets[cp] != j_sph_offsets[cp])) {
                    invalid("gint_build diagonal AO-pair block dimensions do not match");
                }


                if (aux_identity_rows) {
                    cuda_check(cudaMemsetAsync(
                        aux_sorted, 0,
                        checked_mul(
                            checked_mul(static_cast<uint64_t>(aux_identity_rows),
                                        static_cast<uint64_t>(cart_pair),
                                        "libgint identity aux elements"),
                            sizeof(double), "libgint identity aux bytes"),
                        context->compute_stream),
                        "cudaMemsetAsync(libgint identity auxiliary block)");
                }
                if (naux_cart > aux_identity_rows) {
                    cuda_check(cudaMemsetAsync(
                        cart_raw + aux_identity_rows * cart_pair, 0,
                        checked_mul(
                            checked_mul(static_cast<uint64_t>(
                                            naux_cart - aux_identity_rows),
                                        static_cast<uint64_t>(cart_pair),
                                        "libgint Cartesian block elements"),
                            sizeof(double), "libgint Cartesian block bytes"),
                        context->compute_stream),
                        "cudaMemsetAsync(libgint Cartesian block)");
                }
                if (loop_phase_split) {
                    cuda_check(cudaEventRecord(loop_events[1],
                                               context->compute_stream),
                               "cudaEventRecord(int3c2e memset end)");
                }
                const auto fill_begin = std::chrono::steady_clock::now();
                // The production default is one issuer.  Avoid routing every
                // auxiliary function through HostIssuePool/std::function in
                // that case: the launches still serialize on compute_stream,
                // so a worker pool only adds host-side dispatch overhead.
                auto issue_aux_run = [&](int run_index) {
                    const GintAuxRun& run = aux_fill_runs[
                        static_cast<size_t>(run_index)];
                    const int aux_type = run.first;
                    // libgint's ABI does not mark descriptor pointers const.
                    // Give every host issuer private arrays even though the
                    // current implementation only reads them; this keeps the
                    // parallel path race-free across future libgint versions.
                    int strides[4] = {1, ni_cart, cart_pair, 1};
                    int bins_ij[2] = {
                        0, pair_locs[cp + 1] - pair_locs[cp]};
                    const int type = static_cast<int>(build->ao_pair_types) + aux_type;
                    const int last_type = static_cast<int>(build->ao_pair_types) +
                        run.last;
                    int bins_kl[2] = {0, pair_locs[last_type] - pair_locs[type]};
                    const int k0 = aux_offsets[aux_type];
                    int offsets[4] = {
                        i_offsets[cp], j_offsets[cp], ncart + 1 + k0, ncart};


                    double* output = (aux_type < aux_identity_groups
                                          ? aux_sorted : cart_raw) +
                        static_cast<uint64_t>(k0) * cart_pair;
                    fill_status[static_cast<size_t>(aux_type)] = context->gint_fill(
                        context->compute_stream, basis_cache, output, norb_cart,
                        strides, offsets, bins_ij, bins_kl, 1, cp, type, 0.0);
                    for (int group = run.first + 1; group < run.last; ++group) {
                        fill_status[static_cast<size_t>(group)] =
                            fill_status[static_cast<size_t>(aux_type)];
                    }
                };
                bool used_batch_fill = false;
                if (gint_batch_enabled && issue_threads == 1 &&
                        context->gint_fill_batch != nullptr &&
                        aux_fill_runs.size() > 1) {
                    // Keep the descriptor arrays local: the batch ABI consumes
                    // them synchronously while it enqueues all kernels on the
                    // same compute stream.  The kernels still run in the exact
                    // run order used by the fallback path.
                    batch_outputs.clear();
                    batch_k_offsets.clear();
                    batch_kl_counts.clear();
                    batch_cp_kl_ids.clear();
                    const int bins_ij[2] = {
                        0, pair_locs[cp + 1] - pair_locs[cp]};
                    const int ao_ij_offsets[2] = {i_offsets[cp], j_offsets[cp]};
                    const int strides[4] = {1, ni_cart, cart_pair, 1};
                    for (const GintAuxRun& run : aux_fill_runs) {
                        const int aux_type = run.first;
                        const int type = static_cast<int>(build->ao_pair_types) +
                            aux_type;
                        const int last_type = static_cast<int>(build->ao_pair_types) +
                            run.last;
                        const int k0 = aux_offsets[aux_type];
                        double* output = (aux_type < aux_identity_groups
                                              ? aux_sorted : cart_raw) +
                            static_cast<uint64_t>(k0) * cart_pair;
                        batch_outputs.push_back(output);
                        batch_k_offsets.push_back(k0);
                        batch_kl_counts.push_back(pair_locs[last_type] -
                                                   pair_locs[type]);
                        batch_cp_kl_ids.push_back(type);
                    }
                    const int batch_status = context->gint_fill_batch(
                        context->compute_stream, basis_cache, batch_outputs.data(),
                        batch_k_offsets.data(), batch_kl_counts.data(),
                        batch_cp_kl_ids.data(),
                        static_cast<int>(aux_fill_runs.size()), norb_cart, strides,
                        ao_ij_offsets, ncart, bins_ij, cp, 0.0);
                    for (size_t run_index = 0; run_index < aux_fill_runs.size();
                         ++run_index) {
                        const GintAuxRun& run = aux_fill_runs[run_index];
                        for (int group = run.first; group < run.last; ++group) {
                            fill_status[static_cast<size_t>(group)] = batch_status;
                        }
                    }
                    used_batch_fill = true;
                    ++gint_batch_calls;
                }
                if (!used_batch_fill) {
                    if (issue_threads == 1) {
                        for (size_t run = 0; run < aux_fill_runs.size(); ++run) {
                            issue_aux_run(static_cast<int>(run));
                        }
                    } else {
                        gint_issue_pool.run(static_cast<int>(aux_fill_runs.size()),
                                            issue_aux_run);
                    }
                }
                // run() is the initialization/completion barrier: worker
                // cudaSetDevice attaches concurrently with the caller's first
                // launch preparation, but a failed worker executes no task.
                cuda_check(gint_issue_pool.initialization_status(),
                           "cudaSetDevice(libgint host issue worker)");
                for (int aux_type = 0; aux_type < build->aux_types; ++aux_type) {
                    const int status = fill_status[static_cast<size_t>(aux_type)];
                    if (status != 0) {
                        std::ostringstream out;
                        out << "GINTfill_int3c2e failed for pair type " << cp
                            << ", auxiliary type " << aux_type
                            << " with status " << status;
                        throw StatusError(status == 2 ? INT8DFK_STATUS_UNSUPPORTED :
                                          INT8DFK_STATUS_CUDA_ERROR, out.str());
                    }
                }
                gint_launches += static_cast<uint64_t>(aux_fill_runs.size());
                gint_fill_calls += static_cast<uint64_t>(aux_fill_runs.size());
                if (diagonal) {


                    const int shell_size =
                        (i_angular[cp] + 1) * (i_angular[cp] + 2) / 2;
                    if (aux_identity_rows) {
                        const int sym_status =
                            int8dfk_sm100_symmetrize_int3c_upper(
                                reinterpret_cast<uint64_t>(
                                    context->compute_stream),
                                aux_sorted, aux_identity_rows, ni_cart,
                                shell_size);
                        cuda_check(static_cast<cudaError_t>(sym_status),
                                   "sm100 symmetrize libgint identity aux block");
                        ++gint_launches;
                    }
                    if (build->naux_cart > aux_identity_rows) {
                        const int sym_status =
                            int8dfk_sm100_symmetrize_int3c_upper(
                                reinterpret_cast<uint64_t>(
                                    context->compute_stream),
                                cart_raw + aux_identity_rows * cart_pair,
                                build->naux_cart - aux_identity_rows, ni_cart,
                                shell_size);
                        cuda_check(static_cast<cudaError_t>(sym_status),
                                   "sm100 symmetrize libgint Cartesian block");
                        ++gint_launches;
                    }
                }
                context->setup_host_ms[6] +=
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - fill_begin).count();
                if (loop_phase_split) {
                    cuda_check(cudaEventRecord(loop_events[2],
                                               context->compute_stream),
                               "cudaEventRecord(int3c2e fill end)");
                }
                // Auxiliary axis with legacy's kernel, group by group into
                // sorted order, then the permutation `aux_transform` used to
                // carry implicitly.  Splitting the two is what makes a
                // shell-local transcription possible at all.
                for (int64_t g = 0; g < build->aux_types; ++g) {
                    const int lk = aux_group_angular[static_cast<size_t>(g)];
                    const int shells_k = aux_group_shells[static_cast<size_t>(g)];
                    const double* in = cart_raw +
                        static_cast<int64_t>(
                            aux_offsets_storage[static_cast<size_t>(g)]) *
                        cart_pair;
                    double* out = aux_sorted +
                        static_cast<int64_t>(
                            aux_sph_offsets_storage[static_cast<size_t>(g)]) *
                        cart_pair;
                    if (lk <= 1) {

                        (void)in;
                        (void)out;
                        continue;
                    }
                    {
                        const int aux_status = int8dfk_sm100_cart2sph(
                            reinterpret_cast<uint64_t>(context->compute_stream),
                            in, out, static_cast<int>(cart_pair),
                            static_cast<int64_t>(shells_k) *
                                static_cast<int64_t>(cart_pair), lk);
                        cuda_check(static_cast<cudaError_t>(aux_status),
                                   "sm100 libgint auxiliary cart2sph");
                    }
                    ++gint_launches;
                }
                // Keep VHFOpt's sorted auxiliary order through POTRF/TRSM and
                // quantisation.  Legacy does not permute this axis back: once
                // the metric is eliminated it is an internal reduction index,
                // and its order defines both the Cholesky and INT8 coordinate
                // systems.  Native previously restored original PySCF order
                // here, which was numerically valid in FP64 but a different
                // pipeline after quantisation.

                const int li = i_angular[cp];
                const int lj = j_angular[cp];
                const int ncart_i = (li + 1) * (li + 2) / 2;
                const int ncart_j = (lj + 1) * (lj + 2) / 2;
                const int shells_i = ni_cart / ncart_i;
                const int shells_j = nj_cart / ncart_j;

                if ((context->debug_capture_flags & 4u) &&
                        cp + 1 == build->ao_pair_types) {
                    context->debug_last_ao_cart_bytes = checked_mul(
                        checked_mul(static_cast<uint64_t>(build->naux),
                                    static_cast<uint64_t>(cart_pair),
                                    "debug last AO Cartesian elements"),
                        sizeof(double), "debug last AO Cartesian bytes");
                    cuda_check(cudaMalloc(
                                   reinterpret_cast<void**>(
                                       &context->debug_last_ao_cart),
                                   context->debug_last_ao_cart_bytes),
                               "cudaMalloc(debug last AO Cartesian)");
                    cuda_check(cudaMemcpyAsync(
                                   context->debug_last_ao_cart, aux_sorted,
                                   context->debug_last_ao_cart_bytes,
                                   cudaMemcpyDeviceToDevice,
                                   context->compute_stream),
                               "cudaMemcpyAsync(debug last AO Cartesian)");
                }

                // j axis: [naux, nj_cart, ni_cart] -> [naux, nj_sph, ni_cart],
                // the transformed axis in the middle with stride `ni_cart`.
                //


                const double* ao_after_j = aux_sorted;
                if (lj > 1) {
                    const int j_status = int8dfk_sm100_cart2sph(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        aux_sorted, cart_raw, ni_cart,
                        static_cast<int64_t>(build->naux) * shells_j * ni_cart, lj);
                    cuda_check(static_cast<cudaError_t>(j_status),
                               "sm100 libgint AO j cart2sph");
                    ao_after_j = cart_raw;
                    ++gint_launches;
                }

                if ((context->debug_capture_flags & 4u) &&
                        cp + 1 == build->ao_pair_types) {
                    context->debug_last_ao_j_bytes = checked_mul(
                        checked_mul(static_cast<uint64_t>(build->naux),
                                    checked_mul(
                                        static_cast<uint64_t>(nj_sph),
                                        static_cast<uint64_t>(ni_cart),
                                        "debug last AO-j plane elements"),
                                    "debug last AO-j elements"),
                        sizeof(double), "debug last AO-j bytes");
                    cuda_check(cudaMalloc(
                                   reinterpret_cast<void**>(
                                       &context->debug_last_ao_j),
                                   context->debug_last_ao_j_bytes),
                               "cudaMalloc(debug last AO-j)");
                    cuda_check(cudaMemcpyAsync(
                                   context->debug_last_ao_j, ao_after_j,
                                   context->debug_last_ao_j_bytes,
                                   cudaMemcpyDeviceToDevice,
                                   context->compute_stream),
                               "cudaMemcpyAsync(debug last AO-j)");
                }

                // i axis: contiguous, so the transformed axis is the middle one


                const double* ao_after_i = ao_after_j;
                if (li > 1) {
                    // The j transform, when present, wrote cart_raw; write the
                    // i result back to aux_sorted.  With an identity j axis the
                    // source is aux_sorted, so cart_raw is the alternate.
                    double* ao_i_output = ao_after_j == aux_sorted
                        ? cart_raw : aux_sorted;
                    const int i_status = int8dfk_sm100_cart2sph(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        ao_after_j, ao_i_output, 1,
                        static_cast<int64_t>(build->naux) * nj_sph * shells_i, li);
                    cuda_check(static_cast<cudaError_t>(i_status),
                               "sm100 libgint AO i cart2sph");
                    ao_after_i = ao_i_output;
                    ++gint_launches;
                }

                if (loop_phase_split) {
                    cuda_check(cudaEventRecord(loop_events[3],
                                               context->compute_stream),
                               "cudaEventRecord(int3c2e c2s end)");
                }
                const int scatter_status = pairblock
                    ? int8dfk_sm100_pb_scatter_stage(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        ao_after_i, pb_stage,
                        pb_block_map_device +
                            pb_map_offset[static_cast<size_t>(cp)],
                        build->naux, pb_slot_base[static_cast<size_t>(cp)],
                        static_cast<int64_t>(ni_sph) * nj_sph)
                    : shape.triangle_solve
                    ? int8dfk_sm100_scatter_int3c_block_triangle(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        ao_after_i, buffers.owned, ao_order_device,
                        buffers.solve_pair_rank, build->naux, build->nao,
                        static_cast<int64_t>(shape.solve_pair_count),
                        i_sph_offsets[cp], j_sph_offsets[cp], ni_sph, nj_sph,
                        diagonal ? 0 : 1)
                    : int8dfk_sm100_scatter_int3c_block(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        ao_after_i, buffers.owned, ao_order_device,
                        build->naux, build->nao,
                        i_sph_offsets[cp], j_sph_offsets[cp],
                        ni_sph, nj_sph, diagonal ? 0 : 1);
                cuda_check(static_cast<cudaError_t>(scatter_status),
                           "sm100 scatter libgint AO block");
                ++gint_launches;
                if (loop_phase_split) {
                    cuda_check(cudaEventRecord(loop_events[4],
                                               context->compute_stream),
                               "cudaEventRecord(int3c2e scatter end)");
                }
                if (loop_phase_split) {
                    pb_loop_events.push_back(loop_events);
                }
                // Segment boundary: solve and quantise what the stage holds,
                // then the next block reuses it (in-order stream).
                if (pairblock &&
                        pb_flush_after[static_cast<size_t>(cp)]) {
                    const auto flush_begin = std::chrono::steady_clock::now();
                    pb_flush(pb_seg_of[static_cast<size_t>(cp)]);
                    context->setup_host_ms[7] +=
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - flush_begin)
                            .count();


                    if (pgroup_active &&
                            pgroup_cursor < context->pgroup_count &&
                            static_cast<int64_t>(
                                pb_seg_of[static_cast<size_t>(cp)]) + 1 ==
                                pgroup_seg_end[
                                    static_cast<size_t>(pgroup_cursor)]) {
                        const int64_t begin = context->pgroup_pair_begin[
                            static_cast<size_t>(pgroup_cursor)];
                        const int64_t group_pairs =
                            context->pgroup_pair_begin[
                                static_cast<size_t>(pgroup_cursor) + 1] - begin;
                        if (!pgroup_tail_fusion ||
                                pgroup_cursor + 1 < context->pgroup_count) {
                            pgroup_flush_pieces(
                                context, shape, buffers.digits, pgroup_cursor,
                                group_pairs, pgroup_span, pgroup_resident,
                                pgroup_piece_raw, pgroup_piece_raw_bytes,
                                pgroup_workspace, pgroup_workspace_bytes,
                                pgroup_piece_encoded, pgroup_piece_capacity,
                                pgroup_pin_mode, pgroup_thp_enabled,
                                pgroup_pop_threads);
                        }
                        ++pgroup_cursor;
                    }
                }
            }


            for (auto& events : pb_loop_events) {
                float elapsed = 0.0f;
                for (int stage = 0; stage < 4; ++stage) {
                    if (cudaEventElapsedTime(&elapsed, events[stage],
                                             events[stage + 1]) == cudaSuccess) {
                        context->setup_phase_ms[4 + stage] += elapsed;
                    }
                }
                for (auto& event : events) {
                    (void)cudaEventDestroy(event);
                }
            }
            pb_loop_events.clear();

            uint64_t block_temporary = checked_add(
                cart_bytes, aux_cart_bytes,
                "libgint block setup temporary bytes");
            block_temporary = checked_add(
                block_temporary, ao_order_bytes,
                "libgint block setup temporary bytes");
            uint64_t integral_phase_temporary = checked_add(
                block_temporary,
                pairblock ? pb_stage_bytes
                          : shape.keep_dense_j_layout ? 0 : shape.packed_bytes,
                "libgint integral setup temporary high water");
            if (pairblock) {
                // The factored metric supplies every interleaved TRSM and stays
                // live until the last flush.
                integral_phase_temporary = checked_add(
                    integral_phase_temporary, metric_native_bytes,
                    "libgint integral setup temporary high water");
            }
            integral_temporary_high_water = std::max(
                integral_temporary_high_water, integral_phase_temporary);

            if (pgroup_active) {
                if (pgroup_cursor != context->pgroup_count) {
                    invalid_state("native pair-group plan did not consume "
                                  "every flush segment");
                }

                cuda_check(cudaFreeAsync(pgroup_piece_encoded,
                                         context->compute_stream),
                           "cudaFreeAsync(pair-group encoded)");
                cuda_check(cudaFreeAsync(pgroup_workspace,
                                         context->compute_stream),
                           "cudaFreeAsync(pair-group workspace)");
                cuda_check(cudaFreeAsync(pgroup_piece_raw,
                                         context->compute_stream),
                           "cudaFreeAsync(pair-group gather)");
                pgroup_piece_encoded = nullptr;
                pgroup_workspace = nullptr;
                pgroup_piece_raw = nullptr;
                if (!pgroup_tail_fusion) {
                    cuda_check(cudaFreeAsync(buffers.digits,
                                             context->compute_stream),
                               "cudaFreeAsync(pair-group digit buffer)");
                    buffers.digits = nullptr;
                }
                cuda_check(cudaStreamSynchronize(context->compute_stream),
                           "cudaStreamSynchronize(pair-group scratch release)");
                context->trim_setup_pool("cudaMemPoolTrimTo(pair-group scratch)");
            }
            release(cart_raw, "cudaFreeAsync(libgint Cartesian block)");
            release(aux_sorted, "cudaFreeAsync(libgint auxiliary sorted block)");
            release_order("cudaFreeAsync(libgint AO order)");

            if (pairblock) {
                // `onepass_finalize` + `renorm_pb`: global per-l scale, digit
                // renormalisation (int8 -> int8, ratio <= 1 so no clipping),
                // and the replicated `scales[p, mu] = c_l[p]` the consumers
                // index.
                cudaEvent_t finalize_phase[2] = {};
                for (auto& event : finalize_phase) {
                    cuda_check(cudaEventCreate(&event),
                               "cudaEventCreate(pair-block finalize)");
                }
                cuda_check(cudaEventRecord(finalize_phase[0],
                                           context->compute_stream),
                           "cudaEventRecord(pair-block finalize begin)");
                if (pb_nscale) {
                    if (context->debug_capture_flags & 2u) {
                        context->debug_provisional_digit_bytes =
                            shape.digit_bytes;
                        cuda_check(cudaMalloc(
                                       reinterpret_cast<void**>(
                                           &context->debug_provisional_digits),
                                       context->debug_provisional_digit_bytes),
                                   "cudaMalloc(debug provisional digits)");
                        cuda_check(cudaMemcpyAsync(
                                       context->debug_provisional_digits,
                                       buffers.digits,
                                       context->debug_provisional_digit_bytes,
                                       cudaMemcpyDeviceToDevice,
                                       context->compute_stream),
                                   "cudaMemcpyAsync(debug provisional digits)");
                    }


                    const int finalize_status = pgroup_active
                        ? int8dfk_sm100_pb_finalize_scales(
                            reinterpret_cast<uint64_t>(context->compute_stream),
                            pb_cprov, pb_cl, buffers.scales, pb_nscale,
                            shape.naux, shape.nao)
                        : int8dfk_sm100_pb_finalize(
                            reinterpret_cast<uint64_t>(context->compute_stream),
                            buffers.digits, pb_blkid_device, pb_cprov, pb_cl,
                            buffers.scales, pb_nscale, shape.naux, shape.nao,
                            static_cast<int64_t>(shape.solve_pair_count),
                            static_cast<int64_t>(shape.digit_row_stride *
                                                 shape.solve_pair_count),
                            kResidentDigitCount);
                    cuda_check(static_cast<cudaError_t>(finalize_status),
                               "sm100 pair-block finalize");
                    gint_launches += pgroup_active ? 2 : 3;
                    if (context->debug_capture_flags & 2u) {
                        context->debug_cprov_bytes = checked_mul(
                            checked_mul(static_cast<uint64_t>(pb_nscale),
                                        static_cast<uint64_t>(shape.naux),
                                        "debug cprov elements"),
                            sizeof(double), "debug cprov bytes");
                        cuda_check(cudaMalloc(
                                       reinterpret_cast<void**>(
                                           &context->debug_cprov),
                                       context->debug_cprov_bytes),
                                   "cudaMalloc(debug cprov)");
                        cuda_check(cudaMemcpyAsync(
                                       context->debug_cprov, pb_cprov,
                                       context->debug_cprov_bytes,
                                       cudaMemcpyDeviceToDevice,
                                       context->compute_stream),
                                   "cudaMemcpyAsync(debug cprov)");
                    }
                }
                cuda_check(cudaEventRecord(finalize_phase[1],
                                           context->compute_stream),
                           "cudaEventRecord(pair-block finalize end)");
                context->setup_host_ms[4] +=
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - blocks_begin)
                        .count();
                cuda_check(cudaEventRecord(integral_end,
                                           context->compute_stream),
                           "cudaEventRecord(int3c2e end)");
                cuda_check(cudaEventSynchronize(integral_end),
                           "cudaEventSynchronize(int3c2e end)");
                {
                    // The loop bracket now contains the interleaved solves
                    // and quantisations; keep the probe's phase split honest
                    // by moving their event time out of the integral bucket.
                    float loop_ms = 0.0f;
                    (void)cudaEventElapsedTime(&loop_ms, integral_begin,
                                               integral_end);
                    float trsm_ms = 0.0f;
                    float quantise_ms = 0.0f;
                    float elapsed = 0.0f;
                    float flush_span_ms = 0.0f;
                    for (auto& events : pb_flush_events) {
                        if (cudaEventElapsedTime(&elapsed, events[0],
                                                 events[3]) == cudaSuccess) {
                            flush_span_ms += elapsed;
                        }
                        if (cudaEventElapsedTime(&elapsed, events[0],
                                                 events[1]) == cudaSuccess) {
                            trsm_ms += elapsed;
                        }
                        if (cudaEventElapsedTime(&elapsed, events[2],
                                                 events[3]) == cudaSuccess) {
                            quantise_ms += elapsed;
                        }
                        for (auto& event : events) {
                            (void)cudaEventDestroy(event);
                        }
                    }
                    pb_flush_events.clear();
                    float finalize_ms = 0.0f;
                    (void)cudaEventElapsedTime(&finalize_ms, finalize_phase[0],
                                               finalize_phase[1]);
                    for (auto& event : finalize_phase) {
                        (void)cudaEventDestroy(event);
                    }
                    context->setup_phase_ms[0] +=
                        loop_ms - trsm_ms - quantise_ms - finalize_ms;
                    context->setup_phase_ms[2] += trsm_ms;
                    context->setup_phase_ms[3] += quantise_ms + finalize_ms;
                    context->setup_phase_ms[8] +=
                        flush_span_ms - trsm_ms - quantise_ms;
                    (void)cudaEventDestroy(integral_begin);
                    (void)cudaEventDestroy(integral_end);
                }
                // `rowmaxP` decoded from the finalised digit planes (see
                // `pb_rowmax_from_digits_kernel` for why not a flush-time
                // accumulator), then the TRIDIR maps and the build probe --
                // none of which read the fp64 tensor.
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&pb_rowmax),
                               static_cast<uint64_t>(shape.nao) *
                                   sizeof(double),
                               context->memory_pool, context->compute_stream),
                           "cudaMallocFromPoolAsync(pair-block rowmax)");
                if (buffers.solve_pair_rank) {
                    // The compaction ran, so the screen CSR that produced it
                    // is present and names each mu's surviving partners.
                    const auto& screen = context->pending_screen;
                    const uint64_t rows_bytes = checked_mul(
                        static_cast<uint64_t>(screen.row_offsets.size()),
                        sizeof(int32_t), "pair-block screen row bytes");
                    const uint64_t columns_bytes = checked_mul(
                        static_cast<uint64_t>(screen.columns.size()),
                        sizeof(int32_t), "pair-block screen column bytes");
                    cuda_check(cudaMallocFromPoolAsync(
                                   reinterpret_cast<void**>(
                                       &pb_screen_rows_device),
                                   rows_bytes, context->memory_pool,
                                   context->compute_stream),
                               "cudaMallocFromPoolAsync(pair-block screen rows)");
                    cuda_check(cudaMallocFromPoolAsync(
                                   reinterpret_cast<void**>(
                                       &pb_screen_columns_device),
                                   columns_bytes, context->memory_pool,
                                   context->compute_stream),
                               "cudaMallocFromPoolAsync(pair-block screen columns)");
                    cuda_check(cudaMemcpyAsync(
                                   pb_screen_rows_device,
                                   pb_screen_rows_host, rows_bytes,
                                   cudaMemcpyHostToDevice,
                                   context->compute_stream),
                               "cudaMemcpyAsync(pair-block screen rows)");
                    cuda_check(cudaMemcpyAsync(
                                   pb_screen_columns_device,
                                   pb_screen_columns_host, columns_bytes,
                                   cudaMemcpyHostToDevice,
                                   context->compute_stream),
                               "cudaMemcpyAsync(pair-block screen columns)");
                }
                uint64_t pgroup_assembly_high_water = 0;
                if (pgroup_active) {


                    // Arm before entering: assembly publishes incrementally,
                    // and even its post-publication release/synchronize
                    // epilogue can throw before the call returns.
                    lblock_storage_uncommitted = true;
                    build_lblock_storage_from_pgroups(
                        context, shape, pb_blkid_device, pb_cprov, pb_cl,
                        pgroup_span, pgroup_resident, pb_screen_rows_device,
                        pb_screen_columns_device, buffers.solve_pair_rank,
                        pb_rowmax, &pgroup_assembly_high_water,
                        pgroup_tail_fusion ? buffers.digits : nullptr,
                        context->pgroup_count - 1);
                    gint_launches += 2 * context->lblock_count;
                    if (pgroup_tail_fusion && buffers.digits) {
                        cuda_check(cudaFreeAsync(buffers.digits,
                                                 context->compute_stream),
                                   "cudaFreeAsync(pair-group digit tail)");
                        buffers.digits = nullptr;
                        cuda_check(cudaStreamSynchronize(
                                       context->compute_stream),
                                   "cudaStreamSynchronize(pair-group tail)");
                        context->trim_setup_pool("cudaMemPoolTrimTo(pair-group tail)");
                    }
                } else {
                    const int rowmax_status = int8dfk_sm100_pb_rowmax_from_digits(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        buffers.digits, pb_cl, pb_screen_rows_device,
                        pb_screen_columns_device, buffers.solve_pair_rank,
                        pb_rowmax, shape.naux, shape.nao,
                        static_cast<int64_t>(shape.digit_row_stride *
                                             shape.solve_pair_count),
                        0, 0, 0, 0);
                    cuda_check(static_cast<cudaError_t>(rowmax_status),
                               "sm100 pair-block rowmax");
                    ++gint_launches;
                }
                prepare_dense_g1_a(
                    context, shape, buffers, pb_rowmax,
                    pb_screen_rows_device, pb_screen_columns_device);
                allocate_direct_scale_layout(context, shape, buffers);
                if (buffers.direct_scales) {
                    const int transpose_status =
                        int8dfk_sm100_transpose_digit_scales(
                            reinterpret_cast<uint64_t>(
                                context->compute_stream),
                            buffers.scales, buffers.direct_scales, shape.naux,
                            shape.nao, buffers.g1_l_block);
                    cuda_check(static_cast<cudaError_t>(transpose_status),
                               "sm100 transpose direct digit scales");
                    ++gint_launches;
                }
                if (context->storage_ablation_enabled) {
                    if (context->storage_ablation_expected_rank !=
                            static_cast<int64_t>(shape.solve_pair_count) ||
                            context->storage_ablation_tile_begin !=
                                static_cast<int64_t>(shape.solve_pair_count) ||
                            context->storage_ablation_tile_filled != 0) {
                        invalid_state(
                            "storage ablation did not consume every screened FP64 pair");
                    }
                    release_storage_ablation_device(context);
                }
                release_int(pb_screen_columns_device,
                            "cudaFreeAsync(pair-block screen columns)");
                release_int(pb_screen_rows_device,
                            "cudaFreeAsync(pair-block screen rows)");
                release(pb_rowmax, "cudaFreeAsync(pair-block rowmax)");
                release(pb_stage, "cudaFreeAsync(pair-block stage)");
                release(pb_cprov,
                        "cudaFreeAsync(pair-block provisional scales)");
                release(pb_cl, "cudaFreeAsync(pair-block global scale)");
                release_int(pb_block_map_device,
                            "cudaFreeAsync(pair-block map)");
                release_int(pb_slot_rank_device,
                            "cudaFreeAsync(pair-block slot ranks)");
                release_int(pb_blkid_device,
                            "cudaFreeAsync(pair-block segment ids)");
                release(metric_native, "cudaFreeAsync(libgint native metric)");
                if (i8_a) { cuda_check(cudaFreeAsync(i8_a, context->compute_stream), "cudaFreeAsync(int8 metric A planes)"); i8_a = nullptr; }
                if (i8_b) { cuda_check(cudaFreeAsync(i8_b, context->compute_stream), "cudaFreeAsync(int8 metric B planes)"); i8_b = nullptr; }
                if (i8_g) { cuda_check(cudaFreeAsync(i8_g, context->compute_stream), "cudaFreeAsync(int8 metric G plane)"); i8_g = nullptr; }
                release(i8_sa, "cudaFreeAsync(int8 metric A scales)");
                release(i8_sb, "cudaFreeAsync(int8 metric B scales)");
                cuda_check(cudaStreamSynchronize(context->compute_stream),
                           "cudaStreamSynchronize(pair-block build)");
                void* const screen_host_storage = pb_screen_host_storage;
                pb_screen_host_storage = nullptr;
                pb_screen_columns_host = nullptr;
                pb_screen_rows_host = nullptr;
                cuda_check(pinned_host_free(screen_host_storage),
                           "pinned_host_free(pair-block screen CSR)");
                context->trim_setup_pool("cudaMemPoolTrimTo(libgint setup)");
                if (basis_cache) context->gint_delete(&basis_cache);
                const uint64_t pairblock_temporary = checked_add(
                    metric_native_bytes, pb_stage_bytes,
                    "pair-block temporary bytes");
                std::string raw_input_layout = "native-libgint-pair-blocks";
                commit_dense_build(context, shape, molecule, &buffers,
                                   DENSE_SOURCE_NATIVE, true,
                                   std::max(pgroup_assembly_high_water,
                                            std::max(pairblock_temporary,
                                                     integral_temporary_high_water)),
                                   std::move(raw_input_layout));
                lblock_storage_uncommitted = false;
            } else {
            run_native_metric_phase();

            // The generic raw factorizer below uses its established LOWER
            // contract.  Preserve that non-pairblock path while the production
            // pair-block path above follows legacy's exact UPPER POTRF graph.
            const int metric_symmetry_status =
                int8dfk_sm100_symmetrize_lower_to_upper(
                    reinterpret_cast<uint64_t>(context->compute_stream),
                    metric_native, build->naux);
            cuda_check(static_cast<cudaError_t>(metric_symmetry_status),
                       "sm100 preserve metric lower triangle");
            ++native_metric_launches;

            int8dfk_tensor_v1 metric_desc{};
            metric_desc.abi_version = INT8DFK_ABI_VERSION;
            metric_desc.struct_size = sizeof(metric_desc);
            metric_desc.flags = INT8DFK_TENSOR_DEVICE | INT8DFK_TENSOR_READONLY;
            metric_desc.dtype = INT8DFK_DTYPE_F64;
            metric_desc.device_ordinal = context->device;
            metric_desc.ndim = 2;
            metric_desc.data = reinterpret_cast<uint64_t>(metric_native);
            metric_desc.shape[0] = build->naux;
            metric_desc.shape[1] = build->naux;
            allocate_dense_resident(context, shape, &buffers);

            context->setup_host_ms[4] +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - blocks_begin).count();
            cuda_check(cudaEventRecord(integral_end, context->compute_stream),
                       "cudaEventRecord(int3c2e end)");
            cuda_check(cudaEventSynchronize(integral_end),
                       "cudaEventSynchronize(int3c2e end)");
            {
                float elapsed = 0.0f;
                if (cudaEventElapsedTime(&elapsed, integral_begin,
                                         integral_end) == cudaSuccess) {
                    context->setup_phase_ms[0] += elapsed;
                }
                (void)cudaEventDestroy(integral_begin);
                (void)cudaEventDestroy(integral_end);
            }
            const uint64_t factor_temporary = factorize_raw_buffers(
                context, shape, metric_desc, &buffers);
            release(metric_native, "cudaFreeAsync(libgint native metric)");
            cuda_check(cudaStreamSynchronize(context->compute_stream),
                       "cudaStreamSynchronize(libgint metric release)");
            context->trim_setup_pool("cudaMemPoolTrimTo(libgint setup)");
            if (basis_cache) context->gint_delete(&basis_cache);
            std::string raw_input_layout = "native-libgint-pair-blocks";
            commit_dense_build(context, shape, molecule, &buffers,
                               DENSE_SOURCE_NATIVE, true,
                               std::max(
                                   checked_add(
                                       factor_temporary, metric_native_bytes,
                                       "libgint factorization temporary high water"),
                                   integral_temporary_high_water),
                               std::move(raw_input_layout));
            }
        } catch (...) {
            cleanup();
            if (lblock_storage_uncommitted) {
                rollback_uncommitted_lblock_storage(context);
            }
            rollback_provisional_pgroup_storage(context);
            discard_dense_buffers(context, &buffers);
            if (context->memory_pool) (void)cudaMemPoolTrimTo(context->memory_pool, 0);
            throw;
        }
        context->pending_screen = int8dfk::native::AoPairScreen{};
        ++context->gint_builds;
        context->gint_launches += gint_launches;
        context->gint_fill_calls += gint_fill_calls;
        context->gint_batch_calls += gint_batch_calls;
        context->native_metric_launches += native_metric_launches;
        ++context->native_screening_builds;
        if (native_basis_preprocessing) ++context->native_basis_builds;
        context->screening_pairs_total += screening_total;
        context->screening_pairs_kept += screening_kept;
        context->setup_host_ms[1] +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - build_gint_begin).count();
        return INT8DFK_STATUS_OK;
    } catch (const StatusError& error) {
        return fail(context, error);
    } catch (...) {
        return fail_unknown(context, "int8dfk_context_build_gint");
    }
}

extern "C" INT8DFK_API int32_t int8dfk_context_wait_ready(
        int8dfk_context* context) {
    g_last_error.clear();
    if (!context) {
        g_last_error = "context is null";
        return INT8DFK_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        if (context->state != STATE_BUILT) {
            invalid_state("context must be built before wait_ready");
        }

        // This is a store-ready boundary, not a teardown: join the setup tail
        // and complete every setup-prefetch future while retaining its ready
        // bounce, all storage, file descriptors, and runtime read slots for
        // the first get_jk call.
        // Reap first so its sticky write/fsync error remains the primary error,
        // then still drain reads before reporting it to the caller.
        std::exception_ptr first_error;
        try {
            (void)reap_lblock_disk_finalization(
                context, /*blocking=*/true, /*count_consumer_wait=*/false);
        } catch (...) {
            first_error = std::current_exception();
        }
        for (size_t slot = 0; slot < context->lblock_disk_pending.size();
             ++slot) {
            try {
                wait_lblock_disk_read(
                    context, slot, /*retain_setup_prefetch=*/true);
            } catch (...) {
                if (!first_error) first_error = std::current_exception();
            }
        }
        context->lblock_disk_setup_scf_pipeline = false;
        context->lblock_disk_finalize_block = -1;
        if (first_error) std::rethrow_exception(first_error);
        return INT8DFK_STATUS_OK;
    } catch (const StatusError& error) {
        return fail(context, error);
    } catch (...) {
        return fail_unknown(context, "int8dfk_context_wait_ready");
    }
}

extern "C" INT8DFK_API int32_t int8dfk_context_reset(
        int8dfk_context* context, uint32_t flags) {
    g_last_error.clear();
    if (!context) {
        g_last_error = "context is null";
        return INT8DFK_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        const uint64_t pending = context->pending_count_locked();
        if (pending && !(flags & INT8DFK_RESET_WAIT)) {
            throw StatusError(INT8DFK_STATUS_BUSY,
                              "context has in-flight work; pass RESET_WAIT or wait on caller stream");
        }
        if (pending) context->wait_all_locked();


        discard_lblock_disk_storage(context);
        if (context->dense_b_mu_p_r) {
            cuda_check(cudaFree(context->dense_b_mu_p_r), "cudaFree(B prepack)");
            context->dense_b_mu_p_r = nullptr;
        }
        if (context->dense_b_triangle) {
            cuda_check(cudaFree(context->dense_b_triangle), "cudaFree(B triangle)");
            context->dense_b_triangle = nullptr;
        }
        if (context->dense_b_digits) {
            cuda_check(cudaFree(context->dense_b_digits), "cudaFree(B resident digits)");
            context->dense_b_digits = nullptr;
        }
        if (context->dense_b_digit_scales) {
            cuda_check(cudaFree(context->dense_b_digit_scales),
                       "cudaFree(B resident digit scales)");
            context->dense_b_digit_scales = nullptr;
        }
        if (context->dense_b_digit_scales_direct) {
            cuda_check(cudaFree(context->dense_b_digit_scales_direct),
                       "cudaFree(B direct digit scales)");
            context->dense_b_digit_scales_direct = nullptr;
        }
        context->dense_b_digit_scales_direct_bytes = 0;
        context->dense_b_digit_scales_direct_block = 0;
        if (context->g1_a_codes) {
            cuda_check(cudaFree(context->g1_a_codes), "cudaFree(G1 A codes)");
            context->g1_a_codes = nullptr;
        }
        if (context->g1_a_scales) {
            cuda_check(cudaFree(context->g1_a_scales), "cudaFree(G1 A scales)");
            context->g1_a_scales = nullptr;
        }
        if (context->g1_rowmax) {
            cuda_check(cudaFree(context->g1_rowmax), "cudaFree(G1 rowmax)");
            context->g1_rowmax = nullptr;
        }
        if (context->g1_weights) {
            cuda_check(cudaFree(context->g1_weights), "cudaFree(G1 weights)");
            context->g1_weights = nullptr;
        }
        if (context->g1_pair_ids) {
            cuda_check(cudaFree(context->g1_pair_ids),
                       "cudaFree(G1 TRIDIR pair ids)");
            context->g1_pair_ids = nullptr;
        }
        if (context->g1_kc_off) {
            cuda_check(cudaFree(context->g1_kc_off),
                       "cudaFree(G1 kc offsets)");
            context->g1_kc_off = nullptr;
        }
        if (context->g1_kc_off_tail) {
            cuda_check(cudaFree(context->g1_kc_off_tail),
                       "cudaFree(G1 tail kc offsets)");
            context->g1_kc_off_tail = nullptr;
        }
        context->pending_screen = int8dfk::native::AoPairScreen{};
        context->g1_screen_density = 1.0;
        context->g1_screen_columns = 0;
        context->g1_screen_kc_fraction = 1.0;
        context->g1_l_block = 0;
        if (context->g1_coefficient_indices) {
            cuda_check(cudaFree(context->g1_coefficient_indices),
                       "cudaFree(G1 BDIR coefficient indices)");
            context->g1_coefficient_indices = nullptr;
        }


        for (auto& segments : context->lblock_host) {
            for (auto& segment : segments) {
                if (segment.pointer) (void)pinned_host_free(segment.pointer);
            }
        }
        for (auto* slot : context->lblock_device) {
            if (slot) cuda_check(cudaFree(slot), "cudaFree(L-block payload)");
        }
        context->lblock_host.clear();
        context->lblock_device.clear();
        context->lblock_bytes.clear();
        context->lblock_raw_spans.clear();
        context->lblock_raw_bytes.clear();
        context->lblock_host_bytes = 0;
        context->lblock_disk_offsets.clear();
        context->lblock_disk_io_bytes.clear();
        context->lblock_disk_crc32.clear();
        context->lblock_frame_read_receipts.clear();
        context->lblock_disk_write_slots.clear();
        context->lblock_disk_write_slot_masks.clear();
        context->lblock_disk_write_slot_owners.clear();
        context->lblock_disk_next_write_slot = 0;
        context->lblock_disk_bytes = 0;
        context->lblock_raw_block_bytes = 0;
        context->lblock_max_encoded_bytes = 0;
        context->lblock_span = 0;
        context->lblock_count = 0;
        context->lblock_pair_count = 0;
        context->lblock_naux = 0;
        context->lblock_resident = false;
        for (auto* slot : context->lblock_ring_raw) {
            if (slot) cuda_check(cudaFree(slot), "cudaFree(L-block ring raw)");
        }
        for (auto* slot : context->lblock_ring_comp) {
            if (slot) cuda_check(cudaFree(slot), "cudaFree(L-block ring comp)");
        }
        for (auto stream : context->lblock_ring_decode) {
            if (stream) (void)cudaStreamDestroy(stream);
        }
        for (auto event : context->lblock_ring_ready) {
            if (event) (void)cudaEventDestroy(event);
        }
        for (auto event : context->lblock_ring_done) {
            if (event) (void)cudaEventDestroy(event);
        }
        for (auto event : context->lblock_ring_copied) {
            if (event) (void)cudaEventDestroy(event);
        }
        context->lblock_ring_raw.clear();
        context->lblock_ring_comp.clear();
        context->lblock_ring_decode.clear();
        context->lblock_ring_ready.clear();
        context->lblock_ring_done.clear();
        context->lblock_ring_copied.clear();
        context->lblock_nbuf = 0;
        context->lblock_issue = 0;
        context->lblock_use = 0;
        context->lblock_ring_bytes = 0;

        for (auto* piece : context->pgroup_piece_host) {
            if (!piece) continue;
            if (context->pgroup_piece_pinned) (void)pinned_host_free(piece);
            else std::free(piece);
        }
        for (auto* piece : context->pgroup_piece_device) {
            if (piece) cuda_check(cudaFree(piece), "cudaFree(pair-group piece)");
        }
        discard_pgroup_piece_disk(context);
        context->pgroup_piece_host.clear();
        context->pgroup_piece_device.clear();
        context->pgroup_piece_bytes.clear();
        context->pgroup_piece_disk_offsets.clear();
        context->pgroup_piece_disk_io_bytes.clear();
        context->pgroup_pair_begin.clear();
        context->pgroup_count = 0;
        context->pgroup_max_pairs = 0;
        context->pgroup_span = 0;
        context->pgroup_blocks = 0;
        context->pgroup_piece_total_bytes = 0;
        context->pgroup_async_host_jobs = 0;
        context->pgroup_async_disk_jobs = 0;
        context->pgroup_async_slot_wait_ns = 0;
        if (context->dense_b_digits_host) {
            void* pinned_digits = context->dense_b_digits_host;
            context->dense_b_digits_host = nullptr;
            context->dense_b_digits_host_bytes = 0;
            cuda_check(pinned_host_free(pinned_digits),
                       "pinned_host_free(B pinned digits)");
        }
        if (context->dense_b_digit_scales_host) {
            void* pinned_scales = context->dense_b_digit_scales_host;
            context->dense_b_digit_scales_host = nullptr;
            context->dense_b_digit_scales_host_bytes = 0;
            cuda_check(pinned_host_free(pinned_scales),
                       "pinned_host_free(B pinned digit scales)");
        }
        if (context->dense_b_owned) {
            cuda_check(cudaFree(context->dense_b_owned), "cudaFree(B resident)");
            context->dense_b_owned = nullptr;
        }
        if (context->dense_jk_scratch) {
            cuda_check(cudaFree(context->dense_jk_scratch), "cudaFree(JK scratch)");
            context->dense_jk_scratch = nullptr;
        }
        context->dense_jk_scratch_bytes = 0;
        context->dense_jk_scratch_capacity_bytes = 0;
        if (context->dense_direct_scratch) {
            cuda_check(cudaFree(context->dense_direct_scratch),
                       "cudaFree(dynamic direct-K scratch)");
            context->dense_direct_scratch = nullptr;
            context->dense_direct_scratch_bytes = 0;
        }

        // of the context: `get_jk` undoes them unconditionally on the boundary
        // (`K = W K~ W`), so a stale `symscale_w` surviving into a build that
        // never scaled its tensor -- the dense-J layout skips the sweep
        // entirely -- over-corrects K by order `1 - w_min^2`.  That is the same
        // 8.4% signature `digit_split_rows_kernel` records for omitting the
        // fold-in, arrived at from the opposite direction.  Clearing it here
        // makes the invariant hold by construction: `symscale_w` is non-null
        // exactly when the stored digits encode `A/(w_mu w_nu)`.
        if (context->symscale_w) {
            cuda_check(cudaFree(context->symscale_w),
                       "cudaFree(symmetric rank-1 w reset)");
            context->symscale_w = nullptr;
            context->symscale_w_nao = 0;
        }
        if (context->debug_cprov) {
            cuda_check(cudaFree(context->debug_cprov),
                       "cudaFree(debug cprov reset)");
            context->debug_cprov = nullptr;
        }
        if (context->debug_rhs) {
            cuda_check(cudaFree(context->debug_rhs),
                       "cudaFree(debug pair-block RHS reset)");
            context->debug_rhs = nullptr;
        }
        if (context->debug_solved) {
            cuda_check(cudaFree(context->debug_solved),
                       "cudaFree(debug solved blocks reset)");
            context->debug_solved = nullptr;
        }
        if (context->debug_slot_ranks) {
            cuda_check(cudaFree(context->debug_slot_ranks),
                       "cudaFree(debug solved slot ranks reset)");
            context->debug_slot_ranks = nullptr;
        }
        if (context->debug_last_ao_cart) {
            cuda_check(cudaFree(context->debug_last_ao_cart),
                       "cudaFree(debug last AO Cartesian reset)");
            context->debug_last_ao_cart = nullptr;
        }
        if (context->debug_last_ao_j) {
            cuda_check(cudaFree(context->debug_last_ao_j),
                       "cudaFree(debug last AO-j reset)");
            context->debug_last_ao_j = nullptr;
        }
        if (context->debug_provisional_digits) {
            cuda_check(cudaFree(context->debug_provisional_digits),
                       "cudaFree(debug provisional digits reset)");
            context->debug_provisional_digits = nullptr;
        }
        if (context->debug_g1_coefficient) {
            cuda_check(cudaFree(context->debug_g1_coefficient),
                       "cudaFree(debug G1 coefficient reset)");
            context->debug_g1_coefficient = nullptr;
        }
        if (context->debug_g1_b_codes) {
            cuda_check(cudaFree(context->debug_g1_b_codes),
                       "cudaFree(debug G1 B codes reset)");
            context->debug_g1_b_codes = nullptr;
        }
        if (context->debug_g1_b_scales) {
            cuda_check(cudaFree(context->debug_g1_b_scales),
                       "cudaFree(debug G1 B scales reset)");
            context->debug_g1_b_scales = nullptr;
        }
        if (context->debug_g1_output_codes) {
            cuda_check(cudaFree(context->debug_g1_output_codes),
                       "cudaFree(debug G1 output codes reset)");
            context->debug_g1_output_codes = nullptr;
        }
        if (context->debug_g1_output_base) {
            cuda_check(cudaFree(context->debug_g1_output_base),
                       "cudaFree(debug G1 output base reset)");
            context->debug_g1_output_base = nullptr;
        }
        if (context->debug_g1_gamma) {
            cuda_check(cudaFree(context->debug_g1_gamma),
                       "cudaFree(debug G1 gamma reset)");
            context->debug_g1_gamma = nullptr;
        }
        context->debug_cprov_bytes = 0;
        context->debug_solved_bytes = 0;
        context->debug_slot_rank_bytes = 0;
        context->debug_last_ao_cart_bytes = 0;
        context->debug_last_ao_j_bytes = 0;
        context->debug_provisional_digit_bytes = 0;
        context->debug_g1_coefficient_bytes = 0;
        context->debug_g1_b_code_bytes = 0;
        context->debug_g1_b_scale_bytes = 0;
        context->debug_g1_output_code_bytes = 0;
        context->debug_g1_output_base_bytes = 0;
        context->debug_g1_gamma_bytes = 0;
        context->dense_b = nullptr;
        context->dense_build_source = DENSE_SOURCE_NONE;
        context->dense_raw_factorized = false;
        context->raw_input_layout = "none";
        context->dense_storage_tier = "none";
        context->dense_b_digits_raw_bytes = 0;
        context->dense_b_digits_encoded_bytes = 0;
        context->dense_b_digits_device_bytes = 0;
        context->dense_b_digits_zc32 = false;
        context->g1_a_persistent_bytes = 0;
        context->g1_kp = 0;
        context->g1_kp_live = 0;
        context->last_k_shape_plan = int8dfk::native::KCallShapePlan{};
        context->last_k_shape_plan_valid = false;
        context->g1_n_i_pad = 0;
        context->g1_tridir = false;
        context->last_g2_split_k[0] = 0;
        context->last_g2_split_k[1] = 0;
        context->setup_temporary_high_water_bytes = 0;
        context->persistent_bytes = 0;
        context->naux = 0;
        context->nao = 0;
        context->molecule_nelectron = -1;
        context->last_j_kernel = "none";
        context->last_j_gamma = "none";
        context->last_k_kernel = "none";
        context->state = STATE_CREATED;
        return INT8DFK_STATUS_OK;
    } catch (const StatusError& error) {
        return fail(context, error);
    } catch (...) {
        return fail_unknown(context, "int8dfk_context_reset");
    }
}

extern "C" INT8DFK_API void int8dfk_context_destroy(int8dfk_context* context) {
    g_last_error.clear();
    delete context;
}

extern "C" INT8DFK_API int32_t int8dfk_get_jk(
        int8dfk_context* context, const int8dfk_jk_request_v1* request) {
    g_last_error.clear();
    if (!context) {
        g_last_error = "context is null";
        return INT8DFK_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        if (context->state != STATE_BUILT) invalid_state("context must be built before get_jk");
        require_v1(request, "request");
        const uint32_t known_request_flags = INT8DFK_JK_WITH_J |
            INT8DFK_JK_WITH_K | INT8DFK_JK_HERMITIAN |
            INT8DFK_JK_TAGGED_MO | INT8DFK_JK_STANDARD_OCCUPATIONS |
            INT8DFK_JK_FACTORED_COEFFICIENTS |
            INT8DFK_JK_AUTO_OCCUPATIONS;
        if (request->flags & ~known_request_flags) {
            invalid("request has unknown JK flags");
        }
        if (request->omega != 0.0) {
            unsupported("nonzero omega/range-separated JK is outside the v1 contract");
        }
        const uint32_t compute = request->flags & (INT8DFK_JK_WITH_J | INT8DFK_JK_WITH_K);
        if (!compute) invalid("get_jk requires WITH_J and/or WITH_K");
        if (compute & INT8DFK_JK_WITH_K) {
            context->last_k_shape_plan = int8dfk::native::KCallShapePlan{};
            context->last_k_shape_plan_valid = false;
        }
        if ((request->flags & INT8DFK_JK_HERMITIAN) == 0) {
            unsupported("non-Hermitian density matrices are outside the v1 native contract");
        }
        validate_tensor_header(request->dm, "request.dm", context->device);
        if (request->dm.dtype != INT8DFK_DTYPE_F64 ||
                (request->dm.ndim != 2 && request->dm.ndim != 3)) {
            invalid("request.dm must be f64 [nao,nao] or [spin,nao,nao]");
        }
        const int64_t nspin = request->dm.ndim == 3 ? request->dm.shape[0] : 1;
        if (nspin != 1 && nspin != 2) {
            unsupported("v1 native JK supports RHF or two-spin UHF density only");
        }
        const uint32_t ao0 = request->dm.ndim - 2;
        if (request->dm.shape[ao0] != context->nao ||
                request->dm.shape[ao0 + 1] != context->nao) {
            invalid("request.dm AO shape does not match built context");
        }
        if (compute & INT8DFK_JK_WITH_J) {
            validate_tensor_header(request->vj, "request.vj", context->device);
            if (request->vj.dtype != INT8DFK_DTYPE_F64 ||
                    request->vj.ndim != request->dm.ndim) invalid("request.vj shape/dtype mismatch");
            for (uint32_t i = 0; i < request->dm.ndim; ++i) {
                if (request->vj.shape[i] != request->dm.shape[i]) invalid("request.vj shape mismatch");
            }
        }
        if (compute & INT8DFK_JK_WITH_K) {
            validate_tensor_header(request->vk, "request.vk", context->device);
            if (request->vk.dtype != INT8DFK_DTYPE_F64 ||
                    request->vk.ndim != request->dm.ndim) invalid("request.vk shape/dtype mismatch");
            for (uint32_t i = 0; i < request->dm.ndim; ++i) {
                if (request->vk.shape[i] != request->dm.shape[i]) invalid("request.vk shape mismatch");
            }
        }
        validate_tensor_header(request->mo_coeff, "request.mo_coeff", context->device, true);
        validate_tensor_header(request->mo_occ, "request.mo_occ", context->device, true);
        if ((request->mo_coeff.data == 0) != (request->mo_occ.data == 0)) {
            invalid("mo_coeff and mo_occ must both be present or absent");
        }
        const bool has_tagged_mo = request->mo_coeff.data != 0;
        const bool tagged_flag = (request->flags & INT8DFK_JK_TAGGED_MO) != 0;
        const bool explicit_standard_occupations =
            (request->flags & INT8DFK_JK_STANDARD_OCCUPATIONS) != 0;
        const bool auto_occupations =
            (request->flags & INT8DFK_JK_AUTO_OCCUPATIONS) != 0;
        if (has_tagged_mo != tagged_flag) {
            invalid("JK_TAGGED_MO must exactly match the optional MO descriptors");
        }
        if (explicit_standard_occupations && auto_occupations) {
            invalid("JK_STANDARD_OCCUPATIONS and JK_AUTO_OCCUPATIONS are exclusive");
        }
        if (explicit_standard_occupations && !has_tagged_mo) {
            invalid("JK_STANDARD_OCCUPATIONS requires tagged MO descriptors");
        }
        if (explicit_standard_occupations && !(compute & INT8DFK_JK_WITH_K)) {
            invalid("JK_STANDARD_OCCUPATIONS is only valid when K is requested");
        }
        if (auto_occupations && (!has_tagged_mo || !(compute & INT8DFK_JK_WITH_K))) {
            invalid("JK_AUTO_OCCUPATIONS requires tagged MO descriptors and K");
        }
        const bool auto_full_square = auto_occupations &&
            ((nspin == 1 && request->mo_coeff.ndim == 2 &&
              request->mo_coeff.shape[0] == context->nao &&
              request->mo_coeff.shape[1] == context->nao &&
              request->mo_occ.ndim == 1 && request->mo_occ.shape[0] == context->nao) ||
             (nspin == 2 && request->mo_coeff.ndim == 3 &&
              request->mo_coeff.shape[0] == nspin &&
              request->mo_coeff.shape[1] == context->nao &&
              request->mo_coeff.shape[2] == context->nao &&
              request->mo_occ.ndim == 2 && request->mo_occ.shape[0] == nspin &&
              request->mo_occ.shape[1] == context->nao));
        const bool standard_occupations = explicit_standard_occupations ||
            auto_full_square;
        if (standard_occupations) {
            if (request->mo_coeff.dtype != INT8DFK_DTYPE_F64 ||
                    request->mo_occ.dtype != INT8DFK_DTYPE_F64) {
                invalid("standard tagged mo_coeff/mo_occ must be f64");
            }
            if (nspin == 1) {
                if (request->mo_coeff.ndim != 2 ||
                        request->mo_coeff.shape[0] != context->nao ||
                        request->mo_coeff.shape[1] != context->nao ||
                        request->mo_occ.ndim != 1 ||
                        request->mo_occ.shape[0] != context->nao) {
                    invalid("RHF tagged MO shapes must be [nao,nao] and [nao]");
                }
            } else if (request->mo_coeff.ndim != 3 ||
                    request->mo_coeff.shape[0] != nspin ||
                    request->mo_coeff.shape[1] != context->nao ||
                    request->mo_coeff.shape[2] != context->nao ||
                    request->mo_occ.ndim != 2 ||
                    request->mo_occ.shape[0] != nspin ||
                    request->mo_occ.shape[1] != context->nao) {
                invalid("UHF tagged MO shapes must be [2,nao,nao] and [2,nao]");
            }
        }

        int occupied[2] = {0, 0};
        if (standard_occupations) {
            if (context->molecule_nelectron < 0) {
                invalid_state("standard tagged occupations require molecule.nelectron at build");
            }
            const int nelectron = context->molecule_nelectron;
            const int spin = context->molecule_spin;
            if (nspin == 1) {
                if (spin != 0 || (nelectron & 1) != 0) {
                    unsupported("RHF tagged factorization requires an even-electron spin-zero molecule");
                }
                occupied[0] = nelectron / 2;
            } else {
                occupied[0] = (nelectron + spin) / 2;
                occupied[1] = (nelectron - spin) / 2;
            }
            for (int spin_index = 0; spin_index < nspin; ++spin_index) {
                if (occupied[spin_index] < 0 || occupied[spin_index] > context->nao) {
                    invalid_state("standard tagged occupation count is outside the AO dimension");
                }
            }
        }
        // An untagged density is factorized here so it reaches the same tagged
        // pipeline every later cycle uses.  `chunk_cap` keeps each call's `njp`
        // at the baked steady width -- the rank of an initial guess is larger

        // eigenvalues are 0.46..0.62, so it cannot be truncated -- and the
        // chunks accumulate through G2's `zero_output` flag.
        bool factored_density = false;
        bool zero_occupation_k = false;
        int chunk_cap = 0;
        const double* factored_coefficients = nullptr;
        // C-contiguous row stride in elements.  Canonical tags and the internal
        // eigensolver use `nao`; a supplied compact factor uses its live width.
        int coefficient_stride = static_cast<int>(context->nao);

        const double* supplied_occupations = nullptr;
        // A caller that already factorized supplies the factor itself.  Both
        // backends then start SCF cycle 0 from the *same* C, which is the only
        // way that call can be bit-identical: int8 quantisation is not
        // invariant under the choice of factor, so two independent
        // factorizations of one density give J/K about 1e-11 apart.
        const bool legacy_supplied_factor =
            (request->flags & INT8DFK_JK_FACTORED_COEFFICIENTS) != 0;
        if (legacy_supplied_factor && auto_occupations) {
            invalid("JK_FACTORED_COEFFICIENTS and JK_AUTO_OCCUPATIONS are exclusive");
        }
        const bool auto_compact_rhf = auto_occupations && !auto_full_square &&
            nspin == 1 && request->mo_coeff.dtype == INT8DFK_DTYPE_F64 &&
            request->mo_occ.dtype == INT8DFK_DTYPE_F64 &&
            request->mo_coeff.ndim == 2 && request->mo_coeff.shape[0] == context->nao &&
            request->mo_coeff.shape[1] > 0 && request->mo_coeff.shape[1] < context->nao &&
            request->mo_occ.ndim == 1 &&
            request->mo_occ.shape[0] == request->mo_coeff.shape[1];
        if (auto_occupations && !auto_full_square && !auto_compact_rhf) {
            invalid("auto tagged occupations require full-square RHF/UHF or compact RHF descriptors");
        }
        // Explicit False in Python leaves neither canonical flag set.  For an
        // RHF tag that is the unambiguous noncanonical contract: select positive
        // occupations in C++ and gather/weight them in CUDA.  UHF deliberately
        // retains the density-factorization fallback below.
        const bool native_noncanonical_rhf = has_tagged_mo && !standard_occupations &&
            !auto_occupations && !legacy_supplied_factor && nspin == 1;
        if (native_noncanonical_rhf &&
                (request->mo_coeff.dtype != INT8DFK_DTYPE_F64 ||
                 request->mo_occ.dtype != INT8DFK_DTYPE_F64 ||
                 request->mo_coeff.ndim != 2 ||
                 request->mo_coeff.shape[0] != context->nao ||
                 request->mo_coeff.shape[1] <= 0 ||
                 request->mo_coeff.shape[1] > context->nao ||
                 request->mo_occ.ndim != 1 ||
                 request->mo_occ.shape[0] != request->mo_coeff.shape[1])) {
            invalid("noncanonical RHF tags require f64 [nao,columns] and [columns]");
        }
        const bool supplied_factor = legacy_supplied_factor || auto_compact_rhf;
        if (supplied_factor) {
            if (nspin != 1) {
                unsupported("supplied density factor covers the RHF path only");
            }
            if (!request->mo_occ.data || request->mo_occ.ndim != 1 ||
                    request->mo_occ.shape[0] <= 0 ||
                    request->mo_occ.shape[0] > context->nao) {
                invalid("compact factor mo_occ must carry the column count");
            }
            if (!request->mo_coeff.data || request->mo_coeff.ndim != 2 ||
                    request->mo_coeff.shape[0] != context->nao ||
                    request->mo_coeff.shape[1] < request->mo_occ.shape[0] ||
                    request->mo_coeff.shape[1] > context->nao) {
                invalid("compact factor mo_coeff must be compact [nao,live] or "
                        "a padded [nao,stride] device matrix");
            }
            coefficient_stride = static_cast<int>(request->mo_coeff.shape[1]);
        }

        // Establish the caller -> context dependency before the first device
        // operation of this call.  In particular, the untagged-density
        // factorizer below copies and diagonalizes request->dm on
        // compute_stream.  The old wait lived after that factorization, so a
        // back-to-back caller could still be uploading the new CuPy density
        // while cuSOLVER read it.  CUDA_LAUNCH_BLOCKING hid the race; ordinary
        // async stream/devcomp calls produced a zero or unrelated factor.
        cuda_check(cudaSetDevice(context->device), "cudaSetDevice(get_jk)");
        int* selected_columns_device = nullptr;
        std::vector<int> selected_columns_host;
        EventSlot& event = context->acquire_event_locked();
        const cudaStream_t caller =
            reinterpret_cast<cudaStream_t>(request->stream);
        cuda_check(cudaEventRecord(event.ready, caller),
                   "cudaEventRecord(caller ready)");
        cuda_check(cudaStreamWaitEvent(context->compute_stream, event.ready, 0),
                   "cudaStreamWaitEvent(compute <- caller)");
        cuda_check(cudaStreamWaitEvent(context->decode_stream, event.ready, 0),
                   "cudaStreamWaitEvent(decode <- caller, call entry)");
        cuda_check(cudaStreamWaitEvent(context->copy_stream, event.ready, 0),
                   "cudaStreamWaitEvent(copy <- caller, call entry)");
        for (auto ring_decode : context->lblock_ring_decode) {
            if (ring_decode) {
                cuda_check(cudaStreamWaitEvent(ring_decode, event.ready, 0),
                           "cudaStreamWaitEvent(ring decode <- caller, call entry)");
            }
        }
        if (supplied_factor && (compute & INT8DFK_JK_WITH_K)) {
            // `mo_occ` carries the live column count in its extent.  The factor
            // may use that compact row stride directly; no Python-side square
            // expansion or device->host live-count synchronisation is needed.
            occupied[0] = static_cast<int>(request->mo_occ.shape[0]);
            factored_density = true;
            factored_coefficients =
                reinterpret_cast<const double*>(request->mo_coeff.data);
            supplied_occupations =
                reinterpret_cast<const double*>(request->mo_occ.data);
            if (!context->density_factor) {


                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&context->density_factor),
                               static_cast<size_t>(2) * context->nao * context->nao *
                                   sizeof(double),
                               context->memory_pool, context->compute_stream),
                           "cudaMallocFromPoolAsync(supplied factor scratch)");
            }
            const int electrons = context->molecule_nelectron;
            chunk_cap = electrons > 0 ? electrons / 2 : static_cast<int>(context->nao);
            if (chunk_cap <= 0) chunk_cap = static_cast<int>(context->nao);
        } else if (native_noncanonical_rhf && (compute & INT8DFK_JK_WITH_K)) {
            const int nao = static_cast<int>(context->nao);
            const int columns = static_cast<int>(request->mo_coeff.shape[1]);
            std::vector<double> host_occupations(static_cast<size_t>(columns));
            cuda_check(cudaMemcpyAsync(host_occupations.data(),
                                       reinterpret_cast<const void*>(request->mo_occ.data),
                                       static_cast<size_t>(columns) * sizeof(double),
                                       cudaMemcpyDeviceToHost, context->compute_stream),
                       "cudaMemcpyAsync(noncanonical occupations)");
            // Only this explicitly noncanonical lane observes occupation values.
            // Canonical/full-square and compact auto calls never synchronize.
            cuda_check(cudaStreamSynchronize(context->compute_stream),
                       "cudaStreamSynchronize(noncanonical occupations)");
            selected_columns_host.reserve(static_cast<size_t>(columns));
            for (int column = 0; column < columns; ++column) {
                if (host_occupations[static_cast<size_t>(column)] > 0.0) {
                    selected_columns_host.push_back(column);
                }
            }
            occupied[0] = static_cast<int>(selected_columns_host.size());
            factored_density = occupied[0] > 0;
            zero_occupation_k = occupied[0] == 0;
            factored_coefficients = reinterpret_cast<const double*>(request->mo_coeff.data);
            supplied_occupations = reinterpret_cast<const double*>(request->mo_occ.data);
            coefficient_stride = columns;
            if (factored_density) {
                if (!context->density_factor) {
                    cuda_check(cudaMallocFromPoolAsync(
                                   reinterpret_cast<void**>(&context->density_factor),
                                   static_cast<size_t>(2) * nao * nao * sizeof(double),
                                   context->memory_pool, context->compute_stream),
                               "cudaMallocFromPoolAsync(noncanonical factor scratch)");
                }
                const int electrons = context->molecule_nelectron;
                chunk_cap = electrons > 0 ? electrons / 2 : nao;
                if (chunk_cap <= 0) chunk_cap = nao;
            }
        } else if (!standard_occupations && (compute & INT8DFK_JK_WITH_K) &&
                context->molecule_nelectron >= 0 && context->g1_tridir) {
            const int nao = static_cast<int>(context->nao);
            if (!context->density_factor) {

                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&context->density_factor),
                               static_cast<size_t>(2) * nao * nao * sizeof(double),
                               context->memory_pool, context->compute_stream),
                           "cudaMallocFromPoolAsync(density factor)");
            }
            const auto* density = reinterpret_cast<const double*>(request->dm.data);
            bool ok = true;
            for (int spin_index = 0; spin_index < nspin && ok; ++spin_index) {
                const int64_t offset =
                    static_cast<int64_t>(spin_index) * nao * nao;
                const int rank = factorize_density_to_coefficients(
                    context, density + offset, nao,
                    context->density_factor + offset, nao);
                if (rank < 0) ok = false;
                else occupied[spin_index] = rank;
            }
            if (ok) {
                factored_density = true;
                factored_coefficients = context->density_factor;
                const int electrons = context->molecule_nelectron;
                const int molecule_spin = context->molecule_spin;
                chunk_cap = nspin == 1
                    ? electrons / 2
                    : std::max((electrons + molecule_spin) / 2,
                               (electrons - molecule_spin) / 2);
                if (chunk_cap <= 0) chunk_cap = nao;
                ++context->density_factor_calls;
            } else {
                occupied[0] = 0;
                occupied[1] = 0;
            }
        }
        const bool tagged_fast_k = (standard_occupations || factored_density) &&
            (compute & INT8DFK_JK_WITH_K);
        const uint64_t lblock_pinned_bytes =
            context->lblock_host_bytes >= context->lblock_disk_bytes
                ? context->lblock_host_bytes - context->lblock_disk_bytes : 0;
        const bool host_digit_storage = context->dense_b_digits_host != nullptr ||
            context->dense_b_digit_scales_host != nullptr ||
            (context->lblock_count > 0 && !context->lblock_resident &&
             lblock_pinned_bytes > 0);
        const bool disk_storage = context->disk_fd >= 0;
        const bool external_digit_storage = host_digit_storage || disk_storage;
        const bool hybrid_digit_storage = external_digit_storage &&
            context->dense_b_digits != nullptr;
        const bool zc32_storage = context->dense_b_digits_zc32;


        const bool digit_storage = context->dense_b_digits != nullptr ||
            external_digit_storage || context->lblock_count > 0;
        const bool triangle_storage = context->dense_b_triangle != nullptr;
        const bool compact_storage = digit_storage || triangle_storage;
        const bool aot_full_ready = context->g1_a_codes &&
            context->g1_a_scales;
        const bool aot_tridir_ready = context->g1_tridir &&
            digit_storage &&
            (context->dense_b_digit_scales ||
             context->dense_b_digit_scales_direct ||
             context->dense_b_digit_scales_host || disk_storage);
        bool aot_tagged_k = tagged_fast_k && context->g1_rowmax &&
            context->g1_weights && (aot_full_ready || aot_tridir_ready);
        const auto aot_mode_it = context->config_find("G1_AOT");
        if (aot_mode_it == context->config.end()) {
            invalid("native config is missing G1_AOT");
        }
        // `njp` follows the *occupied* count, which the build cannot know, so a
        // miss can surface here even when the build found its `kp`.  Same rule:
        // record the key, and fail only if the caller demanded AOT.
        const bool aot_required = aot_mode_it->second.value == "1";
        // njp bounds the occupied columns the MO digit plane can hold.  TRIDIR
        // uses the 64-wide prebuilt grid.  Dense follows legacy's manifest
        // selector: the smallest baked width at this kp that covers nocc.
        // A factorized density is streamed in `chunk_cap`-wide chunks, so the
        // AOT key is the steady width, not the rank -- otherwise the first SCF
        // call would demand an njp nobody baked and drop to the decode arm.
        int aot_columns = factored_density
            ? std::min(chunk_cap, std::max(occupied[0], occupied[1]))
            : std::max(occupied[0], occupied[1]);
        // The shipped profile has a finite NJP set, but molecule size is not a
        // support limit.  Clamp the per-launch occupied width to the widest
        // baked key for this KP/layout and let the existing Gram-additive loop
        // below stream as many column chunks as necessary.  This turns NJP
        // into a bounded working-set choice instead of a molecule fingerprint.
        if (tagged_fast_k && context->g1_tridir) {
            const int baked_njp_cap =
                int8dfk_sm100_g1_tridir_b_ws3_max_njp(
                    context->g1_kp, context->g1_b_direct ? 1 : 0);
            if (baked_njp_cap > 0 && aot_columns > baked_njp_cap) {
                aot_columns = baked_njp_cap;
            }
        }
        // The AOT output-code block grows as
        // `5 * naop * pad128(L * ncol)` on legacy's L-blocked path.
        // At c120 the full-rank tagged call wants ~66 GB *on top of* the
        // compressed tier's decoded digit planes (~70 GB) -- the difference
        // between devcomp/stream running the molecule their build now survives
        // and `cudaErrorMemoryAllocation`.  Cap the chunk width so the code
        // block stays under a fixed ceiling (deterministic in the shape
        // alone), and let the chunks accumulate through G2's `zero_output`
        // exactly like the factored-density path below.  Every molecule whose

        // one chunk, same width.
        if (tagged_fast_k && context->g1_tridir) {
            constexpr uint64_t kTaggedCodeScratchCeiling = 48ull << 30;
            const uint64_t naop_pad = static_cast<uint64_t>(
                int8dfk::native::make_ao_shape_plan(
                    static_cast<int>(context->nao)).nao.selected);
            const uint64_t auxiliary_span = context->g1_l_block > 0
                ? static_cast<uint64_t>(context->g1_l_block)
                : static_cast<uint64_t>(context->naux);
            const uint64_t bytes_per_column = checked_mul(
                checked_mul(5, naop_pad, "AOT code rows"),
                auxiliary_span,
                "AOT code bytes per occupied column");
            const int ceiling_columns = static_cast<int>(std::max<uint64_t>(
                64, kTaggedCodeScratchCeiling / bytes_per_column / 64 * 64));
            if (aot_columns > ceiling_columns) {
                // Only a baked njp can serve a narrower chunk: the dispatch is
                // exact-match (`supported()` has no round-up), so walk down
                // the 64-wide grid and take the widest baked width under the
                // ceiling.  With no baked narrow variant the full width stays
                // -- the pre-ceiling behaviour, which may OOM but never
                // silently changes the arm.
                for (int width = ceiling_columns; width >= 64; width -= 64) {
                    if (int8dfk_sm100_g1_tridir_b_ws3_supported(
                            context->g1_kp, width,
                            context->g1_b_direct ? 1 : 0)) {
                        aot_columns = width;
                        break;
                    }
                }
            }
        }
        if (factored_density && context->g1_tridir) {


            //


            const int njp_width = aot_columns > 0
                ? int8dfk::native::align_kernel_width(
                      aot_columns, int8dfk::native::kKernelNjpAlignment,
                      "AOT NJP exceeds int32")
                : 0;
            aot_columns = std::min(std::max(occupied[0], occupied[1]), njp_width);
        }
        int aot_njp = context->g1_tridir
            ? (aot_columns > 0
                ? int8dfk::native::align_kernel_width(
                      aot_columns, int8dfk::native::kKernelNjpAlignment,
                      "AOT NJP exceeds int32")
                : 0)
            : 0;
        if (!context->g1_tridir) {
            for (int width = 16; width <= 1024; width += 16) {
                if (width >= aot_columns &&
                        int8dfk_sm100_g1_fused64_supported(
                            context->g1_kp, width)) {
                    aot_njp = width;
                    break;
                }
            }
            // Keep scratch arithmetic and the miss record well-defined.  This
            // value is never launched because the support check below disables
            // AOT when no baked width covers the call.
            if (aot_njp == 0) aot_njp = std::max(1, aot_columns);
        }
        // njp only has to *bound* the occupied columns (the MO digit plane is
        // zero-filled past `nocc`), so a width that is not baked can round up
        // to one that is.  This is what keeps a compacted `kp` -- which carries
        // fewer baked njp than the old `pad128(nao)` did -- from dropping the
        // call to the decode arm when the occupation drifts by a chunk.
        // Widening costs B traffic, so take the *smallest* baked width.
        if (context->g1_tridir && context->g1_kp > 0 &&
                !int8dfk_sm100_g1_tridir_b_ws3_supported(
                    context->g1_kp, aot_njp, context->g1_b_direct ? 1 : 0)) {
            for (int wider = aot_njp + 64; wider <= 1024; wider += 64) {
                if (int8dfk_sm100_g1_tridir_b_ws3_supported(
                        context->g1_kp, wider,
                        context->g1_b_direct ? 1 : 0)) {
                    aot_njp = wider;
                    break;
                }
            }
        }
        // Keep the complete baked ladder for this exact KP/layout.  The chunk
        // capacity (`aot_columns`) remains fixed, but a short final chunk can
        // launch the smallest baked NJP that covers its live columns.  The old
        // fixed-key rule made gly40's 512+93 columns execute as 512+512 even
        // though the v2 profile already ships NJP=128 for the tail.
        std::vector<int> aot_supported_njps;
        if (context->g1_tridir && context->g1_kp > 0) {
            const int max_njp = int8dfk_sm100_g1_tridir_b_ws3_max_njp(
                context->g1_kp, context->g1_b_direct ? 1 : 0);
            for (int width = 64; width <= max_njp; width += 64) {
                if (int8dfk_sm100_g1_tridir_b_ws3_supported(
                        context->g1_kp, width,
                        context->g1_b_direct ? 1 : 0)) {
                    aot_supported_njps.push_back(width);
                }
            }
        }
        // Non-BDIR (TMA) G1 arm: `b_ell` -- each mu's coefficient codes
        // pre-gathered in its own compacted column order -- replaces the
        // in-kernel gather.  It is derived from the current MO coefficients,
        // not from persistent A storage, so it remains available after a
        // devcomp/stream decode exactly as in legacy.
        const bool g1_b_ell_arm = tagged_fast_k && context->g1_tridir &&
            !context->g1_b_direct && context->g1_coefficient_indices &&
            int8dfk_sm100_g1_tridir_b_ws3_supported(
                context->g1_kp, aot_njp, 0) != 0;
        if (aot_tagged_k && context->g1_tridir &&
                !int8dfk_sm100_g1_tridir_b_ws3_supported(
                    context->g1_kp, aot_njp, context->g1_b_direct ? 1 : 0)) {
            context->record_aot_miss("njp", context->nao, context->naux,
                                     std::max(occupied[0], occupied[1]),
                                     context->g1_kp, aot_njp);
            if (aot_required) {
                std::ostringstream out;
                out << "native fused64 AOT manifest miss: kp=" << context->g1_kp
                    << " njp=" << aot_njp << " (occupied columns="
                    << std::max(occupied[0], occupied[1])
                    << ") is not in the baked set";
                unsupported(out.str());
            }
            aot_tagged_k = false;
        }
        if (aot_tagged_k && context->g1_tridir &&
                aot_supported_njps.empty()) {
            invalid_state(
                "AOT G1 support was reported without a baked NJP ladder");
        }
        if (aot_tagged_k && !context->g1_tridir &&
                (std::max(occupied[0], occupied[1]) > aot_njp ||
                 !int8dfk_sm100_g1_fused64_supported(
                     context->g1_kp, aot_njp))) {
            context->record_aot_miss("njp-dense", context->nao, context->naux,
                                     std::max(occupied[0], occupied[1]),
                                     context->g1_kp, aot_njp);
            if (aot_required) {
                std::ostringstream out;
                out << "native fused64 dense AOT manifest miss: occupied columns="
                    << std::max(occupied[0], occupied[1])
                    << " exceeds njp=" << aot_njp;
                unsupported(out.str());
            }
            aot_tagged_k = false;
        }
        int8dfk::native::KCallShapePlan k_call_shape_plan;
        if (aot_tagged_k && std::max(occupied[0], occupied[1]) > 0) {
            const std::array<int, 2> occupied_rank{
                occupied[0], occupied[1]};
            const int l_span = context->g1_l_block > 0
                ? context->g1_l_block
                : static_cast<int>(context->naux);
            k_call_shape_plan = int8dfk::native::make_k_call_shape_plan(
                static_cast<int>(nspin), occupied_rank, aot_columns, l_span,
                static_cast<int>(context->nao),
                context->g1_tridir ? aot_supported_njps
                                    : std::vector<int>{},
                context->g1_tridir ? 0 : aot_njp);
            context->last_k_shape_plan = k_call_shape_plan;
            context->last_k_shape_plan_valid = true;
        }
        context->last_g2_split_k[0] = 0;
        context->last_g2_split_k[1] = 0;

        const bool capture_runtime_g1 =
            (context->debug_capture_flags &
             INT8DFK_DEBUG_CAPTURE_RUNTIME_G1) != 0;


        const bool capture_first_g1_block = capture_runtime_g1 &&
            (context->debug_capture_flags &
             static_cast<uint32_t>(
                 INT8DFK_DEBUG_CAPTURE_G1_FIRST_BLOCK)) != 0u;
        if (capture_runtime_g1) {
            // Runtime snapshots describe exactly one call.  Reusing a context
            // for another diagnostic call must not leave a tail from a wider
            // occupied rank or a different L-block count.
            auto release_snapshot = [](void*& pointer) {
                if (pointer) {
                    cuda_check(cudaFree(pointer),
                               "cudaFree(previous runtime G1 snapshot)");
                    pointer = nullptr;
                }
            };
            release_snapshot(reinterpret_cast<void*&>(
                context->debug_g1_coefficient));
            release_snapshot(reinterpret_cast<void*&>(
                context->debug_g1_b_codes));
            release_snapshot(reinterpret_cast<void*&>(
                context->debug_g1_b_scales));
            release_snapshot(reinterpret_cast<void*&>(
                context->debug_g1_output_codes));
            release_snapshot(reinterpret_cast<void*&>(
                context->debug_g1_output_base));
            release_snapshot(reinterpret_cast<void*&>(
                context->debug_g1_gamma));
            context->debug_g1_coefficient_bytes = 0;
            context->debug_g1_b_code_bytes = 0;
            context->debug_g1_b_scale_bytes = 0;
            context->debug_g1_output_code_bytes = 0;
            context->debug_g1_output_base_bytes = 0;
            context->debug_g1_gamma_bytes = 0;
        }
        const auto tri_direct_it = context->config_find("G1_TRI_DIRECT");
        if (tri_direct_it == context->config.end()) {
            invalid("native config is missing G1_TRI_DIRECT");
        }
        const bool direct_digit_j = digit_storage &&
            tri_direct_it->second.value == "1" &&
            (compute & INT8DFK_JK_WITH_J) &&
            (!(compute & INT8DFK_JK_WITH_K) || aot_tagged_k);

        // holds `B^p_{mu,i}` in flight, so gamma is a reduction over the codes
        // (`J_GAMMA_FROM_TRI=0`, which is this schema's declared default too).
        // Native implemented the `=1` branch unconditionally, and the forward
        // differential ladder showed that is the *entire* J divergence -- with
        // the same fp64 DF tensor K matched at 1.2e-16 while J moved 1.9e-11,
        // and matching the formulation collapsed the SCF energy delta by
        // 3..27x and made the cycle counts identical
        // (`docs/native_divergence_inventory.md` A18).
        const auto gamma_tri_it = context->config_find("J_GAMMA_FROM_TRI");
        if (gamma_tri_it == context->config.end()) {
            invalid("native config is missing J_GAMMA_FROM_TRI");
        }
        // The codes only exist on the tagged AOT arm, and only TRIDIR writes an
        // output plane this reduction understands.  Anything else keeps the
        // triangle sweep, which is a different-but-valid formulation.
        const bool gamma_from_codes = direct_digit_j &&
            gamma_tri_it->second.value == "0" &&
            (compute & INT8DFK_JK_WITH_K) && aot_tagged_k &&
            context->g1_tridir;
        const uint64_t direct_j_partial_elements = direct_digit_j &&
            !gamma_from_codes
            ? checked_mul(
                checked_mul(static_cast<uint64_t>(nspin),
                            static_cast<uint64_t>(context->nao),
                            "direct digit J spin rows"),
                static_cast<uint64_t>(context->naux),
                "direct digit J partials")
            : 0;
        const uint64_t parallel_j_scratch_elements = direct_digit_j
            ? checked_add(
                checked_mul(2, static_cast<uint64_t>(context->naux),
                            "parallel J gamma reserve"),
                direct_j_partial_elements, "parallel J scratch elements")
            : 0;
        // The persistent J workspace is otherwise idle while the AOT K arm
        // uses its larger dynamic workspace.  Put direct J on the decode stream
        // only when that independent workspace is large enough; this overlaps
        // J with G1/G2 without adding an allocation or sharing mutable scratch.
        const bool parallel_direct_j_workspace = direct_digit_j && aot_tagged_k &&
            (compute & INT8DFK_JK_WITH_K) &&
            checked_mul(parallel_j_scratch_elements, sizeof(double),
                        "parallel J scratch bytes") <=
                context->dense_jk_scratch_capacity_bytes;
        const bool direct_triangle_consumption = direct_digit_j ||
            (aot_tagged_k && context->g1_tridir);
        const bool resident_blocked_scales = direct_triangle_consumption &&
            context->dense_b_digit_scales_direct != nullptr &&
            context->dense_b_digit_scales_direct_block > 0 &&
            context->dense_b_digit_scales_direct_block ==
                context->g1_l_block;


        const bool k_only_lblock = !(compute & INT8DFK_JK_WITH_J) &&
            (compute & INT8DFK_JK_WITH_K) && aot_tagged_k &&
            context->g1_tridir;
        const bool lblock_active = context->lblock_count > 0 &&
            zc32_storage && context->g1_tridir &&
            (gamma_from_codes || k_only_lblock) && direct_triangle_consumption &&
            context->dense_b_digits == nullptr &&
            (!disk_storage || context->lblock_disk_bytes > 0) &&
            context->lblock_span > 0 &&
            context->g1_l_block == static_cast<int>(context->lblock_span);

        const auto lblock_batch_it =
            context->config_find("INT8_NATIVE_LBLOCK_BATCH_CONSUMERS");
        if (lblock_batch_it == context->config.end()) {
            invalid("native config is missing "
                    "INT8_NATIVE_LBLOCK_BATCH_CONSUMERS");
        }
        const bool lblock_consumer_batch_requested =
            lblock_batch_it->second.value == "1";
        int8dfk::native::LBlockBatchPlan lblock_consumer_batch_plan;
        bool lblock_consumer_batch_active = false;
        if (!lblock_consumer_batch_requested) {
            context->lblock_consumer_batch_last_status = "disabled";
        } else if (!lblock_active) {
            context->lblock_consumer_batch_last_status = "lblock_inactive";
        } else if (context->lblock_resident) {
            // This knob owns repeated host payload traffic.  Resident/devcomp
            // batching is a separate optimization and must not contaminate its
            // A/B receipt.
            context->lblock_consumer_batch_last_status =
                "non_stream_lblock";
        } else if (!context->g1_b_direct || g1_b_ell_arm) {
            // BELL materializes n*5*njp*kp bytes per consumer.  Caching it can
            // exceed the L-block ring itself, so the bounded-cache scheduler
            // deliberately requires direct B gather.
            context->lblock_consumer_batch_last_status =
                "b_ell_unbounded_cache";
        } else if (capture_runtime_g1) {
            context->lblock_consumer_batch_last_status =
                "runtime_capture";
        } else {
            if (!context->last_k_shape_plan_valid) {
                invalid_state(
                    "L-block batching has no common K-call shape plan");
            }
            lblock_consumer_batch_plan =
                int8dfk::native::make_lblock_batch_plan(
                    k_call_shape_plan, gamma_from_codes,
                    !resident_blocked_scales);
            if (lblock_consumer_batch_plan.consumers.size() <= 1) {
                context->lblock_consumer_batch_last_status =
                    "single_consumer";
            } else {
                lblock_consumer_batch_active = true;
                context->lblock_consumer_batch_last_status = "active";
            }
        }

        if (!context->dense_b_mu_p_r && !compact_storage) {
            invalid_state("dense B resident storage is missing");
        }
        const uint64_t nao2_u64 = checked_mul(
            static_cast<uint64_t>(context->nao),
            static_cast<uint64_t>(context->nao), "JK nao^2");
        const uint64_t pair_count = checked_mul(
            static_cast<uint64_t>(context->nao),
            static_cast<uint64_t>(context->nao + 1), "JK triangular AO pairs") / 2;
        const uint64_t gamma_elements = (compute & INT8DFK_JK_WITH_J)
            ? checked_mul(static_cast<uint64_t>(nspin),
                          static_cast<uint64_t>(context->naux), "JK gamma") : 0;
        uint64_t work_elements = 0;
        if (compute & INT8DFK_JK_WITH_J) {
            if (direct_digit_j) {
                work_elements = direct_j_partial_elements;
            } else {
                work_elements = triangle_storage
                ? checked_mul(checked_mul(2, static_cast<uint64_t>(nspin),
                                          "JK triangular J spin buffers"),
                              pair_count, "JK triangular J work")
                : digit_storage
                    ? checked_mul(static_cast<uint64_t>(context->naux),
                                  static_cast<uint64_t>(context->nao),
                                  "JK decoded J-partial work")
                : checked_mul(static_cast<uint64_t>(context->naux),
                              static_cast<uint64_t>(context->nao),
                              "JK J-partial work");
            }
        }
        if (compute & INT8DFK_JK_WITH_K) {
            if (zero_occupation_k) {
                // An explicit empty positive-column selection has K=0 and
                // needs no DF decode or contraction workspace.
            } else if (tagged_fast_k) {
                // Chunked calls size for one chunk, not the whole rank: the
                // AOT output codes are `5 * naop * pad128(naux * pad16(cols))`
                // bytes, which at an initial-guess rank would be gigabytes.
                // `aot_columns` already carries both chunk sources -- the
                // factored-density cap and the fixed code-block ceiling.


                const int max_occupied = std::min(
                    aot_columns, std::max(occupied[0], occupied[1]));
                if (aot_tagged_k) {
                    if (!context->last_k_shape_plan_valid ||
                            k_call_shape_plan.consumers.empty()) {
                        invalid_state(
                            "AOT K workspace has no common shape plan");
                    }
                    if (lblock_consumer_batch_active) {
                        // `work` follows a 2*naux double reserve and therefore
                        // is only 16-byte aligned.  The plan is relative to a
                        // 256-byte-aligned base; reserve the worst-case prefix.
                        const uint64_t aot_bytes = checked_add(
                            lblock_consumer_batch_plan.total_bytes, 255,
                            "L-block consumer-batch base alignment");
                        work_elements = std::max(
                            work_elements,
                            (aot_bytes + sizeof(double) - 1) /
                                sizeof(double));
                        context->lblock_consumer_batch_scratch_high_water_bytes =
                            std::max(
                                context->lblock_consumer_batch_scratch_high_water_bytes,
                                aot_bytes);
                        context->lblock_consumer_batch_state_high_water_bytes =
                            std::max(
                                context->lblock_consumer_batch_state_high_water_bytes,
                                lblock_consumer_batch_plan.consumer_state_bytes);
                    } else {
                    const uint64_t njp = static_cast<uint64_t>(
                        k_call_shape_plan.max_njp);
                    const uint64_t naop = static_cast<uint64_t>(
                        k_call_shape_plan.naop);
                    const uint64_t ncol = static_cast<uint64_t>(
                        k_call_shape_plan.max_ncol);
                    const uint64_t auxiliary_span = static_cast<uint64_t>(
                        k_call_shape_plan.l_span);
                    const uint64_t output_kp = static_cast<uint64_t>(
                        k_call_shape_plan.max_output_kp);
                    auto align_16 = [](uint64_t value) {
                        return (value + 15) & ~UINT64_C(15);
                    };
                    auto align_256 = [](uint64_t value) {
                        return (value + 255) & ~UINT64_C(255);
                    };
                    uint64_t aot_bytes = checked_mul(
                        checked_mul(5, njp, "AOT MO digit planes"),
                        static_cast<uint64_t>(context->g1_b_nu
                            ? context->g1_b_nu : context->g1_kp),
                        "AOT MO digit bytes");
                    aot_bytes = align_16(aot_bytes);
                    aot_bytes = checked_add(
                        aot_bytes, align_16(njp * sizeof(double)),
                        "AOT MO scale scratch");
                    aot_bytes = checked_add(
                        aot_bytes, align_16(naop * sizeof(double)),
                        "AOT output base scratch");
                    aot_bytes = checked_add(
                        aot_bytes, align_16(sizeof(double)),
                        "AOT coefficient norm scratch");
                    if (context->g1_l_block > 0 &&
                            !resident_blocked_scales) {
                        aot_bytes = checked_add(
                            aot_bytes,
                            align_16(checked_mul(
                                checked_mul(
                                    static_cast<uint64_t>(context->nao),
                                    auxiliary_span,
                                    "AOT G1 block scale elements"),
                                sizeof(double),
                                "AOT G1 block scale bytes")),
                            "AOT G1 block scale scratch");
                    }
                    // G1 writes and G2 reads 128-byte code sectors.  The
                    // metadata prefix used to leave this plane at +16 mod 256,
                    // forcing every full-sector access across a boundary.
                    // `work` itself follows a 2*naux double prefix and is not
                    // necessarily 256-byte aligned.  Execution aligns the
                    // absolute cursor, so reserve its worst-case adjustment.
                    aot_bytes = checked_add(
                        aot_bytes, 255,
                        "AOT output-code base alignment reserve");
                    aot_bytes = align_256(aot_bytes);
                    aot_bytes = checked_add(
                        aot_bytes,
                        checked_mul(
                            checked_mul(5, naop, "AOT output code rows"),
                            output_kp, "AOT output code bytes"),
                        "AOT fused64 call scratch");
                    // The tail is reused sequentially by deterministic gamma
                    // partials and the G2 digit-block bitmap.  Gamma groups AO
                    // rows by eight, matching sm100.cu; no two users overlap.
                    uint64_t aot_tail_bytes = align_16(checked_mul(
                        naop / 64, output_kp / 64,
                        "AOT G2 nonzero mask bytes"));
                    if (gamma_from_codes) {
                        constexpr uint64_t gamma_rows_per_group = 8;
                        const uint64_t gamma_groups =
                            (static_cast<uint64_t>(context->nao) +
                             gamma_rows_per_group - 1) /
                            gamma_rows_per_group;
                        const uint64_t gamma_partial_bytes = align_16(
                            checked_mul(
                                checked_mul(
                                    gamma_groups, auxiliary_span,
                                    "AOT gamma partial elements"),
                                sizeof(double),
                                "AOT gamma partial bytes"));
                        aot_tail_bytes = std::max(
                            aot_tail_bytes, gamma_partial_bytes);
                        const uint64_t gamma_weight_bytes = align_16(
                            checked_mul(
                                checked_mul(
                                    static_cast<uint64_t>(context->nao),
                                    ncol, "AOT gamma weight elements"),
                                sizeof(double),
                                "AOT gamma weight bytes"));
                        aot_tail_bytes = checked_add(
                            gamma_weight_bytes, aot_tail_bytes,
                            "AOT gamma weights plus shared tail");
                    }
                    aot_bytes = checked_add(
                        aot_bytes, aot_tail_bytes,
                        "AOT gamma/G2 tail scratch");
                    work_elements = std::max(
                        work_elements, (aot_bytes + sizeof(double) - 1) /
                            sizeof(double));
                    }
                } else {
                    const uint64_t tagged_work = checked_mul(
                        checked_mul(static_cast<uint64_t>(context->naux),
                                    static_cast<uint64_t>(context->nao),
                                    "JK tagged P*N work"),
                        static_cast<uint64_t>(max_occupied),
                        "JK tagged occupied work");
                    work_elements = std::max(work_elements, tagged_work);
                }
            } else {
                const uint64_t direct_work = checked_mul(
                    static_cast<uint64_t>(context->naux), nao2_u64,
                    "JK direct K work");
                work_elements = std::max(work_elements, direct_work);
            }
        }
        uint64_t scratch_elements = gamma_elements;
        if (work_elements) {
            const uint64_t work_offset = checked_mul(
                2, static_cast<uint64_t>(context->naux), "JK work offset");
            const uint64_t work_footprint = work_offset + work_elements;
            if (work_footprint < work_offset) invalid("JK scratch size overflows uint64");
            scratch_elements = std::max(scratch_elements, work_footprint);
        }
        const uint64_t scratch = checked_mul(
            scratch_elements, sizeof(double), "JK scratch bytes");
        // A separate K allocation is also required: if K fits in the same
        // persistent buffer, J and K would race even though J itself fits.

        // gamma off the codes makes J *depend* on G1, so the two serialise --
        // that is the price of legacy's formulation, and it is why legacy fuses
        // its J2 into the K block loop rather than running J beside it.
        const bool parallel_direct_j = parallel_direct_j_workspace &&
            !gamma_from_codes &&
            scratch > context->dense_jk_scratch_capacity_bytes;

        double* pending_scratch_allocation = nullptr;
        double* transient_prepack = nullptr;
        double* transient_tagged_scratch = nullptr;
        int8_t* transient_b_ell = nullptr;
        int8_t* transient_digits = nullptr;
        uint8_t* transient_encoded_digits = nullptr;
        double* transient_digit_scales = nullptr;
        double* transient_direct_digit_scales = nullptr;
        const int8_t* direct_triangle_digits = direct_triangle_consumption &&
                !zc32_storage &&
                !external_digit_storage
            ? context->dense_b_digits : nullptr;
        const double* direct_triangle_scales =
            context->dense_b_digit_scales_direct;
        bool direct_triangle_wait_decode = false;
        uint64_t codec_call_launches = 0;
        uint64_t direct_prepare_launches = 0;
        bool trim_after_completion = false;
        try {
            // Keep the transient selection inside the common failure cleanup.
            // All shape/AOT decisions above are allocation-free for this
            // buffer, so a strict manifest miss cannot leak it.
            if (!selected_columns_host.empty()) {
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&selected_columns_device),
                               selected_columns_host.size() * sizeof(int),
                               context->memory_pool, context->compute_stream),
                           "cudaMallocFromPoolAsync(noncanonical column selection)");
                cuda_check(cudaMemcpyAsync(
                               selected_columns_device,
                               selected_columns_host.data(),
                               selected_columns_host.size() * sizeof(int),
                               cudaMemcpyHostToDevice, context->compute_stream),
                           "cudaMemcpyAsync(noncanonical column selection)");
            }
            const double* b_mu_p_r = context->dense_b_mu_p_r;
            const bool needs_full_decode = !b_mu_p_r &&
                (((compute & INT8DFK_JK_WITH_K) && !zero_occupation_k &&
                  !aot_tagged_k) ||
                 ((compute & INT8DFK_JK_WITH_J) && digit_storage &&
                  !direct_digit_j));
            const bool needs_direct_prepare = direct_triangle_consumption &&
                (zc32_storage || external_digit_storage);
            const bool needs_decode = needs_full_decode || needs_direct_prepare;
            if (needs_decode) {
                const uint64_t prepack_elements = checked_mul(
                    static_cast<uint64_t>(context->naux), nao2_u64,
                    "transient B prepack elements");
                const uint64_t prepack_bytes = checked_mul(
                    prepack_elements, sizeof(double), "transient B prepack bytes");
                if (needs_full_decode) {
                    cuda_check(cudaMallocFromPoolAsync(
                                   reinterpret_cast<void**>(
                                       &transient_prepack),
                                   prepack_bytes, context->memory_pool,
                                   context->decode_stream),
                               "cudaMallocFromPoolAsync(transient B prepack)");
                }
                const int8_t* decode_digits = context->dense_b_digits;
                const double* decode_scales = context->dense_b_digit_scales;
                const uint8_t* encoded_digits = zc32_storage
                    ? reinterpret_cast<const uint8_t*>(context->dense_b_digits)
                    : nullptr;
                if (external_digit_storage) {
                    if (lblock_active) {

                    } else if (zc32_storage) {
                        cuda_check(cudaMallocFromPoolAsync(
                                       reinterpret_cast<void**>(
                                           &transient_encoded_digits),
                                       context->dense_b_digits_encoded_bytes,
                                       context->memory_pool,
                                       context->decode_stream),
                                   "cudaMallocFromPoolAsync(streamed ZC32 digits)");
                    } else {
                        cuda_check(cudaMallocFromPoolAsync(
                                       reinterpret_cast<void**>(&transient_digits),
                                       context->dense_b_digits_host_bytes,
                                       context->memory_pool,
                                       context->decode_stream),
                                   "cudaMallocFromPoolAsync(streamed B digits)");
                    }
                    if (!lblock_active && zc32_storage &&
                            context->dense_b_digits_device_bytes) {
                        cuda_check(cudaMemcpyAsync(
                                       transient_encoded_digits,
                                       context->dense_b_digits,
                                       context->dense_b_digits_device_bytes,
                                       cudaMemcpyDeviceToDevice,
                                       context->decode_stream),
                                   "cudaMemcpyAsync(hybrid ZC32 device prefix)");
                    }
                    if (!lblock_active && context->dense_b_digits_host_bytes) {
                        void* destination = zc32_storage
                            ? static_cast<void*>(transient_encoded_digits +
                                  context->dense_b_digits_device_bytes)
                            : static_cast<void*>(transient_digits);
                        cuda_check(cudaMemcpyAsync(
                                       destination,
                                       context->dense_b_digits_host,
                                       context->dense_b_digits_host_bytes,
                                       cudaMemcpyHostToDevice,
                                       context->decode_stream),
                                   "cudaMemcpyAsync(streamed B digits)");
                    }
                    if (!lblock_active) {
                        const uint64_t scale_storage_bytes = checked_mul(
                            checked_mul(static_cast<uint64_t>(context->naux),
                                        static_cast<uint64_t>(context->nao),
                                        "streamed scale elements"),
                            sizeof(double), "streamed scale bytes");
                        if (!context->dense_b_digit_scales) {
                            cuda_check(cudaMallocFromPoolAsync(
                                           reinterpret_cast<void**>(
                                               &transient_digit_scales),
                                           scale_storage_bytes,
                                           context->memory_pool,
                                           context->decode_stream),
                                       "cudaMallocFromPoolAsync(streamed B scales)");
                        }
                        if (context->dense_b_digit_scales_host_bytes) {
                            cuda_check(cudaMemcpyAsync(
                                           transient_digit_scales,
                                           context->dense_b_digit_scales_host,
                                           context->dense_b_digit_scales_host_bytes,
                                           cudaMemcpyHostToDevice,
                                           context->decode_stream),
                                       "cudaMemcpyAsync(streamed B scales)");
                        }
                        if (disk_storage) {
                            stage_disk_storage(context,
                                               transient_encoded_digits,
                                               transient_digit_scales);
                        }
                    }
                    if (lblock_active) {
                        encoded_digits = nullptr;
                    } else if (zc32_storage) {
                        encoded_digits = transient_encoded_digits;
                    } else {
                        decode_digits = transient_digits;
                    }
                    decode_scales = transient_digit_scales
                        ? transient_digit_scales : context->dense_b_digit_scales;
                    if (!lblock_active) {
                        ++context->digit_upload_calls;
                        context->digit_upload_bytes = std::max(
                            context->digit_upload_bytes,
                            context->dense_b_digits_host_bytes +
                                context->dense_b_digit_scales_host_bytes +
                                context->disk_payload_bytes);
                    }
                }
                cuda_check(cudaStreamWaitEvent(context->decode_stream, event.ready, 0),
                           "cudaStreamWaitEvent(decode <- caller)");
                if (needs_full_decode && !decode_scales) {
                    if (!context->dense_b_digit_scales_direct) {
                        invalid_state("resident digit scales are missing");
                    }
                    const uint64_t scale_storage_bytes = checked_mul(
                        checked_mul(static_cast<uint64_t>(context->naux),
                                    static_cast<uint64_t>(context->nao),
                                    "fallback scale elements"),
                        sizeof(double), "fallback scale bytes");
                    cuda_check(cudaMallocFromPoolAsync(
                                   reinterpret_cast<void**>(
                                       &transient_digit_scales),
                                   scale_storage_bytes, context->memory_pool,
                                   context->decode_stream),
                               "cudaMallocFromPoolAsync(fallback p-major scales)");
                    const int scale_status =
                        int8dfk_sm100_untranspose_digit_scales(
                            reinterpret_cast<uint64_t>(context->decode_stream),
                            context->dense_b_digit_scales_direct,
                            transient_digit_scales, context->naux,
                            context->nao,
                            context->dense_b_digit_scales_direct_block);
                    cuda_check(static_cast<cudaError_t>(scale_status),
                               "sm100 reconstruct p-major digit scales");
                    decode_scales = transient_digit_scales;
                    ++direct_prepare_launches;
                }
                if (context->lblock_count > 0 && !lblock_active) {
                    materialize_lblock_digits(context, &transient_digits);
                    decode_digits = transient_digits;
                }
                if (zc32_storage && !lblock_active &&
                        context->lblock_count == 0) {
                    cuda_check(cudaMallocFromPoolAsync(
                                   reinterpret_cast<void**>(&transient_digits),
                                   context->dense_b_digits_raw_bytes,
                                   context->memory_pool, context->decode_stream),
                               "cudaMallocFromPoolAsync(ZC32 decoded digits)");
                    const auto mode_it = context->config_find("INT8_ZC32_KERNEL");
                    if (mode_it == context->config.end()) {
                        invalid("native config is missing INT8_ZC32_KERNEL");
                    }
                    const int zc32_mode = mode_it->second.value == "v1" ? 0 :
                        mode_it->second.value == "v4" ? 1 : 2;
                    const int zc32_status = int8dfk_sm100_zc32_decode(
                        reinterpret_cast<uint64_t>(context->decode_stream),
                        encoded_digits, context->dense_b_digits_encoded_bytes,
                        reinterpret_cast<uint8_t*>(transient_digits),
                        context->dense_b_digits_raw_bytes, zc32_mode);
                    cuda_check(static_cast<cudaError_t>(zc32_status),
                               "sm100 ZC32 decode digits");
                    decode_digits = transient_digits;
                    ++context->zc32_decode_calls;
                    codec_call_launches += zc32_mode == 2 ? 2 : 1;
                }
                if (direct_triangle_consumption) {
                    direct_triangle_digits = lblock_active ? nullptr
                                                          : decode_digits;
                    if (!direct_triangle_scales) {
                        // Whole-blob compressed/hybrid tiers do not retain a
                        // direct scale plane, so make their unblocked transient
                        // exactly as before.  L-block tiers already own the
                        // final block-major plane and bypass this whole path.
                        const uint64_t streamed_naux_pad =
                            static_cast<uint64_t>(
                                int8dfk::native::align_kernel_width(
                                    static_cast<int>(context->naux),
                                    int8dfk::native::kKernelAoAlignment,
                                    "direct streamed scale width exceeds int32"));
                        const uint64_t scale_storage_bytes = checked_mul(
                            checked_mul(streamed_naux_pad,
                                        static_cast<uint64_t>(context->nao),
                                        "direct streamed scale elements"),
                            sizeof(double), "direct streamed scale bytes");
                        cuda_check(cudaMallocFromPoolAsync(
                                       reinterpret_cast<void**>(
                                           &transient_direct_digit_scales),
                                       scale_storage_bytes,
                                       context->memory_pool,
                                       context->decode_stream),
                                   "cudaMallocFromPoolAsync(direct streamed scales)");
                        const int transpose_status =
                            int8dfk_sm100_transpose_digit_scales(
                                reinterpret_cast<uint64_t>(
                                    context->decode_stream),
                                decode_scales, transient_direct_digit_scales,
                                context->naux, context->nao, 0);
                        cuda_check(static_cast<cudaError_t>(transpose_status),
                                   "sm100 transpose streamed digit scales");
                        direct_triangle_scales =
                            transient_direct_digit_scales;
                        ++direct_prepare_launches;
                    }
                    direct_triangle_wait_decode = true;
                    if (transient_digit_scales) {
                        cuda_check(cudaFreeAsync(
                                       transient_digit_scales,
                                       context->decode_stream),
                                   "cudaFreeAsync(streamed direct source scales)");
                        transient_digit_scales = nullptr;
                        trim_after_completion = true;
                    }
                } else {
                    const int expand_status = digit_storage
                        ? int8dfk_sm100_expand_b_digits(
                            reinterpret_cast<uint64_t>(context->decode_stream),
                            decode_digits, decode_scales,
                            transient_prepack, context->naux, context->nao)
                        : int8dfk_sm100_expand_b_triangle(
                            reinterpret_cast<uint64_t>(context->decode_stream),
                            context->dense_b_triangle, transient_prepack,
                            context->naux, context->nao);
                    cuda_check(static_cast<cudaError_t>(expand_status),
                               digit_storage ? "sm100 decode B digits" :
                                               "sm100 expand B triangle");
                    if (transient_digit_scales) {
                        cuda_check(cudaFreeAsync(
                                       transient_digit_scales,
                                       context->decode_stream),
                                   "cudaFreeAsync(streamed B scales)");
                        transient_digit_scales = nullptr;
                        trim_after_completion = true;
                    }
                    if (transient_digits) {
                        cuda_check(cudaFreeAsync(transient_digits,
                                                 context->decode_stream),
                                   "cudaFreeAsync(streamed B digits)");
                        transient_digits = nullptr;
                        trim_after_completion = true;
                    }
                    b_mu_p_r = transient_prepack;
                    if (digit_storage) {
                        ++context->digit_decode_calls;
                        context->digit_decode_bytes = std::max(
                            context->digit_decode_bytes, prepack_bytes);
                    } else {
                        ++context->triangle_expand_calls;
                        context->triangle_expand_bytes = std::max(
                            context->triangle_expand_bytes, prepack_bytes);
                    }
                }
                if (transient_encoded_digits) {
                    cuda_check(cudaFreeAsync(transient_encoded_digits,
                                             context->decode_stream),
                               "cudaFreeAsync(streamed ZC32 digits)");
                    transient_encoded_digits = nullptr;
                    trim_after_completion = true;
                }
                cuda_check(cudaEventRecord(event.decoded, context->decode_stream),
                           "cudaEventRecord(B decoded)");
            }
            const bool needs_persistent_scratch =
                scratch <= context->dense_jk_scratch_capacity_bytes ||
                parallel_direct_j;
            if (needs_persistent_scratch && !context->dense_jk_scratch) {
                if (!context->dense_jk_scratch_capacity_bytes) {
                    invalid_state("context-owned JK scratch capacity is missing");
                }
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(
                                   &context->dense_jk_scratch),
                               context->dense_jk_scratch_capacity_bytes,
                               context->memory_pool, context->compute_stream),
                           "cudaMallocFromPoolAsync(lazy JK scratch)");
                context->dense_jk_scratch_bytes =
                    context->dense_jk_scratch_capacity_bytes;
                context->persistent_bytes = checked_add(
                    context->persistent_bytes,
                    context->dense_jk_scratch_bytes,
                    "lazy JK persistent bytes");
            }
            if (tagged_fast_k && context->dense_direct_scratch &&
                    scratch <= context->dense_jk_scratch_bytes) {
                cuda_check(cudaFreeAsync(context->dense_direct_scratch,
                                         context->compute_stream),
                           "cudaFreeAsync(direct scratch at tagged transition)");
                context->dense_direct_scratch = nullptr;
                context->dense_direct_scratch_bytes = 0;
                trim_after_completion = true;
            }
            double* scratch_base = context->dense_jk_scratch;
            if (scratch > context->dense_jk_scratch_bytes) {
                if (compact_storage && tagged_fast_k && !aot_tagged_k) {
                    cuda_check(cudaMallocFromPoolAsync(
                                   reinterpret_cast<void**>(&transient_tagged_scratch),
                                   scratch, context->memory_pool,
                                   context->compute_stream),
                               "cudaMallocFromPoolAsync(transient tagged-K scratch)");
                    scratch_base = transient_tagged_scratch;
                    ++context->transient_scratch_calls;
                    context->transient_scratch_high_water_bytes = std::max(
                        context->transient_scratch_high_water_bytes, scratch);
                } else {
                    if (context->dense_direct_scratch_bytes < scratch) {
                        if (context->dense_direct_scratch) {
                            cuda_check(cudaFreeAsync(context->dense_direct_scratch,
                                                     context->compute_stream),
                                       "cudaFreeAsync(replaced direct scratch)");
                            context->dense_direct_scratch = nullptr;
                            context->dense_direct_scratch_bytes = 0;
                            trim_after_completion = true;
                        }
                        cuda_check(cudaMallocFromPoolAsync(
                                       reinterpret_cast<void**>(&pending_scratch_allocation),
                                       scratch, context->memory_pool,
                                       context->compute_stream),
                                   "cudaMallocFromPoolAsync(dynamic direct-K scratch)");
                        context->dense_direct_scratch = pending_scratch_allocation;
                        context->dense_direct_scratch_bytes = scratch;
                        pending_scratch_allocation = nullptr;
                        ++context->transient_scratch_calls;
                        context->transient_scratch_high_water_bytes = std::max(
                            context->transient_scratch_high_water_bytes, scratch);
                    }
                    scratch_base = context->dense_direct_scratch;
                }
            }
            context->scratch_high_water_bytes = std::max(
                context->scratch_high_water_bytes, scratch);
            auto* gamma = parallel_direct_j
                ? context->dense_jk_scratch : scratch_base;
            // Reserve two-spin gamma space so K work has one stable address for
            // every RHF/UHF and J-only/K-only call queued on the context stream.
            auto* work = gamma + 2 * context->naux;
            if (parallel_direct_j) {
                // K owns scratch_base; J owns the smaller persistent region.
                work = scratch_base + 2 * context->naux;
            }
            auto* direct_j_work = parallel_direct_j
                ? context->dense_jk_scratch + 2 * context->naux : work;
            const auto* dm = reinterpret_cast<const double*>(request->dm.data);
            auto* vj = reinterpret_cast<double*>(request->vj.data);
            auto* vk = reinterpret_cast<double*>(request->vk.data);
            // Rank-1 boundary.  The stored digits encode `A~ = A/(w_mu w_nu)`,
            // so the engine must see `dm~ = W dm W` and `C~ = W C`, and its
            // output comes back as `W K~ W` / `W J~ W`
            // (`int8_scf/engine.py:100-126`).  Scratch is context-owned: this
            // runs once per call and a per-call alloc would serialise the pool.
            const double* symscale_w = context->symscale_w;
            if (symscale_w) {
                const uint64_t dm_bytes = checked_mul(
                    checked_mul(nspin, nao2_u64, "symscale dm elements"),
                    sizeof(double), "symscale dm bytes");
                if (dm_bytes > context->symscale_scratch_bytes) {
                    if (context->symscale_dm) {
                        cuda_check(cudaFreeAsync(context->symscale_dm,
                                                 context->compute_stream),
                                   "cudaFreeAsync(symscale dm resize)");
                        context->symscale_dm = nullptr;
                    }
                    if (context->symscale_coeff) {
                        cuda_check(cudaFreeAsync(context->symscale_coeff,
                                                 context->compute_stream),
                                   "cudaFreeAsync(symscale coefficients resize)");
                        context->symscale_coeff = nullptr;
                    }
                    cuda_check(cudaMallocFromPoolAsync(
                                   reinterpret_cast<void**>(&context->symscale_dm),
                                   dm_bytes, context->memory_pool,
                                   context->compute_stream),
                               "cudaMallocFromPoolAsync(symscale dm)");
                    cuda_check(cudaMallocFromPoolAsync(
                                   reinterpret_cast<void**>(&context->symscale_coeff),
                                   dm_bytes, context->memory_pool,
                                   context->compute_stream),
                               "cudaMallocFromPoolAsync(symscale coefficients)");
                    context->symscale_scratch_bytes = dm_bytes;
                }
                const int apply_status = int8dfk_sm100_symscale_apply_2d(
                    reinterpret_cast<uint64_t>(context->compute_stream), dm,
                    symscale_w, context->symscale_dm,
                    static_cast<int64_t>(nspin),
                    static_cast<int64_t>(context->nao));
                cuda_check(static_cast<cudaError_t>(apply_status),
                           "sm100 symscale dm");
                dm = context->symscale_dm;
                cuda_check(cudaEventRecord(event.inputs, context->compute_stream),
                           "cudaEventRecord(symscale inputs)");
            }
            const int n = static_cast<int>(context->nao);
            const int p = static_cast<int>(context->naux);
            const int s_count = static_cast<int>(nspin);
            const int n2 = static_cast<int>(nao2_u64);
            const int pn = p * n;
            constexpr double alpha = 1.0;
            constexpr double beta = 0.0;
            uint64_t call_launches = (transient_prepack ? 1 : 0) +
                codec_call_launches + direct_prepare_launches;

            const bool runtime_cublas_needed =
                ((compute & INT8DFK_JK_WITH_J) &&
                 !gamma_from_codes && !direct_digit_j) ||
                ((compute & INT8DFK_JK_WITH_K) && !zero_occupation_k &&
                 !aot_tagged_k);
            if (runtime_cublas_needed) context->ensure_cublas_handle();

            if (compute & INT8DFK_JK_WITH_J) {
                if (context->dense_b) {
                    // Small shapes retain the second layout because two GEMMs
                    // are measurably faster than reduction kernels there.
                    cublas_check(cublasDgemm(
                        context->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        p, s_count, n2, &alpha, context->dense_b, n2,
                        dm, n2, &beta, gamma, p), "cublasDgemm(J gamma)");
                    cublas_check(cublasDgemm(
                        context->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        n2, s_count, p, &alpha, context->dense_b, n2,
                        gamma, p, &beta, vj, n2), "cublasDgemm(J output)");
                    call_launches += 2;
                    context->last_j_kernel = "dense_df_2gemm_v2";
                } else if (gamma_from_codes) {
                    // Deferred: G1 has not run yet, so there is no gamma to
                    // contract.  Only clear the accumulator the G1 reduction
                    // will `atomicAdd` into; the output half runs after K.
                    cuda_check(cudaMemsetAsync(
                                   gamma, 0,
                                   static_cast<size_t>(s_count) *
                                       context->naux * sizeof(double),
                                   context->compute_stream),
                               "cudaMemsetAsync(J gamma off codes)");
                    ++call_launches;
                } else if (direct_digit_j) {
                    if (!direct_triangle_digits || !direct_triangle_scales) {
                        invalid_state("direct digit J operands are missing");
                    }
                    cudaStream_t j_stream = context->compute_stream;
                    if (parallel_direct_j) {
                        j_stream = context->decode_stream;
                        if (!direct_triangle_wait_decode) {
                            cuda_check(cudaStreamWaitEvent(
                                           j_stream, event.ready, 0),
                                       "cudaStreamWaitEvent(J <- caller)");
                        }
                        if (context->symscale_w) {
                            cuda_check(cudaStreamWaitEvent(
                                           j_stream, event.inputs, 0),
                                       "cudaStreamWaitEvent(J <- symscale dm)");
                        }
                    } else if (direct_triangle_wait_decode) {
                        cuda_check(cudaStreamWaitEvent(
                                       context->compute_stream,
                                       event.decoded, 0),
                                   "cudaStreamWaitEvent(compute <- direct digits)");
                    }
                    const int digit_j_status = int8dfk_sm100_digit_j(
                        reinterpret_cast<uint64_t>(j_stream),
                        direct_triangle_digits, direct_triangle_scales,
                        dm, direct_j_work, gamma, vj, p, n, s_count,
                        context->g1_l_block,
                        resident_blocked_scales
                            ? context->dense_b_digit_scales_direct_block : 0,
                        context->solve_pair_rank,
                        static_cast<int64_t>(context->solve_pair_count));
                    cuda_check(static_cast<cudaError_t>(digit_j_status),
                               "sm100 direct digit J");
                    if (parallel_direct_j) {
                        cuda_check(cudaEventRecord(event.j_done, j_stream),
                                   "cudaEventRecord(parallel J done)");
                        ++context->j_k_overlap_calls;
                    }
                    call_launches += 3;
                    context->last_j_kernel =
                        context->dense_b_digits != nullptr &&
                                host_digit_storage && disk_storage &&
                                zc32_storage
                            ? "hybrid_pinned_disk_zc32_direct_j_v1"
                        : hybrid_digit_storage && disk_storage && zc32_storage
                            ? "hybrid_disk_zc32_direct_j_v1"
                        : host_digit_storage && disk_storage && zc32_storage
                            ? "pinned_disk_zc32_direct_j_v1"
                        : disk_storage && zc32_storage
                            ? "disk_zc32_direct_j_v1"
                        : hybrid_digit_storage && zc32_storage
                            ? "hybrid_zc32_direct_j_v1"
                        : host_digit_storage && zc32_storage
                            ? "pinned_zc32_direct_j_v1"
                        : zc32_storage ? "zc32_direct_j_v1"
                                      : "digit_direct_triangle_j_v1";
                    context->last_j_gamma = "triangle";
                } else if (digit_storage) {
                    cuda_check(cudaStreamWaitEvent(context->compute_stream,
                                                   event.decoded, 0),
                               "cudaStreamWaitEvent(compute <- digit decode)");
                    for (int spin = 0; spin < s_count; ++spin) {
                        const double* dm_spin = dm + static_cast<int64_t>(spin) * n2;
                        double* gamma_spin = gamma + static_cast<int64_t>(spin) * p;
                        double* vj_spin = vj + static_cast<int64_t>(spin) * n2;
                        // Each AO row is a [P,r] row-major matrix, equivalently
                        // [r,P] column-major.  Batched products form one [mu,P]
                        // partial array without materializing another B layout.
                        cublas_check(cublasDgemmStridedBatched(
                            context->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            1, p, n, &alpha,
                            dm_spin, 1, n,
                            b_mu_p_r, n, static_cast<long long>(pn),
                            &beta, work, 1, p, n),
                            "cublasDgemmStridedBatched(decoded J partial)");
                        const int reduce_status = int8dfk_sm100_reduce_j_gamma(
                            reinterpret_cast<uint64_t>(context->compute_stream),
                            work, gamma_spin, p, n);
                        cuda_check(static_cast<cudaError_t>(reduce_status),
                                   "sm100 reduce decoded J gamma");
                        // B[mu,P,nu] * gamma[P] emits one contiguous AO row per
                        // batch and reuses the decoded K operand directly.
                        cublas_check(cublasDgemmStridedBatched(
                            context->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            n, 1, p, &alpha,
                            b_mu_p_r, n, static_cast<long long>(pn),
                            gamma_spin, p, 0,
                            &beta, vj_spin, n, n, n),
                            "cublasDgemmStridedBatched(decoded J output)");
                    }
                    call_launches += 3 * static_cast<uint64_t>(s_count);
                    context->last_j_kernel =
                        context->dense_b_digits != nullptr &&
                                host_digit_storage && disk_storage &&
                                zc32_storage
                            ? "hybrid_pinned_disk_zc32_read_decode_j_v1"
                        : hybrid_digit_storage && disk_storage && zc32_storage
                            ? "hybrid_disk_zc32_read_decode_j_v1"
                        : host_digit_storage && disk_storage && zc32_storage
                            ? "pinned_disk_zc32_read_decode_j_v1"
                        : disk_storage && zc32_storage
                            ? "disk_zc32_read_decode_j_v1"
                        : hybrid_digit_storage && zc32_storage
                            ? "hybrid_zc32_upload_decode_j_v1"
                        : host_digit_storage && zc32_storage
                            ? "pinned_zc32_upload_decode_j_v1"
                        : host_digit_storage
                            ? "pinned_digit_upload_decode_j_v1"
                        : zc32_storage ? "zc32_digit_decode_dense_j_v1"
                                      : "digit_decode_dense_j_v1";
                } else {
                    const int npair = static_cast<int>(pair_count);
                    double* dm_triangle = work;
                    double* j_triangle = dm_triangle +
                        static_cast<int64_t>(s_count) * npair;
                    const int pack_status = int8dfk_sm100_pack_dm_triangle(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        dm, dm_triangle, n, s_count);
                    cuda_check(static_cast<cudaError_t>(pack_status),
                               "sm100 pack density triangle");
                    for (int spin = 0; spin < s_count; ++spin) {
                        double* gamma_spin = gamma + static_cast<int64_t>(spin) * p;
                        const double* dm_triangle_spin = dm_triangle +
                            static_cast<int64_t>(spin) * npair;
                        double* j_triangle_spin = j_triangle +
                            static_cast<int64_t>(spin) * npair;
                        // Stored [pair,P] is column-major [P,pair].  Two GEMVs
                        // implement gamma=B*Dtri and Jtri=B^T*gamma directly,
                        // avoiding a full B decode on J-only calls.
                        cublas_check(cublasDgemv(
                            context->cublas, CUBLAS_OP_N, p, npair,
                            &alpha, context->dense_b_triangle, p,
                            dm_triangle_spin, 1, &beta, gamma_spin, 1),
                            "cublasDgemv(triangle J gamma)");
                        cublas_check(cublasDgemv(
                            context->cublas, CUBLAS_OP_T, p, npair,
                            &alpha, context->dense_b_triangle, p,
                            gamma_spin, 1, &beta, j_triangle_spin, 1),
                            "cublasDgemv(triangle J output)");
                    }
                    const int expand_j_status = int8dfk_sm100_expand_j_triangle(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        j_triangle, vj, n, s_count);
                    cuda_check(static_cast<cudaError_t>(expand_j_status),
                               "sm100 expand J triangle");
                    call_launches += 2 + 2 * static_cast<uint64_t>(s_count);
                    context->last_j_kernel = "triangle_direct_2gemv_v4";
                }
            }
            if (compute & INT8DFK_JK_WITH_K) {
                if (zero_occupation_k) {
                    cuda_check(cudaMemsetAsync(
                                   vk, 0,
                                   static_cast<size_t>(s_count) * nao2_u64 *
                                       sizeof(double),
                                   context->compute_stream),
                               "cudaMemsetAsync(empty noncanonical K)");
                    ++call_launches;
                    context->last_k_kernel = "zero_occupation_k_v1";
                } else {
                if (compact_storage && !aot_tagged_k) {
                    cuda_check(cudaStreamWaitEvent(context->compute_stream,
                                                   event.decoded, 0),
                               "cudaStreamWaitEvent(compute <- B decode)");
                }
                if (tagged_fast_k) {
                    const double* coeff = factored_density
                        ? factored_coefficients
                        : reinterpret_cast<const double*>(request->mo_coeff.data);
                    if (symscale_w) {
                        const int apply_status =
                            int8dfk_sm100_symscale_apply_rows(
                                reinterpret_cast<uint64_t>(
                                    context->compute_stream),
                                coeff, symscale_w, context->symscale_coeff,
                                static_cast<int64_t>(s_count),
                                static_cast<int64_t>(n),
                                static_cast<int64_t>(coefficient_stride));
                        cuda_check(static_cast<cudaError_t>(apply_status),
                                   "sm100 symscale coefficients");
                        coeff = context->symscale_coeff;
                    }
                    if (supplied_occupations) {


                        const int scale_status = selected_columns_device
                            ? int8dfk_sm100_gather_scale_occupied_columns(
                                reinterpret_cast<uint64_t>(context->compute_stream),
                                coeff, supplied_occupations, selected_columns_device,
                                context->density_factor, static_cast<int64_t>(n),
                                static_cast<int64_t>(coefficient_stride),
                                static_cast<int64_t>(n),
                                static_cast<int64_t>(occupied[0]))
                            : int8dfk_sm100_scale_occupied_columns(
                                reinterpret_cast<uint64_t>(context->compute_stream),
                                coeff, supplied_occupations, context->density_factor,
                                static_cast<int64_t>(n),
                                static_cast<int64_t>(coefficient_stride),
                                static_cast<int64_t>(occupied[0]));
                        cuda_check(static_cast<cudaError_t>(scale_status),
                               "sm100 scale supplied occupied columns");
                        coeff = context->density_factor;
                        if (selected_columns_device) {
                            coefficient_stride = n;
                        }
                    }
                    // A factorized density already carries sqrt(occ): D = C C^T.
                    const double coefficient_scale =
                        (s_count == 1 && !factored_density)
                            ? std::sqrt(2.0) : 1.0;
                    if (aot_tagged_k) {
                        if (context->g1_tridir &&
                                direct_triangle_wait_decode) {
                            cuda_check(cudaStreamWaitEvent(
                                           context->compute_stream,
                                           event.decoded, 0),
                                       "cudaStreamWaitEvent(compute <- AOT digits)");
                        }
                        if (!context->last_k_shape_plan_valid ||
                                k_call_shape_plan.consumers.empty()) {
                            invalid_state(
                                "AOT K execution has no common shape plan");
                        }
                        const int njp = k_call_shape_plan.max_njp;
                        const int kp = context->g1_kp;
                        // The coefficient digit plane is nu-indexed; `kp` is the
                        // (possibly compacted) A column extent.  They were the
                        // same number before the width-parity round.
                        const int b_nu = context->g1_b_nu
                            ? context->g1_b_nu : kp;
                        const int naop = k_call_shape_plan.naop;
                        if (lblock_consumer_batch_active) {
                            // Consumer-major setup, L-major execution.  Every
                            // consumer keeps only its bounded B-side metadata;
                            // one ring residency then feeds all of them before
                            // the slot is released.
                            auto* batch_base = reinterpret_cast<uint8_t*>(
                                (reinterpret_cast<uintptr_t>(work) + 255) &
                                ~static_cast<uintptr_t>(255));
                            auto* block_a_scales =
                                lblock_consumer_batch_plan.block_a_scales_offset ==
                                        int8dfk::native::kLBlockBatchNoOffset
                                    ? nullptr
                                    : reinterpret_cast<double*>(
                                          batch_base +
                                          lblock_consumer_batch_plan
                                              .block_a_scales_offset);
                            auto* shared_tail = batch_base +
                                lblock_consumer_batch_plan.shared_tail_offset;

                            const auto split_it =
                                context->config_find("G2_SPLIT_K");
                            if (split_it == context->config.end()) {
                                invalid("native config is missing G2_SPLIT_K");
                            }
                            const auto nzskip_it =
                                context->config_find("G2_NZSKIP");
                            if (nzskip_it == context->config.end()) {
                                invalid("native config is missing G2_NZSKIP");
                            }
                            const bool nzskip =
                                nzskip_it->second.value != "0";
                            const bool automatic_split =
                                split_it->second.value.empty();
                            const int configured_split = automatic_split
                                ? 0 : config_positive_int(context, "G2_SPLIT_K");

                            for (int spin = 0; spin < s_count; ++spin) {
                                if (occupied[spin]) continue;
                                context->last_g2_split_k[spin] = 0;
                                cuda_check(cudaMemsetAsync(
                                               vk + static_cast<int64_t>(spin) * n2,
                                               0,
                                               static_cast<size_t>(nao2_u64) *
                                                   sizeof(double),
                                               context->compute_stream),
                                           "cudaMemsetAsync(empty-spin batched AOT K)");
                                ++call_launches;


                                if ((compute & INT8DFK_JK_WITH_J) && vj) {
                                    cuda_check(cudaMemsetAsync(
                                                   vj + static_cast<int64_t>(spin) * n2,
                                                   0,
                                                   static_cast<size_t>(nao2_u64) *
                                                       sizeof(double),
                                                   context->compute_stream),
                                               "cudaMemsetAsync(empty-spin batched AOT J)");
                                    ++call_launches;
                                }
                            }

                            // One zero per distinct layout, not per consumer or
                            // L block.  Consumers of the same shape overwrite
                            // every live byte; shape-specific buffers keep a
                            // short final chunk from reinterpreting stale plane
                            // strides left by a full-width chunk.
                            for (const auto& output :
                                    lblock_consumer_batch_plan.outputs) {
                                cuda_check(cudaMemsetAsync(
                                               batch_base + output.offset, 0,
                                               output.bytes,
                                               context->compute_stream),
                                           "cudaMemsetAsync(batched AOT G1 output codes)");
                            }

                            for (auto& consumer :
                                    lblock_consumer_batch_plan.consumers) {
                                auto* b_codes = reinterpret_cast<int8_t*>(
                                    batch_base + consumer.b_codes_offset);
                                auto* b_scales = reinterpret_cast<double*>(
                                    batch_base + consumer.b_scales_offset);
                                auto* output_base = reinterpret_cast<double*>(
                                    batch_base + consumer.output_base_offset);
                                auto* maximum_norm = reinterpret_cast<double*>(
                                    batch_base + consumer.maximum_norm_offset);
                                const double* coeff_consumer = coeff +
                                    static_cast<int64_t>(consumer.spin) * n *
                                        coefficient_stride +
                                    consumer.chunk_base;
                                const int prepare_status =
                                    int8dfk_sm100_prepare_g1_b_base_transposed(
                                        reinterpret_cast<uint64_t>(
                                            context->compute_stream),
                                        coeff_consumer, b_codes, b_scales,
                                        context->g1_rowmax, output_base,
                                        maximum_norm, n, consumer.nocc,
                                        coefficient_stride,
                                        consumer.call_njp, b_nu, naop,
                                        coefficient_scale, nullptr);
                                cuda_check(static_cast<cudaError_t>(
                                               prepare_status),
                                           "sm100 prepare batched G1 occupied coefficients");

                                if (gamma_from_codes) {
                                    if (consumer.gamma_weights_offset ==
                                            int8dfk::native::
                                                kLBlockBatchNoOffset) {
                                        invalid_state(
                                            "batched gamma weights are missing");
                                    }
                                    auto* gamma_weights =
                                        reinterpret_cast<double*>(
                                            batch_base +
                                            consumer.gamma_weights_offset);
                                    const int weights_status =
                                        int8dfk_sm100_prepare_gamma_weights(
                                            reinterpret_cast<uint64_t>(
                                                context->compute_stream),
                                            output_base, coeff_consumer,
                                            gamma_weights, n, consumer.nocc,
                                            consumer.ncol,
                                            coefficient_stride,
                                            coefficient_scale);
                                    cuda_check(static_cast<cudaError_t>(
                                                   weights_status),
                                               "sm100 prepare batched J gamma weights");
                                    ++call_launches;
                                }
                            }

                            lblock_ring_prepare(context);
                            if (context->lblock_issue == context->lblock_use) {
                                for (int slot = 0;
                                     slot < context->lblock_nbuf; ++slot) {
                                    cuda_check(cudaEventRecord(
                                                   context->lblock_ring_done[slot],
                                                   context->compute_stream),
                                               "cudaEventRecord(batched L-block slot free)");
                                }
                                const int prime = std::min<int>(
                                    context->lblock_nbuf - 1,
                                    static_cast<int>(context->lblock_count));
                                for (int primed = 0; primed < prime; ++primed) {
                                    lblock_ring_stage(context);
                                }
                            }

                            const uint64_t transfer_passes_saved =
                                lblock_consumer_batch_plan
                                    .transfer_passes_before() -
                                lblock_consumer_batch_plan
                                    .transfer_passes_after();
                            const uint64_t stage_calls_saved = checked_mul(
                                transfer_passes_saved,
                                static_cast<uint64_t>(context->lblock_count),
                                "L-block saved stage calls");
                            const uint64_t upload_bytes_saved = checked_mul(
                                transfer_passes_saved,
                                context->lblock_host_bytes,
                                "L-block saved upload bytes");

                            const int l_span =
                                static_cast<int>(context->lblock_span);
                            for (int l_begin = 0; l_begin < p;
                                 l_begin += l_span) {
                                const int l_valid =
                                    std::min(l_span, p - l_begin);
                                const int64_t block_index =
                                    l_begin / l_span;
                                const int execution_span =
                                    lblock_frame_execution_span(
                                        context, block_index);
                                if (execution_span < l_valid ||
                                        execution_span > l_span) {
                                    invalid_state(
                                        "batched L-block execution span is inconsistent");
                                }
                                lblock_ring_stage(context);
                                const int lblock_slot = static_cast<int>(
                                    context->lblock_use %
                                    static_cast<uint64_t>(
                                        context->lblock_nbuf));
                                cuda_check(cudaStreamWaitEvent(
                                               context->compute_stream,
                                               context->lblock_ring_ready[
                                                   lblock_slot], 0),
                                           "cudaStreamWaitEvent(compute <- batched L-block)");
                                const int8_t* block_digits =
                                    context->lblock_ring_raw[lblock_slot];
                                const int* call_kc_off =
                                    execution_span == l_span
                                        ? context->g1_kc_off
                                        : context->g1_kc_off_tail;
                                if (context->g1_kc_off && !call_kc_off) {
                                    invalid_state(
                                        "batched final L-block kc table is missing");
                                }

                                // output_kp is a digit-plane stride.  When the
                                // final frame shrinks, the reusable output is a
                                // different layout and its padded bytes must be
                                // cleared before that reinterpretation.
                                if (execution_span != l_span) {
                                    for (const auto& output :
                                            lblock_consumer_batch_plan.outputs) {
                                        const int tail_output_kp =
                                            int8dfk::native::output_kp_for_lspan(
                                                execution_span, output.ncol);
                                        const uint64_t tail_bytes = checked_mul(
                                            checked_mul(
                                                5,
                                                static_cast<uint64_t>(naop),
                                                "batched tail output planes"),
                                            static_cast<uint64_t>(tail_output_kp),
                                            "batched tail output bytes");
                                        cuda_check(cudaMemsetAsync(
                                                       batch_base + output.offset,
                                                       0, tail_bytes,
                                                       context->compute_stream),
                                                   "cudaMemsetAsync(batched tail G1 output codes)");
                                    }
                                }

                                const double* call_a_scales =
                                    direct_triangle_scales;
                                if (resident_blocked_scales) {
                                    call_a_scales = direct_triangle_scales +
                                        block_index * n *
                                            static_cast<int64_t>(l_span);
                                } else {
                                    if (!block_a_scales) {
                                        invalid_state(
                                            "batched L-block scale scratch is missing");
                                    }
                                    const int scale_status =
                                        int8dfk_sm100_gather_digit_scale_block(
                                            reinterpret_cast<uint64_t>(
                                                context->compute_stream),
                                            direct_triangle_scales,
                                            block_a_scales, p, n, l_begin,
                                            execution_span);
                                    cuda_check(static_cast<cudaError_t>(
                                                   scale_status),
                                               "sm100 gather batched G1 block scales");
                                    call_a_scales = block_a_scales;
                                    ++call_launches;
                                }

                                for (const auto& consumer :
                                        lblock_consumer_batch_plan.consumers) {
                                    auto* b_codes =
                                        reinterpret_cast<int8_t*>(
                                            batch_base +
                                            consumer.b_codes_offset);
                                    auto* b_scales =
                                        reinterpret_cast<double*>(
                                            batch_base +
                                            consumer.b_scales_offset);
                                    auto* output_base =
                                        reinterpret_cast<double*>(
                                            batch_base +
                                            consumer.output_base_offset);
                                    const auto& output =
                                        lblock_consumer_batch_plan.outputs[
                                            static_cast<size_t>(
                                                consumer.output_slot)];
                                    auto* output_codes =
                                        reinterpret_cast<int8_t*>(
                                            batch_base + output.offset);
                                    auto* vk_spin = vk +
                                        static_cast<int64_t>(consumer.spin) *
                                            n2;
                                    const int block_output_kp =
                                        int8dfk::native::output_kp_for_lspan(
                                            execution_span, consumer.ncol);
                                    const int block_split = automatic_split
                                        ? context->automatic_g2_split_k(
                                              n, block_output_kp)
                                        : configured_split;
                                    if (automatic_split) {
                                        ++context->g2_auto_split_calls;
                                    }
                                    if (block_split > block_output_kp / 64) {
                                        invalid(
                                            "G2_SPLIT_K exceeds the compact "
                                            "L-tail output K tiles");
                                    }
                                    context->last_g2_split_k[consumer.spin] =
                                        block_split;

                                    const int g1_status =
                                        int8dfk_sm100_g1_fused64_tridir_b_ws3(
                                            reinterpret_cast<uint64_t>(
                                                context->compute_stream),
                                            block_digits,
                                            context->g1_pair_ids, b_codes,
                                            context->g1_coefficient_indices,
                                            call_kc_off, call_a_scales,
                                            b_scales, context->g1_weights,
                                            output_codes, output_base, n,
                                            execution_span, consumer.ncol, kp,
                                            consumer.call_njp, naop,
                                            block_output_kp, 1,
                                            static_cast<int64_t>(
                                                context->solve_pair_count
                                                    ? context->solve_pair_count
                                                    : static_cast<uint64_t>(n) *
                                                          (n + 1) / 2),
                                            0, execution_span, b_nu);
                                    if (g1_status == -9) {
                                        context->record_aot_miss(
                                            "runtime-batched", n, p,
                                            consumer.nocc, kp,
                                            consumer.call_njp);
                                        unsupported(
                                            "native batched fused64 AOT G1 "
                                            "manifest miss");
                                    }
                                    if (g1_status < 0) {
                                        std::ostringstream out;
                                        out << "native batched fused64 AOT G1 "
                                               "rejected its descriptors "
                                               "(status="
                                            << g1_status << " nao=" << n
                                            << " naux=" << p
                                            << " nocc=" << consumer.nocc
                                            << " kp=" << kp
                                            << " njp=" << consumer.call_njp
                                            << " naop=" << naop
                                            << " output_kp="
                                            << block_output_kp
                                            << " l_begin=" << l_begin
                                            << " l_block=" << execution_span
                                            << ")";
                                        throw StatusError(
                                            INT8DFK_STATUS_INTERNAL,
                                            out.str());
                                    }
                                    cuda_check(static_cast<cudaError_t>(
                                                   g1_status),
                                               "sm100 batched fused64 AOT G1");

                                    if (gamma_from_codes) {
                                        auto* gamma_weights =
                                            reinterpret_cast<double*>(
                                                batch_base +
                                                consumer
                                                    .gamma_weights_offset);
                                        auto* gamma_partials =
                                            reinterpret_cast<double*>(
                                                shared_tail);
                                        const int gamma_status =
                                            int8dfk_sm100_gamma_from_g1_codes(
                                                reinterpret_cast<uint64_t>(
                                                    context->compute_stream),
                                                output_codes, gamma_weights,
                                                gamma_partials,
                                                gamma +
                                                    static_cast<int64_t>(
                                                        consumer.spin) * p +
                                                    l_begin,
                                                n, naop, consumer.ncol,
                                                l_valid,
                                                block_output_kp);
                                        cuda_check(static_cast<cudaError_t>(
                                                       gamma_status),
                                                   "sm100 J gamma off batched G1 block");
                                        call_launches += 2;
                                    }

                                    context->record_launch(
                                        call_kc_off
                                            ? "g1_fused64_tridir_b_ws3_screened_batched"
                                            : "g1_fused64_tridir_b_ws3_batched",
                                        kp, consumer.call_njp, naop,
                                        block_output_kp,
                                        kResidentDigitCount, 0, n,
                                        context->g1_kp_live, consumer.nocc,
                                        consumer.ncol, l_valid,
                                        execution_span);
                                    uint8_t* nonzero_mask = nullptr;
                                    if (nzskip) {
                                        nonzero_mask = shared_tail;
                                        const int mask_status =
                                            int8dfk_sm100_g2_fused64_mask(
                                                reinterpret_cast<uint64_t>(
                                                    context->compute_stream),
                                                output_codes, nonzero_mask,
                                                naop,
                                                block_output_kp);
                                        cuda_check(static_cast<cudaError_t>(
                                                       mask_status),
                                                   "sm100 batched fused64 AOT G2 mask");
                                        ++call_launches;
                                        ++context->g2_nzskip_calls;
                                    }
                                    const int zero_output =
                                        (consumer.chunk_base == 0 &&
                                         l_begin == 0) ? 1 : 0;
                                    const int g2_status =
                                        int8dfk_sm100_g2_fused64(
                                            reinterpret_cast<uint64_t>(
                                                context->compute_stream),
                                            output_codes, output_base, vk_spin,
                                            n, naop, block_output_kp,
                                            block_split, 1, 0,
                                            nonzero_mask, nullptr,
                                            zero_output);
                                    if (g2_status < 0) {
                                        std::ostringstream out;
                                        out << "native batched fused64 AOT G2 "
                                               "rejected its descriptors "
                                               "(status="
                                            << g2_status << " nao=" << n
                                            << " naop=" << naop
                                            << " output_kp="
                                            << block_output_kp
                                            << " split_k="
                                            << block_split << ")";
                                        throw StatusError(
                                            INT8DFK_STATUS_INTERNAL,
                                            out.str());
                                    }
                                    cuda_check(static_cast<cudaError_t>(
                                                   g2_status),
                                               "sm100 batched fused64 AOT G2");
                                    context->record_launch(
                                        nonzero_mask
                                            ? "g2_fused64_nzskip_batched"
                                            : "g2_fused64_batched",
                                        kp, consumer.call_njp, naop,
                                        block_output_kp,
                                        kResidentDigitCount,
                                        block_split, n,
                                        context->g1_kp_live, consumer.nocc,
                                        consumer.ncol, l_valid,
                                        execution_span);
                                    call_launches += 4;
                                    ++context->aot_g1_calls;
                                    ++context->aot_g2_calls;

                                    if (direct_digit_j &&
                                            consumer.last_chunk) {
                                        if (!vj) {
                                            invalid_state(
                                                "native batched L-block J "
                                                "needs an output tensor");
                                        }
                                        const int j_status =
                                            int8dfk_sm100_digit_j_output_block(
                                                reinterpret_cast<uint64_t>(
                                                    context->compute_stream),
                                                block_digits, call_a_scales,
                                                gamma +
                                                    static_cast<int64_t>(
                                                        consumer.spin) * p +
                                                    l_begin,
                                                vj +
                                                    static_cast<int64_t>(
                                                        consumer.spin) *
                                                        static_cast<int64_t>(
                                                            nao2_u64),
                                                l_valid, execution_span, n,
                                                context->solve_pair_rank,
                                                static_cast<int64_t>(
                                                    context->solve_pair_count),
                                                l_begin == 0 ? 0 : 1);
                                        cuda_check(static_cast<cudaError_t>(
                                                       j_status),
                                                   "sm100 batched L-block direct digit J output");
                                        ++call_launches;
                                    }
                                }

                                cuda_check(cudaEventRecord(
                                               context->lblock_ring_done[
                                                   lblock_slot],
                                               context->compute_stream),
                                           "cudaEventRecord(batched L-block slot free)");
                                ++context->lblock_use;
                            }
                            // Commit the receipt only after every L block was
                            // successfully queued.  The exception path rewinds
                            // the ring, so counting a partial pass as saved
                            // traffic would otherwise be misleading.
                            ++context->lblock_consumer_batch_calls;
                            context->lblock_consumer_batch_consumers =
                                checked_add(
                                    context->lblock_consumer_batch_consumers,
                                    lblock_consumer_batch_plan
                                        .transfer_passes_before(),
                                    "L-block batched consumer metric");
                            uint64_t live_column_work = 0;
                            uint64_t njp_column_work = 0;
                            for (const auto& consumer :
                                    lblock_consumer_batch_plan.consumers) {
                                live_column_work = checked_add(
                                    live_column_work,
                                    static_cast<uint64_t>(consumer.nocc),
                                    "L-block live-column metric");
                                njp_column_work = checked_add(
                                    njp_column_work,
                                    static_cast<uint64_t>(consumer.call_njp),
                                    "L-block NJP-column metric");
                            }
                            context->lblock_consumer_batch_live_columns =
                                checked_add(
                                    context->lblock_consumer_batch_live_columns,
                                    live_column_work,
                                    "L-block cumulative live-column metric");
                            context->lblock_consumer_batch_njp_columns =
                                checked_add(
                                    context->lblock_consumer_batch_njp_columns,
                                    njp_column_work,
                                    "L-block cumulative NJP-column metric");
                            context->lblock_consumer_batch_transfer_passes_saved =
                                checked_add(
                                    context->
                                        lblock_consumer_batch_transfer_passes_saved,
                                    transfer_passes_saved,
                                    "L-block transfer-pass metric");
                            context->lblock_consumer_batch_stage_calls_saved =
                                checked_add(
                                    context->lblock_consumer_batch_stage_calls_saved,
                                    stage_calls_saved,
                                    "L-block saved-stage metric");
                            context->lblock_consumer_batch_upload_bytes_saved =
                                checked_add(
                                    context->
                                        lblock_consumer_batch_upload_bytes_saved,
                                    upload_bytes_saved,
                                    "L-block saved-upload metric");
                        } else {
                        auto align_16 = [](uint64_t value) {
                            return (value + 15) & ~UINT64_C(15);
                        };
                        auto* cursor = reinterpret_cast<uint8_t*>(work);
                        auto* b_codes = reinterpret_cast<int8_t*>(cursor);
                        cursor += align_16(
                            static_cast<uint64_t>(5) * njp * b_nu);
                        auto* b_scales = reinterpret_cast<double*>(cursor);
                        cursor += align_16(
                            static_cast<uint64_t>(njp) * sizeof(double));
                        auto* output_base = reinterpret_cast<double*>(cursor);
                        cursor += align_16(
                            static_cast<uint64_t>(naop) * sizeof(double));
                        auto* maximum_norm = reinterpret_cast<double*>(cursor);
                        cursor += align_16(sizeof(double));
                        double* block_a_scales = nullptr;
                        if (context->g1_tridir && context->g1_l_block > 0 &&
                                !resident_blocked_scales) {
                            block_a_scales = reinterpret_cast<double*>(cursor);
                            cursor += align_16(checked_mul(
                                checked_mul(static_cast<uint64_t>(n),
                                            static_cast<uint64_t>(
                                                context->g1_l_block),
                                            "AOT G1 block scale elements"),
                                sizeof(double), "AOT G1 block scale bytes"));
                        }
                        cursor = reinterpret_cast<uint8_t*>(
                            (reinterpret_cast<uintptr_t>(cursor) + 255) &
                            ~static_cast<uintptr_t>(255));
                        auto* output_codes = reinterpret_cast<int8_t*>(cursor);
                        const auto split_it = context->config_find("G2_SPLIT_K");
                        if (split_it == context->config.end()) {
                            invalid("native config is missing G2_SPLIT_K");
                        }
                        // G2 digit-block skip.  The legacy auto rule turns this
                        // off above TLO = 1 because the ~2 ms build plus the
                        // tile-efficiency loss outweighs the skip; the native
                        // G2 is compiled at `G2_TLO 1`, which is the regime
                        // where it pays.  An explicit 0/1 still wins.
                        const auto nzskip_it = context->config_find("G2_NZSKIP");
                        if (nzskip_it == context->config.end()) {
                            invalid("native config is missing G2_NZSKIP");
                        }
                        const bool nzskip = nzskip_it->second.value != "0";
                        const bool automatic_split = split_it->second.value.empty();
                        const int configured_split = automatic_split ? 0 :
                            config_positive_int(context, "G2_SPLIT_K");
                        for (int spin = 0; spin < s_count; ++spin) {
                            const int nocc_total = occupied[spin];
                            double* vk_spin = vk + static_cast<int64_t>(spin) * n2;
                            if (nocc_total == 0) {
                                context->last_g2_split_k[spin] = 0;
                                cuda_check(cudaMemsetAsync(
                                               vk_spin, 0,
                                               static_cast<size_t>(nao2_u64) *
                                                   sizeof(double),
                                               context->compute_stream),
                                           "cudaMemsetAsync(empty-spin AOT K)");
                                ++call_launches;

                                if ((compute & INT8DFK_JK_WITH_J) && vj) {
                                    cuda_check(cudaMemsetAsync(
                                                   vj + static_cast<int64_t>(spin) * n2,
                                                   0,
                                                   static_cast<size_t>(nao2_u64) *
                                                       sizeof(double),
                                                   context->compute_stream),
                                               "cudaMemsetAsync(empty-spin AOT J)");
                                    ++call_launches;
                                }
                                continue;
                            }
                            // The same molecule-independent plan sizes
                            // scratch, the batched path, and this ordinary
                            // execution loop.  No path may independently
                            // round a tail back to the full consumer width.
                            for (const auto& call_shape :
                                    k_call_shape_plan.consumers) {
                            if (call_shape.spin != spin) continue;
                            const int chunk_base = call_shape.chunk_base;
                            const int nocc = call_shape.nocc;
                            const int ncol = call_shape.ncol;
                            const int call_njp = call_shape.njp;
                            const int l_span = call_shape.l_span;
                            const int output_kp = call_shape.output_kp;
                            const double* coeff_spin = coeff +
                                static_cast<int64_t>(spin) * n *
                                    coefficient_stride + chunk_base;
                            const int prepare_status =
                                context->g1_tridir && context->g1_b_direct &&
                                        !g1_b_ell_arm
                                ? int8dfk_sm100_prepare_g1_b_base_transposed(
                                    reinterpret_cast<uint64_t>(
                                        context->compute_stream),
                                    coeff_spin, b_codes, b_scales,
                                    context->g1_rowmax, output_base,
                                    maximum_norm, n, nocc, coefficient_stride,
                                    call_njp, b_nu,
                                    naop, coefficient_scale,


                                    nullptr)
                                : int8dfk_sm100_prepare_g1_b_base(
                                    reinterpret_cast<uint64_t>(
                                        context->compute_stream),
                                    coeff_spin, b_codes, b_scales,
                                    context->g1_rowmax, output_base,
                                    maximum_norm, n, nocc, coefficient_stride,
                                    call_njp, b_nu,
                                    naop, coefficient_scale, nullptr);
                            cuda_check(static_cast<cudaError_t>(prepare_status),
                                       "sm100 prepare G1 occupied coefficients");
                            const bool capture_this_g1 = capture_runtime_g1 &&
                                spin == 0 && chunk_base == 0;
                            if (capture_this_g1) {
                                context->debug_g1_coefficient_bytes = checked_mul(
                                    checked_mul(static_cast<uint64_t>(n),
                                                static_cast<uint64_t>(
                                                    coefficient_stride),
                                                "debug G1 coefficient elements"),
                                    sizeof(double),
                                    "debug G1 coefficient bytes");
                                context->debug_g1_b_code_bytes = checked_mul(
                                    checked_mul(
                                        checked_mul(5,
                                                    static_cast<uint64_t>(
                                                        call_njp),
                                                    "debug G1 B code rows"),
                                        static_cast<uint64_t>(b_nu),
                                        "debug G1 B code elements"),
                                    sizeof(int8_t), "debug G1 B code bytes");
                                context->debug_g1_b_scale_bytes = checked_mul(
                                    static_cast<uint64_t>(call_njp),
                                    sizeof(double), "debug G1 B scale bytes");
                                context->debug_g1_output_base_bytes = checked_mul(
                                    static_cast<uint64_t>(naop), sizeof(double),
                                    "debug G1 output base bytes");
                                cuda_check(cudaMalloc(
                                               reinterpret_cast<void**>(
                                                   &context->debug_g1_coefficient),
                                               context->debug_g1_coefficient_bytes),
                                           "cudaMalloc(debug G1 coefficient)");
                                cuda_check(cudaMalloc(
                                               reinterpret_cast<void**>(
                                                   &context->debug_g1_b_codes),
                                               context->debug_g1_b_code_bytes),
                                           "cudaMalloc(debug G1 B codes)");
                                cuda_check(cudaMalloc(
                                               reinterpret_cast<void**>(
                                                   &context->debug_g1_b_scales),
                                               context->debug_g1_b_scale_bytes),
                                           "cudaMalloc(debug G1 B scales)");
                                cuda_check(cudaMalloc(
                                               reinterpret_cast<void**>(
                                                   &context->debug_g1_output_base),
                                               context->debug_g1_output_base_bytes),
                                           "cudaMalloc(debug G1 output base)");
                                cuda_check(cudaMemcpyAsync(
                                               context->debug_g1_coefficient,
                                               coeff_spin,
                                               context->debug_g1_coefficient_bytes,
                                               cudaMemcpyDeviceToDevice,
                                               context->compute_stream),
                                           "cudaMemcpyAsync(debug G1 coefficient)");
                                cuda_check(cudaMemcpyAsync(
                                               context->debug_g1_b_codes,
                                               b_codes,
                                               context->debug_g1_b_code_bytes,
                                               cudaMemcpyDeviceToDevice,
                                               context->compute_stream),
                                           "cudaMemcpyAsync(debug G1 B codes)");
                                cuda_check(cudaMemcpyAsync(
                                               context->debug_g1_b_scales,
                                               b_scales,
                                               context->debug_g1_b_scale_bytes,
                                               cudaMemcpyDeviceToDevice,
                                               context->compute_stream),
                                           "cudaMemcpyAsync(debug G1 B scales)");
                                cuda_check(cudaMemcpyAsync(
                                               context->debug_g1_output_base,
                                               output_base,
                                               context->debug_g1_output_base_bytes,
                                               cudaMemcpyDeviceToDevice,
                                               context->compute_stream),
                                           "cudaMemcpyAsync(debug G1 output base)");
                            }
                            if (g1_b_ell_arm) {
                                if (!transient_b_ell) {
                                    const uint64_t b_ell_bytes = checked_mul(
                                        checked_mul(
                                            checked_mul(
                                                static_cast<uint64_t>(n), 5,
                                                "B_ell digit rows"),
                                            static_cast<uint64_t>(njp),
                                            "B_ell maximum occupied columns"),
                                        static_cast<uint64_t>(kp),
                                        "B_ell bytes");
                                    cuda_check(cudaMallocFromPoolAsync(
                                                   reinterpret_cast<void**>(
                                                       &transient_b_ell),
                                                   b_ell_bytes,
                                                   context->memory_pool,
                                                   context->compute_stream),
                                               "cudaMallocFromPoolAsync(G1 B_ell)");
                                }
                                const int gather_status =
                                    int8dfk_sm100_g1_b_ell_gather(
                                        reinterpret_cast<uint64_t>(
                                            context->compute_stream),
                                        b_codes,
                                        context->g1_coefficient_indices,
                                        transient_b_ell, n, call_njp, kp,
                                        b_nu);
                                cuda_check(static_cast<cudaError_t>(
                                               gather_status),
                                           "sm100 G1 B_ell gather");
                                ++call_launches;
                            }
                            const uint64_t output_code_bytes = checked_mul(
                                checked_mul(5, static_cast<uint64_t>(naop),
                                            "AOT G1 output planes"),
                                static_cast<uint64_t>(output_kp),
                                "AOT G1 output code bytes");
                            auto* shared_tail =
                                reinterpret_cast<uint8_t*>(output_codes) +
                                output_code_bytes;
                            double* gamma_weights = nullptr;
                            if (gamma_from_codes) {
                                gamma_weights =
                                    reinterpret_cast<double*>(shared_tail);
                                const uint64_t gamma_weight_bytes = align_16(
                                    checked_mul(
                                        checked_mul(
                                            static_cast<uint64_t>(n),
                                            static_cast<uint64_t>(ncol),
                                            "runtime gamma weight elements"),
                                        sizeof(double),
                                        "runtime gamma weight bytes"));
                                shared_tail += gamma_weight_bytes;
                                const int weights_status =
                                    int8dfk_sm100_prepare_gamma_weights(
                                        reinterpret_cast<uint64_t>(
                                            context->compute_stream),
                                        output_base, coeff_spin, gamma_weights,
                                        n, nocc, ncol, coefficient_stride,
                                        coefficient_scale);
                                cuda_check(static_cast<cudaError_t>(
                                               weights_status),
                                           "sm100 prepare J gamma weights");
                                ++call_launches;
                            }
                            // Legacy's hot path is G1 -> gamma -> mask -> G2
                            // for each balanced auxiliary block.  The code and
                            // scale buffers are deliberately reused; G2 adds
                            // each block's Gram contribution to the same K.
                            const int l_step = context->g1_tridir ? l_span : p;
                            if (capture_this_g1) {
                                const uint64_t block_count =
                                    capture_first_g1_block ? 1 :
                                    (static_cast<uint64_t>(p) + l_step - 1) /
                                        static_cast<uint64_t>(l_step);
                                context->debug_g1_output_code_bytes = checked_mul(
                                    block_count, output_code_bytes,
                                    "debug G1 output code bytes");
                                cuda_check(cudaMalloc(
                                               reinterpret_cast<void**>(
                                                   &context->debug_g1_output_codes),
                                               context->debug_g1_output_code_bytes),
                                           "cudaMalloc(debug G1 output codes)");
                                cuda_check(cudaMemsetAsync(
                                               context->debug_g1_output_codes,
                                               0,
                                               context->debug_g1_output_code_bytes,
                                               context->compute_stream),
                                           "cudaMemsetAsync(debug G1 output codes)");
                            }
                            // `g1_kc_ws3_device` overwrites every live output
                            // element; only the padded tail must start at zero.
                            // Legacy zeros this reusable buffer once and then
                            // runs all L blocks over it.  Clearing the full
                            // ~1.5 GB c90 buffer before *each* block wrote 41 GB
                            // per call and, more importantly, evicted the maps
                            // and B_ell immediately before every G1 launch.
                            cuda_check(cudaMemsetAsync(
                                           output_codes, 0,
                                           output_code_bytes,
                                           context->compute_stream),
                                       "cudaMemsetAsync(AOT G1 output codes)");


                            const bool lblock_last_chunk =
                                call_shape.last_chunk;
                            if (lblock_active) {
                                lblock_ring_prepare(context);


                                if (context->lblock_issue == context->lblock_use) {
                                    for (int slot = 0;
                                         slot < context->lblock_nbuf; ++slot) {
                                        cuda_check(
                                            cudaEventRecord(
                                                context->lblock_ring_done[slot],
                                                context->compute_stream),
                                            "cudaEventRecord(L-block slot free)");
                                    }
                                    const int prime = std::min<int>(
                                        context->lblock_nbuf - 1,
                                        static_cast<int>(context->lblock_count));
                                    for (int primed = 0; primed < prime; ++primed) {
                                        lblock_ring_stage(context);
                                    }
                                }
                            }
                            for (int l_begin = 0; l_begin < p;
                                 l_begin += l_step) {
                                const int l_valid = std::min(l_step, p - l_begin);
                                const int64_t block_index =
                                    context->g1_l_block > 0
                                        ? l_begin / l_span : 0;
                                int execution_span = l_span;
                                if (context->g1_tridir &&
                                        context->g1_l_block > 0) {
                                    execution_span = lblock_active
                                        ? lblock_frame_execution_span(
                                              context, block_index)
                                        : int8dfk::native::align_kernel_width(
                                              l_valid,
                                              int8dfk::native::kKernelAoAlignment,
                                              "runtime L-tail span exceeds int32");
                                }
                                const int block_output_kp =
                                    context->g1_tridir
                                        ? int8dfk::native::output_kp_for_lspan(
                                              execution_span, ncol)
                                        : output_kp;
                                const int split_k = automatic_split
                                    ? context->automatic_g2_split_k(
                                          n, block_output_kp)
                                    : configured_split;
                                if (automatic_split) {
                                    ++context->g2_auto_split_calls;
                                }
                                if (split_k > block_output_kp / 64) {
                                    invalid(
                                        "G2_SPLIT_K exceeds the compact "
                                        "L-tail output K tiles");
                                }
                                context->last_g2_split_k[spin] = split_k;
                                const int* call_kc_off =
                                    execution_span == l_span
                                        ? context->g1_kc_off
                                        : context->g1_kc_off_tail;
                                if (context->g1_kc_off && !call_kc_off) {
                                    invalid_state(
                                        "final L-block kc table is missing");
                                }
                                const int8_t* block_digits =
                                    direct_triangle_digits;
                                int g1_naux = p;
                                int g1_l_begin =
                                    context->g1_l_block > 0 ? l_begin : 0;
                                int g1_l_block =
                                    context->g1_l_block > 0
                                        ? execution_span : 0;
                                int lblock_slot = -1;
                                if (lblock_active) {
                                    lblock_ring_stage(context);
                                    lblock_slot = static_cast<int>(
                                        context->lblock_use %
                                        static_cast<uint64_t>(
                                            context->lblock_nbuf));
                                    cuda_check(
                                        cudaStreamWaitEvent(
                                            context->compute_stream,
                                            context->lblock_ring_ready[
                                                lblock_slot], 0),
                                        "cudaStreamWaitEvent(compute <- L-block)");
                                    block_digits =
                                        context->lblock_ring_raw[lblock_slot];
                                    // Each frame is physically compact: the
                                    // wrapper sees its exact execution pitch.
                                    g1_naux = execution_span;
                                    g1_l_begin = 0;
                                    g1_l_block = execution_span;
                                }
                                if (block_output_kp != output_kp) {
                                    const uint64_t tail_output_bytes =
                                        checked_mul(
                                            checked_mul(
                                                5,
                                                static_cast<uint64_t>(naop),
                                                "tail G1 output planes"),
                                            static_cast<uint64_t>(
                                                block_output_kp),
                                            "tail G1 output bytes");
                                    cuda_check(cudaMemsetAsync(
                                                   output_codes, 0,
                                                   tail_output_bytes,
                                                   context->compute_stream),
                                               "cudaMemsetAsync(tail G1 output codes)");
                                }
                                const double* call_a_scales =
                                    direct_triangle_scales;
                                if (context->g1_tridir &&
                                        context->g1_l_block > 0) {
                                    if (resident_blocked_scales) {
                                        call_a_scales = direct_triangle_scales +
                                            block_index * n *
                                                static_cast<int64_t>(l_span);
                                    } else {
                                        const int scale_status =
                                            int8dfk_sm100_gather_digit_scale_block(
                                                reinterpret_cast<uint64_t>(
                                                    context->compute_stream),
                                                direct_triangle_scales,
                                                block_a_scales, p, n, l_begin,
                                                execution_span);
                                        cuda_check(static_cast<cudaError_t>(
                                                       scale_status),
                                                   "sm100 gather G1 block scales");
                                        call_a_scales = block_a_scales;
                                        ++call_launches;
                                    }
                                }
                                const int g1_status = context->g1_tridir
                                    ? int8dfk_sm100_g1_fused64_tridir_b_ws3(
                                        reinterpret_cast<uint64_t>(
                                            context->compute_stream),
                                        block_digits,
                                        context->g1_pair_ids,
                                        g1_b_ell_arm
                                            ? transient_b_ell : b_codes,
                                        context->g1_coefficient_indices,
                                        call_kc_off, call_a_scales,
                                        b_scales, context->g1_weights,
                                        output_codes, output_base, n, g1_naux,
                                        ncol,
                                        kp, call_njp, naop, block_output_kp,
                                        g1_b_ell_arm
                                            ? 0
                                            : (context->g1_b_direct ? 1 : 0),
                                        static_cast<int64_t>(
                                            context->solve_pair_count
                                                ? context->solve_pair_count
                                                : static_cast<uint64_t>(n) *
                                                  (n + 1) / 2),
                                        g1_l_begin, g1_l_block,
                                        // B plane nu extent -- `kp` is the A
                                        // width and may now be narrower.
                                        b_nu)
                                    : int8dfk_sm100_g1_fused64_ws3(
                                        reinterpret_cast<uint64_t>(
                                            context->compute_stream),
                                        context->g1_a_codes, b_codes,
                                        context->g1_a_scales, b_scales,
                                        context->g1_weights, output_codes,
                                        output_base, context->g1_n_i_pad, pn,
                                        n, p, ncol, kp, call_njp, naop,
                                        block_output_kp, 4);
                                if (g1_status == -9) {
                                    context->record_aot_miss(
                                        "runtime", n, p, nocc, kp, call_njp);
                                    unsupported(
                                        "native fused64 AOT G1 manifest miss");
                                }
                                if (g1_status < 0) {
                                    std::ostringstream out;
                                    out << "native fused64 AOT G1 rejected its "
                                           "descriptors (status=" << g1_status
                                        << " nao=" << n << " naux=" << p
                                        << " nocc=" << nocc << " kp=" << kp
                                        << " njp=" << call_njp
                                        << " naop=" << naop
                                        << " output_kp=" << block_output_kp
                                        << " l_begin=" << l_begin
                                        << " l_block=" << execution_span
                                        << ")";
                                    throw StatusError(INT8DFK_STATUS_INTERNAL,
                                                      out.str());
                                }
                                cuda_check(static_cast<cudaError_t>(g1_status),
                                           "sm100 fused64 AOT G1");
                                if (capture_this_g1) {
                                    const uint64_t block_index =
                                        static_cast<uint64_t>(l_begin / l_step);
                                    if (!capture_first_g1_block ||
                                            block_index == 0) {
                                        const uint64_t capture_output_bytes =
                                            checked_mul(
                                                checked_mul(
                                                    5,
                                                    static_cast<uint64_t>(naop),
                                                    "debug tail output planes"),
                                                static_cast<uint64_t>(
                                                    block_output_kp),
                                                "debug tail output bytes");
                                        cuda_check(cudaMemcpyAsync(
                                                       context->debug_g1_output_codes +
                                                           block_index *
                                                               output_code_bytes,
                                                       output_codes,
                                                       capture_output_bytes,
                                                       cudaMemcpyDeviceToDevice,
                                                       context->compute_stream),
                                                   "cudaMemcpyAsync(debug G1 output codes)");
                                    }
                                }
                                if (gamma_from_codes) {
                                    // Gamma uses the block-local code layout
                                    // but lands at its global auxiliary offset.
                                    auto* gamma_partials =
                                        reinterpret_cast<double*>(shared_tail);
                                    const int gamma_status =
                                        int8dfk_sm100_gamma_from_g1_codes(
                                            reinterpret_cast<uint64_t>(
                                            context->compute_stream),
                                            output_codes, gamma_weights,
                                            gamma_partials,
                                            gamma +
                                                static_cast<int64_t>(spin) * p +
                                                l_begin,
                                            n, naop, ncol, l_valid,
                                            block_output_kp);
                                    cuda_check(static_cast<cudaError_t>(
                                                   gamma_status),
                                               "sm100 J gamma off G1 block");
                                    call_launches += 2;
                                }

                                // that actually ran; output_kp exposes L.
                                context->record_launch(
                                    context->g1_tridir
                                        ? (g1_b_ell_arm
                                               ? (call_kc_off
                                                      ? "g1_fused64_tridir_ws3_screened"
                                                      : "g1_fused64_tridir_ws3")
                                               : (call_kc_off
                                                      ? "g1_fused64_tridir_b_ws3_screened"
                                                      : "g1_fused64_tridir_b_ws3"))
                                        : "g1_fused64_ws3",
                                    kp, call_njp, naop, block_output_kp,
                                    kResidentDigitCount, 0, n,
                                    context->g1_kp_live, nocc, ncol,
                                    l_valid, execution_span);
                                uint8_t* nonzero_mask = nullptr;
                                if (nzskip) {
                                    // Sits after the codes in the same scratch
                                    // slice; `work_elements` reserves it.
                                    nonzero_mask = shared_tail;
                                    const int mask_status =
                                        int8dfk_sm100_g2_fused64_mask(
                                            reinterpret_cast<uint64_t>(
                                                context->compute_stream),
                                            output_codes, nonzero_mask, naop,
                                            block_output_kp);
                                    cuda_check(static_cast<cudaError_t>(
                                                   mask_status),
                                               "sm100 fused64 AOT G2 mask");
                                    ++call_launches;
                                    ++context->g2_nzskip_calls;
                                }
                                const int zero_output =
                                    (chunk_base == 0 && l_begin == 0) ? 1 : 0;
                                const int g2_status = int8dfk_sm100_g2_fused64(
                                    reinterpret_cast<uint64_t>(
                                        context->compute_stream),
                                    output_codes, output_base, vk_spin, n,
                                    naop, block_output_kp, split_k, 1, 0,
                                    nonzero_mask, nullptr, zero_output);
                                if (g2_status < 0) {
                                    std::ostringstream out;
                                    out << "native fused64 AOT G2 rejected its "
                                           "descriptors (status=" << g2_status
                                        << " nao=" << n << " naop=" << naop
                                        << " output_kp=" << block_output_kp
                                        << " split_k=" << split_k << ")";
                                    throw StatusError(INT8DFK_STATUS_INTERNAL,
                                                      out.str());
                                }
                                cuda_check(static_cast<cudaError_t>(g2_status),
                                           "sm100 fused64 AOT G2");
                                context->record_launch(
                                    nonzero_mask ? "g2_fused64_nzskip"
                                                 : "g2_fused64",
                                    kp, call_njp, naop, block_output_kp,
                                    kResidentDigitCount, split_k, n,
                                    context->g1_kp_live, nocc, ncol,
                                    l_valid, execution_span);
                                call_launches += 4;
                                ++context->aot_g1_calls;
                                ++context->aot_g2_calls;
                                if (lblock_active && direct_digit_j &&
                                        lblock_last_chunk) {


                                    if (!vj) {
                                        invalid_state(
                                            "native L-block J needs an output tensor");
                                    }
                                    const int j_status =
                                        int8dfk_sm100_digit_j_output_block(
                                            reinterpret_cast<uint64_t>(
                                                context->compute_stream),
                                            block_digits, call_a_scales,
                                            gamma +
                                                static_cast<int64_t>(spin) * p +
                                                l_begin,
                                            vj + static_cast<int64_t>(spin) *
                                                static_cast<int64_t>(nao2_u64),
                                            l_valid, execution_span, n,
                                            context->solve_pair_rank,
                                            static_cast<int64_t>(
                                                context->solve_pair_count),
                                            l_begin == 0 ? 0 : 1);
                                    cuda_check(
                                        static_cast<cudaError_t>(j_status),
                                        "sm100 L-block direct digit J output");
                                    ++call_launches;
                                }
                                if (lblock_active) {
                                    cuda_check(
                                        cudaEventRecord(
                                            context->lblock_ring_done[
                                                lblock_slot],
                                            context->compute_stream),
                                        "cudaEventRecord(L-block slot free)");
                                    ++context->lblock_use;
                                }
                            }
                            }
                        }
                        }
                        context->last_k_kernel =
                            lblock_consumer_batch_active
                                ? "aot_fused64_tridir_b_ws3_g2_lblock_consumer_batch_v2"
                                : context->g1_tridir
                                ? (g1_b_ell_arm
                                    ? "aot_fused64_tridir_ws3_g2_deterministic_v2"
                                    : "aot_fused64_tridir_b_ws3_g2_deterministic_v2")
                                : "aot_fused64_ws3_g1_g2_deterministic_v1";
                    } else {
                    for (int spin = 0; spin < s_count; ++spin) {
                        const int nocc = occupied[spin];
                        double* vk_spin = vk + static_cast<int64_t>(spin) * n2;
                        if (nocc == 0) {
                            cuda_check(cudaMemsetAsync(vk_spin, 0,
                                       static_cast<size_t>(nao2_u64) * sizeof(double),
                                       context->compute_stream),
                                       "cudaMemsetAsync(empty-spin K)");
                            ++call_launches;
                            continue;
                        }
                        const double* coeff_spin = coeff +
                            static_cast<int64_t>(spin) * n * coefficient_stride;
                        // Y[mu,P,i] = sqrt(occ) * B[mu,P,r] C[r,i].
                        // Standard RHF/UHF occupations are derived from the
                        // snapshotted molecule; only the occupied-first block is read.
                        cublas_check(cublasDgemm(
                            context->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            nocc, pn, n, &coefficient_scale, coeff_spin,
                            coefficient_stride,
                            b_mu_p_r, n, &beta, work, nocc),
                            "cublasDgemm(K tagged BCocc)");
                        const int p_occ = p * nocc;
                        // K = Y[mu,(P,i)] Y[nu,(P,i)]^T.  The prepacked row-major
                        // layout is already the required column-major transpose.
                        cublas_check(cublasDgemm(
                            context->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            n, n, p_occ, &alpha, work, p_occ,
                            work, p_occ, &beta, vk_spin, n),
                            "cublasDgemm(K tagged contraction)");
                        call_launches += 2;
                    }
                    }
                } else {
                    for (int spin = 0; spin < s_count; ++spin) {
                        const double* dm_spin = dm + static_cast<int64_t>(spin) * n2;
                        double* vk_spin = vk + static_cast<int64_t>(spin) * n2;
                        // work[mu,P,s] = B_prepacked[mu,P,r] * D[r,s].
                        // Row-major MxN products are issued as their column-major
                        // transposes, avoiding any call-time transpose kernel.
                        cublas_check(cublasDgemm(
                            context->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            n, pn, n, &alpha, dm_spin, n,
                            b_mu_p_r, n, &beta, work, n),
                            "cublasDgemm(K BD)");
                        // K[mu,nu] = work[mu,(P,s)] * B[nu,(P,s)].
                        // DF factors are AO-symmetric, so the one resident
                        // [nu,P,s] prepack supplies the second operand too.
                        cublas_check(cublasDgemm(
                            context->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            n, n, pn, &alpha, work, pn,
                            b_mu_p_r, pn, &beta, vk_spin, n),
                            "cublasDgemm(K contraction)");
                        call_launches += 2;
                    }
                }
                }
            }
            if (gamma_from_codes) {
                // The deferred half.  Gamma is complete now that every G1 chunk
                // has reduced into it, so only `J = sum_p gamma_p B_p` remains
                // -- one triangle pass instead of the two the tri formulation
                // needs, which is the speed half of the same change.
                if (!direct_triangle_scales ||
                        (!direct_triangle_digits && !lblock_active)) {
                    invalid_state("direct digit J operands are missing");
                }
                if (capture_runtime_g1) {
                    context->debug_g1_gamma_bytes = checked_mul(
                        checked_mul(static_cast<uint64_t>(s_count),
                                    static_cast<uint64_t>(p),
                                    "debug G1 gamma elements"),
                        sizeof(double), "debug G1 gamma bytes");
                    cuda_check(cudaMalloc(
                                           reinterpret_cast<void**>(
                                               &context->debug_g1_gamma),
                                           context->debug_g1_gamma_bytes),
                               "cudaMalloc(debug G1 gamma)");
                    cuda_check(cudaMemcpyAsync(
                                           context->debug_g1_gamma, gamma,
                                           context->debug_g1_gamma_bytes,
                                           cudaMemcpyDeviceToDevice,
                                           context->compute_stream),
                               "cudaMemcpyAsync(debug G1 gamma)");
                }
                if (!lblock_active) {
                    const int output_status = int8dfk_sm100_digit_j_output(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        direct_triangle_digits, direct_triangle_scales,
                        gamma, vj, p, n, s_count, context->g1_l_block,
                        resident_blocked_scales
                            ? context->dense_b_digit_scales_direct_block : 0,
                        context->solve_pair_rank,
                        static_cast<int64_t>(context->solve_pair_count));
                    cuda_check(static_cast<cudaError_t>(output_status),
                               "sm100 direct digit J output");
                    ++call_launches;
                }
                // The name describes the *storage* tier, which is unchanged --
                // only where gamma came from moved, and that is reported on its
                // own field so both stay legible.


                context->last_j_kernel = lblock_active
                    ? (context->lblock_resident
                           ? "lblock_devcomp_zc32_direct_j_v1"
                           : "lblock_pinned_zc32_direct_j_v1") :
                        context->dense_b_digits != nullptr &&
                                host_digit_storage && disk_storage &&
                                zc32_storage
                            ? "hybrid_pinned_disk_zc32_direct_j_v1"
                        : hybrid_digit_storage && disk_storage && zc32_storage
                            ? "hybrid_disk_zc32_direct_j_v1"
                        : host_digit_storage && disk_storage && zc32_storage
                            ? "pinned_disk_zc32_direct_j_v1"
                        : disk_storage && zc32_storage
                            ? "disk_zc32_direct_j_v1"
                        : hybrid_digit_storage && zc32_storage
                            ? "hybrid_zc32_direct_j_v1"
                        : host_digit_storage && zc32_storage
                            ? "pinned_zc32_direct_j_v1"
                        : zc32_storage ? "zc32_direct_j_v1"
                                      : "digit_direct_triangle_j_v1";
                context->last_j_gamma = "codes";
            }
            if (parallel_direct_j) {
                // Transient digits/scales and caller-visible completion cannot
                // advance past J even if G1/G2 happens to finish first.
                cuda_check(cudaStreamWaitEvent(context->compute_stream,
                                               event.j_done, 0),
                           "cudaStreamWaitEvent(compute <- parallel J)");
            }
            if (transient_direct_digit_scales) {
                cuda_check(cudaFreeAsync(transient_direct_digit_scales,
                                         context->compute_stream),
                           "cudaFreeAsync(direct streamed scales)");
                transient_direct_digit_scales = nullptr;
                trim_after_completion = true;
            }
            if (transient_digits) {
                cuda_check(cudaFreeAsync(transient_digits,
                                         context->compute_stream),
                           "cudaFreeAsync(direct streamed digits)");
                transient_digits = nullptr;
                trim_after_completion = true;
            }
            if (transient_tagged_scratch) {
                cuda_check(cudaFreeAsync(transient_tagged_scratch,
                                         context->compute_stream),
                           "cudaFreeAsync(transient tagged-K scratch)");
                transient_tagged_scratch = nullptr;
                trim_after_completion = true;
            }
            if (transient_b_ell) {
                cuda_check(cudaFreeAsync(transient_b_ell,
                                         context->compute_stream),
                           "cudaFreeAsync(G1 B_ell)");
                transient_b_ell = nullptr;
                trim_after_completion = true;
            }
            if (transient_prepack) {
                cuda_check(cudaFreeAsync(transient_prepack, context->compute_stream),
                           "cudaFreeAsync(transient B prepack)");
                transient_prepack = nullptr;
                trim_after_completion = true;
            }
            if (selected_columns_device) {
                cuda_check(cudaFreeAsync(selected_columns_device, context->compute_stream),
                           "cudaFreeAsync(noncanonical column selection)");
                selected_columns_device = nullptr;
                trim_after_completion = true;
            }
            if (context->symscale_w) {
                if (compute & INT8DFK_JK_WITH_J) {
                    const int status = int8dfk_sm100_symscale_apply_2d(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        vj, context->symscale_w, vj,
                        static_cast<int64_t>(nspin),
                        static_cast<int64_t>(context->nao));
                    cuda_check(static_cast<cudaError_t>(status),
                               "sm100 symscale J output");
                }
                if (compute & INT8DFK_JK_WITH_K) {
                    const int status = int8dfk_sm100_symscale_apply_2d(
                        reinterpret_cast<uint64_t>(context->compute_stream),
                        vk, context->symscale_w, vk,
                        static_cast<int64_t>(nspin),
                        static_cast<int64_t>(context->nao));
                    cuda_check(static_cast<cudaError_t>(status),
                               "sm100 symscale K output");
                }
            }


            {
                cudaEvent_t& tail = event.j_done;
                cuda_check(cudaEventRecord(tail, context->decode_stream),
                           "cudaEventRecord(decode tail)");
                cuda_check(cudaStreamWaitEvent(context->compute_stream, tail, 0),
                           "cudaStreamWaitEvent(compute <- decode tail)");
                cuda_check(cudaEventRecord(tail, context->copy_stream),
                           "cudaEventRecord(copy tail)");
                cuda_check(cudaStreamWaitEvent(context->compute_stream, tail, 0),
                           "cudaStreamWaitEvent(compute <- copy tail)");
                for (auto ring_decode : context->lblock_ring_decode) {
                    if (!ring_decode) continue;
                    cuda_check(cudaEventRecord(tail, ring_decode),
                               "cudaEventRecord(ring decode tail)");
                    cuda_check(cudaStreamWaitEvent(context->compute_stream, tail, 0),
                               "cudaStreamWaitEvent(compute <- ring decode tail)");
                }
            }
            cuda_check(cudaEventRecord(event.done, context->compute_stream),
                       "cudaEventRecord(compute done)");
            event.active = true;
            event.transient_allocation = trim_after_completion;
            cuda_check(cudaStreamWaitEvent(caller, event.done, 0),
                       "cudaStreamWaitEvent(caller <- compute)");
            context->kernel_launches += call_launches;
        } catch (...) {
            // Errors are exceptional; finish only this context stream so no queued
            // GEMM can outlive caller-owned descriptors after the C ABI returns.
            (void)cudaStreamSynchronize(context->decode_stream);
            (void)cudaStreamSynchronize(context->compute_stream);


            for (auto stream : context->lblock_ring_decode) {
                if (stream) (void)cudaStreamSynchronize(stream);
            }
            if (context->copy_stream) {
                (void)cudaStreamSynchronize(context->copy_stream);
            }
            context->lblock_issue = 0;
            context->lblock_use = 0;


            drain_lblock_disk_reads(context);
            if (pending_scratch_allocation) (void)cudaFree(pending_scratch_allocation);
            if (transient_tagged_scratch) (void)cudaFree(transient_tagged_scratch);
            if (transient_b_ell) (void)cudaFree(transient_b_ell);
            if (transient_prepack) (void)cudaFree(transient_prepack);
            if (selected_columns_device) (void)cudaFree(selected_columns_device);
            if (transient_digit_scales) (void)cudaFree(transient_digit_scales);
            if (transient_direct_digit_scales) {
                (void)cudaFree(transient_direct_digit_scales);
            }
            if (transient_digits) (void)cudaFree(transient_digits);
            if (transient_encoded_digits) (void)cudaFree(transient_encoded_digits);
            if (trim_after_completion) {
                (void)cudaMemPoolTrimTo(context->memory_pool, 0);
            }
            throw;
        }

        ++context->jk_calls;
        if (has_tagged_mo) ++context->tagged_mo_calls;
        // Closure evidence must prove that native code owned a tagged
        // occupation contract, not merely that it evaluated a direct-density K.
        if ((compute & INT8DFK_JK_WITH_K) && has_tagged_mo &&
                (standard_occupations || auto_compact_rhf ||
                 native_noncanonical_rhf || legacy_supplied_factor)) {
            ++context->native_occupation_calls;
        }
        if (compute & INT8DFK_JK_WITH_K) {
            if (zero_occupation_k) {
                context->last_k_kernel = "zero_occupation_k_v1";
            } else if (tagged_fast_k) {
                ++context->tagged_fast_k_calls;
                if (!aot_tagged_k) {
                context->last_k_kernel = context->dense_b_digits != nullptr &&
                        host_digit_storage && disk_storage && zc32_storage
                    ? "hybrid_pinned_disk_zc32_read_tagged_2gemm_v1"
                    : hybrid_digit_storage && disk_storage && zc32_storage
                    ? "hybrid_disk_zc32_read_tagged_2gemm_v1"
                    : host_digit_storage && disk_storage && zc32_storage
                    ? "pinned_disk_zc32_read_tagged_2gemm_v1"
                    : disk_storage && zc32_storage
                    ? "disk_zc32_read_tagged_2gemm_v1"
                    : hybrid_digit_storage && zc32_storage
                    ? "hybrid_zc32_upload_tagged_2gemm_v1"
                    : host_digit_storage && zc32_storage
                    ? "pinned_zc32_upload_tagged_2gemm_v1"
                    : host_digit_storage
                    ? "pinned_digit_upload_tagged_2gemm_v1"
                    : zc32_storage
                    ? "zc32_digit_decode_tagged_2gemm_v1"
                    : digit_storage
                    ? "digit_decode_tagged_occ_2gemm_v1"
                    : triangle_storage ? "triangle_expand_tagged_occ_2gemm_v2"
                                       : "dense_df_tagged_occ_2gemm_v1";
                }
            } else {
                ++context->direct_dm_k_calls;
                context->last_k_kernel = context->dense_b_digits != nullptr &&
                        host_digit_storage && disk_storage && zc32_storage
                    ? "hybrid_pinned_disk_zc32_read_direct_2gemm_v1"
                    : hybrid_digit_storage && disk_storage && zc32_storage
                    ? "hybrid_disk_zc32_read_direct_2gemm_v1"
                    : host_digit_storage && disk_storage && zc32_storage
                    ? "pinned_disk_zc32_read_direct_2gemm_v1"
                    : disk_storage && zc32_storage
                    ? "disk_zc32_read_direct_2gemm_v1"
                    : hybrid_digit_storage && zc32_storage
                    ? "hybrid_zc32_upload_direct_2gemm_v1"
                    : host_digit_storage && zc32_storage
                    ? "pinned_zc32_upload_direct_2gemm_v1"
                    : host_digit_storage
                    ? "pinned_digit_upload_direct_2gemm_v1"
                    : zc32_storage
                    ? "zc32_digit_decode_direct_2gemm_v1"
                    : digit_storage
                    ? "digit_decode_direct_2gemm_v1"
                    : triangle_storage ? "triangle_expand_direct_2gemm_v4"
                                       : "dense_df_single_prepack_2gemm_v3";
            }
        }
        return INT8DFK_STATUS_OK;
    } catch (const StatusError& error) {
        return fail(context, error);
    } catch (const std::bad_alloc&) {
        g_last_error = "host allocation failed while scheduling get_jk";
        context->failure_count.fetch_add(1, std::memory_order_relaxed);
        return INT8DFK_STATUS_OUT_OF_MEMORY;
    } catch (...) {
        return fail_unknown(context, "int8dfk_get_jk");
    }
}

extern "C" INT8DFK_API int32_t int8dfk_context_metrics(
        int8dfk_context* context, int8dfk_metrics_v1* metrics) {
    g_last_error.clear();
    if (!context || !metrics) {
        g_last_error = "context/metrics is null";
        return INT8DFK_STATUS_INVALID_ARGUMENT;
    }
    try {
        if (metrics->abi_version != INT8DFK_ABI_VERSION ||
                metrics->struct_size < sizeof(*metrics)) invalid("metrics ABI/size mismatch");
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        metrics->state = context->state;
        metrics->build_count = context->build_count;
        metrics->jk_calls = context->jk_calls;
        metrics->reconfigure_count = context->reconfigure_count;
        metrics->failure_count = context->failure_count.load(std::memory_order_relaxed);
        metrics->kernel_launches = context->kernel_launches;
        metrics->scratch_high_water_bytes = context->scratch_high_water_bytes;
        metrics->pending_events = context->pending_count_locked();
        metrics->reserved[0] = context->tagged_mo_calls;
        metrics->reserved[1] = context->tagged_fast_k_calls;
        metrics->reserved[2] = context->direct_dm_k_calls;
        metrics->reserved[3] = context->transient_scratch_calls;
        metrics->reserved[4] = context->transient_scratch_high_water_bytes;
        return INT8DFK_STATUS_OK;
    } catch (const StatusError& error) {
        return fail(context, error);
    } catch (...) {
        return fail_unknown(context, "int8dfk_context_metrics");
    }
}

extern "C" INT8DFK_API int32_t int8dfk_context_report_json(
        int8dfk_context* context, char* buffer, size_t* inout_size) {
    g_last_error.clear();
    if (!context || !inout_size) {
        g_last_error = "context/inout_size is null";
        return INT8DFK_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        const std::string report = context->report_locked();
        const size_t required = report.size() + 1;
        if (!buffer || *inout_size < required) {
            *inout_size = required;
            return buffer ? INT8DFK_STATUS_INVALID_ARGUMENT : INT8DFK_STATUS_OK;
        }
        std::memcpy(buffer, report.c_str(), required);
        *inout_size = required;
        return INT8DFK_STATUS_OK;
    } catch (const StatusError& error) {
        return fail(context, error);
    } catch (...) {
        return fail_unknown(context, "int8dfk_context_report_json");
    }
}

extern "C" INT8DFK_API int32_t int8dfk_context_enable_storage_ablation(
        int8dfk_context* context, uint64_t tile_budget_bytes) {
    g_last_error.clear();
    if (!context || tile_budget_bytes < (1u << 20)) {
        g_last_error = "context is null or tile budget is below 1 MiB";
        return INT8DFK_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        if (context->state != STATE_CREATED) {
            invalid_state("storage ablation must be enabled before build");
        }
        if (context->storage_ablation_enabled) {
            invalid_state("storage ablation capture is already active");
        }
        context->storage_ablation_enabled = true;
        context->storage_ablation_tile_budget = tile_budget_bytes;
        return INT8DFK_STATUS_OK;
    } catch (const StatusError& error) {
        return fail(context, error);
    } catch (...) {
        return fail_unknown(
            context, "int8dfk_context_enable_storage_ablation");
    }
}

extern "C" INT8DFK_API int32_t int8dfk_context_debug_lblock(
        int8dfk_context* context, int64_t block, int64_t pair_begin,
        int64_t pair_count, uint64_t destination, uint64_t* inout_bytes,
        uint64_t stream_value) {
    g_last_error.clear();
    if (!context || !inout_bytes) {
        g_last_error = "context/inout_bytes is null";
        return INT8DFK_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        if (context->state != STATE_BUILT) {
            invalid_state("debug L-block requires a built context");
        }
        if (block < 0 || block >= context->lblock_count) {
            invalid("debug L-block index is outside the production store");
        }
        const bool disk_frame = lblock_frame_is_disk(context, block);
        if (pair_count < 0) pair_count = context->lblock_pair_count;
        if (pair_begin < 0 || pair_count <= 0 ||
                pair_begin > context->lblock_pair_count - pair_count) {
            invalid("debug L-block pair slice is outside the production store");
        }
        const int execution_span = lblock_frame_execution_span(context, block);
        const uint64_t raw_frame_bytes = lblock_frame_raw_bytes(context, block);
        const uint64_t required = checked_mul(
            checked_mul(static_cast<uint64_t>(kResidentDigitCount),
                        static_cast<uint64_t>(pair_count),
                        "debug L-block slice plane-pairs"),
            static_cast<uint64_t>(execution_span),
            "debug L-block slice bytes");
        if (!destination) {
            *inout_bytes = required;
            return INT8DFK_STATUS_OK;
        }
        if (*inout_bytes < required) {
            *inout_bytes = required;
            invalid("debug L-block destination is too small");
        }
        const size_t index = static_cast<size_t>(block);
        const uint64_t encoded_bytes = context->lblock_bytes[index];
        const auto mode_it = context->config_find("INT8_ZC32_KERNEL");
        if (mode_it == context->config.end()) {
            invalid_state("native config is missing INT8_ZC32_KERNEL");
        }
        const int zc32_mode = mode_it->second.value == "v1" ? 0 :
            mode_it->second.value == "v4" ? 1 : 2;
        cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
        uint8_t* staging = nullptr;
        const uint8_t* source = nullptr;
        try {
            if (context->lblock_resident) {
                source = context->lblock_device[index];
            } else {
                cuda_check(cudaMallocFromPoolAsync(
                               reinterpret_cast<void**>(&staging),
                               encoded_bytes, context->memory_pool, stream),
                           "cudaMallocFromPoolAsync(debug L-block staging)");
                if (disk_frame) {
                    if (context->disk_slots.empty()) {
                        invalid_state(
                            "debug L-block disk frame has no read bounce");
                    }
                    drain_lblock_disk_reads(context);
                    for (auto& slot : context->disk_slots) {
                        if (slot.active && slot.copied) {
                            cuda_check(cudaEventSynchronize(slot.copied),
                                       "cudaEventSynchronize(debug L-block disk bounce)");
                        }
                        slot.active = false;
                    }
                    DiskBounceSlot& slot = context->disk_slots.front();
                    read_lblock_disk_frame(context, block, 0);
                    cuda_check(cudaMemcpyAsync(
                                   staging, slot.data, encoded_bytes,
                                   cudaMemcpyHostToDevice, stream),
                               "cudaMemcpyAsync(debug L-block disk H2D)");
                    cuda_check(cudaEventRecord(slot.copied, stream),
                               "cudaEventRecord(debug L-block disk copied)");
                    slot.active = true;
                } else {
                    uint64_t offset = 0;
                    for (const auto& segment : context->lblock_host[index]) {
                        cuda_check(cudaMemcpyAsync(
                                       staging + offset, segment.pointer,
                                       segment.bytes, cudaMemcpyHostToDevice,
                                       stream),
                                   "cudaMemcpyAsync(debug L-block H2D)");
                        offset += segment.bytes;
                    }
                    if (offset != encoded_bytes) {
                        invalid_state(
                            "debug L-block host segments do not match encoded size");
                    }
                }
                source = staging;
            }
            const bool whole = pair_begin == 0 &&
                pair_count == context->lblock_pair_count;
            uint8_t* decoded = whole
                ? reinterpret_cast<uint8_t*>(destination)
                : (!context->lblock_ring_raw.empty()
                    ? reinterpret_cast<uint8_t*>(context->lblock_ring_raw[0])
                    : nullptr);
            if (!decoded) {
                invalid_state("debug L-block slice requires a prepared decode ring");
            }
            const int status = int8dfk_sm100_zc32_decode(
                stream_value, source, encoded_bytes, decoded, raw_frame_bytes,
                zc32_mode);
            cuda_check(static_cast<cudaError_t>(status),
                       "sm100 ZC32 decode debug L-block");
            if (!whole) {
                const uint64_t source_plane = checked_mul(
                    static_cast<uint64_t>(context->lblock_pair_count),
                    static_cast<uint64_t>(execution_span),
                    "debug L-block source plane bytes");
                const uint64_t destination_plane = checked_mul(
                    static_cast<uint64_t>(pair_count),
                    static_cast<uint64_t>(execution_span),
                    "debug L-block destination plane bytes");
                const uint64_t pair_offset = checked_mul(
                    static_cast<uint64_t>(pair_begin),
                    static_cast<uint64_t>(execution_span),
                    "debug L-block pair offset");
                for (int digit = 0; digit < kResidentDigitCount; ++digit) {
                    cuda_check(cudaMemcpyAsync(
                                   reinterpret_cast<uint8_t*>(destination) +
                                       static_cast<uint64_t>(digit) *
                                           destination_plane,
                                   decoded +
                                       static_cast<uint64_t>(digit) * source_plane +
                                       pair_offset,
                                   destination_plane,
                                   cudaMemcpyDeviceToDevice, stream),
                               "cudaMemcpyAsync(debug L-block pair slice)");
                }
            }
            if (staging) {
                cuda_check(cudaFreeAsync(staging, stream),
                           "cudaFreeAsync(debug L-block staging)");
                staging = nullptr;
            }
        } catch (...) {
            (void)cudaStreamSynchronize(stream);
            if (staging) (void)cudaFree(staging);
            throw;
        }
        ++context->zc32_decode_calls;
        *inout_bytes = required;
        return INT8DFK_STATUS_OK;
    } catch (const StatusError& error) {
        return fail(context, error);
    } catch (...) {
        return fail_unknown(context, "int8dfk_context_debug_lblock");
    }
}

extern "C" INT8DFK_API int32_t int8dfk_context_debug_capture(
        int8dfk_context* context, uint32_t flags) {
    g_last_error.clear();
    if (!context) {
        g_last_error = "context is null";
        return INT8DFK_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        if (context->state != STATE_CREATED) {
            invalid_state("debug capture must be enabled before build");
        }


        constexpr uint32_t kKnownCaptureFlags =
            INT8DFK_DEBUG_CAPTURE_CPROV |
            INT8DFK_DEBUG_CAPTURE_SOLVED | INT8DFK_DEBUG_CAPTURE_RUNTIME_G1 |
            INT8DFK_DEBUG_CAPTURE_SETUP_PHASES |
            INT8DFK_DEBUG_CAPTURE_G1_FIRST_BLOCK;
        if (flags & ~kKnownCaptureFlags) invalid("unknown debug capture flag");
        context->debug_capture_flags = flags;
        return INT8DFK_STATUS_OK;
    } catch (const StatusError& error) {
        return fail(context, error);
    } catch (...) {
        return fail_unknown(context, "int8dfk_context_debug_capture");
    }
}

extern "C" INT8DFK_API int32_t int8dfk_context_debug_storage(
        int8dfk_context* context, uint32_t kind, uint64_t destination,
        uint64_t* inout_bytes, uint64_t stream_value) {
    g_last_error.clear();
    if (!context || !inout_bytes) {
        g_last_error = "context/inout_bytes is null";
        return INT8DFK_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        if (context->state != STATE_BUILT) {
            invalid_state("debug storage requires a built context");
        }
        const void* source = nullptr;
        uint64_t required = 0;
        bool reconstruct_scales = false;
        switch (kind) {
            case INT8DFK_DEBUG_STORAGE_DIGITS:
                if (!context->dense_b_digits || context->dense_b_digits_zc32 ||
                        context->dense_b_digits_device_bytes !=
                            context->dense_b_digits_raw_bytes) {
                    unsupported(
                        "debug digit storage requires uncompressed resident digits");
                }
                source = context->dense_b_digits;
                required = context->dense_b_digits_raw_bytes;
                break;
            case INT8DFK_DEBUG_STORAGE_SCALES:
                if (!context->dense_b_digit_scales) {
                    if (!context->dense_b_digit_scales_direct) {
                        unsupported("debug scale storage is not device-resident");
                    }
                    reconstruct_scales = true;
                }
                source = reconstruct_scales
                    ? context->dense_b_digit_scales_direct
                    : context->dense_b_digit_scales;
                required = checked_mul(
                    checked_mul(static_cast<uint64_t>(context->naux),
                                static_cast<uint64_t>(context->nao),
                                "debug scale elements"),
                    sizeof(double), "debug scale bytes");
                break;
            case INT8DFK_DEBUG_STORAGE_SYMSCALE_W:
                if (!context->symscale_w ||
                        context->symscale_w_nao < context->nao) {
                    unsupported("debug symmetric scale is unavailable");
                }
                source = context->symscale_w;
                required = checked_mul(static_cast<uint64_t>(context->nao),
                                       sizeof(double), "debug symw bytes");
                break;
            case INT8DFK_DEBUG_STORAGE_CPROV:
                // opt-in one-pass [AO-block,naux] provisional scales
                if (!context->debug_cprov || !context->debug_cprov_bytes) {
                    unsupported("debug provisional scales were not captured");
                }
                source = context->debug_cprov;
                required = context->debug_cprov_bytes;
                break;
            case INT8DFK_DEBUG_STORAGE_SOLVED:
                // opt-in solved X, pair-block slot-major [npair,naux]
                if (!context->debug_solved ||
                        !context->debug_solved_bytes) {
                    unsupported("debug solved blocks were not captured");
                }
                source = context->debug_solved;
                required = context->debug_solved_bytes;
                break;
            case INT8DFK_DEBUG_STORAGE_SLOT_RANKS:
                // native compact-triangle rank for every solved slot
                if (!context->debug_slot_ranks ||
                        !context->debug_slot_rank_bytes) {
                    unsupported("debug solved slot ranks were not captured");
                }
                source = context->debug_slot_ranks;
                required = context->debug_slot_rank_bytes;
                break;
            case INT8DFK_DEBUG_STORAGE_RHS:
                // opt-in pre-TRSM RHS, same slots as solved X
                if (!context->debug_rhs ||
                        !context->debug_solved_bytes) {
                    unsupported("debug pair-block RHS was not captured");
                }
                source = context->debug_rhs;
                required = context->debug_solved_bytes;
                break;
            case INT8DFK_DEBUG_STORAGE_LAST_AO_CART:
                // last AO block after auxiliary C2S, before AO C2S
                if (!context->debug_last_ao_cart ||
                        !context->debug_last_ao_cart_bytes) {
                    unsupported("debug last AO Cartesian block was not captured");
                }
                source = context->debug_last_ao_cart;
                required = context->debug_last_ao_cart_bytes;
                break;
            case INT8DFK_DEBUG_STORAGE_LAST_AO_J:
                // last AO block after the j-axis C2S
                if (!context->debug_last_ao_j ||
                        !context->debug_last_ao_j_bytes) {
                    unsupported("debug last AO-j block was not captured");
                }
                source = context->debug_last_ao_j;
                required = context->debug_last_ao_j_bytes;
                break;
            case INT8DFK_DEBUG_STORAGE_PROVISIONAL_DIGITS:
                // pair-block digits before one-pass renormalisation
                if (!context->debug_provisional_digits ||
                        !context->debug_provisional_digit_bytes) {
                    unsupported("debug provisional digits were not captured");
                }
                source = context->debug_provisional_digits;
                required = context->debug_provisional_digit_bytes;
                break;
            case INT8DFK_DEBUG_STORAGE_G1_COEFFICIENT:
                if (!context->debug_g1_coefficient ||
                        !context->debug_g1_coefficient_bytes) {
                    unsupported("debug G1 coefficient was not captured");
                }
                source = context->debug_g1_coefficient;
                required = context->debug_g1_coefficient_bytes;
                break;
            case INT8DFK_DEBUG_STORAGE_G1_B_CODES:
                if (!context->debug_g1_b_codes ||
                        !context->debug_g1_b_code_bytes) {
                    unsupported("debug G1 B codes were not captured");
                }
                source = context->debug_g1_b_codes;
                required = context->debug_g1_b_code_bytes;
                break;
            case INT8DFK_DEBUG_STORAGE_G1_B_SCALES:
                if (!context->debug_g1_b_scales ||
                        !context->debug_g1_b_scale_bytes) {
                    unsupported("debug G1 B scales were not captured");
                }
                source = context->debug_g1_b_scales;
                required = context->debug_g1_b_scale_bytes;
                break;
            case INT8DFK_DEBUG_STORAGE_G1_OUTPUT_CODES:
                if (!context->debug_g1_output_codes ||
                        !context->debug_g1_output_code_bytes) {
                    unsupported("debug G1 output codes were not captured");
                }
                source = context->debug_g1_output_codes;
                required = context->debug_g1_output_code_bytes;
                break;
            case INT8DFK_DEBUG_STORAGE_G1_OUTPUT_BASE:
                if (!context->debug_g1_output_base ||
                        !context->debug_g1_output_base_bytes) {
                    unsupported("debug G1 output base was not captured");
                }
                source = context->debug_g1_output_base;
                required = context->debug_g1_output_base_bytes;
                break;
            case INT8DFK_DEBUG_STORAGE_G1_ROWMAX:
                // The a-priori row bound feeding `output_base`.  Exposed
                // because a 1-ulp base difference is only diagnosable against
                // the two arms' bounds -- `output_base` alone cannot say
                // whether the bound or the coefficient norm moved.
                if (!context->g1_rowmax || context->nao <= 0) {
                    unsupported("G1 rowmax is unavailable");
                }
                source = context->g1_rowmax;
                required = checked_mul(static_cast<uint64_t>(context->nao),
                                       sizeof(double), "debug G1 rowmax bytes");
                break;
            case INT8DFK_DEBUG_STORAGE_G1_GAMMA:
                if (!context->debug_g1_gamma ||
                        !context->debug_g1_gamma_bytes) {
                    unsupported("debug G1 gamma was not captured");
                }
                source = context->debug_g1_gamma;
                required = context->debug_g1_gamma_bytes;
                break;
            case INT8DFK_DEBUG_STORAGE_G1_PAIR_IDS:
                if (!context->g1_pair_ids || context->g1_kp <= 0) {
                    unsupported("debug G1 pair ids are unavailable");
                }
                source = context->g1_pair_ids;
                required = checked_mul(
                    checked_mul(static_cast<uint64_t>(context->nao),
                                static_cast<uint64_t>(context->g1_kp),
                                "debug G1 pair-id elements"),
                    sizeof(int), "debug G1 pair-id bytes");
                break;
            case INT8DFK_DEBUG_STORAGE_G1_COEFFICIENT_INDICES:
                if (!context->g1_coefficient_indices || context->g1_kp <= 0) {
                    unsupported("debug G1 coefficient indices are unavailable");
                }
                source = context->g1_coefficient_indices;
                required = checked_mul(
                    checked_mul(static_cast<uint64_t>(context->nao),
                                static_cast<uint64_t>(context->g1_kp),
                                "debug G1 coefficient-index elements"),
                    sizeof(int), "debug G1 coefficient-index bytes");
                break;
            default:
                invalid("unknown debug storage kind");
        }
        if (!destination) {
            *inout_bytes = required;
            return INT8DFK_STATUS_OK;
        }
        if (*inout_bytes < required) {
            *inout_bytes = required;
            invalid("debug storage destination is too small");
        }
        cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
        if (reconstruct_scales) {
            const int scale_status = int8dfk_sm100_untranspose_digit_scales(
                stream_value, static_cast<const double*>(source),
                reinterpret_cast<double*>(destination), context->naux,
                context->nao, context->dense_b_digit_scales_direct_block);
            cuda_check(static_cast<cudaError_t>(scale_status),
                       "sm100 reconstruct debug digit scales");
        } else {
            cuda_check(cudaMemcpyAsync(
                           reinterpret_cast<void*>(destination), source, required,
                           cudaMemcpyDeviceToDevice, stream),
                       "cudaMemcpyAsync(debug storage)");
        }
        *inout_bytes = required;
        return INT8DFK_STATUS_OK;
    } catch (const StatusError& error) {
        return fail(context, error);
    } catch (...) {
        return fail_unknown(context, "int8dfk_context_debug_storage");
    }
}
