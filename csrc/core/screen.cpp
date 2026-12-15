// Per-mu AO pair screening for the G1 TRIDIR gather.
//
// The AOT TRIDIR kernel takes three optional maps that together turn a dense
// (mu, nu) contraction into a screened one (`gemm1_evt/tcgen05_g1_fused.cuh`):
//
//   gpid[mu][w]   1-based lower-triangle pair id of mu's w-th surviving nu
//   bgpad[mu][w]  nu + 1 for that same column (0 = padding, zero-filled)
//   kc_off[rb]    prefix sum of per-row-block 64-wide k-chunk trip counts
//
// Passing all three as null makes the kernel derive the dense map analytically,
// which is what the native slice did until now.  The trip count is the part
// that matters: `Kp` is only a stride, so compaction alone buys nothing, while
// `kc_off` removes the work.  That is why this lands without touching the AOT
// manifest -- `kp` stays `pad128(nao)`.
//
// Dropping a pair is exact, not approximate.  libgint never fills a screened
// shell pair and the destination is memset first, so those triangle entries are
// bit-zero; an int32 MMA over a subset that excludes only zeros gives the same
// accumulator.  This mirrors the legacy invariant in
// `int8_scf/setup_layout.py::_build_pair_masks` ("skipped = exactly zero
// blocks, int32 accumulation is order independent, so bit-identical").
#include "int8dfk_setup.hpp"

#include <algorithm>
#include <cstddef>

namespace int8dfk::native {
namespace {

// One 64-bit word per 64 AO columns.  nao^2 bits is 726 KiB at nao = 2410, so
// the dense bitset is cheaper than any sparse set and deduplicates for free:
// the shell-pair list enumerates (i, j) and (j, i) inside a diagonal group but
// only (i, j) across groups, and the mask has to be symmetric either way.
struct RowBitset {
    int64_t words_per_row = 0;
    std::vector<uint64_t> words;

    RowBitset(int64_t rows, int64_t columns)
        : words_per_row((columns + 63) / 64),
          words(static_cast<size_t>(rows * ((columns + 63) / 64)), 0ULL) {}

    void set(int64_t row, int64_t column) {
        words[static_cast<size_t>(row * words_per_row + (column >> 6))] |=
            1ULL << (column & 63);
    }
};

}  // namespace

AoPairScreen screen_ao_pairs(int nao, const int32_t* ao_order,
                             const ShellAoRange* shell_ranges, int shell_count,
                             const int* pair_bra, const int* pair_ket,
                             const int* pair_locs, int pair_type_count,
                             int64_t ao_pair_count) {
    AoPairScreen screen;
    screen.nao = nao;
    if (nao <= 0 || !ao_order || !shell_ranges || shell_count <= 0 ||
            !pair_bra || !pair_ket || !pair_locs || pair_type_count <= 0) {
        return screen;
    }
    if (ao_pair_count < 0 || pair_locs[0] != 0 ||
            pair_locs[pair_type_count] != ao_pair_count) {
        throw GintPlanError(INT8DFK_STATUS_INVALID_ARGUMENT,
                            "AO pair-type boundaries are inconsistent");
    }

    RowBitset mask(nao, nao);
    for (int64_t pair = 0; pair < ao_pair_count; ++pair) {
        const int bra = pair_bra[pair];
        const int ket = pair_ket[pair];
        if (bra < 0 || bra >= shell_count || ket < 0 || ket >= shell_count) {
            throw GintPlanError(INT8DFK_STATUS_INVALID_ARGUMENT,
                                "screened shell pair is out of range");
        }
        const ShellAoRange& bra_range = shell_ranges[bra];
        const ShellAoRange& ket_range = shell_ranges[ket];
        for (int a = 0; a < bra_range.sph_size; ++a) {
            const int64_t mu = ao_order[bra_range.sph_offset + a];
            for (int b = 0; b < ket_range.sph_size; ++b) {
                const int64_t nu = ao_order[ket_range.sph_offset + b];
                mask.set(mu, nu);
                mask.set(nu, mu);
            }
        }
    }

    screen.row_offsets.assign(static_cast<size_t>(nao) + 1, 0);
    int64_t total = 0;
    for (int64_t mu = 0; mu < nao; ++mu) {
        int64_t count = 0;
        for (int64_t word = 0; word < mask.words_per_row; ++word) {
            count += __builtin_popcountll(
                mask.words[static_cast<size_t>(mu * mask.words_per_row + word)]);
        }
        total += count;
        screen.max_row = std::max(screen.max_row, static_cast<int>(count));
        screen.row_offsets[static_cast<size_t>(mu) + 1] =
            static_cast<int32_t>(total);
        if (total > static_cast<int64_t>(INT32_MAX)) {
            throw GintPlanError(INT8DFK_STATUS_UNSUPPORTED,
                                "screened AO pair count exceeds int32");
        }
    }
    screen.columns.resize(static_cast<size_t>(total));
    int64_t cursor = 0;
    for (int64_t mu = 0; mu < nao; ++mu) {
        for (int64_t word = 0; word < mask.words_per_row; ++word) {
            uint64_t bits =
                mask.words[static_cast<size_t>(mu * mask.words_per_row + word)];
            while (bits) {
                const int bit = __builtin_ctzll(bits);
                bits &= bits - 1;
                screen.columns[static_cast<size_t>(cursor++)] =
                    static_cast<int32_t>(word * 64 + bit);
            }
        }
    }
    screen.density = static_cast<double>(total) /
                     (static_cast<double>(nao) * static_cast<double>(nao));

    // VHFOpt's `get_ao_pairs` does not flatten a whole contraction-product
    // rectangle.  Within each pair type it walks the shell-local spherical AO
    // coordinates first, then the surviving shell pairs.  `cderi_row/col` is
    // the concatenation of exactly these vectors.  Keeping this physical order
    // matters to G1: its per-mu gather then revisits nearby digit columns, while
    // packed-triangle order turns the same logical contraction into a broad
    // random gather.
    const int64_t triangle_pairs =
        static_cast<int64_t>(nao) * (nao + 1) / 2;
    screen.compaction_order.reserve(static_cast<size_t>(triangle_pairs));
    for (int type = 0; type < pair_type_count; ++type) {
        const int begin = pair_locs[type];
        const int end = pair_locs[type + 1];
        if (begin < 0 || end < begin || end > ao_pair_count) {
            throw GintPlanError(INT8DFK_STATUS_INVALID_ARGUMENT,
                                "AO pair-type boundaries are not monotonic");
        }
        if (begin == end) continue;
        const ShellAoRange& first_bra = shell_ranges[pair_bra[begin]];
        const ShellAoRange& first_ket = shell_ranges[pair_ket[begin]];
        for (int a = 0; a < first_bra.sph_size; ++a) {
            for (int b = 0; b < first_ket.sph_size; ++b) {
                for (int pair = begin; pair < end; ++pair) {
                    const int bra = pair_bra[pair];
                    const int ket = pair_ket[pair];
                    if (bra < 0 || bra >= shell_count ||
                            ket < 0 || ket >= shell_count) {
                        throw GintPlanError(INT8DFK_STATUS_INVALID_ARGUMENT,
                                            "screened shell pair is out of range");
                    }
                    const ShellAoRange& bra_range = shell_ranges[bra];
                    const ShellAoRange& ket_range = shell_ranges[ket];
                    if (bra_range.sph_size != first_bra.sph_size ||
                            ket_range.sph_size != first_ket.sph_size) {
                        throw GintPlanError(
                            INT8DFK_STATUS_INVALID_ARGUMENT,
                            "AO pair type contains nonuniform spherical shells");
                    }
                    const int64_t sorted_mu = bra_range.sph_offset + a;
                    const int64_t sorted_nu = ket_range.sph_offset + b;
                    // gpu4pyscf.df.int3c2e.get_ao_pairs applies this mask in
                    // sorted AO space before `_ao_idx` restores original AO
                    // labels.  Applying it after ao_order is subtly different.
                    if (sorted_mu < sorted_nu) continue;
                    const int64_t mu = ao_order[sorted_mu];
                    const int64_t nu = ao_order[sorted_nu];
                    const int64_t high = std::max(mu, nu);
                    const int64_t low = std::min(mu, nu);
                    const int64_t packed = high * (high + 1) / 2 + low;
                    if (packed < 0 || packed >= triangle_pairs) {
                        throw GintPlanError(INT8DFK_STATUS_INVALID_ARGUMENT,
                                            "AO pair maps outside the triangle");
                    }
                    screen.compaction_order.push_back(
                        static_cast<int32_t>(packed));
                }
            }
        }
    }
    return screen;
}

std::vector<int32_t> screened_kc_offsets(const AoPairScreen& screen,
                                         int row_blocks_per_mu, int chunk) {
    // One entry per 128-row block.  Every block of a given mu carries the same
    // trip count because the mu-major row index is `mu * naux_pad + l`, so the
    // 128 rows of a block always share mu.  Empty mu keeps a single chunk: the
    // kernel must not see a zero-trip tile (uninitialised TMEM), and the A rows
    // are zero so the chunk contributes exactly nothing.  Same [1] correction as
    // `_muell_prepare`.
    const int64_t blocks = static_cast<int64_t>(screen.nao) * row_blocks_per_mu;
    std::vector<int32_t> offsets(static_cast<size_t>(blocks) + 1, 0);
    int64_t running = 0;
    for (int64_t mu = 0; mu < screen.nao; ++mu) {
        const int64_t k_eff = screen.row_offsets[static_cast<size_t>(mu) + 1] -
                              screen.row_offsets[static_cast<size_t>(mu)];
        const int64_t chunks = std::max<int64_t>((k_eff + chunk - 1) / chunk, 1);
        for (int64_t block = 0; block < row_blocks_per_mu; ++block) {
            running += chunks;
            offsets[static_cast<size_t>(mu * row_blocks_per_mu + block) + 1] =
                static_cast<int32_t>(running);
        }
    }
    if (running > static_cast<int64_t>(INT32_MAX)) {
        throw GintPlanError(INT8DFK_STATUS_UNSUPPORTED,
                            "screened kc offsets exceed int32");
    }
    return offsets;
}

std::vector<int32_t> triangle_compaction(const AoPairScreen& screen,
                                         int64_t* kept,
                                         std::vector<int32_t>* inverse) {
    const int64_t nao = screen.nao;
    const int64_t pairs = nao * (nao + 1) / 2;
    std::vector<int32_t> rank(static_cast<size_t>(pairs), -1);
    int64_t expected = 0;
    for (int64_t mu = 0; mu < nao; ++mu) {
        const int32_t begin = screen.row_offsets[static_cast<size_t>(mu)];
        const int32_t end = screen.row_offsets[static_cast<size_t>(mu) + 1];
        for (int32_t index = begin; index < end; ++index) {
            if (screen.columns[static_cast<size_t>(index)] <= mu) ++expected;
        }
    }

    int64_t running = 0;
    auto append = [&](int64_t packed) {
        if (packed < 0 || packed >= pairs ||
                rank[static_cast<size_t>(packed)] != -1) {
            throw GintPlanError(INT8DFK_STATUS_INVALID_ARGUMENT,
                                "AO pair compaction order is not unique");
        }
        rank[static_cast<size_t>(packed)] = static_cast<int32_t>(running++);
        // The digit planes are compacted with the solve, so every consumer
        // that needs (mu, nu) for a surviving column -- the quantiser, the
        // decode arm -- reads it back through this inverse instead of
        // inverting `mu(mu+1)/2 + nu`.
        if (inverse) inverse->push_back(static_cast<int32_t>(packed));
    };
    if (!screen.compaction_order.empty()) {
        for (const int32_t packed : screen.compaction_order) append(packed);
    } else {
        // Retain the canonical fallback for an empty screen and for synthetic
        // callers that do not carry VHFOpt ordering metadata.
        for (int64_t mu = 0; mu < nao; ++mu) {
            const int32_t begin = screen.row_offsets[static_cast<size_t>(mu)];
            const int32_t end = screen.row_offsets[static_cast<size_t>(mu) + 1];
            for (int32_t index = begin; index < end; ++index) {
                const int64_t nu = screen.columns[static_cast<size_t>(index)];
                if (nu > mu) continue;
                append(mu * (mu + 1) / 2 + nu);
            }
        }
    }
    if (running != expected) {
        throw GintPlanError(INT8DFK_STATUS_INVALID_ARGUMENT,
                            "AO pair compaction order does not cover the screen");
    }
    if (running > static_cast<int64_t>(INT32_MAX)) {
        throw GintPlanError(INT8DFK_STATUS_UNSUPPORTED,
                            "surviving AO pairs exceed int32");
    }
    if (kept) *kept = running;
    return rank;
}

}  // namespace int8dfk::native
