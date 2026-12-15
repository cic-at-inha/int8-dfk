#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace int8dfk::native {

// Kernel extents are deliberately planned from logical tensor shapes rather
// than molecule identities.  These alignments are execution contracts of the
// current fused64 kernels, not tuning guesses.
inline constexpr int kKernelAoAlignment = 128;
// G1 contracts KP in BKC=64 slices.  The current AOT profile is coarser
// (128..4096 in steps of 128), which is dispatch-profile padding rather than
// a kernel-shape requirement.  Dense A storage retains its historical
// 128-column row contract; screened TRIDIR can use any baked 64-wide key.
inline constexpr int kKernelKpAlignment = 64;
inline constexpr int kKernelDenseKpAlignment = 128;
// G1 code rows have a correct uchar4 fallback, but the production epilogue's
// 128-bit store requires every row start to remain 16-byte aligned.  A quiet
// B200 control showed that compacting this axis to four bytes made water90 G1
// 39.7% slower despite 2.6% less output.  Treat 16 as the smallest efficient
// execution width; this is a shape-only hardware rule, not molecule tuning.
inline constexpr int kKernelNcolAlignment = 16;
inline constexpr int kKernelNjpAlignment = 64;
inline constexpr int kKernelOutputKpAlignment = 128;

#if defined(__CUDACC__)
#define INT8DFK_SHAPE_HOST_DEVICE __host__ __device__
#else
#define INT8DFK_SHAPE_HOST_DEVICE
#endif

// Unchecked integer-only primitives are shared with CUDA address arithmetic.
// Public planners below validate positivity/overflow before calling them.
INT8DFK_SHAPE_HOST_DEVICE inline constexpr int64_t
align_kernel_width_unchecked(int64_t value, int64_t alignment) {
    return (1 + (value - 1) / alignment) * alignment;
}

INT8DFK_SHAPE_HOST_DEVICE inline constexpr int64_t
balanced_lblock_span_unchecked(int64_t naux, int64_t requested) {
    const int64_t target =
        requested > kKernelAoAlignment ? requested : kKernelAoAlignment;
    const int64_t target_blocks = 1 + (naux - 1) / target;
    const int64_t balanced = 1 + (naux - 1) / target_blocks;
    return align_kernel_width_unchecked(balanced, kKernelAoAlignment);
}

INT8DFK_SHAPE_HOST_DEVICE inline constexpr int64_t
padded_lblock_rows_unchecked(int64_t naux, int64_t requested) {
    const int64_t span = balanced_lblock_span_unchecked(naux, requested);
    return (1 + (naux - 1) / span) * span;
}

INT8DFK_SHAPE_HOST_DEVICE inline constexpr int64_t
lblock_count_for_span_unchecked(int64_t naux, int64_t span) {
    return 1 + (naux - 1) / span;
}

// A block boundary is always 128-aligned.  Therefore compacting only the
// final frame to its own 128-row execution tile makes the aggregate physical
// extent exactly align128(naux), independent of the scheduling target.
INT8DFK_SHAPE_HOST_DEVICE inline constexpr int64_t
compact_lblock_rows_unchecked(int64_t naux) {
    return align_kernel_width_unchecked(naux, kKernelAoAlignment);
}

INT8DFK_SHAPE_HOST_DEVICE inline constexpr int64_t
lblock_execution_span_unchecked(int64_t naux, int64_t common_span,
                                int64_t block_index) {
    const int64_t begin = block_index * common_span;
    const int64_t valid = naux - begin < common_span
        ? naux - begin : common_span;
    return align_kernel_width_unchecked(valid, kKernelAoAlignment);
}

// Scale frames are concatenated block-major.  Earlier blocks have the common
// pitch, so the compact final frame starts at the same offset it did before;
// only its per-mu row pitch changes.
INT8DFK_SHAPE_HOST_DEVICE inline constexpr int64_t
blocked_lblock_scale_index_unchecked(int64_t p, int64_t mu, int64_t naux,
                                     int64_t nao, int64_t common_span) {
    const int64_t block = p / common_span;
    const int64_t span = lblock_execution_span_unchecked(
        naux, common_span, block);
    return block * nao * common_span + mu * span + p % common_span;
}

#undef INT8DFK_SHAPE_HOST_DEVICE

namespace shape_detail {

inline uint64_t checked_add(uint64_t left, uint64_t right,
                            const char* label) {
    if (left > std::numeric_limits<uint64_t>::max() - right) {
        throw std::overflow_error(label);
    }
    return left + right;
}

inline uint64_t checked_mul(uint64_t left, uint64_t right,
                            const char* label) {
    if (right && left > std::numeric_limits<uint64_t>::max() / right) {
        throw std::overflow_error(label);
    }
    return left * right;
}

inline int checked_int(uint64_t value, const char* label) {
    if (value > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error(label);
    }
    return static_cast<int>(value);
}

inline uint64_t align_up(uint64_t value, uint64_t alignment,
                         const char* label) {
    if (!alignment) throw std::invalid_argument("kernel width alignment is zero");
    const uint64_t remainder = value % alignment;
    return remainder ? checked_add(value, alignment - remainder, label) : value;
}

}  // namespace shape_detail

struct KernelWidth {
    int logical = 0;
    int aligned = 0;
    int selected = 0;
    int alignment = 1;

    int alignment_padding() const { return aligned - logical; }
    int dispatch_padding() const { return selected - aligned; }
    int total_padding() const { return selected - logical; }
};

inline int align_kernel_width(int logical, int alignment,
                              const char* label = "kernel width exceeds int32") {
    if (logical <= 0) {
        throw std::invalid_argument("kernel width must be positive");
    }
    if (alignment <= 0) {
        throw std::invalid_argument("kernel width alignment must be positive");
    }
    return shape_detail::checked_int(
        shape_detail::align_up(static_cast<uint64_t>(logical),
                               static_cast<uint64_t>(alignment), label),
        label);
}

// Return the smallest actually supported execution width that covers the
// logical extent after its mandatory alignment.  The support list need not be
// sorted; malformed keys are rejected so a bad manifest cannot silently
// become a molecule-specific fallback.
inline int select_smallest_supported_width(
        int logical, int alignment, const std::vector<int>& supported,
        const char* missing_message = "no supported kernel width covers shape") {
    const int natural = align_kernel_width(logical, alignment);
    if (supported.empty()) return natural;

    int selected = 0;
    for (const int width : supported) {
        if (width <= 0 || width % alignment != 0) {
            throw std::invalid_argument("malformed supported kernel width");
        }
        if (width >= natural && (!selected || width < selected)) {
            selected = width;
        }
    }
    if (!selected) throw std::invalid_argument(missing_message);
    return selected;
}

struct AoShapePlan {
    KernelWidth nao;
    // TRIDIR's MO coefficient payload is indexed by the logical AO number.
    // Unlike the G1/G2 output M extent, this axis is not an MMA tile and has
    // no 128-column alignment requirement.  Keeping it in the common plan
    // prevents callers from silently aliasing it to NAOP or compacted KP.
    KernelWidth b_nu;
};

inline AoShapePlan make_ao_shape_plan(int nao) {
    AoShapePlan plan;
    plan.nao.logical = nao;
    plan.nao.alignment = kKernelAoAlignment;
    plan.nao.aligned = align_kernel_width(nao, kKernelAoAlignment,
                                         "NAOP exceeds int32");
    plan.nao.selected = plan.nao.aligned;
    plan.b_nu.logical = nao;
    plan.b_nu.alignment = 1;
    plan.b_nu.aligned = nao;
    plan.b_nu.selected = nao;
    return plan;
}

struct KpShapePlan {
    int nao = 0;
    bool compact_screened = false;
    KernelWidth kp;
    int dense_kp = 0;
    bool supported = true;
};

// A screened map addresses only the widest surviving row.  Dense/analytic
// maps still address nu directly and therefore pass compact_screened=false.
// When a support list is supplied, selection is bounded by dense_kp: choosing
// a width wider than the ordinary dense layout can never reduce work.
inline KpShapePlan make_kp_shape_plan(
        int nao, int live_columns, bool compact_screened,
        const std::vector<int>& supported_kps = {}) {
    const auto ao = make_ao_shape_plan(nao);
    if (live_columns <= 0 || live_columns > nao) {
        throw std::invalid_argument("KP live width is outside the AO range");
    }

    KpShapePlan plan;
    plan.nao = nao;
    plan.compact_screened = compact_screened;
    plan.dense_kp = ao.nao.selected;
    plan.kp.logical = compact_screened ? live_columns : nao;
    plan.kp.alignment = compact_screened
        ? kKernelKpAlignment : kKernelDenseKpAlignment;
    plan.kp.aligned = align_kernel_width(
        plan.kp.logical, plan.kp.alignment, "KP exceeds int32");

    if (supported_kps.empty()) {
        plan.kp.selected = plan.kp.aligned;
        return plan;
    }
    int selected = 0;
    for (const int width : supported_kps) {
        if (width <= 0 || width % plan.kp.alignment != 0) {
            throw std::invalid_argument("malformed supported KP width");
        }
        if (width >= plan.kp.aligned && width <= plan.dense_kp &&
                (!selected || width < selected)) {
            selected = width;
        }
    }
    plan.kp.selected = selected;
    plan.supported = selected != 0;
    return plan;
}

struct LBlockShapePlan {
    int64_t naux = 0;
    int requested = 0;
    int64_t block_count = 0;
    int max_live_rows = 0;
    int span = 0;
    // Historical fixed-period storage/execution extent.  It remains useful as
    // the maximum ring-slot pitch and as an explicit "before" receipt.
    uint64_t common_padded_rows = 0;
    // Actual variable-frame extent: full spans followed by align128(l_valid).
    uint64_t padded_rows = 0;

    int64_t block_begin(int64_t block_index) const {
        if (block_index < 0 || block_index >= block_count) {
            throw std::out_of_range("L-block index is outside shape plan");
        }
        return block_index * static_cast<int64_t>(span);
    }

    int valid_rows(int64_t block_index) const {
        const int64_t begin = block_begin(block_index);
        return static_cast<int>(std::min<int64_t>(span, naux - begin));
    }

    int execution_span(int64_t block_index) const {
        (void)valid_rows(block_index);  // validates the index
        return shape_detail::checked_int(
            static_cast<uint64_t>(lblock_execution_span_unchecked(
                naux, span, block_index)),
            "L-block execution span exceeds int32");
    }

    uint64_t padding_rows() const {
        return padded_rows - static_cast<uint64_t>(naux);
    }

    uint64_t common_padding_rows() const {
        return common_padded_rows - static_cast<uint64_t>(naux);
    }
};

// Persistent/raw triangle storage has one auxiliary-row pitch for every digit
// plane and screened AO-pair row.  It is deliberately independent of the
// L-block scheduling span: only a single align128(naux) tail is permitted.
// Keeping the byte derivation here lets setup, materialization and receipts
// prove they refer to the same tensor rather than merely sharing a comment.
struct DigitTriangleStoragePlan {
    int64_t naux = 0;
    uint64_t pair_count = 0;
    int planes = 0;
    uint64_t row_stride = 0;
    uint64_t raw_bytes = 0;
};

inline DigitTriangleStoragePlan make_digit_triangle_storage_plan(
        int64_t naux, uint64_t pair_count, int planes) {
    if (naux <= 0 || !pair_count || planes <= 0) {
        throw std::invalid_argument(
            "digit triangle storage requires positive extents");
    }
    DigitTriangleStoragePlan plan;
    plan.naux = naux;
    plan.pair_count = pair_count;
    plan.planes = planes;
    plan.row_stride = shape_detail::align_up(
        static_cast<uint64_t>(naux),
        static_cast<uint64_t>(kKernelAoAlignment),
        "digit triangle row stride overflows uint64");
    plan.raw_bytes = shape_detail::checked_mul(
        shape_detail::checked_mul(
            static_cast<uint64_t>(planes), pair_count,
            "digit triangle plane-pair count overflows uint64"),
        plan.row_stride,
        "digit triangle raw bytes overflow uint64");
    return plan;
}

// Preserve the established balanced boundaries, but do not make their maximum
// span a tensor extent.  Every non-final frame uses `span`; the final frame is
// encoded and dispatched at align128(valid_rows).  This keeps scheduling
// stable while bounding unavoidable L padding to 127 rows for every molecule.
inline LBlockShapePlan make_lblock_shape_plan(int64_t naux, int requested) {
    if (naux <= 0) {
        throw std::invalid_argument("L-block planning requires positive naux");
    }
    LBlockShapePlan plan;
    plan.naux = naux;
    plan.requested = requested;
    if (requested <= 0) return plan;

    const int64_t span = balanced_lblock_span_unchecked(naux, requested);
    if (span > std::numeric_limits<int>::max()) {
        throw std::overflow_error("balanced L-block width exceeds int32");
    }
    plan.span = static_cast<int>(span);
    // Storage/runtime boundaries advance by the selected common span, not by
    // the pre-padding balanced estimate.  Recompute the executable block
    // count so no padded-away target block appears as an empty frame.
    plan.block_count = lblock_count_for_span_unchecked(naux, plan.span);
    plan.max_live_rows = static_cast<int>(
        std::min<int64_t>(naux, plan.span));
    plan.common_padded_rows = shape_detail::checked_mul(
        static_cast<uint64_t>(plan.block_count),
        static_cast<uint64_t>(plan.span), "padded L-block rows overflow");
    plan.padded_rows = static_cast<uint64_t>(
        compact_lblock_rows_unchecked(naux));
    return plan;
}

inline int64_t lblock_count_for_span(int64_t naux, int span) {
    if (naux <= 0 || span <= 0 ||
            span % kKernelAoAlignment != 0) {
        throw std::invalid_argument(
            "L-block count requires positive 128-aligned extents");
    }
    return lblock_count_for_span_unchecked(naux, span);
}

inline int output_kp_for_lspan(int l_span, int ncol) {
    if (l_span <= 0 || ncol <= 0) {
        throw std::invalid_argument("output KP needs positive extents");
    }
    const uint64_t logical = shape_detail::checked_mul(
        static_cast<uint64_t>(l_span), static_cast<uint64_t>(ncol),
        "logical output KP overflows uint64");
    return shape_detail::checked_int(
        shape_detail::align_up(
            logical, kKernelOutputKpAlignment,
            "output KP alignment overflows uint64"),
        "output KP exceeds int32");
}

struct KConsumerShape {
    int spin = 0;
    int chunk_base = 0;
    int nocc_total = 0;
    int nocc = 0;
    int columns_per_chunk = 0;
    int ncol = 0;
    int njp = 0;
    int l_span = 0;
    int output_kp = 0;
    bool last_chunk = false;
};

struct KCallShapePlan {
    int spin_count = 0;
    std::array<int, 2> occupied{0, 0};
    int chunk_capacity = 0;
    int nao = 0;
    int naop = 0;
    int b_nu = 0;
    int l_span = 0;
    std::vector<KConsumerShape> consumers;
    int max_nocc = 0;
    int max_ncol = 0;
    int max_njp = 0;
    int max_output_kp = 0;
    uint64_t total_nocc = 0;
    uint64_t total_ncol = 0;
    uint64_t total_njp = 0;

    const KConsumerShape& consumer(int spin, int chunk_base) const {
        for (const auto& shape : consumers) {
            if (shape.spin == spin && shape.chunk_base == chunk_base) {
                return shape;
            }
        }
        throw std::out_of_range("K consumer is absent from shape plan");
    }
};

// fixed_njp is used only by the historical dense arm, whose dispatch key is
// selected once for the complete call.  TRIDIR passes fixed_njp=0 and an AOT
// ladder so every occupied tail takes the smallest baked 64-wide key.
inline KCallShapePlan make_k_call_shape_plan(
        int spin_count, const std::array<int, 2>& occupied,
        int chunk_capacity, int l_span, int nao,
        const std::vector<int>& supported_njps = {}, int fixed_njp = 0) {
    if (spin_count < 1 || spin_count > 2 || chunk_capacity <= 0 ||
            l_span <= 0 || nao <= 0 || fixed_njp < 0) {
        throw std::invalid_argument("invalid K-call shape");
    }
    if (fixed_njp && !supported_njps.empty()) {
        throw std::invalid_argument(
            "K-call shape cannot combine fixed and per-tail NJP policies");
    }

    KCallShapePlan plan;
    plan.spin_count = spin_count;
    plan.occupied = occupied;
    plan.chunk_capacity = chunk_capacity;
    plan.nao = nao;
    const auto ao = make_ao_shape_plan(nao);
    plan.naop = ao.nao.selected;
    plan.b_nu = ao.b_nu.selected;
    plan.l_span = l_span;

    for (int spin = 0; spin < spin_count; ++spin) {
        const int nocc_total = occupied[static_cast<size_t>(spin)];
        if (nocc_total < 0) {
            throw std::invalid_argument("negative occupied rank");
        }
        if (!nocc_total) continue;
        const int columns_per_chunk = std::min(nocc_total, chunk_capacity);
        int chunk_base = 0;
        while (chunk_base < nocc_total) {
            KConsumerShape shape;
            shape.spin = spin;
            shape.chunk_base = chunk_base;
            shape.nocc_total = nocc_total;
            shape.nocc = std::min(columns_per_chunk,
                                  nocc_total - chunk_base);
            shape.columns_per_chunk = columns_per_chunk;
            shape.ncol = align_kernel_width(
                shape.nocc, kKernelNcolAlignment, "NCOL exceeds int32");
            if (fixed_njp) {
                if (fixed_njp < shape.nocc) {
                    throw std::invalid_argument(
                        "fixed NJP does not cover occupied chunk");
                }
                shape.njp = fixed_njp;
            } else {
                shape.njp = select_smallest_supported_width(
                    shape.nocc, kKernelNjpAlignment, supported_njps,
                    "no baked NJP covers occupied chunk");
            }
            shape.l_span = l_span;
            shape.output_kp = output_kp_for_lspan(l_span, shape.ncol);
            shape.last_chunk = chunk_base + shape.nocc >= nocc_total;

            plan.max_nocc = std::max(plan.max_nocc, shape.nocc);
            plan.max_ncol = std::max(plan.max_ncol, shape.ncol);
            plan.max_njp = std::max(plan.max_njp, shape.njp);
            plan.max_output_kp = std::max(
                plan.max_output_kp, shape.output_kp);
            plan.total_nocc = shape_detail::checked_add(
                plan.total_nocc, static_cast<uint64_t>(shape.nocc),
                "total occupied width overflows uint64");
            plan.total_ncol = shape_detail::checked_add(
                plan.total_ncol, static_cast<uint64_t>(shape.ncol),
                "total NCOL width overflows uint64");
            plan.total_njp = shape_detail::checked_add(
                plan.total_njp, static_cast<uint64_t>(shape.njp),
                "total NJP width overflows uint64");
            plan.consumers.push_back(shape);
            // Advance by the live tail, not by the nominal capacity.  The
            // final sum is exactly nocc_total and therefore cannot overflow
            // int32 even when the logical rank itself is INT_MAX.
            chunk_base = shape.chunk_base + shape.nocc;
        }
    }
    return plan;
}

}  // namespace int8dfk::native
