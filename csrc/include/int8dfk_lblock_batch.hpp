#pragma once

#include "int8dfk_kernel_shape.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace int8dfk::native {

// Host-only description of the consumers that can share one streamed
// auxiliary (L) block.  Keeping this arithmetic outside the CUDA execution
// loop makes the memory contract testable without reserving a GPU.
inline constexpr uint64_t kLBlockBatchNoOffset =
    std::numeric_limits<uint64_t>::max();

struct LBlockBatchConsumer {
    int spin = 0;
    int chunk_base = 0;
    int nocc_total = 0;
    int nocc = 0;
    int columns_per_chunk = 0;
    int ncol = 0;
    int call_njp = 0;
    int output_kp = 0;
    int output_slot = 0;
    int split_k = 1;
    bool last_chunk = false;

    uint64_t b_codes_offset = kLBlockBatchNoOffset;
    uint64_t b_scales_offset = kLBlockBatchNoOffset;
    uint64_t output_base_offset = kLBlockBatchNoOffset;
    uint64_t maximum_norm_offset = kLBlockBatchNoOffset;
    uint64_t gamma_weights_offset = kLBlockBatchNoOffset;
};

struct LBlockBatchOutput {
    int ncol = 0;
    int output_kp = 0;
    uint64_t offset = kLBlockBatchNoOffset;
    uint64_t bytes = 0;
};

struct LBlockBatchPlan {
    std::vector<LBlockBatchConsumer> consumers;
    std::vector<LBlockBatchOutput> outputs;
    uint64_t block_a_scales_offset = kLBlockBatchNoOffset;
    uint64_t shared_tail_offset = kLBlockBatchNoOffset;
    uint64_t consumer_state_bytes = 0;
    uint64_t output_bytes = 0;
    uint64_t shared_tail_bytes = 0;
    uint64_t total_bytes = 0;

    uint64_t transfer_passes_before() const {
        return static_cast<uint64_t>(consumers.size());
    }

    uint64_t transfer_passes_after() const {
        return consumers.empty() ? 0 : 1;
    }
};

namespace detail {

inline uint64_t lblock_checked_add(uint64_t left, uint64_t right) {
    if (left > std::numeric_limits<uint64_t>::max() - right) {
        throw std::overflow_error("L-block consumer-batch byte count overflow");
    }
    return left + right;
}

inline uint64_t lblock_checked_mul(uint64_t left, uint64_t right) {
    if (right && left > std::numeric_limits<uint64_t>::max() / right) {
        throw std::overflow_error("L-block consumer-batch byte count overflow");
    }
    return left * right;
}

inline uint64_t lblock_align(uint64_t value, uint64_t alignment) {
    if (!alignment) {
        throw std::invalid_argument("L-block consumer-batch alignment is zero");
    }
    const uint64_t remainder = value % alignment;
    return remainder ? lblock_checked_add(value, alignment - remainder) : value;
}

inline int lblock_checked_int(uint64_t value, const char* label) {
    if (value > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error(label);
    }
    return static_cast<int>(value);
}

}  // namespace detail

inline int select_lblock_consumer_njp(
        int live_columns, const std::vector<int>& supported_njps = {}) {
    return select_smallest_supported_width(
        live_columns, kKernelNjpAlignment, supported_njps,
        "no baked NJP covers an L-block consumer chunk");
}

// Build the exact stream-ordered scratch layout used by core.cpp.  Output
// codes are the large object, so consumers with the same (ncol, output_kp)
// share one plane: G1 overwrites every live byte and the padding is initialized
// once.  A final short occupied chunk receives its own, smaller plane instead
// of forcing a full-buffer clear before every L block.
// `supported_njps`: baked G1 widths for the selected KP/layout.  Each consumer
// takes the smallest supported width that covers *its live chunk*.  In
// particular, a short final chunk must not inherit the full chunk's NJP: doing
// so turns rank 605 into 512+512 work instead of 512+128.  An empty list keeps
// the host-only/default contract at the natural align64(nocc) width.
inline LBlockBatchPlan make_lblock_batch_plan(
        const KCallShapePlan& k_shape, bool gamma_from_codes,
        bool needs_block_a_scales) {
    if (k_shape.spin_count < 1 || k_shape.spin_count > 2 ||
            k_shape.l_span <= 0 || k_shape.nao <= 0 ||
            k_shape.naop < k_shape.nao || k_shape.b_nu != k_shape.nao) {
        throw std::invalid_argument("invalid L-block consumer-batch shape");
    }
    const int l_span = k_shape.l_span;
    const int nao = k_shape.nao;
    const int naop = k_shape.naop;
    const int b_nu = k_shape.b_nu;

    LBlockBatchPlan plan;
    for (const auto& call_shape : k_shape.consumers) {
            LBlockBatchConsumer consumer;
            consumer.spin = call_shape.spin;
            consumer.chunk_base = call_shape.chunk_base;
            consumer.nocc_total = call_shape.nocc_total;
            consumer.nocc = call_shape.nocc;
            consumer.columns_per_chunk = call_shape.columns_per_chunk;
            consumer.ncol = call_shape.ncol;
            consumer.call_njp = call_shape.njp;
            consumer.output_kp = call_shape.output_kp;
            consumer.last_chunk = call_shape.last_chunk;

            int output_slot = -1;
            for (size_t slot = 0; slot < plan.outputs.size(); ++slot) {
                const auto& output = plan.outputs[slot];
                if (output.ncol == consumer.ncol &&
                        output.output_kp == consumer.output_kp) {
                    output_slot = static_cast<int>(slot);
                    break;
                }
            }
            if (output_slot < 0) {
                output_slot = static_cast<int>(plan.outputs.size());
                plan.outputs.push_back(LBlockBatchOutput{
                    consumer.ncol, consumer.output_kp,
                    kLBlockBatchNoOffset, 0});
            }
            consumer.output_slot = output_slot;
            plan.consumers.push_back(consumer);
    }

    uint64_t cursor = 0;
    for (auto& consumer : plan.consumers) {
        consumer.b_codes_offset = cursor;
        cursor = detail::lblock_checked_add(
            cursor, detail::lblock_align(
                detail::lblock_checked_mul(
                    detail::lblock_checked_mul(5,
                        static_cast<uint64_t>(consumer.call_njp)),
                    static_cast<uint64_t>(b_nu)), 16));
        consumer.b_scales_offset = cursor;
        cursor = detail::lblock_checked_add(
            cursor, detail::lblock_align(
                detail::lblock_checked_mul(
                    static_cast<uint64_t>(consumer.call_njp), sizeof(double)),
                16));
        consumer.output_base_offset = cursor;
        cursor = detail::lblock_checked_add(
            cursor, detail::lblock_align(
                detail::lblock_checked_mul(
                    static_cast<uint64_t>(naop), sizeof(double)), 16));
        consumer.maximum_norm_offset = cursor;
        cursor = detail::lblock_checked_add(
            cursor, detail::lblock_align(sizeof(double), 16));
        if (gamma_from_codes) {
            consumer.gamma_weights_offset = cursor;
            cursor = detail::lblock_checked_add(
                cursor, detail::lblock_align(
                    detail::lblock_checked_mul(
                        detail::lblock_checked_mul(
                            static_cast<uint64_t>(nao),
                            static_cast<uint64_t>(consumer.ncol)),
                        sizeof(double)), 16));
        }
    }
    plan.consumer_state_bytes = cursor;

    if (needs_block_a_scales) {
        plan.block_a_scales_offset = cursor;
        cursor = detail::lblock_checked_add(
            cursor, detail::lblock_align(
                detail::lblock_checked_mul(
                    detail::lblock_checked_mul(
                        static_cast<uint64_t>(nao),
                        static_cast<uint64_t>(l_span)),
                    sizeof(double)), 16));
    }
    cursor = detail::lblock_align(cursor, 256);

    int max_output_kp = 0;
    for (auto& output : plan.outputs) {
        output.offset = cursor;
        output.bytes = detail::lblock_checked_mul(
            detail::lblock_checked_mul(5, static_cast<uint64_t>(naop)),
            static_cast<uint64_t>(output.output_kp));
        plan.output_bytes = detail::lblock_checked_add(
            plan.output_bytes, output.bytes);
        cursor = detail::lblock_checked_add(cursor, output.bytes);
        cursor = detail::lblock_align(cursor, 256);
        if (output.output_kp > max_output_kp) {
            max_output_kp = output.output_kp;
        }
    }

    plan.shared_tail_offset = cursor;
    const uint64_t mask_bytes = detail::lblock_align(
        detail::lblock_checked_mul(
            static_cast<uint64_t>(naop / 64),
            static_cast<uint64_t>(max_output_kp / 64)), 16);
    plan.shared_tail_bytes = mask_bytes;
    if (gamma_from_codes) {
        constexpr uint64_t kGammaRowsPerGroup = 8;
        const uint64_t gamma_groups =
            (static_cast<uint64_t>(nao) + kGammaRowsPerGroup - 1) /
            kGammaRowsPerGroup;
        const uint64_t gamma_partial_bytes = detail::lblock_align(
            detail::lblock_checked_mul(
                detail::lblock_checked_mul(
                    gamma_groups, static_cast<uint64_t>(l_span)),
                sizeof(double)), 16);
        if (gamma_partial_bytes > plan.shared_tail_bytes) {
            plan.shared_tail_bytes = gamma_partial_bytes;
        }
    }
    plan.total_bytes = detail::lblock_checked_add(
        cursor, plan.shared_tail_bytes);
    return plan;
}

// Compatibility wrapper for host callers.  Production constructs the
// KCallShapePlan once and passes it to both this scratch planner and the normal
// execution loop, preventing their width arithmetic from drifting apart.
inline LBlockBatchPlan make_lblock_batch_plan(
        int spin_count, const std::array<int, 2>& occupied,
        int aot_columns, int l_span, int nao, int naop, int b_nu,
        bool gamma_from_codes, bool needs_block_a_scales,
        const std::vector<int>& supported_njps = {}) {
    const auto k_shape = make_k_call_shape_plan(
        spin_count, occupied, aot_columns, l_span, nao, supported_njps);
    if (k_shape.naop != naop) {
        throw std::invalid_argument(
            "caller NAOP disagrees with the common K shape planner");
    }
    if (k_shape.b_nu != b_nu) {
        throw std::invalid_argument(
            "caller B-nu extent disagrees with the common K shape planner");
    }
    return make_lblock_batch_plan(
        k_shape, gamma_from_codes, needs_block_a_scales);
}

}  // namespace int8dfk::native
