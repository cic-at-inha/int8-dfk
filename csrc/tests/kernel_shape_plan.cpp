#include "int8dfk_kernel_shape.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

template <class Callable>
bool throws_shape_error(Callable&& callable) {
    try {
        callable();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (const std::overflow_error&) {
        return true;
    }
    return false;
}

}  // namespace

int main() {
    using int8dfk::native::align_kernel_width;
    using int8dfk::native::blocked_lblock_scale_index_unchecked;
    using int8dfk::native::kKernelAoAlignment;
    using int8dfk::native::kKernelNcolAlignment;
    using int8dfk::native::kKernelNjpAlignment;
    using int8dfk::native::make_ao_shape_plan;
    using int8dfk::native::make_k_call_shape_plan;
    using int8dfk::native::make_kp_shape_plan;
    using int8dfk::native::make_lblock_shape_plan;
    using int8dfk::native::make_digit_triangle_storage_plan;
    using int8dfk::native::lblock_count_for_span;
    using int8dfk::native::compact_lblock_rows_unchecked;
    using int8dfk::native::padded_lblock_rows_unchecked;

    std::vector<int> full_njp_ladder;
    for (int width = 64; width <= 512; width += 64) {
        full_njp_ladder.push_back(width);
    }
    std::vector<int> full_kp_ladder;
    for (int width = 128; width <= 4096; width += 128) {
        full_kp_ladder.push_back(width);
    }

    // Every AO shape takes exactly one mandatory 128-wide rounding step.
    for (int nao = 1; nao <= 10000; ++nao) {
        const auto plan = make_ao_shape_plan(nao);
        assert(plan.nao.logical == nao);
        assert(plan.nao.selected == ((nao + 127) / 128) * 128);
        assert(plan.nao.selected >= nao);
        assert(plan.nao.selected - nao < kKernelAoAlignment);
        assert(plan.b_nu.logical == nao);
        assert(plan.b_nu.selected == nao);
        assert(plan.b_nu.total_padding() == 0);
    }

    // KP compaction is shape-only: for every live screened width in the AOT
    // domain, select the first 128-wide bake and never exceed dense NAOP.
    for (int nao = 1; nao <= 4096; ++nao) {
        const std::array<int, 3> live_widths{
            1, std::max(1, nao / 2), nao};
        for (const int live : live_widths) {
            const auto compact = make_kp_shape_plan(
                nao, live, true, full_kp_ladder);
            assert(compact.supported);
            assert(compact.kp.aligned == ((live + 63) / 64) * 64);
            assert(compact.kp.selected == ((live + 127) / 128) * 128);
            assert(compact.kp.selected <= compact.dense_kp);
        }
        const auto dense = make_kp_shape_plan(
            nao, nao, false, full_kp_ladder);
        assert(dense.supported);
        assert(dense.kp.aligned == ((nao + 127) / 128) * 128);
        assert(dense.kp.selected == ((nao + 127) / 128) * 128);
    }
    const auto profile_gap = make_kp_shape_plan(
        521, 320, true, full_kp_ladder);
    assert(profile_gap.kp.aligned == 320);
    assert(profile_gap.kp.selected == 384);
    assert(profile_gap.kp.dispatch_padding() == 64);
    assert(!make_kp_shape_plan(
        5000, 4999, true, full_kp_ladder).supported);

    // The L plan covers every logical row exactly once.  Boundaries keep the
    // common balanced span, while the final physical/execution frame shrinks
    // to its own 128-row tile.  Thus aggregate padding is always below 128.
    const std::array<int, 7> requested_lspans{
        1, 128, 192, 256, 384, 512, 1000};
    for (int64_t naux = 1; naux <= 10000; ++naux) {
        for (const int requested : requested_lspans) {
            const auto plan = make_lblock_shape_plan(naux, requested);
            assert(plan.block_count > 0);
            assert(plan.block_count ==
                   lblock_count_for_span(naux, plan.span));
            assert(plan.span >= plan.max_live_rows);
            assert(plan.span % 128 == 0);
            int64_t covered = 0;
            for (int64_t block = 0; block < plan.block_count; ++block) {
                const int valid = plan.valid_rows(block);
                const int execution = plan.execution_span(block);
                assert(valid > 0 && valid <= plan.span);
                assert(execution >= valid && execution <= plan.span);
                assert(execution % 128 == 0);
                if (block + 1 < plan.block_count) {
                    assert(execution == plan.span);
                }
                covered += valid;
            }
            assert(covered == naux);
            assert(plan.padding_rows() < 128);
            assert(plan.common_padding_rows() <
                   static_cast<uint64_t>(plan.span));
            assert(plan.common_padded_rows == static_cast<uint64_t>(
                padded_lblock_rows_unchecked(naux, requested)));
            assert(plan.padded_rows == static_cast<uint64_t>(
                compact_lblock_rows_unchecked(naux)));

            if (requested == 384) {
                constexpr int64_t test_nao = 7;
                std::vector<uint8_t> scale_slots(
                    static_cast<size_t>(plan.padded_rows * test_nao), 0);
                for (int64_t p = 0; p < naux; ++p) {
                    for (int64_t mu = 0; mu < test_nao; ++mu) {
                        const int64_t offset =
                            blocked_lblock_scale_index_unchecked(
                                p, mu, naux, test_nao, plan.span);
                        assert(offset >= 0);
                        assert(static_cast<uint64_t>(offset) <
                               plan.padded_rows * test_nao);
                        assert(scale_slots[static_cast<size_t>(offset)] == 0);
                        scale_slots[static_cast<size_t>(offset)] = 1;
                    }
                }
                assert(static_cast<uint64_t>(std::count(
                           scale_slots.begin(), scale_slots.end(), uint8_t{1})) ==
                       static_cast<uint64_t>(naux * test_nao));
            }
        }
        // Exact parity with the previous CUDA digit-row formula at the
        // production target.  Sharing the primitive changes ownership, not
        // storage addresses or bytes.
        constexpr int64_t target = 384;
        const int64_t old_blocks = (naux + target - 1) / target;
        const int64_t old_balanced = (naux + old_blocks - 1) / old_blocks;
        const int64_t old_span = ((old_balanced + 127) / 128) * 128;
        const int64_t old_stride =
            ((naux + old_span - 1) / old_span) * old_span;
        assert(padded_lblock_rows_unchecked(naux, target) == old_stride);
    }
    const auto unblocked = make_lblock_shape_plan(17, 0);
    assert(unblocked.block_count == 0 && unblocked.span == 0);

    // Raw digit storage is independent of the scheduling target and pays one
    // align128 auxiliary tail no matter how many L blocks later consume it.
    for (int64_t naux = 1; naux <= 10000; ++naux) {
        for (const uint64_t pairs : {UINT64_C(1), UINT64_C(17),
                                     UINT64_C(65537)}) {
            const auto storage = make_digit_triangle_storage_plan(
                naux, pairs, 5);
            assert(storage.row_stride == static_cast<uint64_t>(
                compact_lblock_rows_unchecked(naux)));
            assert(storage.row_stride - static_cast<uint64_t>(naux) < 128);
            assert(storage.raw_bytes == 5 * pairs * storage.row_stride);
        }
    }

    // Exhaust all occupied ranks far beyond the largest baked NJP.  The
    // planner must cover columns without gaps, keep each dispatch supported,
    // and pay only one final alignment tail per spin.
    for (int rank = 1; rank <= 10000; ++rank) {
        const auto rhf = make_k_call_shape_plan(
            1, std::array<int, 2>{rank, 0}, 512, 384, 1234,
            full_njp_ladder);
        assert(rhf.naop == 1280);
        assert(rhf.b_nu == 1234);
        assert(rhf.total_nocc == static_cast<uint64_t>(rank));
        assert(rhf.total_njp == static_cast<uint64_t>(
            align_kernel_width(rank, kKernelNjpAlignment)));
        assert(rhf.total_ncol == static_cast<uint64_t>(
            align_kernel_width(rank, kKernelNcolAlignment)));
        int expected_base = 0;
        for (const auto& consumer : rhf.consumers) {
            assert(consumer.spin == 0);
            assert(consumer.chunk_base == expected_base);
            assert(consumer.nocc > 0 && consumer.nocc <= 512);
            assert(std::find(full_njp_ladder.begin(), full_njp_ladder.end(),
                             consumer.njp) != full_njp_ladder.end());
            assert(consumer.njp >= consumer.nocc);
            assert(consumer.njp - consumer.nocc < 64);
            assert(consumer.ncol >= consumer.nocc);
            assert(consumer.ncol - consumer.nocc < 16);
            assert(consumer.output_kp == 384 * consumer.ncol);
            expected_base += consumer.nocc;
        }
        assert(expected_base == rank);
        assert(rhf.consumers.back().last_chunk);

        const int beta = rank - 1;
        const auto uhf = make_k_call_shape_plan(
            2, std::array<int, 2>{rank, beta}, 512, 384, 1234,
            full_njp_ladder);
        assert(uhf.total_nocc == static_cast<uint64_t>(rank + beta));
        assert(uhf.total_njp == static_cast<uint64_t>(
            align_kernel_width(rank, 64) +
            (beta ? align_kernel_width(beta, 64) : 0)));
    }

    // Every legal TRIDIR capacity has the same one-tail-only property; the
    // 512 case above is not a special molecule-size rule.
    for (int capacity = 64; capacity <= 512; capacity += 64) {
        for (int rank = 1; rank <= 4096; ++rank) {
            const auto plan = make_k_call_shape_plan(
                1, std::array<int, 2>{rank, 0}, capacity, 256, 777,
                full_njp_ladder);
            assert(plan.total_nocc == static_cast<uint64_t>(rank));
            assert(plan.total_njp == static_cast<uint64_t>(
                align_kernel_width(rank, kKernelNjpAlignment)));
            assert(plan.total_ncol == static_cast<uint64_t>(
                align_kernel_width(rank, kKernelNcolAlignment)));
            for (const auto& consumer : plan.consumers) {
                assert(consumer.nocc <= capacity);
                assert(consumer.njp ==
                       align_kernel_width(consumer.nocc, 64));
            }
        }
    }

    const std::vector<int> sparse_njp_ladder{128, 512};
    const auto sparse = make_k_call_shape_plan(
        1, std::array<int, 2>{605, 0}, 512, 384, 2864,
        sparse_njp_ladder);
    assert(sparse.consumers.size() == 2);
    assert(sparse.consumers[0].njp == 512);
    assert(sparse.consumers[1].njp == 128);

    const auto fixed_dense = make_k_call_shape_plan(
        1, std::array<int, 2>{80, 0}, 80, 256, 384, {}, 80);
    assert(fixed_dense.consumers.size() == 1);
    assert(fixed_dense.consumers[0].njp == 80);

    // NCOL retains the smallest efficient 16-byte row stride so every row can
    // use the production epilogue's 128-bit store.
    const auto efficient_ncol = make_k_call_shape_plan(
        1, std::array<int, 2>{17, 0}, 64, 128, 100,
        full_njp_ladder);
    assert(efficient_ncol.consumers.size() == 1);
    assert(efficient_ncol.consumers[0].ncol == 32);
    assert(efficient_ncol.consumers[0].output_kp == 128 * 32);

    // Consumer order cannot size reusable buffers: a smaller alpha spin may
    // precede a much wider beta spin.
    const auto asymmetric_uhf = make_k_call_shape_plan(
        2, std::array<int, 2>{93, 605}, 512, 384, 2864,
        full_njp_ladder);
    assert(asymmetric_uhf.consumers.front().njp == 128);
    assert(asymmetric_uhf.consumers.back().njp == 128);
    assert(asymmetric_uhf.max_njp == 512);
    assert(asymmetric_uhf.max_output_kp == 384 * 512);

    assert(throws_shape_error([] {
        (void)make_ao_shape_plan(0);
    }));
    assert(throws_shape_error([] {
        (void)make_digit_triangle_storage_plan(1, 0, 5);
    }));
    assert(throws_shape_error([] {
        (void)make_digit_triangle_storage_plan(
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<uint64_t>::max(), 5);
    }));
    assert(throws_shape_error([&] {
        (void)make_kp_shape_plan(100, 101, true, full_kp_ladder);
    }));
    assert(throws_shape_error([] {
        (void)int8dfk::native::select_smallest_supported_width(
            65, 64, std::vector<int>{96, 128});
    }));
    assert(throws_shape_error([] {
        (void)make_k_call_shape_plan(
            1, std::array<int, 2>{129, 0}, 129, 384, 100,
            std::vector<int>{64, 128});
    }));
    assert(throws_shape_error([] {
        (void)make_k_call_shape_plan(
            1, std::array<int, 2>{1, 0}, 1,
            std::numeric_limits<int>::max(), 1, {}, 1);
    }));
    return 0;
}
