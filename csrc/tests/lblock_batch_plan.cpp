#include "int8dfk_lblock_batch.hpp"

#include <array>
#include <cassert>
#include <cstdint>

int main() {
    using int8dfk::native::kLBlockBatchNoOffset;
    using int8dfk::native::make_lblock_batch_plan;

    // Typical UHF: alpha/beta ranks differ by one but pad to the same G1
    // layout.  The large output plane must therefore exist once, while the
    // small B/gamma state remains private to each spin.
    const auto uhf = make_lblock_batch_plan(
        2, std::array<int, 2>{361, 362}, 512, 384,
        1120, 1152, 1120, true, true);
    assert(uhf.consumers.size() == 2);
    assert(uhf.outputs.size() == 1);
    assert(uhf.transfer_passes_before() == 2);
    assert(uhf.transfer_passes_after() == 1);
    assert(uhf.consumers[0].output_slot == uhf.consumers[1].output_slot);
    assert(uhf.consumers[0].gamma_weights_offset !=
           uhf.consumers[1].gamma_weights_offset);
    assert(uhf.block_a_scales_offset != kLBlockBatchNoOffset);
    assert(uhf.outputs[0].offset % 256 == 0);
    const uint64_t uhf_one_output =
        UINT64_C(5) * 1152 * (UINT64_C(384) * 368);
    assert(uhf.output_bytes == uhf_one_output);
    assert(uhf.shared_tail_offset + uhf.shared_tail_bytes ==
           uhf.total_bytes);

    // Crossing an efficient 16-byte row boundary must preserve the exact
    // per-spin layouts; widening 352 columns to 368 merely to share a buffer
    // would restore avoidable work.
    const auto uhf_row_boundary = make_lblock_batch_plan(
        2, std::array<int, 2>{361, 352}, 512, 384,
        1120, 1152, 1120, true, true);
    assert(uhf_row_boundary.outputs.size() == 2);
    assert(uhf_row_boundary.consumers[0].ncol == 368);
    assert(uhf_row_boundary.consumers[1].ncol == 352);
    assert(uhf_row_boundary.consumers[0].output_slot !=
           uhf_row_boundary.consumers[1].output_slot);

    // A rank above the baked 512-column ceiling has a short final chunk.
    // Its different plane stride needs a second (small) output allocation,
    // and its G1 launch must use the smallest baked width covering the tail.
    // Both consumers still share one streamed L pass.
    const std::vector<int> full_njp_ladder{
        64, 128, 192, 256, 320, 384, 448, 512};
    const auto chunked = make_lblock_batch_plan(
        1, std::array<int, 2>{576, 0}, 512, 384,
        1024, 1024, 1024, false, false, full_njp_ladder);
    assert(chunked.consumers.size() == 2);
    assert(chunked.outputs.size() == 2);
    assert(chunked.consumers[0].nocc == 512);
    assert(chunked.consumers[0].ncol == 512);
    assert(chunked.consumers[0].call_njp == 512);
    assert(!chunked.consumers[0].last_chunk);
    assert(chunked.consumers[1].nocc == 64);
    assert(chunked.consumers[1].ncol == 64);
    assert(chunked.consumers[1].call_njp == 64);
    assert(chunked.consumers[1].last_chunk);
    assert(chunked.consumers[0].output_slot !=
           chunked.consumers[1].output_slot);
    assert(chunked.consumers[0].gamma_weights_offset ==
           kLBlockBatchNoOffset);
    assert(chunked.block_a_scales_offset == kLBlockBatchNoOffset);
    assert(chunked.transfer_passes_before() -
           chunked.transfer_passes_after() == 1);

    // A sparse/older manifest still rounds up to an actually baked key rather
    // than assuming every 64-column point exists.
    const std::vector<int> sparse_njp_ladder{128, 512};
    const auto sparse = make_lblock_batch_plan(
        1, std::array<int, 2>{576, 0}, 512, 384,
        1024, 1024, 1024, false, false, sparse_njp_ladder);
    assert(sparse.consumers[0].call_njp == 512);
    assert(sparse.consumers[1].call_njp == 128);

    const auto gly40 = make_lblock_batch_plan(
        1, std::array<int, 2>{605, 0}, 512, 384,
        2864, 2944, 2864, false, false, full_njp_ladder);
    assert(gly40.consumers.size() == 2);
    assert(gly40.consumers[0].nocc == 512);
    assert(gly40.consumers[0].call_njp == 512);
    assert(gly40.consumers[1].nocc == 93);
    assert(gly40.consumers[1].call_njp == 128);
    assert(gly40.consumers[0].nocc + gly40.consumers[1].nocc == 605);
    assert(gly40.consumers[0].call_njp +
           gly40.consumers[1].call_njp == 640);

    const auto single = make_lblock_batch_plan(
        1, std::array<int, 2>{361, 0}, 512, 384,
        1120, 1152, 1120, true, false);
    assert(single.consumers.size() == 1);
    assert(single.outputs.size() == 1);
    assert(single.transfer_passes_before() ==
           single.transfer_passes_after());
    return 0;
}
