#include "int8dfk_lblock_schedule.hpp"

#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <vector>

int main() {
    using int8dfk::native::LBlockPrefetchLimits;
    using int8dfk::native::LBlockScheduleFrame;
    using int8dfk::native::required_lblock_bandwidth_cold;
    using int8dfk::native::required_lblock_bandwidth_steady;
    using int8dfk::native::simulate_lblock_prefetch;
    using int8dfk::native::simulate_lblock_steady_state;

    constexpr uint64_t kGB = UINT64_C(1000000000);
    const auto one_second = simulate_lblock_prefetch(
        {{kGB, UINT64_C(250000000)}}, kGB, {});
    assert(one_second.read_ready_ns[0] == UINT64_C(1000000000));
    assert(one_second.total_elapsed_ns == UINT64_C(1250000000));
    assert(one_second.exposed_wait_ns == UINT64_C(1000000000));

    // Equal-size frames make a fixed two-slot ring and a byte pool with the
    // same physical budget exactly equivalent.
    const std::vector<LBlockScheduleFrame> equal = {
        {100, 20}, {100, 20}, {100, 20}, {100, 20}};
    const auto fixed_equal = simulate_lblock_prefetch(
        equal, UINT64_C(1000000000), LBlockPrefetchLimits{2, 0});
    const auto bytes_equal = simulate_lblock_prefetch(
        equal, UINT64_C(1000000000), LBlockPrefetchLimits{0, 200});
    assert(fixed_equal.read_start_ns == bytes_equal.read_start_ns);
    assert(fixed_equal.total_elapsed_ns == bytes_equal.total_elapsed_ns);

    // Under the identical 200-byte memory budget, variable-sized storage can
    // keep several 10-byte frames in flight.  Fixed slots release the second
    // slot before the final large frame can start and therefore expose more
    // read time.
    const std::vector<LBlockScheduleFrame> uneven = {
        {100, 20}, {10, 20}, {10, 20}, {10, 20}, {100, 20}};
    const auto fixed = simulate_lblock_prefetch(
        uneven, UINT64_C(1000000000), LBlockPrefetchLimits{2, 0});
    const auto byte_aware = simulate_lblock_prefetch(
        uneven, UINT64_C(1000000000), LBlockPrefetchLimits{0, 200});
    assert(byte_aware.total_elapsed_ns < fixed.total_elapsed_ns);
    assert(byte_aware.exposed_wait_ns < fixed.exposed_wait_ns);
    assert(byte_aware.peak_prefetch_bytes <= 200);
    assert(byte_aware.read_bytes == fixed.read_bytes);  // strict P=1

    const std::vector<LBlockScheduleFrame> threshold = {
        {kGB, UINT64_C(1000000000)}};
    const uint64_t required = required_lblock_bandwidth_cold(
        threshold, {}, 1.2);
    // Cold single-frame model: 1 GB/B + 1 s <= 1.2 s -> B >= 5 GB/s.
    assert(required == UINT64_C(5000000000));

    // The threshold search starts below any practical disk rate.  A multi-GB
    // campaign must treat uint64 timeline overflow at those tiny probes as a
    // failed probe, not abort the search.
    const std::vector<LBlockScheduleFrame> large_campaign(
        32, LBlockScheduleFrame{kGB, UINT64_C(1000000000)});
    assert(required_lblock_bandwidth_cold(
               large_campaign, LBlockPrefetchLimits{4, 0}, 1.2) > 0);

    const auto steady = simulate_lblock_steady_state(
        threshold, UINT64_C(1000000000), LBlockPrefetchLimits{1, 0});
    assert(steady.pass_read_bytes == kGB);  // one payload traversal per pass
    assert(steady.pass_compute_ns == UINT64_C(1000000000));
    assert(steady.pass_elapsed_ns == UINT64_C(1000000000));
    // Persistent-cycle gate: max(S/B, C) <= 1.2 C.
    assert(required_lblock_bandwidth_steady(
               threshold, LBlockPrefetchLimits{1, 0}, 1.2) ==
           UINT64_C(833333334));


    // one spare compressed slot (nbuf 2), the whole next-pass payload can move
    // during the gap at S/(C+gap), so the K window exposes nothing; with no
    // spare slot (nbuf 1) the same rate still exposes half the transfer.
    {
        const uint64_t gap = UINT64_C(1000000000);
        const uint64_t half_rate = UINT64_C(500000000);           // S/(C+gap)
        const auto cached = simulate_lblock_steady_state(
            threshold, half_rate, LBlockPrefetchLimits{2, 0}, 3, gap);
        assert(cached.pass_gap_ns == gap);
        assert(cached.pass_exposed_wait_ns == 0);
        assert(cached.pass_elapsed_ns == UINT64_C(1000000000));
        // Without the gap the same rate exposes half the transfer (S/B = 2C).
        const auto no_gap = simulate_lblock_steady_state(
            threshold, half_rate, LBlockPrefetchLimits{2, 0}, 3, 0);
        assert(no_gap.pass_exposed_wait_ns == UINT64_C(1000000000));
        // The gap halves the required steady rate once a slot can hold the
        // prefetched frame: 833 MB/s (no gap) -> 500 MB/s (gap = C, ratio 1.0).
        assert(required_lblock_bandwidth_steady(
                   threshold, LBlockPrefetchLimits{2, 0}, 1.0, 3, gap) ==
               UINT64_C(500000000));
        // Four equal frames, nbuf 2: a cache of two more frames (nbuf 4) lowers
        // the requirement further than the bare ring under the same gap.
        const std::vector<LBlockScheduleFrame> four(
            4, LBlockScheduleFrame{kGB / 4, UINT64_C(250000000)});
        assert(required_lblock_bandwidth_steady(
                   four, LBlockPrefetchLimits{4, 0}, 1.02, 3, gap) <
               required_lblock_bandwidth_steady(
                   four, LBlockPrefetchLimits{2, 0}, 1.02, 3, gap));
    }

    // Same shape/payload, but a longer consumer window (for example, larger
    // occupied rank) lowers the required rate.
    const std::vector<LBlockScheduleFrame> short_compute = {
        {kGB, UINT64_C(500000000)}};
    assert(required_lblock_bandwidth_steady(
               short_compute, LBlockPrefetchLimits{1, 0}, 1.2) >
           required_lblock_bandwidth_steady(
               threshold, LBlockPrefetchLimits{1, 0}, 1.2));

    // Same total compute, but reading the payload once per consumer doubles
    // the steady transfer work.  Consumer batching turns this P=2 schedule
    // back into the one-frame P=1 schedule above.
    const std::vector<LBlockScheduleFrame> two_passes = {
        {kGB, UINT64_C(500000000)},
        {kGB, UINT64_C(500000000)}};
    assert(required_lblock_bandwidth_steady(
               two_passes, LBlockPrefetchLimits{1, 0}, 1.2) >
           required_lblock_bandwidth_steady(
               threshold, LBlockPrefetchLimits{1, 0}, 1.2));

    // Equal total bytes and compute do not imply an equal threshold.  A large
    // frame facing a short local deadline raises the burst bound even though
    // the average-throughput term is unchanged.
    const std::vector<LBlockScheduleFrame> uniform_frames = {
        {kGB / 2, UINT64_C(500000000)},
        {kGB / 2, UINT64_C(500000000)}};
    const std::vector<LBlockScheduleFrame> bursty_frames = {
        {9 * kGB / 10, UINT64_C(500000000)},
        {kGB / 10, UINT64_C(500000000)}};
    assert(required_lblock_bandwidth_steady(
               bursty_frames, LBlockPrefetchLimits{1, 0}, 1.2) >
           required_lblock_bandwidth_steady(
               uniform_frames, LBlockPrefetchLimits{1, 0}, 1.2));

    const auto fixed_steady = simulate_lblock_steady_state(
        uneven, UINT64_C(1000000000), LBlockPrefetchLimits{2, 0});
    const auto byte_steady = simulate_lblock_steady_state(
        uneven, UINT64_C(1000000000), LBlockPrefetchLimits{0, 200});
    assert(byte_steady.pass_elapsed_ns <= fixed_steady.pass_elapsed_ns);
    assert(byte_steady.pass_read_bytes == fixed_steady.pass_read_bytes);

    bool rejected = false;
    try {
        (void)simulate_lblock_prefetch(
            {{201, 1}}, 1, LBlockPrefetchLimits{0, 200});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
    return 0;
}
