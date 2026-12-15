#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace int8dfk::native {

// Host-only model of the P=1 L-block producer/consumer pipeline.  Disk reads
// and GPU consumption both remain in logical L order: because those deadlines
// are ordered, EDF does not justify reordering frames.  The policy question is
// instead whether prefetched frames occupy fixed-size slots or a shared byte
// budget that can hold more small compressed frames.
struct LBlockScheduleFrame {
    uint64_t io_bytes = 0;
    uint64_t compute_ns = 0;
};

struct LBlockPrefetchLimits {
    // Zero disables the corresponding limit.  The current ring is represented
    // by max_frames=NBUF.  A decoupled compressed-frame cache is represented by
    // max_bytes=NBUF*max_frame_bytes with max_frames=0.
    uint64_t max_frames = 0;
    uint64_t max_bytes = 0;
};

struct LBlockScheduleReceipt {
    std::vector<uint64_t> read_start_ns;
    std::vector<uint64_t> read_ready_ns;
    std::vector<uint64_t> compute_start_ns;
    std::vector<uint64_t> compute_done_ns;
    std::vector<uint64_t> exposed_wait_ns_by_frame;
    uint64_t read_bytes = 0;
    uint64_t total_compute_ns = 0;
    uint64_t total_elapsed_ns = 0;
    uint64_t exposed_wait_ns = 0;
    uint64_t max_exposed_wait_ns = 0;
    uint64_t disk_idle_ns = 0;
    uint64_t peak_prefetch_frames = 0;
    uint64_t peak_prefetch_bytes = 0;
};

struct LBlockSteadyStateReceipt {
    std::vector<uint64_t> exposed_wait_ns_by_frame;
    uint64_t pass_read_bytes = 0;
    uint64_t pass_compute_ns = 0;
    uint64_t pass_elapsed_ns = 0;
    uint64_t pass_exposed_wait_ns = 0;
    uint64_t pass_max_exposed_wait_ns = 0;
    uint64_t peak_prefetch_frames = 0;
    uint64_t peak_prefetch_bytes = 0;
    // Inter-call idle window modelled before each pass (see gap_ns below).
    uint64_t pass_gap_ns = 0;
};

namespace schedule_detail {

inline uint64_t checked_add(uint64_t left, uint64_t right,
                            const char* label) {
    if (left > std::numeric_limits<uint64_t>::max() - right) {
        throw std::overflow_error(label);
    }
    return left + right;
}

inline uint64_t transfer_ns(uint64_t bytes, uint64_t bytes_per_second) {
    if (!bytes) return 0;
    if (!bytes_per_second) {
        throw std::invalid_argument("L-block bandwidth must be positive");
    }
    constexpr uint64_t kNsPerSecond = UINT64_C(1000000000);
    const uint64_t whole_seconds = bytes / bytes_per_second;
    const uint64_t remainder = bytes % bytes_per_second;
    if (whole_seconds >
            std::numeric_limits<uint64_t>::max() / kNsPerSecond) {
        throw std::overflow_error("L-block transfer duration overflow");
    }
    uint64_t duration = whole_seconds * kNsPerSecond;
    if (!remainder) return duration;

    // ceil(remainder * 1e9 / bytes_per_second), without overflowing the
    // product for very large synthetic host-contract inputs.
    const long double fractional =
        static_cast<long double>(remainder) *
        static_cast<long double>(kNsPerSecond) /
        static_cast<long double>(bytes_per_second);
    const uint64_t rounded = static_cast<uint64_t>(fractional);
    return checked_add(duration,
                       rounded < fractional ? rounded + 1 : rounded,
                       "L-block transfer duration overflow");
}

}  // namespace schedule_detail

// Simulate a single aggregate disk service and a single ordered consumer.
// A read reserves its compressed-frame storage from read submission until the
// consumer starts that frame (the point at which an H2D staging implementation
// may return the host buffer).  This deliberately excludes decode/H2D details;
// callers put whichever non-overlappable time they want to protect into
// compute_ns.
inline LBlockScheduleReceipt simulate_lblock_prefetch(
        const std::vector<LBlockScheduleFrame>& frames,
        uint64_t bytes_per_second, LBlockPrefetchLimits limits) {
    if (!bytes_per_second &&
            std::any_of(frames.begin(), frames.end(),
                        [](const auto& frame) { return frame.io_bytes != 0; })) {
        throw std::invalid_argument("L-block bandwidth must be positive");
    }
    for (const auto& frame : frames) {
        if (limits.max_bytes && frame.io_bytes > limits.max_bytes) {
            throw std::invalid_argument(
                "L-block frame exceeds the prefetch byte budget");
        }
    }

    LBlockScheduleReceipt receipt;
    const size_t count = frames.size();
    receipt.read_start_ns.resize(count, 0);
    receipt.read_ready_ns.resize(count, 0);
    receipt.compute_start_ns.resize(count, 0);
    receipt.compute_done_ns.resize(count, 0);
    receipt.exposed_wait_ns_by_frame.resize(count, 0);

    uint64_t disk_cursor = 0;
    uint64_t compute_cursor = 0;
    for (size_t index = 0; index < count; ++index) {
        uint64_t read_start = disk_cursor;
        uint64_t active_frames = 0;
        uint64_t active_bytes = 0;
        for (;;) {
            active_frames = 0;
            active_bytes = 0;
            uint64_t next_release = std::numeric_limits<uint64_t>::max();
            for (size_t prior = 0; prior < index; ++prior) {
                if (receipt.compute_start_ns[prior] <= read_start) continue;
                if (frames[prior].io_bytes == 0) continue;   // synthetic gap frame: no storage
                ++active_frames;
                active_bytes = schedule_detail::checked_add(
                    active_bytes, frames[prior].io_bytes,
                    "L-block active prefetch bytes overflow");
                next_release = std::min(
                    next_release, receipt.compute_start_ns[prior]);
            }
            const bool frame_limit = limits.max_frames &&
                active_frames >= limits.max_frames;
            const bool byte_limit = limits.max_bytes &&
                active_bytes > limits.max_bytes - frames[index].io_bytes;
            if (!frame_limit && !byte_limit) break;
            if (next_release == std::numeric_limits<uint64_t>::max()) {
                throw std::logic_error(
                    "L-block prefetch limits cannot make progress");
            }
            read_start = next_release;
        }

        receipt.disk_idle_ns = schedule_detail::checked_add(
            receipt.disk_idle_ns, read_start - disk_cursor,
            "L-block disk idle time overflow");
        receipt.read_start_ns[index] = read_start;
        const uint64_t duration = schedule_detail::transfer_ns(
            frames[index].io_bytes, bytes_per_second);
        const uint64_t read_ready = schedule_detail::checked_add(
            read_start, duration, "L-block read-ready time overflow");
        receipt.read_ready_ns[index] = read_ready;
        disk_cursor = read_ready;

        const uint64_t compute_start = std::max(compute_cursor, read_ready);
        receipt.compute_start_ns[index] = compute_start;
        const uint64_t wait = read_ready > compute_cursor
            ? read_ready - compute_cursor : 0;
        receipt.exposed_wait_ns_by_frame[index] = wait;
        receipt.exposed_wait_ns = schedule_detail::checked_add(
            receipt.exposed_wait_ns, wait,
            "L-block exposed wait overflow");
        receipt.max_exposed_wait_ns = std::max(
            receipt.max_exposed_wait_ns, wait);
        compute_cursor = schedule_detail::checked_add(
            compute_start, frames[index].compute_ns,
            "L-block compute completion overflow");
        receipt.compute_done_ns[index] = compute_cursor;

        receipt.read_bytes = schedule_detail::checked_add(
            receipt.read_bytes, frames[index].io_bytes,
            "L-block read byte count overflow");
        receipt.total_compute_ns = schedule_detail::checked_add(
            receipt.total_compute_ns, frames[index].compute_ns,
            "L-block compute time overflow");
        receipt.peak_prefetch_frames = std::max(
            receipt.peak_prefetch_frames,
            active_frames + (frames[index].io_bytes ? 1 : 0));
        receipt.peak_prefetch_bytes = std::max(
            receipt.peak_prefetch_bytes,
            schedule_detail::checked_add(
                active_bytes, frames[index].io_bytes,
                "L-block peak prefetch bytes overflow"));
    }
    receipt.total_elapsed_ns = compute_cursor;
    return receipt;
}

// Prime the bounded producer/consumer state with complete passes, then report
// one additional pass.  This matches the persistent native ring: after its
// first call, reads issued near the tail prepare the next SCF call, so charging
// a cold frame-zero read to every cycle would overstate required bandwidth.
// `gap_ns` models the SCF work between two K calls (Fock/DIIS/eigh/...): a
// synthetic zero-byte frame of that duration follows every pass, so reads for
// the next pass may proceed during it, bounded by the frame/byte limits (a
// compressed-frame cache is `max_frames = NBUF + M` or `max_bytes`).  The
// reported pass covers the K window only (`pass_elapsed_ns` excludes the gap).
inline LBlockSteadyStateReceipt simulate_lblock_steady_state(
        const std::vector<LBlockScheduleFrame>& frames,
        uint64_t bytes_per_second, LBlockPrefetchLimits limits,
        uint64_t warmup_passes = 3, uint64_t gap_ns = 0) {
    LBlockSteadyStateReceipt steady;
    if (frames.empty()) return steady;
    steady.pass_gap_ns = gap_ns;
    if (!warmup_passes) {
        throw std::invalid_argument(
            "L-block steady-state model needs at least one warmup pass");
    }
    const uint64_t passes = schedule_detail::checked_add(
        warmup_passes, 1, "L-block steady-state pass count overflow");
    if (passes > static_cast<uint64_t>(
            std::numeric_limits<size_t>::max() / frames.size())) {
        throw std::overflow_error("L-block steady-state frame count overflow");
    }
    const size_t stride = frames.size() + (gap_ns ? 1 : 0);
    std::vector<LBlockScheduleFrame> repeated;
    repeated.reserve(stride * static_cast<size_t>(passes));
    for (uint64_t pass = 0; pass < passes; ++pass) {
        repeated.insert(repeated.end(), frames.begin(), frames.end());
        if (gap_ns) repeated.push_back(LBlockScheduleFrame{0, gap_ns});
    }
    const auto timeline = simulate_lblock_prefetch(
        repeated, bytes_per_second, limits);
    const size_t begin = stride * static_cast<size_t>(warmup_passes);
    const size_t end = begin + frames.size();
    const uint64_t pass_begin_ns = begin
        ? timeline.compute_done_ns[begin - 1] : 0;
    steady.pass_elapsed_ns = timeline.compute_done_ns[end - 1] - pass_begin_ns;
    steady.exposed_wait_ns_by_frame.reserve(frames.size());
    for (size_t index = 0; index < frames.size(); ++index) {
        const uint64_t wait = timeline.exposed_wait_ns_by_frame[begin + index];
        steady.exposed_wait_ns_by_frame.push_back(wait);
        steady.pass_exposed_wait_ns = schedule_detail::checked_add(
            steady.pass_exposed_wait_ns, wait,
            "L-block steady-state wait overflow");
        steady.pass_max_exposed_wait_ns = std::max(
            steady.pass_max_exposed_wait_ns, wait);
        steady.pass_read_bytes = schedule_detail::checked_add(
            steady.pass_read_bytes, frames[index].io_bytes,
            "L-block steady-state read bytes overflow");
        steady.pass_compute_ns = schedule_detail::checked_add(
            steady.pass_compute_ns, frames[index].compute_ns,
            "L-block steady-state compute time overflow");
    }
    steady.peak_prefetch_frames = timeline.peak_prefetch_frames;
    steady.peak_prefetch_bytes = timeline.peak_prefetch_bytes;
    return steady;
}

// Cold one-pass diagnostic.  Do not use this for repeated SCF cycle gates: the
// persistent ring intentionally moves frame-zero I/O into the preceding call.
inline uint64_t required_lblock_bandwidth_cold(
        const std::vector<LBlockScheduleFrame>& frames,
        LBlockPrefetchLimits limits, double max_ratio) {
    if (!(max_ratio >= 1.0)) {
        throw std::invalid_argument("L-block target ratio must be at least one");
    }
    uint64_t total_compute = 0;
    bool has_io = false;
    for (const auto& frame : frames) {
        total_compute = schedule_detail::checked_add(
            total_compute, frame.compute_ns,
            "L-block compute time overflow");
        has_io |= frame.io_bytes != 0;
    }
    if (!has_io) return 0;
    if (!total_compute) {
        throw std::invalid_argument(
            "L-block bandwidth gate needs nonzero compute time");
    }
    const long double target_exact =
        static_cast<long double>(total_compute) *
        static_cast<long double>(max_ratio);
    if (target_exact > static_cast<long double>(
            std::numeric_limits<uint64_t>::max())) {
        throw std::overflow_error("L-block target duration overflow");
    }
    uint64_t target_ns = static_cast<uint64_t>(target_exact);
    if (static_cast<long double>(target_ns) < target_exact) ++target_ns;
    const auto meets_gate = [&](uint64_t bandwidth) {
        try {
            const auto receipt = simulate_lblock_prefetch(
                frames, bandwidth, limits);
            return receipt.total_elapsed_ns <= target_ns;
        } catch (const std::overflow_error&) {
            // An intentionally tiny search probe can make the synthetic
            // timeline exceed uint64 nanoseconds.  That probe simply cannot
            // meet a finite gate; continue doubling the bandwidth.
            return false;
        }
    };

    uint64_t high = 1;
    while (!meets_gate(high)) {
        if (high > std::numeric_limits<uint64_t>::max() / 2) {
            high = std::numeric_limits<uint64_t>::max();
            if (!meets_gate(high)) {
                throw std::overflow_error(
                    "L-block target ratio requires unrepresentable bandwidth");
            }
            break;
        }
        high *= 2;
    }
    uint64_t low = 0;
    while (high - low > 1) {
        const uint64_t middle = low + (high - low) / 2;
        if (meets_gate(middle)) high = middle;
        else low = middle;
    }
    return high;
}

// Smallest integer byte/s rate whose modeled steady-state cycle is within
// max_ratio of compute-only time.  Per-frame compute_ns must represent the same
// overlap window as the empirical E2E baseline; the model cannot infer that
// boundary from payload size alone.
inline uint64_t required_lblock_bandwidth_steady(
        const std::vector<LBlockScheduleFrame>& frames,
        LBlockPrefetchLimits limits, double max_ratio,
        uint64_t warmup_passes = 3, uint64_t gap_ns = 0) {
    if (!(max_ratio >= 1.0)) {
        throw std::invalid_argument("L-block target ratio must be at least one");
    }
    uint64_t total_compute = 0;
    bool has_io = false;
    for (const auto& frame : frames) {
        total_compute = schedule_detail::checked_add(
            total_compute, frame.compute_ns,
            "L-block compute time overflow");
        has_io |= frame.io_bytes != 0;
    }
    if (!has_io) return 0;
    if (!total_compute) {
        throw std::invalid_argument(
            "L-block bandwidth gate needs nonzero compute time");
    }
    const long double target_exact =
        static_cast<long double>(total_compute) *
        static_cast<long double>(max_ratio);
    if (target_exact > static_cast<long double>(
            std::numeric_limits<uint64_t>::max())) {
        throw std::overflow_error("L-block target duration overflow");
    }
    uint64_t target_ns = static_cast<uint64_t>(target_exact);
    if (static_cast<long double>(target_ns) < target_exact) ++target_ns;
    const auto meets_gate = [&](uint64_t bandwidth) {
        try {
            return simulate_lblock_steady_state(
                       frames, bandwidth, limits, warmup_passes, gap_ns)
                       .pass_elapsed_ns <= target_ns;
        } catch (const std::overflow_error&) {
            return false;
        }
    };

    uint64_t high = 1;
    while (!meets_gate(high)) {
        if (high > std::numeric_limits<uint64_t>::max() / 2) {
            high = std::numeric_limits<uint64_t>::max();
            if (!meets_gate(high)) {
                throw std::overflow_error(
                    "L-block target ratio requires unrepresentable bandwidth");
            }
            break;
        }
        high *= 2;
    }
    uint64_t low = 0;
    while (high - low > 1) {
        const uint64_t middle = low + (high - low) / 2;
        if (meets_gate(middle)) high = middle;
        else low = middle;
    }
    return high;
}

}  // namespace int8dfk::native
