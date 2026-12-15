// Copyright 2026 INT8-DFK Authors
// SPDX-License-Identifier: Apache-2.0
//
// Host-memory budget parsing and Linux cgroup containment helpers used by
// core.cpp to enforce bounded-memory streaming and pair-group spilling.

#ifndef INT8DFK_RESOURCE_GUARD_HPP
#define INT8DFK_RESOURCE_GUARD_HPP

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace int8dfk_resource_guard {

struct CgroupMemory {
    uint64_t current_bytes = 0;
    uint64_t maximum_bytes = 0;
};

// Parse a non-negative finite decimal gigabyte string (1 GB = 10^9 bytes)
// into an exact uint64_t byte count. Rejects empty, negative, non-finite,
// trailing-garbage, or overflowing values.
inline bool parse_decimal_gb_bytes(const std::string& text, uint64_t* out_bytes) {
    if (!out_bytes) return false;
    size_t start = 0;
    while (start < text.size() && std::isspace(static_cast<unsigned char>(text[start]))) {
        ++start;
    }
    size_t end = text.size();
    while (end > start && std::isspace(static_cast<unsigned char>(text[end - 1]))) {
        --end;
    }
    if (start == end) return false;
    const std::string trimmed = text.substr(start, end - start);
    if (trimmed[0] == '-' || trimmed[0] == '+') {
        if (trimmed[0] == '-') return false;
    }

    errno = 0;
    char* parse_end = nullptr;
    const double gb = std::strtod(trimmed.c_str(), &parse_end);
    if (errno == ERANGE || parse_end != trimmed.c_str() + trimmed.size()) {
        return false;
    }
    if (!std::isfinite(gb) || gb < 0.0) {
        return false;
    }

    constexpr double kDecimalGb = 1e9;
    const double scaled = gb * kDecimalGb;
    if (!std::isfinite(scaled) || scaled < 0.0) {
        return false;
    }
    // 2^64 as double (18446744073709551616.0); anything >= this overflows uint64_t.
    constexpr double kUint64Limit = 18446744073709551616.0;
    if (scaled >= kUint64Limit) {
        return false;
    }
    const double rounded = std::floor(scaled + 0.5);
    if (rounded >= kUint64Limit) {
        return false;
    }
    *out_bytes = static_cast<uint64_t>(rounded);
    return true;
}

namespace detail {

inline bool read_trimmed_file(const std::string& path, std::string* out) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::string line;
    if (!std::getline(in, line)) return false;
    while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) {
        line.pop_back();
    }
    size_t pos = 0;
    while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos]))) {
        ++pos;
    }
    *out = line.substr(pos);
    return !out->empty();
}

inline bool parse_uint64_strict(const std::string& s, uint64_t* out) {
    if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(s.c_str(), &end, 10);
    if (errno == ERANGE || end != s.c_str() + s.size()) return false;
    *out = static_cast<uint64_t>(val);
    return true;
}

inline std::vector<std::string> ancestor_cgroup_dirs(const std::string& mount_root,
                                                     const std::string& rel_path) {
    std::vector<std::string> dirs;
    std::string clean = rel_path;
    while (!clean.empty() && clean.front() == '/') clean.erase(clean.begin());
    while (!clean.empty() && clean.back() == '/') clean.pop_back();

    std::string cur = mount_root;
    dirs.push_back(cur);
    size_t pos = 0;
    while (pos < clean.size()) {
        const size_t slash = clean.find('/', pos);
        const std::string part =
            (slash == std::string::npos) ? clean.substr(pos) : clean.substr(pos, slash - pos);
        if (!part.empty()) {
            cur += "/" + part;
            dirs.push_back(cur);
        }
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    std::reverse(dirs.begin(), dirs.end());  // leaf to root
    return dirs;
}

}  // namespace detail

// Inspect the calling process's effective Linux cgroup v2 (or v1 fallback)
// memory limit and current usage. Returns false when no finite cgroup limit
// is enforced or the cgroup hierarchy cannot be read.
inline bool load_effective_cgroup_memory(CgroupMemory* out, std::string* error_out) {
    if (!out) {
        if (error_out) *error_out = "null output pointer";
        return false;
    }
    *out = CgroupMemory{};

    std::ifstream proc_cg("/proc/self/cgroup");
    if (!proc_cg.is_open()) {
        if (error_out) *error_out = "unable to open /proc/self/cgroup";
        return false;
    }

    std::string v2_rel;
    bool has_v2 = false;
    std::string v1_mem_rel;
    bool has_v1_mem = false;

    std::string line;
    while (std::getline(proc_cg, line)) {
        const size_t c1 = line.find(':');
        if (c1 == std::string::npos) continue;
        const size_t c2 = line.find(':', c1 + 1);
        if (c2 == std::string::npos) continue;
        const std::string id = line.substr(0, c1);
        const std::string controllers = line.substr(c1 + 1, c2 - c1 - 1);
        const std::string path = line.substr(c2 + 1);

        if (id == "0" && controllers.empty()) {
            v2_rel = path;
            has_v2 = true;
        } else {
            // Check comma-separated controller list for "memory"
            std::stringstream ss(controllers);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (item == "memory") {
                    v1_mem_rel = path;
                    has_v1_mem = true;
                    break;
                }
            }
        }
    }

    if (has_v2) {
        bool found_limit = false;
        uint64_t best_remaining = std::numeric_limits<uint64_t>::max();
        CgroupMemory best{};

        for (const std::string& dir : detail::ancestor_cgroup_dirs("/sys/fs/cgroup", v2_rel)) {
            std::string max_str;
            if (!detail::read_trimmed_file(dir + "/memory.max", &max_str)) continue;
            if (max_str == "max") continue;
            uint64_t max_bytes = 0;
            if (!detail::parse_uint64_strict(max_str, &max_bytes)) continue;

            std::string cur_str;
            uint64_t cur_bytes = 0;
            if (!detail::read_trimmed_file(dir + "/memory.current", &cur_str) ||
                !detail::parse_uint64_strict(cur_str, &cur_bytes)) {
                continue;
            }

            const uint64_t remaining = (cur_bytes < max_bytes) ? (max_bytes - cur_bytes) : 0;
            if (!found_limit || remaining < best_remaining ||
                (remaining == best_remaining && max_bytes < best.maximum_bytes)) {
                found_limit = true;
                best_remaining = remaining;
                best.current_bytes = cur_bytes;
                best.maximum_bytes = max_bytes;
            }
        }

        if (found_limit) {
            *out = best;
            return true;
        }
    }

    if (has_v1_mem) {
        // cgroup v1 encodes "unlimited" as a very large page-aligned sentinel (~2^63).
        constexpr uint64_t kV1UnlimitedThreshold = UINT64_C(1) << 60;
        bool found_limit = false;
        uint64_t best_remaining = std::numeric_limits<uint64_t>::max();
        CgroupMemory best{};

        for (const std::string& dir :
             detail::ancestor_cgroup_dirs("/sys/fs/cgroup/memory", v1_mem_rel)) {
            std::string max_str;
            uint64_t max_bytes = 0;
            if (!detail::read_trimmed_file(dir + "/memory.limit_in_bytes", &max_str) ||
                !detail::parse_uint64_strict(max_str, &max_bytes)) {
                continue;
            }
            if (max_bytes >= kV1UnlimitedThreshold) continue;

            std::string cur_str;
            uint64_t cur_bytes = 0;
            if (!detail::read_trimmed_file(dir + "/memory.usage_in_bytes", &cur_str) ||
                !detail::parse_uint64_strict(cur_str, &cur_bytes)) {
                continue;
            }

            const uint64_t remaining = (cur_bytes < max_bytes) ? (max_bytes - cur_bytes) : 0;
            if (!found_limit || remaining < best_remaining ||
                (remaining == best_remaining && max_bytes < best.maximum_bytes)) {
                found_limit = true;
                best_remaining = remaining;
                best.current_bytes = cur_bytes;
                best.maximum_bytes = max_bytes;
            }
        }

        if (found_limit) {
            *out = best;
            return true;
        }
    }

    if (error_out) {
        *error_out = "no finite cgroup memory limit found";
    }
    return false;
}

// Strict streaming policy forbids silently spilling host allocations to
// temporary disk when host memory is exhausted.
inline bool allow_temporary_disk_fallback(bool strict_stream_policy) {
    return !strict_stream_policy;
}

}  // namespace int8dfk_resource_guard

#endif  // INT8DFK_RESOURCE_GUARD_HPP
