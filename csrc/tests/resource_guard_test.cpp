// Copyright 2026 INT8-DFK Authors
// SPDX-License-Identifier: Apache-2.0

#include "int8dfk_resource_guard.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>

int main() {
    using namespace int8dfk_resource_guard;

    uint64_t bytes = 0;
    assert(parse_decimal_gb_bytes("0", &bytes) && bytes == 0);
    assert(parse_decimal_gb_bytes("1", &bytes) && bytes == UINT64_C(1000000000));
    assert(parse_decimal_gb_bytes("0.25", &bytes) && bytes == UINT64_C(250000000));
    assert(parse_decimal_gb_bytes("80.5", &bytes) && bytes == UINT64_C(80500000000));
    assert(parse_decimal_gb_bytes(" 12.345 ", &bytes) && bytes == UINT64_C(12345000000));

    assert(!parse_decimal_gb_bytes("", &bytes));
    assert(!parse_decimal_gb_bytes("   ", &bytes));
    assert(!parse_decimal_gb_bytes("-1", &bytes));
    assert(!parse_decimal_gb_bytes("-0.0", &bytes));
    assert(!parse_decimal_gb_bytes("nan", &bytes));
    assert(!parse_decimal_gb_bytes("inf", &bytes));
    assert(!parse_decimal_gb_bytes("12GB", &bytes));
    assert(!parse_decimal_gb_bytes("1e30", &bytes));
    assert(!parse_decimal_gb_bytes("1", nullptr));

    assert(allow_temporary_disk_fallback(false));
    assert(!allow_temporary_disk_fallback(true));

    CgroupMemory mem{};
    std::string err;
    const bool ok = load_effective_cgroup_memory(&mem, &err);
    if (ok) {
        assert(mem.maximum_bytes > 0);
    } else {
        assert(!err.empty());
    }

    std::cout << "resource_guard_test PASS (cgroup_finite=" << (ok ? "yes" : "no") << ")\n";
    return 0;
}
