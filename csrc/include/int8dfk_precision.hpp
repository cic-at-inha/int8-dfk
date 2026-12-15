#pragma once

namespace int8dfk::precision {

struct Grade {
    int digits;
    int g1_cut;
    int output_digits;
    int g2_tlo;
    int master_bits;
};

constexpr bool supported(int digits) {
    return digits >= 5 && digits <= 7;
}

constexpr Grade grade(int digits) {
    return digits == 5 ? Grade{5, 4, 5, 1, 64}
         : digits == 6 ? Grade{6, 6, 6, 0, 64}
                       : Grade{7, 7, 7, 0, 64};
}

static_assert(grade(5).g1_cut == 4 && grade(5).g2_tlo == 1,
              "k5 production grade must remain unchanged");
static_assert(grade(6).g1_cut == 6 && grade(6).g2_tlo == 0,
              "k6 accuracy grade must retain the LSB-scale G1 diagonal");
static_assert(grade(7).g1_cut == 7 && grade(7).g2_tlo == 0,
              "k7 accuracy grade must retain the LSB-scale G1 diagonal");

}  // namespace int8dfk::precision
