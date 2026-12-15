#ifndef INT8DFK_SETUP_HPP
#define INT8DFK_SETUP_HPP

#include "int8dfk.h"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace int8dfk::native {

using CintC2SFn = double* (*)(double*, int, double*, int);

struct GintPlanError : std::runtime_error {
    int32_t status;
    GintPlanError(int32_t code, const std::string& message)
        : std::runtime_error(message), status(code) {}
};

/* Context-owned host storage used only for the synchronous build call.  It is
 * deliberately independent of Python/NumPy ownership and can be discarded as
 * soon as libgint setup and all H2D copies complete. */
struct GintHostPlan {
    int64_t nao = 0;
    int64_t naux = 0;
    int64_t nao_cart = 0;
    int64_t naux_cart = 0;
    int64_t ao_pair_types = 0;
    int64_t aux_types = 0;
    std::vector<int32_t> total_atm;
    std::vector<int32_t> total_bas;
    std::vector<double> total_env;
    std::vector<int32_t> ao_loc;
    std::vector<int32_t> group_shell_offsets;
    std::vector<int32_t> ao_order;
    std::vector<double> ao_transform;
    std::vector<double> aux_transform;
    /* The native-basis build never consumes the dense AO transform and needs
     * the auxiliary transform only after legacy's column permutation and s/p
     * normalization.  In compact mode the two dense host matrices stay empty;
     * these unique row-major entries describe that final metric transform. */
    bool compact_transforms = false;
    std::vector<uint64_t> metric_transform_indices;
    std::vector<double> metric_transform_values;
    // Host-only wall-clock microscope for make_gint_host_plan.  These buckets
    // are observational: they do not gate behavior and are copied into the
    // context setup receipt by the native-basis path.
    // [0] validation + original AO locations
    // [1] combined env/atom descriptors
    // [2] contraction segmentation + stable sort
    // [3] grouping + combined basis/AO layout
    // [4] AO order + optional dense transform materialization
    // [5] auxiliary dense/sparse metric-transform materialization
    std::array<double, 6> profile_ms{};
};

GintHostPlan make_gint_host_plan(
    const int8dfk_molecule_v1& molecule,
    const int8dfk_molecule_v1& aux_molecule,
    int group_size, int aux_group_size, CintC2SFn c2s,
    bool materialize_dense_transforms = true,
    bool parallel_segment_sort = true);

void bind_gint_host_plan(const GintHostPlan& plan,
                         const int8dfk_gint_build_v1& request,
                         int8dfk_gint_build_v1* descriptor);

enum class QCondStatus {
    kOk = 0,
    kInvalidArgument,
    kUnsupportedAngular,
    kUnsupportedContraction,
};

// Schwarz screening matrix q[i][j] = sqrt(max |(ab|ab)|) over shells i, j, in
// FP64 McMurchie-Davidson.  Replaces PySCF's `CVHFnr_int2e_q_cond`; `bas` must
// already be segmented (nctr == 1).  `q_out` is nbas * nbas, row-major.
QCondStatus schwarz_q_cond(const int* atm, int natm, const int* bas, int nbas,
                           const double* env, double* q_out);

/* Spherical-AO extent of one shell in the sorted/grouped basis. */
struct ShellAoRange {
    int32_t sph_offset = 0;
    int32_t sph_size = 0;
};

/* Per-mu surviving nu columns in CSR, in *original* AO order (the order the
 * built tensor uses), ascending inside a row.  `density` is the pair survival
 * fraction, the same quantity `_pair_density` reports in the legacy path. */
struct AoPairScreen {
    int nao = 0;
    int max_row = 0;
    double density = 0.0;
    std::vector<int32_t> row_offsets;
    std::vector<int32_t> columns;
    /* Packed lower-triangle ids in legacy VHFOpt/cderi column order.  The
     * screen CSR stays sorted by nu because G1 needs that coefficient walk;
     * this independent order controls the physical digit-column layout. */
    std::vector<int32_t> compaction_order;

    bool empty() const { return row_offsets.size() < 2; }
};

/* Expand the surviving *shell* pairs into the symmetric per-mu AO pair set.
 * `ao_pair_count` must exclude the auxiliary fake-shell entries that libgint
 * appends to the same list. */
AoPairScreen screen_ao_pairs(int nao, const int32_t* ao_order,
                             const ShellAoRange* shell_ranges, int shell_count,
                             const int* pair_bra, const int* pair_ket,
                             const int* pair_locs, int pair_type_count,
                             int64_t ao_pair_count);

/* Per-128-row-block trip counts for the G1 `kc_off` argument. */
std::vector<int32_t> screened_kc_offsets(const AoPairScreen& screen,
                                         int row_blocks_per_mu, int chunk);


std::vector<int32_t> triangle_compaction(const AoPairScreen& screen,
                                         int64_t* kept,
                                         std::vector<int32_t>* inverse = nullptr);

}  // namespace int8dfk::native

#endif
