#include "int8dfk_setup.hpp"
#include "c2s_exact.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstring>
#include <future>
#include <limits>
#include <sstream>
#include <tuple>
#include <utility>

namespace int8dfk::native {
namespace {

constexpr int kAtmSlots = 6;
constexpr int kBasSlots = 8;
constexpr int kAtomOf = 0;
constexpr int kAngularOf = 1;
constexpr int kNprimOf = 2;
constexpr int kNctrOf = 3;
constexpr int kPtrExp = 5;
constexpr int kPtrCoeff = 6;
constexpr int kPtrCoord = 1;
constexpr int kPtrZeta = 3;
constexpr int kPtrEnvStart = 20;

[[noreturn]] void plan_invalid(const std::string& message) {
    throw GintPlanError(INT8DFK_STATUS_INVALID_ARGUMENT, message);
}

[[noreturn]] void plan_unsupported(const std::string& message) {
    throw GintPlanError(INT8DFK_STATUS_UNSUPPORTED, message);
}

size_t checked_size(uint64_t left, uint64_t right, const char* label) {
    if (right != 0 && left > std::numeric_limits<uint64_t>::max() / right) {
        plan_invalid(std::string(label) + " size overflows uint64");
    }
    const uint64_t result = left * right;
    if (result > std::numeric_limits<size_t>::max()) {
        plan_unsupported(std::string(label) + " exceeds host size_t");
    }
    return static_cast<size_t>(result);
}

int ncart(int angular) {
    return (angular + 1) * (angular + 2) / 2;
}

int logical_shell_size(int angular, bool cart) {
    return cart ? ncart(angular) : 2 * angular + 1;
}

struct SegmentedShell {
    std::array<int32_t, kBasSlots> row{};
    int32_t original_shell = 0;
    int32_t contraction = 0;
};

void validate_atoms(const int8dfk_molecule_v1& molecule, const char* label) {
    if (molecule.env_count >
            static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        plan_unsupported(std::string(label) + " environment exceeds int32 pointers");
    }
    for (uint64_t atom = 0; atom < molecule.atm_rows; ++atom) {
        const int32_t coordinate = molecule.atm[atom * kAtmSlots + kPtrCoord];
        if (coordinate < 0 || static_cast<uint64_t>(coordinate) + 3 >
                molecule.env_count) {
            plan_invalid(std::string(label) +
                         " atom coordinate points outside the environment");
        }
    }
}

std::vector<int32_t> original_ao_loc(
        const int8dfk_molecule_v1& molecule, int angular_limit,
        const char* label) {
    std::vector<int32_t> loc(static_cast<size_t>(molecule.bas_rows + 1), 0);
    int64_t cursor = 0;
    for (uint64_t shell = 0; shell < molecule.bas_rows; ++shell) {
        const int32_t* row = molecule.bas + shell * kBasSlots;
        const int angular = row[kAngularOf];
        const int nprim = row[kNprimOf];
        const int nctr = row[kNctrOf];
        const int atom = row[kAtomOf];
        if (angular < 0 || angular > angular_limit) {
            std::ostringstream out;
            out << label << " angular momentum " << angular
                << " exceeds native limit " << angular_limit;
            plan_unsupported(out.str());
        }
        if (nprim <= 0 || nctr <= 0 || atom < 0 ||
                static_cast<uint64_t>(atom) >= molecule.atm_rows) {
            plan_invalid(std::string(label) +
                         " basis has invalid primitive/contraction/atom fields");
        }
        const int exponent = row[kPtrExp];
        const int coefficient = row[kPtrCoeff];
        const uint64_t coefficient_count =
            static_cast<uint64_t>(nprim) * static_cast<uint64_t>(nctr);
        if (exponent < 0 || static_cast<uint64_t>(exponent) + nprim >
                molecule.env_count || coefficient < 0 ||
                static_cast<uint64_t>(coefficient) + coefficient_count >
                    molecule.env_count) {
            plan_invalid(std::string(label) +
                         " basis exponent/coefficient points outside the environment");
        }
        cursor += static_cast<int64_t>(logical_shell_size(
            angular, molecule.cart != 0)) * nctr;
        if (cursor > std::numeric_limits<int32_t>::max()) {
            plan_unsupported(std::string(label) + " AO count exceeds int32");
        }
        loc[static_cast<size_t>(shell + 1)] = static_cast<int32_t>(cursor);
    }
    return loc;
}

std::vector<SegmentedShell> segment_and_sort(
        const int8dfk_molecule_v1& molecule, int angular_limit,
        int32_t environment_offset, const char* label) {
    std::vector<SegmentedShell> shells;
    for (uint64_t shell = 0; shell < molecule.bas_rows; ++shell) {
        const int32_t* source = molecule.bas + shell * kBasSlots;
        const int angular = source[kAngularOf];
        const int nprim = source[kNprimOf];
        const int nctr = source[kNctrOf];
        if (angular < 0 || angular > angular_limit || nprim <= 0 || nctr <= 0) {
            plan_invalid(std::string(label) + " basis cannot be segmented");
        }
        for (int contraction = 0; contraction < nctr; ++contraction) {
            SegmentedShell item;
            std::copy(source, source + kBasSlots, item.row.begin());
            item.row[kNctrOf] = 1;
            const int64_t exponent =
                static_cast<int64_t>(source[kPtrExp]) + environment_offset;
            const int64_t coefficient =
                static_cast<int64_t>(source[kPtrCoeff]) + environment_offset +
                static_cast<int64_t>(contraction) * nprim;
            if (exponent > std::numeric_limits<int32_t>::max() ||
                    coefficient > std::numeric_limits<int32_t>::max()) {
                plan_unsupported(std::string(label) +
                                 " shifted environment pointer exceeds int32");
            }
            item.row[kPtrExp] = static_cast<int32_t>(exponent);
            item.row[kPtrCoeff] = static_cast<int32_t>(coefficient);
            item.original_shell = static_cast<int32_t>(shell);
            item.contraction = contraction;
            shells.push_back(item);
        }
    }
    std::stable_sort(shells.begin(), shells.end(), [](const auto& left,
                                                       const auto& right) {
        return std::tie(left.row[kAngularOf], left.row[kNprimOf]) <
               std::tie(right.row[kAngularOf], right.row[kNprimOf]);
    });
    return shells;
}

std::vector<int32_t> split_group_offsets(
        const std::vector<SegmentedShell>& shells, int group_size,
        const char* label) {
    if (group_size <= 0) {
        plan_invalid(std::string(label) + " group size must be positive");
    }
    std::vector<int32_t> offsets{0};
    size_t run0 = 0;
    while (run0 < shells.size()) {
        size_t run1 = run0 + 1;
        const int angular = shells[run0].row[kAngularOf];
        const int nprim = shells[run0].row[kNprimOf];
        while (run1 < shells.size() &&
                shells[run1].row[kAngularOf] == angular &&
                shells[run1].row[kNprimOf] == nprim) {
            ++run1;
        }
        const size_t maximum = static_cast<size_t>(
            std::max(group_size / ncart(angular), 2));
        size_t cursor = run0;
        while (cursor < run1) {
            cursor = std::min(run1, cursor + maximum);
            if (cursor > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                plan_unsupported(std::string(label) + " shell count exceeds int32");
            }
            offsets.push_back(static_cast<int32_t>(cursor));
        }
        run0 = run1;
    }
    if (offsets.size() < 2) {
        plan_invalid(std::string(label) + " basis has no contraction groups");
    }
    return offsets;
}

std::vector<double> transform_block(int angular, bool cart, CintC2SFn) {
    const int cart_size = ncart(angular);
    const int output_size = logical_shell_size(angular, cart);
    std::vector<double> block(
        checked_size(cart_size, output_size, "Cartesian/spherical transform"), 0.0);
    if (cart || angular <= 1) {
        for (int i = 0; i < cart_size; ++i) {
            block[static_cast<size_t>(i) * output_size + i] = 1.0;
        }
        return block;
    }
    // Legacy's own metric uses the dense host matrix returned by
    // `pyscf.gto.cart2sph`, not the CUDA C2S arithmetic graph used by int3c.
    // A recurrence is mathematically equivalent but differs by several ulps;
    // an ill-conditioned Coulomb metric amplifies those bits.  The generated
    // sparse table stores the exact PySCF FP64 values and keeps libcint out of
    // the runtime closure.
    const generated::C2SView view = generated::exact_c2s(angular);
    if (!view.entries || view.count == 0) {
        plan_unsupported("native Cartesian/spherical transform supports l <= 6");
    }
    for (size_t index = 0; index < view.count; ++index) {
        const generated::C2SEntry& entry = view.entries[index];
        block[entry.index] = entry.value;
    }
    return block;
}

void fill_block(std::vector<double>* matrix, int64_t columns,
                int64_t row0, int64_t column0,
                const std::vector<double>& block, int rows, int block_columns) {
    for (int row = 0; row < rows; ++row) {
        double* destination = matrix->data() +
            static_cast<size_t>(row0 + row) * columns + column0;
        const double* source = block.data() +
            static_cast<size_t>(row) * block_columns;
        std::copy(source, source + block_columns, destination);
    }
}

void append_sparse_block(std::vector<uint64_t>* indices,
                         std::vector<double>* values, int64_t columns,
                         int64_t row0, int64_t column0,
                         const std::vector<double>& block, int rows,
                         int block_columns, double row_scale) {
    for (int row = 0; row < rows; ++row) {
        const size_t row_base = checked_size(
            static_cast<uint64_t>(row0 + row),
            static_cast<uint64_t>(columns), "sparse metric transform row");
        for (int column = 0; column < block_columns; ++column) {
            const double source = block[
                static_cast<size_t>(row) * block_columns + column];
            if (source == 0.0) continue;
            const uint64_t offset = static_cast<uint64_t>(row_base) +
                static_cast<uint64_t>(column0 + column);
            indices->push_back(offset);
            values->push_back(row_scale == 1.0 ? source : row_scale * source);
        }
    }
}

int8dfk_tensor_v1 host_tensor(uint64_t data, uint32_t dtype,
                              std::initializer_list<int64_t> shape,
                              int64_t item_size) {
    int8dfk_tensor_v1 tensor{};
    tensor.abi_version = INT8DFK_ABI_VERSION;
    tensor.struct_size = sizeof(tensor);
    tensor.flags = INT8DFK_TENSOR_HOST | INT8DFK_TENSOR_READONLY;
    tensor.dtype = dtype;
    tensor.device_ordinal = -1;
    tensor.ndim = static_cast<uint32_t>(shape.size());
    size_t index = 0;
    for (const int64_t extent : shape) tensor.shape[index++] = extent;
    int64_t stride = item_size;
    for (size_t axis = shape.size(); axis-- > 0;) {
        tensor.strides[axis] = stride;
        if (tensor.shape[axis] != 0 &&
                stride > std::numeric_limits<int64_t>::max() / tensor.shape[axis]) {
            plan_invalid("native host tensor stride overflows int64");
        }
        stride *= tensor.shape[axis];
    }
    tensor.data = data;
    return tensor;
}

}  // namespace

GintHostPlan make_gint_host_plan(
        const int8dfk_molecule_v1& molecule,
        const int8dfk_molecule_v1& aux_molecule,
        int group_size, int aux_group_size, CintC2SFn c2s,
        bool materialize_dense_transforms,
        bool parallel_segment_sort) {
    using Clock = std::chrono::steady_clock;
    auto elapsed_ms = [](Clock::time_point begin) {
        return std::chrono::duration<double, std::milli>(
            Clock::now() - begin).count();
    };
    const auto validate_begin = Clock::now();
    validate_atoms(molecule, "molecule");
    validate_atoms(aux_molecule, "aux_molecule");
    if (molecule.atm_rows != aux_molecule.atm_rows) {
        plan_invalid("auxiliary molecule atom count must match molecule");
    }
    for (uint64_t atom = 0; atom < molecule.atm_rows; ++atom) {
        const int32_t* left = molecule.atm + atom * kAtmSlots;
        const int32_t* right = aux_molecule.atm + atom * kAtmSlots;
        const double* left_coordinate = molecule.env + left[kPtrCoord];
        const double* right_coordinate = aux_molecule.env + right[kPtrCoord];


        if (!std::equal(left_coordinate, left_coordinate + 3, right_coordinate)) {
            plan_invalid("auxiliary molecule atoms/coordinates must match molecule");
        }
    }

    const std::vector<int32_t> molecule_loc = original_ao_loc(
        molecule, 4, "molecule");
    const std::vector<int32_t> aux_molecule_loc = original_ao_loc(
        aux_molecule, 6, "aux_molecule");
    const int64_t nao = molecule_loc.back();
    const int64_t naux = aux_molecule_loc.back();

    GintHostPlan plan;
    plan.compact_transforms = !materialize_dense_transforms;
    plan.profile_ms[0] = elapsed_ms(validate_begin);
    const auto descriptors_begin = Clock::now();
    plan.nao = nao;
    plan.naux = naux;
    plan.total_env.assign(molecule.env, molecule.env + molecule.env_count);
    const int64_t fake_environment_offset =
        static_cast<int64_t>(plan.total_env.size());
    if (fake_environment_offset + kPtrEnvStart + 6 >
            std::numeric_limits<int32_t>::max()) {
        plan_unsupported("combined environment exceeds int32 pointers");
    }
    plan.total_env.resize(
        static_cast<size_t>(fake_environment_offset + kPtrEnvStart + 6), 0.0);
    plan.total_env[static_cast<size_t>(fake_environment_offset +
                                      kPtrEnvStart + 5)] =
        1.0 / 0.282094791773878143;
    const int64_t aux_environment_offset =
        static_cast<int64_t>(plan.total_env.size());
    if (aux_environment_offset +
            static_cast<int64_t>(aux_molecule.env_count) >
            std::numeric_limits<int32_t>::max()) {
        plan_unsupported("combined environment exceeds int32 pointers");
    }
    plan.total_env.insert(plan.total_env.end(), aux_molecule.env,
                          aux_molecule.env + aux_molecule.env_count);

    plan.total_atm.reserve(checked_size(
        molecule.atm_rows + 1 + aux_molecule.atm_rows,
        kAtmSlots, "combined atom descriptor"));
    plan.total_atm.insert(plan.total_atm.end(), molecule.atm,
                          molecule.atm + molecule.atm_rows * kAtmSlots);
    const std::array<int32_t, kAtmSlots> fake_atom = {
        2, static_cast<int32_t>(fake_environment_offset + kPtrEnvStart),
        1, static_cast<int32_t>(fake_environment_offset + kPtrEnvStart + 3),
        0, 0};
    plan.total_atm.insert(plan.total_atm.end(), fake_atom.begin(), fake_atom.end());
    for (uint64_t atom = 0; atom < aux_molecule.atm_rows; ++atom) {
        std::array<int32_t, kAtmSlots> row{};
        std::copy(aux_molecule.atm + atom * kAtmSlots,
                  aux_molecule.atm + (atom + 1) * kAtmSlots, row.begin());
        row[kPtrCoord] += static_cast<int32_t>(aux_environment_offset);
        row[kPtrZeta] += static_cast<int32_t>(aux_environment_offset);
        plan.total_atm.insert(plan.total_atm.end(), row.begin(), row.end());
    }

    plan.profile_ms[1] = elapsed_ms(descriptors_begin);
    const auto segment_begin = Clock::now();
    // AO and auxiliary contraction segmentation touch disjoint descriptors and
    // produce independent vectors.  Keep each stable_sort serial (its order is
    // part of the native/legacy layout contract), but overlap the two plans so
    // the exposed host-preprocess wall is the maximum of the two rather than
    // their sum.  `get()` propagates plan-invalid/unsupported exceptions from
    // either worker without changing the existing error surface.
    std::vector<SegmentedShell> ao_shells;
    std::vector<SegmentedShell> aux_shells;
    if (parallel_segment_sort) {
        auto ao_future = std::async(
            std::launch::async,
            [&molecule]() {
                return segment_and_sort(molecule, 4, 0, "molecule");
            });
        auto aux_future = std::async(
            std::launch::async,
            [&aux_molecule, aux_environment_offset]() {
                return segment_and_sort(
                    aux_molecule, 6,
                    static_cast<int32_t>(aux_environment_offset),
                    "aux_molecule");
            });
        ao_shells = ao_future.get();
        aux_shells = aux_future.get();
    } else {
        ao_shells = segment_and_sort(molecule, 4, 0, "molecule");
        aux_shells = segment_and_sort(
            aux_molecule, 6, static_cast<int32_t>(aux_environment_offset),
            "aux_molecule");
    }
    plan.profile_ms[2] = elapsed_ms(segment_begin);
    const auto layout_begin = Clock::now();
    std::vector<int32_t> ao_groups = split_group_offsets(
        ao_shells, group_size, "AO");
    std::vector<int32_t> aux_groups = split_group_offsets(
        aux_shells, aux_group_size, "auxiliary");
    const int32_t fake_shell = static_cast<int32_t>(ao_shells.size());
    plan.group_shell_offsets = ao_groups;
    for (const int32_t offset : aux_groups) {
        plan.group_shell_offsets.push_back(fake_shell + 1 + offset);
    }
    const int64_t ao_group_count = static_cast<int64_t>(ao_groups.size()) - 1;
    plan.ao_pair_types = ao_group_count * (ao_group_count + 1) / 2;
    plan.aux_types = static_cast<int64_t>(aux_groups.size()) - 1;

    plan.total_bas.reserve(checked_size(
        ao_shells.size() + 1 + aux_shells.size(), kBasSlots,
        "combined basis descriptor"));
    for (const auto& shell : ao_shells) {
        plan.total_bas.insert(plan.total_bas.end(), shell.row.begin(), shell.row.end());
    }
    const std::array<int32_t, kBasSlots> fake_basis = {
        static_cast<int32_t>(molecule.atm_rows), 0, 1, 1, 0,
        static_cast<int32_t>(fake_environment_offset + kPtrEnvStart + 4),
        static_cast<int32_t>(fake_environment_offset + kPtrEnvStart + 5), 0};
    plan.total_bas.insert(plan.total_bas.end(), fake_basis.begin(), fake_basis.end());
    for (const auto& shell : aux_shells) {
        plan.total_bas.insert(plan.total_bas.end(), shell.row.begin(), shell.row.end());
    }

    const size_t total_shells = ao_shells.size() + 1 + aux_shells.size();
    plan.ao_loc.resize(total_shells + 1, 0);
    int64_t cart_cursor = 0;
    for (size_t shell = 0; shell < total_shells; ++shell) {
        const int angular = plan.total_bas[shell * kBasSlots + kAngularOf];
        cart_cursor += ncart(angular);
        if (cart_cursor > std::numeric_limits<int32_t>::max()) {
            plan_unsupported("combined Cartesian AO count exceeds int32");
        }
        plan.ao_loc[shell + 1] = static_cast<int32_t>(cart_cursor);
    }
    plan.nao_cart = plan.ao_loc[ao_shells.size()];
    plan.naux_cart = plan.ao_loc.back() - plan.nao_cart - 1;

    plan.profile_ms[3] = elapsed_ms(layout_begin);
    const auto ao_transform_begin = Clock::now();
    plan.ao_order.reserve(static_cast<size_t>(nao));
    if (materialize_dense_transforms) {
        plan.ao_transform.assign(
            checked_size(static_cast<uint64_t>(plan.nao_cart),
                         static_cast<uint64_t>(nao), "AO transform"), 0.0);
    }
    int64_t ao_cart_cursor = 0;
    int64_t ao_sorted_cursor = 0;
    std::array<std::vector<double>, 7> ao_blocks;
    std::array<bool, 7> ao_block_ready{};
    for (const auto& shell : ao_shells) {
        const int angular = shell.row[kAngularOf];
        const int cart_size = ncart(angular);
        const int output_size = logical_shell_size(angular, molecule.cart != 0);
        if (materialize_dense_transforms && !ao_block_ready[angular]) {
            ao_blocks[angular] = transform_block(
                angular, molecule.cart != 0, c2s);
            ao_block_ready[angular] = true;
        }
        if (materialize_dense_transforms) {
            fill_block(&plan.ao_transform, nao, ao_cart_cursor, ao_sorted_cursor,
                       ao_blocks[angular], cart_size, output_size);
        }
        const int32_t original0 =
            molecule_loc[static_cast<size_t>(shell.original_shell)] +
            shell.contraction * output_size;
        for (int i = 0; i < output_size; ++i) {
            plan.ao_order.push_back(original0 + i);
        }
        ao_cart_cursor += cart_size;
        ao_sorted_cursor += output_size;
    }
    if (ao_cart_cursor != plan.nao_cart || ao_sorted_cursor != nao ||
            static_cast<int64_t>(plan.ao_order.size()) != nao) {
        plan_invalid("native AO segmentation dimensions are inconsistent");
    }

    plan.profile_ms[4] = elapsed_ms(ao_transform_begin);
    const auto aux_transform_begin = Clock::now();
    if (materialize_dense_transforms) {
        plan.aux_transform.assign(
            checked_size(static_cast<uint64_t>(plan.naux_cart),
                         static_cast<uint64_t>(naux), "auxiliary transform"), 0.0);
    }
    int64_t aux_cart_cursor = 0;
    int64_t aux_sorted_cursor = 0;
    std::array<std::vector<double>, 7> aux_blocks;
    std::array<bool, 7> aux_block_ready{};
    for (const auto& shell : aux_shells) {
        const int angular = shell.row[kAngularOf];
        const int cart_size = ncart(angular);
        const int output_size = logical_shell_size(
            angular, aux_molecule.cart != 0);
        if (!aux_block_ready[angular]) {
            aux_blocks[angular] = transform_block(
                angular, aux_molecule.cart != 0, c2s);
            aux_block_ready[angular] = true;
        }
        const int64_t original0 =
            aux_molecule_loc[static_cast<size_t>(shell.original_shell)] +
            shell.contraction * output_size;
        if (original0 < 0 || original0 + output_size > naux) {
            plan_invalid("native auxiliary permutation exceeds its dimensions");
        }
        if (materialize_dense_transforms) {
            fill_block(&plan.aux_transform, naux, aux_cart_cursor, original0,
                       aux_blocks[angular], cart_size, output_size);
        } else {
            constexpr double kSNormalization = 0.28209479177387814347;
            constexpr double kPNormalization = 0.48860251190291992159;
            const double row_scale = aux_molecule.cart || angular >= 2 ? 1.0
                : angular == 0 ? kSNormalization : kPNormalization;
            append_sparse_block(
                &plan.metric_transform_indices,
                &plan.metric_transform_values, naux, aux_cart_cursor,
                aux_sorted_cursor, aux_blocks[angular], cart_size,
                output_size, row_scale);
        }
        aux_cart_cursor += cart_size;
        aux_sorted_cursor += output_size;
    }
    if (aux_cart_cursor != plan.naux_cart || aux_sorted_cursor != naux) {
        plan_invalid("native auxiliary segmentation dimensions are inconsistent");
    }
    if (!materialize_dense_transforms &&
            (plan.metric_transform_indices.empty() ||
             plan.metric_transform_indices.size() !=
                 plan.metric_transform_values.size())) {
        plan_invalid("native sparse metric transform is empty or inconsistent");
    }
    plan.profile_ms[5] = elapsed_ms(aux_transform_begin);
    return plan;
}

void bind_gint_host_plan(const GintHostPlan& plan,
                         const int8dfk_gint_build_v1& request,
                         int8dfk_gint_build_v1* descriptor) {
    if (!descriptor) plan_invalid("native Gint descriptor output is null");
    *descriptor = request;
    descriptor->nao_cart = plan.nao_cart;
    descriptor->naux_cart = plan.naux_cart;
    descriptor->ao_pair_types = plan.ao_pair_types;
    descriptor->aux_types = plan.aux_types;
    descriptor->group_shell_offsets = host_tensor(
        reinterpret_cast<uint64_t>(plan.group_shell_offsets.data()),
        INT8DFK_DTYPE_I32,
        {static_cast<int64_t>(plan.group_shell_offsets.size())}, sizeof(int32_t));
    descriptor->total_atm = host_tensor(
        reinterpret_cast<uint64_t>(plan.total_atm.data()), INT8DFK_DTYPE_I32,
        {static_cast<int64_t>(plan.total_atm.size() / kAtmSlots), kAtmSlots},
        sizeof(int32_t));
    descriptor->total_bas = host_tensor(
        reinterpret_cast<uint64_t>(plan.total_bas.data()), INT8DFK_DTYPE_I32,
        {static_cast<int64_t>(plan.total_bas.size() / kBasSlots), kBasSlots},
        sizeof(int32_t));
    descriptor->total_env = host_tensor(
        reinterpret_cast<uint64_t>(plan.total_env.data()), INT8DFK_DTYPE_F64,
        {static_cast<int64_t>(plan.total_env.size())}, sizeof(double));
    descriptor->ao_loc = host_tensor(
        reinterpret_cast<uint64_t>(plan.ao_loc.data()), INT8DFK_DTYPE_I32,
        {static_cast<int64_t>(plan.ao_loc.size())}, sizeof(int32_t));
    descriptor->ao_order = host_tensor(
        reinterpret_cast<uint64_t>(plan.ao_order.data()), INT8DFK_DTYPE_I32,
        {static_cast<int64_t>(plan.ao_order.size())}, sizeof(int32_t));
    descriptor->ao_transform = host_tensor(
        plan.compact_transforms ? 0
            : reinterpret_cast<uint64_t>(plan.ao_transform.data()),
        INT8DFK_DTYPE_F64,
        {plan.nao_cart, plan.nao}, sizeof(double));
    descriptor->aux_transform = host_tensor(
        plan.compact_transforms ? 0
            : reinterpret_cast<uint64_t>(plan.aux_transform.data()),
        INT8DFK_DTYPE_F64,
        {plan.naux_cart, plan.naux}, sizeof(double));
    descriptor->bas_pair2shls = {};
    descriptor->bas_pairs_locs = {};
    descriptor->ao_i_offsets = {};
    descriptor->ao_j_offsets = {};
    descriptor->ao_i_sizes = {};
    descriptor->ao_j_sizes = {};
    descriptor->ao_i_sph_offsets = {};
    descriptor->ao_j_sph_offsets = {};
    descriptor->ao_i_sph_sizes = {};
    descriptor->ao_j_sph_sizes = {};
    descriptor->aux_offsets = {};
}

}  // namespace int8dfk::native
