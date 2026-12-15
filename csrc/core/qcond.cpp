// Schwarz screening matrix without PySCF.
//
//     q[i][j] = sqrt( max_{a in shell i, b in shell j} |(ab|ab)| )
//
// This replaces the transitional `CVHFnr_int2e_q_cond` + `int2e_cart` pair that
// `int8dfk_context_build_gint` used to `dlopen` out of PySCF's `libcvhf.so`.
//
// The evaluator is McMurchie-Davidson in FP64, the same scheme the vendored-free
// `int8dfk_sm100_metric_2c` int2c2e kernel already uses, extended with the
// Hermite expansion coefficients a four-centre integral needs.  libcint uses Rys
// quadrature instead.  The quadrature choice is immaterial for the Schwarz
// decision, but libcint's primitive-pair cutoff is not: omitting it retains AO
// pairs which the legacy pipeline drops.  The evaluator below therefore applies
// the same CINTset_pairdata/2e-loop cutoff before evaluating a primitive quartet.
//
// Only the (ab|ab) diagonal is needed, so the ket pair is the same shell pair as
// the bra: two distinct centres, not four.
#include "int8dfk_setup.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <thread>
#include <vector>

namespace int8dfk {
namespace native {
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
constexpr int kPtrExpCutoff = 0;

// Highest angular momentum this evaluator accepts.  The Hermite tables below are
// sized from it, and an unsupported shell must fail loudly rather than silently
// screen with a wrong bound.
constexpr int kMaxAngular = 6;

int cartesian_count(int angular) { return (angular + 1) * (angular + 2) / 2; }

// libcint 6.1.3's regular int2e path uses 60 when PTR_EXPCUTOFF is unset.
// For a user-supplied value CINTOpt_setij clamps the pair-data cutoff to 40,
// while CINTinit_int2e_EnvVars adds one to the quartet-loop cutoff.
constexpr double kDefaultExpCutoff = 60.0;
constexpr double kMinimumExpCutoff = 40.0;

struct PrimitivePairCutoff {
    std::vector<double> cce;  // libcint PairData::cceij, [jp][ip]
    double loop_cutoff = kDefaultExpCutoff;
    bool empty = true;
};

PrimitivePairCutoff primitive_pair_cutoff(
        int li, int lj, int npi, int npj, const double* ei, const double* ej,
        const double* ci, const double* cj, const double* A, const double* B,
        const double* env) {
    PrimitivePairCutoff result;
    result.cce.resize(static_cast<size_t>(npi) * npj);
    const double configured = env[kPtrExpCutoff];
    const double pair_cutoff = configured == 0.0
        ? kDefaultExpCutoff : std::max(kMinimumExpCutoff, configured);
    result.loop_cutoff = configured == 0.0 ? kDefaultExpCutoff
                                           : pair_cutoff + 1.0;

    const double dx = A[0] - B[0];
    const double dy = A[1] - B[1];
    const double dz = A[2] - B[2];
    const double rr = dx * dx + dy * dy + dz * dz;
    // CINTset_pairdata deliberately estimates the angular prefactor with the
    // most diffuse primitive pair (the exponent arrays are descending).
    const double diffuse_sum = ei[npi - 1] + ej[npj - 1];
    double log_rr = 1.7 - 1.5 * std::log(diffuse_sum);
    if (li + lj > 0) {
        log_rr += (li + lj) * std::log(std::sqrt(rr) + 1.0);
    }
    for (int jp = 0; jp < npj; ++jp) {
        for (int ip = 0; ip < npi; ++ip) {
            const double a = ei[ip];
            const double b = ej[jp];
            const double eij = rr * a * b / (a + b);
            const double value = eij - log_rr - std::log(std::fabs(ci[ip])) -
                                 std::log(std::fabs(cj[jp]));
            result.cce[static_cast<size_t>(jp) * npi + ip] = value;
            if (value < pair_cutoff) result.empty = false;
        }
    }
    return result;
}

// libcint stores the *radial* normalisation in `env[ptr_coeff]`; the angular
// factor rides on the Cartesian-to-spherical matrix, which is the identity for
// l <= 1, so those two shells need it applied by hand.  Same constants as
// `metric_2c_runtime_kernel`'s `normalize_spherical` block in sm100.cu.
double angular_normalization(int angular) {
    constexpr double s_normalization = 0.28209479177387814347;   // 1/sqrt(4 pi)
    constexpr double p_normalization = 0.48860251190291992159;   // sqrt(3/(4 pi))
    return angular == 0 ? s_normalization
         : angular == 1 ? p_normalization
                        : 1.0;
}

// Boys F_n(T) for n = 0..order, downward recursion from a series at small T and
// the exact upward recursion at large T.  Mirrors `metric_boys` in
// native/src/sm100.cu -- keep the two in step.
void boys(int order, double value, double* out) {
    constexpr double pi = 3.14159265358979323846;
    if (value < 1e-12) {
        for (int n = 0; n <= order; ++n) out[n] = 1.0 / (2 * n + 1);
        return;
    }
    if (value > 30.0) {
        // See `metric_boys` in sm100.cu: the upward recursion keeps e^{-T}.
        // Dropping it costs 1e-6 of F_8 and 1e-4 of F_12 at T = 30.
        const double inverse = 0.5 / value;
        const double exponential = std::exp(-value);
        out[0] = 0.5 * std::sqrt(pi / value) * std::erf(std::sqrt(value));
        for (int n = 1; n <= order; ++n) {
            out[n] = ((2 * n - 1) * out[n - 1] - exponential) * inverse;
        }
        return;
    }
    // Upward series for the highest order, then stable downward recursion.
    const double exponential = std::exp(-value);
    double term = 1.0 / (2 * order + 1);
    double sum = term;
    for (int k = 1; k < 200; ++k) {
        term *= 2.0 * value / (2 * order + 2 * k + 1);
        sum += term;
        if (term < 1e-18 * sum) break;
    }
    out[order] = sum * exponential;
    const double twice = 2.0 * value;
    for (int n = order; n > 0; --n) {
        out[n - 1] = (twice * out[n] + exponential) / (2 * n - 1);
    }
}

// One-dimensional Hermite expansion coefficients E^{i,j}_t for a Gaussian
// product, filled for all i <= li, j <= lj, t <= i + j.
//
//   E^{0,0}_0   = exp(-mu * X^2)
//   E^{i+1,j}_t = E^{i,j}_{t-1} / (2p) + XPA * E^{i,j}_t + (t+1) E^{i,j}_{t+1}
//   E^{i,j+1}_t = E^{i,j}_{t-1} / (2p) + XPB * E^{i,j}_t + (t+1) E^{i,j}_{t+1}
struct HermiteAxis {
    // [i][j][t] flattened; t runs to li + lj inclusive.
    double value[(kMaxAngular + 1) * (kMaxAngular + 1) * (2 * kMaxAngular + 1)];
    int lj_stride = 0;
    int t_stride = 0;

    double at(int i, int j, int t) const {
        if (t < 0 || t > i + j) return 0.0;
        return value[(i * lj_stride + j) * t_stride + t];
    }
    double& ref(int i, int j, int t) {
        return value[(i * lj_stride + j) * t_stride + t];
    }
};

void hermite_axis(int li, int lj, double a, double b, double A, double B,
                  HermiteAxis* out) {
    const double p = a + b;
    const double mu = a * b / p;
    const double X = A - B;
    const double P = (a * A + b * B) / p;
    const double XPA = P - A;
    const double XPB = P - B;
    const double inverse_2p = 0.5 / p;
    out->lj_stride = lj + 1;
    out->t_stride = li + lj + 1;
    std::memset(out->value, 0,
                sizeof(double) * static_cast<size_t>(li + 1) * (lj + 1) *
                    (li + lj + 1));
    out->ref(0, 0, 0) = std::exp(-mu * X * X);
    for (int i = 0; i < li; ++i) {
        // E^{i+1,0} runs to t = i + 1, not i: the raising operator adds one
        // Hermite order.  Stopping at i leaves E^{i+1,0}_{i+1} zero, which
        // silently zeroes every pair whose bra shell has l >= 1.
        for (int t = 0; t <= i + 1; ++t) {
            out->ref(i + 1, 0, t) = inverse_2p * out->at(i, 0, t - 1) +
                                    XPA * out->at(i, 0, t) +
                                    (t + 1) * out->at(i, 0, t + 1);
        }
    }
    for (int i = 0; i <= li; ++i) {
        for (int j = 0; j < lj; ++j) {
            for (int t = 0; t <= i + j + 1; ++t) {
                out->ref(i, j + 1, t) = inverse_2p * out->at(i, j, t - 1) +
                                        XPB * out->at(i, j, t) +
                                        (t + 1) * out->at(i, j, t + 1);
            }
        }
    }
}

// Hermite Coulomb integrals R_{tuv} for t+u+v <= order, built from the Boys
// values by the standard downward-in-n recursion.
struct HermiteCoulomb {
    std::vector<double> value;   // [n][t][u][v]
    int order = 0;
    int stride_t = 0, stride_u = 0, stride_v = 0;

    void build(int order_in, double alpha, double X, double Y, double Z) {
        order = order_in;
        const int extent = order + 1;
        stride_v = 1;
        stride_u = extent;
        stride_t = extent * extent;
        const int per_n = extent * extent * extent;
        value.assign(static_cast<size_t>(extent) * per_n, 0.0);
        std::vector<double> f(static_cast<size_t>(order) + 1);
        const double T = alpha * (X * X + Y * Y + Z * Z);
        boys(order, T, f.data());
        double power = 1.0;
        for (int n = 0; n <= order; ++n) {
            value[static_cast<size_t>(n) * per_n] = power * f[n];
            power *= -2.0 * alpha;
        }
        for (int n = order - 1; n >= 0; --n) {
            for (int t = 0; t <= order - n; ++t) {
                for (int u = 0; t + u <= order - n; ++u) {
                    for (int v = 0; t + u + v <= order - n; ++v) {
                        if (t + u + v == 0) continue;
                        double result;
                        if (t > 0) {
                            result = X * get(n + 1, t - 1, u, v);
                            if (t > 1) result += (t - 1) * get(n + 1, t - 2, u, v);
                        } else if (u > 0) {
                            result = Y * get(n + 1, t, u - 1, v);
                            if (u > 1) result += (u - 1) * get(n + 1, t, u - 2, v);
                        } else {
                            result = Z * get(n + 1, t, u, v - 1);
                            if (v > 1) result += (v - 1) * get(n + 1, t, u, v - 2);
                        }
                        set(n, t, u, v, result);
                    }
                }
            }
        }
    }
    double get(int n, int t, int u, int v) const {
        const int extent = order + 1;
        const int per_n = extent * extent * extent;
        return value[static_cast<size_t>(n) * per_n + t * stride_t +
                     u * stride_u + v * stride_v];
    }
    void set(int n, int t, int u, int v, double x) {
        const int extent = order + 1;
        const int per_n = extent * extent * extent;
        value[static_cast<size_t>(n) * per_n + t * stride_t + u * stride_u +
              v * stride_v] = x;
    }
};

// Cartesian component exponents in libcint's ordering: x descends fastest in the
// outer loop, matching `CINTcart_comp`.
void cartesian_powers(int angular, std::vector<int>* px, std::vector<int>* py,
                      std::vector<int>* pz) {
    px->clear(); py->clear(); pz->clear();
    for (int x = angular; x >= 0; --x) {
        for (int y = angular - x; y >= 0; --y) {
            px->push_back(x);
            py->push_back(y);
            pz->push_back(angular - x - y);
        }
    }
}

}  // namespace

QCondStatus schwarz_q_cond(const int* atm, int natm, const int* bas, int nbas,
                           const double* env, double* q_out) {
    constexpr double two_pi_pow_2p5 = 34.98683665524972497;  // 2 * pi^(5/2)
    if (!atm || !bas || !env || !q_out || nbas <= 0 || natm <= 0) {
        return QCondStatus::kInvalidArgument;
    }
    for (int sh = 0; sh < nbas; ++sh) {
        if (bas[sh * kBasSlots + kAngularOf] > kMaxAngular) {
            return QCondStatus::kUnsupportedAngular;
        }
        if (bas[sh * kBasSlots + kNctrOf] != 1) {
            // Segmented contractions only: a general contraction would need the
            // coefficient matrix, and the native setup segments before reaching
            // here.
            return QCondStatus::kUnsupportedContraction;
        }
    }
    // The (ab|ab) sweep is the largest single item in native setup: measured
    // 572 ms of the 656 ms host preprocessing at c40h82 and 721 of 824 at
    // c45h92, against a total legacy setup of 970 ms.  It replaced PySCF's
    // `CVHFnr_int2e_q_cond`, which is threaded, with a serial loop -- so the
    // port lost the parallelism along with the dependency.
    //
    // Shell pair `(ish, jsh<=ish)` is written by exactly one worker (the owner
    // of `ish`) at `q_out[ish*nbas+jsh]` and its transpose, so an atomic work
    // counter over `ish` needs no other synchronisation.  Dynamic hand-out
    // matters because the inner loop runs to `jsh <= ish`: static blocks would
    // leave the low-index workers idle.
    unsigned hardware = std::thread::hardware_concurrency();
    if (hardware == 0) hardware = 1;
    const int workers = static_cast<int>(
        std::min<unsigned>(hardware, static_cast<unsigned>(nbas)));
    std::atomic<int> next_shell{0};
    std::atomic<bool> failed{false};

    auto sweep = [&]() {
    std::vector<int> ix, iy, iz, jx, jy, jz;
    HermiteAxis bra_x, bra_y, bra_z, ket_x, ket_y, ket_z;
    HermiteCoulomb coulomb;

    for (int ish = next_shell.fetch_add(1); ish < nbas;
         ish = next_shell.fetch_add(1)) {
        const int li = bas[ish * kBasSlots + kAngularOf];
        const int npi = bas[ish * kBasSlots + kNprimOf];
        const double* ei = env + bas[ish * kBasSlots + kPtrExp];
        const double* ci = env + bas[ish * kBasSlots + kPtrCoeff];
        const double* A = env + atm[bas[ish * kBasSlots + kAtomOf] * kAtmSlots +
                                    kPtrCoord];
        cartesian_powers(li, &ix, &iy, &iz);
        for (int jsh = 0; jsh <= ish; ++jsh) {
            const int lj = bas[jsh * kBasSlots + kAngularOf];
            const int npj = bas[jsh * kBasSlots + kNprimOf];
            const double* ej = env + bas[jsh * kBasSlots + kPtrExp];
            const double* cj = env + bas[jsh * kBasSlots + kPtrCoeff];
            const double* B = env + atm[bas[jsh * kBasSlots + kAtomOf] *
                                        kAtmSlots + kPtrCoord];
            cartesian_powers(lj, &jx, &jy, &jz);
            const int ncart_i = cartesian_count(li);
            const int ncart_j = cartesian_count(lj);
            const int order = 2 * (li + lj);

            std::vector<double> accumulator(
                static_cast<size_t>(ncart_i) * ncart_j, 0.0);
            const PrimitivePairCutoff pair_cutoff = primitive_pair_cutoff(
                li, lj, npi, npj, ei, ej, ci, cj, A, B, env);
            bool evaluated_quartet = false;

            // CINT2e_1111_loop visits lp,kp,jp,ip in this order.  Matching that
            // order also matches the accumulation order for the segmented
            // contractions accepted by this evaluator.
            if (!pair_cutoff.empty) {
                for (int lp = 0; lp < npj; ++lp) {
                    for (int kp = 0; kp < npi; ++kp) {
                        const double cce_kl = pair_cutoff.cce[
                            static_cast<size_t>(lp) * npi + kp];
                        if (cce_kl > pair_cutoff.loop_cutoff) continue;
                        const double c = ei[kp], d = ej[lp];
                        const double q = c + d;
                        hermite_axis(li, lj, c, d, A[0], B[0], &ket_x);
                        hermite_axis(li, lj, c, d, A[1], B[1], &ket_y);
                        hermite_axis(li, lj, c, d, A[2], B[2], &ket_z);
                        const double Qx = (c * A[0] + d * B[0]) / q;
                        const double Qy = (c * A[1] + d * B[1]) / q;
                        const double Qz = (c * A[2] + d * B[2]) / q;
                        const double ij_cutoff = pair_cutoff.loop_cutoff - cce_kl;
                        for (int jp = 0; jp < npj; ++jp) {
                            for (int ip = 0; ip < npi; ++ip) {
                                const double cce_ij = pair_cutoff.cce[
                                    static_cast<size_t>(jp) * npi + ip];
                                if (cce_ij > ij_cutoff) continue;
                                evaluated_quartet = true;
                                const double a = ei[ip], b = ej[jp];
                                const double p = a + b;
                                hermite_axis(li, lj, a, b, A[0], B[0], &bra_x);
                                hermite_axis(li, lj, a, b, A[1], B[1], &bra_y);
                                hermite_axis(li, lj, a, b, A[2], B[2], &bra_z);
                                const double Px = (a * A[0] + b * B[0]) / p;
                                const double Py = (a * A[1] + b * B[1]) / p;
                                const double Pz = (a * A[2] + b * B[2]) / p;
                                const double alpha = p * q / (p + q);
                                coulomb.build(order, alpha, Px - Qx, Py - Qy,
                                              Pz - Qz);
                                const double coefficient =
                                    ((cj[lp] * ci[kp]) * cj[jp]) * ci[ip];
                                const double prefactor =
                                    two_pi_pow_2p5 * coefficient /
                                    (p * q * std::sqrt(p + q));
                                for (int ci_index = 0; ci_index < ncart_i;
                                     ++ci_index) {
                                    for (int cj_index = 0; cj_index < ncart_j;
                                         ++cj_index) {
                                        double total = 0.0;
                                        const int tmax =
                                            ix[ci_index] + jx[cj_index];
                                        const int umax =
                                            iy[ci_index] + jy[cj_index];
                                        const int vmax =
                                            iz[ci_index] + jz[cj_index];
                                        for (int t = 0; t <= tmax; ++t) {
                                            const double bx = bra_x.at(
                                                ix[ci_index], jx[cj_index], t);
                                            if (bx == 0.0) continue;
                                            for (int u = 0; u <= umax; ++u) {
                                                const double by = bra_y.at(
                                                    iy[ci_index], jy[cj_index], u);
                                                if (by == 0.0) continue;
                                                for (int v = 0; v <= vmax; ++v) {
                                                    const double bz = bra_z.at(
                                                        iz[ci_index],
                                                        jz[cj_index], v);
                                                    if (bz == 0.0) continue;
                                                    const double bra = bx * by * bz;
                                                    double inner = 0.0;
                                                    for (int t2 = 0; t2 <= tmax;
                                                         ++t2) {
                                                        const double kx = ket_x.at(
                                                            ix[ci_index],
                                                            jx[cj_index], t2);
                                                        if (kx == 0.0) continue;
                                                        for (int u2 = 0;
                                                             u2 <= umax; ++u2) {
                                                            const double ky =
                                                                ket_y.at(
                                                                    iy[ci_index],
                                                                    jy[cj_index], u2);
                                                            if (ky == 0.0) continue;
                                                            for (int v2 = 0;
                                                                 v2 <= vmax; ++v2) {
                                                                const double kz =
                                                                    ket_z.at(
                                                                        iz[ci_index],
                                                                        jz[cj_index],
                                                                        v2);
                                                                if (kz == 0.0) continue;
                                                                const double sign =
                                                                    ((t2 + u2 + v2) &
                                                                     1) ? -1.0 : 1.0;
                                                                inner += sign * kx *
                                                                    ky * kz *
                                                                    coulomb.get(
                                                                        0, t + t2,
                                                                        u + u2,
                                                                        v + v2);
                                                            }
                                                        }
                                                    }
                                                    total += bra * inner;
                                                }
                                            }
                                        }
                                        accumulator[
                                            static_cast<size_t>(ci_index) *
                                                ncart_j + cj_index] +=
                                            prefactor * total;
                                        }
                                    }
                            }
                        }
                    }
                }
            }
            // (ab|ab) carries shell i twice and shell j twice.
            const double normalization =
                angular_normalization(li) * angular_normalization(li) *
                angular_normalization(lj) * angular_normalization(lj);
            double maximum = 0.0;
            for (double element : accumulator) {
                maximum = std::max(maximum, std::fabs(element));
            }
            // CVHFnr_int2e_q_cond leaves qtmp at 1e-100 when int2e reports an
            // empty primitive quartet set.  Preserve the sentinel because it is
            // observable in the legacy q_cond data, even though both values are
            // far below every supported AO-pair cutoff.
            const double value = evaluated_quartet
                ? std::sqrt(maximum * normalization) : 1e-100;
            q_out[static_cast<size_t>(ish) * nbas + jsh] = value;
            q_out[static_cast<size_t>(jsh) * nbas + ish] = value;
        }
    }
    };

    if (workers <= 1) {
        sweep();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(workers));
        for (int worker = 0; worker < workers; ++worker) {
            pool.emplace_back([&]() {
                try {
                    sweep();
                } catch (...) {          // only allocation can throw here
                    failed.store(true);
                }
            });
        }
        for (auto& thread : pool) thread.join();
    }
    if (failed.load()) return QCondStatus::kInvalidArgument;
    return QCondStatus::kOk;
}

}  // namespace native
}  // namespace int8dfk

// Diagnostic entry point.  The build path calls `schwarz_q_cond` directly; this
// exists so the contract tests can drive the evaluator with a PySCF molecule and
// compare against `CVHFnr_int2e_q_cond` without going through a full build.
extern "C" __attribute__((visibility("default")))
int int8dfk_native_schwarz_q_cond(const int* atm, int natm, const int* bas,
                                  int nbas, const double* env, double* q_out) {
    return static_cast<int>(
        int8dfk::native::schwarz_q_cond(atm, natm, bas, nbas, env, q_out));
}
