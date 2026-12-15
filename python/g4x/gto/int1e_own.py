from __future__ import annotations


import numpy as np
import cupy as cp
from pyscf import gto
from knobs import knob_b, knob_f

try:                                          # noqa: SIM105
    from int8_scf import kernel_cache as _kc
    _kc.activate()
except Exception:
    pass


def cart_order(l):
    return [(lx, ly, l - lx - ly)
            for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]


def _shells(mol):
    out = []
    coords = mol.atom_coords()
    for ib in range(mol.nbas):
        out.append((int(mol.bas_angular(ib)),
                    coords[mol.bas_atom(ib)],
                    np.asarray(mol.bas_exp(ib), dtype=np.float64),
                    np.asarray(mol._libcint_ctr_coeff(ib), dtype=np.float64)))
    return out


def _s1d(a, b, XA, XB, ni, nj):
    p2 = 1.0 / (2.0 * (a + b))
    S = [[None] * (nj + 1) for _ in range(ni + 1)]
    S[0][0] = cp.ones_like(a)
    for i in range(ni + 1):
        for j in range(nj + 1):
            if i == 0 and j == 0:
                continue
            if i > 0:
                t = XA * S[i - 1][j]
                if i > 1:
                    t = t + (i - 1) * p2 * S[i - 2][j]
                if j > 0:
                    t = t + j * p2 * S[i - 1][j - 1]
            else:
                t = XB * S[i][j - 1]
                if j > 1:
                    t = t + (j - 1) * p2 * S[i][j - 2]
            S[i][j] = t
    return S


def _pair_block(li, lj, a, b, A, B, ci, cj):
    if _fused_rsum():
        return tuple(_launch_pair(_st_kernel(li, lj), li, lj, a, b, A, B,
                                  extra_in=(cp.ascontiguousarray(ci),
                                            cp.ascontiguousarray(cj)), n_out=2))
    p = a + b
    mu = a * b / p
    P = (a[:, None] * A + b[:, None] * B) / p[:, None]
    XA, XB, AB = P - A, P - B, A - B
    pre = (cp.pi / p) ** 1.5 * cp.exp(-mu * (AB ** 2).sum(axis=1)) * ci * cj

    tabs = [_s1d(a, b, XA[:, d], XB[:, d], li, lj + 2) for d in range(3)]
    def T1(d, i, j):
        S = tabs[d]
        t = -2.0 * b * b * S[i][j + 2] + b * (2 * j + 1) * S[i][j]
        if j >= 2:
            t = t - 0.5 * j * (j - 1) * S[i][j - 2]
        return t

    ci_o, cj_o = cart_order(li), cart_order(lj)
    N = a.shape[0]
    S3 = cp.empty((N, len(ci_o), len(cj_o)), dtype=cp.float64)
    T3 = cp.empty_like(S3)
    for u, (ix, iy, iz) in enumerate(ci_o):
        for v, (jx, jy, jz) in enumerate(cj_o):
            sx, sy, sz = tabs[0][ix][jx], tabs[1][iy][jy], tabs[2][iz][jz]
            S3[:, u, v] = sx * sy * sz
            T3[:, u, v] = (T1(0, ix, jx) * sy * sz
                           + sx * T1(1, iy, jy) * sz
                           + sx * sy * T1(2, iz, jz))
    return S3 * pre[:, None, None], T3 * pre[:, None, None]


#
#
_RSUM_CACHE = {}


def _tuv_list(L):
    return [(t, u, v) for tot in range(L + 1)
            for t in range(tot + 1) for u in range(tot - t + 1)
            for v in [tot - t - u]]


def _rsum_kernel(L):
    k = _RSUM_CACHE.get(L)
    if k is not None:
        return k
    tuv = _tuv_list(L)
    idx = {tv: i for i, tv in enumerate(tuv)}
    lines = []
    for n in range(L + 1):
        lines.append(f"      double r_{n}_0_0_0 = pw{n} * F[{n}];")
    for tot in range(1, L + 1):
        for t in range(tot + 1):
            for u in range(tot - t + 1):
                v = tot - t - u
                for n in range(L - tot + 1):
                    if t > 0:
                        e = f"dx * r_{n+1}_{t-1}_{u}_{v}"
                        if t > 1:
                            e += f" + {t-1}.0 * r_{n+1}_{t-2}_{u}_{v}"
                    elif u > 0:
                        e = f"dy * r_{n+1}_{t}_{u-1}_{v}"
                        if u > 1:
                            e += f" + {u-1}.0 * r_{n+1}_{t}_{u-2}_{v}"
                    else:
                        e = f"dz * r_{n+1}_{t}_{u}_{v-1}"
                        if v > 1:
                            e += f" + {v-1}.0 * r_{n+1}_{t}_{u}_{v-2}"
                    lines.append(f"      double r_{n}_{t}_{u}_{v} = {e};")
    rec = "\n".join(lines)
    acc = "\n".join(f"      acc{idx[(t,u,v)]} += w * r_0_{t}_{u}_{v};"
                    for (t, u, v) in tuv)
    pw = "\n".join(f"    double pw{n} = " + ("1.0;" if n == 0 else f"pw{n-1} * m2p;")
                   for n in range(L + 1))
    decl = "\n".join(f"  double acc{i} = 0.0;" for i in range(len(tuv)))
    store = "\n".join(f"  out[(size_t)i * {len(tuv)} + {i}] = acc{i};"
                      for i in range(len(tuv)))
    src = f"""
extern "C" __global__
void rsum(const double* __restrict__ p, const double* __restrict__ P,
          const double* __restrict__ Z, const double* __restrict__ C,
          const int N, const int M, double* __restrict__ out)
{{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  double pp = p[i];
  double Px = P[(size_t)i*3], Py = P[(size_t)i*3+1], Pz = P[(size_t)i*3+2];
  double m2p = -2.0 * pp;
{pw}
{decl}
  for (int c = 0; c < M; ++c) {{
    double dx = Px - C[(size_t)c*3];
    double dy = Py - C[(size_t)c*3+1];
    double dz = Pz - C[(size_t)c*3+2];
    double T = pp * (dx*dx + dy*dy + dz*dz);
    double F[{L+1}];
    boys{L}(T, F);
    double w = -Z[c];
{rec}
{acc}
  }}
{store}
}}
"""
    mod = cp.RawModule(code=_BOYS_SRC.replace("__L__", str(L)) + src,
                       options=("-std=c++14",))
    k = mod.get_function("rsum")
    _RSUM_CACHE[L] = k
    return k


# Boys F_n(T) = ∫₀¹ t^{2n} e^{−T t²} dt.
_BOYS_SRC = r"""
__device__ __forceinline__ void boys__L__(double T, double* F)
{
  const int L = __L__;
  if (T < 1e-12) {
    for (int n = 0; n <= L; ++n) F[n] = 1.0 / (2*n + 1);
    return;
  }
  if (T >= 30.0) {


    const double PI_ = 3.14159265358979323846;
    F[0] = 0.5 * sqrt(PI_ / T) * erf(sqrt(T));
    double et = exp(-T), inv2T = 0.5 / T;
    for (int n = 1; n <= L; ++n) F[n] = ((2*n - 1) * F[n-1] - et) * inv2T;
    return;
  }

  double et = exp(-T), t2 = 2.0 * T;
  double term = 1.0 / (2*L + 1), s = term;
  for (int k = 1; k < 200; ++k) {
    term *= t2 / (2*L + 2*k + 1);
    s += term;
    if (term < 1e-18 * s) break;
  }
  F[L] = s * et;
  for (int n = L; n > 0; --n) F[n-1] = (t2 * F[n] + et) / (2*n - 1);
}
"""


#
_VK_CACHE, _STK_CACHE = {}, {}


def _e_code(axis, li, lj, xa, xb):
    out = [f"  double e{axis}_0_0_0 = exp(-mu * {xa}2);"]
    have = {(0, 0, 0)}
    for i in range(li + 1):
        for j in range(lj + 1):
            if i == 0 and j == 0:
                continue
            for t in range(i + j + 1):
                ts = []
                if i > 0:
                    if (i - 1, j, t) in have:
                        ts.append(f"{xa} * e{axis}_{i-1}_{j}_{t}")
                    if t > 0 and (i - 1, j, t - 1) in have:
                        ts.append(f"inv2p * e{axis}_{i-1}_{j}_{t-1}")
                    if (i - 1, j, t + 1) in have:
                        ts.append(f"{t+1}.0 * e{axis}_{i-1}_{j}_{t+1}")
                else:
                    if (i, j - 1, t) in have:
                        ts.append(f"{xb} * e{axis}_{i}_{j-1}_{t}")
                    if t > 0 and (i, j - 1, t - 1) in have:
                        ts.append(f"inv2p * e{axis}_{i}_{j-1}_{t-1}")
                    if (i, j - 1, t + 1) in have:
                        ts.append(f"{t+1}.0 * e{axis}_{i}_{j-1}_{t+1}")
                out.append(f"  double e{axis}_{i}_{j}_{t} = "
                           + (" + ".join(ts) if ts else "0.0") + ";")
                have.add((i, j, t))
    return "\n".join(out)


_PRE = """
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  double aa = a[i], bb = b[i];
  double p = aa + bb, mu = aa * bb / p, inv2p = 0.5 / p;
  double Ax = A[(size_t)i*3], Ay = A[(size_t)i*3+1], Az = A[(size_t)i*3+2];
  double Bx = B[(size_t)i*3], By = B[(size_t)i*3+1], Bz = B[(size_t)i*3+2];
  double Px = (aa*Ax + bb*Bx) / p, Py = (aa*Ay + bb*By) / p, Pz = (aa*Az + bb*Bz) / p;
  double xa0 = Px - Ax, xa1 = Py - Ay, xa2 = Pz - Az;
  double xb0 = Px - Bx, xb1 = Py - By, xb2 = Pz - Bz;
  double ab0 = Ax - Bx, ab1 = Ay - By, ab2 = Az - Bz;
  double xa02 = ab0*ab0, xa12 = ab1*ab1, xa22 = ab2*ab2;
"""


def _v_kernel(li, lj):
    key = (li, lj)
    k = _VK_CACHE.get(key)
    if k is not None:
        return k
    tuv = {tv: n for n, tv in enumerate(_tuv_list(li + lj))}
    ebody = "\n".join(_e_code(d, li, lj, f"xa{d}", f"xb{d}") for d in range(3))
    ci_o, cj_o = cart_order(li), cart_order(lj)
    nci, ncj = len(ci_o), len(cj_o)
    lines = []
    for uu, (ix, iy, iz) in enumerate(ci_o):
        for vv, (jx, jy, jz) in enumerate(cj_o):
            terms = [f"e0_{ix}_{jx}_{t} * e1_{iy}_{jy}_{u} * e2_{iz}_{jz}_{v} "
                     f"* R[(size_t)i*{len(tuv)} + {tuv[(t, u, v)]}]"
                     for t in range(ix + jx + 1)
                     for u in range(iy + jy + 1)
                     for v in range(iz + jz + 1)]
            lines.append(f"  out[(size_t)i*{nci*ncj} + {uu*ncj+vv}] = pre * ("
                         + " + ".join(terms) + ");")
    src = f"""
extern "C" __global__
void vker(const double* __restrict__ a, const double* __restrict__ b,
          const double* __restrict__ A, const double* __restrict__ B,
          const double* __restrict__ R, const int N, double* __restrict__ out)
{{{_PRE}
{ebody}
  double pre = 2.0 * 3.14159265358979323846 / p;
{chr(10).join(lines)}
}}
"""
    k = cp.RawModule(code=src, options=("-std=c++14",)).get_function("vker")
    _VK_CACHE[key] = k
    return k


def _st_kernel(li, lj):
    key = (li, lj)
    k = _STK_CACHE.get(key)
    if k is not None:
        return k
    nj = lj + 2
    def s1d(axis):
        out = [f"  double s{axis}_0_0 = 1.0;"]
        for i in range(li + 1):
            for j in range(nj + 1):
                if i == 0 and j == 0:
                    continue
                ts = []
                if i > 0:
                    ts.append(f"xa{axis} * s{axis}_{i-1}_{j}")
                    if i > 1:
                        ts.append(f"{i-1}.0 * inv2p * s{axis}_{i-2}_{j}")
                    if j > 0:
                        ts.append(f"{j}.0 * inv2p * s{axis}_{i-1}_{j-1}")
                else:
                    ts.append(f"xb{axis} * s{axis}_{i}_{j-1}")
                    if j > 1:
                        ts.append(f"{j-1}.0 * inv2p * s{axis}_{i}_{j-2}")
                out.append(f"  double s{axis}_{i}_{j} = " + " + ".join(ts) + ";")
        return "\n".join(out)

    def t1(axis, i, j):
        e = f"(-2.0*bb*bb) * s{axis}_{i}_{j+2} + bb*{2*j+1}.0 * s{axis}_{i}_{j}"
        if j >= 2:
            e += f" - {0.5*j*(j-1)} * s{axis}_{i}_{j-2}"
        return "(" + e + ")"

    ci_o, cj_o = cart_order(li), cart_order(lj)
    nci, ncj = len(ci_o), len(cj_o)
    lines = []
    for uu, (ix, iy, iz) in enumerate(ci_o):
        for vv, (jx, jy, jz) in enumerate(cj_o):
            sx, sy, sz = f"s0_{ix}_{jx}", f"s1_{iy}_{jy}", f"s2_{iz}_{jz}"
            o = uu * ncj + vv
            lines.append(f"  outS[(size_t)i*{nci*ncj} + {o}] = pre * "
                         f"{sx} * {sy} * {sz};")
            lines.append(f"  outT[(size_t)i*{nci*ncj} + {o}] = pre * ("
                         f"{t1(0, ix, jx)} * {sy} * {sz} + "
                         f"{sx} * {t1(1, iy, jy)} * {sz} + "
                         f"{sx} * {sy} * {t1(2, iz, jz)});")
    body = "\n".join(s1d(d) for d in range(3))
    src = f"""
extern "C" __global__
void stker(const double* __restrict__ a, const double* __restrict__ b,
           const double* __restrict__ A, const double* __restrict__ B,
           const double* __restrict__ ci, const double* __restrict__ cj,
           const int N, double* __restrict__ outS, double* __restrict__ outT)
{{{_PRE}
{body}
  double pi_p = 3.14159265358979323846 / p;
  double pre = pi_p * sqrt(pi_p) * exp(-mu * (xa02 + xa12 + xa22)) * ci[i] * cj[i];
{chr(10).join(lines)}
}}
"""
    k = cp.RawModule(code=src, options=("-std=c++14",)).get_function("stker")
    _STK_CACHE[key] = k
    return k


#
_SPK_CACHE = {}

_SP_PRE = """
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= P) return;
  int ish = ii[p], jsh = jj[p];
  double Ax = CEN[(size_t)ish*3], Ay = CEN[(size_t)ish*3+1], Az = CEN[(size_t)ish*3+2];
  double Bx = CEN[(size_t)jsh*3], By = CEN[(size_t)jsh*3+1], Bz = CEN[(size_t)jsh*3+2];
  double ab0 = Ax - Bx, ab1 = Ay - By, ab2 = Az - Bz;
  double xa02 = ab0*ab0, xa12 = ab1*ab1, xa22 = ab2*ab2;
"""


def _sp_inner_head():
    return """
  for (int pi = 0; pi < npi; ++pi) {
    double aa = EXP[(size_t)ish*mp + pi];
    double cci = CTR[((size_t)ish*mp + pi)*mc + ki];
    for (int pj = 0; pj < npj; ++pj) {
      double bb = EXP[(size_t)jsh*mp + pj];
      double ccj = CTR[((size_t)jsh*mp + pj)*mc + kj];
      double pp = aa + bb, mu = aa*bb/pp, inv2p = 0.5/pp;
      double Px = (aa*Ax + bb*Bx)/pp, Py = (aa*Ay + bb*By)/pp, Pz = (aa*Az + bb*Bz)/pp;
      double xa0 = Px-Ax, xa1 = Py-Ay, xa2 = Pz-Az;
      double xb0 = Px-Bx, xb1 = Py-By, xb2 = Pz-Bz;
"""


def _st_kernel_sp(li, lj):
    key = ("st", li, lj)
    k = _SPK_CACHE.get(key)
    if k is not None:
        return k
    nj = lj + 2
    def s1d(ax):
        out = [f"      double s{ax}_0_0 = 1.0;"]
        for i in range(li + 1):
            for j in range(nj + 1):
                if i == 0 and j == 0:
                    continue
                ts = []
                if i > 0:
                    ts.append(f"xa{ax} * s{ax}_{i-1}_{j}")
                    if i > 1:
                        ts.append(f"{i-1}.0 * inv2p * s{ax}_{i-2}_{j}")
                    if j > 0:
                        ts.append(f"{j}.0 * inv2p * s{ax}_{i-1}_{j-1}")
                else:
                    ts.append(f"xb{ax} * s{ax}_{i}_{j-1}")
                    if j > 1:
                        ts.append(f"{j-1}.0 * inv2p * s{ax}_{i}_{j-2}")
                out.append(f"      double s{ax}_{i}_{j} = " + " + ".join(ts) + ";")
        return "\n".join(out)

    def t1(ax, i, j):
        e = f"(-2.0*bb*bb) * s{ax}_{i}_{j+2} + bb*{2*j+1}.0 * s{ax}_{i}_{j}"
        if j >= 2:
            e += f" - {0.5*j*(j-1)} * s{ax}_{i}_{j-2}"
        return "(" + e + ")"

    ci_o, cj_o = cart_order(li), cart_order(lj)
    nci_c, ncj_c = len(ci_o), len(cj_o)
    acc = "\n".join(f"  double aS{n} = 0.0, aT{n} = 0.0;" for n in range(nci_c * ncj_c))
    body, wr = [], []
    for uu, (ix, iy, iz) in enumerate(ci_o):
        for vv, (jx, jy, jz) in enumerate(cj_o):
            n = uu * ncj_c + vv
            sx, sy, sz = f"s0_{ix}_{jx}", f"s1_{iy}_{jy}", f"s2_{iz}_{jz}"
            body.append(f"      aS{n} += w * {sx} * {sy} * {sz};")
            body.append(f"      aT{n} += w * ({t1(0,ix,jx)} * {sy} * {sz} + "
                        f"{sx} * {t1(1,iy,jy)} * {sz} + {sx} * {sy} * {t1(2,iz,jz)});")
            wr.append(f"  outS[(size_t)(r0+{uu})*tot + (c0+{vv})] = aS{n};")
            wr.append(f"  outT[(size_t)(r0+{uu})*tot + (c0+{vv})] = aT{n};")
    src = f"""
extern "C" __global__
void stsp(const int* __restrict__ ii, const int* __restrict__ jj,
          const double* __restrict__ EXP, const double* __restrict__ CTR,
          const double* __restrict__ CEN, const int* __restrict__ OFF,
          const int* __restrict__ NC,
          const int P, const int npi, const int npj, const int mp, const int mc,
          const int ki, const int kj, const int tot,
          double* __restrict__ outS, double* __restrict__ outT)
{{{_SP_PRE}
{acc}
{_sp_inner_head()}
{chr(10).join(s1d(d) for d in range(3))}
      double pi_p = 3.14159265358979323846 / pp;
      double w = pi_p * sqrt(pi_p) * exp(-mu * (xa02 + xa12 + xa22)) * cci * ccj;
{chr(10).join(body)}
    }}
  }}
  int r0 = OFF[ish] + ki * NC[ish];
  int c0 = OFF[jsh] + kj * NC[jsh];
{chr(10).join(wr)}
}}
"""
    k = cp.RawModule(code=src, options=("-std=c++14",)).get_function("stsp")
    _SPK_CACHE[key] = k
    return k


def _v_kernel_sp(li, lj):
    key = ("v", li, lj)
    k = _SPK_CACHE.get(key)
    if k is not None:
        return k
    tuv = {tv: n for n, tv in enumerate(_tuv_list(li + lj))}
    nt = len(tuv)
    ebody = "\n".join(_e_code(d, li, lj, f"xa{d}", f"xb{d}").replace("  double", "      double")
                      for d in range(3))
    ci_o, cj_o = cart_order(li), cart_order(lj)
    nci_c, ncj_c = len(ci_o), len(cj_o)
    acc = "\n".join(f"  double aV{n} = 0.0;" for n in range(nci_c * ncj_c))
    body, wr = [], []
    for uu, (ix, iy, iz) in enumerate(ci_o):
        for vv, (jx, jy, jz) in enumerate(cj_o):
            n = uu * ncj_c + vv
            terms = [f"e0_{ix}_{jx}_{t} * e1_{iy}_{jy}_{u} * e2_{iz}_{jz}_{v} * Rr[{tuv[(t,u,v)]}]"
                     for t in range(ix + jx + 1)
                     for u in range(iy + jy + 1)
                     for v in range(iz + jz + 1)]
            body.append(f"      aV{n} += w * (" + " + ".join(terms) + ");")
            wr.append(f"  outV[(size_t)(r0+{uu})*tot + (c0+{vv})] = aV{n};")
    src = f"""
extern "C" __global__
void vsp(const int* __restrict__ ii, const int* __restrict__ jj,
         const double* __restrict__ EXP, const double* __restrict__ CTR,
         const double* __restrict__ CEN, const int* __restrict__ OFF,
         const int* __restrict__ NC, const double* __restrict__ R,
         const int P, const int npi, const int npj, const int mp, const int mc,
         const int ki, const int kj, const int tot,
         double* __restrict__ outV)
{{{_SP_PRE}
{acc}
  int K = npi * npj;
{_sp_inner_head()}
      const double* Rr = R + (size_t)(p*K + pi*npj + pj) * {nt};
{ebody}
      double w = cci * ccj * 2.0 * 3.14159265358979323846 / pp;
{chr(10).join(body)}
    }}
  }}
  int r0 = OFF[ish] + ki * NC[ish];
  int c0 = OFF[jsh] + kj * NC[jsh];
{chr(10).join(wr)}
}}
"""
    k = cp.RawModule(code=src, options=("-std=c++14",)).get_function("vsp")
    _SPK_CACHE[key] = k
    return k


def _rsum_kernel_sp(L):
    key = ("rs", L)
    k = _SPK_CACHE.get(key)
    if k is not None:
        return k
    tuv = _tuv_list(L)
    idx = {tv: i for i, tv in enumerate(tuv)}
    lines = []
    for n in range(L + 1):
        lines.append(f"      double r_{n}_0_0_0 = pw{n} * F[{n}];")
    for tot_ in range(1, L + 1):
        for t in range(tot_ + 1):
            for u in range(tot_ - t + 1):
                v = tot_ - t - u
                for n in range(L - tot_ + 1):
                    if t > 0:
                        e = f"dx * r_{n+1}_{t-1}_{u}_{v}"
                        if t > 1:
                            e += f" + {t-1}.0 * r_{n+1}_{t-2}_{u}_{v}"
                    elif u > 0:
                        e = f"dy * r_{n+1}_{t}_{u-1}_{v}"
                        if u > 1:
                            e += f" + {u-1}.0 * r_{n+1}_{t}_{u-2}_{v}"
                    else:
                        e = f"dz * r_{n+1}_{t}_{u}_{v-1}"
                        if v > 1:
                            e += f" + {v-1}.0 * r_{n+1}_{t}_{u}_{v-2}"
                    lines.append(f"      double r_{n}_{t}_{u}_{v} = {e};")
    accs = "\n".join(f"      acc{idx[(t,u,v)]} += w * r_0_{t}_{u}_{v};" for (t, u, v) in tuv)
    pw = "\n".join(f"  double pw{n} = " + ("1.0;" if n == 0 else f"pw{n-1} * m2p;")
                   for n in range(L + 1))
    decl = "\n".join(f"  double acc{i} = 0.0;" for i in range(len(tuv)))
    store = "\n".join(f"  out[(size_t)n_idx * {len(tuv)} + {i}] = acc{i};"
                      for i in range(len(tuv)))
    src = f"""
extern "C" __global__
void rsumsp(const int* __restrict__ ii, const int* __restrict__ jj,
            const double* __restrict__ EXP, const double* __restrict__ CEN,
            const double* __restrict__ Z, const double* __restrict__ C,
            const int P, const int npi, const int npj, const int mp, const int M,
            double* __restrict__ out)
{{
  int n_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int K = npi * npj;
  if (n_idx >= P * K) return;
  int p = n_idx / K, kk = n_idx % K, pi = kk / npj, pj = kk % npj;
  int ish = ii[p], jsh = jj[p];
  double aa = EXP[(size_t)ish*mp + pi], bb = EXP[(size_t)jsh*mp + pj];
  double pp = aa + bb;
  double Px = (aa*CEN[(size_t)ish*3]   + bb*CEN[(size_t)jsh*3])   / pp;
  double Py = (aa*CEN[(size_t)ish*3+1] + bb*CEN[(size_t)jsh*3+1]) / pp;
  double Pz = (aa*CEN[(size_t)ish*3+2] + bb*CEN[(size_t)jsh*3+2]) / pp;
  double m2p = -2.0 * pp;
{pw}
{decl}
  for (int c = 0; c < M; ++c) {{
    double dx = Px - C[(size_t)c*3];
    double dy = Py - C[(size_t)c*3+1];
    double dz = Pz - C[(size_t)c*3+2];
    double T = pp * (dx*dx + dy*dy + dz*dz);
    double F[{L+1}];
    boys{L}(T, F);
    double w = -Z[c];
{chr(10).join(lines)}
{accs}
  }}
{store}
}}
"""
    k = cp.RawModule(code=_BOYS_SRC.replace("__L__", str(L)) + src,
                     options=("-std=c++14",)).get_function("rsumsp")
    _SPK_CACHE[key] = k
    return k


def _sp_kernels():
    return knob_b("G4X_INT1E_SP") and _fused_rsum()


def _launch_pair(kern, li, lj, a, b, A, B, extra_in=(), n_out=1):
    N = int(a.size)
    ci_o, cj_o = cart_order(li), cart_order(lj)
    outs = [cp.empty((N, len(ci_o), len(cj_o)), dtype=cp.float64) for _ in range(n_out)]
    nthr = 128
    args = (cp.ascontiguousarray(a), cp.ascontiguousarray(b),
            cp.ascontiguousarray(A), cp.ascontiguousarray(B)) + tuple(extra_in) \
        + (np.int32(N),) + tuple(outs)
    kern(((N + nthr - 1) // nthr,), (nthr,), args)
    return outs


def _boys(nmax, T):
    import math
    from cupyx.scipy import special as csp
    small = T < 1e-10
    Ts = cp.where(small, cp.float64(1.0), T)
    out = []
    for n in range(nmax + 1):
        a = n + 0.5
        val = csp.gammainc(a, Ts) * math.gamma(a) / (2.0 * Ts ** a)
        ser = 1.0 / (2 * n + 1) - T / (2 * n + 3) + T * T / (2 * (2 * n + 5))
        out.append(cp.where(small, ser, val))
    return out


def _e_tab(li, lj, p, XA, XB, mu, X2):
    E = {}
    E[(0, 0, 0)] = cp.exp(-mu * X2)
    inv2p = 1.0 / (2.0 * p)
    for i in range(li + 1):
        for j in range(lj + 1):
            if i == 0 and j == 0:
                continue
            for t in range(i + j + 1):
                if i > 0:
                    v = XA * E.get((i - 1, j, t), 0)
                    if t > 0:
                        v = v + inv2p * E.get((i - 1, j, t - 1), 0)
                    v = v + (t + 1) * E.get((i - 1, j, t + 1), 0)
                else:
                    v = XB * E.get((i, j - 1, t), 0)
                    if t > 0:
                        v = v + inv2p * E.get((i, j - 1, t - 1), 0)
                    v = v + (t + 1) * E.get((i, j - 1, t + 1), 0)
                E[(i, j, t)] = v
    return E


def _r_tab(L, p, PC, T):
    F = _boys(L, T)
    R = {}
    for n in range(L + 1):
        R[(n, 0, 0, 0)] = ((-2.0 * p) ** n) * F[n]
    for tot in range(1, L + 1):
        for t in range(tot + 1):
            for u in range(tot - t + 1):
                v = tot - t - u
                for n in range(L - tot + 1):
                    if t > 0:
                        val = PC[..., 0] * R[(n + 1, t - 1, u, v)]
                        if t > 1:
                            val = val + (t - 1) * R[(n + 1, t - 2, u, v)]
                    elif u > 0:
                        val = PC[..., 1] * R[(n + 1, t, u - 1, v)]
                        if u > 1:
                            val = val + (u - 1) * R[(n + 1, t, u - 2, v)]
                    else:
                        val = PC[..., 2] * R[(n + 1, t, u, v - 1)]
                        if v > 1:
                            val = val + (v - 1) * R[(n + 1, t, u, v - 2)]
                    R[(n, t, u, v)] = val
    return {(t, u, v): R[(0, t, u, v)] for (n, t, u, v) in R if n == 0}


def _r_count(L):
    return sum(((t + 1) * (t + 2) // 2) * (L - t + 1) for t in range(L + 1)) + (L + 1)


def _nuc_budget_gb():
    return knob_f("G4X_INT1E_BUDGET_GB")


def _fused_rsum():
    return knob_b("G4X_INT1E_FUSED")


def _nuc_block(li, lj, a, b, A, B, Z, C, atom_chunk=None):
    N = int(a.size)
    natm = int(Z.size)
    L = li + lj
    cnt = _r_count(L)
    budget = _nuc_budget_gb() * 1e9
    n_chunk = max(1, int(budget / max(8.0 * cnt * natm, 1.0)))
    if n_chunk >= N:
        return _nuc_block_1(li, lj, a, b, A, B, Z, C, atom_chunk)
    ci_o, cj_o = cart_order(li), cart_order(lj)
    V = cp.empty((N, len(ci_o), len(cj_o)), dtype=cp.float64)
    for n0 in range(0, N, n_chunk):
        n1 = min(n0 + n_chunk, N)
        V[n0:n1] = _nuc_block_1(li, lj, a[n0:n1], b[n0:n1], A[n0:n1], B[n0:n1],
                                Z, C, atom_chunk)
    return V


def _nuc_block_1(li, lj, a, b, A, B, Z, C, atom_chunk=None):
    L = li + lj
    natm = int(Z.size)
    N = int(a.size)
    if _fused_rsum():
        p = a + b
        P = (a[:, None] * A + b[:, None] * B) / p[:, None]
        Rs = cp.empty((N, len(_tuv_list(L))), dtype=cp.float64)
        nthr = 128
        _rsum_kernel(L)(((N + nthr - 1) // nthr,), (nthr,),
                        (cp.ascontiguousarray(p), cp.ascontiguousarray(P),
                         cp.ascontiguousarray(Z), cp.ascontiguousarray(C),
                         np.int32(N), np.int32(natm), Rs))
        return _launch_pair(_v_kernel(li, lj), li, lj, a, b, A, B,
                            extra_in=(Rs,), n_out=1)[0]

    p = a + b
    mu = a * b / p
    P = (a[:, None] * A + b[:, None] * B) / p[:, None]
    XA, XB, AB = P - A, P - B, A - B
    Et = [_e_tab(li, lj, p, XA[:, d], XB[:, d], mu, AB[:, d] ** 2) for d in range(3)]
    if True:
        if atom_chunk is None:
            per = max(1, int(_nuc_budget_gb() * 1e9
                             / (8.0 * _r_count(L) * max(a.size, 1))))
            atom_chunk = int(min(natm, max(1, per)))
        Rsum = None
        for c0 in range(0, natm, atom_chunk):
            Cc = C[c0:c0 + atom_chunk]                     # (M,3)
            Zc = Z[c0:c0 + atom_chunk]                     # (M,)
            PC = P[:, None, :] - Cc[None, :, :]            # (N,M,3)
            T = p[:, None] * (PC ** 2).sum(axis=2)         # (N,M)
            R = _r_tab(L, p[:, None], PC, T)
            w = -Zc[None, :]
            acc = {k: (v * w).sum(axis=1) for k, v in R.items()}
            if Rsum is None:
                Rsum = acc
            else:
                for k in acc:
                    Rsum[k] += acc[k]
            del R, acc, PC, T

    ci_o, cj_o = cart_order(li), cart_order(lj)
    V = cp.zeros((a.size, len(ci_o), len(cj_o)), dtype=cp.float64)
    pre = 2.0 * cp.pi / p
    for uu, (ix, iy, iz) in enumerate(ci_o):
        for vv, (jx, jy, jz) in enumerate(cj_o):
            s = 0
            for t in range(ix + jx + 1):
                ex = Et[0][(ix, jx, t)]
                for u in range(iy + jy + 1):
                    ey = Et[1][(iy, jy, u)]
                    for v in range(iz + jz + 1):
                        s = s + ex * ey * Et[2][(iz, jz, v)] * Rsum[(t, u, v)]
            V[:, uu, vv] = pre * s
    return V


def _cart_mats(mol, with_nuc=False):
    sh = _shells(mol)
    nc = [(l + 1) * (l + 2) // 2 for l, _, _, _ in sh]
    nctr = [c.shape[1] for _, _, _, c in sh]
    off, tot = [], 0
    for k in range(len(sh)):
        off.append(tot)
        tot += nc[k] * nctr[k]
    S = cp.zeros(tot * tot, dtype=cp.float64)
    T = cp.zeros(tot * tot, dtype=cp.float64)
    V = cp.zeros(tot * tot, dtype=cp.float64) if with_nuc else None
    if with_nuc:
        Zc = cp.asarray(mol.atom_charges(), dtype=cp.float64)
        Cc = cp.asarray(mol.atom_coords(), dtype=cp.float64)

    nb = len(sh)
    mp = max(e.size for _, _, e, _ in sh)
    mc = max(c.shape[1] for _, _, _, c in sh)
    EXP = np.zeros((nb, mp)); CTR = np.zeros((nb, mp, mc)); CEN = np.zeros((nb, 3))
    for k, (_l, Ak, ek, ck) in enumerate(sh):
        EXP[k, :ek.size] = ek
        CTR[k, :ek.size, :ck.shape[1]] = ck
        CEN[k] = Ak
    larr = np.array([l for l, _, _, _ in sh])
    nparr = np.array([e.size for _, _, e, _ in sh])
    ncarr = np.array([c.shape[1] for _, _, _, c in sh])

    comps = [np.repeat(larr, nb), np.tile(larr, nb),
             np.repeat(nparr, nb), np.tile(nparr, nb),
             np.repeat(ncarr, nb), np.tile(ncarr, nb)]
    _base = np.int64(max(int(c.max()) for c in comps) + 1)
    packed = comps[0].astype(np.int64)
    for c in comps[1:]:
        packed = packed * _base + c
    _, first, inv = np.unique(packed, return_index=True, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(inv))])
    groups = {}
    for g in np.argsort(first, kind="stable"):
        f = int(first[g])
        groups[tuple(int(c[f]) for c in comps)] = order[bounds[g]:bounds[g + 1]]

    offa = np.asarray(off)
    nca = np.asarray(nc)

    if _sp_kernels():
        EXPg = cp.asarray(EXP); CTRg = cp.asarray(np.ascontiguousarray(CTR))
        CENg = cp.asarray(CEN)
        OFFg = cp.asarray(offa.astype(np.int32)); NCg = cp.asarray(nca.astype(np.int32))
        mpi, mci = int(mp), int(mc)
        nthr = 128
        for (li, lj, npi, npj, nci, ncj), flatpairs in groups.items():
            fp_all = np.asarray(flatpairs, dtype=np.int64)
            K = npi * npj
            ntuv = len(_tuv_list(li + lj))
            _per_pair = 8.0 * K * ntuv if with_nuc else 1.0
            _pchunk = max(1, int(_nuc_budget_gb() * 1e9 / max(_per_pair, 1.0)))
            for _p0 in range(0, int(fp_all.size), _pchunk):
                fp = fp_all[_p0:_p0 + _pchunk]
                iig = cp.asarray((fp // nb).astype(np.int32))
                jjg = cp.asarray((fp % nb).astype(np.int32))
                P = int(fp.size)
                Rs = None
                if with_nuc:
                    Rs = cp.empty((P * K, ntuv), dtype=cp.float64)
                    _rsum_kernel_sp(li + lj)(
                        ((P * K + nthr - 1) // nthr,), (nthr,),
                        (iig, jjg, EXPg, CENg, Zc, Cc, np.int32(P), np.int32(npi),
                         np.int32(npj), np.int32(mpi), np.int32(int(Zc.size)), Rs))
                gb = ((P + nthr - 1) // nthr,)
                for ki in range(nci):
                    for kj in range(ncj):
                        common = (iig, jjg, EXPg, CTRg, CENg, OFFg, NCg,
                                  np.int32(P), np.int32(npi), np.int32(npj),
                                  np.int32(mpi), np.int32(mci), np.int32(ki),
                                  np.int32(kj), np.int32(tot))
                        _st_kernel_sp(li, lj)(gb, (nthr,), common + (S, T))
                        if with_nuc:
                            _v_kernel_sp(li, lj)(
                                gb, (nthr,),
                                (iig, jjg, EXPg, CTRg, CENg, OFFg, NCg, Rs,
                                 np.int32(P), np.int32(npi), np.int32(npj),
                                 np.int32(mpi), np.int32(mci), np.int32(ki),
                                 np.int32(kj), np.int32(tot), V))
                del Rs
        if with_nuc:
            return S.reshape(tot, tot), T.reshape(tot, tot), V.reshape(tot, tot)
        return S.reshape(tot, tot), T.reshape(tot, tot)

    for (li, lj, npi, npj, nci, ncj), flatpairs in groups.items():
        fp = np.asarray(flatpairs, dtype=np.int64)
        ii, jj = fp // nb, fp % nb
        P = ii.size
        ei = EXP[ii, :npi]                                 # (P, npi)
        ej = EXP[jj, :npj]                                 # (P, npj)
        Ai = CEN[ii]                                       # (P, 3)
        Aj = CEN[jj]
        a = cp.asarray(np.repeat(ei, npj, axis=1).ravel())
        b = cp.asarray(np.tile(ej, (1, npi)).ravel())
        A = cp.asarray(np.repeat(Ai, npi * npj, axis=0))
        B = cp.asarray(np.repeat(Aj, npi * npj, axis=0))
        ones = cp.ones_like(a)
        Sb, Tb = _pair_block(li, lj, a, b, A, B, ones, ones)   # (P*K, nci_c, ncj_c)
        Vb = _nuc_block(li, lj, a, b, A, B, Zc, Cc) if with_nuc else None
        K = npi * npj
        nci_c = (li + 1) * (li + 2) // 2
        ncj_c = (lj + 1) * (lj + 2) // 2
        Sb = Sb.reshape(P, K, nci_c, ncj_c)
        Tb = Tb.reshape(P, K, nci_c, ncj_c)
        if with_nuc:
            Vb = Vb.reshape(P, K, nci_c, ncj_c)

        for ki in range(nci):
            coefi = CTR[ii, :npi, ki]                               # (P, npi)
            for kj in range(ncj):
                coefj = CTR[jj, :npj, kj]                           # (P, npj)
                w = cp.asarray((np.repeat(coefi, npj, axis=1)
                                * np.tile(coefj, (1, npi))))        # (P, K)
                _w = w[:, None, :]
                s = cp.matmul(_w, Sb.reshape(P, K, nci_c * ncj_c)).reshape(
                    P, nci_c, ncj_c)
                t = cp.matmul(_w, Tb.reshape(P, K, nci_c * ncj_c)).reshape(
                    P, nci_c, ncj_c)
                vv_ = (cp.matmul(_w, Vb.reshape(P, K, nci_c * ncj_c)).reshape(
                    P, nci_c, ncj_c) if with_nuc else None)
                r0 = (offa[ii] + ki * nca[ii])[:, None] + np.arange(nci_c)
                c0 = (offa[jj] + kj * nca[jj])[:, None] + np.arange(ncj_c)
                flat = cp.asarray((r0[:, :, None] * tot
                                   + c0[:, None, :]).ravel())
                S[flat] = s.ravel()
                T[flat] = t.ravel()
                if with_nuc:
                    V[flat] = vv_.ravel()
    if with_nuc:
        return S.reshape(tot, tot), T.reshape(tot, tot), V.reshape(tot, tot)
    return S.reshape(tot, tot), T.reshape(tot, tot)


_C2S_CACHE = {}


def _c2s(mol):
    key = _mol_key(mol)
    hit = _C2S_CACHE.get(key)
    if hit is not None:
        return hit
    sh = _shells(mol)
    mats = {l: np.asarray(gto.cart2sph(l)) for l in {s[0] for s in sh}}
    rows = sum(mats[l].shape[0] * c.shape[1] for l, _, _, c in sh)
    cols = sum(mats[l].shape[1] * c.shape[1] for l, _, _, c in sh)
    M = np.zeros((rows, cols), dtype=np.float64)
    r = c0 = 0
    for l, _, _, c in sh:
        m = mats[l]
        for _ in range(c.shape[1]):
            M[r:r + m.shape[0], c0:c0 + m.shape[1]] = m
            r += m.shape[0]; c0 += m.shape[1]
    Mg = cp.asarray(M)
    _C2S_CACHE.clear()
    _C2S_CACHE[key] = Mg
    return Mg


_INT1E_CACHE = {}


def _mol_key(mol):
    import hashlib
    h = hashlib.blake2b(digest_size=16)
    for arr in (mol._atm, mol._bas, mol._env):
        h.update(np.ascontiguousarray(arr).tobytes())
    return (int(mol.nbas), int(mol.nao), bool(mol.cart), h.digest())


def int1e(mol, with_nuc=False):
    if knob_b("G4X_INT1E_CACHE"):
        key = _mol_key(mol)
        hit = _INT1E_CACHE.get(key)
        if hit is None:
            hit = _int1e_all(mol)
            _INT1E_CACHE.clear()
            _INT1E_CACHE[key] = hit
        return hit if with_nuc else hit[:2]
    out = _cart_mats(mol, with_nuc=with_nuc)
    if not mol.cart:
        M = _c2s(mol)
        out = tuple(M.T @ x @ M for x in out)
    return out


def _int1e_all(mol):
    out = _cart_mats(mol, with_nuc=True)
    if not mol.cart:
        M = _c2s(mol)
        out = tuple(M.T @ x @ M for x in out)
    cp.get_default_memory_pool().free_all_blocks()
    return out


def int1e_ovlp(mol):
    return int1e(mol)[0]


def int1e_kin(mol):
    return int1e(mol)[1]


def int1e_nuc(mol):
    return int1e(mol, with_nuc=True)[2]


def hcore(mol):
    S, T, V = int1e(mol, with_nuc=True)
    return T + V


def prewarm_modules(mol):
    ls = sorted({int(s[0]) for s in _shells(mol)})
    sp = _sp_kernels()
    for li in ls:
        for lj in ls:
            if sp:
                _st_kernel_sp(li, lj)
                _v_kernel_sp(li, lj)
                _rsum_kernel_sp(li + lj)
            else:
                _st_kernel(li, lj)
                _v_kernel(li, lj)
                if _fused_rsum():
                    _rsum_kernel(li + lj)


def prewarm_profile(ao_lmax: int):
    """Compile the complete molecule-independent one-electron shell grid.

    Unlike :func:`prewarm_modules`, this entry point never inspects a molecule.
    Its sole key is the public maximum AO angular momentum, so the resulting
    CuPy cubins can be built once and reused at every NAO and geometry.
    """
    ao_lmax = int(ao_lmax)
    if ao_lmax < 0:
        raise ValueError("ao_lmax must be nonnegative")
    sp = _sp_kernels()
    for li in range(ao_lmax + 1):
        for lj in range(ao_lmax + 1):
            if sp:
                _st_kernel_sp(li, lj)
                _v_kernel_sp(li, lj)
            else:
                _st_kernel(li, lj)
                _v_kernel(li, lj)
    for total_l in range(2 * ao_lmax + 1):
        if sp:
            _rsum_kernel_sp(total_l)
        elif _fused_rsum():
            _rsum_kernel(total_l)
