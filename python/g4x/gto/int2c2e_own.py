from __future__ import annotations


import numpy as np
import cupy as cp

from .int1e_own import _BOYS_SRC, _tuv_list, cart_order, _shells
from knobs import knob, knob_i

try:                                          # noqa: SIM105
    from int8_scf import kernel_cache as _kc
    _kc.activate()
except Exception:
    pass


_K2C_CACHE = {}


def _e1c_code(axis, l, name):
    out = [f"      double {name}0_0 = 1.0;"]
    have = {(0, 0)}
    for i in range(1, l + 1):
        for t in range(i + 1):
            ts = []
            if t > 0 and (i - 1, t - 1) in have:
                ts.append(f"inv2{axis} * {name}{i-1}_{t-1}")
            if (i - 1, t + 1) in have:
                ts.append(f"{t+1}.0 * {name}{i-1}_{t+1}")
            if not ts:
                continue
            out.append(f"      double {name}{i}_{t} = " + " + ".join(ts) + ";")
            have.add((i, t))
    return "\n".join(out), have


def _r_code(L, dvar=("dx", "dy", "dz")):
    lines = [f"      double r_{n}_0_0_0 = pw{n} * F[{n}];" for n in range(L + 1)]
    for tot in range(1, L + 1):
        for t in range(tot + 1):
            for u in range(tot - t + 1):
                v = tot - t - u
                for n in range(L - tot + 1):
                    if t > 0:
                        e = f"{dvar[0]} * r_{n+1}_{t-1}_{u}_{v}"
                        if t > 1:
                            e += f" + {t-1}.0 * r_{n+1}_{t-2}_{u}_{v}"
                    elif u > 0:
                        e = f"{dvar[1]} * r_{n+1}_{t}_{u-1}_{v}"
                        if u > 1:
                            e += f" + {u-1}.0 * r_{n+1}_{t}_{u-2}_{v}"
                    else:
                        e = f"{dvar[2]} * r_{n+1}_{t}_{u}_{v-1}"
                        if v > 1:
                            e += f" + {v-1}.0 * r_{n+1}_{t}_{u}_{v-2}"
                    lines.append(f"      double r_{n}_{t}_{u}_{v} = {e};")
    return "\n".join(lines)


def _kernel(lP, lQ):
    key = (lP, lQ)
    k = _K2C_CACHE.get(key)
    if k is not None:
        return k
    L = lP + lQ
    ex, hx = _e1c_code("p", lP, "ax")
    eq, hq = _e1c_code("q", lQ, "bx")
    ci_o, cj_o = cart_order(lP), cart_order(lQ)
    nci, ncj = len(ci_o), len(cj_o)
    acc = "\n".join(f"  double a{n} = 0.0;" for n in range(nci * ncj))
    body, wr = [], []
    for uu, (ix, iy, iz) in enumerate(ci_o):
        for vv, (jx, jy, jz) in enumerate(cj_o):
            terms = []
            for t in range(ix + 1):
                if (ix, t) not in hx:
                    continue
                for u in range(iy + 1):
                    if (iy, u) not in hx:
                        continue
                    for v in range(iz + 1):
                        if (iz, v) not in hx:
                            continue
                        for tt in range(jx + 1):
                            if (jx, tt) not in hq:
                                continue
                            for uu2 in range(jy + 1):
                                if (jy, uu2) not in hq:
                                    continue
                                for vv2 in range(jz + 1):
                                    if (jz, vv2) not in hq:
                                        continue
                                    sgn = "-" if (tt + uu2 + vv2) % 2 else "+"
                                    terms.append(
                                        f"{sgn} ax{ix}_{t}*ax{iy}_{u}*ax{iz}_{v}"
                                        f" * bx{jx}_{tt}*bx{jy}_{uu2}*bx{jz}_{vv2}"
                                        f" * r_0_{t+tt}_{u+uu2}_{v+vv2}")
            n = uu * ncj + vv
            expr = " ".join(terms).lstrip("+ ") or "0.0"
            body.append(f"      a{n} += w * ({expr});")
            wr.append(f"  out[(size_t)(r0+{uu})*naux + (c0+{vv})] = a{n};")
    src = f"""
extern "C" __global__
void k2c(const int* __restrict__ ii, const int* __restrict__ jj,
         const double* __restrict__ EXP, const double* __restrict__ CTR,
         const double* __restrict__ CEN, const int* __restrict__ OFF,
         const int* __restrict__ NC,
         const int P, const int npi, const int npj, const int mp, const int mc,
         const int ki, const int kj, const int naux, double* __restrict__ out)
{{
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= P) return;
  int ish = ii[p], jsh = jj[p];
  double dx = CEN[(size_t)ish*3]   - CEN[(size_t)jsh*3];
  double dy = CEN[(size_t)ish*3+1] - CEN[(size_t)jsh*3+1];
  double dz = CEN[(size_t)ish*3+2] - CEN[(size_t)jsh*3+2];
  double d2 = dx*dx + dy*dy + dz*dz;
{acc}
  for (int pi = 0; pi < npi; ++pi) {{
    double pa = EXP[(size_t)ish*mp + pi];
    double cci = CTR[((size_t)ish*mp + pi)*mc + ki];
    for (int pj = 0; pj < npj; ++pj) {{
      double qb = EXP[(size_t)jsh*mp + pj];
      double ccj = CTR[((size_t)jsh*mp + pj)*mc + kj];
      double inv2p = 0.5 / pa, inv2q = 0.5 / qb;
      double alpha = pa * qb / (pa + qb);
      double T = alpha * d2;
      double F[{L+1}];
      boys{L}(T, F);
      double m2a = -2.0 * alpha;
{chr(10).join(f"      double pw{n} = " + ("1.0;" if n == 0 else f"pw{n-1} * m2a;") for n in range(L+1))}
{_r_code(L)}
{ex}
{eq}
      double w = cci * ccj * 34.986836655249725693 /
                 (pa * qb * sqrt(pa + qb));      // 2π^{{5/2}}
{chr(10).join(body)}
    }}
  }}
  int r0 = OFF[ish] + ki * NC[ish];
  int c0 = OFF[jsh] + kj * NC[jsh];
{chr(10).join(wr)}
}}
"""
    k = cp.RawModule(code=_BOYS_SRC.replace("__L__", str(L)) + src,
                     options=("-std=c++14",)).get_function("k2c")
    _K2C_CACHE[key] = k
    return k


def preload(auxmol):
    try:
        sh = _shells(auxmol)
        for lP in sorted({l for l, _, _, _ in sh}):
            for lQ in sorted({l for l, _, _, _ in sh}):
                _kernel(lP, lQ)
    except Exception:
        pass


def enabled(naux=None):
    mode = knob("G4X_INT2C2E")
    if mode in ("own", "cpu"):
        return mode == "own"
    cut = knob_i("G4X_INT2C2E_MIN_NAUX")
    return naux is not None and int(naux) >= cut


def _int2c2e_direct(auxmol):
    """Evaluate one already-canonical basis without changing its shell order."""
    from .int1e_own import _c2s
    sh = _shells(auxmol)
    nb = len(sh)
    nc = [(l + 1) * (l + 2) // 2 for l, _, _, _ in sh]
    nctr = [c.shape[1] for _, _, _, c in sh]
    off, tot = [], 0
    for k in range(nb):
        off.append(tot); tot += nc[k] * nctr[k]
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

    codes = np.stack([larr, nparr, ncarr], axis=1)
    uniq, inv = np.unique(codes, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    by_cls = [np.flatnonzero(inv == c).astype(np.int32) for c in range(len(uniq))]

    out = cp.zeros(tot * tot, dtype=cp.float64)
    EXPg = cp.asarray(EXP); CTRg = cp.asarray(np.ascontiguousarray(CTR))
    CENg = cp.asarray(CEN)
    OFFg = cp.asarray(np.asarray(off, dtype=np.int32))
    NCg = cp.asarray(np.asarray(nc, dtype=np.int32))
    nthr = 128
    for ci, iset in enumerate(by_cls):
        if iset.size == 0:
            continue
        lP, npi, nci = (int(x) for x in uniq[ci])
        for cj, jset in enumerate(by_cls):
            if jset.size == 0:
                continue
            lQ, npj, ncj = (int(x) for x in uniq[cj])
            P = int(iset.size) * int(jset.size)
            iig = cp.asarray(np.repeat(iset, jset.size))
            jjg = cp.asarray(np.tile(jset, iset.size))
            gb = ((P + nthr - 1) // nthr,)
            for ki in range(nci):
                for kj in range(ncj):
                    _kernel(lP, lQ)(gb, (nthr,),
                                    (iig, jjg, EXPg, CTRg, CENg, OFFg, NCg,
                                     np.int32(P), np.int32(npi), np.int32(npj),
                                     np.int32(mp), np.int32(mc), np.int32(ki),
                                     np.int32(kj), np.int32(tot), out))
    M = out.reshape(tot, tot)
    if not auxmol.cart:
        C = _c2s(auxmol)
        M = C.T @ M @ C
    del out
    cp.get_default_memory_pool().free_all_blocks()
    return M


def int2c2e(auxmol):
    from pyscf import gto
    from int8_scf.native_setup import _segment_contractions, _sort_segmented

    segmented, transform = _segment_contractions(auxmol)
    sorted_mol, transform, _unique, _counts, _order = _sort_segmented(
        segmented, transform)
    metric_cart = _int2c2e_direct(sorted_mol)

    # `_segment_contractions(..., normalized="sp")` intentionally leaves s/p
    # as Cartesian identities for libgint.  Legacy's ordinary PySCF C2S puts
    # these two normalisation constants in the metric transform instead.
    row_scale = np.ones(int(sorted_mol.nao), dtype=np.float64)
    if not auxmol.cart:
        ao_loc = sorted_mol.ao_loc_nr(cart=True)
        for shell, angular in enumerate(sorted_mol._bas[:, gto.ANG_OF]):
            scale = (0.28209479177387814347 if angular == 0 else
                     0.48860251190291992159 if angular == 1 else 1.0)
            row_scale[ao_loc[shell]:ao_loc[shell + 1]] = scale
    canonical = cp.asarray(np.ascontiguousarray(
        transform * row_scale[:, None], dtype=np.float64))
    return canonical.T @ metric_cart @ canonical
