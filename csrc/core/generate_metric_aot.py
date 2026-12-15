"""Generate native CUDA metric kernels with legacy's exact arithmetic graph.

The legacy evaluator in :mod:`g4x.gto.int2c2e_own` generates one scalar,
fully-expanded McMurchie--Davidson kernel per angular pair.  A loop-based C++
translation is mathematically equivalent, but the auxiliary metric is ill
conditioned enough that its different rounding graph is visible after POTRF.

This generator deliberately imports the legacy code-generation helpers and
changes only the input plumbing: native's segmented/sorted libcint descriptors
replace legacy's packed EXP/CTR/CEN tables.  Each segmented shell has one
contraction, so the resulting primitive loop and every floating-point
expression are otherwise the same.  Both angular directions are emitted;
legacy evaluates the full matrix and POTRF consumes its independently computed
lower triangle rather than a mirrored upper triangle.

The generated files are checked in.  ``--check`` performs no writes.
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
G4X_ROOT = ROOT / "python" / "g4x"
DEFAULT_GENERATED = ROOT / "csrc" / "build" / "metric_aot"


def _load_codegen_symbols(path: Path, names: set[str]) -> dict:
    """Load pure code-generation definitions without importing GPU runtime."""
    tree = ast.parse(path.read_text(), filename=str(path))
    selected = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in names:
                selected.append(node)
        elif isinstance(node, ast.Assign):
            targets = {target.id for target in node.targets
                       if isinstance(target, ast.Name)}
            if targets.intersection(names):
                selected.append(node)
    namespace: dict = {}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"),
         namespace)
    missing = names - namespace.keys()
    if missing:
        raise RuntimeError(f"missing codegen symbols in {path}: {sorted(missing)}")
    return namespace


_INT1E = _load_codegen_symbols(
    G4X_ROOT / "gto" / "int1e_own.py", {"_BOYS_SRC", "cart_order"})
_INT2C = _load_codegen_symbols(
    G4X_ROOT / "gto" / "int2c2e_own.py", {"_e1c_code", "_r_code"})
_BOYS_SRC = _INT1E["_BOYS_SRC"]
cart_order = _INT1E["cart_order"]
_e1c_code = _INT2C["_e1c_code"]
_r_code = _INT2C["_r_code"]

MAX_ANGULAR = 6


def _symbol(lp: int, lq: int) -> str:
    return f"int8dfk_sm100_metric_exact_lp{lp}_lq{lq}"


def _stem(lp: int, lq: int) -> str:
    return f"aot_metric_lp{lp}_lq{lq}"


_ARGS = """uint64_t stream_value,
        const int* bra_shells, int nbra,
        const int* ket_shells, int nket,
        const int* atm, const int* bas, const double* env,
        const int* ao_loc, int aux_cart_base, int naux_cart,
        double* output, int normalize_spherical, int mirror"""

_ARGS_UNNAMED = """uint64_t, const int*, int, const int*, int,
        const int*, const int*, const double*, const int*, int, int,
        double*, int, int"""


def _unit(lp: int, lq: int) -> str:
    total_angular = lp + lq
    expansion_p, have_p = _e1c_code("p", lp, "ax")
    expansion_q, have_q = _e1c_code("q", lq, "bx")
    cart_p = cart_order(lp)
    cart_q = cart_order(lq)
    ncart_q = len(cart_q)
    accumulators = "\n".join(
        f"  double a{index} = 0.0;"
        for index in range(len(cart_p) * len(cart_q)))
    contractions: list[str] = []
    stores: list[str] = []
    for component_p, (px, py, pz) in enumerate(cart_p):
        for component_q, (qx, qy, qz) in enumerate(cart_q):
            terms: list[str] = []
            for tx in range(px + 1):
                if (px, tx) not in have_p:
                    continue
                for ty in range(py + 1):
                    if (py, ty) not in have_p:
                        continue
                    for tz in range(pz + 1):
                        if (pz, tz) not in have_p:
                            continue
                        for qtx in range(qx + 1):
                            if (qx, qtx) not in have_q:
                                continue
                            for qty in range(qy + 1):
                                if (qy, qty) not in have_q:
                                    continue
                                for qtz in range(qz + 1):
                                    if (qz, qtz) not in have_q:
                                        continue
                                    sign = "-" if (qtx + qty + qtz) % 2 else "+"
                                    terms.append(
                                        f"{sign} ax{px}_{tx}*ax{py}_{ty}*ax{pz}_{tz}"
                                        f" * bx{qx}_{qtx}*bx{qy}_{qty}*bx{qz}_{qtz}"
                                        f" * r_0_{tx+qtx}_{ty+qty}_{tz+qtz}")
            index = component_p * ncart_q + component_q
            expression = " ".join(terms).lstrip("+ ") or "0.0"
            contractions.append(f"      a{index} += w * ({expression});")
            stores.append(
                f"  {{ const double value = normalization * a{index};\n"
                f"    out[(size_t)(r0+{component_p})*naux + "
                f"(c0+{component_q})] = value;\n"
                f"    if (mirror) out[(size_t)(c0+{component_q})*naux + "
                f"(r0+{component_p})] = value; }}")
    powers = "\n".join(
        f"      double pw{n} = " +
        ("1.0;" if n == 0 else f"pw{n-1} * m2a;")
        for n in range(total_angular + 1))
    boys = _BOYS_SRC.replace("__L__", str(total_angular))
    return f'''// Generated by csrc/core/generate_metric_aot.py; do not edit.
// Exact legacy arithmetic graph for auxiliary metric (lp,lq)=({lp},{lq}).
#include <cuda_runtime_api.h>
#include <stdint.h>

{boys}

extern "C" __global__
void metric_exact_kernel_lp{lp}_lq{lq}(
        const int* __restrict__ ii, const int* __restrict__ jj,
        const int* __restrict__ atm, const int* __restrict__ bas,
        const double* __restrict__ env, const int* __restrict__ ao_loc,
        int64_t pair_count, int nket, int aux_cart_base, int naux,
        double* __restrict__ out, int normalize_spherical, int mirror) {{
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pair_count) return;
  int ish = ii[p / nket];
  int jsh = jj[p - (p / nket) * nket];
  int iatom = bas[(size_t)ish*8];
  int jatom = bas[(size_t)jsh*8];
  int icoord = atm[(size_t)iatom*6+1];
  int jcoord = atm[(size_t)jatom*6+1];
  double dx = env[icoord]   - env[jcoord];
  double dy = env[icoord+1] - env[jcoord+1];
  double dz = env[icoord+2] - env[jcoord+2];
  double d2 = dx*dx + dy*dy + dz*dz;
  int npi = bas[(size_t)ish*8+2];
  int npj = bas[(size_t)jsh*8+2];
  int iexp = bas[(size_t)ish*8+5];
  int jexp = bas[(size_t)jsh*8+5];
  int icoeff = bas[(size_t)ish*8+6];
  int jcoeff = bas[(size_t)jsh*8+6];
{accumulators}
  for (int pi = 0; pi < npi; ++pi) {{
    double pa = env[iexp + pi];
    double cci = env[icoeff + pi];
    for (int pj = 0; pj < npj; ++pj) {{
      double qb = env[jexp + pj];
      double ccj = env[jcoeff + pj];
      double inv2p = 0.5 / pa, inv2q = 0.5 / qb;
      double alpha = pa * qb / (pa + qb);
      double T = alpha * d2;
      double F[{total_angular + 1}];
      boys{total_angular}(T, F);
      double m2a = -2.0 * alpha;
{powers}
{_r_code(total_angular)}
{expansion_p}
{expansion_q}
      double w = cci * ccj * 34.986836655249725693 /
                 (pa * qb * sqrt(pa + qb));
{chr(10).join(contractions)}
    }}
  }}
  int r0 = ao_loc[ish] - aux_cart_base;
  int c0 = ao_loc[jsh] - aux_cart_base;
  double normalization = 1.0;
  if (normalize_spherical) {{
    constexpr double s_normalization = 0.28209479177387814347;
    constexpr double p_normalization = 0.48860251190291992159;
    normalization *= {lp} == 0 ? s_normalization :
                     {lp} == 1 ? p_normalization : 1.0;
    normalization *= {lq} == 0 ? s_normalization :
                     {lq} == 1 ? p_normalization : 1.0;
  }}
{chr(10).join(stores)}
}}

extern "C" __attribute__((visibility("default")))
int {_symbol(lp, lq)}({_ARGS}) {{
  if (!bra_shells || !ket_shells || !atm || !bas || !env || !ao_loc ||
      !output || nbra <= 0 || nket <= 0 || naux_cart <= 0) {{
    return static_cast<int>(cudaErrorInvalidValue);
  }}
  constexpr int threads = 128;
  const int64_t pairs = static_cast<int64_t>(nbra) * nket;
  const unsigned blocks = static_cast<unsigned>((pairs + threads - 1) / threads);
  metric_exact_kernel_lp{lp}_lq{lq}<<<blocks, threads, 0,
      reinterpret_cast<cudaStream_t>(stream_value)>>>(
      bra_shells, ket_shells, atm, bas, env, ao_loc, pairs, nket,
      aux_cart_base, naux_cart, output, normalize_spherical, mirror);
  return static_cast<int>(cudaPeekAtLastError());
}}
'''


def _dispatch(pairs: list[tuple[int, int]]) -> str:
    declarations = "\n".join(
        f'extern "C" int {_symbol(lp, lq)}({_ARGS_UNNAMED});'
        for lp, lq in pairs)
    arms = "\n".join(
        f"  if (lp == {lp} && lq == {lq}) return {_symbol(lp, lq)}(\n"
        "      stream_value, bra_shells, nbra, ket_shells, nket, atm, bas,\n"
        "      env, ao_loc, aux_cart_base, naux_cart, output,\n"
        "      normalize_spherical, mirror);"
        for lp, lq in pairs)
    return f'''// Generated by csrc/core/generate_metric_aot.py; do not edit.
#include <cuda_runtime_api.h>
#include <stdint.h>

{declarations}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_metric_2c_exact(
        uint64_t stream_value, int lp, int lq,
        const int* bra_shells, int nbra,
        const int* ket_shells, int nket,
        const int* atm, const int* bas, const double* env,
        const int* ao_loc, int aux_cart_base, int naux_cart,
        double* output, int normalize_spherical, int mirror) {{
{arms}
  return static_cast<int>(cudaErrorInvalidValue);
}}
'''


def _makefile(stems: list[str]) -> str:
    sources = [f"{stem}.cu" for stem in stems]
    lines = ["# Generated by csrc/core/generate_metric_aot.py; do not edit.",
             "AOT_METRIC_SOURCES := \\"]
    lines.extend(
        f"\t{source}" + (" \\" if index + 1 < len(sources) else "")
        for index, source in enumerate(sources))
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_GENERATED)
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    sources_mk = out_dir / "aot_metric_sources.mk"
    pairs = [(lp, lq) for lp in range(MAX_ANGULAR + 1)
             for lq in range(MAX_ANGULAR + 1)]
    expected: dict[Path, str] = {
        out_dir / f"{_stem(lp, lq)}.cu": _unit(lp, lq)
        for lp, lq in pairs
    }
    dispatch_stem = "aot_metric_dispatch"
    expected[out_dir / f"{dispatch_stem}.cu"] = _dispatch(pairs)
    expected[sources_mk] = _makefile(
        [_stem(lp, lq) for lp, lq in pairs] + [dispatch_stem])
    stale = set(out_dir.glob("aot_metric_lp*_lq*.cu")) - set(expected)
    mismatches = [path for path, content in expected.items()
                  if not path.exists() or path.read_text() != content]
    if args.check:
        if stale or mismatches:
            for path in sorted(stale | set(mismatches)):
                print(path)
            return 1
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in stale:
        path.unlink()
    for path, content in expected.items():
        if not path.exists() or path.read_text() != content:
            path.write_text(content)
    print(f"generated {len(pairs)} metric kernels + dispatch in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
