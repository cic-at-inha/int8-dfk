"""Generate the native AOT G1 instantiation set from a public shape policy.

`native/manifest/aot_profile_v2.json` is the only hand-edited input.  Unlike the
old measured matrix, it contains no molecule names or observed benchmark
shapes: it declares an aligned ``kp``/``njp`` grid and both B layouts.  The
runtime maps every molecule to that grid by the same shape-only rule.  Occupied
widths above the largest ``njp`` are Gram-additively chunked; ``kp`` values
outside the shipped grid remain correct but are reported as AOT misses.

Each entry becomes its own translation unit so `make -j` can compile them in
parallel: a single nvcc invocation over all of them is the build-time wall.

`--check` performs no writes and is suitable for CI.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_GENERATED = ROOT / "csrc" / "build" / "sm100_aot"
PROFILE = HERE / "aot_profile_v2.json"

# fused64 grade macros.  Keep synchronized with the grade definitions
# `G1_GRADES["fused64"]` -- the JIT/AOT bit-identity gate assumes the same
# preprocessor state, so a single differing macro silently breaks it.
FUSED64_MACROS = (
    ("G1_KDIG", 5),
    ("G1_CUT", 4),
    ("G1_MASTER64", 1),
    ("G1_NSL", 5),
    ("G1_KC_PIPE", 3),
    ("G1_EPI_WIDE", 1),
)

# BDIR requires the MMA atom's MN width to divide NJP_MMA, and the fused64 TMEM
# budget is N_T * NJP_MMA <= 512 with N_T = CUT + 1 = 5, so NJP_MMA <= 102.
# Both together leave exactly one legal value; the native SM100 dispatcher
# `_g1_tridirect_cached` derives the same 64.
NJP_MMA = 64
# The TMA (non-BDIR) arm must use *the same selector as legacy's JIT path*:
# `_g1_tridirect_cached` takes the largest 16-wide divisor no larger than the
# fused64 TMEM cap.  Restricting AOT to 64 (and 80 only for njp=320) silently
# changed the kernel: for example c90/384 is 96 in legacy but was 64 in native,
# costing an extra j tile per row block.  Keeping this small pure function here
# also makes the generated manifest expose the actual compiled tile.
def _tma_mma(njp: int) -> int:
    cap = min(128, 512 // (dict(FUSED64_MACROS)["G1_CUT"] + 1))
    candidates = [width for width in range(16, cap + 1, 16)
                  if njp % width == 0]
    if not candidates:
        raise ValueError(f"njp={njp} has no legal TMA MMA divisor")
    return max(candidates)
NST = 2
BKC = 64


def load_profile(path: Path = PROFILE) -> dict:
    document = json.loads(path.read_text())
    if document.get("schema") != "int8dfk-aot-profile-v2":
        raise SystemExit(f"{path}: unsupported schema")
    if document.get("architecture") != "sm_100a":
        raise SystemExit(f"{path}: native AOT requires architecture=sm_100a")
    if not document.get("profile_id"):
        raise SystemExit(f"{path}: profile_id is required")
    integral = document.get("integral_grid") or {}
    if int(integral.get("ao_lmax", -1)) < 0 or \
            int(integral.get("aux_lmax", -1)) < 0 or \
            integral.get("key_policy") != "angular-momentum-only":
        raise SystemExit(f"{path}: invalid molecule-independent integral grid")
    coverage = document.get("coverage") or {}
    if coverage.get("nao_limit", object()) is not None:
        raise SystemExit(f"{path}: nao_limit must be null")

    def keys(value):
        if isinstance(value, dict):
            for key, child in value.items():
                yield str(key).lower()
                yield from keys(child)
        elif isinstance(value, list):
            for child in value:
                yield from keys(child)

    forbidden = {"mol", "molecule", "geometry", "benchmark"}
    leaked = forbidden.intersection(keys(document))
    if leaked:
        raise SystemExit(
            f"{path}: molecule-derived profile keys are forbidden: {sorted(leaked)}")
    return document


def profile_entries(document: dict | None = None) -> list[dict]:
    """Expand the molecule-independent profile into exact AOT keys."""
    document = load_profile() if document is None else document
    grid = document.get("g1_tridirect") or {}
    if grid.get("grade") != "fused64" or grid.get("runner") != "ws3":
        raise SystemExit(f"{PROFILE}: generator supports fused64/ws3 only")
    kp_spec = grid.get("kp") or {}
    start = int(kp_spec.get("start", 0))
    stop = int(kp_spec.get("stop", 0))
    step = int(kp_spec.get("step", 0))
    if start <= 0 or stop < start or step <= 0 or (stop - start) % step:
        raise SystemExit(f"{PROFILE}: invalid inclusive kp grid")
    kps = range(start, stop + 1, step)
    njps = tuple(int(value) for value in (grid.get("njp") or {}).get("values", ()))
    bdirs = tuple(int(value) for value in grid.get("bdir", ()))
    if not njps or len(set(njps)) != len(njps):
        raise SystemExit(f"{PROFILE}: njp values must be non-empty and unique")
    if set(bdirs) != {0, 1}:
        raise SystemExit(f"{PROFILE}: bdir must contain exactly 0 and 1")

    entries = []
    for kp in kps:
        if kp % 128 or kp <= 0:
            raise SystemExit(f"kp={kp} must be a positive multiple of 128")
        for njp in njps:
            if njp % NJP_MMA or njp <= 0:
                raise SystemExit(
                    f"njp={njp} must be a positive multiple of {NJP_MMA} "
                    "(BDIR MN width)")
            for bdir in bdirs:
                entries.append({"kp": kp, "njp": njp, "bdir": bool(bdir)})
    unique = {(e["kp"], e["njp"], e["bdir"]): e for e in entries}
    return [unique[k] for k in sorted(unique)]


# `bdir=0` is a second instantiation, not a runtime flag: the template chooses
# B's SMEM major (`UMMA::Major::MN` under BDIR, `K` otherwise) at compile time.
# Legacy defaults `RunParams.b_direct` to False and its own measurement says
# BDIR costs time to save VRAM -- on a quiet B200 it is 1.077-1.158x per SCF
# cycle (c70/c60, ranges disjoint).  Native shipped only the BDIR arm, so it
# paid that tax on every call without anyone asking for it.
def _symbol(entry: dict) -> str:
    suffix = "b_" if entry["bdir"] else ""
    return (f"int8dfk_sm100_g1_tridir_{suffix}ws3"
            f"_kp{entry['kp']}_njp{entry['njp']}")


def _stem(entry: dict) -> str:
    suffix = "b_" if entry["bdir"] else "nb_"
    return f"aot_g1_tridir_{suffix}kp{entry['kp']}_njp{entry['njp']}"


_ARGS = """uint64_t stream_value, const int8_t* triangle,
        const int* pair_ids, const int8_t* coefficient_codes_transposed,
        const int* coefficient_indices, const int* kc_off,
        const double* a_scales_mu_p,
        const double* b_scales, const double* weights,
        int8_t* output_codes, const double* output_base,
        int nao, int naux, int nocc, int naop, int output_kp,
        int64_t tri_npair, int l_begin, int l_block, int b_nu_extent"""

_ARGS_UNNAMED = """uint64_t, const int8_t*, const int*, const int8_t*, const int*,
        const int*, const double*, const double*, const double*, int8_t*,
        const double*, int, int, int, int, int, int64_t, int, int, int"""


def _unit(entry: dict) -> str:
    macros = "\n".join(f"#define {name} {value}" for name, value in FUSED64_MACROS)
    return f'''// Generated by csrc/kernels_sm100/generate_aot_instantiations.py; do not edit.
// AOT fused64 G1 TRIDIR{"+BDIR" if entry["bdir"] else " (B via TMA)"} instantiation
// for kp={entry["kp"]} njp={entry["njp"]}.
// NOTE: The two arms want different B code layouts: BDIR gathers nu-major
// (`prepare_g1_b_base_transposed`), the TMA arm reads K-major
// (`prepare_g1_b_base`).  `core.cpp` picks the matching preparer.
#define INT8DFK_NATIVE_AOT 1
#define G1_MU_MAJOR 1
{macros}

#include "tcgen05_g1_fused.cuh"

#include <cuda_runtime_api.h>
#include <stdint.h>

#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)

extern "C" __attribute__((visibility("default")))
int {_symbol(entry)}(
        {_ARGS}) {{
    // The mu-major row decomposition is `ig = mu * l_span_pad + l`; the triangle
    // itself stays unpadded and the gather clamps its ragged tail with `nv`.
    //
    // `l_begin`/`l_block` carry legacy's `G1_LBLK` aux blocking (default 384,
    // `int8_scf/scf_loop.py`): one launch covers auxiliary rows `[l_begin,
    // l_begin + l_block)` and the caller accumulates G2 across the blocks.
    // `l_block <= 0` means "the whole auxiliary extent" -- the pre-blocking
    // behaviour.  NOTE: The row period and `CodesOut.nao_real` must be the **block
    // width**, not the clamped valid length: guarding on the valid length lets
    // the last block skip its `l >= l_valid` columns, and the shared `codes`
    // buffer then feeds G2 the previous block's residue (legacy measured a
    // dK of 1.6e-2 from exactly that).
    constexpr int KP_A = {entry["kp"]};
    // L may exceed naux for a one-block system: legacy still uses
    // pad128(naux) as the common row period and zero-fills its tail.
    const int l_span = l_block > 0 ? l_block : naux;
    const int l_valid = (l_begin >= naux) ? 0
        : ((naux - l_begin) < l_span ? (naux - l_begin) : l_span);
    if (l_begin < 0 || l_valid <= 0) return -8;
    const int64_t naux_pad = (static_cast<int64_t>(l_span) + 127) / 128 * 128;
    const int64_t n_i_pad = static_cast<int64_t>(nao) * naux_pad;
    if (n_i_pad > 0x7fffffffLL) return -8;
    // The stride belongs to the *whole* triangle, not to the block.  Pair rows
    // require 128-byte alignment, but a ragged final L frame does not require
    // retaining the wider common scheduling span.
    const int tri_lstride = (naux + 127) / 128 * 128;
    // The B plane is nu-indexed over the full AO range, so its extent is its
    // own number -- `kp` (the A column extent) may now be narrower.  A caller
    // that has not been taught the split passes 0 and gets the old aliasing.
    const int b_nu = b_nu_extent > 0 ? b_nu_extent : KP_A;
    if (b_nu < nao) return -8;
    // NOTE: The digit planes are compacted with the metric solve, so the column
    // count is handed in rather than derived from `nao`.
    const int64_t pair_count = tri_npair;
    CodesOut output{{output_codes, output_base,
                    static_cast<int64_t>(naop) * output_kp,
                    output_kp, nocc, static_cast<int>(naux_pad),
                    static_cast<int>(n_i_pad), 4, l_span}};
    ScatterOut scatter{{nullptr, 0, 0, 0, 0}};
    return g1_kc_ws3_tridirect_run<{entry["kp"]}, {entry["njp"]}, {NJP_MMA if entry["bdir"] else _tma_mma(entry["njp"])},
                                   {NST}, {BKC}, {"true" if entry["bdir"] else "false"}, false>(
        reinterpret_cast<cudaStream_t>(stream_value), triangle, pair_ids,
        pair_count, tri_lstride, l_begin, l_begin + l_valid,
        coefficient_codes_transposed,
        b_nu, coefficient_indices, nullptr, a_scales_mu_p, b_scales,
        weights, static_cast<int>(n_i_pad), static_cast<int>(n_i_pad),
        l_span, l_span, nocc, nao, scatter, output, kc_off);
}}

#else

extern "C" __attribute__((visibility("default")))
int {_symbol(entry)}(
        {_ARGS_UNNAMED}) {{
    return -1;
}}

#endif
'''


def _dispatch(entries: list[dict], profile_id: str) -> str:
    decls = "\n".join(
        f'extern "C" int {_symbol(e)}(\n        {_ARGS_UNNAMED});' for e in entries)
    arms = "\n".join(
        f'    if (b_direct == {int(e["bdir"])} && kp == {e["kp"]} && '
        f'njp == {e["njp"]}) {{\n'
        f'        return {_symbol(e)}(\n'
        f'            stream_value, triangle, pair_ids,\n'
        f'            coefficient_codes_transposed, coefficient_indices,\n'
        f'            kc_off, a_scales_mu_p, b_scales, weights, output_codes,\n'
        f'            output_base, nao, naux, nocc, naop, output_kp,\n'
        f'            tri_npair, l_begin, l_block, b_nu_extent);\n'
        f'    }}' for e in entries)
    supported = " ||\n            ".join(
        f'(b_direct == {int(e["bdir"])} && kp == {e["kp"]} && njp == {e["njp"]})'
        for e in entries) or "false"
    maxima: dict[tuple[int, bool], int] = {}
    for entry in entries:
        key = (entry["kp"], entry["bdir"])
        maxima[key] = max(maxima.get(key, 0), entry["njp"])
    max_njp_arms = "\n".join(
        f'    if (kp == {kp} && b_direct == {int(bdir)}) return {njp};'
        for (kp, bdir), njp in sorted(maxima.items()))
    rows = ",".join(
        f'{{\\"grade\\":\\"fused64\\",\\"runner\\":'
        f'\\"tridir_{"b_" if e["bdir"] else ""}ws3\\",'
        f'\\"kp\\":{e["kp"]},\\"njp\\":{e["njp"]},\\"njp_mma\\":{NJP_MMA if e["bdir"] else _tma_mma(e["njp"])},'
        f'\\"nst\\":{NST},\\"bkc\\":{BKC},\\"bdir\\":{int(e["bdir"])}}}'
        for e in entries)
    profile_id_literal = json.dumps(profile_id)
    return f'''// Generated by csrc/kernels_sm100/generate_aot_instantiations.py; do not edit.
// Runtime dispatch over the molecule-independent TRIDIR shape profile.  A miss
// returns -9 and never invokes nvcc here; the caller chooses strict failure or
// a recorded, numerically correct generic/decode fallback.
#include <stdint.h>

{decls}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g1_fused64_tridir_b_ws3(
        uint64_t stream_value, const int8_t* triangle,
        const int* pair_ids, const int8_t* coefficient_codes_transposed,
        const int* coefficient_indices, const int* kc_off,
        const double* a_scales_mu_p,
        const double* b_scales, const double* weights,
        int8_t* output_codes, const double* output_base,
        int nao, int naux, int nocc, int kp, int njp,
        int naop, int output_kp, int b_direct, int64_t tri_npair,
        int l_begin, int l_block, int b_nu_extent) {{
    // NOTE: `kp` bounds the **A column extent**.  With the analytic map the column
    // index *is* nu, so it must cover `nao`; with a screened+compacted map the
    // column is mu's w-th survivor and `kp >= max_mu k_eff` is enough -- that is
    // exactly legacy's `W_max = bucket_w(pad128(max k_eff))`, and refusing it
    // here is what kept native running a 1.17-2.50x wider A than legacy.
    // The B plane stays nu-indexed, so its extent is handed in separately as
    // `b_nu_extent` (>= nao) rather than reusing `kp`.  This is a byte-stride
    // axis, not an MMA tile: NJP is already a multiple of 64, so every digit
    // plane remains suitably aligned even when b_nu_extent is exactly nao.
    const int output_aux = l_block > 0 ? l_block : naux;
    if (!triangle || !coefficient_codes_transposed || !a_scales_mu_p ||
            !b_scales || !weights || !output_codes || !output_base ||
            nao <= 0 || naux <= 0 || nocc <= 0 || nocc > njp ||
            l_begin < 0 || l_begin >= naux || output_aux <= 0 ||
            (coefficient_indices == nullptr && kp < nao) ||
            b_nu_extent < nao ||
            naop < nao || (naop % 128) != 0 ||
            static_cast<int64_t>(output_kp) <
                static_cast<int64_t>(output_aux) * nocc ||
            (output_kp % 128) != 0) {{
        return -8;
    }}
    // The screened maps are a set: `pair_ids` selects the triangle row and
    // `coefficient_indices` the coefficient column for the *same* compacted
    // column w, and `kc_off` bounds how many of those columns are visited.
    // Mixing a screened map with an analytic one silently contracts mismatched
    // pairs, so require all three together or none of them.
    const int map_count = (pair_ids ? 1 : 0) + (coefficient_indices ? 1 : 0) +
                          (kc_off ? 1 : 0);
    if (map_count != 0 && map_count != 3) return -8;
{arms}
    return -9;
}}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g1_tridir_b_ws3_supported(int kp, int njp, int b_direct) {{
    return ({supported}) ? 1 : 0;
}}

extern "C" __attribute__((visibility("default")))
int int8dfk_sm100_g1_tridir_b_ws3_max_njp(int kp, int b_direct) {{
{max_njp_arms}
    return 0;
}}

extern "C" __attribute__((visibility("default")))
const char* int8dfk_sm100_g1_tridir_profile_id(void) {{
    return {profile_id_literal};
}}

extern "C" __attribute__((visibility("default")))
const char* int8dfk_sm100_g1_tridir_manifest_json(void) {{
    return "[{rows}]";
}}
'''


def _sources(entries: list[dict]) -> str:
    names = " \\\n\t".join(f"{_stem(e)}.cu" for e in entries)
    return ("# Generated by csrc/kernels_sm100/generate_aot_instantiations.py; do not edit.\n"
            f"AOT_G1_SOURCES := \\\n\t{names} \\\n\taot_g1_tridir_dispatch.cu\n")


def generated_files(out_dir: Path = DEFAULT_GENERATED, profile_path: Path = PROFILE) -> dict[Path, str]:
    document = load_profile(profile_path)
    entries = profile_entries(document)
    files = {out_dir / f"{_stem(e)}.cu": _unit(e) for e in entries}
    files[out_dir / "aot_g1_tridir_dispatch.cu"] = _dispatch(
        entries, str(document["profile_id"]))
    files[out_dir / "aot_g1_sources.mk"] = _sources(entries)
    return files


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_GENERATED)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    wanted = generated_files(out_dir, args.profile.resolve())
    stale: list[str] = []
    if args.check:
        for path, content in wanted.items():
            current = path.read_text() if path.exists() else None
            if current != content:
                stale.append(str(path))
        for path in out_dir.glob("aot_g1_tridir_*.cu"):
            if path not in wanted:
                stale.append(f"{path} (orphan)")
        if stale:
            print("stale generated AOT set: " + ", ".join(stale), file=sys.stderr)
            return 1
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in out_dir.glob("aot_g1_tridir_*.cu"):
        if path not in wanted:
            path.unlink()
    written = 0
    for path, content in wanted.items():
        if not path.exists() or path.read_text() != content:
            path.write_text(content)
            written += 1
    print(f"generated {len(wanted) - 2} SM100 AOT G1 units + dispatch in {out_dir} ({written} updated)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
