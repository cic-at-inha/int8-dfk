#!/usr/bin/env python3
"""Steady-state pure-K benchmark CLI for INT8-DFK (SM120).

Measures setup wall time and synchronized pure Hartree-Fock exchange (K)
build latency for K5 (fusion) or K5 (non-fusion) across resident, host-stream,
and NVMe disk storage tiers.

Example:
    python3 benchmarks/run_purek.py \
        --xyz benchmarks/molecules/test_set/water150.xyz \
        --basis def2-svp \
        --mode resident \
        --arm fusion
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_lib_dir(arm: str) -> Path:
    return REPO_ROOT / "csrc" / "build" / arm


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Benchmark INT8-DFK pure-K build latency on SM120.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--xyz", required=True, type=Path, help="Input molecular geometry (.xyz)")
    ap.add_argument("--basis", default="def2-svp", help="Orbital basis set")
    ap.add_argument(
        "--auxbasis",
        default=None,
        help="Auxiliary DF basis set (defaults to PySCF RI-JK fit for --basis)",
    )
    ap.add_argument(
        "--mode",
        choices=("resident", "stream", "disk_zc32", "disk_raw"),
        default="resident",
        help="Storage tier for INT8 B digits",
    )
    ap.add_argument(
        "--arm",
        choices=("fusion", "nonfusion"),
        default="fusion",
        help="Kernel build variant under csrc/build/<arm>/ (overridden by --lib-dir)",
    )
    ap.add_argument(
        "--lib-dir",
        type=Path,
        default=None,
        help="Directory containing libint8dfk_core.so and libint8dfk_sm120_kernel.so",
    )
    ap.add_argument("--kdig", type=int, default=5, choices=(5, 6, 7), help="INT8 digit count")
    ap.add_argument("--lblk", type=int, default=384, help="Auxiliary block width (multiple of 128)")
    ap.add_argument("--vram-gb", type=float, default=None, help="Optional VRAM budget cap (GB)")
    ap.add_argument(
        "--host-budget-gb",
        type=float,
        default=None,
        help="Pinned host buffer budget for disk tier (GB)",
    )
    ap.add_argument(
        "--disk-dir",
        type=Path,
        default=None,
        help="Scratch directory for disk_zc32 / disk_raw tiers",
    )
    ap.add_argument("--warmup", type=int, default=3, help="Minimum warm-up K calls")
    ap.add_argument("--repeats", type=int, default=10, help="Minimum timed K calls")
    ap.add_argument(
        "--warmup-min-s",
        type=float,
        default=1.0,
        help="Minimum warm-up duration (s) to reach steady GPU power/clock state",
    )
    ap.add_argument(
        "--timing-min-s",
        type=float,
        default=2.0,
        help="Minimum timed loop duration (s)",
    )
    ap.add_argument("--charge", type=int, default=None, help="Molecular charge (defaults to XYZ comment / 0)")
    ap.add_argument("--spin", type=int, default=None, help="2S spin excess (defaults to XYZ comment / 0)")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON summary")
    return ap.parse_args(argv)


def _build_run_params(args: argparse.Namespace):
    from int8_scf import RunParams

    tier = "disk" if args.mode in ("disk_zc32", "disk_raw") else args.mode
    kw: dict = dict(kdig=args.kdig, tier=tier, lblk=args.lblk)
    if args.vram_gb is not None:
        kw["vram_gb"] = args.vram_gb
    if tier == "disk":
        kw["host_budget_gb"] = 0.0 if args.host_budget_gb is None else args.host_budget_gb
        kw["disk_dir"] = str(args.disk_dir or Path("/tmp/int8dfk_disk"))
    return RunParams(**kw)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    lib_dir = (args.lib_dir or _default_lib_dir(args.arm)).resolve()
    os.environ["INT8DFK_NATIVE_DIR"] = str(lib_dir)
    if args.mode == "disk_raw":
        os.environ["INT8DFK_RAW_CONTROL_PAYLOAD"] = "1"
    else:
        os.environ.pop("INT8DFK_RAW_CONTROL_PAYLOAD", None)

    sys.path.insert(0, str(REPO_ROOT / "python"))

    import cupy as cp
    import numpy as np
    from pyscf import df as pyscf_df
    from pyscf import gto, scf as pyscf_scf

    from int8_scf import Int8DFK
    from xyz_io import load_xyz_to_pyscf_atom

    atom, xyz_charge, xyz_spin = load_xyz_to_pyscf_atom(args.xyz)
    charge = xyz_charge if args.charge is None else args.charge
    spin = xyz_spin if args.spin is None else args.spin
    mol = gto.M(atom=atom, basis=args.basis, charge=charge, spin=spin, verbose=0)
    auxbasis = args.auxbasis or pyscf_df.make_auxbasis(mol, mp2fit=False)
    params = _build_run_params(args)

    # Construct a realistic closed-shell occupied orbital guess (SAD/minao) for pure-K calls.
    dm0 = pyscf_scf.hf.init_guess_by_minao(mol)
    s1e = mol.intor_symmetric("int1e_ovlp")
    evals, evecs = np.linalg.eigh(s1e)
    x_orth = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-14))) @ evecs.T
    s_half = evecs @ np.diag(np.sqrt(np.maximum(evals, 1e-14))) @ evecs.T
    w_dm, u_dm = np.linalg.eigh(s_half @ dm0 @ s_half)
    nocc = mol.nelectron // 2
    idx = np.argsort(w_dm)[::-1][:nocc]
    mo_coeff_occ = np.ascontiguousarray(x_orth @ u_dm[:, idx], dtype=np.float64)
    mo_occ = np.full(nocc, 2.0, dtype=np.float64)
    dm_gpu = cp.asarray(2.0 * (mo_coeff_occ @ mo_coeff_occ.T), dtype=cp.float64)
    c_gpu = cp.asarray(mo_coeff_occ, dtype=cp.float64)
    occ_gpu = cp.asarray(mo_occ, dtype=cp.float64)

    with Int8DFK(mol, auxbasis=auxbasis, params=params, verbose=False) as dfk:
        t0 = time.perf_counter()
        engine = dfk.engine()
        cp.cuda.Device().synchronize()
        setup_s = time.perf_counter() - t0

        def call_k():
            return engine.get_jk(
                dm=dm_gpu,
                with_j=False,
                with_k=True,
                mo_coeff=c_gpu,
                mo_occ=occ_gpu,
            )

        warmup_ms: list[float] = []
        w_start = time.perf_counter()
        while len(warmup_ms) < args.warmup or (time.perf_counter() - w_start) < args.warmup_min_s:
            tc0 = time.perf_counter()
            call_k()
            cp.cuda.Device().synchronize()
            warmup_ms.append((time.perf_counter() - tc0) * 1e3)

        call_ms: list[float] = []
        t_start = time.perf_counter()
        while len(call_ms) < args.repeats or (time.perf_counter() - t_start) < args.timing_min_s:
            tc0 = time.perf_counter()
            _, vk = call_k()
            cp.cuda.Device().synchronize()
            call_ms.append((time.perf_counter() - tc0) * 1e3)

        k_energy_ha = float(-0.25 * float(cp.sum(dm_gpu * vk).get()))
        report = json.loads(dfk.report())

    summary = {
        "xyz": str(args.xyz),
        "basis": args.basis,
        "auxbasis": auxbasis,
        "nao": int(mol.nao),
        "nocc": int(nocc),
        "mode": args.mode,
        "arm": args.arm,
        "lib_dir": str(lib_dir),
        "kdig": args.kdig,
        "lblk": args.lblk,
        "setup_s": setup_s,
        "warmup_calls": len(warmup_ms),
        "timed_calls": len(call_ms),
        "k_median_ms": statistics.median(call_ms),
        "k_mean_ms": statistics.mean(call_ms),
        "k_min_ms": min(call_ms),
        "k_max_ms": max(call_ms),
        "k_energy_ha": k_energy_ha,
        "native_report": report,
    }
    print(
        f"[pure-K] {args.xyz.name} nao={mol.nao} nocc={nocc} "
        f"arm={args.arm} mode={args.mode} | "
        f"setup={setup_s:.3f} s | K median={summary['k_median_ms']:.2f} ms "
        f"(n={len(call_ms)}, min={summary['k_min_ms']:.2f} ms)"
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
