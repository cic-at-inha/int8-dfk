#!/usr/bin/env python3
"""End-to-end DF-RHF SCF benchmark CLI for INT8-DFK (SM120).

Runs a full density-fitted restricted Hartree-Fock (DF-RHF) SCF calculation
using the native INT8-DFK (K5) engine and reports total energy, SCF iterations,
setup wall time, and total SCF wall time.

Example:
    python3 benchmarks/run_scf.py \
        --xyz benchmarks/molecules/test_set/water150.xyz \
        --basis def2-svp \
        --mode resident \
        --arm fusion
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_lib_dir(arm: str) -> Path:
    return REPO_ROOT / "csrc" / "build" / arm


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run end-to-end INT8-DFK DF-RHF SCF on SM120.",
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
    ap.add_argument("--conv-tol", type=float, default=1e-7, help="SCF energy convergence threshold (Eh)")
    ap.add_argument("--max-cycle", type=int, default=60, help="Maximum SCF iterations")
    ap.add_argument("--diis-space", type=int, default=None, help="Optional DIIS subspace dimension")
    ap.add_argument("--level-shift", type=float, default=None, help="Optional virtual-orbital level shift (Eh)")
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

    from pyscf import df as pyscf_df
    from pyscf import gto

    from int8_scf import Int8DFK
    from xyz_io import load_xyz_to_pyscf_atom

    atom, xyz_charge, xyz_spin = load_xyz_to_pyscf_atom(args.xyz)
    charge = xyz_charge if args.charge is None else args.charge
    spin = xyz_spin if args.spin is None else args.spin
    mol = gto.M(atom=atom, basis=args.basis, charge=charge, spin=spin, verbose=0)
    auxbasis = args.auxbasis or pyscf_df.make_auxbasis(mol, mp2fit=False)
    params = _build_run_params(args)

    t0 = time.perf_counter()
    with Int8DFK(mol, auxbasis=auxbasis, params=params, verbose=False) as dfk:
        res = dfk.scf(
            full_jk=True,
            conv_tol=args.conv_tol,
            diis_space=args.diis_space,
            max_cycle=args.max_cycle,
            level_shift=args.level_shift,
        )
        total_wall_s = time.perf_counter() - t0
        report = json.loads(dfk.report())

    summary = {
        "xyz": str(args.xyz),
        "basis": args.basis,
        "auxbasis": auxbasis,
        "nao": int(mol.nao),
        "nocc": int(mol.nelectron // 2),
        "mode": args.mode,
        "arm": args.arm,
        "lib_dir": str(lib_dir),
        "kdig": args.kdig,
        "lblk": args.lblk,
        "conv_tol": args.conv_tol,
        "total_wall_s": total_wall_s,
        "scf_result": {k: v for k, v in res.items() if isinstance(v, (int, float, str, bool, type(None)))},
        "native_report": report,
    }
    e_tot = res.get("e_tot", float("nan"))
    converged = res.get("converged", False)
    cycles = res.get("cycles", res.get("niter", "?"))
    print(
        f"[SCF] {args.xyz.name} nao={mol.nao} arm={args.arm} mode={args.mode} | "
        f"converged={converged} cycles={cycles} E={e_tot:.10f} Eh | wall={total_wall_s:.2f} s"
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
