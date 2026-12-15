#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

DEFAULT_CARBONS = (
    20, 30, 40, 45, 50, 60, 70, 80, 90, 100, 120, 140, 150, 160, 170, 180,
    208,
)

CC_BOND = 1.5350      # Å, sp3 C-C
CCC_ANGLE = 112.0


def zigzag_backbone(n_carbon: int) -> np.ndarray:
    half = math.radians(CCC_ANGLE) / 2.0
    dx = CC_BOND * math.sin(half)
    dy = CC_BOND * math.cos(half)
    coords = np.zeros((n_carbon, 3))
    for i in range(n_carbon):
        coords[i] = (i * dx, (i % 2) * dy, 0.0)
    return coords


def build(n_carbon: int, *, optimise: bool = True):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem import rdMolTransforms as T
    from rdkit.Geometry import Point3D

    mol = Chem.RWMol()
    for _ in range(n_carbon):
        mol.AddAtom(Chem.Atom(6))
    for i in range(n_carbon - 1):
        mol.AddBond(i, i + 1, Chem.BondType.SINGLE)
    mol = mol.GetMol()
    Chem.SanitizeMol(mol)

    conf = Chem.Conformer(n_carbon)
    for i, xyz in enumerate(zigzag_backbone(n_carbon)):
        conf.SetAtomPosition(i, Point3D(*xyz))
    mol.AddConformer(conf, assignId=True)

    mol = Chem.AddHs(mol, addCoords=True)
    Chem.SanitizeMol(mol)

    if optimise:
        properties = AllChem.MMFFGetMoleculeProperties(mol)
        if properties is None:
            raise RuntimeError("MMFF94 parameters unavailable for a plain alkane")
        field = AllChem.MMFFGetMoleculeForceField(mol, properties)
        for i in range(n_carbon - 3):
            field.MMFFAddTorsionConstraint(i, i + 1, i + 2, i + 3, False,
                                           179.0, 181.0, 1.0e5)
        field.Minimize(maxIts=2000)

    conf = mol.GetConformer()
    torsions = [abs(T.GetDihedralDeg(conf, i, i + 1, i + 2, i + 3))
                for i in range(n_carbon - 3)]
    return mol, (min(torsions) if torsions else 180.0)


def to_xyz(mol, comment: str) -> str:
    from rdkit import Chem

    conf = mol.GetConformer()
    lines = [str(mol.GetNumAtoms()), comment]
    for atom in mol.GetAtoms():
        p = conf.GetAtomPosition(atom.GetIdx())
        lines.append(f"{atom.GetSymbol():2s} {p.x:14.8f} {p.y:14.8f} {p.z:14.8f}")
    return "\n".join(lines) + "\n"


def diagnose(mol) -> dict:
    conf = mol.GetConformer()
    xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                     conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())])
    carbons = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C"]
    centred = xyz - xyz.mean(axis=0)
    eigenvalues = np.sort(np.linalg.eigvalsh(centred.T @ centred / len(centred)))[::-1]
    gyration = float(np.sqrt(eigenvalues.sum()))
    separation = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    np.fill_diagonal(separation, np.inf)
    end_to_end = float(np.linalg.norm(xyz[carbons[0]] - xyz[carbons[-1]]))
    return {
        "natm": int(mol.GetNumAtoms()),
        "anisotropy": float(eigenvalues[0] / max(eigenvalues[1], 1e-12)),
        "gyration": gyration,
        "end_to_end": end_to_end,
        "end_over_gyration": end_to_end / gyration,
        "min_distance": float(separation.min()),
        "density": float(mol.GetNumAtoms() / ((4 / 3) * np.pi * gyration ** 3) * 1e3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--carbons", default=",".join(str(n) for n in DEFAULT_CARBONS))
    parser.add_argument("--out", default="benchmarks/molecules/test_set")
    parser.add_argument("--no-optimise", action="store_true",
                        help="Use purely analytic geometry without MMFF relaxation")
    parser.add_argument("--dry-run", action="store_true", help="Print diagnostics without writing XYZ files")
    args = parser.parse_args()

    carbons = [int(x) for x in args.carbons.split(",") if x.strip()]
    out_dir = Path(args.out)
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'name':14} {'natm':>5} {'min_dist':>9} {'anisotropy':>9} {'Rg':>7} "
          f"{'end_to_end/Rg':>8} {'density':>8} {'min_dihedral':>9}")
    for n_carbon in carbons:
        mol, min_torsion = build(n_carbon, optimise=not args.no_optimise)
        name = f"c{n_carbon}h{2 * n_carbon + 2}lin"
        stats = diagnose(mol)
        print(f"{name:14} {stats['natm']:>5} {stats['min_distance']:>9.3f} "
              f"{stats['anisotropy']:>9.1f} {stats['gyration']:>7.2f} "
              f"{stats['end_over_gyration']:>8.2f} {stats['density']:>8.2f} "
              f"{min_torsion:>9.1f}")
        if not args.dry_run:
            comment = (f"charge=0 spin=0 n-alkane C{n_carbon}H{2 * n_carbon + 2} all-trans; "
                       f"MMFF94 with backbone torsions constrained to 180 deg; "
                       f"benchmarks/generators/gen_alkane_linear.py")
            (out_dir / f"{name}.xyz").write_text(to_xyz(mol, comment), encoding="utf-8")
    if not args.dry_run:
        print(f"\n→ {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
