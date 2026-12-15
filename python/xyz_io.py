"""Load project XYZ files for pyscf/gto."""
from __future__ import annotations

import re
from pathlib import Path


def parse_xyz_comment_charge_spin(comment: str) -> tuple[int, int]:
    charge_spin_re = re.compile(r"charge\s*=\s*(-?\d+)", re.I)
    spin_re = re.compile(r"spin\s*=\s*(\d+)", re.I)
    charge = 0
    spin = 0
    m = charge_spin_re.search(comment)
    if m:
        charge = int(m.group(1))
    m = spin_re.search(comment)
    if m:
        spin = int(m.group(1))
    return charge, spin


def load_xyz_to_pyscf_atom(path: Path) -> tuple[str, int, int]:
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    if len(lines) < 3:
        raise ValueError(f"XYZ too short: {path}")
    natom = int(lines[0].strip().split()[0])
    comment = lines[1] if len(lines) > 1 else ""
    charge, spin = parse_xyz_comment_charge_spin(comment)
    coord_lines: list[str] = []
    for i in range(2, 2 + natom):
        parts = lines[i].split()
        elem = parts[0]
        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
        coord_lines.append(f"{elem}  {x}  {y}  {z}")
    return "\n".join(coord_lines), charge, spin
