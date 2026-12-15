#!/usr/bin/env python3
"""Regenerate all manuscript Figures 1-5 and Supporting Information Figure S1.

Usage:
    python3 paper_data/scripts/make_all_figures.py [--out-dir paper_data/figures]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DATA = SCRIPTS_DIR.parent

SCRIPTS = [
    ("Figure 1", "make_figure1.py"),
    ("Figure 2", "make_figure2.py"),
    ("Figure 3", "make_figure3.py"),
    ("Figure 4", "make_figure4.py"),
    ("Figure 5", "make_figure5.py"),
    ("Figure S1", "make_figureS1.py"),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate all manuscript and SI figures.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=PAPER_DATA / "figures",
        help="Output directory for generated PNG and PDF figures",
    )
    args = ap.parse_args(argv)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for label, filename in SCRIPTS:
        script = SCRIPTS_DIR / filename
        print(f"==> Generating {label} ({filename})...", flush=True)
        subprocess.run(
            [sys.executable, str(script), "--out-dir", str(out_dir)],
            check=True,
        )

    print(f"\nAll {len(SCRIPTS)} figures generated in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
