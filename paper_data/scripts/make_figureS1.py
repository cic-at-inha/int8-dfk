#!/usr/bin/env python3
"""Build SI Figure S1: 2-panel JCTC hardware limits matching main-text Figures 3 and 5.

Panel A and Panel B display the exact same 25 points (5 points per molecular family
across all 5 families) at identical AO coordinates:
  - Filled markers and solid segments: measured limit-mode runs (Table S7).
  - Open white-filled markers and dashed segments: model projections from family_walls.py
    up to each family's single-GPU ceiling (Table S8).
  - Dotted curve with small open circles in Panel A: uncompressed FP64 B for the four
    measured water runs (0.75-9.69 TB).

Writes:
  <out_dir>/Figure_S1_source_data.csv
  <out_dir>/Figure_S1.png (600 dpi)
  <out_dir>/Figure_S1.pdf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd

PAPER_DATA = Path(__file__).resolve().parents[1]
LIMIT_DIR = PAPER_DATA / "sm120_limit"

INK = "#111111"
SPINE = "#222222"
GRID = "#E6E6E6"

GIB = 2 ** 30
SSD_CAP_TB = 1.675          # 85% /cache operational stop (1,968 GB NVMe)
GPU_CAP_GIB = 0.97 * 94.97  # 92.12 GiB refusal cap (94.97 GiB usable GPU memory)

ORDER = [
    "Alkane chains",
    "Water clusters",
    "Polyglycine",
    "Organic molecules",
    "Peptides and proteins",
]
SHORT = {
    "Alkane chains": "Alkane",
    "Water clusters": "Water",
    "Polyglycine": "Polyglycine",
    "Organic molecules": "Organic",
    "Peptides and proteins": "Peptide/protein",
}
FCOL = {
    "Alkane chains": "#E69F00",
    "Water clusters": "#0072B2",
    "Polyglycine": "#009E73",
    "Organic molecules": "#CC79A7",
    "Peptides and proteins": "#882255",
}
FMK = {
    "Alkane chains": "s",
    "Water clusters": "o",
    "Polyglycine": "^",
    "Organic molecules": "D",
    "Peptides and proteins": "v",
}
WALL_KEY = {
    "Alkane chains": ("alk", 4),
    "Water clusters": ("water", 4),
    "Polyglycine": ("gly", 4),
    "Organic molecules": ("org168x", 4),
    "Peptides and proteins": ("pdb", 4),
}


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "mathtext.cal": "Liberation Sans:italic",
        "mathtext.default": "it",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.labelpad": 3.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.pad": 3.0,
        "ytick.major.pad": 3.0,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": SPINE,
        "ytick.color": SPINE,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "axes.labelcolor": INK,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_family_walls():
    p = LIMIT_DIR / "family_walls.py"
    ns: dict = {}
    exec(p.read_text(encoding="utf-8"), ns)
    return ns


def infer_family(mol: str) -> str:
    if mol.startswith("water"):
        return "Water clusters"
    if mol.startswith("alk"):
        return "Alkane chains"
    if mol.startswith("gly"):
        return "Polyglycine"
    if mol.startswith("org"):
        return "Organic molecules"
    return "Peptides and proteins"


def load_limit_measured() -> dict[tuple[str, int], dict]:
    limit_rows = json.loads((LIMIT_DIR / "limit_summary.json").read_text(encoding="utf-8"))
    out: dict[tuple[str, int], dict] = {}
    for chosen in limit_rows:
        if chosen.get("ok") is not True or chosen.get("B_zc32_GB") is None:
            continue
        mol = chosen["mol"]
        fam = infer_family(mol)
        nao = int(chosen["nao"])
        out[(fam, nao)] = {
            "molecule": mol,
            "family": fam,
            "nao": nao,
            "zc32_tb": float(chosen["B_zc32_GB"]) / 1e3,
            "fp64_tb": float(chosen["B_raw_GB"]) * 1.6 / 1e3,
            "peak_gpu_gib": float(chosen["gpu_MiB_max"]) / 1024.0,
            "measured": True,
            "status": "measured (limit-mode)",
            "source": "limit_summary.json",
        }
    return out


def build_family_grids(ceilings: dict[str, dict], measured: dict[tuple[str, int], dict]) -> dict[str, list[tuple[str, int]]]:
    grids: dict[str, list[tuple[str, int]]] = {
        "Water clusters": [
            ("water300", 7200),
            ("water700", 16800),
            ("water900", 21600),
            ("water1000", 24000),
            ("water_wall", ceilings["Water clusters"]["nao"]),
        ],
        "Alkane chains": [
            ("alk330", 7930),
            ("alk520_model", 12490),
            ("alk930_model", 22330),
            ("alk1200_model", 28810),
            ("alk_wall", ceilings["Alkane chains"]["nao"]),
        ],
        "Polyglycine": [
            ("gly110", 7834),
            ("gly176", 12520),
            ("gly310", 22034),
            ("gly410_model", 29134),
            ("gly_wall", ceilings["Polyglycine"]["nao"]),
        ],
        "Organic molecules": [
            ("org168x5", 7710),
            ("org168x8", 12336),
            ("org168x11_model", 16962),
            ("org168x14_model", 21588),
            ("org168x_wall", ceilings["Organic molecules"]["nao"]),
        ],
        "Peptides and proteins": [
            ("pdb1gab", 8026),
            ("pdb1wr0", 12256),
            ("pdb_15k_model", 15286),
            ("pdb_18k_model", 18316),
            ("pdb_wall", ceilings["Peptides and proteins"]["nao"]),
        ],
    }
    for (fam, nao), rec in measured.items():
        existing_ns = {n for _, n in grids[fam]}
        if nao not in existing_ns:
            grids[fam].append((rec["molecule"], nao))
            grids[fam].sort(key=lambda t: t[1])
    return grids


def main():
    ap = argparse.ArgumentParser(description="Generate SI Figure S1 (single-GPU size limits and hardware walls).")
    ap.add_argument("--out-dir", type=Path, default=PAPER_DATA / "figures")
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    walls_ns = load_family_walls()
    estimate = walls_ns["estimate"]
    wall_fn = walls_ns["wall"]
    measured = load_limit_measured()
    assert ("Water clusters", 24000) in measured, "Expected passing water1000 in limit_summary.json"
    assert len(measured) == 12, f"Expected 12 measured limit-mode runs, got {len(measured)}"

    ceilings: dict[str, dict] = {}
    for fam in ORDER:
        wkey, split = WALL_KEY[fam]
        nmax, hit, emax = wall_fn(wkey, split)
        ceilings[fam] = {
            "nao": nmax,
            "hit": hit[0],
            "zc32_tb": emax["SSD"] / 1e12,
            "gpu_gib": max(emax["solve"], emax["assembly"], emax["K phase"]) / GIB,
        }

    grids = build_family_grids(ceilings, measured)

    source_rows = []
    series_data: dict[str, list[dict]] = {}
    for fam in ORDER:
        wkey, split = WALL_KEY[fam]
        pts = []
        for idx, (label, nao) in enumerate(grids[fam]):
            is_end = (idx == len(grids[fam]) - 1)
            if (fam, nao) in measured:
                rec = dict(measured[(fam, nao)])
                rec["is_limit"] = is_end
            else:
                e = estimate(wkey, float(nao), split)
                rec = {
                    "molecule": label,
                    "family": fam,
                    "nao": nao,
                    "zc32_tb": e["SSD"] / 1e12,
                    "fp64_tb": np.nan,
                    "peak_gpu_gib": max(e["solve"], e["assembly"], e["K phase"]) / GIB,
                    "measured": False,
                    "is_limit": is_end,
                    "status": f"projected ({ceilings[fam]['hit']} wall)" if is_end else "projected (model)",
                    "source": f"family_walls.py (G2_SPLIT_K={split})",
                }
            pts.append(rec)
            source_rows.append({k: v for k, v in rec.items() if k not in ("measured", "is_limit")})
        series_data[fam] = pts

    out_csv = out_dir / "Figure_S1_source_data.csv"
    pd.DataFrame(source_rows).to_csv(out_csv, index=False, lineterminator="\n")

    apply_style()
    fmt_x = FuncFormatter(lambda v, _: f"{int(v):,}")
    fmt_y_log = FuncFormatter(lambda v, _: f"{v:g}")

    def style_ax(ax):
        ax.set_xlim(5000, 41500)
        ax.xaxis.set_major_locator(FixedLocator([10000, 20000, 30000, 40000]))
        ax.xaxis.set_minor_locator(FixedLocator([5000, 15000, 25000, 35000]))
        ax.xaxis.set_major_formatter(fmt_x)
        ax.grid(axis="y", color=GRID, lw=0.55)
        ax.set_axisbelow(True)
        ax.set_xlabel("Number of AOs")

    fig, (aA, aB) = plt.subplots(1, 2, figsize=(6.30, 3.35))
    fig.subplots_adjust(left=0.095, right=0.970, bottom=0.14, top=0.77, wspace=0.31)

    aA.axhline(SSD_CAP_TB, color="#555555", lw=0.95, ls="--", zorder=1)
    aA.text(
        40800, SSD_CAP_TB * 1.32, "1.68 TB (85% SSD)",
        fontsize=7.1, color="#4D4D4D", ha="right", va="bottom",
    )
    aB.axhline(GPU_CAP_GIB, color="#555555", lw=0.95, ls="--", zorder=1)
    aB.text(
        6000, GPU_CAP_GIB + 3.0, "92.1 GiB (97% GPU)",
        fontsize=7.1, color="#4D4D4D", ha="left", va="bottom",
    )

    w_meas = [p for p in series_data["Water clusters"] if p["measured"]]
    aA.plot(
        [p["nao"] for p in w_meas], [p["fp64_tb"] for p in w_meas], ":",
        color=FCOL["Water clusters"], lw=1.35,
        marker="o", ms=3.6, mfc="white", mec=FCOL["Water clusters"], mew=0.95,
        zorder=2.5,
    )

    for fam in ORDER:
        col, mk = FCOL[fam], FMK[fam]
        pts = series_data[fam]
        ls_dash = (0, (4.5, 3.0)) if fam == "Alkane chains" else ((3.75, (4.5, 3.0)) if fam == "Polyglycine" else "--")
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            both_m = p0["measured"] and p1["measured"]
            ls_seg = "-" if both_m else ls_dash
            lw_seg = 1.35 if both_m else 1.2
            z_seg = 3.5 if both_m else (3.1 if fam == "Organic molecules" else 3.0)
            aA.plot([p0["nao"], p1["nao"]], [p0["zc32_tb"], p1["zc32_tb"]], linestyle=ls_seg, color=col, lw=lw_seg, zorder=z_seg)
            aB.plot([p0["nao"], p1["nao"]], [p0["peak_gpu_gib"], p1["peak_gpu_gib"]], linestyle=ls_seg, color=col, lw=lw_seg, zorder=z_seg)

        for p in pts:
            is_end = p["is_limit"]
            if p["measured"]:
                aA.plot(p["nao"], p["zc32_tb"], linestyle="none", marker=mk, color=col, ms=4.8, mec="white", mew=0.4, zorder=5.0)
                aB.plot(p["nao"], p["peak_gpu_gib"], linestyle="none", marker=mk, color=col, ms=4.8, mec="white", mew=0.4, zorder=5.0)
            else:
                ms_A = (5.6 if fam in ("Organic molecules", "Alkane chains") else 4.7) if is_end else (5.2 if fam in ("Organic molecules", "Alkane chains") else 4.5)
                ms_B = (5.6 if fam == "Alkane chains" else 4.8) if is_end else (5.2 if fam == "Alkane chains" else 4.5)
                z_A = (4.9 if fam in ("Water clusters", "Polyglycine") else 4.5) if is_end else (4.6 if fam == "Polyglycine" else 4.3)
                z_B = (4.9 if fam == "Polyglycine" else 4.5) if is_end else (4.6 if fam == "Polyglycine" else 4.3)
                mew_val = 1.25 if is_end else 1.1
                aA.plot(p["nao"], p["zc32_tb"], linestyle="none", marker=mk, mfc="white", mec=col, mew=mew_val, ms=ms_A, zorder=z_A)
                aB.plot(p["nao"], p["peak_gpu_gib"], linestyle="none", marker=mk, mfc="white", mec=col, mew=mew_val, ms=ms_B, zorder=z_B)

    aA.set_yscale("log")
    aA.set_ylim(0.04, 16.0)
    aA.yaxis.set_major_locator(FixedLocator([0.1, 0.5, 1.0, 5.0, 10.0]))
    aA.yaxis.set_major_formatter(fmt_y_log)
    aA.yaxis.set_minor_locator(NullLocator())
    style_ax(aA)
    aA.set_ylabel(r"Storage size of $B$ (TB)")

    aB.set_ylim(0, 108)
    aB.yaxis.set_major_locator(FixedLocator([0, 20, 40, 60, 80, 100]))
    style_ax(aB)
    aB.set_ylabel("Peak GPU memory (GiB)")

    y_lbl = 0.77 + 0.032
    fig.text(0.012, y_lbl, "A", fontsize=10.0, fontweight="bold", color=INK, ha="left", va="bottom")
    fig.text(0.516, y_lbl, "B", fontsize=10.0, fontweight="bold", color=INK, ha="left", va="bottom")

    h_fam = [
        Line2D([], [], color=FCOL[f], marker=FMK[f], lw=1.25, ms=4.5, mec="white", mew=0.35)
        for f in ORDER
    ]
    l_fam = [SHORT[f] for f in ORDER]
    leg1 = fig.legend(
        h_fam, l_fam,
        loc="upper center", ncol=5, frameon=False, fontsize=7.2,
        bbox_to_anchor=(0.535, 0.992),
        columnspacing=1.15, handlelength=1.8, handletextpad=0.4,
    )
    fig.add_artist(leg1)

    h_enc = [
        Line2D([], [], color="#333333", marker="o", lw=1.25, ls="-", mfc="#333333", mec="white", mew=0.35, ms=4.5),
        Line2D([], [], color="#333333", marker="o", lw=1.15, ls="--", mfc="white", mec="#333333", mew=1.15, ms=4.4),
        Line2D([], [], color=FCOL["Water clusters"], marker="o", lw=1.3, ls=":", mfc="white", mec=FCOL["Water clusters"], mew=0.95, ms=3.8),
        Line2D([], [], color="#555555", lw=0.95, ls="--"),
    ]
    l_enc = ["Measured", "Projected (model)", r"FP64 $B$ (Water)", "Operational limit"]
    fig.legend(
        h_enc, l_enc,
        loc="upper center", ncol=4, frameon=False, fontsize=7.2,
        bbox_to_anchor=(0.535, 0.934),
        columnspacing=1.3, handlelength=1.9, handletextpad=0.4,
    )

    out_png = out_dir / "Figure_S1.png"
    out_pdf = out_dir / "Figure_S1.pdf"
    fig.savefig(out_png, dpi=600)
    fig.savefig(out_pdf)
    plt.close(fig)
    print("Saved:", out_png)
    print("Saved:", out_pdf)
    print("Saved:", out_csv)


if __name__ == "__main__":
    main()
