"""Build Figure 5 (30 test systems + 10 larger systems).

Panel A: ZC32 compression factor (RAW / ZC32) of K5 digits of B for the 30-system test set
         and the 10 larger systems (7,200-12,520 AOs).
Panel B: Disk-backed SCF time per iteration with ZC32 divided by RAW for the 30 test systems.

Reads:
  paper_data/sm120_larger/Figure_5_source_data.csv
Writes:
  <out_dir>/Figure_5.png (600 dpi)
  <out_dir>/Figure_5.pdf
"""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

PAPER_DATA = Path(__file__).resolve().parents[1]
INK = "#111111"
SPINE = "#222222"
GRID = "#E6E6E6"

PEPTIDE_MOLS = {
    "org_daptomycin_1t5m",
    "org_gramicidin_a_1mic",
    "org_nisin_1wco",
    "pdb1gab",
    "pdb1wr0",
}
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


def plot_series(row):
    if row["family"] == "Organic molecules":
        return "Peptides and proteins" if row["molecule"] in PEPTIDE_MOLS else "Organic molecules"
    return row["family"]


def main():
    ap = argparse.ArgumentParser(description="Generate Figure 5 (ZC32 compression and disk-backed SCF performance).")
    ap.add_argument("--out-dir", type=Path, default=PAPER_DATA / "figures")
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    apply_style()
    d = pd.read_csv(PAPER_DATA / "sm120_larger" / "Figure_5_source_data.csv")
    assert len(d) == 40, f"Expected 40 rows, got {len(d)}"

    d["plot_family"] = d.apply(plot_series, axis=1)
    d["factor"] = d["raw_bytes"] / d["zc32_bytes"]
    d["ratio"] = d["disk_zc32_over_raw"]

    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}")

    def logx(ax, lo, hi, ticks):
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(FixedLocator(list(ticks)))
        ax.xaxis.set_major_formatter(fmt)
        ax.xaxis.set_minor_locator(NullLocator())

    fig, (aA, aB) = plt.subplots(1, 2, figsize=(6.30, 3.12))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.272, top=0.912, wspace=0.31)

    for f in ORDER:
        s = d[d["plot_family"] == f].sort_values("nao")
        b = s.dropna(subset=["ratio"])
        aA.plot(
            s["nao"], s["factor"], "-",
            marker=FMK[f], color=FCOL[f], ms=4.4, lw=1.15,
            mec="white", mew=0.35, zorder=3,
        )
        aB.plot(
            b["nao"], b["ratio"], "-",
            marker=FMK[f], color=FCOL[f], ms=4.4, lw=1.15,
            mec="white", mew=0.35, zorder=3,
        )

    logx(aA, 420, 15500, (500, 1000, 2000, 5000, 10000))
    aA.set_ylim(1.5, 4.28)
    aA.yaxis.set_major_locator(FixedLocator([1.5, 2.0, 2.5, 3.0, 3.5, 4.0]))
    aA.grid(axis="y", color=GRID, lw=0.55)
    aA.set_axisbelow(True)
    aA.set(xlabel="Number of AOs", ylabel="Compression factor (RAW / ZC32)")

    aB.axhline(1.0, color="#555555", lw=0.9, ls="--", zorder=1)
    logx(aB, 420, 6200, (500, 1000, 2000, 5000))
    aB.set_ylim(0.3, 1.12)
    aB.yaxis.set_major_locator(FixedLocator([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]))
    aB.grid(axis="y", color=GRID, lw=0.55)
    aB.set_axisbelow(True)
    aB.set(xlabel="Number of AOs", ylabel="SCF time per iteration, ZC32 / RAW")

    y_lbl = 0.912 + 0.024
    fig.text(0.012, y_lbl, "A", fontsize=10.0, fontweight="bold", color=INK, ha="left", va="bottom")
    fig.text(0.516, y_lbl, "B", fontsize=10.0, fontweight="bold", color=INK, ha="left", va="bottom")

    handles = [
        Line2D([], [], color=FCOL[f], marker=FMK[f], lw=1.15, ms=4.4, mec="white", mew=0.35)
        for f in ORDER
    ] + [Line2D([], [], color="#555555", lw=0.9, ls="--")]
    labels = [SHORT[f] for f in ORDER] + ["RAW baseline (= 1.0)"]

    fig.legend(
        handles, labels,
        loc="lower center", ncol=3, frameon=False, fontsize=7.3,
        bbox_to_anchor=(0.538, 0.014),
        columnspacing=1.55, handletextpad=0.45, labelspacing=0.35,
    )

    png_path = out_dir / "Figure_5.png"
    pdf_path = out_dir / "Figure_5.pdf"
    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved: {png_path}, {pdf_path}")


if __name__ == "__main__":
    main()
