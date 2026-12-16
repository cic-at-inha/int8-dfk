"""Build Figure 3 (30 test systems + 10 larger systems on disk-backed ZC32).

Top row (A-D): Time per K build (ms) across 4 molecular families.
Bottom row (E-H): Time per SCF iteration (s) across 4 molecular families.

Reads:
  paper_data/sm120_main/Figure_3_source_data.csv
Writes:
  <out_dir>/Figure_3.png (600 dpi)
  <out_dir>/Figure_3.pdf
"""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, LogLocator, FixedLocator, FuncFormatter

PAPER_DATA = Path(__file__).resolve().parents[1]
INK = "#111111"
SPINE = "#222222"
GRID = "#E6E6E6"

FAMILIES = ["Alkane chains", "Water clusters", "Polyglycine", "Organic molecules"]
TITLE = {
    "Alkane chains": "Alkane chains",
    "Water clusters": "Water clusters",
    "Polyglycine": "Polyglycine",
    "Organic molecules": "Organic & biological",
}
SERIES = [
    ("K5 GPU-resident", "#1f77b4", "o", "-"),
    ("K5 disk-backed ZC32", "#9467bd", "s", "--"),
    ("FP64-boundary", "#d62728", "X", "-"),
    ("cuBLAS FP64 emulation", "#2ca02c", "v", "-"),
    ("cuBLAS native FP64", "#7f7f7f", "D", "-"),
]
PURPLE = "#9467bd"
ORG_XL = {"org168x5", "org168x8"}
PEP_XL = {"pdb1gab", "pdb1wr0"}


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
        "axes.titlesize": 8.0,
        "axes.labelpad": 3.5,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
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


def main():
    ap = argparse.ArgumentParser(description="Generate Figure 3 (SM120 pure-K and SCF timing across molecular families).")
    ap.add_argument("--out-dir", type=Path, default=PAPER_DATA / "figures")
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    apply_style()
    d = pd.read_csv(PAPER_DATA / "sm120_main" / "Figure_3_source_data.csv")

    fig, axes = plt.subplots(2, 4, figsize=(6.30, 4.65))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.205, top=0.922, wspace=0.39, hspace=0.42)

    rows = [
        ("pure-K", "Time per K build (ms)", (1, 2e6)),
        ("SCF per iteration", "Time per SCF iteration (s)", (1e-2, 2e3)),
    ]
    fmt_x = FuncFormatter(lambda v, _: f"{int(v):,}")

    for r, (panel, ylabel, ylim) in enumerate(rows):
        for c, fam in enumerate(FAMILIES):
            ax = axes[r, c]
            ax.set(xscale="log", yscale="log", xlim=(380, 18000), ylim=ylim)
            ax.xaxis.set_major_locator(FixedLocator([500, 2000, 10000]))
            ax.xaxis.set_major_formatter(fmt_x)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.grid(axis="y", color=GRID, linewidth=0.55)
            ax.set_axisbelow(True)

            ax.text(
                -0.27, 1.055 if r == 0 else 1.045, "ABCDEFGH"[r * 4 + c],
                transform=ax.transAxes, fontweight="bold", fontsize=10.0, color=INK,
                ha="left", va="bottom",
            )
            if r == 0:
                ax.set_title(TITLE[fam], fontsize=8.0, color=INK, pad=6.5, loc="center")
            else:
                ax.set_xlabel("Number of AOs")
            if c == 0:
                ax.set_ylabel(ylabel)

            for name, color, marker, ls in reversed(SERIES):
                s = d[(d.panel == panel) & (d.family == fam) & (d.series == name)].sort_values("nao")
                if s.empty:
                    continue
                ax.plot(
                    s.nao, s.value, ls=ls, marker=marker, ms=4.0, lw=1.1, color=color,
                    markeredgecolor="white", markeredgewidth=0.35,
                    zorder=3 if name.startswith("K5") else 2,
                )

            s_main_disk = d[(d.panel == panel) & (d.family == fam) & (d.series == "K5 disk-backed ZC32")].sort_values("nao")
            s_xl = d[(d.panel == panel) & (d.family == fam) & (d.series == "K5 disk-backed ZC32 (larger)")].sort_values("nao")
            if not s_xl.empty:
                if fam != "Organic molecules":
                    last_main = s_main_disk.iloc[-1:]
                    bridge = pd.concat([last_main, s_xl], ignore_index=True)
                    ax.plot(bridge.nao, bridge.value, ls="--", lw=1.05, color=PURPLE, zorder=2.8)
                    ax.plot(
                        s_xl.nao, s_xl.value, ls="", marker="s", ms=3.7,
                        mfc="white", mec=PURPLE, mew=0.95, zorder=3.5,
                    )
                else:
                    nisin = s_main_disk[s_main_disk.molecule == "org_nisin_1wco"]
                    pep_branch = pd.concat([nisin, s_xl[s_xl.molecule.isin(PEP_XL)].sort_values("nao")], ignore_index=True)
                    org_branch = s_xl[s_xl.molecule.isin(ORG_XL)].sort_values("nao")
                    ax.plot(pep_branch.nao, pep_branch.value, ls="--", lw=1.05, color=PURPLE, zorder=2.8)
                    ax.plot(org_branch.nao, org_branch.value, ls=":", lw=1.05, color=PURPLE, zorder=2.8)
                    ax.plot(
                        s_xl.nao, s_xl.value, ls="", marker="s", ms=3.7,
                        mfc="white", mec=PURPLE, mew=0.95, zorder=3.5,
                    )

    handles = [
        Line2D([], [], color=c, marker=m, ls=ls, lw=1.1, ms=4.2, markeredgecolor="white", markeredgewidth=0.35)
        for _, c, m, ls in SERIES
    ] + [
        Line2D([], [], color=PURPLE, marker="s", ls="--", lw=1.05, ms=3.9, mfc="white", mec=PURPLE, mew=0.95)
    ]
    LABEL = {
        "K5 GPU-resident": "K5 (fusion), GPU-resident",
        "K5 disk-backed ZC32": "K5 (fusion), disk-backed ZC32",
        "FP64-boundary": "K5 (non-fusion)",
    }
    labels = [LABEL.get(s[0], s[0]) for s in SERIES] + ["K5 (fusion), disk-backed ZC32 (larger)"]

    fig.legend(
        handles, labels,
        loc="lower center", ncol=3, frameon=False, fontsize=7.3,
        bbox_to_anchor=(0.518, 0.012), columnspacing=1.15, handlelength=2.1, handletextpad=0.45, labelspacing=0.35,
    )

    png_path = out_dir / "Figure_3.png"
    pdf_path = out_dir / "Figure_3.pdf"
    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved: {png_path}, {pdf_path}")


if __name__ == "__main__":
    main()
