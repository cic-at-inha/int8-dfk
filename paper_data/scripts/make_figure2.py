"""Figure 2 (accuracy, B200, 30 systems).
(A) max |K - K_FP64| (delta_K, eq 9) per precision grade at fixed occupied orbitals shown as
    Tukey box plots (IQR box, black median bar, 1.5xIQR whiskers, distinct per-grade outlier markers).
(B) SCF iterations of K5 vs FP64, convergence judged at |dE| < 1e-7 Ha and orbital gradient < 1e-4.
    Molecular family = colour + shape; systems with identical counts are packed in a small hexagonal
    cluster centred on their (x, y).
Reads paper_data/b200_accuracy/Figure_2_source_data.csv; writes Figure_2.png/.pdf."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, MultipleLocator, LogLocator

PAPER_DATA = Path(__file__).resolve().parents[1]

INK = "#111111"
SPINE = "#222222"
GRID = "#E6E6E6"
GRID_FAINT = "#EFEFEF"

FAMS = ["Alkane chains", "Water clusters", "Polyglycine", "Organic molecules"]
SHORT = {
    "Alkane chains": "Alkane",
    "Water clusters": "Water",
    "Polyglycine": "Polyglycine",
    "Organic molecules": "Organic & bio.",
}
FCOL = {
    "Alkane chains": "#E69F00",
    "Water clusters": "#0072B2",
    "Polyglycine": "#009E73",
    "Organic molecules": "#CC79A7",
}
FMK = {
    "Alkane chains": "s",
    "Water clusters": "o",
    "Polyglycine": "^",
    "Organic molecules": "D",
}
GORDER = ["K4-full", "K5", "K6-cut", "K6-full", "K7"]
GCOL = {
    "K4-full": "#ff7f0e",
    "K5": "#1f77b4",
    "K6-cut": "#9467bd",
    "K6-full": "#8c564b",
    "K7": "#7f7f7f",
}
GMK = {
    "K4-full": "^",
    "K5": "o",
    "K6-cut": "s",
    "K6-full": "D",
    "K7": "v",
}
LIM = (5.5, 18.5)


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
        "legend.fontsize": 7.0,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def hexcluster(frame, x="fp64_cycles_1e7", y="cycles_1e7", r=0.34):
    """Pack systems sharing the same (x, y) into a compact hexagonal cluster."""
    f = frame.copy()
    f["fo"] = f.family.map(FAMS.index)
    f = f.sort_values(["fo", "nao"])
    f["px"] = f[x].astype(float)
    f["py"] = f[y].astype(float)
    grid = np.array([(r * (i + 0.5 * j), r * np.sqrt(3) / 2 * j) for i in range(-4, 5) for j in range(-4, 5)])
    grid = grid[np.argsort(np.hypot(grid[:, 0], grid[:, 1]) + 1e-6 * np.arctan2(grid[:, 1], grid[:, 0]))]
    for _, idx in f.groupby([x, y]).groups.items():
        n = len(idx)
        pts = grid[:n] - grid[:n].mean(axis=0) if n > 1 else grid[:1] * 0
        ang = np.arctan2(pts[:, 1], pts[:, 0]) if n > 1 else np.zeros(1)
        pts = pts[np.argsort(ang)]
        f.loc[idx, "px"] += pts[:, 0]
        f.loc[idx, "py"] += pts[:, 1]
    return f


def main():
    ap = argparse.ArgumentParser(description="Generate Figure 2 (numerical accuracy and SCF iteration equivalence).")
    ap.add_argument("--out-dir", type=Path, default=PAPER_DATA / "figures")
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    apply_style()
    d = pd.read_csv(PAPER_DATA / "b200_accuracy" / "Figure_2_source_data.csv")
    k5 = d[d.grade == "K5"].copy()

    fig_w, fig_h = 6.30, 2.85
    bottom, height = 0.165, 0.725
    b_width = height * (fig_h / fig_w)
    a_left, a_width = 0.105, 0.445
    b_left = 0.652

    fig = plt.figure(figsize=(fig_w, fig_h))
    a = fig.add_axes([a_left, bottom, a_width, height])
    b = fig.add_axes([b_left, bottom, b_width, height])

    # Panel A: Tukey 1.5xIQR box plot with per-grade outlier markers
    vals = [d.loc[d.grade == g, "deltaK_max_abs_ha"].values for g in GORDER]
    pos = np.arange(len(GORDER))
    bp = a.boxplot(
        vals,
        positions=pos,
        widths=0.46,
        whis=1.5,
        patch_artist=True,
        showfliers=False,
        manage_ticks=False,
        zorder=3,
    )
    for i, g in enumerate(GORDER):
        col = GCOL[g]
        mk = GMK[g]
        bp["boxes"][i].set(facecolor=to_rgba(col, 0.22), edgecolor=col, linewidth=1.15, zorder=3)
        bp["medians"][i].set(color=INK, linewidth=2.0, solid_capstyle="butt", zorder=5)
        for j in (2 * i, 2 * i + 1):
            bp["whiskers"][j].set(color=col, linewidth=1.1, zorder=3)
            bp["caps"][j].set(color=col, linewidth=1.1, zorder=3)
        v = vals[i]
        q1, q3 = np.percentile(v, [25, 75])
        iqr = q3 - q1
        fliers = v[(v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)]
        if len(fliers):
            sz = 20 if mk in ("^", "v", "D") else 18
            a.scatter(
                np.full(len(fliers), pos[i]), fliers,
                marker=mk, s=sz, facecolors=col, edgecolors="white", linewidths=0.35, zorder=4,
            )

    a.set_yscale("log")
    a.set_xlim(-0.6, len(GORDER) - 0.4)
    a.set_ylim(2.0e-13, 3.8e-7)
    a.set_xticks(pos)
    a.set_xticklabels(GORDER)
    a.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
    a.yaxis.set_minor_locator(NullLocator())
    a.grid(axis="y", color=GRID, lw=0.55)
    a.set_axisbelow(True)
    a.set_xlabel("Precision grade")
    a.set_ylabel(r"$\delta_K$ vs FP64 (Ha)")

    # Panel B: K5 vs FP64 SCF iteration parity
    b.plot([LIM[0], LIM[1]], [LIM[0], LIM[1]], ls="--", color="#555555", lw=0.85, zorder=1)
    f_pts = hexcluster(k5, r=0.34)
    for fam in FAMS:
        s = f_pts[f_pts.family == fam]
        if not len(s):
            continue
        b.scatter(
            s.px, s.py, marker=FMK[fam], s=18,
            facecolors=FCOL[fam], edgecolors="white", linewidths=0.4, zorder=3,
        )
    b.set_xlim(*LIM)
    b.set_ylim(*LIM)
    b.set_aspect("equal", adjustable="box")
    b.xaxis.set_major_locator(MultipleLocator(2))
    b.yaxis.set_major_locator(MultipleLocator(2))
    b.grid(True, color=GRID_FAINT, lw=0.5)
    b.set_axisbelow(True)
    b.set_xlabel("FP64 SCF iterations")
    b.set_ylabel("K5 SCF iterations")

    b_handles = [
        Line2D([], [], ls="", marker=FMK[f], ms=4.8, mfc=FCOL[f], mec="white", mew=0.4)
        for f in FAMS
    ] + [Line2D([], [], ls="--", color="#555555", lw=0.85)]
    b_labels = [SHORT[f] for f in FAMS] + ["Equal counts"]
    b.legend(
        b_handles, b_labels,
        loc="upper left",
        fontsize=7.0,
        frameon=False,
        handlelength=1.4,
        handletextpad=0.45,
        borderaxespad=0.35,
        labelspacing=0.28,
    )

    y_lbl = bottom + height + 0.035
    fig.text(0.012, y_lbl, "A", fontsize=10.0, fontweight="bold", color=INK, ha="left", va="bottom")
    fig.text(0.562, y_lbl, "B", fontsize=10.0, fontweight="bold", color=INK, ha="left", va="bottom")

    png_path = out_dir / "Figure_2.png"
    pdf_path = out_dir / "Figure_2.pdf"
    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved: {png_path}, {pdf_path}")


if __name__ == "__main__":
    main()
