"""Figure 4 (SM120): GEMM and non-GEMM kernel time and device-memory traffic per K build by AO class.

Panel A: GEMM time (lines, left axis) + GEMM traffic (bars, right axis);
Panel B: non-GEMM time + non-GEMM traffic.
Per system: GEMM ms = G1 + G2, non-GEMM ms = input + boundary + other (Nsight Systems kernel sums per K call);
GB = Nsight Compute DRAM read + write per K call. Class value = median over the class's systems with both arms.
--k5-only adds the ~5,000 class (g4p_gly70, alk208; K5 fusion only) as K5-only points.

Usage: python3 paper_data/scripts/make_figure4.py [<per_system.csv> <out_dir>] [--stem NAME] [--k5-only]
"""
import argparse
import math
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator
import pandas as pd

PAPER_DATA = Path(__file__).resolve().parents[1]
FIG = PAPER_DATA / 'figures'
K5, BND = 'K5 (fusion)', 'K5 (non-fusion)'
ARM = {'fusion': K5, 'nonfusion': BND}
ORDER = ['~500', '~730', '~1,500', '~2,150', '~2,900', '~3,600', '~4,300', '~5,000']
# implementation = colour + marker + line style; bars: K5 (fusion) filled, K5 (non-fusion) hatched (JCTC: not colour alone)
S5 = {(K5, 'gemm'): dict(c='#2171b5', ls='-', lw=1.4, mk='o', ms=4.0),
      (K5, 'ng'): dict(c='#2171b5', ls='-', lw=1.4, mk='o', ms=4.0),
      (BND, 'gemm'): dict(c='#d94801', ls='--', lw=1.4, mk='X', ms=4.8),
      (BND, 'ng'): dict(c='#d94801', ls='--', lw=1.4, mk='X', ms=4.8)}
BAR5 = {K5: dict(facecolor='#9ecae1', edgecolor='#2171b5', hatch=None),
        BND: dict(facecolor='white', edgecolor='#d94801', hatch='////')}


def style():
    try:
        import seaborn as sns
        sns.set_theme(context='paper', style='whitegrid', font='sans-serif',
                      rc={'font.size': 7.5, 'axes.labelsize': 7.5, 'axes.titlesize': 8, 'xtick.labelsize': 6.5,
                          'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.edgecolor': '#4d4d4d',
                          'axes.linewidth': 0.8, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5})
    except ImportError:
        pass
    plt.rcParams['font.family'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['svg.fonttype'] = 'none'


def decades(values, pad_lo=1.0, pad_hi=3.0):
    v = [x for x in values if x and x > 0]
    return 10 ** math.floor(math.log10(min(v) / pad_lo)), 10 ** math.ceil(math.log10(max(v) * pad_hi))


def log_y(ax, lo, hi):
    ax.set_yscale('log')
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=12))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis='y', which='minor', length=0)
    ax.tick_params(axis='both', which='major', length=3, width=0.6, color='#4d4d4d')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: rf'$10^{{{int(round(math.log10(v)))}}}$'))


def class_table(per_system, k5_only):
    d = pd.read_csv(per_system)
    keep = d.in_class_median.astype(str) == 'True'
    if k5_only:
        keep |= (d.ao_class == '~5,000') & (d.arm == 'fusion')
    d = d[keep].copy()
    d['series'] = d.arm.map(ARM)
    d['gemm_ms'] = d.G1_ms + d.G2_ms
    d['gemm_GB'] = d.G1_GB + d.G2_GB
    d['nongemm_GB'] = d.input_GB + d.boundary_GB + d.other_GB
    g = d.groupby(['ao_class', 'series'])
    m = g[['nao', 'gemm_ms', 'nongemm_ms', 'gemm_GB', 'nongemm_GB']].median().reset_index()
    m = m.merge(g.molecule.agg(lambda s: ';'.join(s)).reset_index().rename(columns={'molecule': 'molecules'}))
    m['n'] = m.molecules.str.count(';') + 1
    m['ci'] = m.ao_class.map(ORDER.index)
    return m.sort_values(['series', 'ci'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('per_system', type=Path, nargs='?', default=PAPER_DATA / 'sm120_main' / 'Figure_4_source_data.csv')
    ap.add_argument('--out-dir', dest='out', type=Path, default=FIG)
    ap.add_argument('--stem', default='Figure_4')
    ap.add_argument('--k5-only', action='store_true')
    a = ap.parse_args()
    style()
    m = class_table(a.per_system, a.k5_only)
    a.out.mkdir(parents=True, exist_ok=True)
    m.drop(columns='ci').to_csv(a.out / f'{a.stem}_class_medians.csv', index=False)
    xs = m.groupby('ci').nao.median().to_dict()   # class position: median AO count of its systems
    half = 10 ** 0.032                            # one bar = 0.032 decade on the log AO axis
    left = {K5: lambda x: x / half, BND: lambda x: x}
    width = lambda x0: x0 * half - x0

    def xaxis(ax):
        ax.set_xscale('log')
        ax.xaxis.set_major_locator(FixedLocator([500, 1000, 2000, 4000]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
        ax.set_xlim(430, max(xs.values()) * 1.18)
        ax.set_xlabel('Number of AOs')

    fig = plt.figure(figsize=(6.3, 2.8))
    panels = [(fig.add_axes([0.08, 0.16, 0.335, 0.72]), 'gemm', 'GEMM'),
              (fig.add_axes([0.585, 0.16, 0.335, 0.72]), 'ng', 'Non-GEMM')]
    for ax, key, name in panels:
        col_ms, col_gb = ('gemm_ms', 'gemm_GB') if key == 'gemm' else ('nongemm_ms', 'nongemm_GB')
        ax2 = ax.twinx()
        for ser in (K5, BND):
            q = m[m.series == ser]
            for xv, v in zip([xs[c] for c in q.ci], q[col_gb]):
                ax2.bar(left[ser](xv), v, width=width(xv), align='edge', lw=0.6, zorder=1, **BAR5[ser])
        log_y(ax2, *decades(m[col_gb], pad_lo=1.0, pad_hi=1.5))
        ax2.set_ylabel(f'{name} traffic per K build (GB)')
        ax2.grid(False)
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        for ser in (BND, K5):
            q = m[m.series == ser]
            st = S5[(ser, key)]
            ax.plot([xs[c] for c in q.ci], q[col_ms], color=st['c'], ls=st['ls'], lw=st['lw'], marker=st['mk'],
                    markersize=st['ms'], markerfacecolor=st['c'], markeredgecolor='white', markeredgewidth=0.4,
                    zorder=5 if ser == K5 else 4)
        xaxis(ax)
        log_y(ax, *decades(m[col_ms], pad_lo=1.0, pad_hi=6.0))
        ax.set_ylabel(f'{name} time per K build (ms)')
        ax.grid(False, which='minor')

    def H(s, lab):
        return Line2D([], [], color=s['c'], ls=s['ls'], lw=s['lw'], marker=s['mk'], markersize=s['ms'],
                      markerfacecolor=s['c'], markeredgecolor='white', markeredgewidth=0.4, label=lab)
    kw = dict(loc='upper left', frameon=False, fontsize=5.6, handlelength=2.1, borderaxespad=0.3, labelspacing=0.28)
    panels[0][0].legend(handles=[H(S5[(K5, 'gemm')], f'{K5} GEMM time'), H(S5[(BND, 'gemm')], f'{BND} GEMM time'),
                                 Patch(lw=0.6, label=f'{K5} GEMM traffic', **BAR5[K5]),
                                 Patch(lw=0.6, label=f'{BND} GEMM traffic', **BAR5[BND])], **kw)
    panels[1][0].legend(handles=[H(S5[(K5, 'ng')], f'{K5} non-GEMM time'), H(S5[(BND, 'ng')], f'{BND} non-GEMM time'),
                                 Patch(lw=0.6, label=f'{K5} non-GEMM traffic', **BAR5[K5]),
                                 Patch(lw=0.6, label=f'{BND} non-GEMM traffic', **BAR5[BND])], **kw)
    for (ax, *_), l in zip(panels, 'AB'):
        ax.text(-0.25, 1.03, l, transform=ax.transAxes, fontsize=9.5, fontweight='bold', va='bottom', ha='left')
    for ext in ('png', 'pdf'):
        fig.savefig(a.out / f'{a.stem}.{ext}', dpi=600, bbox_inches='tight', pad_inches=0.02)
    print(m[['ao_class', 'series', 'n', 'nao', 'gemm_ms', 'nongemm_ms', 'gemm_GB', 'nongemm_GB']].to_string(index=False))


if __name__ == '__main__':
    main()
