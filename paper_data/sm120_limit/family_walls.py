#!/usr/bin/env python3
"""Hardware-bound single-GPU size-limit projection model for SM120 (RTX PRO 6000 Blackwell).

Anchors each molecular family on its largest measured disk-backed ZC32 system tabulated in
the Supporting Information (Tables S5-S7):
  - Peptides/proteins: pdb1wr0 (12,256 AOs, Table S7)
  - Organic clusters:  org168x8 (12,336 AOs, Table S7)
  - Water clusters:    water1000 (24,000 AOs, Table S7)
  - Polyglycine:       gly310 (22,034 AOs, Table S7)
  - Alkane chains:     alk520 (12,490 AOs, Tables S5-S6)

Holding Naux/NAO, Nocc/NAO, and ZC32 bytes per screened element fixed at the anchor and
scaling screened pairs per AO linearly in log2(NAO) for compact 3D families (constant for
1D chains), this script evaluates single-GPU operational bounds on a 10-AO grid:

  SSD       ZC32 B <= 1,675 GB (85% of the 1,968 GB local NVMe SSD)
  solve     setup pair-group metric-solve loop GPU memory <= 92.1 GiB (97% of 94.97 GiB)
  assembly  setup L-block assembly GPU memory <= 92.1 GiB (97% of 94.97 GiB)
  K phase   pure-K build GPU memory (single ring buffer, lean buffers, full-width check) <= 92.1 GiB
  host      pinned host metric factor (4 * Naux^2 * 1.03 <= 150 GB)
  int32     32-bit AO indexing (NAO < 46,341)
"""
import math

GIB = 2 ** 30
SSD = 1675e9
GPU = 0.97 * 94.97 * GIB
HOST = 150e9

# Cartesian-to-spherical auxiliary basis ratio (def2-universal-jkfit) by family
CART = {"alk": 1.1621, "gly": 1.1843, "org168x": 1.1756, "pdb": 1.1789, "water": 1.1770}

# family: (nAO_per_unit, nAO, naux, nocc, pairs, ZC32_bytes, (nAO_below, pairs_below) or None)
CELLS = {
    "alk": (12490 / 520, 12490, 57756, 2081, 1659163, 138.691683040e9, None),
    "gly": (22034 / 310, 22034, 111093, 4655, 2798770, 364.30e9, None),
    "org168x": (1542, 12336, 60144, 2400, 4837212, 361.08e9, (7710, 2966705)),
    "pdb": (None, 12256, 60597, 2455, 6505246, 526.51e9, (8026, 4103655)),
    "water": (24, 24000, 113000, 5000, 10690946, 1392.04e9, (21600, 9501544)),
}


def estimate(family, n, split):
    _, n0, naux0, nocc0, pairs0, zc0, below = CELLS[family]
    slope = 0.0 if below is None else (pairs0 / n0 - below[1] / below[0]) / math.log2(n0 / below[0])
    pairs = (pairs0 / n0 + slope * math.log2(n / n0)) * n
    naux, nocc = naux0 / n0 * n, nocc0 / n0 * n
    raw_l = 1920 * pairs
    pitch = math.ceil(naux / 384) * 384
    one = 0.019 * pairs * 5 * 64 * 128
    chunks = math.ceil(nocc / 128)
    b_ell = one if one * chunks > 16 * GIB else one * chunks
    solve = (
        6e9
        + 8190 * 5 * pitch
        + min(4 * naux * naux, 8 * GIB)
        + 5.1e9
        + 102.7e3 * CART[family] * naux
        + 37.1 * n * n
        + 303 * pairs
    )
    assembly = 10e9 + 3 * raw_l + 24 * n * n + 1.7e9
    k_phase = (
        1.45 * raw_l
        + (640 * 384 + 7300) * n
        + b_ell
        + split * 4 * n * n
        + 16 * n * nocc
        + 32 * n * n
        + 1.6e9
    )
    return {
        "SSD": zc0 / (naux0 * pairs0) * naux * pairs,
        "solve": solve,
        "assembly": assembly,
        "setup_gpu": max(solve, assembly),
        "K phase": k_phase,
        "host": 4 * naux * naux * 1.03,
        "int32": n,
        "naux": naux,
        "pairs": pairs,
    }


LIMITS = {"SSD": SSD, "solve": GPU, "assembly": GPU, "K phase": GPU, "host": HOST, "int32": 46340}


def wall(family, split):
    n = CELLS[family][1]
    while True:
        e = estimate(family, n + 10, split)
        hit = [k for k, v in LIMITS.items() if e[k] > v]
        if hit:
            return n, hit, estimate(family, n, split)
        n += 10


def main():
    print("| family | G2 split | nAO max | units | wall | ZC32 (GB) | solve (GiB) | assembly (GiB) | setup GPU (GiB) | K GPU (GiB) | host (GB) |")
    print("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    for family, cell in CELLS.items():
        for split in (4,):
            n, hit, e = wall(family, split)
            units = f"{n / cell[0]:.0f}" if cell[0] else "-"
            print(
                f"| {family} | {split} | {n:,} | {units} | {', '.join(hit)} | "
                f"{e['SSD'] / 1e9:,.0f} | {e['solve'] / GIB:.1f} | {e['assembly'] / GIB:.1f} | "
                f"{e['setup_gpu'] / GIB:.1f} | {e['K phase'] / GIB:.1f} | {e['host'] / 1e9:.0f} |"
            )


if __name__ == "__main__":
    main()
