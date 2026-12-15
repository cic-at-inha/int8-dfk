#!/usr/bin/env python3
"""Hardware-bound single-GPU size-limit projection model for SM120 (RTX PRO 6000 Blackwell).

Inputs are the largest measured disk-backed ZC32 systems for each molecular family:
nAO, naux, nocc, screened pair count, and stored ZC32 bytes. Per family, the model holds
naux/nAO, nocc/nAO, and ZC32 bytes per screened element fixed, scales screened pairs per AO
linearly in log2(nAO) for compact 3D families (constant for 1D chains), and raises nAO until
one of the operational hardware bounds is reached:

  SSD       ZC32 B <= 1,675 GB (85% of the 1,968 GB local NVMe SSD)
  assembly  10 GB pair-group buffer + 3 raw L blocks + 24 nAO^2 + 1.7 GB <= 0.97 x 94.97 GiB
  K phase   K-phase device memory estimate with lean workspace           <= 0.97 x 94.97 GiB
  host      pinned metric factor 4 naux^2 x 1.03 <= 150 GB
  int32     nAO < 46,341
"""
import math

GIB = 2 ** 30
SSD = 1675e9
GPU = 0.97 * 94.97 * GIB
HOST = 150e9
# family: (nAO per unit, nAO, naux, nocc, pairs, ZC32 bytes) of the largest anchor, (nAO, pairs) of the anchor below it
CELLS = {
    'alk': (22330 / 930, 22330, 103266, 3721, 2973623, 385.6e9, None),
    'gly': (22034 / 310, 22034, 111093, 4655, 2798770, 364.3e9, None),
    'org168x': (1542, 12336, 60144, 2400, 4837212, 361.1e9, (7710, 2966705)),
    'pdb': (None, 12256, 60597, 2455, 6505246, 526.5e9, (8026, 4103655)),
    'water': (24, 24000, 113000, 5000, 10690946, 1392.0e9, (21600, 9501544)),
}


def estimate(family, n, split):
    _, n0, naux0, nocc0, pairs0, zc0, below = CELLS[family]
    slope = 0.0 if below is None else (pairs0 / n0 - below[1] / below[0]) / math.log2(n0 / below[0])
    pairs = (pairs0 / n0 + slope * math.log2(n / n0)) * n
    naux, nocc = naux0 / n0 * n, nocc0 / n0 * n
    raw_l = 1920 * pairs
    return {
        'SSD': zc0 / (naux0 * pairs0) * naux * pairs,
        'assembly': 10e9 + 3 * raw_l + 24 * n * n + 1.7e9,
        'K phase': 1.45 * raw_l + 116 * n * n + 1.04e6 * n + 1.25e9 - (16 - split) * 4 * n * n
                   - 8 * (4 * n * n - 2 * n * nocc) + 8 * n * n,
        'host': 4 * naux * naux * 1.03,
        'int32': n,
        'naux': naux, 'pairs': pairs,
        'sweep_h': naux * naux * pairs / (113000 ** 2 * 10690946) * 9.8,
    }


LIMITS = {'SSD': SSD, 'assembly': GPU, 'K phase': GPU, 'host': HOST, 'int32': 46340}


def wall(family, split):
    n = CELLS[family][1]
    while True:
        e = estimate(family, n + 10, split)
        hit = [k for k, v in LIMITS.items() if e[k] > v]
        if hit:
            return n, hit, estimate(family, n, split)
        n += 10


def main():
    print('| family | G2 split | nAO max | units | wall | ZC32 (GB) | assembly (GiB) | K phase (GiB) | host (GB) | one sweep (h) |')
    print('|---|---:|---:|---:|---|---:|---:|---:|---:|---:|')
    for family, cell in CELLS.items():
        for split in (8, 4):
            n, hit, e = wall(family, split)
            units = f'{n / cell[0]:.0f}' if cell[0] else '-'
            print(f"| {family} | {split} | {n:,} | {units} | {', '.join(hit)} | {e['SSD'] / 1e9:,.0f} | {e['assembly'] / GIB:.1f} | "
                  f"{e['K phase'] / GIB:.1f} | {e['host'] / 1e9:.0f} | {e['sweep_h']:.1f} |")


if __name__ == '__main__':
    main()
