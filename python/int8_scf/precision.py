"""Authoritative BASE-256 storage and contraction precision grades."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PrecisionGrade:
    digits: int
    g1_cut: int
    output_digits: int
    g2_tlo: int
    master_bits: int = 64


_GRADES = {
    # Preserve the established production computation exactly.
    5: PrecisionGrade(digits=5, g1_cut=4, output_digits=5, g2_tlo=1),
    # Accuracy-first grades retain the first output-LSB diagonal in G1 and all
    # G2 diagonals.  Faster truncations require an FP64 accuracy-equivalence
    # gate; they are not part of the grade definition.
    6: PrecisionGrade(digits=6, g1_cut=6, output_digits=6, g2_tlo=0),
    7: PrecisionGrade(digits=7, g1_cut=7, output_digits=7, g2_tlo=0),
}


def precision_grade(digits: int) -> PrecisionGrade:
    try:
        return _GRADES[int(digits)]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("native precision grade must be 5, 6, or 7") from exc


__all__ = ["PrecisionGrade", "precision_grade"]
