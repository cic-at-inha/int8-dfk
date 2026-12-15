"""Canonical BASE-256 balanced signed-byte representation.

Plane zero is the most-significant byte.  This module deliberately exposes the
integer contract separately from array backends so tests can exercise exact
boundary behaviour without a GPU.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

RADIX = 256
DIGIT_MIN = -128
DIGIT_MAX = 127
MAX_DIGITS = 7


def sum_weights(k: int) -> int:
    if k < 1:
        raise ValueError("k must be positive")
    return (RADIX ** k - 1) // (RADIX - 1)


def q_limit(k: int) -> int:
    return DIGIT_MAX * sum_weights(k)


def exact_base256_quotient(numerator: int) -> int:
    """Return an exact ``numerator / 256`` without signed-shift ambiguity.

    Balanced extraction guarantees that ``numerator`` is divisible by 256.
    Shift the non-negative magnitude so Python and CUDA implementations share
    explicit truncation-toward-zero semantics for negative inputs.
    """
    numerator = int(numerator)
    if numerator >= 0:
        return numerator >> 8
    return -((-numerator) >> 8)


def unit_scale(magnitude: float, k: int) -> float:
    if not math.isfinite(magnitude) or magnitude < 0:
        raise ValueError("magnitude must be finite and non-negative")
    if not 1 <= k <= MAX_DIGITS:
        raise ValueError(f"k must be in [1, {MAX_DIGITS}]")
    protected = max(magnitude, 1e-300)
    limit = q_limit(k)
    unit = protected / float(limit)

    # Q_7 is an exact int64 but not an exactly representable binary64 value.
    # With the naively rounded denominator, evaluating protected/unit can land
    # a few integer codes above Q_7 at the row maximum.  Never repair that by
    # clipping q: choose the smallest representable scale whose own encoder
    # postcondition is safe.  k<=6 returns from the first iteration and keeps
    # the established scale/byte contract unchanged.
    for _ in range(16):
        if round_nearest_even(protected / unit) <= limit:
            return unit
        unit = math.nextafter(unit, math.inf)
    raise AssertionError("unable to construct an overflow-safe BASE-256 scale")


def msb_scale(magnitude: float, k: int) -> float:
    """Stored scale s0; decode is s0 * sum(d[t] * 256**-t)."""
    return math.ldexp(unit_scale(magnitude, k), 8 * (k - 1))


def round_nearest_even(value: float) -> int:
    if not math.isfinite(value):
        raise ValueError("quantized value must be finite")
    # Python's round is IEEE ties-to-even and returns an unbounded integer.
    return int(round(value))


def encode_integer(q: int, k: int) -> np.ndarray:
    """Encode an in-range signed integer as canonical MSB-first int8 bytes."""
    limit = q_limit(k)
    if abs(q) > limit:
        raise OverflowError(f"BASE-256 signed-byte overflow: |{q}| > {limit}")
    digits = np.empty(k, dtype=np.int8)
    work = int(q)
    for out in range(k - 1, -1, -1):
        low = work & 0xFF
        digit = low - RADIX if low >= 128 else low
        digits[out] = digit
        work = exact_base256_quotient(work - digit)
    if work != 0 or int(digits[0]) == DIGIT_MIN:
        raise AssertionError("non-canonical BASE-256 signed-byte encoding")
    return digits


def decode_integer(digits: Iterable[int]) -> int:
    result = 0
    for digit in digits:
        value = int(digit)
        if not DIGIT_MIN <= value <= DIGIT_MAX:
            raise ValueError("digit outside int8 range")
        result = result * RADIX + value
    return result


def encode_scalar(value: float, magnitude: float, k: int) -> tuple[np.ndarray, float]:
    """Quantize one value, rejecting boundary overshoot rather than clipping."""
    if not math.isfinite(value):
        raise ValueError("value must be finite")
    u = unit_scale(magnitude, k)
    q = round_nearest_even(value / u)
    return encode_integer(q, k), math.ldexp(u, 8 * (k - 1))


def decode_scalar(digits: Iterable[int], scale0: float) -> float:
    if not math.isfinite(scale0):
        raise ValueError("scale must be finite")
    return decode_msb_split(digits) * scale0


def _checked_digits(digits: Iterable[int]) -> tuple[int, ...]:
    values = tuple(int(digit) for digit in digits)
    if not 1 <= len(values) <= MAX_DIGITS or any(
            not DIGIT_MIN <= digit <= DIGIT_MAX for digit in values):
        raise ValueError(
            f"one to {MAX_DIGITS} BASE-256 signed-byte digits required")
    return values


def decode_msb_split(digits: Iterable[int]) -> float:
    """Decode normalized MSB-first digits with exact integer subwords.

    Up to four leading bytes form one exact int32 prefix.  For k=5..7 the
    remaining one to three bytes form a second exact int32 word, so no 55-bit
    k=7 integer is ever rounded by a direct int-to-double conversion.
    """
    values = _checked_digits(digits)
    prefix_count = min(4, len(values))
    prefix = 0
    for digit in values[:prefix_count]:
        prefix = prefix * RADIX + digit
    if prefix_count == len(values):
        return math.ldexp(float(prefix), -8 * (prefix_count - 1))

    tail = 0
    for digit in values[prefix_count:]:
        tail = tail * RADIX + digit
    return (math.ldexp(float(prefix), -8 * (prefix_count - 1)) +
            math.ldexp(float(tail), -8 * (len(values) - 1)))


def decode_five_msb(digits: Iterable[int]) -> float:
    """Decode five MSB-first digits with the exact four-byte prefix split."""
    values = _checked_digits(digits)
    if len(values) != 5:
        raise ValueError("five BASE-256 digits required")
    return decode_msb_split(values)


def decode_reverse_integer(digits: Iterable[int]) -> float:
    """Reconstruct an LSB-first balanced integer without a 55-bit cast."""
    values = _checked_digits(digits)
    high_count = min(4, len(values))
    low_count = len(values) - high_count
    high = 0
    for index in range(len(values) - 1, low_count - 1, -1):
        high = high * RADIX + values[index]
    low = 0
    for index in range(low_count - 1, -1, -1):
        low = low * RADIX + values[index]
    return math.ldexp(float(high), 8 * low_count) + float(low)


def decode_five_reverse_integer(digits: Iterable[int]) -> float:
    """Reconstruct reverse-plane (d4...d0) five-digit integer storage."""
    values = _checked_digits(digits)
    if len(values) != 5:
        raise ValueError("five BASE-256 digits required")
    return decode_reverse_integer(values)


def int32_horner_prefix_bound(planes: int = 4) -> int:
    """Max abs MSB-first prefix when the canonical top digit excludes -128."""
    if planes < 1:
        raise ValueError("planes must be positive")
    positive = DIGIT_MAX * sum_weights(planes)
    # The canonical top byte excludes -128, but following bytes may be -128.
    # This asymmetric negative endpoint is the actual absolute maximum.
    negative = DIGIT_MAX * (RADIX ** (planes - 1)) + \
        (-DIGIT_MIN) * sum_weights(planes - 1)
    return max(positive, negative)


def assert_int32_horner_prefix(planes: int = 4) -> None:
    if int32_horner_prefix_bound(planes) > np.iinfo(np.int32).max:
        raise AssertionError("BASE-256 Horner prefix does not fit int32")
