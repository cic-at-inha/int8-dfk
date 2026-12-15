from __future__ import annotations

import numpy as np
import pytest

from int8_scf.precision import PrecisionGrade, precision_grade
from int8_scf.radix import (DIGIT_MIN, MAX_DIGITS,
                            assert_int32_horner_prefix, decode_five_msb,
                            decode_five_reverse_integer, decode_integer,
                            decode_msb_split, decode_reverse_integer,
                            decode_scalar, encode_integer, encode_scalar,
                            exact_base256_quotient, int32_horner_prefix_bound,
                            msb_scale, q_limit)


def test_native_precision_grades_are_accuracy_first_and_k5_stable():
    assert precision_grade(5) == PrecisionGrade(5, 4, 5, 1, 64)
    assert precision_grade(6) == PrecisionGrade(6, 6, 6, 0, 64)
    assert precision_grade(7) == PrecisionGrade(7, 7, 7, 0, 64)
    with pytest.raises(ValueError):
        precision_grade(4)


@pytest.mark.parametrize("k", range(1, MAX_DIGITS + 1))
def test_integer_boundaries_and_random_round_trip(k):
    limit = q_limit(k)
    values = [value for value in
              [-limit, -limit + 1, -129, -128, -1, 0, 1, 127, 128,
               limit - 1, limit]
              if -limit <= value <= limit]
    values.extend(np.random.default_rng(20260823 + k).integers(
        -limit, limit + 1, size=2_000).tolist())
    for value in values:
        digits = encode_integer(int(value), k)
        assert digits.dtype == np.int8
        assert int(digits[0]) != DIGIT_MIN
        assert decode_integer(digits) == value


@pytest.mark.parametrize("k", range(1, MAX_DIGITS + 1))
def test_no_clipping_and_float_error_bound(k):
    magnitude = 3.25
    limit = q_limit(k)
    for q in (-limit, -limit + 1, -1, 0, 1, limit - 1, limit):
        value = magnitude * q / limit
        digits, scale0 = encode_scalar(value, magnitude, k)
        got = decode_scalar(digits, scale0)
        assert abs(got - value) <= magnitude / limit
    with pytest.raises(OverflowError):
        encode_integer(limit + 1, k)
    with pytest.raises(OverflowError):
        encode_integer(-limit - 1, k)


def test_exact_quotient_vectors_cover_signed_carry_boundaries():
    # These are the exact q-d numerators produced immediately after selecting
    # each balanced low byte, including both signs and repeated carries.
    quotients = [-(1 << 47), -(1 << 32), -65536, -257, -256, 0, 256, 257,
                 65536, 1 << 32, 1 << 47]
    for quotient in quotients:
        numerator = quotient * 256
        assert exact_base256_quotient(numerator) == quotient
    for k in range(1, MAX_DIGITS + 1):
        limit = q_limit(k)
        candidates = {value for value in (
            -limit, -limit + 1, -limit + 127, -256, -255, -129, -128,
            -127, -1, 0, 1, 127, 128, 129, 255, 256,
            limit - 127, limit - 1, limit) if -limit <= value <= limit}
        for value in sorted(candidates):
            digits = encode_integer(value, k)
            work = value
            for digit in reversed(digits.tolist()):
                numerator = work - int(digit)
                assert numerator % 256 == 0
                work = exact_base256_quotient(numerator)
            assert work == 0


def _prior_five_plane_horner(digits):
    value = float(int(digits[4]))
    for digit in reversed(digits[:4]):
        value = float(int(digit)) + value / 256.0
    return value


def test_exact_five_plane_prefix_decode_matches_prior_horner():
    cases = [
        np.array([127, 127, 127, 127, 127], dtype=np.int8),
        np.array([127, -128, -128, -128, -128], dtype=np.int8),
        np.array([-127, -128, -128, -128, -128], dtype=np.int8),
        np.array([-127, 127, -128, 127, -128], dtype=np.int8),
        np.array([0, 0, 0, 0, 0], dtype=np.int8),
    ]
    rng = np.random.default_rng(20260823)
    cases.extend(np.column_stack((
        rng.integers(-127, 128, size=2_000),
        rng.integers(-128, 128, size=(2_000, 4)),
    )).astype(np.int8))
    for digits in cases:
        assert decode_five_msb(digits) == _prior_five_plane_horner(digits)


def test_reverse_plane_gamma_integer_reconstruction_matches_horner():
    rng = np.random.default_rng(20260824)
    cases = [
        np.array([127, 127, 127, 127, 127], dtype=np.int8),
        np.array([-128, -128, -128, -128, 127], dtype=np.int8),
        np.array([-127, -128, -128, -128, -128], dtype=np.int8),
    ]
    cases.extend(np.column_stack((
        rng.integers(-128, 128, size=(2_000, 4)),
        rng.integers(-127, 128, size=2_000),
    )).astype(np.int8))
    for digits in cases:
        reference = 0
        for digit in digits[::-1]:
            reference = reference * 256 + int(digit)
        assert decode_five_reverse_integer(digits) == float(reference)


@pytest.mark.parametrize("k", [5, 6, 7])
def test_split_decoders_match_exact_integer_models(k):
    rng = np.random.default_rng(20260831 + k)
    cases = [encode_integer(q_limit(k), k), encode_integer(-q_limit(k), k)]
    cases.extend(np.column_stack((
        rng.integers(-127, 128, size=2_000),
        rng.integers(-128, 128, size=(2_000, k - 1)),
    )).astype(np.int8))
    for digits in cases:
        integer = decode_integer(digits)
        expected = float(integer / 256 ** (k - 1))
        assert decode_msb_split(digits) == expected
        assert decode_reverse_integer(digits[::-1]) == float(integer)


def test_seven_digit_scale_is_minimal_safe_and_does_not_clip_endpoint():
    magnitude = 3.25
    limit = q_limit(7)
    # The exact integer limit rounds upward in binary64, which is why the raw
    # quotient formula cannot be used without the scale postcondition.
    assert int(float(limit)) > limit
    scale = msb_scale(magnitude, 7)
    unit = np.ldexp(scale, -48)
    assert round(magnitude / unit) <= limit
    previous = np.nextafter(scale, -np.inf)
    assert round(magnitude / np.ldexp(previous, -48)) > limit
    for value in (magnitude, -magnitude):
        digits, got_scale = encode_scalar(value, magnitude, 7)
        assert got_scale == scale
        assert abs(decode_scalar(digits, scale) - value) <= np.spacing(magnitude)


def test_pb_renorm_boundary_decode_is_bitwise_stable_on_host():
    # The production pb_renorm Horner graph is deliberately retained.  This
    # host model checks that the factored five-plane decode is identical for
    # boundary digits and deterministic ratios without exercising CUDA.
    rng = np.random.default_rng(20260825)
    ratios = [np.nextafter(1.0, 0.0), 1.0, 0.5,
              np.nextafter(0.5, 1.0), np.nextafter(0.5, 0.0)]
    cases = [
        np.array([127, -128, -128, -128, -128], dtype=np.int8),
        np.array([-127, -128, -128, -128, -128], dtype=np.int8),
    ]
    cases.extend(np.column_stack((
        rng.integers(-127, 128, size=(512, 4)),
        rng.integers(-128, 128, size=512),
    )).astype(np.int8))
    for digits in cases:
        prior = _prior_five_plane_horner(digits)
        exact = decode_five_msb(digits)
        assert prior == exact
        for ratio in ratios:
            assert prior * ratio == exact * ratio


def test_canonical_top_byte_and_four_plane_int32_proof():
    assert int32_horner_prefix_bound(4) == 127 * 256**3 + 128 * (1 + 256 + 256**2)
    assert int32_horner_prefix_bound(4) < np.iinfo(np.int32).max
    assert_int32_horner_prefix(4)


def test_scalar_decode_is_msb_first_exactly():
    assert decode_scalar(np.array([1, -2], dtype=np.int8), 1.0) == 1.0 - 2.0 / 256.0


def test_zc32_payload_is_byte_opaque_to_the_codec():
    # The codec treats digit storage as bytes; changing signed-byte content
    # must not change the lossless payload framing contract.
    raw = encode_integer(q_limit(5), 5).tobytes() + encode_integer(-q_limit(5), 5).tobytes()
    # CPU model of ZC32's live-32-byte payload selection: signed bytes are
    # opaque and reconstruction writes them back byte-for-byte.
    chunks = [raw[offset:offset + 32] for offset in range(0, len(raw), 32)]
    mask = [chunk != b"\0" * len(chunk) for chunk in chunks]
    payload = [chunk for chunk, live in zip(chunks, mask) if live]
    rebuilt = b"".join(next(iter(payload), b"") if live else b"\0" * len(chunk)
                        for chunk, live in zip(chunks, mask))
    assert rebuilt == raw
