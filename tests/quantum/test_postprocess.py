"""Tests for Shor's classical post-processing (continued fractions, order → factor)."""

import math

import pytest
from sympy.ntheory import n_order

from qcrypto.quantum.postprocess import (
    candidate_orders,
    factor_from_order,
    find_order,
    multiplicative_order,
)

# Odd composites that are not prime powers (where the reduction applies).
ODD_SEMIPRIME_LIKE = [15, 21, 33, 35, 39, 51, 55, 57, 65, 77, 85, 91, 105, 143, 187, 221]


def _units(n_mod: int) -> list[int]:
    return [a for a in range(2, n_mod) if math.gcd(a, n_mod) == 1]


# --- known answers ----------------------------------------------------------------


def test_candidate_orders_known_values():
    assert candidate_orders(64, 8, 15) == [1, 4]  # 64/256 = 1/4 -> convergents 0/1, 1/4
    assert candidate_orders(0, 8, 15) == [1]
    assert candidate_orders(128, 8, 15) == [1, 2]
    # 171/1024 ≈ 1/6: convergents 0/1, 1/5, 1/6, then denominators >= 21 are cut
    assert candidate_orders(171, 10, 21) == [1, 5, 6]


def test_find_order_known_values():
    assert find_order(7, 15, 64, 8) == 4
    assert find_order(7, 15, 192, 8) == 4
    assert find_order(7, 15, 128, 8) is None  # s/r = 2/4 = 1/2: only the divisor 2
    assert find_order(7, 15, 128, 8, max_multiple=2) == 4  # 2·2 recovers r
    assert find_order(7, 15, 0, 8) is None
    assert find_order(2, 21, 171, 10) == 6


@pytest.mark.parametrize("n_mod", [15, 21, 35, 143])
def test_multiplicative_order_matches_sympy(n_mod: int):
    for a in _units(n_mod):
        assert multiplicative_order(a, n_mod) == n_order(a, n_mod)


def test_factor_from_order_known_values():
    assert factor_from_order(7, 15, 4) == 3  # 7^2 = 49 ≡ 4; gcd(3, 15) = 3
    assert factor_from_order(2, 21, 6) == 7  # 2^3 = 8; gcd(7, 21) = 7
    assert factor_from_order(4, 33, 5) is None  # odd order
    assert factor_from_order(24, 35, 6) is None  # 24^3 ≡ 34 ≡ −1 mod 35
    # 4 has order 2 mod 15 and 4 ≡ 4 (not −1), so the multiple r = 4 gives 4^2 ≡ 1: trivial
    assert factor_from_order(4, 15, 4) is None


# --- properties -------------------------------------------------------------------


@pytest.mark.parametrize("n_mod", ODD_SEMIPRIME_LIKE)
def test_good_measurements_always_give_the_order(n_mod: int):
    """Legendre: with 2^t >= N², y = round(2^t·s/r) and gcd(s, r) = 1 always yields r."""
    t = 2 * n_mod.bit_length()
    assert 2**t >= n_mod**2
    for a in _units(n_mod):
        r = multiplicative_order(a, n_mod)
        for s in range(r):
            if math.gcd(s, r) != 1:
                continue
            for y in {math.floor(2**t * s / r), math.ceil(2**t * s / r) % 2**t}:
                assert find_order(a, n_mod, y, t) == r, (a, s, y)


@pytest.mark.parametrize("n_mod", ODD_SEMIPRIME_LIKE)
def test_found_order_is_always_a_multiple_of_true_order(n_mod: int):
    """Soundness: whatever y is, a returned q satisfies a^q ≡ 1, so r | q."""
    t = 2 * n_mod.bit_length()
    for a in _units(n_mod)[:4]:
        r = multiplicative_order(a, n_mod)
        for y in range(0, 2**t, max(1, 2**t // 512)):
            q = find_order(a, n_mod, y, t, max_multiple=3)
            assert q is None or q % r == 0


@pytest.mark.parametrize("n_mod", ODD_SEMIPRIME_LIKE)
def test_at_least_half_of_units_are_useful(n_mod: int):
    """Shor / N&C Ch. 5: P(r even and a^{r/2} ≢ −1) >= 1/2 for odd non-prime-power N."""
    units = [a for a in range(1, n_mod) if math.gcd(a, n_mod) == 1]
    useful = sum(
        factor_from_order(a, n_mod, multiplicative_order(a, n_mod)) is not None for a in units
    )
    assert useful / len(units) >= 0.5


@pytest.mark.parametrize("n_mod", ODD_SEMIPRIME_LIKE)
def test_factor_divides_n(n_mod: int):
    for a in _units(n_mod):
        f = factor_from_order(a, n_mod, multiplicative_order(a, n_mod))
        assert f is None or (1 < f < n_mod and n_mod % f == 0)


# --- validation -------------------------------------------------------------------


def test_validation():
    with pytest.raises(ValueError, match="num_bits"):
        candidate_orders(0, 0, 15)
    with pytest.raises(ValueError, match="0 <= y"):
        candidate_orders(256, 8, 15)
    with pytest.raises(ValueError, match="max_multiple"):
        find_order(7, 15, 64, 8, max_multiple=0)
    with pytest.raises(ValueError, match="not a unit"):
        find_order(5, 15, 64, 8)
    with pytest.raises(ValueError, match="a\\^r is not 1"):
        factor_from_order(7, 15, 3)
    with pytest.raises(ValueError, match="not a unit"):
        multiplicative_order(3, 15)
