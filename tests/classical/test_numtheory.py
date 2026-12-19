import math
from fractions import Fraction

import pytest
import sympy
from hypothesis import assume, given
from hypothesis import strategies as st

from qcrypto.classical.numtheory import (
    continued_fraction,
    convergents,
    crt,
    egcd,
    iroot,
    is_kth_power,
    modinv,
    perfect_power,
)

ints = st.integers(-(2**600), 2**600)
big = st.integers(0, 2**2100)


# ---------------------------------------------------------------- egcd / modinv


def test_egcd_known():
    assert egcd(240, 46) == (2, -9, 47)  # 240·(−9) + 46·47 = 2
    assert egcd(0, 0) == (0, 1, 0)
    assert egcd(0, 5) == (5, 0, 1)
    assert egcd(-4, 6)[0] == 2


@given(a=ints, b=ints)
def test_egcd_bezout_identity(a, b):
    g, x, y = egcd(a, b)
    assert a * x + b * y == g
    assert g == math.gcd(a, b)


def test_modinv_known():
    assert modinv(3, 11) == 4
    assert modinv(65537, 3120) == pow(65537, -1, 3120)
    assert modinv(5, 1) == 0
    with pytest.raises(ValueError, match="no inverse"):
        modinv(6, 9)
    with pytest.raises(ValueError, match="at least 1"):
        modinv(3, 0)


@given(a=ints, m=st.integers(1, 2**600))
def test_modinv_correct(a, m):
    assume(math.gcd(a, m) == 1)
    x = modinv(a, m)
    assert 0 <= x < m
    assert (a * x) % m == 1 % m
    assert x == pow(a, -1, m)


# ---------------------------------------------------------------- CRT


def test_crt_known():
    # Sunzi: x ≡ 2 (3), x ≡ 3 (5), x ≡ 2 (7)  →  x = 23
    assert crt([2, 3, 2], [3, 5, 7]) == 23
    assert crt([5], [7]) == 5


def test_crt_validation():
    with pytest.raises(ValueError, match="coprime"):
        crt([1, 2], [4, 6])
    with pytest.raises(ValueError, match="same, non-zero"):
        crt([1], [3, 5])
    with pytest.raises(ValueError, match="same, non-zero"):
        crt([], [])
    with pytest.raises(ValueError, match="at least 1"):
        crt([0], [0])


@st.composite
def coprime_moduli(draw):
    moduli: list[int] = []
    for m in draw(st.lists(st.integers(2, 2**200), min_size=1, max_size=6)):
        if all(math.gcd(m, other) == 1 for other in moduli):
            moduli.append(m)
    return moduli


@given(moduli=coprime_moduli(), data=st.data())
def test_crt_reconstruction(moduli, data):
    big_m = math.prod(moduli)
    x = data.draw(st.integers(0, big_m - 1))
    residues = [x % m for m in moduli]
    assert crt(residues, moduli) == x
    # unreduced / negative residues give the same answer
    assert crt([r - 5 * m for r, m in zip(residues, moduli, strict=True)], moduli) == x


# ---------------------------------------------------------------- integer roots


def test_iroot_known():
    assert iroot(0, 3) == 0
    assert iroot(1, 5) == 1
    assert iroot(26, 3) == 2
    assert iroot(27, 3) == 3
    assert iroot(10**100, 2) == 10**50
    assert iroot(12345, 1) == 12345
    with pytest.raises(ValueError, match="degree"):
        iroot(8, 0)
    with pytest.raises(ValueError, match="non-negative"):
        iroot(-8, 3)


@given(n=big, k=st.integers(1, 40))
def test_iroot_is_floor_root(n, k):
    r = iroot(n, k)
    assert r**k <= n < (r + 1) ** k
    assert r == sympy.integer_nthroot(n, k)[0]


@given(b=st.integers(0, 2**700), k=st.integers(1, 12))
def test_iroot_exact_on_powers(b, k):
    assert iroot(b**k, k) == b
    assert is_kth_power(b**k, k)
    if b >= 2:
        assert not is_kth_power(b**k + 1, k) or k == 1


def test_perfect_power():
    assert perfect_power(2**10) == (2, 10)
    assert perfect_power(3**4 * 5**4) == (15, 4)
    assert perfect_power(36) == (6, 2)
    assert perfect_power(15) is None
    assert perfect_power(2**127 - 1) is None
    with pytest.raises(ValueError, match="at least 2"):
        perfect_power(1)


@given(b=st.integers(2, 2**200), k=st.integers(2, 10))
def test_perfect_power_finds_powers(b, k):
    base, exp = perfect_power(b**k)
    assert base**exp == b**k
    assert exp >= k


# ---------------------------------------------------------------- continued fractions


def test_continued_fraction_known():
    assert continued_fraction(415, 93) == [4, 2, 6, 7]
    assert continued_fraction(-7, 3) == [-3, 1, 2]  # −7/3 = −3 + 1/(1 + 1/2)
    assert continued_fraction(5, -1) == [-5]
    assert convergents([4, 2, 6, 7]) == [(4, 1), (9, 2), (58, 13), (415, 93)]
    assert convergents([]) == []
    with pytest.raises(ValueError, match="non-zero"):
        continued_fraction(1, 0)


def _evaluate(cf):
    value = Fraction(cf[-1])
    for a in reversed(cf[:-1]):
        value = a + 1 / value
    return value


@given(p=ints, q=st.integers(1, 2**600))
def test_continued_fraction_roundtrip(p, q):
    cf = continued_fraction(p, q)
    assert _evaluate(cf) == Fraction(p, q)
    assert all(a >= 1 for a in cf[1:])
    h, k = convergents(cf)[-1]
    assert Fraction(h, k) == Fraction(p, q)


@given(p=st.integers(1, 2**300), q=st.integers(1, 2**300))
def test_convergent_properties(p, q):
    conv = convergents(continued_fraction(p, q))
    for i in range(1, len(conv)):
        (h0, k0), (h1, k1) = conv[i - 1], conv[i]
        # determinant identity ⇒ every convergent is in lowest terms
        assert h1 * k0 - h0 * k1 == (-1) ** (i - 1)
        # |x − h/k| < 1/k² (approximation quality used by Legendre's theorem)
        assert abs(Fraction(p, q) - Fraction(h0, k0)) < Fraction(1, k0 * k0)


def test_legendre_criterion_example():
    # Any fraction within 1/(2k²) of x is a convergent of x (Legendre).
    x = Fraction(314159265, 100000000)
    conv = {Fraction(h, k) for h, k in convergents(continued_fraction(x.numerator, x.denominator))}
    assert Fraction(355, 113) in conv
    assert abs(x - Fraction(355, 113)) < Fraction(1, 2 * 113**2)
