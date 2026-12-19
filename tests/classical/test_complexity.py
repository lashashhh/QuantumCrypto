"""Known-answer tests for the L-notation helper."""

import math

import numpy as np
import pytest

from qcrypto.classical.complexity import GNFS_C, log10_l_notation


def test_gnfs_constant():
    assert pytest.approx(64 / 9) == GNFS_C**3
    assert pytest.approx(1.9229994, abs=1e-6) == GNFS_C


def test_alpha_one_is_exponential_in_bits():
    # L[1, c] = N^c  ->  log10 = c * bits * log10(2)
    bits = np.array([64.0, 512.0])
    assert np.allclose(log10_l_notation(bits, 1.0, 0.5), 0.5 * bits * math.log10(2))


def test_alpha_zero_is_polynomial_in_ln_n():
    # L[0, c] = (ln N)^c
    bits = 1024
    expected = 3 * math.log10(bits * math.log(2))
    assert log10_l_notation(bits, 0.0, 3.0) == pytest.approx(expected)


def test_gnfs_rsa2048_value():
    # Direct evaluation of exp(c (ln N)^{1/3} (ln ln N)^{2/3}) for N = 2^2048.
    ln_n = 2048 * math.log(2)
    direct = GNFS_C * ln_n ** (1 / 3) * math.log(ln_n) ** (2 / 3) / math.log(10)
    assert log10_l_notation(2048, 1 / 3, GNFS_C) == pytest.approx(direct)
    assert 34 < direct < 36  # about 10^35 (o(1) dropped)
