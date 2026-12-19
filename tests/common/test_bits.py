import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from qcrypto.common.bits import (
    as_bit_array,
    bit_error_rate,
    bits_to_int,
    block_parities,
    hamming_distance,
    hamming_weight,
    int_to_bits,
    parity,
    random_bits,
)
from qcrypto.common.rng import make_rng

bit_lists = st.lists(st.integers(0, 1), max_size=300)


def test_as_bit_array_validates():
    assert as_bit_array([True, False]).dtype == np.uint8
    with pytest.raises(ValueError, match="only 0 and 1"):
        as_bit_array([0, 2])
    with pytest.raises(ValueError, match="one-dimensional"):
        as_bit_array([[0, 1]])


# ---------------------------------------------------------------- known answers


def test_int_to_bits_known():
    assert int_to_bits(5, 4).tolist() == [0, 1, 0, 1]
    assert int_to_bits(5, 4, msb_first=False).tolist() == [1, 0, 1, 0]
    assert int_to_bits(0, 3).tolist() == [0, 0, 0]
    assert int_to_bits(0, 0).size == 0
    assert int_to_bits(2**70, 71)[0] == 1


def test_bits_to_int_known():
    assert bits_to_int([1, 1, 0, 1]) == 13
    assert bits_to_int([1, 1, 0, 1], msb_first=False) == 11
    assert bits_to_int([]) == 0


def test_int_to_bits_overflow():
    with pytest.raises(ValueError, match="does not fit"):
        int_to_bits(16, 4)
    with pytest.raises(ValueError, match="does not fit"):
        int_to_bits(-1, 4)


def test_parity_and_weight_known():
    assert parity([1, 0, 1, 1]) == 1
    assert parity([]) == 0
    assert hamming_weight([1, 0, 1, 1]) == 3


def test_block_parities_known():
    bits = [1, 1, 0, 1, 0, 0, 1]  # blocks: 110 | 100 | 1 (short)
    assert block_parities(bits, 3).tolist() == [0, 1, 1]
    assert block_parities([], 3).size == 0
    with pytest.raises(ValueError, match="at least 1"):
        block_parities(bits, 0)


def test_hamming_and_ber_known():
    a, b = [0, 1, 1, 0], [1, 1, 0, 0]
    assert hamming_distance(a, b) == 2
    assert bit_error_rate(a, b) == 0.5
    with pytest.raises(ValueError, match="length mismatch"):
        hamming_distance([0], [0, 1])
    with pytest.raises(ValueError, match="empty"):
        bit_error_rate([], [])


# ---------------------------------------------------------------- properties


@given(x=st.integers(0, 2**3000), extra=st.integers(0, 20), msb=st.booleans())
def test_int_bits_roundtrip(x, extra, msb):
    width = x.bit_length() + extra
    bits = int_to_bits(x, width, msb_first=msb)
    assert bits.size == width
    assert bits_to_int(bits, msb_first=msb) == x


@given(bits=bit_lists)
def test_bits_int_roundtrip(bits):
    assert int_to_bits(bits_to_int(bits), len(bits)).tolist() == bits


@given(data=st.data(), n=st.integers(0, 300))
def test_parity_is_linear(data, n):
    a = np.array(data.draw(st.lists(st.integers(0, 1), min_size=n, max_size=n)), dtype=np.uint8)
    b = np.array(data.draw(st.lists(st.integers(0, 1), min_size=n, max_size=n)), dtype=np.uint8)
    assert parity(a ^ b) == parity(a) ^ parity(b)
    assert hamming_distance(a, b) == hamming_weight(a ^ b)


@given(bits=bit_lists, k=st.integers(1, 50))
def test_block_parities_consistent(bits, k):
    expected = [parity(bits[i : i + k]) for i in range(0, len(bits), k)]
    assert block_parities(bits, k).tolist() == expected
    # XOR of all block parities is the parity of the whole string
    assert parity(block_parities(bits, k)) == parity(bits)


@given(data=st.data(), n=st.integers(1, 100))
def test_hamming_triangle_inequality(data, n):
    def draw():
        return data.draw(st.lists(st.integers(0, 1), min_size=n, max_size=n))

    a, b, c = draw(), draw(), draw()
    assert hamming_distance(a, c) <= hamming_distance(a, b) + hamming_distance(b, c)


# ---------------------------------------------------------------- random bits


def test_random_bits_reproducible():
    assert np.array_equal(random_bits(make_rng(1), 100), random_bits(make_rng(1), 100))


@pytest.mark.parametrize("p", [0.0, 0.1, 0.5, 0.9, 1.0])
def test_random_bits_bias(rng, p):
    n = 200_000
    frac = random_bits(rng, n, p).mean()
    # 6 standard deviations; exact for p in {0, 1}
    assert abs(frac - p) <= 6 * np.sqrt(p * (1 - p) / n)


def test_random_bits_validation(rng):
    with pytest.raises(ValueError, match="non-negative"):
        random_bits(rng, -1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        random_bits(rng, 5, 1.5)
