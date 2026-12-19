"""Bit-array helpers.

Keys, bases and measurement outcomes in the QKD simulation are 1-D NumPy arrays
of ``uint8`` holding only 0 and 1 (type alias :data:`BitArray`). Arithmetic on
bits is arithmetic in GF(2): addition is XOR, and the parity of a block is the
sum of its bits mod 2. Parities are what Cascade discloses during error
correction (Brassard & Salvail, EUROCRYPT '93, LNCS 765, 410–423), and the bit
error rate between
Alice's and Bob's keys is the QBER.

Integer ↔ bit conversions support both orders: most-significant bit first (the
usual written form) and least-significant bit first (Qiskit's convention, where
qubit 0 is the least significant bit of a register).

References
----------
R. W. Hamming, "Error detecting and error correcting codes", Bell Syst. Tech. J.
29 (1950), 147–160 (Hamming distance).
G. Brassard & L. Salvail, "Secret-key reconciliation by public discussion",
EUROCRYPT '93, LNCS 765 (1994), 410–423 (Cascade; block parities).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "BitArray",
    "as_bit_array",
    "bit_error_rate",
    "bits_to_int",
    "block_parities",
    "hamming_distance",
    "hamming_weight",
    "int_to_bits",
    "parity",
    "random_bits",
]

BitArray = NDArray[np.uint8]


def as_bit_array(bits: ArrayLike) -> BitArray:
    """Validate ``bits`` and return it as a 1-D ``uint8`` array of 0s and 1s.

    Parameters
    ----------
    bits
        Any 1-D array-like of 0/1 values (ints or bools).

    Returns
    -------
    BitArray
        A view when no conversion is needed, otherwise a copy.
    """
    arr = np.asarray(bits)
    if arr.ndim != 1:
        raise ValueError(f"bit arrays must be one-dimensional, got shape {arr.shape}")
    if arr.size and not np.all((arr == 0) | (arr == 1)):
        raise ValueError("bit arrays may contain only 0 and 1")
    return arr.astype(np.uint8, copy=False)


def random_bits(rng: np.random.Generator, n: int, p_one: float = 0.5) -> BitArray:
    """Draw ``n`` independent Bernoulli(``p_one``) bits.

    With ``p_one = 0.5`` these are uniform key bits; other values model a biased
    basis choice (e.g. the efficient BB84 variant of Lo, Chau & Ardehali,
    J. Cryptology 18 (2005), 133–165).

    Parameters
    ----------
    rng
        Source of randomness.
    n
        Number of bits, ``n >= 0``.
    p_one
        Probability that each bit is 1, in ``[0, 1]``.

    Returns
    -------
    BitArray
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if not 0.0 <= p_one <= 1.0:
        raise ValueError("p_one must lie in [0, 1]")
    return (rng.random(n) < p_one).astype(np.uint8)


def parity(bits: ArrayLike) -> int:
    """Return the parity (sum mod 2, i.e. XOR of all bits) of ``bits``.

    Parity is linear over GF(2): ``parity(a ^ b) == parity(a) ^ parity(b)``.
    The empty array has parity 0.
    """
    b = as_bit_array(bits)
    return int(np.count_nonzero(b) & 1)


def block_parities(bits: ArrayLike, block_size: int) -> BitArray:
    """Return the parity of each consecutive block of ``block_size`` bits.

    Blocks are ``bits[0:k], bits[k:2k], …``; the last block may be shorter.
    This is the primitive of Cascade's first step, where Alice and Bob compare
    the parities of corresponding blocks.

    Parameters
    ----------
    bits
        Bit array of length ``n``.
    block_size
        Block length ``k >= 1``.

    Returns
    -------
    BitArray
        ``ceil(n / k)`` parities.
    """
    if block_size < 1:
        raise ValueError("block_size must be at least 1")
    b = as_bit_array(bits)
    if b.size == 0:
        return np.zeros(0, dtype=np.uint8)
    starts = np.arange(0, b.size, block_size)
    # Sum each block in a wide integer type, then reduce mod 2.
    return (np.add.reduceat(b.astype(np.int64), starts) & 1).astype(np.uint8)


def hamming_weight(bits: ArrayLike) -> int:
    """Return the number of ones in ``bits``."""
    return int(np.count_nonzero(as_bit_array(bits)))


def hamming_distance(a: ArrayLike, b: ArrayLike) -> int:
    """Return the number of positions where ``a`` and ``b`` differ.

    Equals ``hamming_weight(a XOR b)``. It is a metric on bit strings of equal
    length (non-negative, symmetric, triangle inequality).
    """
    x, y = as_bit_array(a), as_bit_array(b)
    if x.shape != y.shape:
        raise ValueError(f"length mismatch: {x.size} vs {y.size}")
    return int(np.count_nonzero(x != y))


def bit_error_rate(a: ArrayLike, b: ArrayLike) -> float:
    """Return the fraction of positions where ``a`` and ``b`` differ.

    Applied to Alice's and Bob's sifted keys this is the quantum bit error rate
    (QBER). Both arrays must have the same, non-zero length.
    """
    x = as_bit_array(a)
    if x.size == 0:
        raise ValueError("bit error rate of empty arrays is undefined")
    return hamming_distance(x, b) / x.size


def int_to_bits(x: int, width: int, msb_first: bool = True) -> BitArray:
    """Write the non-negative integer ``x`` as exactly ``width`` bits.

    Works for arbitrarily large Python integers (RSA moduli): ``x`` is turned
    into big-endian bytes and unpacked, then the leading padding is cut off.

    Parameters
    ----------
    x
        Integer with ``0 <= x < 2**width``.
    width
        Number of output bits.
    msb_first
        If true (default) ``bits[0]`` is the most significant bit; otherwise
        ``bits[0]`` is the least significant bit (Qiskit's qubit order).

    Returns
    -------
    BitArray
    """
    if width < 0:
        raise ValueError("width must be non-negative")
    if x < 0 or x.bit_length() > width:
        raise ValueError(f"{x} does not fit in {width} unsigned bits")
    if width == 0:
        return np.zeros(0, dtype=np.uint8)
    n_bytes = (width + 7) // 8
    raw = np.frombuffer(x.to_bytes(n_bytes, "big"), dtype=np.uint8)
    bits = np.unpackbits(raw)[-width:]  # MSB first, padding removed
    return bits.copy() if msb_first else bits[::-1].copy()


def bits_to_int(bits: ArrayLike, msb_first: bool = True) -> int:
    """Read a bit array as a non-negative integer (inverse of :func:`int_to_bits`).

    Parameters
    ----------
    bits
        Bit array; the empty array reads as 0.
    msb_first
        Bit order, as in :func:`int_to_bits`.

    Returns
    -------
    int
    """
    b = as_bit_array(bits)
    if not msb_first:
        b = b[::-1]
    if b.size == 0:
        return 0
    pad = np.zeros((-b.size) % 8, dtype=np.uint8)  # left-pad to whole bytes
    packed = np.packbits(np.concatenate([pad, b]))
    return int.from_bytes(packed.tobytes(), "big")
