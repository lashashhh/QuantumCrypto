"""Toeplitz hashing over GF(2): error verification and privacy amplification.

**Toeplitz hashing.** A seed ``s`` of ``n + m − 1`` uniform bits defines the
``m × n`` binary Toeplitz matrix ``T[i, j] = s[i − j + n − 1]`` (constant along
diagonals). The hash of a key ``x ∈ {0,1}ⁿ`` is ``Tx`` over GF(2), computed here as
a convolution ``(s ∗ x)[i + n − 1] mod 2`` with an FFT, so 10⁵-bit keys cost
milliseconds rather than an ``O(mn)`` matrix product.

**Universality** (the property both uses rely on). For any fixed ``x ≠ 0`` let
``j*`` be the smallest index with ``x[j*] = 1``. Row ``i`` of ``Tx`` contains the seed
bit ``s[i − j* + n − 1]``, the largest seed index in that row, and no earlier row
contains it (earlier rows only reach indices ``≤ i − 1 − j* + n − 1``). So given rows
``0 … i−1``, row ``i`` is still uniform, hence ``Tx`` is uniform on ``{0,1}^m`` and

    P_s[Tx = Tx'] = P_s[T(x ⊕ x') = 0] = 2^{−m}  for all x ≠ x'.

The family is universal in the Carter–Wegman sense (checked exhaustively for small
sizes in the tests).

**Error verification.** After Cascade, Alice and Bob compare ``t``-bit Toeplitz
hashes of their keys under a fresh public seed. If the keys differ, the hashes
collide with probability ``2^{−t}``. The ``t`` disclosed bits count as leakage.

**Privacy amplification.** Both apply the same random ``ℓ × n`` Toeplitz matrix
to their reconciled key. With the asymptotic BB84 key length (Shor–Preskill rate
``1 − 2h(Q)`` once error correction is perfect; with the actual Cascade leakage)

    ℓ = ⌊ n·(1 − h(Q_ph)) − leak_EC − t ⌋,

where ``Q_ph`` bounds the phase-error rate. For symmetric BB84 the phase-error rate
equals the bit-error rate measured in the other basis; here the upper end of the
QBER confidence interval is used. This is still an asymptotic formula: finite-size
corrections are B5's subject.

References
----------
J. L. Carter & M. N. Wegman, "Universal classes of hash functions",
J. Comput. Syst. Sci. 18 (1979), 143–154.
H. Krawczyk, "LFSR-based hashing and authentication", CRYPTO '94, LNCS 839 (1994),
129–139 (Toeplitz hashing).
C. H. Bennett, G. Brassard, C. Crépeau & U. M. Maurer, "Generalized privacy
amplification", IEEE Trans. Inf. Theory 41(6) (1995), 1915–1923.
C.-H. F. Fung, X. Ma & H. F. Chau, "Practical issues in quantum-key-distribution
post-processing", Phys. Rev. A 81 (2010), 012318, arXiv:0910.0312 (Toeplitz
matrices for privacy amplification and error verification).
P. W. Shor & J. Preskill, "Simple proof of security of the BB84 quantum key
distribution protocol", Phys. Rev. Lett. 85 (2000), 441–444, arXiv:quant-ph/0003004.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import fftconvolve

from qcrypto.common.bits import BitArray, as_bit_array, random_bits
from qcrypto.common.entropy import binary_entropy

__all__ = [
    "random_toeplitz_seed",
    "secret_key_length",
    "toeplitz_hash",
    "toeplitz_matrix",
    "verify_keys",
]


def random_toeplitz_seed(rng: np.random.Generator, n: int, m: int) -> BitArray:
    """Draw the ``n + m − 1`` uniform seed bits of an ``m × n`` Toeplitz matrix.

    References
    ----------
    Fung, Ma & Chau (2010) (random Toeplitz matrices for privacy amplification).
    """
    if n < 1 or m < 1:
        msg = "n and m must be >= 1"
        raise ValueError(msg)
    return random_bits(rng, n + m - 1)


def toeplitz_matrix(seed: ArrayLike, n: int, m: int) -> NDArray[np.uint8]:
    """Return the explicit ``m × n`` matrix ``T[i, j] = s[i − j + n − 1]`` (for tests/small sizes).

    References
    ----------
    Krawczyk (1994); Fung, Ma & Chau (2010).
    """
    s = as_bit_array(seed)
    if s.size != n + m - 1:
        msg = f"seed must have n + m - 1 = {n + m - 1} bits, got {s.size}"
        raise ValueError(msg)
    i = np.arange(m)[:, None]
    j = np.arange(n)[None, :]
    return s[i - j + n - 1]


def toeplitz_hash(key: ArrayLike, seed: ArrayLike, m: int) -> BitArray:
    """Return ``Tx mod 2`` for the ``m × n`` Toeplitz matrix of ``seed`` (FFT convolution).

    Parameters
    ----------
    key
        Key ``x`` of ``n`` bits.
    seed
        ``n + m − 1`` seed bits.
    m
        Output length.

    Returns
    -------
    BitArray
        The ``m`` hash bits.

    References
    ----------
    Krawczyk (1994); Carter & Wegman (1979).
    """
    x = as_bit_array(key)
    s = as_bit_array(seed)
    n = x.size
    if m < 0:
        msg = "m must be non-negative"
        raise ValueError(msg)
    if m == 0:
        return np.zeros(0, dtype=np.uint8)
    if s.size != n + m - 1:
        msg = f"seed must have n + m - 1 = {n + m - 1} bits, got {s.size}"
        raise ValueError(msg)
    # (s * x)[k] = Σ_j s[k − j] x[j];  (Tx)_i = Σ_j s[i − j + n − 1] x[j] = (s * x)[i + n − 1].
    # Integer sums ≤ n are recovered exactly by rounding the float FFT result.
    conv = fftconvolve(s.astype(np.float64), x.astype(np.float64))
    counts = np.rint(conv[n - 1 : n - 1 + m]).astype(np.int64)
    return (counts & 1).astype(np.uint8)


def verify_keys(
    alice_key: ArrayLike, bob_key: ArrayLike, rng: np.random.Generator, tag_bits: int = 64
) -> bool:
    """Compare ``t``-bit Toeplitz hashes under a fresh public seed (collision prob. ``2^{−t}``).

    Parameters
    ----------
    alice_key, bob_key
        Keys of equal length.
    rng
        Seeded generator for the public seed.
    tag_bits
        Hash length ``t`` (disclosed, so counted as leakage by the caller).

    Returns
    -------
    bool
        True if the hashes agree.

    References
    ----------
    Fung, Ma & Chau (2010) (error verification with Toeplitz hashing); Carter & Wegman (1979).
    """
    a, b = as_bit_array(alice_key), as_bit_array(bob_key)
    if a.size != b.size:
        msg = "keys must have equal length"
        raise ValueError(msg)
    if a.size == 0:
        return True
    seed = random_toeplitz_seed(rng, a.size, tag_bits)
    return bool(np.array_equal(toeplitz_hash(a, seed, tag_bits), toeplitz_hash(b, seed, tag_bits)))


def secret_key_length(n: int, phase_error: float, leak_ec: int, leak_verification: int = 0) -> int:
    """Return ``ℓ = max(0, ⌊n·(1 − h(Q_ph)) − leak_EC − leak_ver⌋)`` (asymptotic BB84).

    Parameters
    ----------
    n
        Reconciled key length.
    phase_error
        Bound ``Q_ph`` on the phase-error rate.
    leak_ec
        Bits disclosed by error correction.
    leak_verification
        Bits disclosed by error verification.

    Returns
    -------
    int
        Final key length ``ℓ ≥ 0``.

    References
    ----------
    Shor & Preskill (2000) (rate ``1 − 2h(Q)``; here one ``h`` is replaced by the
    actual leakage); Bennett, Brassard, Crépeau & Maurer (1995).
    """
    if n < 0 or leak_ec < 0 or leak_verification < 0:
        msg = "lengths must be non-negative"
        raise ValueError(msg)
    if not 0.0 <= phase_error <= 1.0:
        msg = f"phase_error must lie in [0, 1], got {phase_error}"
        raise ValueError(msg)
    h = float(binary_entropy(min(phase_error, 0.5)))
    return max(0, math.floor(n * (1 - h) - leak_ec - leak_verification))
