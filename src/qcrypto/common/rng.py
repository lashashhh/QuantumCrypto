"""Seeded random-number generation.

Every random choice in ``qcrypto`` is drawn from a :class:`numpy.random.Generator`
that the caller passes in explicitly. There is no global RNG state, so an
experiment is reproduced exactly by rerunning it with the same seed
(PLAN.md, rule 6).

NumPy's ``Generator`` only produces fixed-width integers (at most 64 bits), but
RSA needs uniform integers with thousands of bits. :func:`randbits`,
:func:`randbelow` and :func:`randrange` provide arbitrary-precision Python
``int`` values drawn from the same seeded stream.

References
----------
NumPy documentation, "Random Generator" and "Parallel random number generation"
(``SeedSequence`` and ``Generator.spawn``).
M. E. O'Neill, "PCG: A family of simple fast space-efficient statistically good
algorithms for random number generation", HMC-CS-2014-0905 (2014).
"""

from __future__ import annotations

import numpy as np

__all__ = ["derive_seed", "make_rng", "randbelow", "randbits", "randrange", "spawn_rngs"]


def make_rng(seed: int) -> np.random.Generator:
    """Create a reproducible generator from a non-negative integer seed.

    The seed is expanded by ``SeedSequence`` (a hash that gives well-mixed
    initial state even for small or similar seeds) into a PCG64 bit generator.
    A seed is required on purpose: an unseeded run cannot be reproduced.

    Parameters
    ----------
    seed
        Any non-negative integer.

    Returns
    -------
    numpy.random.Generator
        A fresh generator; equal seeds give identical streams.
    """
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    return np.random.default_rng(int(seed))


def spawn_rngs(rng: np.random.Generator, n: int) -> list[np.random.Generator]:
    """Split ``rng`` into ``n`` statistically independent child generators.

    Uses ``Generator.spawn``, which derives children from the parent's
    ``SeedSequence``. Use it to give each trial (or parallel worker) its own
    stream, so that the result of trial *i* does not depend on how many random
    numbers trial *i − 1* consumed.

    Parameters
    ----------
    rng
        Parent generator. Spawning is itself reproducible: the *k*-th call on a
        generator with a given seed always yields the same children.
    n
        Number of children (``n >= 0``).

    Returns
    -------
    list of numpy.random.Generator
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    return list(rng.spawn(n))


def derive_seed(rng: np.random.Generator) -> int:
    """Draw a 63-bit integer seed for libraries that want an ``int`` seed.

    Qiskit Aer (``seed_simulator``) and the Qiskit transpiler
    (``seed_transpiler``) take integer seeds rather than a ``Generator``;
    drawing those seeds from ``rng`` keeps the whole run reproducible.

    Returns
    -------
    int
        Uniform in ``[0, 2**63 - 1)``.
    """
    return int(rng.integers(0, 2**63 - 1, dtype=np.int64))


def randbits(rng: np.random.Generator, k: int) -> int:
    """Return a uniform random integer in ``[0, 2**k)`` of arbitrary size.

    Draws ``ceil(k / 8)`` uniform bytes, reads them as a big-endian integer and
    discards the surplus low-order bits with a right shift. Each of the ``2**k``
    outcomes is equally likely because every byte string is.

    Parameters
    ----------
    rng
        Source of randomness.
    k
        Number of random bits, ``k >= 0``.

    Returns
    -------
    int
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    if k == 0:
        return 0
    n_bytes = (k + 7) // 8
    value = int.from_bytes(rng.bytes(n_bytes), "big")
    return value >> (8 * n_bytes - k)  # keep exactly k bits


def randbelow(rng: np.random.Generator, n: int) -> int:
    """Return a uniform random integer in ``[0, n)`` for arbitrarily large ``n``.

    Rejection sampling: draw ``k = n.bit_length()`` random bits and retry if the
    result is ``>= n``. Since ``2**(k-1) <= n``, each attempt succeeds with
    probability above 1/2, so the expected number of attempts is below 2, and
    the accepted value is exactly uniform (no modulo bias).

    Parameters
    ----------
    rng
        Source of randomness.
    n
        Upper bound (exclusive), ``n >= 1``.

    Returns
    -------
    int
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    k = n.bit_length()
    while True:
        r = randbits(rng, k)
        if r < n:
            return r


def randrange(rng: np.random.Generator, start: int, stop: int) -> int:
    """Return a uniform random integer in ``[start, stop)`` (arbitrary size).

    Parameters
    ----------
    rng
        Source of randomness.
    start, stop
        Bounds with ``start < stop``.

    Returns
    -------
    int
    """
    if stop <= start:
        raise ValueError("empty range: need start < stop")
    return start + randbelow(rng, stop - start)
