"""Classical post-processing for Shor's algorithm: measured phase → order → factor.

**From a measurement to an order.** Phase estimation with ``t`` counting bits
returns an integer ``y`` with ``y / 2^t ≈ s / r`` for a uniformly random
``s ∈ {0, …, r−1}``, where ``r`` is the order of ``a`` mod ``N``. If
``|y/2^t − s/r| < 1/(2r²)``, then ``s/r`` (in lowest terms) is a convergent of
``y/2^t`` (Legendre's criterion). Choosing ``2^t ≥ N²`` makes this hold
whenever ``y`` is one of the two integers closest to ``2^t·s/r``. The
denominators ``q < N`` of the convergents are therefore candidates for ``r``.
A candidate is accepted only if ``a^q ≡ 1 (mod N)``, which is checked
classically. The denominator equals ``r`` exactly when ``gcd(s, r) = 1``;
otherwise it is a proper divisor ``r / gcd(s, r)``. With ``max_multiple = k``
the candidates ``q, 2q, …, k·q`` are also tried, which recovers ``r`` when
``gcd(s, r) ≤ k``.

**From an order to a factor.** If ``r`` is even and ``a^{r/2} ≢ −1 (mod N)``,
then ``N | (a^{r/2} − 1)(a^{r/2} + 1)`` but divides neither factor, so
``gcd(a^{r/2} ± 1, N)`` are non-trivial factors. For odd ``N`` with at least
two distinct prime factors, a uniformly random unit ``a`` satisfies both
conditions with probability at least 1/2.

References
----------
P. W. Shor, "Polynomial-time algorithms for prime factorization and discrete
logarithms on a quantum computer", SIAM J. Comput. 26 (1997), 1484 ff.,
doi:10.1137/S0097539795293172, arXiv:quant-ph/9508027.
M. A. Nielsen & I. L. Chuang, *Quantum Computation and Quantum Information*,
CUP (2010), Ch. 5 (order finding, continued fractions, reduction of factoring
to order finding).
"""

from __future__ import annotations

import math

from qcrypto.classical.numtheory import continued_fraction, convergents

__all__ = [
    "candidate_orders",
    "factor_from_order",
    "find_order",
    "multiplicative_order",
]


def candidate_orders(y: int, num_bits: int, N: int) -> list[int]:
    """Return the distinct convergent denominators ``q < N`` of ``y / 2^t``, increasing.

    Parameters
    ----------
    y
        Measured integer, ``0 ≤ y < 2^t``.
    num_bits
        Number of counting bits ``t``.
    N
        Modulus; orders of units mod ``N`` are smaller than ``N``.

    Returns
    -------
    list of int
        Candidate orders (``y = 0`` gives ``[1]``: the convergent ``0/1``).

    References
    ----------
    Nielsen & Chuang (2010), Ch. 5; Hardy & Wright (2008), chapter on continued
    fractions (Legendre's criterion).
    """
    if num_bits < 1:
        msg = f"num_bits must be >= 1, got {num_bits}"
        raise ValueError(msg)
    if not 0 <= y < 2**num_bits:
        msg = f"need 0 <= y < 2^{num_bits}, got {y}"
        raise ValueError(msg)
    out: list[int] = []
    for _, q in convergents(continued_fraction(y, 2**num_bits)):
        if q >= N:
            break
        if q not in out:
            out.append(q)
    return out


def find_order(a: int, N: int, y: int, num_bits: int, *, max_multiple: int = 1) -> int | None:
    """Recover the order of ``a`` mod ``N`` from one measurement ``y``, or ``None``.

    Tries the candidates of :func:`candidate_orders` in increasing order, each
    multiplied by ``1, …, max_multiple`` (only products ``< N``), and returns
    the first ``q`` with ``a^q ≡ 1 (mod N)``. Because candidates and multiples
    are tried from small to large, a returned ``q`` that divides ``r`` is
    impossible; ``q`` is always a multiple of the true order ``r``, and in
    practice equal to it.

    Parameters
    ----------
    a
        Base, ``gcd(a, N) = 1``.
    N
        Modulus.
    y
        Measured integer.
    num_bits
        Number of counting bits ``t``.
    max_multiple
        Largest multiplier ``k`` tried on each denominator (``1`` = textbook).

    Returns
    -------
    int or None
        ``q`` with ``a^q ≡ 1 (mod N)``, or ``None`` if no candidate works.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 5.
    """
    if max_multiple < 1:
        msg = f"max_multiple must be >= 1, got {max_multiple}"
        raise ValueError(msg)
    if math.gcd(a, N) != 1:
        msg = f"a={a} is not a unit mod N={N}"
        raise ValueError(msg)
    candidates = sorted(
        {
            k * q
            for q in candidate_orders(y, num_bits, N)
            for k in range(1, max_multiple + 1)
            if k * q < N
        }
    )
    for q in candidates:
        if pow(a, q, N) == 1 % N:
            return q
    return None


def factor_from_order(a: int, N: int, r: int) -> int | None:
    """Return a non-trivial factor ``gcd(a^{r/2} ± 1, N)``, or ``None`` if ``r`` is unlucky.

    Fails (returns ``None``) when ``r`` is odd or ``a^{r/2} ≡ −1 (mod N)``.

    Parameters
    ----------
    a
        Base.
    N
        Number to factor.
    r
        An exponent with ``a^r ≡ 1 (mod N)`` (normally the order).

    Returns
    -------
    int or None
        A factor ``1 < f < N``, or ``None``.

    References
    ----------
    Shor (1997); Nielsen & Chuang (2010), Ch. 5.
    """
    if r < 1 or pow(a, r, N) != 1 % N:
        msg = f"a^r is not 1 mod N for a={a}, r={r}, N={N}"
        raise ValueError(msg)
    if r % 2:
        return None
    half = pow(a, r // 2, N)
    if half == N - 1:
        return None
    for g in (math.gcd(half - 1, N), math.gcd(half + 1, N)):
        if 1 < g < N:
            return g
    return None  # only possible when half == 1, i.e. r was not the order


def multiplicative_order(a: int, N: int) -> int:
    """Return the order of ``a`` mod ``N`` by brute force (smallest ``r ≥ 1``, ``a^r ≡ 1``).

    ``O(r)`` multiplications: exponential in the bit length. Used only as the
    known answer in tests and to compute theory curves, never inside Shor's
    algorithm itself.

    Parameters
    ----------
    a
        Unit mod ``N``.
    N
        Modulus, ``N ≥ 2``.

    Returns
    -------
    int
        The multiplicative order.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 5 (definition of the order).
    """
    if N < 2 or math.gcd(a, N) != 1:
        msg = f"a={a} is not a unit mod N={N}"
        raise ValueError(msg)
    a %= N
    value, r = a, 1
    while value != 1:
        value = value * a % N
        r += 1
    return r
