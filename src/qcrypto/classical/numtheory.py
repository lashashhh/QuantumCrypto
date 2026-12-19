"""Elementary number theory for RSA, its attacks, and Shor's post-processing.

Everything works on Python ``int`` values of any size. Only built-in integer
arithmetic is used; ``math.gcd`` is allowed by PLAN.md rule 3, but the extended
Euclidean algorithm, modular inverses, the CRT and integer roots are
implemented here so their mathematics is visible.

References
----------
D. E. Knuth, *The Art of Computer Programming*, Vol. 2, 3rd ed. (1997),
§4.5.2 (the greatest common divisor).
R. Crandall & C. Pomerance, *Prime Numbers: A Computational Perspective*,
2nd ed., Springer (2005) (Euclid, inverses, CRT; integer roots by Newton's
method).
G. H. Hardy & E. M. Wright, *An Introduction to the Theory of Numbers*, 6th ed.
(2008), chapter on continued fractions.
Square roots modulo a prime (the Tonelli–Shanks algorithm) and Euler's criterion
follow Crandall & Pomerance (2005).
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = [
    "continued_fraction",
    "convergents",
    "crt",
    "egcd",
    "iroot",
    "is_kth_power",
    "legendre",
    "modinv",
    "perfect_power",
    "sqrt_mod_prime",
]


def egcd(a: int, b: int) -> tuple[int, int, int]:
    """Return ``(g, x, y)`` with ``a x + b y = g = gcd(a, b)`` (extended Euclid).

    ``g = gcd(a, b) >= 0``. The loop keeps the invariant
    ``old_r = a·old_x + b·old_y`` (and the same for ``r, x, y``) while it runs
    Euclid's remainder sequence ``old_r, r ← r, old_r − ⌊old_r / r⌋·r``. When
    ``r`` reaches 0, ``old_r`` is the gcd and ``(old_x, old_y)`` are Bézout
    coefficients. The running time is ``O(log min(|a|, |b|))`` division steps
    (Lamé's theorem).

    Parameters
    ----------
    a, b
        Any integers (negative values allowed). ``egcd(0, 0) = (0, 1, 0)``.

    Returns
    -------
    tuple of int
        ``(g, x, y)``.

    References
    ----------
    Knuth (1997), §4.5.2.
    """
    old_r, r = a, b
    old_x, x = 1, 0
    old_y, y = 0, 1
    while r != 0:
        quotient = old_r // r
        old_r, r = r, old_r - quotient * r
        old_x, x = x, old_x - quotient * x
        old_y, y = y, old_y - quotient * y
    if old_r < 0:  # normalise so that the gcd is non-negative
        old_r, old_x, old_y = -old_r, -old_x, -old_y
    return old_r, old_x, old_y


def modinv(a: int, m: int) -> int:
    """Return the inverse of ``a`` modulo ``m``: the ``x`` in ``[0, m)`` with ``a x ≡ 1``.

    From Bézout, ``a x + m y = gcd(a, m)``; when the gcd is 1, reducing mod
    ``m`` gives ``a x ≡ 1 (mod m)``. If the gcd is not 1, no inverse exists.
    In RSA this computes ``d = e^{-1} mod φ(n)`` and the CRT coefficient
    ``q^{-1} mod p``.

    Parameters
    ----------
    a
        Any integer.
    m
        Modulus, ``m >= 1``.

    Returns
    -------
    int

    Raises
    ------
    ValueError
        If ``gcd(a, m) != 1``.
    """
    if m < 1:
        raise ValueError("modulus must be at least 1")
    g, x, _ = egcd(a % m, m)
    if g != 1:
        raise ValueError(f"{a} has no inverse modulo {m} (gcd = {g})")
    return x % m


def crt(residues: Sequence[int], moduli: Sequence[int]) -> int:
    """Chinese remainder theorem: the unique ``x`` in ``[0, M)`` with ``x ≡ r_i (mod m_i)``.

    ``M = ∏ m_i`` and the moduli must be pairwise coprime. The solution is built
    one congruence at a time: if ``x ≡ r_1..r_{i-1}`` modulo ``M_{i-1}``, then
    ``x + M_{i-1}·t`` keeps those congruences for every ``t``, and choosing
    ``t ≡ (r_i − x)·M_{i-1}^{-1} (mod m_i)`` also satisfies the ``i``-th one.
    Uniqueness modulo ``M`` follows because the difference of two solutions is
    divisible by every ``m_i``, hence by their product.

    Used in RSA-CRT decryption and in Håstad's broadcast attack.

    Parameters
    ----------
    residues
        ``r_1, …, r_k``.
    moduli
        ``m_1, …, m_k``, each ``>= 1``, pairwise coprime.

    Returns
    -------
    int

    References
    ----------
    Crandall & Pomerance (2005) (Chinese remainder theorem); A. Menezes, P. van
    Oorschot & S. Vanstone, *Handbook of Applied Cryptography*, CRC (1996), §14.5
    (Algorithm 14.71, Garner's algorithm).
    """
    if len(residues) != len(moduli) or not moduli:
        raise ValueError("need the same, non-zero number of residues and moduli")
    x, big_m = 0, 1
    for r, m in zip(residues, moduli, strict=True):
        if m < 1:
            raise ValueError("moduli must be at least 1")
        g, inv_big_m, _ = egcd(big_m, m)  # inv_big_m = M^{-1} (mod m) when g = 1
        if g != 1:
            raise ValueError("moduli must be pairwise coprime")
        t = ((r - x) * inv_big_m) % m
        x += big_m * t
        big_m *= m
    return x % big_m


def iroot(n: int, k: int) -> int:
    """Return ``⌊n^{1/k}⌋``, the integer k-th root, exactly (no floating point).

    Integer Newton iteration for ``f(x) = x^k − n``:
    ``x ← ⌊((k−1)·x + ⌊n / x^{k−1}⌋) / k⌋``. Starting above the root at
    ``x_0 = 2^{⌈b/k⌉}`` (``b`` = bit length of ``n``, so ``n < 2^b`` and
    ``x_0 > n^{1/k}``), the iterates strictly decrease while they are above
    ``⌊n^{1/k}⌋`` and the first one that does not decrease is the answer.
    Floating point would be wrong here: ``float`` holds only 53 bits, while
    Håstad's attack needs exact cube roots of numbers with thousands of bits.

    Parameters
    ----------
    n
        Radicand, ``n >= 0``.
    k
        Root degree, ``k >= 1``.

    Returns
    -------
    int
        The largest ``r`` with ``r^k <= n``.

    References
    ----------
    Crandall & Pomerance (2005) (integer Newton iteration for roots). The
    convergence argument is given above.
    """
    if k < 1:
        raise ValueError("root degree must be at least 1")
    if n < 0:
        raise ValueError("radicand must be non-negative")
    if n < 2 or k == 1:
        return n
    x = 1 << -(-n.bit_length() // k)  # 2^{ceil(b/k)}
    while True:
        y = ((k - 1) * x + n // x ** (k - 1)) // k
        if y >= x:
            return x
        x = y


def is_kth_power(n: int, k: int) -> bool:
    """Return whether ``n >= 0`` is a perfect k-th power (``n = r^k`` for an integer ``r``)."""
    return iroot(n, k) ** k == n


def perfect_power(n: int) -> tuple[int, int] | None:
    """Write ``n`` as ``b^k`` with ``k >= 2`` if possible.

    Tries every exponent from ``log2 n`` down to 2, so the returned ``k`` is the
    largest possible (and ``b`` the smallest). Shor's algorithm must exclude
    perfect powers ``N = p^k`` classically, because for those the reduction from
    factoring to order finding does not give a non-trivial factor.

    Parameters
    ----------
    n
        Integer ``n >= 2``.

    Returns
    -------
    tuple of int or None
        ``(b, k)`` with ``b^k = n`` and ``k`` maximal, or ``None``.

    References
    ----------
    M. A. Nielsen & I. L. Chuang, *Quantum Computation and Quantum Information*,
    CUP (2010), Ch. 5 (reduction of factoring to order finding).
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    for k in range(n.bit_length(), 1, -1):
        b = iroot(n, k)
        if b >= 2 and b**k == n:
            return b, k
    return None


def continued_fraction(p: int, q: int) -> list[int]:
    """Return the continued-fraction expansion ``[a_0; a_1, …, a_m]`` of ``p/q``.

    ``p/q = a_0 + 1/(a_1 + 1/(… + 1/a_m))``. The partial quotients are exactly
    the quotients of Euclid's algorithm on ``(p, q)``, so the expansion of a
    rational number is finite and has ``O(log q)`` terms. ``a_0`` may be
    negative or zero; ``a_i >= 1`` for ``i >= 1``.

    Parameters
    ----------
    p, q
        Numerator and non-zero denominator.

    Returns
    -------
    list of int

    References
    ----------
    Hardy & Wright (2008), chapter on continued fractions.
    """
    if q == 0:
        raise ValueError("denominator must be non-zero")
    if q < 0:
        p, q = -p, -q
    terms: list[int] = []
    while q:
        a = p // q
        terms.append(a)
        p, q = q, p - a * q
    return terms


def convergents(cf: Sequence[int]) -> list[tuple[int, int]]:
    """Return the convergents ``h_i / k_i`` of a continued fraction, as ``(h_i, k_i)``.

    Recurrences: ``h_i = a_i h_{i−1} + h_{i−2}`` and ``k_i = a_i k_{i−1} + k_{i−2}``
    with ``h_{−1} = 1, h_{−2} = 0, k_{−1} = 0, k_{−2} = 1``. Each convergent is in
    lowest terms, since ``h_i k_{i−1} − h_{i−1} k_i = (−1)^{i−1}``.

    Convergents are the best rational approximations of a number. Legendre's
    theorem (if ``|x − h/k| < 1/(2k²)`` then ``h/k`` is a convergent of ``x``) is
    the key step of both Wiener's attack (``k/d`` from ``e/N``) and Shor's
    post-processing (``s/r`` from ``measurement / 2^t``).

    Parameters
    ----------
    cf
        Partial quotients ``[a_0, a_1, …]``.

    Returns
    -------
    list of tuple of int
        One ``(numerator, denominator)`` pair per partial quotient.

    References
    ----------
    Hardy & Wright (2008), chapter on continued fractions (recurrences,
    determinant identity, Legendre's criterion). Legendre's criterion is also
    checked numerically in ``tests/classical/test_numtheory.py``.
    """
    h_prev, h = 0, 1  # h_{-2}, h_{-1}
    k_prev, k = 1, 0  # k_{-2}, k_{-1}
    result: list[tuple[int, int]] = []
    for a in cf:
        h_prev, h = h, a * h + h_prev
        k_prev, k = k, a * k + k_prev
        result.append((h, k))
    return result


def legendre(a: int, p: int) -> int:
    """Return the Legendre symbol ``(a/p) ∈ {−1, 0, 1}`` for an odd prime ``p``.

    Euler's criterion: ``(a/p) ≡ a^{(p−1)/2} (mod p)``.

    References
    ----------
    Crandall & Pomerance (2005) (Euler's criterion).
    """
    if p < 3 or p % 2 == 0:
        raise ValueError("p must be an odd prime")
    r = pow(a % p, (p - 1) // 2, p)
    return -1 if r == p - 1 else r


def sqrt_mod_prime(a: int, p: int) -> int:
    """Return ``r`` with ``r² ≡ a (mod p)`` for a prime ``p`` (the smaller of ``±r``).

    Tonelli–Shanks: write ``p − 1 = 2^s·q`` with ``q`` odd and pick a non-residue
    ``z``. Start from ``r = a^{(q+1)/2}``, ``t = a^q``, ``c = z^q``; while ``t ≠ 1``
    find the least ``i`` with ``t^{2^i} = 1``, set ``b = c^{2^{m−i−1}}`` and update
    ``r ← rb``, ``t ← tb²``, ``c ← b²``, ``m ← i``. The invariant ``r² = a·t`` gives
    ``r² = a`` at the end. For ``p ≡ 3 (mod 4)`` this is ``r = a^{(p+1)/4}``.

    Raises
    ------
    ValueError
        If ``a`` is not a square modulo ``p``.

    References
    ----------
    Crandall & Pomerance (2005) (Tonelli–Shanks square root).
    """
    a %= p
    if p == 2 or a == 0:
        return a
    if legendre(a, p) != 1:
        raise ValueError(f"{a} is not a quadratic residue modulo {p}")
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while legendre(z, p) != -1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2 = t2 * t2 % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        r, c = r * b % p, b * b % p
        t, m = t * c % p, i
    return min(r, p - r)
