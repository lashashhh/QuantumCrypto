"""Common-modulus attack on textbook RSA.

If one message ``m`` is encrypted under two public keys ``(N, e_1)`` and
``(N, e_2)`` that share the modulus, with ``gcd(e_1, e_2) = 1``, an
eavesdropper recovers ``m`` without factoring ``N``. Bézout gives
``a e_1 + b e_2 = 1``, so

    c_1^a · c_2^b ≡ m^{a e_1 + b e_2} = m   (mod N).

One of ``a, b`` is negative; ``c^{−|a|}`` means ``(c^{−1})^{|a|}``, which needs
``gcd(c, N) = 1``. If that gcd is not 1, it is a prime factor of ``N`` and
the message can be decrypted directly. (Even with valid keys, sharing ``N``
between users is fatal for a further reason: knowing one ``(e, d)`` pair lets
you factor ``N``.)

References
----------
G. J. Simmons, "A 'weak' privacy protocol using the RSA crypto algorithm",
Cryptologia 7 (1983), 180–182. Boneh (1999), §2.1.
"""

from __future__ import annotations

import math

from qcrypto.classical.numtheory import egcd, modinv

__all__ = ["common_modulus_attack"]


def _pow_signed(c: int, exponent: int, n: int) -> int:
    """``c^exponent mod n`` for a possibly negative exponent (``gcd(c, n) = 1``)."""
    if exponent < 0:
        return pow(modinv(c, n), -exponent, n)
    return pow(c, exponent, n)


def common_modulus_attack(c1: int, c2: int, e1: int, e2: int, n: int) -> int:
    """Recover ``m`` from ``c_1 = m^{e_1}`` and ``c_2 = m^{e_2}`` modulo the same ``n``.

    Parameters
    ----------
    c1, c2
        Ciphertexts of the same message.
    e1, e2
        The two public exponents, with ``gcd(e1, e2) = 1``.
    n
        The shared modulus.

    Returns
    -------
    int
        The plaintext ``m``.
    """
    if not (0 <= c1 < n and 0 <= c2 < n):
        raise ValueError("ciphertexts must satisfy 0 <= c < n")
    g, a, b = egcd(e1, e2)
    if g != 1:
        raise ValueError(f"gcd(e1, e2) = {g}; the attack needs coprime exponents")
    for c, e in ((c1, e1), (c2, e2)):
        if c == 0:
            return 0
        if 1 < (p := math.gcd(c, n)) < n:
            # c shares the prime p with n: n is factored, decrypt normally.
            q = n // p
            d = modinv(e, (p - 1) * (q - 1))
            return pow(c, d, n)
    return _pow_signed(c1, a, n) * _pow_signed(c2, b, n) % n
