"""Textbook RSA: key generation, encryption, decryption (plain and CRT).

Key generation: choose distinct primes ``p, q``, set ``n = pq`` and
``φ(n) = (p−1)(q−1)``, pick ``e`` with ``gcd(e, φ(n)) = 1`` and compute
``d = e^{-1} mod φ(n)``. Encryption is ``c = m^e mod n`` and decryption is
``m = c^d mod n``.

**Correctness** (for *every* ``m`` in ``[0, n)``, also when ``gcd(m, n) > 1``).
Since ``ed = 1 + kφ(n)``, for the prime ``p``: if ``p ∤ m`` then Fermat gives
``m^{ed} = m · (m^{p−1})^{k(q−1)} ≡ m (mod p)``; if ``p | m`` both sides are
``0 (mod p)``. The same holds mod ``q``, and the CRT gives ``m^{ed} ≡ m (mod n)``.

**Security warning.** This is *textbook* RSA with no padding. It is
deterministic (equal plaintexts give equal ciphertexts), so it is not
semantically secure. It is also malleable (``E(m_1)·E(m_2) = E(m_1 m_2)``). Real
systems use RSA-OAEP. The structural attacks in Part A2 (Håstad, common modulus)
work precisely because of these properties.

``d`` is taken modulo ``φ(n)`` rather than the Carmichael function ``λ(n)``,
as in the original paper and in Wiener's analysis (``ed − kφ(n) = 1``).

References
----------
R. L. Rivest, A. Shamir & L. Adleman, "A method for obtaining digital signatures
and public-key cryptosystems", Commun. ACM 21 (1978), 120–126.
D. Boneh, "Twenty years of attacks on the RSA cryptosystem", Notices AMS 46 (1999).
J.-J. Quisquater & C. Couvreur, "Fast decipherment algorithm for RSA public-key
cryptosystem", Electronics Letters 18 (1982), 905–907 — CRT decryption.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from qcrypto.classical.numtheory import iroot, modinv
from qcrypto.classical.primes import (
    next_prime,
    random_prime,
    random_safe_prime,
    random_smooth_prime,
)
from qcrypto.common.rng import randbits, randrange

__all__ = [
    "RSAKeyPair",
    "RSAPrivateKey",
    "RSAPublicKey",
    "decrypt",
    "decrypt_crt",
    "encrypt",
    "generate_close_primes_keypair",
    "generate_keypair",
    "generate_safe_prime_keypair",
    "generate_small_d_keypair",
    "generate_smooth_keypair",
    "keypair_from_primes",
    "keypair_from_primes_and_d",
    "wiener_bound",
]

DEFAULT_E = 65537  # F4 = 2^16 + 1: prime, and only two 1-bits, so encryption is fast


@dataclass(frozen=True)
class RSAPublicKey:
    """Public key ``(n, e)``."""

    n: int
    e: int


@dataclass(frozen=True)
class RSAPrivateKey:
    """Private key with the CRT parameters used for fast decryption.

    ``dp = d mod (p−1)``, ``dq = d mod (q−1)`` and ``q_inv = q^{-1} mod p``.
    """

    n: int
    e: int
    d: int
    p: int
    q: int
    dp: int
    dq: int
    q_inv: int

    @property
    def phi(self) -> int:
        """Euler's totient ``φ(n) = (p−1)(q−1)``."""
        return (self.p - 1) * (self.q - 1)

    @property
    def public(self) -> RSAPublicKey:
        """The matching public key."""
        return RSAPublicKey(self.n, self.e)


@dataclass(frozen=True)
class RSAKeyPair:
    """A public key together with its private key."""

    public: RSAPublicKey
    private: RSAPrivateKey


# --------------------------------------------------------------------------- building keys


def _build(p: int, q: int, e: int, d: int) -> RSAKeyPair:
    """Assemble a key pair after checking that ``ed ≡ 1 (mod φ(n))``."""
    phi = (p - 1) * (q - 1)
    if (e * d) % phi != 1:
        raise ValueError("e·d is not 1 modulo φ(n)")
    n = p * q
    private = RSAPrivateKey(
        n=n, e=e, d=d, p=p, q=q, dp=d % (p - 1), dq=d % (q - 1), q_inv=modinv(q, p)
    )
    return RSAKeyPair(private.public, private)


def _check_primes(p: int, q: int) -> None:
    """Check that ``p`` and ``q`` are distinct and odd (primality is the caller's job)."""
    if p == q:
        raise ValueError("p and q must be distinct (n = p² is trivially factored by a square root)")
    if min(p, q) < 3:
        raise ValueError("p and q must be odd primes")


def keypair_from_primes(p: int, q: int, e: int = DEFAULT_E) -> RSAKeyPair:
    """Build a key pair from given distinct primes and public exponent ``e``.

    Requires ``1 < e < φ(n)`` and ``gcd(e, φ(n)) = 1``; then
    ``d = e^{-1} mod φ(n)``. ``p`` and ``q`` are **not** re-tested for
    primality; the caller supplies them (normally from :func:`random_prime`).

    Parameters
    ----------
    p, q
        Distinct odd primes.
    e
        Public exponent.

    Returns
    -------
    RSAKeyPair
    """
    _check_primes(p, q)
    phi = (p - 1) * (q - 1)
    if not 1 < e < phi:
        raise ValueError("need 1 < e < φ(n)")
    if math.gcd(e, phi) != 1:
        raise ValueError("gcd(e, φ(n)) must be 1")
    return _build(p, q, e, modinv(e, phi))


def keypair_from_primes_and_d(p: int, q: int, d: int) -> RSAKeyPair:
    """Build a key pair from a *chosen private exponent* ``d`` (``e = d^{-1} mod φ``).

    Used to make keys with a deliberately small ``d`` (Wiener's attack).
    """
    _check_primes(p, q)
    phi = (p - 1) * (q - 1)
    if not 1 < d < phi:
        raise ValueError("need 1 < d < φ(n)")
    if math.gcd(d, phi) != 1:
        raise ValueError("gcd(d, φ(n)) must be 1")
    return _build(p, q, modinv(d, phi), d)


def _check_size(bits: int, e: int) -> tuple[int, int]:
    """Validate a modulus size and exponent; return the bit lengths of ``p`` and ``q``."""
    if bits < 16:
        raise ValueError("modulus must have at least 16 bits")
    if e < 3 or e % 2 == 0:
        raise ValueError("e must be odd and at least 3")
    if e.bit_length() > bits - 2:  # guarantees e < φ(n) for our prime sizes
        raise ValueError(f"e = {e} is too large for a {bits}-bit modulus")
    return bits // 2, bits - bits // 2


def _prime_with_coprime_pm1(bits: int, e: int, rng: np.random.Generator) -> int:
    """Random prime ``p`` with ``gcd(e, p − 1) = 1``.

    ``gcd(e, φ(n)) = 1`` holds iff ``gcd(e, p−1) = gcd(e, q−1) = 1``. For
    ``e = 3`` this forces ``p ≡ 2 (mod 3)``.
    """
    while True:
        p = random_prime(bits, rng)
        if math.gcd(e, p - 1) == 1:
            return p


def generate_keypair(bits: int, rng: np.random.Generator, e: int = DEFAULT_E) -> RSAKeyPair:
    """Generate a textbook RSA key pair with an exactly ``bits``-bit modulus.

    ``p`` has ``⌊bits/2⌋`` bits and ``q`` the rest, both with their two top bits
    set (so ``n`` has exactly ``bits`` bits), distinct, and with
    ``gcd(e, p−1) = gcd(e, q−1) = 1``.

    A small ``e`` such as 3 gives the *small public exponent* weak keys needed
    for Håstad's broadcast attack; the key itself is fine, but sending the same
    message to ``e`` recipients without padding is not.

    Parameters
    ----------
    bits
        Modulus size, ``>= 16``.
    rng
        Source of randomness.
    e
        Odd public exponent ``>= 3`` (default 65537).

    Returns
    -------
    RSAKeyPair
    """
    p_bits, q_bits = _check_size(bits, e)
    p = _prime_with_coprime_pm1(p_bits, e, rng)
    while (q := _prime_with_coprime_pm1(q_bits, e, rng)) == p:
        pass
    return keypair_from_primes(p, q, e)


# --------------------------------------------------------------------------- weak keys


def wiener_bound(n: int) -> int:
    """Largest ``d`` satisfying Wiener's condition ``d < N^{1/4} / 3``.

    The condition is equivalent to ``(3d)^4 < N``, i.e. ``3d <= ⌊(N−1)^{1/4}⌋``,
    so the bound is computed exactly with integer roots.

    References
    ----------
    M. J. Wiener, "Cryptanalysis of short RSA secret exponents", IEEE Trans.
    Inf. Theory 36 (1990); Boneh (1999), Theorem 2.
    """
    return iroot(n - 1, 4) // 3


def _distinct_primes(bits: int, rng: np.random.Generator) -> tuple[int, int]:
    """Two distinct random primes whose product has exactly ``bits`` bits."""
    p = random_prime(bits // 2, rng)
    while (q := random_prime(bits - bits // 2, rng)) == p:
        pass
    return p, q


def generate_small_d_keypair(
    bits: int, rng: np.random.Generator, d_bits: int | None = None
) -> RSAKeyPair:
    """Generate a key with a deliberately small private exponent ``d``.

    By default ``d`` is a random number with as many bits as allowed by
    Wiener's bound (``d <= wiener_bound(n)``), so Wiener's attack must succeed.
    Passing ``d_bits`` instead forces ``d`` to have exactly that many bits, which
    may exceed the bound (used to show the attack failing). ``e = d^{-1} mod
    φ(n)`` is then a full-size number. Both primes have the same bit length up
    to one and their top two bits set, so ``q < p < 2q`` (or vice versa), as
    Wiener's theorem assumes.

    Parameters
    ----------
    bits
        Modulus size, ``>= 32``.
    rng
        Source of randomness.
    d_bits
        Exact bit length of ``d``, or ``None`` for the largest Wiener-weak ``d``.

    Returns
    -------
    RSAKeyPair
    """
    if bits < 32:
        raise ValueError("modulus must have at least 32 bits")
    if d_bits is not None and not 2 <= d_bits < bits - 2:
        raise ValueError("need 2 <= d_bits < bits - 2")
    p, q = _distinct_primes(bits, rng)
    n, phi = p * q, (p - 1) * (q - 1)
    if d_bits is None:
        bound = wiener_bound(n)
        lo, hi = 1 << (bound.bit_length() - 1), bound + 1  # d in [2^{k−1}, bound]
    else:
        lo, hi = 1 << (d_bits - 1), 1 << d_bits
    while True:
        d = randrange(rng, lo, hi) | 1  # φ(n) is even, so d must be odd
        if d < hi and math.gcd(d, phi) == 1:
            return keypair_from_primes_and_d(p, q, d)


def generate_close_primes_keypair(
    bits: int, rng: np.random.Generator, gap_bits: int, e: int = DEFAULT_E
) -> RSAKeyPair:
    """Generate a key whose primes are unusually close: ``0 < q − p < 2^gap_bits + O(log p)``.

    ``q`` is the next prime after ``p + r`` with ``r`` a random ``gap_bits``-bit
    number. When ``|p − q|`` is small, ``(p + q)/2`` is barely larger than
    ``√n`` and Fermat's method ``n = a² − b²`` finds it almost immediately.
    (Fermat factoring is not part of PLAN.md A2; this generator exists for
    completeness of the weak-key options listed in A1.)

    Parameters
    ----------
    bits
        Even modulus size, ``>= 16``.
    rng
        Source of randomness.
    gap_bits
        Bit size of the gap, ``1 <= gap_bits < bits/2 − 2``.
    e
        Public exponent.

    Returns
    -------
    RSAKeyPair
    """
    if bits % 2:
        raise ValueError("bits must be even (p and q have the same size)")
    p_bits, _ = _check_size(bits, e)
    if not 1 <= gap_bits < p_bits - 2:
        raise ValueError("need 1 <= gap_bits < bits/2 - 2")
    while True:
        p = _prime_with_coprime_pm1(p_bits, e, rng)
        q = next_prime(p + randbits(rng, gap_bits), rng)
        if q.bit_length() == p_bits and math.gcd(e, q - 1) == 1:
            return keypair_from_primes(p, q, e)


def generate_smooth_keypair(
    bits: int, rng: np.random.Generator, bound: int, e: int = DEFAULT_E
) -> RSAKeyPair:
    """Generate a key where ``p − 1`` is ``bound``-smooth (and ``q`` is a random prime).

    Pollard's ``p − 1`` method with smoothness bound ``bound`` then finds ``p``,
    while ``q − 1`` is almost surely not smooth, so the gcd in that method gives
    exactly ``p``. See :func:`qcrypto.classical.primes.random_smooth_prime`.

    Parameters
    ----------
    bits
        Modulus size, ``>= 16``.
    rng
        Source of randomness.
    bound
        Smoothness bound ``B`` for ``p − 1``.
    e
        Public exponent.

    Returns
    -------
    RSAKeyPair
    """
    p_bits, q_bits = _check_size(bits, e)
    while True:
        p = random_smooth_prime(p_bits, rng, bound)
        q = _prime_with_coprime_pm1(q_bits, e, rng)
        # p only has its top bit forced, so check the modulus length explicitly.
        if p != q and math.gcd(e, p - 1) == 1 and (p * q).bit_length() == bits:
            return keypair_from_primes(p, q, e)


def generate_safe_prime_keypair(
    bits: int, rng: np.random.Generator, e: int = DEFAULT_E
) -> RSAKeyPair:
    """Generate a key with two safe primes (``p = 2p' + 1``, ``q = 2q' + 1``).

    The counterpart of :func:`generate_smooth_keypair`: ``p − 1`` and ``q − 1``
    each have a prime factor of about ``bits/2`` bits, so Pollard's ``p − 1``
    method fails for any practical bound. Slow above roughly 256 bits.
    """
    p_bits, q_bits = _check_size(bits, e)
    while True:
        p = random_safe_prime(p_bits, rng)
        q = random_safe_prime(q_bits, rng)
        if p != q and math.gcd(e, (p - 1) * (q - 1)) == 1:
            return keypair_from_primes(p, q, e)


# --------------------------------------------------------------------------- en/decryption


def encrypt(m: int, key: RSAPublicKey) -> int:
    """Textbook RSA encryption ``c = m^e mod n`` for an integer message ``0 <= m < n``."""
    if not 0 <= m < key.n:
        raise ValueError("message must satisfy 0 <= m < n")
    return pow(m, key.e, key.n)


def decrypt(c: int, key: RSAPrivateKey) -> int:
    """Textbook RSA decryption ``m = c^d mod n`` (one full-size exponentiation)."""
    if not 0 <= c < key.n:
        raise ValueError("ciphertext must satisfy 0 <= c < n")
    return pow(c, key.d, key.n)


def decrypt_crt(c: int, key: RSAPrivateKey) -> int:
    """RSA decryption with the Chinese remainder theorem (Garner's formula).

    Computes ``m_p = c^{dp} mod p`` and ``m_q = c^{dq} mod q``. The reduced
    exponents are valid by Fermat: ``c^d ≡ c^{d mod (p−1)} (mod p)``. Then
    ``m = m_q + q · (q_inv (m_p − m_q) mod p)``. This ``m`` is ``≡ m_q (mod q)``,
    ``≡ m_p (mod p)`` and lies in ``[0, n)``. Two half-size exponentiations
    with half-size exponents cost about 1/4 of one full-size one.

    References
    ----------
    Quisquater & Couvreur (1982); Menezes, van Oorschot & Vanstone, *Handbook of
    Applied Cryptography* (1996), Note 14.75 and Algorithm 14.71.
    """
    if not 0 <= c < key.n:
        raise ValueError("ciphertext must satisfy 0 <= c < n")
    m_p = pow(c, key.dp, key.p)
    m_q = pow(c, key.dq, key.q)
    h = (key.q_inv * (m_p - m_q)) % key.p
    return m_q + h * key.q
