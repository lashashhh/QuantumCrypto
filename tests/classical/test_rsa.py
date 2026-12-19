import math

import pytest
import sympy

from qcrypto.classical.primes import small_primes
from qcrypto.classical.rsa import (
    RSAPublicKey,
    decrypt,
    decrypt_crt,
    encrypt,
    generate_close_primes_keypair,
    generate_keypair,
    generate_safe_prime_keypair,
    generate_small_d_keypair,
    generate_smooth_keypair,
    keypair_from_primes,
    keypair_from_primes_and_d,
    wiener_bound,
)
from qcrypto.common.rng import make_rng, randbelow

SIZES = [64, 128, 256, 512, 1024, 2048]


def _remove_small_factors(n, bound):
    """Divide out every prime <= bound (trial division; avoids slow full factoring)."""
    for p in small_primes(bound):
        while n % p == 0:
            n //= p
    return n


def _check_key_structure(kp, bits=None):
    pr = kp.private
    assert pr.n == pr.p * pr.q
    assert pr.p != pr.q
    if bits is not None:
        assert pr.n.bit_length() == bits
    assert math.gcd(pr.e, pr.phi) == 1
    assert (pr.e * pr.d) % pr.phi == 1
    assert pr.dp == pr.d % (pr.p - 1)
    assert pr.dq == pr.d % (pr.q - 1)
    assert (pr.q * pr.q_inv) % pr.p == 1
    assert kp.public == RSAPublicKey(pr.n, pr.e) == pr.public


# ---------------------------------------------------------------- acceptance: round trip


@pytest.fixture(scope="module")
def keys():
    rng = make_rng(2026)
    return {bits: generate_keypair(bits, rng) for bits in SIZES}


@pytest.mark.parametrize("bits", SIZES)
def test_key_structure(keys, bits):
    kp = keys[bits]
    _check_key_structure(kp, bits)
    assert kp.public.e == 65537
    if bits <= 512:  # sympy cross-check (larger ones would be slow but would pass)
        assert sympy.isprime(kp.private.p)
        assert sympy.isprime(kp.private.q)


@pytest.mark.parametrize("bits", SIZES)
def test_roundtrip_random_messages(keys, bits, rng):
    kp = keys[bits]
    for _ in range(20):
        m = randbelow(rng, kp.public.n)
        c = encrypt(m, kp.public)
        assert decrypt(c, kp.private) == m
        assert decrypt_crt(c, kp.private) == m


@pytest.mark.parametrize("bits", SIZES)
def test_crt_equals_plain_on_random_ciphertexts(keys, bits, rng):
    kp = keys[bits]
    for _ in range(20):
        c = randbelow(rng, kp.public.n)
        assert decrypt_crt(c, kp.private) == decrypt(c, kp.private)


@pytest.mark.parametrize("bits", [64, 256])
def test_roundtrip_edge_messages(keys, bits):
    # Correctness holds for all m in [0, n), including m sharing a factor with n.
    pr = keys[bits].private
    for m in (0, 1, 2, pr.n - 1, pr.p, pr.q, 7 * pr.p, pr.q * (pr.p - 1)):
        c = encrypt(m, pr.public)
        assert decrypt(c, pr) == m
        assert decrypt_crt(c, pr) == m


def test_exhaustive_tiny_key():
    kp = keypair_from_primes(61, 53, e=17)  # the classic Wikipedia example
    assert kp.private.d == 2753
    assert encrypt(65, kp.public) == 2790
    for m in range(kp.public.n):
        c = encrypt(m, kp.public)
        assert decrypt(c, kp.private) == decrypt_crt(c, kp.private) == m


def test_keygen_reproducible():
    assert generate_keypair(256, make_rng(5)) == generate_keypair(256, make_rng(5))
    assert generate_keypair(256, make_rng(5)) != generate_keypair(256, make_rng(6))


@pytest.mark.parametrize("bits", [16, 17, 33, 100])
def test_odd_and_small_sizes(bits, rng):
    kp = generate_keypair(bits, rng, e=3)
    _check_key_structure(kp, bits)


# ---------------------------------------------------------------- textbook RSA is insecure


def test_textbook_rsa_is_deterministic_and_malleable(keys):
    pub = keys[512].public
    m1, m2 = 123456789, 987654321
    # deterministic: an eavesdropper can test guesses of the plaintext
    assert encrypt(m1, pub) == encrypt(m1, pub)
    # multiplicatively homomorphic: E(m1)·E(m2) = E(m1·m2)
    assert encrypt(m1, pub) * encrypt(m2, pub) % pub.n == encrypt(m1 * m2 % pub.n, pub)


# ---------------------------------------------------------------- weak keys


@pytest.mark.parametrize("bits", [64, 512, 1024])
def test_small_e(bits, rng):
    kp = generate_keypair(bits, rng, e=3)
    _check_key_structure(kp, bits)
    assert kp.private.p % 3 == 2
    assert kp.private.q % 3 == 2
    m = randbelow(rng, kp.public.n)
    assert decrypt_crt(encrypt(m, kp.public), kp.private) == m


@pytest.mark.parametrize("bits", [32, 64, 256, 1024])
def test_small_d_meets_wiener_bound(bits, rng):
    kp = generate_small_d_keypair(bits, rng)
    _check_key_structure(kp, bits)
    d, n = kp.private.d, kp.public.n
    assert (3 * d) ** 4 < n  # d < N^{1/4}/3
    assert d.bit_length() == wiener_bound(n).bit_length()  # as large as allowed
    p, q = kp.private.p, kp.private.q
    assert max(p, q) < 2 * min(p, q)
    m = randbelow(rng, n)
    assert decrypt(encrypt(m, kp.public), kp.private) == m


def test_small_d_above_bound(rng):
    kp = generate_small_d_keypair(256, rng, d_bits=100)
    _check_key_structure(kp, 256)
    assert kp.private.d.bit_length() == 100
    assert (3 * kp.private.d) ** 4 > kp.public.n
    with pytest.raises(ValueError, match="d_bits"):
        generate_small_d_keypair(256, rng, d_bits=300)
    with pytest.raises(ValueError, match="32 bits"):
        generate_small_d_keypair(16, rng)


def test_wiener_bound_exact():
    for n in (10**6, 3**40 + 1, 2**512 - 1):
        b = wiener_bound(n)
        assert (3 * b) ** 4 < n <= (3 * (b + 1)) ** 4


@pytest.mark.parametrize(("bits", "gap"), [(64, 8), (512, 40), (1024, 64)])
def test_close_primes(bits, gap, rng):
    kp = generate_close_primes_keypair(bits, rng, gap_bits=gap)
    _check_key_structure(kp, bits)
    p, q = kp.private.p, kp.private.q
    assert 0 < q - p < 2**gap + 10_000  # gap plus a prime gap
    with pytest.raises(ValueError, match="even"):
        generate_close_primes_keypair(65, rng, gap_bits=8)
    with pytest.raises(ValueError, match="gap_bits"):
        generate_close_primes_keypair(64, rng, gap_bits=40)


@pytest.mark.parametrize(("bits", "bound"), [(64, 200), (256, 2000), (512, 10_000)])
def test_smooth_keypair(bits, bound, rng):
    kp = generate_smooth_keypair(bits, rng, bound)
    _check_key_structure(kp, bits)
    p, q = kp.private.p, kp.private.q
    assert _remove_small_factors(p - 1, bound) == 1  # p − 1 is bound-smooth
    assert _remove_small_factors(q - 1, bound) > 1  # q − 1 is not


@pytest.mark.parametrize("bits", [32, 64, 128])
def test_safe_prime_keypair(bits, rng):
    kp = generate_safe_prime_keypair(bits, rng)
    _check_key_structure(kp, bits)
    for prime in (kp.private.p, kp.private.q):
        assert sympy.isprime((prime - 1) // 2)


# ---------------------------------------------------------------- validation


def test_keypair_validation():
    with pytest.raises(ValueError, match="distinct"):
        keypair_from_primes(61, 61, 17)
    with pytest.raises(ValueError, match="odd primes"):
        keypair_from_primes(2, 61, 17)
    with pytest.raises(ValueError, match="gcd"):
        keypair_from_primes(61, 53, 3)  # 3 | 60
    with pytest.raises(ValueError, match="1 < e"):
        keypair_from_primes(61, 53, 1)
    with pytest.raises(ValueError, match="gcd"):
        keypair_from_primes_and_d(61, 53, 4)
    with pytest.raises(ValueError, match="1 < d"):
        keypair_from_primes_and_d(61, 53, 1)


def test_generate_validation(rng):
    with pytest.raises(ValueError, match="16 bits"):
        generate_keypair(8, rng)
    with pytest.raises(ValueError, match="odd"):
        generate_keypair(64, rng, e=4)
    with pytest.raises(ValueError, match="too large"):
        generate_keypair(16, rng, e=65537)


def test_message_range(keys):
    pr = keys[64].private
    with pytest.raises(ValueError, match="message"):
        encrypt(pr.n, pr.public)
    with pytest.raises(ValueError, match="ciphertext"):
        decrypt(-1, pr)
    with pytest.raises(ValueError, match="ciphertext"):
        decrypt_crt(pr.n, pr)
