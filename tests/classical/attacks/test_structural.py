import math

import pytest

from qcrypto.classical.attacks.common_modulus import common_modulus_attack
from qcrypto.classical.attacks.hastad import hastad_broadcast
from qcrypto.classical.attacks.wiener import wiener
from qcrypto.classical.rsa import (
    encrypt,
    generate_keypair,
    generate_small_d_keypair,
    keypair_from_primes,
    wiener_bound,
)
from qcrypto.common.rng import make_rng, randbelow

# ---------------------------------------------------------------- Wiener


def test_wiener_textbook_example():
    # N = 90581 = 379 · 239, e = 17993 ⇒ d = 5 (standard worked example).
    res = wiener(17993, 90581)
    assert res.success
    assert (res.d, res.p, res.q) == (5, 379, 239)


@pytest.mark.parametrize("bits", [64, 128, 256, 512, 1024, 2048])
def test_wiener_recovers_d_below_bound(bits):
    rng = make_rng(bits)
    for _ in range(3):
        kp = generate_small_d_keypair(bits, rng)
        assert kp.private.d <= wiener_bound(kp.public.n)
        res = wiener(kp.public.e, kp.public.n)
        assert res.success
        assert res.d == kp.private.d
        assert {res.p, res.q} == {kp.private.p, kp.private.q}
        # O(log N) convergents suffice
        assert res.convergents_tried <= 2 * bits


@pytest.mark.parametrize("bits", [128, 256, 512, 1024])
def test_wiener_fails_well_above_bound(bits):
    rng = make_rng(bits + 1)
    bound_bits = bits // 4 - 1  # d < N^{1/4}/3 has about bits/4 − 1.6 bits
    for _ in range(3):
        kp = generate_small_d_keypair(bits, rng, d_bits=bound_bits + 16)
        assert kp.private.d > wiener_bound(kp.public.n)
        assert not wiener(kp.public.e, kp.public.n).success


def test_wiener_fails_on_normal_keys():
    kp = generate_keypair(512, make_rng(3))
    assert not wiener(kp.public.e, kp.public.n).success


def test_wiener_success_drops_across_bound():
    # Success is guaranteed below the bound; the attack often still works a few bits
    # above it (the bound is sufficient, not necessary), but not far above.
    rng = make_rng(11)
    bits = 256
    probe = generate_small_d_keypair(bits, rng)
    b = wiener_bound(probe.public.n).bit_length()
    rates = {}
    for offset in (0, 2, 4, 8, 12):
        wins = 0
        for _ in range(10):
            kp = generate_small_d_keypair(bits, rng, d_bits=b + offset)
            wins += wiener(kp.public.e, kp.public.n).success
        rates[offset] = wins / 10
    assert rates[12] == 0.0
    assert rates[0] >= rates[4] >= rates[12]


def test_wiener_validation():
    with pytest.raises(ValueError, match="1 < e < n"):
        wiener(1, 90581)


# ---------------------------------------------------------------- common modulus


def _shared_modulus_pair(bits, rng):
    base = generate_keypair(bits, rng)
    p, q, phi = base.private.p, base.private.q, base.private.phi
    e2 = next(e for e in (3, 5, 7, 11, 13, 17, 19, 23, 65539) if math.gcd(e, phi) == 1)
    return base, keypair_from_primes(p, q, e2)


@pytest.mark.parametrize("bits", [64, 512, 1024, 2048])
def test_common_modulus_recovers_m(bits):
    rng = make_rng(bits)
    k1, k2 = _shared_modulus_pair(bits, rng)
    n = k1.public.n
    for _ in range(5):
        m = randbelow(rng, n)
        c1, c2 = encrypt(m, k1.public), encrypt(m, k2.public)
        assert common_modulus_attack(c1, c2, k1.public.e, k2.public.e, n) == m


def test_common_modulus_special_messages():
    k1, k2 = _shared_modulus_pair(256, make_rng(5))
    n, e1, e2 = k1.public.n, k1.public.e, k2.public.e
    for m in (0, 1, n - 1, k1.private.p, 3 * k1.private.q):
        c1, c2 = encrypt(m, k1.public), encrypt(m, k2.public)
        assert common_modulus_attack(c1, c2, e1, e2, n) == m


def test_common_modulus_validation():
    with pytest.raises(ValueError, match="coprime"):
        common_modulus_attack(2, 3, 6, 9, 3233)
    with pytest.raises(ValueError, match="0 <= c < n"):
        common_modulus_attack(3233, 3, 17, 5, 3233)


# ---------------------------------------------------------------- Håstad


def _broadcast(bits, e, count, rng):
    keys = [generate_keypair(bits, rng, e=e) for _ in range(count)]
    moduli = [k.public.n for k in keys]
    return keys, moduli


@pytest.mark.parametrize("bits", [64, 512, 1024, 2048])
def test_hastad_e3_recovers_m(bits):
    rng = make_rng(bits)
    keys, moduli = _broadcast(bits, 3, 3, rng)
    m = randbelow(rng, min(moduli))
    cts = [encrypt(m, k.public) for k in keys]
    assert hastad_broadcast(cts, moduli, 3) == m


def test_hastad_e5():
    rng = make_rng(55)
    keys, moduli = _broadcast(512, 5, 5, rng)
    m = randbelow(rng, min(moduli))
    assert hastad_broadcast([encrypt(m, k.public) for k in keys], moduli, 5) == m


def test_hastad_too_few_ciphertexts_for_large_m():
    rng = make_rng(56)
    keys, moduli = _broadcast(512, 3, 2, rng)
    m = min(moduli) - 12345  # m³ ≫ N₁N₂
    assert hastad_broadcast([encrypt(m, k.public) for k in keys], moduli, 3) is None


def test_hastad_single_ciphertext_small_message():
    # Unpadded small message: m³ < N, so a plain cube root decrypts.
    kp = generate_keypair(1024, make_rng(57), e=3)
    m = int.from_bytes(b"attack at dawn", "big")
    assert hastad_broadcast([encrypt(m, kp.public)], [kp.public.n], 3) == m


def test_hastad_validation():
    with pytest.raises(ValueError, match="share the factor"):
        hastad_broadcast([1, 2], [15, 21], 3)
    with pytest.raises(ValueError, match="same, non-zero"):
        hastad_broadcast([1], [15, 22], 3)
    with pytest.raises(ValueError, match="at least 2"):
        hastad_broadcast([1], [15], 1)
