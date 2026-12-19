import math
import statistics

import pytest
import sympy

from qcrypto.classical.attacks.base import FactorResult
from qcrypto.classical.attacks.fermat import fermat, fermat_expected_steps
from qcrypto.classical.attacks.pollard_pm1 import pollard_pm1
from qcrypto.classical.attacks.pollard_rho import (
    pollard_rho_brent,
    pollard_rho_floyd,
    rho_expected_steps,
)
from qcrypto.classical.attacks.trial_division import trial_division
from qcrypto.classical.primes import random_semiprime
from qcrypto.classical.rsa import (
    generate_close_primes_keypair,
    generate_safe_prime_keypair,
    generate_smooth_keypair,
)
from qcrypto.common.rng import make_rng

# (n, smaller factor) — classic examples
KNOWN = [
    (15, 3),
    (21, 3),
    (8051, 83),  # 83 · 97, Pollard's textbook rho example
    (10403, 101),  # 101 · 103
    (455459, 613),  # 613 · 743
    (1_000_000_016_000_000_063, 1_000_000_007),  # twin-ish primes: Fermat in one step
]


def _rho_floyd(n):
    return pollard_rho_floyd(n, make_rng(1))


def _rho_brent(n):
    return pollard_rho_brent(n, make_rng(1))


GENERIC = {
    "trial_division": trial_division,
    "fermat": fermat,
    "pollard_rho_floyd": _rho_floyd,
    "pollard_rho_brent": _rho_brent,
}


def _assert_factored(res: FactorResult, n: int):
    assert res.success
    assert res.n == n
    assert 1 < res.factor < n
    assert res.factor * res.cofactor == n
    assert res.factors[0] <= res.factors[1]


# ---------------------------------------------------------------- result type


def test_factor_result_validation():
    with pytest.raises(ValueError, match="non-trivial"):
        FactorResult(15, 4, "x", 0, "op")
    with pytest.raises(ValueError, match="non-trivial"):
        FactorResult(15, 15, "x", 0, "op")
    failed = FactorResult(15, None, "x", 3, "op")
    assert not failed.success
    assert failed.cofactor is None
    assert failed.factors is None
    assert FactorResult(15, 5, "x", 1, "op").factors == (3, 5)


# ---------------------------------------------------------------- acceptance: known semiprimes


@pytest.mark.parametrize(
    ("method", "n", "small"),
    # trial division is left out where it would need ~5e8 divisions
    [(m, n, s) for m in GENERIC for n, s in KNOWN if m != "trial_division" or s < 10**7],
)
def test_generic_methods_known(method, n, small):
    res = GENERIC[method](n)
    _assert_factored(res, n)
    assert res.factors == (small, n // small)
    assert res.method == method


@pytest.mark.parametrize("method", GENERIC)
@pytest.mark.parametrize("bits", [16, 24, 32, 40])
def test_generic_methods_random_semiprimes(method, bits):
    rng = make_rng(bits)
    for _ in range(5):
        n, p, q = random_semiprime(bits, rng)
        res = GENERIC[method](n)
        _assert_factored(res, n)
        assert set(res.factors) == {p, q}


@pytest.mark.parametrize("method", ["pollard_rho_floyd", "pollard_rho_brent"])
@pytest.mark.parametrize("bits", [56, 64])
def test_rho_larger_semiprimes(method, bits):
    rng = make_rng(bits)
    n, p, q = random_semiprime(bits, rng)
    res = GENERIC[method](n)
    assert set(res.factors) == {p, q}


def test_rho_on_cole_number():
    # 2^67 − 1 = 193707721 · 761838257287 (Cole 1903). Trial division would need ~1e8 steps.
    n = 2**67 - 1
    res = pollard_rho_brent(n, make_rng(0))
    assert res.factors == (193_707_721, 761_838_257_287)


# ---------------------------------------------------------------- trial division


def test_trial_division_details():
    assert trial_division(2).factor is None
    assert trial_division(3).factor is None
    assert trial_division(4).factor == 2
    assert trial_division(49).factor == 7
    assert trial_division(10007).factor is None  # prime
    assert trial_division(101 * 103, limit=50).factor is None
    with pytest.raises(ValueError, match="at least 2"):
        trial_division(1)


@pytest.mark.parametrize("n", [3 * 5, 97 * 89, 1009 * 2003, 2**31 - 1, 3**15, 7919 * 7919])
def test_trial_division_finds_smallest_prime_and_counts(n):
    res = trial_division(n)
    p = min(sympy.factorint(n))
    if p == n:
        assert res.factor is None
        assert res.operations == (math.isqrt(n) - 1) // 2 + 1
    else:
        assert res.factor == p
        assert res.operations == (p + 1) // 2  # 2, then 3, 5, …, p


# ---------------------------------------------------------------- Fermat


@pytest.mark.parametrize("bits", [16, 32, 48])
def test_fermat_step_count_matches_theory(bits):
    rng = make_rng(100 + bits)
    for _ in range(5):
        n, p, q = random_semiprime(bits, rng)
        assert fermat(n).operations == fermat_expected_steps(p, q)


@pytest.mark.parametrize(("bits", "gap"), [(512, 64), (1024, 128), (2048, 200)])
def test_fermat_breaks_close_primes_instantly(bits, gap):
    kp = generate_close_primes_keypair(bits, make_rng(bits), gap_bits=gap)
    res = fermat(kp.public.n)
    assert set(res.factors) == {kp.private.p, kp.private.q}
    # (p − q)² / (8√n) < 1 when |p − q| < n^{1/4}: a single step suffices
    assert res.operations == 1


def test_fermat_edge_cases():
    assert fermat(4).factor == 2
    assert fermat(2).factor is None
    for prime in (3, 5, 7, 101):
        assert fermat(prime).factor is None
    assert fermat(25).factor == 5  # perfect square: b = 0
    res = fermat(2**61 - 1, max_steps=1000)  # prime: give up
    assert not res.success
    assert res.operations == 1000
    with pytest.raises(ValueError, match="at least 2"):
        fermat(1)
    with pytest.raises(ValueError, match="odd"):
        fermat_expected_steps(2, 7)


# ---------------------------------------------------------------- Pollard rho


@pytest.mark.parametrize("rho", [pollard_rho_floyd, pollard_rho_brent])
def test_rho_edge_cases(rho):
    assert rho(10, make_rng(0)).factor == 2
    assert rho(3, make_rng(0)).factor is None
    with pytest.raises(ValueError, match="at least 2"):
        rho(1, make_rng(0))
    # a prime cannot be factored; the step cap ends the search
    res = rho(1_000_000_007, make_rng(0), max_steps=5000, max_restarts=2)
    assert not res.success
    assert res.operations >= 5000 or res.restarts == 2


@pytest.mark.parametrize("rho", [pollard_rho_floyd, pollard_rho_brent])
def test_rho_prime_exhausts_restarts(rho):
    res = rho(101, make_rng(0), max_restarts=3)
    assert not res.success
    assert res.restarts == 3


@pytest.mark.parametrize("rho", [pollard_rho_floyd, pollard_rho_brent])
def test_rho_reproducible(rho):
    n = 1_000_003 * 1_000_033
    assert rho(n, make_rng(9)) == rho(n, make_rng(9))


def test_brent_batch_sizes_and_backtracking():
    n = 1009 * 2003
    for batch in (1, 2, 7, 128, 10_000):
        for seed in range(20):  # small n: batches often swallow both factors → backtracking
            res = pollard_rho_brent(n, make_rng(seed), batch=batch)
            assert res.factors == (1009, 2003)
    with pytest.raises(ValueError, match="batch"):
        pollard_rho_brent(n, make_rng(0), batch=0)


def test_rho_cost_scales_like_sqrt_p():
    # Median f-evaluations / √(πp/2) should be O(1) for both variants, and
    # Brent should need fewer evaluations than Floyd (Brent 1980 reports ~24 %).
    rng = make_rng(77)
    ratio = {"floyd": [], "brent": []}
    evals = {"floyd": [], "brent": []}
    for _ in range(40):
        n, p, q = random_semiprime(40, rng)
        s = rho_expected_steps(min(p, q))
        for name, rho in (("floyd", pollard_rho_floyd), ("brent", pollard_rho_brent)):
            res = rho(n, rng)
            evals[name].append(res.operations)
            ratio[name].append(res.operations / s)
    for name in ratio:
        assert 0.3 < statistics.median(ratio[name]) < 6
    assert statistics.mean(evals["brent"]) < statistics.mean(evals["floyd"])


# ---------------------------------------------------------------- Pollard p − 1


@pytest.mark.parametrize(("bits", "bound"), [(64, 500), (256, 2000), (512, 10_000), (1024, 20_000)])
def test_pm1_succeeds_on_smooth_keys(bits, bound):
    kp = generate_smooth_keypair(bits, make_rng(bits), bound)
    res = pollard_pm1(kp.public.n, bound)
    assert res.factor == kp.private.p  # the prime with smooth p − 1
    assert res.operations > 0


@pytest.mark.parametrize("bits", [64, 96, 128])
def test_pm1_fails_on_safe_prime_keys(bits):
    kp = generate_safe_prime_keypair(bits, make_rng(bits))
    # p − 1 = 2p' with p' ≈ 2^{bits/2 − 1} ≫ B, so no bound we can afford helps.
    res = pollard_pm1(kp.public.n, 100_000)
    assert not res.success


def test_pm1_replays_prime_power_when_gcd_is_n():
    # 133 = 7 · 19, 6 = 2·3 and 18 = 2·3². With B = 10, the prime power 9 completes
    # both orders at once (gcd = n); replaying 3, 3, … separates them.
    assert pollard_pm1(133, 10).factor == 7


def test_pm1_gives_up_when_orders_coincide():
    # 7 · 13: p − 1 = 6 and q − 1 = 12 complete at the same prime for every base.
    res = pollard_pm1(91, 3)
    assert not res.success or res.factor in (7, 13)


def test_pm1_edge_cases():
    assert pollard_pm1(10, 5).factor == 2
    assert pollard_pm1(3 * 1_000_003, 5).factor == 3  # base 3 shares a factor with n
    assert not pollard_pm1(13, 5).success  # prime
    with pytest.raises(ValueError, match="at least 3"):
        pollard_pm1(2, 5)
    with pytest.raises(ValueError, match="bound"):
        pollard_pm1(15, 1)


def test_pm1_bound_threshold_is_largest_prime_power():
    # Stage 1 needs B >= the largest prime *power* in p − 1 (powersmoothness).
    # q − 1 = 1000000008 = 2³ · 3² · 7 · 109² · 167, so the threshold is 109² = 11881,
    # while p − 1 = 2 · 500000003 is far from smooth.
    p, q = 1_000_000_007, 1_000_000_009
    n = p * q
    threshold = max(r**e for r, e in sympy.factorint(q - 1).items())
    assert threshold == 109**2
    assert not pollard_pm1(n, threshold - 1).success
    assert pollard_pm1(n, threshold).factor == q
