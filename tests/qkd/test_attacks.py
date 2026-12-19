"""Phase 9 attacks: intercept-resend (Z/X, Breidbart), cloners, Eve's information."""

import math

import numpy as np
import pytest

from qcrypto.common.entropy import binary_entropy
from qcrypto.common.rng import make_rng
from qcrypto.common.stats import clopper_pearson_interval
from qcrypto.qkd.attacks.cloning import (
    Cloner,
    CloningAttack,
    bob_error_rate,
    joint_table,
    ket,
    phase_covariant_cloner,
    reduced_bob,
    reduced_eve,
    universal_cloner,
)
from qcrypto.qkd.attacks.cloning import eve_information as cloner_information
from qcrypto.qkd.attacks.information import (
    breidbart_theory,
    eve_information,
    fuchs_bound,
    fuchs_threshold,
    intercept_resend_theory,
)
from qcrypto.qkd.attacks.intercept_resend import BreidbartInterceptResend, InterceptResend
from qcrypto.qkd.bb84 import BB84Config, run_bb84
from qcrypto.qkd.channel import Channel

BB84_ANGLES = (0.0, math.pi / 2, math.pi, 3 * math.pi / 2)


def _errors(run):
    s = run.sifted
    return int(np.sum(run.alice_bits[s] != run.bob_bits[s])), s.size


def _run(eve, n=200_000, seed=1, channel=None):
    return run_bb84(BB84Config(n, abort_threshold=0.5), make_rng(seed), eve=eve, channel=channel)


# --------------------------------------------------------------- intercept-resend


@pytest.mark.parametrize("p", [0.0, 0.1, 0.25, 0.5, 0.75, 1.0])
def test_intercept_resend_qber_is_p_over_4(p):
    """PLAN acceptance: QBER = p/4 inside its 99.9 % Clopper–Pearson interval."""
    k, n = _errors(_run(InterceptResend(p), seed=int(100 * p)))
    assert clopper_pearson_interval(k, n, 0.999).contains(p / 4)


@pytest.mark.parametrize("p", [0.3, 1.0])
def test_intercept_resend_information_is_p_over_2(p):
    run = _run(InterceptResend(p), seed=7)
    assert eve_information(run) == pytest.approx(p / 2, abs=0.01)


def test_breidbart_qber_information_and_guess_probability():
    """Bennett et al. (1992): Bob's error 1/4, Eve's error (2 − √2)/4, I ≈ 0.399 bit."""
    run = _run(BreidbartInterceptResend(), seed=8)
    k, n = _errors(run)
    assert clopper_pearson_interval(k, n, 0.999).contains(0.25)
    s = run.sifted
    eve_err = np.mean(run.eve_record["eve_bits"][s] != run.alice_bits[s])
    assert eve_err == pytest.approx((2 - math.sqrt(2)) / 4, abs=0.005)
    assert eve_information(run) == pytest.approx(breidbart_theory().information, abs=0.01)
    assert breidbart_theory().information == pytest.approx(0.399, abs=5e-4)
    assert breidbart_theory().qber == intercept_resend_theory().qber == 0.25


def test_breidbart_guesses_better_but_learns_less_than_zx():
    """Breidbart maximises the guessing probability, Z/X the information (Bennett 1992)."""
    zx = _run(InterceptResend(), seed=9)
    bb = _run(BreidbartInterceptResend(), seed=9)

    def guess(run):
        s = run.sifted
        return np.mean(run.eve_record["eve_bits"][s] == run.alice_bits[s])

    assert guess(bb) > guess(zx) + 0.08  # 0.854 vs 0.75
    assert eve_information(bb) < eve_information(zx) - 0.08  # 0.399 vs 0.5


def test_attack_fraction_validation():
    for cls in (InterceptResend, BreidbartInterceptResend):
        with pytest.raises(ValueError, match="fraction"):
            cls(1.5)


# --------------------------------------------------------------- cloners (exact)


def test_universal_cloner_fidelity_is_five_sixths_for_every_state(rng):
    """Bužek–Hillery: F = 5/6 for all inputs (whole Bloch sphere), both copies."""
    c = universal_cloner()
    for _ in range(20):
        v = rng.normal(size=2) + 1j * rng.normal(size=2)
        psi = v / np.linalg.norm(v)
        rho = np.outer(c.apply(psi), c.apply(psi).conj()).reshape(2, 4, 2, 4)
        rb = np.einsum("ikjk->ij", rho)
        re = np.einsum("ikjk->ij", np.einsum("kikj->ij", rho).reshape(2, 2, 2, 2))
        for r in (rb, re):
            assert np.real(psi.conj() @ r @ psi) == pytest.approx(5 / 6, abs=1e-12)


def test_universal_cloner_shrinks_bloch_vector_by_two_thirds():
    """Bužek–Hillery eq. 3.23: ⟨σ_j⟩_out = (2/3)⟨σ_j⟩_in."""
    z = np.diag([1.0, -1.0])
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    for theta in (0.0, 0.7, 2.0):
        rb = reduced_bob(universal_cloner(), theta)
        assert np.real(np.trace(rb @ z)) == pytest.approx(2 / 3 * math.cos(theta), abs=1e-12)
        assert np.real(np.trace(rb @ x)) == pytest.approx(2 / 3 * math.sin(theta), abs=1e-12)


def test_phase_covariant_fidelity_on_xz_circle():
    """Bruß et al. eq. 34: F = 1/2 + 1/√8 ≈ 0.854 for every real state (x–z circle)."""
    c = phase_covariant_cloner()
    for theta in np.linspace(0, 2 * math.pi, 13):
        k = ket(theta)
        for r in (reduced_bob(c, theta), reduced_eve(c, theta, with_ancilla=False)):
            assert np.real(k.conj() @ r @ k) == pytest.approx(0.5 + 1 / math.sqrt(8), abs=1e-12)
    # Off the circle it is worse than the universal cloner's 5/6 somewhere (not universal).
    psi = np.array([1, 1j]) / math.sqrt(2)
    out = c.apply(psi)
    rb = np.einsum("ikjk->ij", np.outer(out, out.conj()).reshape(2, 4, 2, 4))
    assert np.real(psi.conj() @ rb @ psi) < 5 / 6


@pytest.mark.parametrize("make", [universal_cloner, phase_covariant_cloner])
def test_bob_state_is_diagonal_in_alices_basis(make):
    """Justifies sampling Bob's state as |θ⟩ or |θ + π⟩ (module docstring)."""
    c = make()
    for theta in BB84_ANGLES:
        rb = reduced_bob(c, theta)
        assert abs(ket(theta + math.pi).conj() @ rb @ ket(theta)) < 1e-12
        # In the conjugate basis Bob's outcome is uniform.
        k = ket(theta + math.pi / 2)
        assert np.real(k.conj() @ rb @ k) == pytest.approx(0.5, abs=1e-12)


@pytest.mark.parametrize("make", [universal_cloner, phase_covariant_cloner])
def test_joint_tables_are_distributions(make):
    for how in ("clone", "helstrom"):
        t = joint_table(make(), how)
        assert np.all(t >= -1e-12)
        np.testing.assert_allclose(t.sum(axis=(2, 3)), 1.0, atol=1e-12)


def test_cloner_errors_and_information_exact():
    u, pc = universal_cloner(), phase_covariant_cloner()
    assert bob_error_rate(u) == pytest.approx(1 / 6, abs=1e-12)
    assert bob_error_rate(pc) == pytest.approx(0.5 - 1 / math.sqrt(8), abs=1e-12)
    assert cloner_information(u) == pytest.approx(1 - binary_entropy(1 / 6), abs=1e-12)
    assert cloner_information(pc) == pytest.approx(1 - binary_entropy(bob_error_rate(pc)))


def test_no_eve_measurement_beats_the_fuchs_bound():
    """Fuchs et al. bound the information of any individual attack; the optimal
    phase-covariant cloner attains it (Bruß et al. §IV)."""
    for c in (universal_cloner(), phase_covariant_cloner()):
        d = bob_error_rate(c)
        for how in ("clone", "helstrom"):
            assert cloner_information(c, how) <= fuchs_bound(d) + 1e-12
    pc = phase_covariant_cloner()
    assert cloner_information(pc) == pytest.approx(fuchs_bound(bob_error_rate(pc)), abs=1e-12)


def test_fuchs_bound_values():
    """Fuchs et al. eqs. 65, 74–76."""
    assert fuchs_bound(0.0) == 0.0
    assert fuchs_bound(0.5) == pytest.approx(1.0)
    d = fuchs_threshold()
    assert d == pytest.approx(0.146447, abs=1e-6)
    assert fuchs_bound(d) == pytest.approx(1 - binary_entropy(d), abs=1e-12)  # I_AB = I_AE
    arr = fuchs_bound(np.array([0.05, 0.1]))
    assert arr.shape == (2,)
    assert np.all(np.diff(arr) > 0)
    # Small D: I ≈ 2D/ln 2 (eq. 65 says I ≈ 2D in nats).
    assert fuchs_bound(1e-6) == pytest.approx(2e-6 / math.log(2), rel=0.01)
    with pytest.raises(ValueError, match="disturbance"):
        fuchs_bound(0.6)


def test_cloner_validation():
    with pytest.raises(ValueError, match="isometry"):
        Cloner("bad", np.zeros((8, 2), dtype=complex))
    with pytest.raises(ValueError, match="fraction"):
        CloningAttack(universal_cloner(), fraction=-0.1)
    with pytest.raises(ValueError, match="Eve measurement"):
        CloningAttack(universal_cloner(), measurement="pgm")
    with pytest.raises(ValueError, match="Eve measurement"):
        joint_table(universal_cloner(), "pgm")


# --------------------------------------------------------------- cloners (simulated)


@pytest.mark.parametrize(
    ("make", "qber"),
    [(universal_cloner, 1 / 6), (phase_covariant_cloner, 0.5 - 1 / math.sqrt(8))],
)
def test_simulated_cloning_attack_reproduces_qber_and_information(make, qber):
    """PLAN acceptance: QBER ≈ 1/6 (universal) and ≈ 14.6 % (phase-covariant)."""
    c = make()
    run = _run(CloningAttack(c), seed=11)
    k, n = _errors(run)
    assert clopper_pearson_interval(k, n, 0.999).contains(qber)
    assert eve_information(run) == pytest.approx(cloner_information(c), abs=0.01)
    for basis_qber in run.qber_by_basis().values():
        assert basis_qber == pytest.approx(qber, abs=0.01)


def test_cloning_attack_partial_fraction_and_multiphoton_untouched():
    from qcrypto.qkd.source import coherent_source

    c = phase_covariant_cloner()
    run = _run(CloningAttack(c, fraction=0.5), seed=12)
    assert run.sifted_qber() == pytest.approx(0.5 * bob_error_rate(c), abs=0.005)
    assert eve_information(run) == pytest.approx(0.5 * cloner_information(c), abs=0.01)
    wcp = run_bb84(
        BB84Config(100_000, abort_threshold=0.5),
        make_rng(13),
        source=coherent_source(1.0),
        eve=CloningAttack(c),
    )
    att = wcp.eve_record["attacked"]
    assert np.all(wcp.photons[att] == 1)
    assert np.all(~att[wcp.photons != 1])


def test_cloning_attack_with_lossy_noisy_channel_adds_errors():
    """Channel effects act after Eve: QBER ≈ F·e_det + (1 − F)(1 − e_det)."""
    c = universal_cloner()
    run = _run(CloningAttack(c), seed=14, channel=Channel(e_det=0.05, eta_det=0.5))
    f = 5 / 6
    assert run.sifted_qber() == pytest.approx(f * 0.05 + (1 - f) * 0.95, abs=0.006)


def test_eve_information_without_attack_is_zero():
    run = _run(None, n=10_000, seed=15)
    assert eve_information(run) == 0.0
    noattack = _run(InterceptResend(0.0), n=20_000, seed=16)
    assert eve_information(noattack) == pytest.approx(0.0, abs=1e-3)


def test_eve_information_needs_sifted_bits():
    dark = _run(InterceptResend(), n=1000, seed=17, channel=Channel(eta_det=0.0))
    with pytest.raises(ValueError, match="no sifted bits"):
        eve_information(dark)


def test_simulated_bob_eve_correlation_matches_the_joint_distribution():
    """Bob and Eve are sampled jointly: for the universal cloner they are never both
    wrong, so I(B:E) = 0.082 (independent sampling would give 0.148)."""
    from qcrypto.common.entropy import empirical_mutual_information
    from qcrypto.qkd.attacks.cloning import bob_eve_information

    c = universal_cloner()
    run = _run(CloningAttack(c), n=300_000, seed=18)
    s = run.sifted
    bob, eve, alice = run.bob_bits[s], run.eve_record["eve_bits"][s], run.alice_bits[s]
    assert np.sum((bob != alice) & (eve != alice)) == 0
    est = empirical_mutual_information(bob.astype(np.int64), eve.astype(np.int64))
    assert bob_eve_information(c) == pytest.approx(0.0817, abs=1e-4)
    assert est == pytest.approx(bob_eve_information(c), abs=0.01)
