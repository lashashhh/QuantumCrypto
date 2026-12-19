"""Phase 6 acceptance tests: sifting, estimation and the BB84 pipeline (NumPy engine)."""

import math

import numpy as np
import pytest

from qcrypto.common.rng import make_rng
from qcrypto.common.stats import wilson_interval
from qcrypto.qkd.attacks.intercept_resend import InterceptResend
from qcrypto.qkd.bb84 import BB84Config, run_bb84
from qcrypto.qkd.channel import Channel
from qcrypto.qkd.estimation import estimate_qber
from qcrypto.qkd.sifting import expected_sift_fraction, sift
from qcrypto.qkd.source import coherent_source, decoy_source

# ---------------------------------------------------------------- sifting


def test_sift_known_answer():
    a = [0, 1, 0, 1, 0]
    b = [0, 0, 0, 1, 1]
    d = [True, True, False, True, True]
    assert sift(a, b, d).tolist() == [0, 3]
    with pytest.raises(ValueError, match="same shape"):
        sift([0], [0, 1], [True])


def test_expected_sift_fraction():
    assert expected_sift_fraction(0.5, 0.5) == 0.5
    assert expected_sift_fraction(0.9, 0.9) == pytest.approx(0.82)
    assert expected_sift_fraction(1.0, 0.0) == 0.0
    with pytest.raises(ValueError, match="must lie"):
        expected_sift_fraction(1.5, 0.5)


# ------------------------------------------------------------- estimation


def test_estimate_qber_counts_and_partition(rng):
    n = 1000
    alice = rng.integers(0, 2, n).astype(np.uint8)
    bob = alice.copy()
    bob[:100] ^= 1  # exactly 10 % errors
    est = estimate_qber(alice, bob, rng, sample_fraction=0.2, threshold=0.11)
    assert est.sample_size == 200
    assert est.key_positions.size == 800
    assert set(est.sample_positions) | set(est.key_positions) == set(range(n))
    assert not set(est.sample_positions) & set(est.key_positions)
    assert est.errors == int(np.sum(alice[est.sample_positions] != bob[est.sample_positions]))
    assert est.interval.low <= est.qber <= est.interval.high


def test_estimate_qber_zero_errors_and_abort(rng):
    key = np.zeros(500, dtype=np.uint8)
    est = estimate_qber(key, key, rng, sample_fraction=0.1)
    assert est.errors == 0
    assert est.qber == 0
    assert est.interval.high > 0  # Clopper-Pearson upper bound stays informative
    assert est.interval.high == pytest.approx(1 - 0.025 ** (1 / 50))
    assert not est.abort
    bad = estimate_qber(key, key ^ 1, rng, sample_fraction=0.1)
    assert bad.abort
    empty = estimate_qber(key[:0], key[:0], rng)
    assert empty.sample_size == 0
    assert empty.abort


def test_estimate_qber_validation(rng):
    with pytest.raises(ValueError, match="equal length"):
        estimate_qber([0, 1], [0], rng)
    with pytest.raises(ValueError, match="sample_fraction"):
        estimate_qber([0], [0], rng, sample_fraction=0)


# --------------------------------------------------------------- pipeline


def test_ideal_channel_no_eve_acceptance():
    """PLAN.md Phase 6: ideal channel, no Eve -> QBER = 0 and sifted fraction ~ 0.5."""
    res = run_bb84(BB84Config(200_000), make_rng(6))
    acc = res.accounting()
    assert acc["detected"] == acc["pulses"]
    assert acc["true_sifted_qber"] == 0.0
    assert acc["estimated_qber"] == 0.0
    assert not res.aborted
    ci = wilson_interval(acc["sifted"], acc["detected"], 0.999)
    assert ci.low <= 0.5 <= ci.high
    np.testing.assert_array_equal(res.alice_key, res.bob_key)
    assert acc["revealed_for_estimation"] + acc["key_after_estimation"] == acc["sifted"]


def test_pipeline_is_reproducible():
    a = run_bb84(BB84Config(5000), make_rng(11), eve=InterceptResend(0.5))
    b = run_bb84(BB84Config(5000), make_rng(11), eve=InterceptResend(0.5))
    np.testing.assert_array_equal(a.bob_bits, b.bob_bits)
    assert a.accounting() == b.accounting()


def test_biased_basis_sift_fraction():
    cfg = BB84Config(100_000, p_z_alice=0.9)
    res = run_bb84(cfg, make_rng(7))
    ci = wilson_interval(res.sifted.size, res.config.n_pulses, 0.999)
    assert ci.low <= expected_sift_fraction(0.9, 0.9) <= ci.high
    assert cfg.bob_z_probability == 0.9


@pytest.mark.parametrize("fraction", [0.0, 0.4, 1.0])
def test_intercept_resend_qber_is_quarter_fraction(fraction):
    res = run_bb84(BB84Config(60_000), make_rng(8), eve=InterceptResend(fraction))
    sifted = res.sifted
    errors = int(np.sum(res.alice_bits[sifted] != res.bob_bits[sifted]))
    ci = wilson_interval(errors, sifted.size, 0.999)
    assert ci.low <= fraction / 4 <= ci.high
    assert res.eve_record["attacked"].mean() == pytest.approx(fraction, abs=0.01)
    if fraction in (0.0, 1.0):  # QBER 0 or 1/4: far from the 0.11 threshold
        assert res.aborted == (fraction == 1.0)


def test_intercept_resend_validation():
    with pytest.raises(ValueError, match="fraction"):
        InterceptResend(1.5)


def test_misalignment_gives_e_det_qber():
    ch = Channel(e_det=0.04)
    res = run_bb84(BB84Config(100_000), make_rng(9), channel=ch)
    s = res.sifted
    for basis in (0, 1):
        idx = s[res.alice_bases[s] == basis]
        errors = int(np.sum(res.alice_bits[idx] != res.bob_bits[idx]))
        ci = wilson_interval(errors, idx.size, 0.999)
        assert ci.low <= 0.04 <= ci.high
    assert set(res.qber_by_basis()) == {"Z", "X"}


def test_lossy_coherent_channel_matches_theory():
    """Gain and QBER of a WCP over a lossy, noisy channel vs the exact model."""
    ch = Channel(distance_km=25, alpha_db_per_km=0.2, eta_det=0.2, y0=1e-4, e_det=0.02)
    mu, n = 0.5, 2_000_000
    res = run_bb84(BB84Config(n), make_rng(10), source=coherent_source(mu), channel=ch)
    eta = ch.transmittance
    gain = 1 - (1 - ch.y0) * math.exp(-eta * mu)
    ci = wilson_interval(int(res.detected.sum()), n, 0.9999)
    assert ci.low <= gain <= ci.high
    # Lo-Ma-Chen: E Q ~ e0 Y0 + e_det (1 - e^{-eta mu}); exact to O(Y0 * eta mu).
    qber_lmc = (0.5 * ch.y0 + ch.e_det * (1 - math.exp(-eta * mu))) / gain
    assert res.sifted_qber() == pytest.approx(qber_lmc, abs=0.004)


def test_decoy_source_runs_and_labels_survive():
    src = decoy_source((0.5, 0.1, 0.0), (0.7, 0.2, 0.1))
    res = run_bb84(BB84Config(50_000), make_rng(12), source=src, channel=Channel(y0=1e-3))
    vac = res.intensity_index == 2
    assert np.all(res.photons[vac] == 0)
    # Vacuum pulses are detected only through dark counts.
    assert res.detected[vac].mean() < 0.01


def test_config_validation():
    with pytest.raises(ValueError, match="n_pulses"):
        BB84Config(0)


def test_qber_by_basis_empty_is_nan():
    res = run_bb84(BB84Config(10, p_z_alice=1.0, p_z_bob=0.0), make_rng(1))
    assert res.sifted.size == 0
    assert math.isnan(res.qber_by_basis()["Z"])
    assert math.isnan(res.sifted_qber())
    assert res.aborted


# ------------------------------------------------- Phase 7: full pipeline


def test_finish_bb84_identical_final_keys():
    from qcrypto.qkd.bb84 import finish_bb84
    from qcrypto.qkd.privacy_amp import secret_key_length

    run = run_bb84(BB84Config(200_000), make_rng(21), channel=Channel(e_det=0.03))
    fin = finish_bb84(run, make_rng(22))
    assert not fin.aborted
    assert fin.verified
    assert fin.keys_match
    assert fin.cascade.success
    n = run.alice_key.size
    assert fin.alice_final.size == secret_key_length(
        n, run.estimate.interval.high, fin.cascade.leaked_bits, fin.tag_bits
    )
    assert 0 < fin.alice_final.size < n
    table = fin.accounting()
    assert table[0]["stage"] == "Pulses sent"
    assert table[-1]["bits"] == fin.alice_final.size
    assert table[4]["disclosed"] == fin.cascade.leaked_bits


def test_finish_bb84_aborted_run_gives_no_key():
    from qcrypto.qkd.bb84 import finish_bb84

    run = run_bb84(BB84Config(20_000), make_rng(23), eve=InterceptResend(1.0))
    fin = finish_bb84(run, make_rng(24))
    assert run.aborted
    assert fin.aborted
    assert fin.cascade is None
    assert fin.alice_final.size == 0
    assert fin.keys_match  # both empty
    assert fin.accounting()[-1]["bits"] == 0


def test_finish_bb84_failed_verification_and_zero_length(monkeypatch):
    import qcrypto.qkd.bb84 as bb84_mod

    run = run_bb84(BB84Config(20_000), make_rng(25), channel=Channel(e_det=0.02))
    monkeypatch.setattr(bb84_mod, "verify_keys", lambda *a, **k: False)
    fin = bb84_mod.finish_bb84(run, make_rng(26))
    assert fin.aborted
    assert not fin.verified
    assert fin.alice_final.size == 0
    assert "mismatch" in fin.accounting()[5]["note"]
    monkeypatch.undo()
    # QBER near the threshold: positive sifted key but no secret key left.
    run = run_bb84(
        BB84Config(20_000, abort_threshold=0.5), make_rng(27), channel=Channel(e_det=0.10)
    )
    fin = bb84_mod.finish_bb84(run, make_rng(28))
    assert fin.verified
    assert fin.alice_final.size == 0
