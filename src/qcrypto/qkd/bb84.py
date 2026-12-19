"""BB84 protocol driver (vectorised NumPy engine): preparation to parameter estimation.

Steps (PLAN.md B1). :func:`run_bb84` performs 1–6; :func:`finish_bb84` performs 7–10:

1. Alice draws uniform key bits and bases (``P(Z) = p_z_alice``).
2. The source emits each pulse (photon number, intensity label); all photons of a
   pulse carry the BB84 state ``θ = π·b + (π/2)·β`` (:mod:`qcrypto.qkd.encoding`).
3. An optional Eve acts on ``(photons, θ)`` before the fibre.
4. Bob picks bases (``P(Z) = p_z_bob``) and the channel model samples his two
   detectors (:mod:`qcrypto.qkd.channel`: loss, Born-rule routing, misalignment,
   dark counts, random bit for double clicks).
5. Sifting keeps detected pulses with matching bases.
6. A random sample of the sifted key is revealed to estimate the QBER; the
   protocol aborts if the estimate exceeds the threshold.
7. Cascade reconciles Bob's key; every disclosed parity counts as leakage
   (:mod:`qcrypto.qkd.cascade`).
8. Error verification: ``t``-bit Toeplitz hashes are compared; a mismatch aborts.
9. Privacy amplification: a random Toeplitz matrix compresses both keys to
   ``ℓ = ⌊n(1 − h(Q_ph)) − leak_EC − t⌋`` bits (:mod:`qcrypto.qkd.privacy_amp`).
10. Output: final keys, equality check and the accounting table.

Measurement outcomes are sampled from the exact Born probabilities (closed form
for these real single-qubit states), so the engine scales to ``10⁷``–``10⁸``
pulses. A gate-level Qiskit version of the same protocol is used only in the
tests, as a statistical cross-check.

References
----------
C. H. Bennett & G. Brassard, Theor. Comput. Sci. 560 (2014), 7–11 (BB84).
H.-K. Lo, X. Ma & K. Chen, Phys. Rev. Lett. 94 (2005), 230504 (channel model).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from qcrypto.common.bits import random_bits
from qcrypto.qkd.cascade import CascadeResult, cascade
from qcrypto.qkd.channel import Channel, detect, resolve_clicks
from qcrypto.qkd.encoding import state_angle
from qcrypto.qkd.estimation import DEFAULT_ABORT_THRESHOLD, QberEstimate, estimate_qber
from qcrypto.qkd.privacy_amp import (
    random_toeplitz_seed,
    secret_key_length,
    toeplitz_hash,
    verify_keys,
)
from qcrypto.qkd.sifting import sift
from qcrypto.qkd.source import Source, single_photon_source

__all__ = ["BB84Config", "BB84Final", "BB84Result", "Eavesdropper", "finish_bb84", "run_bb84"]

#: Eve: ``(photons, theta, rng) -> (photons, theta, record)``.
Eavesdropper = Callable[
    [NDArray[np.int64], NDArray[np.float64], np.random.Generator],
    tuple[NDArray[np.int64], NDArray[np.float64], dict[str, NDArray]],
]


@dataclass(frozen=True)
class BB84Config:
    """Protocol parameters.

    Attributes
    ----------
    n_pulses
        Number of pulses Alice sends.
    p_z_alice, p_z_bob
        Probabilities of choosing the Z basis (``p_z_bob=None``: same as Alice).
    sample_fraction
        Fraction of the sifted key revealed for QBER estimation.
    abort_threshold
        Abort if the estimated QBER exceeds this.
    confidence
        Confidence level of the QBER interval.
    """

    n_pulses: int
    p_z_alice: float = 0.5
    p_z_bob: float | None = None
    sample_fraction: float = 0.1
    abort_threshold: float = DEFAULT_ABORT_THRESHOLD
    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Validate the parameters."""
        if self.n_pulses < 1:
            msg = f"n_pulses must be >= 1, got {self.n_pulses}"
            raise ValueError(msg)

    @property
    def bob_z_probability(self) -> float:
        """Bob's ``P(Z)``."""
        return self.p_z_alice if self.p_z_bob is None else self.p_z_bob


@dataclass(frozen=True)
class BB84Result:
    """Everything one protocol run produced (all arrays indexed by pulse unless noted)."""

    config: BB84Config
    alice_bits: NDArray[np.uint8]
    alice_bases: NDArray[np.uint8]
    photons: NDArray[np.int64]
    intensity_index: NDArray[np.int64]
    bob_bases: NDArray[np.uint8]
    detected: NDArray[np.bool_]
    double_click: NDArray[np.bool_]
    bob_bits: NDArray[np.uint8]
    sifted: NDArray[np.int64]
    estimate: QberEstimate
    eve_record: dict[str, NDArray] = field(default_factory=dict)

    @property
    def key_pulses(self) -> NDArray[np.int64]:
        """Pulse indices of the key kept after estimation."""
        return self.sifted[self.estimate.key_positions]

    @property
    def alice_key(self) -> NDArray[np.uint8]:
        """Alice's key after estimation."""
        return self.alice_bits[self.key_pulses]

    @property
    def bob_key(self) -> NDArray[np.uint8]:
        """Bob's key after estimation (still contains errors)."""
        return self.bob_bits[self.key_pulses]

    @property
    def aborted(self) -> bool:
        """True if parameter estimation aborted the protocol."""
        return self.estimate.abort

    def sifted_qber(self) -> float:
        """Return the true QBER of the whole sifted key (known only to the simulation)."""
        if self.sifted.size == 0:
            return float("nan")
        return float(np.mean(self.alice_bits[self.sifted] != self.bob_bits[self.sifted]))

    def qber_by_basis(self) -> dict[str, float]:
        """Return the true sifted QBER in the Z and X bases separately."""
        out = {}
        for name, basis in (("Z", 0), ("X", 1)):
            idx = self.sifted[self.alice_bases[self.sifted] == basis]
            out[name] = (
                float(np.mean(self.alice_bits[idx] != self.bob_bits[idx])) if idx.size else np.nan
            )
        return out

    def accounting(self) -> dict[str, int | float]:
        """Return the counts at each stage (the start of E7's accounting table)."""
        n = self.config.n_pulses
        return {
            "pulses": n,
            "detected": int(self.detected.sum()),
            "double_clicks": int(self.double_click.sum()),
            "sifted": int(self.sifted.size),
            "revealed_for_estimation": self.estimate.sample_size,
            "key_after_estimation": int(self.estimate.key_positions.size),
            "detection_rate": float(self.detected.mean()),
            "sift_fraction": float(self.sifted.size / max(1, int(self.detected.sum()))),
            "estimated_qber": self.estimate.qber,
            "true_sifted_qber": self.sifted_qber(),
            "aborted": self.aborted,
        }


def run_bb84(
    config: BB84Config,
    rng: np.random.Generator,
    *,
    source: Source | None = None,
    channel: Channel | None = None,
    eve: Eavesdropper | None = None,
) -> BB84Result:
    """Run BB84 from preparation to parameter estimation.

    Parameters
    ----------
    config
        Protocol parameters.
    rng
        Seeded generator; the only source of randomness.
    source
        Photon source (default: ideal single photons).
    channel
        Channel and detectors (default: ideal).
    eve
        Optional eavesdropper acting before the fibre. If her record contains a
        boolean ``"bypass_fibre"`` mask, those pulses skip the fibre loss (she has
        replaced it by a lossless line) and meet only Bob's detector efficiency.

    Returns
    -------
    BB84Result
        All per-pulse data, the sifted indices and the QBER estimate.

    References
    ----------
    Bennett & Brassard (1984/2014); Lo, Ma & Chen (2005).
    """
    source = single_photon_source() if source is None else source
    channel = Channel() if channel is None else channel
    n = config.n_pulses
    alice_bits = random_bits(rng, n)
    alice_bases = random_bits(rng, n, p_one=1 - config.p_z_alice)
    emission = source.emit(n, rng)
    photons = emission.photons
    theta = state_angle(alice_bits, alice_bases)
    record: dict[str, NDArray] = {}
    if eve is not None:
        photons, theta, record = eve(photons, theta, rng)
    bob_bases = random_bits(rng, n, p_one=1 - config.bob_z_probability)
    clicks = detect(photons, theta, bob_bases, channel, rng, record.get("bypass_fibre"))
    detected, bob_bits = resolve_clicks(clicks, rng)
    sifted = sift(alice_bases, bob_bases, detected)
    estimate = estimate_qber(
        alice_bits[sifted],
        bob_bits[sifted],
        rng,
        sample_fraction=config.sample_fraction,
        confidence=config.confidence,
        threshold=config.abort_threshold,
    )
    return BB84Result(
        config=config,
        alice_bits=alice_bits,
        alice_bases=alice_bases,
        photons=emission.photons,
        intensity_index=emission.intensity_index,
        bob_bases=bob_bases,
        detected=detected,
        double_click=clicks.click0 & clicks.click1,
        bob_bits=bob_bits,
        sifted=sifted,
        estimate=estimate,
        eve_record=record,
    )


@dataclass(frozen=True)
class BB84Final:
    """Result of error correction, verification and privacy amplification.

    Attributes
    ----------
    run
        The :class:`BB84Result` it continues.
    cascade
        Cascade outcome (``None`` if the run had aborted).
    verified
        Whether the verification hashes agreed.
    tag_bits
        Verification hash length ``t``.
    phase_error_bound
        ``Q_ph`` used for the key length (upper end of the QBER interval).
    alice_final, bob_final
        Final keys (empty if aborted or ``ℓ = 0``).
    """

    run: BB84Result
    cascade: CascadeResult | None
    verified: bool
    tag_bits: int
    phase_error_bound: float
    alice_final: NDArray[np.uint8]
    bob_final: NDArray[np.uint8]

    @property
    def aborted(self) -> bool:
        """True if estimation or verification aborted the protocol."""
        return self.run.aborted or not self.verified

    @property
    def keys_match(self) -> bool:
        """True if Alice's and Bob's final keys are identical."""
        return bool(np.array_equal(self.alice_final, self.bob_final))

    def accounting(self) -> list[dict[str, object]]:
        """Return the stage-by-stage table (E7): bits, and what was disclosed at each step."""
        acc = self.run.accounting()
        n_key = int(acc["key_after_estimation"])
        leak = self.cascade.leaked_bits if self.cascade is not None else 0
        rows: list[dict[str, object]] = [
            {"stage": "Pulses sent", "bits": acc["pulses"], "disclosed": 0, "note": ""},
            {
                "stage": "Detected",
                "bits": acc["detected"],
                "disclosed": 0,
                "note": f"{acc['double_clicks']} double clicks (random bit)",
            },
            {
                "stage": "Sifted",
                "bits": acc["sifted"],
                "disclosed": 0,
                "note": f"bases announced; fraction {acc['sift_fraction']:.3f} of detections",
            },
            {
                "stage": "After estimation",
                "bits": n_key,
                "disclosed": acc["revealed_for_estimation"],
                "note": f"QBER estimate {acc['estimated_qber']:.4f} "
                f"(upper {self.run.estimate.interval.high:.4f})",
            },
        ]
        if self.cascade is not None:
            c = self.cascade
            rows.append(
                {
                    "stage": "After error correction (Cascade)",
                    "bits": n_key,
                    "disclosed": leak,
                    "note": f"{c.initial_errors} errors, {c.residual_errors} left; "
                    f"f = {c.efficiency():.3f}",
                }
            )
            rows.append(
                {
                    "stage": "After verification",
                    "bits": n_key,
                    "disclosed": self.tag_bits,
                    "note": "hashes agree" if self.verified else "hash mismatch: abort",
                }
            )
        rows.append(
            {
                "stage": "Final key (privacy amplification)",
                "bits": int(self.alice_final.size),
                "disclosed": 0,
                "note": f"Q_ph = {self.phase_error_bound:.4f}; keys match: {self.keys_match}",
            }
        )
        return rows


def finish_bb84(
    run: BB84Result,
    rng: np.random.Generator,
    *,
    tag_bits: int = 64,
    passes: int = 4,
) -> BB84Final:
    """Error correction, verification and privacy amplification (PLAN.md B1, steps 7–10).

    Parameters
    ----------
    run
        Output of :func:`run_bb84`.
    rng
        Seeded generator (Cascade permutations, hash seeds).
    tag_bits
        Verification hash length ``t``.
    passes
        Cascade passes.

    Returns
    -------
    BB84Final
        Final keys and the accounting table.

    References
    ----------
    Brassard & Salvail (1993); Bennett, Brassard, Crépeau & Maurer (1995);
    Shor & Preskill (2000).
    """
    empty = np.zeros(0, dtype=np.uint8)
    q_ph = run.estimate.interval.high
    if run.aborted:
        return BB84Final(run, None, False, tag_bits, q_ph, empty, empty)
    alice, bob = run.alice_key, run.bob_key
    ec = cascade(alice, bob, run.estimate.qber, rng, passes=passes)
    verified = verify_keys(alice, ec.corrected, rng, tag_bits)
    if not verified:
        return BB84Final(run, ec, False, tag_bits, q_ph, empty, empty)
    ell = secret_key_length(alice.size, q_ph, ec.leaked_bits, tag_bits)
    if ell == 0:
        return BB84Final(run, ec, True, tag_bits, q_ph, empty, empty)
    seed = random_toeplitz_seed(rng, alice.size, ell)
    return BB84Final(
        run,
        ec,
        True,
        tag_bits,
        q_ph,
        toeplitz_hash(alice, seed, ell),
        toeplitz_hash(ec.corrected, seed, ell),
    )
