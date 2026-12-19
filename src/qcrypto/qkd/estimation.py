"""Parameter estimation: reveal a random sample of the sifted key and estimate the QBER.

Alice and Bob publicly compare a uniformly random subset of ``k`` sifted bits.
With ``e`` disagreements the estimate is ``Q̂ = e/k``, reported with an exact
(Clopper–Pearson) confidence interval, which stays meaningful at ``e = 0``. The
revealed bits are discarded; the rest is the key that error correction
(Phase 7) works on. The protocol aborts if ``Q̂`` exceeds a threshold; the
default 11 % is the single-photon Shor–Preskill limit, which Phase 8 checks.

Sampling without replacement from a fixed key is hypergeometric; the binomial
interval used here is the usual approximation and is conservative when ``k`` is a
small fraction of the key (finite-key treatments are the subject of B5).

References
----------
C. J. Clopper & E. S. Pearson, Biometrika 26(4) (1934), 404–413.
C. H. Bennett & G. Brassard, Theor. Comput. Sci. 560 (2014), 7–11 (BB84 error check).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qcrypto.common.bits import as_bit_array
from qcrypto.common.stats import ProportionInterval, clopper_pearson_interval

__all__ = ["DEFAULT_ABORT_THRESHOLD", "QberEstimate", "estimate_qber"]

#: Abort threshold on the estimated QBER (single-photon BB84 limit, ≈ 11 %).
DEFAULT_ABORT_THRESHOLD = 0.11


@dataclass(frozen=True)
class QberEstimate:
    """Result of revealing a random sample of the sifted key.

    Attributes
    ----------
    sample_positions, key_positions
        Positions (within the sifted key) revealed and kept.
    errors, sample_size
        Disagreements in the sample and its size.
    interval
        Point estimate ``Q̂ = errors/sample_size`` with its Clopper–Pearson interval.
    threshold
        Abort threshold used.
    """

    sample_positions: NDArray[np.int64]
    key_positions: NDArray[np.int64]
    errors: int
    sample_size: int
    interval: ProportionInterval
    threshold: float

    @property
    def qber(self) -> float:
        """Point estimate ``Q̂``."""
        return self.interval.estimate

    @property
    def abort(self) -> bool:
        """True if ``Q̂`` exceeds the threshold (or nothing could be sampled)."""
        return self.sample_size == 0 or self.qber > self.threshold


def estimate_qber(
    alice_key: ArrayLike,
    bob_key: ArrayLike,
    rng: np.random.Generator,
    *,
    sample_fraction: float = 0.1,
    confidence: float = 0.95,
    threshold: float = DEFAULT_ABORT_THRESHOLD,
) -> QberEstimate:
    """Reveal ``⌈f·n⌉`` random sifted positions and estimate the QBER there.

    Parameters
    ----------
    alice_key, bob_key
        Sifted keys of equal length ``n``.
    rng
        Seeded generator (chooses the sample).
    sample_fraction
        Fraction ``f ∈ (0, 1]`` of the sifted key to reveal.
    confidence
        Confidence level of the interval.
    threshold
        Abort threshold on ``Q̂``.

    Returns
    -------
    QberEstimate
        Sample, kept positions, error count and interval.

    References
    ----------
    Clopper & Pearson (1934).
    """
    a, b = as_bit_array(alice_key), as_bit_array(bob_key)
    if a.size != b.size:
        msg = "keys must have equal length"
        raise ValueError(msg)
    if not 0.0 < sample_fraction <= 1.0:
        msg = f"sample_fraction must lie in (0, 1], got {sample_fraction}"
        raise ValueError(msg)
    n = a.size
    k = min(n, int(np.ceil(sample_fraction * n)))
    order = rng.permutation(n)
    sample = np.sort(order[:k])
    keep = np.sort(order[k:])
    errors = int(np.count_nonzero(a[sample] != b[sample]))
    interval = (
        clopper_pearson_interval(errors, k, confidence)
        if k
        else ProportionInterval(float("nan"), 0.0, 1.0, confidence)
    )
    return QberEstimate(sample, keep, errors, k, interval, threshold)
