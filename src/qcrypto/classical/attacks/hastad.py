"""Håstad's broadcast attack on textbook RSA with a small public exponent.

The same message ``m`` is sent, without padding, to ``k ≥ e`` recipients
whose moduli ``N_1, …, N_k`` are pairwise coprime and who all use exponent
``e``. The ciphertexts are ``c_i = m^e mod N_i``. By the CRT there is a unique
``C`` in ``[0, N_1 ⋯ N_k)`` with ``C ≡ c_i (mod N_i)``, and ``m^e`` is such a
number, because ``m < min N_i`` gives ``m^e < ∏_{i≤e} N_i``. Hence ``C = m^e``
**over the integers** and ``m = C^{1/e}`` is an exact integer ``e``-th root.
No factoring is needed.

The attack needs ``m^e < ∏ N_i``, so fewer than ``e`` ciphertexts suffice when
``m`` is small. With one ciphertext and ``m^e < N``, plain textbook RSA is
broken by a single integer root. If two moduli are *not* coprime, their gcd
factors both of them, which is an even worse break.

References
----------
J. Håstad, "Solving simultaneous modular equations of low degree",
SIAM J. Comput. 17 (1988), 336–341. Boneh (1999), §4.2 (Theorem 6).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from qcrypto.classical.numtheory import crt, iroot

__all__ = ["hastad_broadcast"]


def hastad_broadcast(ciphertexts: Sequence[int], moduli: Sequence[int], e: int) -> int | None:
    """Recover ``m`` from ``c_i = m^e mod N_i`` by the CRT and an exact ``e``-th root.

    Parameters
    ----------
    ciphertexts
        ``c_1, …, c_k``.
    moduli
        Pairwise coprime ``N_1, …, N_k``.
    e
        Common public exponent (small, e.g. 3).

    Returns
    -------
    int or None
        ``m``, verified by re-encrypting under every key, or ``None`` if the
        combined value is not a perfect ``e``-th power (``m^e ≥ ∏ N_i``, e.g.
        too few ciphertexts for a large ``m``).
    """
    if e < 2:
        raise ValueError("e must be at least 2")
    if len(ciphertexts) != len(moduli) or not moduli:
        raise ValueError("need the same, non-zero number of ciphertexts and moduli")
    for i, ni in enumerate(moduli):
        for nj in moduli[i + 1 :]:
            if (g := math.gcd(ni, nj)) != 1:
                raise ValueError(f"moduli share the factor {g}: factor them with a gcd instead")
    big_c = crt(ciphertexts, moduli)  # = m^e exactly when m^e < ∏ N_i
    m = iroot(big_c, e)
    if m**e != big_c:
        return None
    if any(pow(m, e, n) != c % n for c, n in zip(ciphertexts, moduli, strict=True)):
        return None
    return m
