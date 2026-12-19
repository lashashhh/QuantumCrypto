"""Cascade information reconciliation (Brassard & Salvail 1993), with leakage accounting.

**Protocol** (original parameters, as described by Martinez-Mateo et al. 2015, §3.1):

* pass ``i = 1 … 4`` splits the key into blocks of size ``k_i``, with
  ``k_1 = ⌈0.73/Q⌉`` (``Q`` the estimated QBER) and ``k_i = 2k_{i−1}``; pass 1 uses
  the key in order, every later pass a fresh public random permutation;
* Alice discloses the parity of every block; where Bob's parity differs, a
  dichotomic search (disclose the parity of the first half, recurse into the half
  that disagrees) finds and flips one wrong bit, in ``⌈log2 k⌉`` disclosed parities;
* **cascade / backtracking:** flipping a bit changes the parity of the block that
  contains it in every *earlier* pass. Each such block now disagrees (it held an even
  number of errors before), so it is searched in turn, which may expose more blocks.

**Leakage.** Every parity Alice discloses is counted, including every step of every
dichotomic search. From pass 2 on, the parity of the last block is not counted: it
follows from the total parity of the key, which pass 1 already disclosed
(Martinez-Mateo et al. §3.1). The efficiency is

    f = leak / (n·h(Q)),

with ``Q`` the actual error rate of the frame (Martinez-Mateo et al., eq. 2);
``f = 1`` is the Shannon limit. Only Alice's parities count: for BB84, Bob's
replies need not be counted (Martinez-Mateo et al., note 28, citing Lo, New J.
Phys. 5 (2003) 36).

Cascade can end with residual errors (an even number left in every block of every
pass); this is what the error-verification hash in :mod:`qcrypto.qkd.privacy_amp`
catches.

References
----------
G. Brassard & L. Salvail, "Secret-key reconciliation by public discussion",
EUROCRYPT '93, LNCS 765 (1994), 410–423.
J. Martinez-Mateo, C. Pacher, M. Peev, A. Ciurana & V. Martin, "Demystifying the
information reconciliation protocol Cascade", Quantum Inf. Comput. 15(5–6) (2015),
453–477, arXiv:1407.3257, §3.1.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qcrypto.common.bits import as_bit_array
from qcrypto.common.entropy import binary_entropy

__all__ = ["CascadeResult", "cascade", "initial_block_size"]

#: Original Cascade constant: ``k_1 = ⌈0.73/Q⌉``.
K1_CONSTANT = 0.73


def initial_block_size(qber: float, n: int) -> int:
    """Return ``k_1 = ⌈0.73/Q⌉``, capped at ``n`` (``Q = 0`` gives one block).

    Parameters
    ----------
    qber
        Estimated QBER ``Q``.
    n
        Key length.

    Returns
    -------
    int
        First-pass block size, in ``[1, n]``.

    References
    ----------
    Brassard & Salvail (1993); Martinez-Mateo et al. (2015), §3.1.
    """
    if not 0.0 <= qber <= 1.0:
        msg = f"qber must lie in [0, 1], got {qber}"
        raise ValueError(msg)
    if qber == 0:
        return max(1, n)
    return max(1, min(n, math.ceil(K1_CONSTANT / qber)))


@dataclass
class _Pass:
    perm: NDArray[np.int64]  # pass order → key position
    where: NDArray[np.int64]  # key position → block index
    k: int
    alice: NDArray[np.uint8]  # disclosed block parities
    bob: NDArray[np.uint8]  # Bob's current block parities


@dataclass(frozen=True)
class CascadeResult:
    """Outcome of one Cascade run.

    Attributes
    ----------
    corrected
        Bob's key after reconciliation.
    leaked_bits
        Number of parities disclosed (the leakage ``leak_EC``).
    block_sizes
        ``k_i`` of each pass.
    initial_errors, residual_errors
        Disagreements before and after (known only to the simulation).
    flips
        Bits Bob flipped.
    leak_per_pass
        Disclosed parities attributed to each pass (searches triggered while
        processing pass ``i`` count towards pass ``i``).
    """

    corrected: NDArray[np.uint8]
    leaked_bits: int
    block_sizes: tuple[int, ...]
    initial_errors: int
    residual_errors: int
    flips: int
    leak_per_pass: tuple[int, ...] = field(default_factory=tuple)

    @property
    def success(self) -> bool:
        """True if Alice's and Bob's keys are now identical."""
        return self.residual_errors == 0

    def efficiency(self, n: int | None = None) -> float:
        """Return ``f = leak / (n·h(Q))`` with ``Q`` the actual initial error rate."""
        length = self.corrected.size if n is None else n
        q = self.initial_errors / length
        h = float(binary_entropy(q))
        return float("inf") if h == 0 else self.leaked_bits / (length * h)


def cascade(
    alice_key: ArrayLike,
    bob_key: ArrayLike,
    qber_estimate: float,
    rng: np.random.Generator,
    *,
    passes: int = 4,
    first_block: int | None = None,
) -> CascadeResult:
    """Reconcile Bob's key with Alice's using Cascade (see the module docstring).

    Alice's key enters only through the parities she discloses, all of which are
    counted in ``leaked_bits``.

    Parameters
    ----------
    alice_key, bob_key
        Keys of equal length ``n``.
    qber_estimate
        Estimated QBER, which sets ``k_1``.
    rng
        Seeded generator for the public permutations of passes 2 onwards.
    passes
        Number of passes (original Cascade: 4).
    first_block
        Override ``k_1``.

    Returns
    -------
    CascadeResult
        Corrected key, leakage and diagnostics.

    References
    ----------
    Brassard & Salvail (1993); Martinez-Mateo et al. (2015), §3.1.
    """
    alice = as_bit_array(alice_key)
    bob = as_bit_array(bob_key).copy()
    n = alice.size
    if bob.size != n:
        msg = "keys must have equal length"
        raise ValueError(msg)
    if passes < 1:
        msg = f"passes must be >= 1, got {passes}"
        raise ValueError(msg)
    initial_errors = int(np.count_nonzero(alice != bob))
    if n == 0:
        return CascadeResult(bob, 0, (), 0, 0, 0, ())
    k1 = initial_block_size(qber_estimate, n) if first_block is None else first_block
    if k1 < 1:
        msg = f"first_block must be >= 1, got {k1}"
        raise ValueError(msg)

    leak = 0
    flips = 0
    done: list[_Pass] = []
    sizes: list[int] = []
    per_pass: list[int] = []

    def block_positions(p: _Pass, b: int) -> NDArray[np.int64]:
        return p.perm[b * p.k : min((b + 1) * p.k, n)]

    def search_and_flip(p: _Pass, b: int) -> int:
        """Dichotomic search in a block whose parity disagrees; flip the bit found."""
        nonlocal leak, flips
        pos = block_positions(p, b)
        while pos.size > 1:
            half = pos[: pos.size // 2]
            leak += 1  # Alice discloses the parity of the first half
            if (int(alice[half].sum()) ^ int(bob[half].sum())) & 1:
                pos = half
            else:
                pos = pos[pos.size // 2 :]
        x = int(pos[0])
        bob[x] ^= 1
        flips += 1
        return x

    for i in range(passes):
        start_leak = leak
        k = min(n, k1 * 2**i)
        perm = np.arange(n, dtype=np.int64) if i == 0 else rng.permutation(n).astype(np.int64)
        where = np.empty(n, dtype=np.int64)
        where[perm] = np.arange(n, dtype=np.int64) // k
        n_blocks = math.ceil(n / k)
        a_par = np.bincount(where, weights=alice, minlength=n_blocks).astype(np.int64) & 1
        b_par = np.bincount(where, weights=bob, minlength=n_blocks).astype(np.int64) & 1
        current = _Pass(perm, where, k, a_par.astype(np.uint8), b_par.astype(np.uint8))
        leak += n_blocks if i == 0 else n_blocks - 1  # last parity implied by the total
        done.append(current)
        sizes.append(k)

        # Disagreeing blocks are searched smallest-pass first ("the cascade process
        # begins always from the first pass onward", Martinez-Mateo et al. §3.1).
        queue = [(i, int(b)) for b in np.flatnonzero(current.alice != current.bob)]
        heapq.heapify(queue)
        while queue:
            j, b = heapq.heappop(queue)
            p = done[j]
            if p.alice[b] == p.bob[b]:
                continue  # already fixed by an earlier correction
            x = search_and_flip(p, b)
            for q_idx, q in enumerate(done):
                qb = int(q.where[x])
                q.bob[qb] ^= 1
                if q.alice[qb] != q.bob[qb]:
                    heapq.heappush(queue, (q_idx, qb))
        per_pass.append(leak - start_leak)

    residual = int(np.count_nonzero(alice != bob))
    return CascadeResult(
        corrected=bob,
        leaked_bits=leak,
        block_sizes=tuple(sizes),
        initial_errors=initial_errors,
        residual_errors=residual,
        flips=flips,
        leak_per_pass=tuple(per_pass),
    )
