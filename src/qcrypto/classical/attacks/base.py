"""Common result type for the factoring algorithms.

Every factoring routine returns a :class:`FactorResult`, which records the
factor (if any) and a method-specific **operation count**. PLAN.md rule 7 says
quantum resources must be compared with classical *operation counts*, not
with the wall-clock time of a simulation. The count of each method is defined
in its docstring and in :attr:`FactorResult.operation`.

This module is infrastructure with no mathematical content, so PLAN.md rule 5's
"formula and reference" requirement does not apply to it.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["FactorResult"]


@dataclass(frozen=True)
class FactorResult:
    """Outcome of one factoring attempt.

    Attributes
    ----------
    n
        The number that was attacked.
    factor
        A non-trivial factor ``1 < factor < n``, or ``None`` on failure.
    method
        Short name of the algorithm, e.g. ``"pollard_rho_brent"``.
    operations
        How many elementary steps were performed (see ``operation``).
    operation
        What one step is, e.g. ``"trial division"`` or ``"f-evaluation"``.
    restarts
        How many times a randomised method restarted with fresh parameters.
    """

    n: int
    factor: int | None
    method: str
    operations: int
    operation: str
    restarts: int = 0

    def __post_init__(self) -> None:
        """Reject a 'factor' that is not a proper divisor of ``n``."""
        if self.factor is not None and not (1 < self.factor < self.n and self.n % self.factor == 0):
            raise ValueError(f"{self.factor} is not a non-trivial factor of {self.n}")

    @property
    def success(self) -> bool:
        """Whether a non-trivial factor was found."""
        return self.factor is not None

    @property
    def cofactor(self) -> int | None:
        """``n // factor``, or ``None`` on failure."""
        return None if self.factor is None else self.n // self.factor

    @property
    def factors(self) -> tuple[int, int] | None:
        """``(smaller, larger)`` factor pair, or ``None`` on failure."""
        if self.factor is None:
            return None
        a, b = self.factor, self.n // self.factor
        return (a, b) if a <= b else (b, a)
