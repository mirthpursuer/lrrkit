"""Exception types raised by lrrkit."""

from __future__ import annotations


class LRRKitError(Exception):
    """Base class for every error raised by lrrkit."""


class InvalidInputError(LRRKitError, ValueError):
    """An argument violates the assumptions of a routine.

    Raised for wrong shapes or dtypes, non-finite data, ``k`` outside its
    allowed range, an operator that is not Hermitian, or a mass operator that
    is not positive semidefinite on the trial space. Nothing was computed.
    """


class NotHermitianError(InvalidInputError):
    """An operator that must be Hermitian is not, within tolerance."""

    def __init__(self, name: str, deviation: float, tolerance: float) -> None:
        super().__init__(
            f"operator {name!r} is not Hermitian: max |{name} - {name}^H| = {deviation:.3e} "
            f"exceeds the tolerance {tolerance:.3e}. Symmetrise the operator, or pass a larger "
            f"hermitian_tol if the asymmetry is harmless roundoff."
        )
        self.deviation = deviation
        self.tolerance = tolerance


class NotPositiveDefiniteError(InvalidInputError):
    """The mass operator is not positive semidefinite on the trial space."""


class InsufficientTrialSpaceError(LRRKitError):
    """The trial space cannot represent ``required`` Ritz pairs.

    Either the basis has fewer columns than requested, or its numerical rank
    is smaller than requested. Raise ``rank_rtol`` to discard fewer
    directions, or supply a richer basis.
    """

    def __init__(self, rank: int, required: int, detail: str = "") -> None:
        message = f"trial space has numerical rank {rank}, but {required} Ritz pairs were requested"
        if detail:
            message += f" ({detail})"
        super().__init__(message)
        self.rank = rank
        self.required = required


class IllConditionedError(LRRKitError):
    """The projected problem is too ill-conditioned to be solved reliably.

    This follows from the conditioning of the trial basis, not from a bug in
    the solver. Inspect the Gram condition number and consider a better
    conditioned basis or a larger ``rank_rtol``.
    """

    def __init__(self, message: str, condition_number: float | None = None) -> None:
        super().__init__(message)
        self.condition_number = condition_number


class NumericalError(LRRKitError):
    """A floating-point result is inconsistent with exact arithmetic.

    For example a cosine of a principal angle outside ``[0, 1]`` by more than
    the roundoff tolerance, or an eigensolver that did not converge. This
    signals a numerical failure or an implementation error, not a bad trial
    space.
    """


__all__ = [
    "IllConditionedError",
    "InsufficientTrialSpaceError",
    "InvalidInputError",
    "LRRKitError",
    "NotHermitianError",
    "NotPositiveDefiniteError",
    "NumericalError",
]
