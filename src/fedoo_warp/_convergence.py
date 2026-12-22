"""Host-side checks for the Newton force criterion."""

from __future__ import annotations

from math import inf, isfinite, sqrt
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable


def force_error(
    residual_squared: float,
    internal_squared: float,
    reference_force: Callable[[float], float],
) -> tuple[float, float]:
    """Return relative error and force scale, rejecting invalid device reductions."""
    # A sum of squares cannot be negative. Clamping it with max(0, value)
    # would also turn NaN into zero and allow a failed trial to converge.
    if not (0 <= residual_squared < inf and 0 <= internal_squared < inf):
        return inf, inf
    scale = reference_force(sqrt(internal_squared))
    if not isfinite(scale) or scale <= 0:
        return inf, inf
    return sqrt(residual_squared) / scale, scale
