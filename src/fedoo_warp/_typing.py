"""Static types for the Warp decorators used by this package."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar, cast

import warp as wp

if TYPE_CHECKING:
    from collections.abc import Callable

# Warp's decorator also supports configured factories. Here we use its direct form.
kernel = cast("Callable[[Callable[..., None]], wp.Kernel]", wp.kernel)


if TYPE_CHECKING:
    from typing_extensions import override
else:
    _Method = TypeVar("_Method")

    def override(method: _Method) -> _Method:
        """Mark overrides for type checking without adding a Python 3.11 dependency."""
        return method


__all__ = ["kernel", "override"]
