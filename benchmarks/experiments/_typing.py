"""Warp kernel decorator type for standalone experiments."""

from typing import TYPE_CHECKING, cast

import warp as wp

if TYPE_CHECKING:
    from collections.abc import Callable

kernel = cast("Callable[[Callable[..., None]], wp.Kernel]", wp.kernel)
