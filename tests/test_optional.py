"""Check the minimal installation in a fresh interpreter."""

import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Verify optional imports in a clean interpreter.
import sys

import pytest


def test_attach_explains_missing_fedoo_protocol() -> None:
    # ruff: ignore[import-outside-top-level]
    from fedoo_warp import (
        attach,
    )  # Load the optional material package only for this test.

    with pytest.raises(TypeError, match=r"problem\.set_solver"):
        attach(object())


def test_base_solver_without_material_package() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["simcoon_warp"] = None
from fedoo_warp import PreparedCG, solve
assert callable(solve)
try:
    from fedoo_warp import attach
except ImportError as exc:
    assert "fedoo-warp[plasticity]" in str(exc), exc
else:
    raise AssertionError("expected an actionable missing-extra error")
""",
        ],
        check=True,
    )
