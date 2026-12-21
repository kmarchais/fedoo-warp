"""Check the minimal installation in a fresh interpreter."""

import subprocess
import sys

import pytest


def test_attach_explains_missing_fedoo_protocol():
    from fedoo_warp import attach

    with pytest.raises(TypeError, match="problem.set_solver"):
        attach(object())


def test_base_solver_without_material_package():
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
