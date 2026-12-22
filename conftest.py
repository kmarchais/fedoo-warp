"""Shared device fixtures for CPU and CUDA tests."""

import pytest
import warp as wp


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request: pytest.FixtureRequest) -> str:
    """Skip CUDA cases on hosts without a supported device."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return str(request.param)
