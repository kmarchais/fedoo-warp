import pytest
import warp as wp


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param
