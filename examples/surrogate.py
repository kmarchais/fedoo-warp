"""Train a PhysicsNeMo stiffness surrogate with and without sensitivity data."""

import logging
from typing import cast

import numpy as np
import torch
from physicsnemo.models.mlp import FullyConnected

from examples.graded_gyroid import Gyroid

LIMIT = 0.35
LOGGER = logging.getLogger(__name__)


def fit(
    x: torch.Tensor, data: torch.Tensor, *, gradients: bool, seed: int
) -> FullyConnected:
    """Use identical initialization, training points and optimization budgets."""
    torch.manual_seed(seed)
    model = FullyConnected(
        in_features=1, out_features=1, layer_size=24, num_layers=2, activation_fn="tanh"
    ).double()
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        max_iter=250,
        line_search_fn="strong_wolfe",
        tolerance_grad=1.0e-10,
        tolerance_change=1.0e-13,
    )

    def loss() -> torch.Tensor:
        optimizer.zero_grad()
        inputs = x.detach().requires_grad_()
        values = cast("torch.Tensor", model(inputs))
        error = (values - data[:, :1]).square().mean()
        if gradients:
            (slope,) = torch.autograd.grad(values.sum(), inputs, create_graph=True)
            error += (slope - data[:, 1:]).square().mean()
        error.backward()
        return error

    optimizer.step(loss)
    return model


def evaluate(
    model: FullyConnected, test_x: torch.Tensor, truth: torch.Tensor
) -> tuple[float, float, float]:
    """Report worst pointwise error, peak-normalized derivative error and optimum."""
    test = test_x.detach().requires_grad_()
    predicted = cast("torch.Tensor", model(test))
    (derivative,) = torch.autograd.grad(predicted.sum(), test)
    error = (predicted.detach() / truth[:, :1] - 1.0).abs().max()
    slope_error = (derivative - truth[:, 1:]).abs().max() / truth[:, 1:].abs().max()
    with torch.no_grad():
        candidates = torch.linspace(-1.0, 1.0, 1001, dtype=torch.float64)[:, None]
        best = LIMIT * candidates[model(candidates).argmax()].item()
    return error.item(), slope_error.item(), best


def compare() -> None:
    """Train on five designs, test eight others and verify optima with fresh FEA."""
    torch.set_num_threads(1)
    problem = Gyroid()
    grid = np.linspace(-1.0, 1.0, 13)
    samples = np.array([problem.evaluate(LIMIT * t) for t in grid])
    train = np.arange(len(grid)) % 3 == 0
    scale = samples[train, 0].mean()
    x = torch.from_numpy(grid[:, None])
    targets = torch.from_numpy(samples * np.array([1.0, LIMIT]) / scale)
    for gradients in (False, True):
        results = []
        for seed in range(5):
            model = fit(x[train], targets[train], gradients=gradients, seed=seed)
            error, slope_error, best = evaluate(model, x[~train], targets[~train])
            verified, _ = problem.evaluate(best)
            results.append((error, slope_error, best, verified))
        if not np.isfinite(results).all():
            raise ArithmeticError
        LOGGER.info(
            "gradients=%s median of five fits: worst stiffness error %.5g, "
            "slope error %.5g, contrast %.5f, verified K %.3f N/mm",
            gradients,
            *np.median(results, axis=0),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    compare()
