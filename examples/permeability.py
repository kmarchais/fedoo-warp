"""Measure the connected gyroid under three independent compressions."""

import logging

import fedoo as fd

from examples.gyroid.refine import measure
from examples.loaded_design import Measurement, checked_euler
from examples.multiload import DEPTHS
from examples.pore_nucleation import optimize

LOGGER = logging.getLogger(__name__)


def compression() -> Measurement:
    """Remesh the last accepted spline and measure all nine loaded states."""
    _, designs = optimize()
    result = measure(designs[-1].sheet.design, solid=28, fluid=24)
    if result.motion.fluid.networks != 1 or checked_euler(result.sheet) is None:
        msg = "The remeshed pore network failed the connectivity checks"
        raise ValueError(msg)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fd.ModelingSpace("3D")
    flow = compression().flow
    LOGGER.info("Unloaded K/L² (x, y, z): %s", flow.unloaded.diagonal())
    for axis, history in zip("xyz", flow.retention, strict=True):
        for depth, ratios in zip(DEPTHS, history, strict=True):
            LOGGER.info(
                "%s at %.1f%%: retained %.3f%% %.3f%% %.3f%%",
                axis,
                100 * depth,
                *(100 * ratios),
            )
    LOGGER.info("Worst retention %.3f%%", 100 * flow.worst)
