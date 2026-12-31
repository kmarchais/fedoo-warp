"""Boundary pairing and diagnostics for the independent FE solvers."""

import logging

import numpy as np
from scipy.spatial import KDTree

LOGGER = logging.getLogger(__name__)
FACE_TOL = 1e-10


def masters(nodes: np.ndarray) -> np.ndarray:
    """Identify periodic nodes by matching each upper face to its lower copy."""
    upper = np.isclose(nodes, 1, atol=FACE_TOL, rtol=0)
    distance, master = KDTree(nodes).query(nodes - upper)
    np.testing.assert_array_less(distance, 1e-9)
    copies = np.bincount(master, minlength=len(nodes))
    lower = np.isclose(nodes, 0, atol=FACE_TOL, rtol=0)
    np.testing.assert_array_equal(copies[master], 2 ** lower[master].sum(axis=1))
    return master


def compare(label: str, independent: np.ndarray, warp: np.ndarray) -> None:
    """Compare every component using a single scale for this quantity."""
    if independent.shape != warp.shape or not np.isfinite([independent, warp]).all():
        msg = f"Invalid {label} arrays"
        raise ValueError(msg)
    peak = np.max(np.abs(independent))
    if peak == 0:
        msg = f"Cannot normalize {label} by an all-zero array"
        raise ValueError(msg)
    delta = np.max(np.abs(independent - warp))
    LOGGER.info("%s   max absolute %.5g   normalized %.5g", label, delta, delta / peak)
