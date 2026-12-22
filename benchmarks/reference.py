"""Reference histories from the Simcoon UMAT."""

from __future__ import annotations

import numpy as np
import simcoon as sim


class Reference:
    """Track stress and history at a fixed set of Simcoon material points."""

    def __init__(self, n: int) -> None:
        self.e = np.zeros((6, n), order="F")
        self.s = self.e.copy("F")
        self.state = np.zeros((8, n), order="F")
        self.work = np.zeros((4, n), order="F")
        self.rotation = np.asfortranarray(np.repeat(np.eye(3)[:, :, None], n, axis=2))
        self.props = np.array([[210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0]]).T
        self.time = 0

    def update(self, e: np.ndarray) -> np.ndarray:
        """Advance the committed strain and return the updated stress."""
        self.s, self.state, self.work, self.tangent = sim.umat(  # ty: ignore[missing-attribute]
            "EPICP",
            self.e,
            np.asfortranarray(e - self.e),
            np.array([]),
            np.array([]),
            self.s,
            self.rotation,
            self.props,
            self.state,
            self.time,
            1.0,
            self.work,
        )
        self.e = np.asfortranarray(e)
        self.time += 1
        return self.s
