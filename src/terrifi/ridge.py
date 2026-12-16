"""Ridge on frozen region features: adaptive integration's probe (`terrifi.integration`), as in
US-PolyBench.

Features are rescaled to [0, 1] with the training min/max (as scikit-learn's `MinMaxScaler`), then
ridge is solved exactly. Its expensive part, the eigendecomposition, depends only on the training
features, not on the targets or the penalty: it is computed once (`RidgeBasis`) and serves every
penalty and every target (`RidgeProbe`).
"""

from __future__ import annotations

import numpy as np

RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0)  # the penalties chosen among


class RidgeBasis:
    """The part of a ridge fit that depends only on the training features.

    Features are rescaled to [0, 1] with the training min/max, as scikit-learn's
    `MinMaxScaler` does, then centered. With x those centered features,
    x'x = V diag(eigenvalues) V', and for any alpha the ridge coefficients are
    V diag(1 / (eigenvalues + alpha)) V'x'y. So one decomposition serves every alpha.
    """

    def __init__(self, features: np.ndarray):
        features = features.astype(np.float64)
        self.low = features.min(axis=0)
        self.scale = features.max(axis=0) - self.low
        self.scale[self.scale == 0] = 1.0  # constant features, as in MinMaxScaler
        self.mean = self.rescale(features).mean(axis=0)
        centered = self.rescale(features) - self.mean
        eigenvalues, self.eigenvectors = np.linalg.eigh(centered.T @ centered)
        self.eigenvalues = np.maximum(eigenvalues, 0.0)  # x'x is positive semidefinite

    def rescale(self, features: np.ndarray) -> np.ndarray:
        """Features mapped with the training min/max, so training features span [0, 1]."""
        return (features.astype(np.float64) - self.low) / self.scale


class RidgeProbe:
    """Exact ridge regression on features rescaled to [0, 1] with the training min/max.

    This matches scikit-learn's `Ridge` after `MinMaxScaler`, solved exactly rather than
    iteratively.
    """

    def __init__(self, basis: RidgeBasis, features: np.ndarray, targets: np.ndarray):
        self._basis = basis
        self._target_mean = targets.mean(axis=0)
        # V'x'y, (d, t). Centering y is enough: x'y is unchanged by centering x as well.
        cross = basis.rescale(features).T @ (targets - self._target_mean)
        self._projected = basis.eigenvectors.T @ cross

    def coefficients(self, alpha: float) -> np.ndarray:
        """(d, t) coefficients on the rescaled, centered features."""
        shrunk = self._projected / (self._basis.eigenvalues[:, None] + alpha)
        return self._basis.eigenvectors @ shrunk

    def predict(self, values, features: np.ndarray) -> dict[float, np.ndarray]:
        """(n, t) predictions for each alpha."""
        centered = self._basis.rescale(features) - self._basis.mean
        return {alpha: centered @ self.coefficients(alpha) + self._target_mean for alpha in values}
