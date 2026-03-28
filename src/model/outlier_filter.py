"""
Outlier Filter

Removes anomalous training samples before fitting the classifier.
Supports two strategies:
  - "iqr"     : Remove samples where any feature falls outside
                [Q1 - k*IQR, Q3 + k*IQR]  (default k=1.5)
  - "zscore"  : Remove samples with |z-score| > threshold on any feature
                (default threshold=3.0)

Usage:
    filt = OutlierFilter(strategy="iqr", k=1.5)
    X_clean, y_clean = filt.fit_transform(X_train, y_train)
    # Later during inference, check a single sample:
    is_outlier = filt.is_outlier(x_single)
"""

from __future__ import annotations

import logging
from typing import Literal, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class OutlierFilter:
    """
    Fit-transform outlier removal on training data.

    Parameters
    ----------
    strategy : "iqr" | "zscore"
    k        : IQR multiplier (only used when strategy="iqr", default 1.5)
    z_thresh : z-score threshold (only used when strategy="zscore", default 3.0)
    """

    def __init__(
        self,
        strategy: Literal["iqr", "zscore"] = "iqr",
        k: float = 1.5,
        z_thresh: float = 3.0,
    ):
        self.strategy = strategy
        self.k        = k
        self.z_thresh = z_thresh

        # Set during fit
        self._lower: np.ndarray | None = None
        self._upper: np.ndarray | None = None
        self._mean:  np.ndarray | None = None
        self._std:   np.ndarray | None = None

    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray) -> "OutlierFilter":
        """Compute per-feature statistics from training data X (N, D)."""
        if self.strategy == "iqr":
            q1 = np.percentile(X, 25, axis=0)
            q3 = np.percentile(X, 75, axis=0)
            iqr = q3 - q1
            self._lower = q1 - self.k * iqr
            self._upper = q3 + self.k * iqr
        else:  # zscore
            self._mean = X.mean(axis=0)
            self._std  = X.std(axis=0) + 1e-10  # avoid division by zero
        return self

    def transform(
        self, X: np.ndarray, y: np.ndarray | None = None
    ) -> Tuple[np.ndarray, np.ndarray | None]:
        """
        Return X (and optionally y) with outlier rows removed.

        Parameters
        ----------
        X : (N, D)
        y : (N,) optional

        Returns
        -------
        X_clean, y_clean  (y_clean is None if y was None)
        """
        mask = ~self._outlier_mask(X)
        removed = int((~mask).sum())
        if removed:
            logger.info(
                "OutlierFilter (%s): removed %d / %d samples.",
                self.strategy, removed, len(X),
            )
        return X[mask], (y[mask] if y is not None else None)

    def fit_transform(
        self, X: np.ndarray, y: np.ndarray | None = None
    ) -> Tuple[np.ndarray, np.ndarray | None]:
        return self.fit(X).transform(X, y)

    def is_outlier(self, x: np.ndarray) -> bool:
        """
        Check whether a single feature vector (D,) is an outlier relative to
        the training distribution.
        """
        return bool(self._outlier_mask(x.reshape(1, -1))[0])

    # ------------------------------------------------------------------

    def _outlier_mask(self, X: np.ndarray) -> np.ndarray:
        """Return boolean mask (N,) where True = outlier."""
        if self.strategy == "iqr":
            if self._lower is None:
                raise RuntimeError("OutlierFilter has not been fitted yet.")
            below = X < self._lower
            above = X > self._upper
            return (below | above).any(axis=1)
        else:
            if self._mean is None:
                raise RuntimeError("OutlierFilter has not been fitted yet.")
            z = np.abs((X - self._mean) / self._std)
            return (z > self.z_thresh).any(axis=1)
