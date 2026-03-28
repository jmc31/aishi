"""
Skin Classifier — Logistic Regression Decision Layer

Architecture:
    raw features (782-d)
    → StandardScaler
    → (outlier filter applied during training only)
    → LogisticRegression  (multinomial, L2, class_weight="balanced")
    → confidence filter   (threshold ≥ 0.80 → prediction, else "Uncertain")

The classifier can be saved / loaded as a single joblib file that bundles
the scaler, outlier filter, label encoder, and the LR model together.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .outlier_filter import OutlierFilter

logger = logging.getLogger(__name__)

_DEFAULT_CONFIDENCE_THRESHOLD = 0.80


class PredictionResult:
    """Holds the output of a single prediction."""

    __slots__ = (
        "label", "confidence", "is_certain",
        "all_probs", "label_names",
    )

    def __init__(
        self,
        label: str,
        confidence: float,
        is_certain: bool,
        all_probs: Dict[str, float],
        label_names: List[str],
    ):
        self.label       = label
        self.confidence  = confidence
        self.is_certain  = is_certain
        self.all_probs   = all_probs
        self.label_names = label_names

    def __repr__(self) -> str:
        status = "CERTAIN" if self.is_certain else "UNCERTAIN"
        return (
            f"PredictionResult({status} | "
            f"label={self.label!r}, confidence={self.confidence:.3f})"
        )


class SkinClassifier:
    """
    Full classifier bundle: scaler + LR model + confidence filter.

    Parameters
    ----------
    confidence_threshold : float
        Minimum probability for a prediction to be considered certain.
        Default 0.80 (80 %).
    C : float
        Inverse regularization strength for LogisticRegression. Larger → less
        regularization. Default 1.0; tune with cross-validation.
    max_iter : int
        Maximum LR solver iterations. Default 1000.
    class_weight : "balanced" | None
        Use "balanced" for imbalanced datasets (recommended).
    outlier_strategy : "iqr" | "zscore"
        Strategy used for training-time outlier removal.
    """

    def __init__(
        self,
        confidence_threshold: float = _DEFAULT_CONFIDENCE_THRESHOLD,
        C: float = 1.0,
        max_iter: int = 1000,
        class_weight: str = "balanced",
        outlier_strategy: str = "iqr",
    ):
        self.confidence_threshold = confidence_threshold

        self.scaler  = StandardScaler()
        self.outlier = OutlierFilter(strategy=outlier_strategy)
        self.encoder = LabelEncoder()
        self.model   = LogisticRegression(
            C=C,
            max_iter=max_iter,
            class_weight=class_weight,
            multi_class="multinomial",
            solver="lbfgs",
            n_jobs=-1,
            random_state=42,
        )
        self._fitted = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        y: List[str],
        remove_outliers: bool = True,
    ) -> "SkinClassifier":
        """
        Train the classifier.

        Parameters
        ----------
        X : (N, 782)  combined feature matrix
        y : list of string labels (length N)
        remove_outliers : bool
            If True, apply outlier filtering before fitting.

        Returns
        -------
        self
        """
        y_enc = self.encoder.fit_transform(y)
        logger.info(
            "Training on %d samples, %d classes: %s",
            len(X), len(self.encoder.classes_), list(self.encoder.classes_),
        )

        # Scale first (scaler must see full distribution before outlier removal)
        X_scaled = self.scaler.fit_transform(X)

        if remove_outliers:
            self.outlier.fit(X_scaled)
            X_scaled, y_enc = self.outlier.transform(X_scaled, y_enc)
            logger.info("Samples after outlier removal: %d", len(X_scaled))

        self.model.fit(X_scaled, y_enc)
        self._fitted = True
        logger.info("Logistic Regression training complete.")
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, x: np.ndarray) -> PredictionResult:
        """
        Predict the skin condition for a single feature vector.

        Parameters
        ----------
        x : (782,) combined feature vector

        Returns
        -------
        PredictionResult
        """
        self._require_fitted()

        x_scaled = self.scaler.transform(x.reshape(1, -1))
        proba    = self.model.predict_proba(x_scaled)[0]

        best_idx    = int(np.argmax(proba))
        confidence  = float(proba[best_idx])
        label_enc   = int(self.model.classes_[best_idx])
        label_str   = str(self.encoder.inverse_transform([label_enc])[0])

        all_probs = {
            str(self.encoder.inverse_transform([int(self.model.classes_[i])])[0]): float(p)
            for i, p in enumerate(proba)
        }

        is_certain = confidence >= self.confidence_threshold
        if not is_certain:
            label_str = "Uncertain"

        return PredictionResult(
            label=label_str,
            confidence=confidence,
            is_certain=is_certain,
            all_probs=all_probs,
            label_names=list(self.encoder.classes_),
        )

    def predict_batch(self, X: np.ndarray) -> List[PredictionResult]:
        """Predict for a feature matrix (N, 782)."""
        return [self.predict(X[i]) for i in range(len(X))]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "scaler":    self.scaler,
                "outlier":   self.outlier,
                "encoder":   self.encoder,
                "model":     self.model,
                "threshold": self.confidence_threshold,
            },
            path,
        )
        logger.info("Classifier saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "SkinClassifier":
        data = joblib.load(path)
        obj  = cls.__new__(cls)
        obj.scaler               = data["scaler"]
        obj.outlier              = data["outlier"]
        obj.encoder              = data["encoder"]
        obj.model                = data["model"]
        obj.confidence_threshold = data["threshold"]
        obj._fitted              = True
        logger.info("Classifier loaded from %s", path)
        return obj

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    def evaluate(
        self,
        X: np.ndarray,
        y: List[str],
    ) -> Dict[str, float]:
        """
        Compute accuracy and per-class metrics on a held-out set.

        Returns a dict with keys: accuracy, macro_precision, macro_recall, macro_f1.
        """
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            precision_recall_fscore_support,
        )

        self._require_fitted()
        X_scaled = self.scaler.transform(X)
        y_enc    = self.encoder.transform(y)
        y_pred   = self.model.predict(X_scaled)

        acc = float(accuracy_score(y_enc, y_pred))
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_enc, y_pred, average="macro", zero_division=0
        )
        report = classification_report(
            y_enc, y_pred,
            target_names=list(self.encoder.classes_),
            zero_division=0,
        )
        logger.info("Evaluation report:\n%s", report)
        return {
            "accuracy":        acc,
            "macro_precision": float(precision),
            "macro_recall":    float(recall),
            "macro_f1":        float(f1),
        }

    # ------------------------------------------------------------------

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(
                "SkinClassifier has not been fitted. Call .fit() first or load a saved model."
            )
