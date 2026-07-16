"""Estimator for miner #18 — calibrated ridge over tempo + stack features.

Model identity (published in the manifest; overridable via .env):
    family : ridge-tempo

A linear ``RidgeClassifier`` is a deliberately different bet from the tree
ensembles other miners run: on the tempo/stack view (see features.py) the bot
vs. human signal is a smooth, roughly monotonic combination of standardized
pacing and stack-pressure statistics, which a well-regularized linear decision
boundary captures cleanly and cheaply. Because ``RidgeClassifier`` has no native
probability output, it is scaled, then wrapped in ``CalibratedClassifierCV``
(Platt / sigmoid) so ``predict_proba`` returns well-calibrated P(bot).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --- Manifest identity defaults (env POKER44_MODEL_* overrides these) --------
MODEL_NAME = "poker44-ridge-tempo-detector"
MODEL_VERSION = "1.0"
FRAMEWORK = "scikit-learn-ridge"
MODEL_NOTES = (
    "Sigmoid-calibrated ridge classifier over standardized session-tempo and "
    "stack-pressure statistics."
)
TRAINING_DATA_STATEMENT = (
    "Trained only on the public Poker44 benchmark (/api/v1/benchmark) labeled "
    "chunk batches; retrained automatically on new daily releases."
)
PRIVATE_DATA_ATTESTATION = "No validator-private evaluation data is used for training; only public benchmark releases."
DATA_ATTESTATION = "Features derive solely from miner-visible hand payloads; no hole cards, boards, or outcomes are used."


class Detector:
    MODEL_FAMILY = "ridge-tempo"

    def __init__(self) -> None:
        self.alpha = 0.15
        self.cv = 5
        # Base estimator: standardize, then a balanced ridge decision boundary.
        self._base = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "ridge",
                    RidgeClassifier(alpha=self.alpha, class_weight="balanced"),
                ),
            ]
        )
        # Fitted calibrated model (built in fit); None until then.
        self.model: CalibratedClassifierCV | None = None
        # Degenerate fallback constant when only one class is observed.
        self._const: float | None = None
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def fit(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        classes, counts = np.unique(y, return_counts=True)

        if classes.size < 2:
            # Only one class present: emit a constant probability, stay fitted.
            self.model = None
            self._const = float(classes[0]) if classes.size else 0.0
            self._fitted = True
            return {"n": int(len(y)), "family": self.MODEL_FAMILY, "degenerate": True}

        # Keep calibration folds valid even on small / skewed batches.
        min_class = int(counts.min())
        n_splits = max(2, min(self.cv, min_class))
        self.model = CalibratedClassifierCV(self._base, method="sigmoid", cv=n_splits)
        self.model.fit(X, y)
        self._const = None
        self._fitted = True
        return {
            "n": int(len(y)),
            "family": self.MODEL_FAMILY,
            "alpha": self.alpha,
            "cv": n_splits,
        }

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.model is None:
            # Degenerate single-class fallback.
            const = 0.0 if self._const is None else float(self._const)
            return np.full(X.shape[0], min(1.0, max(0.0, const)), dtype=float)

        proba = self.model.predict_proba(X)
        classes = list(self.model.classes_)
        idx = classes.index(1) if 1 in classes else (len(classes) - 1)
        out = np.asarray(proba[:, idx], dtype=float)
        return np.clip(out, 0.0, 1.0)
