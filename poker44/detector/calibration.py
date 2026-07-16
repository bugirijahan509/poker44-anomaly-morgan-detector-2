"""Threshold-aware score rescaling.

The validator scores miners with a rank-first reward, but 20% of the reward
(``human_safety``) plus the calibration term depend on scores crossing the
fixed ``0.5`` decision boundary correctly (see ``poker44/score/scoring.py``): a
model whose probabilities never cross 0.5 on a mixed window scores 0 there.

``ThresholdRescaler`` maps a model's raw probability through a monotonic,
piecewise-linear transform that places the chosen operating threshold ``t*`` at
exactly 0.5. Because the map is strictly monotonic it leaves ranking metrics
(AP, recall@FPR, AUC) unchanged while making the 0.5 operating point optimal.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

try:
    from poker44.score.scoring import reward as _validator_reward
except Exception:  # pragma: no cover - keep importable without the validator path
    _validator_reward = None


class ThresholdRescaler:
    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = float(min(0.98, max(0.02, threshold)))

    def transform(self, probs: Sequence[float]) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
        t = self.threshold
        below = 0.5 * (p / t)
        above = 0.5 + 0.5 * (p - t) / (1.0 - t)
        out = np.where(p <= t, below, above)
        return np.clip(out, 0.0, 1.0)

    def transform_one(self, prob: float) -> float:
        return float(self.transform([prob])[0])

    def to_dict(self) -> dict:
        return {"threshold": self.threshold}

    @classmethod
    def from_dict(cls, data: dict) -> "ThresholdRescaler":
        return cls(threshold=float(data.get("threshold", 0.5)))


def fit_operating_threshold(
    val_probs: Sequence[float],
    val_labels: Sequence[int],
    *,
    max_hard_fpr: float = 0.08,
) -> float:
    """Pick t* that maximizes validator reward after rescaling.

    Falls back to a recall-at-FPR objective if the validator reward function is
    unavailable. Scans candidate thresholds drawn from the score distribution.
    """
    probs = np.clip(np.asarray(val_probs, dtype=float), 0.0, 1.0)
    labels = np.asarray(val_labels, dtype=int)
    if probs.size == 0 or labels.max(initial=0) == labels.min(initial=0):
        return 0.5

    candidates = np.unique(np.round(np.concatenate([
        np.quantile(probs, np.linspace(0.05, 0.95, 37)),
        probs,
    ]), 4))
    candidates = candidates[(candidates > 0.02) & (candidates < 0.98)]
    if candidates.size == 0:
        return 0.5

    best_t, best_score = 0.5, -1.0
    for t in candidates:
        rescaler = ThresholdRescaler(float(t))
        rescaled = rescaler.transform(probs)
        if _validator_reward is not None:
            score, _ = _validator_reward(rescaled, labels)
        else:  # pragma: no cover
            hard = rescaled >= 0.5
            tp = int(np.sum(hard & (labels == 1)))
            fp = int(np.sum(hard & (labels == 0)))
            fpr = fp / max(1, int(np.sum(labels == 0)))
            score = (tp / max(1, int(np.sum(labels == 1)))) - (0.0 if fpr <= max_hard_fpr else fpr)
        if score > best_score:
            best_score, best_t = score, float(t)
    return best_t
