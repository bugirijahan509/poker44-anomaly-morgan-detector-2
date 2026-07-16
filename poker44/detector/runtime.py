"""Serving runtime for the miner (PUBLIC / verifiable).

Loads the latest trained bundle and scores chunks. It watches the artifact
sidecar ``version`` so a fresh model produced by the retrain daemon is picked up
within one check interval, with no process restart. Before the first artifact
exists it falls back to the deterministic cold-start heuristic so the miner
always returns sane, 0.5-crossing scores.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from poker44.detector import config, store
from poker44.detector import features as features_mod
from poker44.detector.calibration import ThresholdRescaler
from poker44.detector.heuristic import heuristic_chunk_score


class DetectorRuntime:
    _instance: Optional["DetectorRuntime"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._detector = None
        self._rescaler = ThresholdRescaler(0.5)
        self._version = -1
        self._feature_version = ""
        self._model_family = "heuristic-coldstart"
        self._last_check = 0.0
        self._check_interval = 30.0
        self._reload()

    @classmethod
    def get(cls) -> "DetectorRuntime":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    # -- artifact management ------------------------------------------------ #
    def _reload(self) -> None:
        bundle = store.load_bundle()
        if not bundle:
            return
        try:
            self._detector = bundle["detector"]
            self._rescaler = ThresholdRescaler.from_dict(bundle.get("rescaler", {}))
            self._feature_version = str(bundle.get("feature_version", ""))
            self._model_family = str(bundle.get("model_family", "trained"))
            self._version = store.current_version()
        except Exception:
            self._detector = None  # fall back to heuristic on any load error

    def _maybe_reload(self) -> None:
        now = time.time()
        if now - self._last_check < self._check_interval:
            return
        self._last_check = now
        if store.current_version() != self._version:
            self._reload()

    # -- inference ---------------------------------------------------------- #
    def is_trained(self) -> bool:
        return self._detector is not None

    @property
    def model_family(self) -> str:
        return self._model_family

    def artifact_sha256(self) -> str:
        return store.current_artifact_sha256()

    def score_chunk(self, chunk: List[Dict[str, Any]]) -> float:
        self._maybe_reload()
        if self._detector is None:
            return heuristic_chunk_score(chunk)
        try:
            feats = np.asarray([features_mod.chunk_features(chunk)], dtype=float)
            feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
            raw = float(self._detector.predict_proba(feats)[0])
            return float(self._rescaler.transform_one(raw))
        except Exception:
            return heuristic_chunk_score(chunk)

    def score_chunks(self, chunks: List[List[Dict[str, Any]]]) -> List[float]:
        self._maybe_reload()
        if self._detector is None:
            return [heuristic_chunk_score(c) for c in chunks]
        try:
            feats = np.asarray([features_mod.chunk_features(c) for c in chunks], dtype=float)
            feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
            raw = np.asarray(self._detector.predict_proba(feats), dtype=float)
            return [float(v) for v in self._rescaler.transform(raw)]
        except Exception:
            return [heuristic_chunk_score(c) for c in chunks]
