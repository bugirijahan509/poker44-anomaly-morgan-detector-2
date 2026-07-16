"""Poker44 behavioral bot-detection engine (trainable, hot-reloadable).

This package is intentionally split into two layers:

* **Public / verifiable core** (committed to git so the served model identity is
  auditable): ``primitives``, ``features``, ``model``, ``calibration``,
  ``runtime``, ``store``, ``config``, ``heuristic``.
* **Private know-how** (kept out of git via ``.gitignore``): ``benchmark``,
  ``trainer``, ``retrain_daemon`` and every trained artifact / cached dataset.

The miner (``neurons/miner.py``) only imports the public runtime path; the
retrain daemon imports the private training path.
"""

from __future__ import annotations

__all__ = ["config", "primitives", "runtime"]
