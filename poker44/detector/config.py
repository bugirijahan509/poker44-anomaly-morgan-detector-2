"""Runtime configuration for the Poker44 detector.

All operational knobs come from the process environment (populated from a local
``.env`` file that is never committed). This module also performs the single
``load_dotenv`` call for the whole miner so both the axon process and the
retrain daemon see the same wallet / model identity values.
"""

from __future__ import annotations

import os
from pathlib import Path

try:  # python-dotenv is a hard dependency (requirements.txt) but stay import-safe.
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs):  # type: ignore
        return False


# ``poker44/detector/config.py`` -> repo root is three levels up.
REPO_ROOT = Path(__file__).resolve().parents[2]
_ENV_PATH = REPO_ROOT / ".env"

# Load .env once, without clobbering values already exported into the shell
# (pm2 / run scripts export the wallet vars explicitly, and those win).
load_dotenv(dotenv_path=_ENV_PATH, override=False)


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return default if value is None else value.strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(_env(name, str(default))))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except (TypeError, ValueError):
        return default


# --- Benchmark / training data ------------------------------------------------
BENCHMARK_BASE_URL = _env(
    "POKER44_BENCHMARK_URL", "https://api.poker44.net/api/v1/benchmark"
).rstrip("/")
# How many recent release dates to pull into the training window.
TRAIN_WINDOW_DAYS = _env_int("POKER44_TRAIN_WINDOW_DAYS", 8)
# Max chunk-groups to download per date (keeps the daemon light).
MAX_GROUPS_PER_DATE = _env_int("POKER44_MAX_GROUPS_PER_DATE", 400)

# --- Retrain cadence ----------------------------------------------------------
# The benchmark auto-releases once per day (00:05 UTC). Poll a few times a day so
# a new release is picked up promptly without hammering the API.
RETRAIN_INTERVAL_SECONDS = _env_int("POKER44_RETRAIN_INTERVAL_SECONDS", 6 * 3600)
# Minimum cross-date validation reward required to promote a freshly trained
# model over the previous artifact.
PROMOTE_REWARD_FLOOR = _env_float("POKER44_PROMOTE_REWARD_FLOOR", 0.45)


# --- Local (git-ignored) storage ---------------------------------------------
def _detector_dir() -> Path:
    return REPO_ROOT / "poker44" / "detector"


DATA_DIR = Path(_env("POKER44_DATA_DIR", str(_detector_dir() / "data")))
ARTIFACT_DIR = Path(_env("POKER44_ARTIFACT_DIR", str(_detector_dir() / "artifacts")))


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


# --- Model identity (defaults; .env / model.py override) ----------------------
NETUID = _env_int("POKER44_NETUID", 126)
PM2_NAME = _env("POKER44_PM2_NAME", "poker44_miner")
