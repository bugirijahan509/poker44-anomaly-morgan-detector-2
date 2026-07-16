"""Artifact persistence + a cheap hot-reload signal.

The trained bundle (estimator + rescaler + metadata) is written atomically to a
timestamp-free ``current.joblib`` plus a ``current.json`` sidecar. A monotonic
``version`` integer in the sidecar lets the serving runtime detect a new model
without reloading joblib on every request.

None of these files are committed (see ``.gitignore``); the miner only publishes
the *sha256* of the current artifact in its manifest as a data attestation.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import joblib

from poker44.detector import config

ARTIFACT_FILE = "current.joblib"
SIDECAR_FILE = "current.json"
BACKUP_FILE = "previous.joblib"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_path() -> Path:
    return config.ARTIFACT_DIR / ARTIFACT_FILE


def sidecar_path() -> Path:
    return config.ARTIFACT_DIR / SIDECAR_FILE


def read_sidecar() -> Optional[Dict[str, Any]]:
    path = sidecar_path()
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def current_version() -> int:
    sidecar = read_sidecar()
    return int(sidecar.get("version", 0)) if sidecar else 0


def current_artifact_sha256() -> str:
    sidecar = read_sidecar()
    if sidecar and sidecar.get("artifact_sha256"):
        return str(sidecar["artifact_sha256"])
    path = artifact_path()
    return _sha256_file(path) if path.exists() else ""


def save_bundle(bundle: Dict[str, Any], metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Persist a bundle atomically and bump the version pointer."""
    config.ensure_dirs()
    target = artifact_path()
    if target.exists():  # keep one rollback copy
        try:
            os.replace(target, config.ARTIFACT_DIR / BACKUP_FILE)
        except OSError:
            pass

    tmp = target.with_suffix(".joblib.tmp")
    joblib.dump(bundle, tmp, compress=3)
    os.replace(tmp, target)

    sidecar = {
        "version": current_version() + 1,
        "artifact_sha256": _sha256_file(target),
        **metadata,
    }
    sidecar_tmp = sidecar_path().with_suffix(".json.tmp")
    sidecar_tmp.write_text(json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(sidecar_tmp, sidecar_path())
    return sidecar


def load_bundle() -> Optional[Dict[str, Any]]:
    path = artifact_path()
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None
