"""Poker44 miner — serves trained behavioral bot-detection scores.

The heavy lifting lives in ``poker44/detector`` (trainable, hot-reloadable). This
entrypoint only:
  * loads .env (via ``poker44.detector.config``),
  * scores each validator chunk through the current model artifact, and
  * publishes a transparent, verifiable ``model_manifest``.

Model identity is defined in ``poker44/detector/model.py`` and can be overridden
by the ``POKER44_MODEL_*`` environment variables.
"""

# from __future__ import annotations

import time
from pathlib import Path
from typing import Tuple

import bittensor as bt

# Importing config first performs the single load_dotenv() for the process, so
# POKER44_MODEL_* / wallet values from .env are visible to the manifest builder.
from poker44.detector import config as detector_config  # noqa: F401
from poker44.detector import model as model_identity
from poker44.detector.runtime import DetectorRuntime
from poker44.base.miner import BaseMinerNeuron
from poker44.utils.model_manifest import (
    build_local_model_manifest,
    evaluate_manifest_compliance,
    manifest_digest,
)
from poker44.validator.synapse import DetectionSynapse


class Miner(BaseMinerNeuron):
    """Trained behavioral detector miner with automatic model hot-reload."""

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)
        bt.logging.info("🤖 Poker44 behavioral-detector miner started")

        self.runtime = DetectorRuntime.get()
        repo_root = Path(__file__).resolve().parents[1]
        implementation_files = [
            Path(__file__).resolve(),
            (repo_root / "poker44" / "detector" / "features.py").resolve(),
            (repo_root / "poker44" / "detector" / "model.py").resolve(),
        ]
        self.model_manifest = build_local_model_manifest(
            repo_root=repo_root,
            implementation_files=[p for p in implementation_files if p.exists()],
            defaults={
                "model_name": model_identity.MODEL_NAME,
                "model_version": model_identity.MODEL_VERSION,
                "framework": model_identity.FRAMEWORK,
                "license": "MIT",
                "open_source": True,
                "inference_mode": "remote",
                "notes": model_identity.MODEL_NOTES,
                "training_data_statement": model_identity.TRAINING_DATA_STATEMENT,
                "training_data_sources": ["poker44-public-benchmark"],
                "private_data_attestation": model_identity.PRIVATE_DATA_ATTESTATION,
                "data_attestation": model_identity.DATA_ATTESTATION,
                # repo_url / repo_commit come from .env (POKER44_MODEL_REPO_URL /
                # POKER44_MODEL_REPO_COMMIT); they must point at THIS miner's repo.
            },
        )
        self.manifest_compliance = evaluate_manifest_compliance(self.model_manifest)
        self.manifest_digest = manifest_digest(self.model_manifest)
        self._log_manifest_startup(repo_root)
        bt.logging.info(f"Axon created: {self.axon}")

    def _log_manifest_startup(self, repo_root: Path) -> None:
        bt.logging.info(
            f"Model family={self.runtime.model_family} trained={self.runtime.is_trained()} "
            f"artifact_sha256={self.runtime.artifact_sha256()[:12]}"
        )
        bt.logging.info(
            f"Miner transparency status: {self.manifest_compliance['status']} "
            f"(missing_fields={self.manifest_compliance['missing_fields']}, "
            f"policy_violations={self.manifest_compliance['policy_violations']})"
        )
        bt.logging.info(
            f"Manifest | model={self.model_manifest.get('model_name', '')} "
            f"version={self.model_manifest.get('model_version', '')} "
            f"repo={self.model_manifest.get('repo_url', '')} "
            f"commit={self.model_manifest.get('repo_commit', '')} "
            f"digest={self.manifest_digest[:12]} "
            f"impl_sha256={self.model_manifest.get('implementation_sha256', '')[:12]}"
        )
        if self.manifest_compliance["status"] != "transparent":
            bt.logging.warning(
                "Manifest is not yet transparent. Set POKER44_MODEL_REPO_URL (your own repo) and "
                "POKER44_MODEL_REPO_COMMIT (a real commit sha) in .env to reach transparent status."
            )

    def _live_manifest(self) -> dict:
        manifest = dict(self.model_manifest)
        artifact_sha = self.runtime.artifact_sha256()
        if artifact_sha:
            manifest["artifact_sha256"] = artifact_sha
        manifest["model_family"] = self.runtime.model_family
        return manifest

    async def forward(self, synapse: DetectionSynapse) -> DetectionSynapse:
        """Return one bot-risk score per received chunk."""
        chunks = synapse.chunks or []
        scores = self.runtime.score_chunks(chunks)
        synapse.risk_scores = scores
        synapse.predictions = [s >= 0.5 for s in scores]
        synapse.model_manifest = self._live_manifest()
        bt.logging.info(
            f"Scored {len(chunks)} chunks | family={self.runtime.model_family} "
            f"trained={self.runtime.is_trained()} "
            f"mean_score={(sum(scores) / len(scores)) if scores else 0:.3f}"
        )
        return synapse

    async def blacklist(self, synapse: DetectionSynapse) -> Tuple[bool, str]:
        return self.common_blacklist(synapse)

    async def priority(self, synapse: DetectionSynapse) -> float:
        return self.caller_priority(synapse)


if __name__ == "__main__":
    with Miner() as miner:
        bt.logging.info("Poker44 miner running...")
        while True:
            bt.logging.info(
                f"Miner UID: {miner.uid} | Incentive: {miner.metagraph.I[miner.uid]} | "
                f"model_family={miner.runtime.model_family} trained={miner.runtime.is_trained()}"
            )
            time.sleep(5 * 60)
