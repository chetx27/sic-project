"""Consent-gated active learning and feedback queue utilities for FieldLens.

Wraps history_store.py so predictions are only saved with user consent,
uncertain/OOD items surface cleanly for human review, and approved corrections
export explicitly for offline retraining — NEVER auto-training on user uploads.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from history_store import (
    DEFAULT_DB_PATH,
    export_history_csv,
    get_tracking_summary,
    list_predictions,
    log_prediction,
    update_feedback,
)

APPROVED_STATUSES = {"accepted", "corrected", "retrain_candidate"}


def save_consented_prediction(
    *,
    consent_granted: bool,
    filename: str,
    primary_label: str,
    primary_confidence: float,
    primary_source: str,
    clip_top1: str = "",
    timm_top1: str = "",
    trained_domain: str | None = None,
    ood_distance: float | None = None,
    is_ood: bool = False,
    is_uncertain: bool = False,
    latency_ms: float = 0.0,
    backbone_id: str = "",
    image_sha256: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> int | None:
    """Persist a run ONLY when consent_granted is True."""
    if not consent_granted:
        return None
    return log_prediction(
        filename=filename,
        primary_label=primary_label,
        primary_confidence=primary_confidence,
        primary_source=primary_source,
        clip_top1=clip_top1,
        timm_top1=timm_top1,
        trained_domain=trained_domain,
        ood_distance=ood_distance,
        is_ood=is_ood,
        is_uncertain=is_uncertain,
        latency_ms=latency_ms,
        backbone_id=backbone_id,
        image_sha256=image_sha256,
        db_path=db_path,
    )


def get_uncertain_queue(limit: int = 100, db_path: Path = DEFAULT_DB_PATH) -> List[Dict[str, object]]:
    """Return unreviewed items flagged uncertain or OOD for human verification."""
    rows = list_predictions(status_filter="unreviewed", limit=limit, db_path=db_path)
    return [r for r in rows if r.get("is_uncertain") or r.get("is_ood")]


def approve_correction(
    row_id: int,
    corrected_label: str,
    notes: str = "",
    mark_retrain: bool = True,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    status = "retrain_candidate" if mark_retrain else "corrected"
    update_feedback(row_id, feedback_status=status, human_label=corrected_label, notes=notes, db_path=db_path)


def export_approved_retraining_bundle(db_path: Path = DEFAULT_DB_PATH) -> Dict[str, object]:
    """Export human-reviewed approved rows ONLY. Never triggers automatic training."""
    rows = list_predictions(limit=1000, db_path=db_path)
    approved = [r for r in rows if str(r.get("feedback_status")) in APPROVED_STATUSES]
    payload = {
        "schema_version": "1.0",
        "auto_train_allowed": False,
        "approved_count": len(approved),
        "records": approved,
    }
    return {
        "approved_count": len(approved),
        "json_text": json.dumps(payload, indent=2),
        "csv_text": export_history_csv(approved),
        "summary": get_tracking_summary(db_path=db_path),
    }
