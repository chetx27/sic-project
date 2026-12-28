"""Persistent local prediction history and human-feedback queue (SQLite).

Stores real inspection records, user-verified corrections, and retraining
candidates. Human feedback is NEVER automatically ingested into model training;
it must be reviewed and exported explicitly via CSV/JSON.
"""

from __future__ import annotations

import csv
import io
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "history.sqlite3"


def _connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            filename TEXT NOT NULL,
            image_sha256 TEXT,
            primary_label TEXT NOT NULL,
            primary_confidence REAL NOT NULL,
            primary_source TEXT NOT NULL,
            clip_top1 TEXT,
            timm_top1 TEXT,
            trained_domain TEXT,
            ood_distance REAL,
            is_ood INTEGER NOT NULL DEFAULT 0,
            is_uncertain INTEGER NOT NULL DEFAULT 0,
            latency_ms REAL,
            backbone_id TEXT,
            human_label TEXT,
            feedback_status TEXT NOT NULL DEFAULT 'unreviewed',
            notes TEXT NOT NULL DEFAULT ''
        )
        """
    )
    conn.commit()
    return conn


def log_prediction(
    *,
    filename: str,
    primary_label: str,
    primary_confidence: float,
    primary_source: str,
    clip_top1: Optional[str] = None,
    timm_top1: Optional[str] = None,
    trained_domain: Optional[str] = None,
    ood_distance: Optional[float] = None,
    is_ood: bool = False,
    is_uncertain: bool = False,
    latency_ms: float = 0.0,
    backbone_id: str = "",
    image_sha256: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                created_at, filename, image_sha256, primary_label, primary_confidence,
                primary_source, clip_top1, timm_top1, trained_domain, ood_distance,
                is_ood, is_uncertain, latency_ms, backbone_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                filename,
                image_sha256,
                primary_label,
                float(primary_confidence),
                primary_source,
                clip_top1,
                timm_top1,
                trained_domain,
                float(ood_distance) if ood_distance is not None else None,
                1 if is_ood else 0,
                1 if is_uncertain else 0,
                float(latency_ms),
                backbone_id,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def list_predictions(
    *,
    search: str = "",
    status_filter: str = "all",
    limit: int = 200,
    db_path: Path = DEFAULT_DB_PATH,
) -> List[Dict[str, object]]:
    conn = _connect(db_path)
    try:
        clauses: List[str] = []
        params: List[object] = []
        if search.strip():
            like = f"%{search.strip()}%"
            clauses.append("(filename LIKE ? OR primary_label LIKE ? OR COALESCE(human_label, '') LIKE ?)")
            params.extend([like, like, like])
        if status_filter != "all":
            clauses.append("feedback_status = ?")
            params.append(status_filter)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM predictions {where} ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def update_feedback(
    row_id: int,
    *,
    feedback_status: str,
    human_label: str = "",
    notes: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    allowed = {"unreviewed", "accepted", "corrected", "rejected", "retrain_candidate"}
    if feedback_status not in allowed:
        raise ValueError(f"Invalid feedback_status '{feedback_status}'. Choose from {sorted(allowed)}.")
    conn = _connect(db_path)
    try:
        conn.execute(
            "UPDATE predictions SET feedback_status = ?, human_label = ?, notes = ? WHERE id = ?",
            (feedback_status, human_label.strip(), notes.strip(), int(row_id)),
        )
        conn.commit()
    finally:
        conn.close()


def delete_prediction(row_id: int, db_path: Path = DEFAULT_DB_PATH) -> None:
    conn = _connect(db_path)
    try:
        conn.execute("DELETE FROM predictions WHERE id = ?", (int(row_id),))
        conn.commit()
    finally:
        conn.close()


def export_history_csv(rows: List[Dict[str, object]]) -> str:
    if not rows:
        return ""
    fieldnames = list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def get_tracking_summary(db_path: Path = DEFAULT_DB_PATH) -> Dict[str, object]:
    """Compute real live aggregate tracking stats from the local SQLite history table."""
    conn = _connect(db_path)
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()]
    finally:
        conn.close()

    total = len(rows)
    status_counts: Dict[str, int] = {
        "unreviewed": 0,
        "accepted": 0,
        "corrected": 0,
        "rejected": 0,
        "retrain_candidate": 0,
    }
    domain_counts: Dict[str, int] = {}
    ood_n = 0
    unc_n = 0
    lats: List[float] = []
    for r in rows:
        st_name = str(r.get("feedback_status") or "unreviewed")
        status_counts[st_name] = status_counts.get(st_name, 0) + 1
        dom = str(r.get("trained_domain") or "unrouted")
        domain_counts[dom] = domain_counts.get(dom, 0) + 1
        if r.get("is_ood"):
            ood_n += 1
        if r.get("is_uncertain"):
            unc_n += 1
        if r.get("latency_ms") is not None:
            lats.append(float(r["latency_ms"]))

    reviewed = total - status_counts["unreviewed"]
    decided = status_counts["accepted"] + status_counts["corrected"] + status_counts["rejected"]
    agreement_rate = round(status_counts["accepted"] / decided, 4) if decided > 0 else None
    avg_latency = round(sum(lats) / len(lats), 1) if lats else None
    return {
        "total_logged": total,
        "reviewed_count": reviewed,
        "status_counts": status_counts,
        "domain_counts": dict(sorted(domain_counts.items(), key=lambda kv: -kv[1])),
        "ood_count": ood_n,
        "uncertain_count": unc_n,
        "retrain_count": status_counts["retrain_candidate"],
        "agreement_rate": agreement_rate,
        "avg_latency_ms": avg_latency,
        "recent": rows[:8],
    }
