"""Model Blind-Spot Insights — factual diagnostics from real evaluations & logs.

Never fabricates statistics; clearly flags metrics that cannot be computed yet
(e.g., when SQLite prediction history has zero reviewed runs).
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

from history_store import list_predictions


def compute_blind_spot_insights(
    trained_metrics: Optional[dict],
    dataset_summary: Optional[dict],
    *,
    max_confusions: int = 10,
) -> Dict[str, object]:
    """Summarize real confused class pairs, underrepresented classes, calibration & logged errors."""
    confusions: List[Dict[str, object]] = []
    calibration_rows: List[Dict[str, object]] = []
    if trained_metrics and "domains" in trained_metrics:
        for dom, dm in trained_metrics["domains"].items():
            classes = dm.get("classes", [])
            cm = dm.get("confusion_matrix", [])
            for ri, row in enumerate(cm):
                row_sum = max(1, sum(row))
                for ci, count in enumerate(row):
                    if ri != ci and count > 0 and ri < len(classes) and ci < len(classes):
                        confusions.append(
                            {
                                "domain": dom,
                                "actual": str(classes[ri]).replace("_", " "),
                                "predicted": str(classes[ci]).replace("_", " "),
                                "count": int(count),
                                "rate_pct": round((count / row_sum) * 100.0, 1),
                            }
                        )
            sb = dm.get("shortcut_baselines", {})
            best_sb = max(float(sb.get("metadata_only", 0)), float(sb.get("image_size_only", 0)), float(sb.get("mean_rgb_only", 0)))
            calibration_rows.append(
                {
                    "domain": dom,
                    "test_accuracy_pct": round(float(dm.get("test_accuracy", 0)) * 100.0, 1),
                    "shortcut_pct": round(best_sb * 100.0, 1),
                    "gap_pts": round((float(dm.get("test_accuracy", 0)) - best_sb) * 100.0, 1),
                    "ece_raw": round(float(dm.get("ece_raw", 0)), 4),
                    "ece_cal": round(float(dm.get("ece_calibrated", 0)), 4),
                    "brier": round(float(dm.get("brier", 0)), 4),
                    "n_test": int(dm.get("n_test", 0)),
                }
            )
    confusions.sort(key=lambda x: (-int(x["count"]), -float(x["rate_pct"])))

    # Underrepresented classes & split gaps from real manifest summary
    underrepresented: List[Dict[str, object]] = []
    if dataset_summary and dataset_summary.get("class_counts"):
        sorted_cls = sorted(dataset_summary["class_counts"], key=lambda x: int(x["count"]))
        underrepresented = sorted_cls[:8]

    # Real logged disagreements / corrections from SQLite history (no fabricated logs)
    rows = list_predictions(limit=500)
    logged_stats: Dict[str, object]
    if not rows:
        logged_stats = {
            "available": False,
            "message": "No stored Studio predictions yet. Save runs or corrections in Studio to populate live error and disagreement tracking.",
        }
    else:
        disagreements = 0
        corrections = Counter()
        ood_n = 0
        unc_n = 0
        for r in rows:
            if r.get("is_ood"):
                ood_n += 1
            if r.get("is_uncertain"):
                unc_n += 1
            p_lbl = str(r.get("primary_label") or "").lower().replace("_", " ").strip()
            c_lbl = str(r.get("clip_top1") or "").lower().replace("_", " ").strip()
            if c_lbl and p_lbl and p_lbl != c_lbl and p_lbl not in c_lbl and c_lbl not in p_lbl:
                disagreements += 1
            if r.get("feedback_status") in ("corrected", "retrain_candidate") and r.get("human_label"):
                corrections[f"{r['primary_label']} → {r['human_label']}"] += 1
        logged_stats = {
            "available": True,
            "total_runs": len(rows),
            "ood_count": ood_n,
            "uncertain_count": unc_n,
            "disagreement_count": disagreements,
            "top_corrections": corrections.most_common(5),
        }

    return {
        "top_confusions": confusions[:max_confusions],
        "calibration_rows": calibration_rows,
        "underrepresented_classes": underrepresented,
        "pv_missing_from_train": (dataset_summary or {}).get("plantvillage_missing_from_train", []),
        "roads_missing_from_test": (dataset_summary or {}).get("roads_missing_from_test", []),
        "logged_stats": logged_stats,
    }
