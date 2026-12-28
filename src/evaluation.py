"""
Real model evaluation, confidence calibration, and reporting module.

Generates strictly real held-out test metrics (never hardcoded placeholders):
- Accuracy, Top-3 accuracy, macro/weighted precision, recall, F1
- Per-class metrics and confusion matrix
- Expected Calibration Error (ECE) & reliability diagram bins
- Confidence histogram (correct vs. incorrect predictions)
- Unified `web_metrics_bundle.json` summary export helper (legacy Next.js consumer removed; retained for compatibility)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

DEFAULT_IMAGE_SIZE: Tuple[int, int] = (224, 224)


def compute_ece_and_bins(
    confidences: np.ndarray,
    correctness: np.ndarray,
    num_bins: int = 10,
) -> Tuple[float, List[Dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and reliability-diagram bins."""
    if len(confidences) == 0:
        return 0.0, []

    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    bins: List[Dict[str, float]] = []
    n_total = float(len(confidences))

    for i in range(num_bins):
        low, high = float(edges[i]), float(edges[i + 1])
        if i == num_bins - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)
        count = int(mask.sum())
        if count == 0:
            bins.append(
                {
                    "bin_start": round(low, 2),
                    "bin_end": round(high, 2),
                    "count": 0,
                    "avg_confidence": 0.0,
                    "accuracy": 0.0,
                }
            )
            continue
        avg_conf = float(confidences[mask].mean())
        acc = float(correctness[mask].mean())
        ece += (count / n_total) * abs(acc - avg_conf)
        bins.append(
            {
                "bin_start": round(low, 2),
                "bin_end": round(high, 2),
                "count": count,
                "avg_confidence": round(avg_conf, 4),
                "accuracy": round(acc, 4),
            }
        )

    return round(float(ece), 5), bins


def compute_temperature_scaled_ece(
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    eps: float = 1e-7,
) -> Dict[str, float]:
    """
    Estimate an optimal post-hoc temperature scalar `T` on log-probabilities
    via grid search minimizing Negative Log-Likelihood (NLL).
    """
    probs = np.clip(np.asarray(y_pred_probs, dtype=np.float64), eps, 1.0)
    log_probs = np.log(probs)
    y_idx = np.asarray(y_true, dtype=np.int64)

    def _softmax(z: np.ndarray) -> np.ndarray:
        shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(shifted)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    raw_conf = np.max(probs, axis=1)
    raw_correct = (np.argmax(probs, axis=1) == y_idx).astype(np.float64)
    raw_ece, _ = compute_ece_and_bins(raw_conf, raw_correct)

    best_t = 1.0
    best_nll = float("inf")
    for temp in np.linspace(0.5, 3.0, 51):
        scaled = _softmax(log_probs / temp)
        nll = float(-np.mean(np.log(np.clip(scaled[np.arange(len(y_idx)), y_idx], eps, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(temp)

    cal_probs = _softmax(log_probs / best_t)
    cal_conf = np.max(cal_probs, axis=1)
    cal_correct = (np.argmax(cal_probs, axis=1) == y_idx).astype(np.float64)
    cal_ece, _ = compute_ece_and_bins(cal_conf, cal_correct)
    return {
        "optimal_temperature": round(best_t, 3),
        "raw_ece": raw_ece,
        "calibrated_ece": cal_ece,
        "best_nll": round(best_nll, 5),
    }


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred_probs: np.ndarray,
    class_names: Sequence[str],
    category: str = "unknown",
) -> Dict[str, object]:
    """Compute complete classification, confusion-matrix, and calibration metrics."""
    y_t = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_pred_probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != len(class_names):
        raise ValueError(
            f"Expected probs shape (N, {len(class_names)}), got {probs.shape}."
        )
    if len(y_t) != len(probs):
        raise ValueError("y_true and y_pred_probs must have the same length.")

    y_pred = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    correctness = (y_pred == y_t).astype(np.float64)

    acc = float(accuracy_score(y_t, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_t, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_t, y_pred, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_t,
        y_pred,
        labels=list(range(len(class_names))),
        average=None,
        zero_division=0,
    )

    k = min(3, len(class_names))
    top_k_indices = np.argsort(probs, axis=1)[:, -k:]
    top_k_acc = float(
        np.mean([y_t[i] in top_k_indices[i] for i in range(len(y_t))])
    )

    cm = confusion_matrix(y_t, y_pred, labels=list(range(len(class_names))))
    ece, reliability_bins = compute_ece_and_bins(confidences, correctness)
    temp_cal = compute_temperature_scaled_ece(y_t, probs)

    per_class = [
        {
            "class_name": str(name),
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1": round(float(per_f1[idx]), 4),
            "support": int(per_sup[idx]),
        }
        for idx, name in enumerate(class_names)
    ]

    return {
        "category": category,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "num_samples": int(len(y_t)),
        "class_names": list(class_names),
        "accuracy": round(acc, 4),
        f"top{k}_accuracy": round(top_k_acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "mean_confidence": round(float(confidences.mean()), 4),
        "mean_confidence_correct": round(float(confidences[correctness == 1].mean()), 4)
        if np.any(correctness == 1)
        else 0.0,
        "mean_confidence_incorrect": round(float(confidences[correctness == 0].mean()), 4)
        if np.any(correctness == 0)
        else 0.0,
        "ece": ece,
        "temperature_scaling": temp_cal,
        "reliability_bins": reliability_bins,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]],
    class_names: Sequence[str],
    category: str,
    output_path: Path,
) -> Path:
    import matplotlib.pyplot as plt
    import seaborn as sns

    arr = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 0.8), max(5, len(class_names) * 0.65)))
    sns.heatmap(
        arr,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title(f"{category.title()} — Test Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_training_curves(
    history_json: Dict[str, object],
    category: str,
    output_path: Path,
) -> Path:
    import matplotlib.pyplot as plt

    epochs = history_json["epochs"]
    metrics = history_json["metrics"]
    ft_start = history_json.get("fine_tune_start_epoch")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, metrics.get("accuracy", []), label="Train Acc")
    axes[0].plot(epochs, metrics.get("val_accuracy", []), label="Val Acc")
    axes[0].set_title(f"{category.title()} — Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")

    axes[1].plot(epochs, metrics.get("loss", []), label="Train Loss")
    axes[1].plot(epochs, metrics.get("val_loss", []), label="Val Loss")
    axes[1].set_title(f"{category.title()} — Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")

    for ax in axes:
        if ft_start is not None:
            ax.axvline(ft_start, linestyle="--", color="gray", label="Fine-tune start")
        ax.legend()
        ax.grid(alpha=0.25)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_calibration_curve(
    reliability_bins: Sequence[Dict[str, float]],
    ece: float,
    category: str,
    output_path: Path,
) -> Path:
    import matplotlib.pyplot as plt

    non_empty = [b for b in reliability_bins if b["count"] > 0]
    confs = [b["avg_confidence"] for b in non_empty]
    accs = [b["accuracy"] for b in non_empty]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.plot(confs, accs, marker="o", linewidth=2, label=f"Model (ECE={ece:.3f})")
    ax.set_title(f"{category.title()} — Reliability Diagram")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def evaluate_category_model(
    category: str,
    model_path: Path | str,
    processed_dir: Path | str = Path("dataset/processed"),
    reports_dir: Path | str = Path("models/reports"),
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    save_plots: bool = True,
) -> Dict[str, object]:
    """Run real held-out test evaluation for a trained `.keras` classifier."""
    import tensorflow as tf  # type: ignore

    from src.preprocessing import build_tf_datasets

    m_path = Path(model_path)
    if not m_path.exists() or m_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"Model '{m_path}' is missing or an empty 0-byte placeholder. "
            "Train it in Google Colab (`notebooks/model_training.ipynb`) first."
        )

    _train_ds, _val_ds, test_ds, class_names = build_tf_datasets(
        processed_dir=processed_dir,
        category=category,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="categorical",
    )

    model = tf.keras.models.load_model(m_path)
    y_true_chunks = []
    y_prob_chunks = []
    for batch_x, batch_y in test_ds:
        y_true_chunks.append(np.argmax(batch_y.numpy(), axis=1))
        y_prob_chunks.append(model.predict(batch_x, verbose=0))

    y_true = np.concatenate(y_true_chunks, axis=0)
    y_probs = np.concatenate(y_prob_chunks, axis=0)

    metrics = compute_classification_metrics(y_true, y_probs, class_names, category=category)
    out_dir = Path(reports_dir) / category
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Attach training history if present
    history_path = out_dir / "training_history.json"
    history_json = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else None

    if save_plots:
        plot_confusion_matrix(metrics["confusion_matrix"], class_names, category, out_dir / "confusion_matrix.png")
        plot_calibration_curve(metrics["reliability_bins"], metrics["ece"], category, out_dir / "calibration_curve.png")
        if history_json is not None:
            plot_training_curves(history_json, category, out_dir / "training_curves.png")

    return metrics


def aggregate_evaluation_summary(
    reports_dir: Path | str = Path("models/reports"),
    output_path: Optional[Path | str] = None,
) -> Dict[str, object]:
    """
    Combine real per-category `metrics.json` (+ optional `training_history.json`)
    files into a single bundle that can be imported directly into the Next.js
    Analytics Dashboard.
    """
    base = Path(reports_dir)
    categories: Dict[str, object] = {}
    if base.exists():
        for child in sorted(base.iterdir()):
            if not child.is_dir():
                continue
            m_file = child / "metrics.json"
            if not m_file.exists():
                continue
            metrics = json.loads(m_file.read_text(encoding="utf-8"))
            h_file = child / "training_history.json"
            t_file = child / "training_summary.json"
            categories[child.name] = {
                "metrics": metrics,
                "training_history": json.loads(h_file.read_text(encoding="utf-8")) if h_file.exists() else None,
                "training_summary": json.loads(t_file.read_text(encoding="utf-8")) if t_file.exists() else None,
            }

    bundle = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "colab_evaluation",
        "categories": categories,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained domain classifiers on held-out test sets.")
    parser.add_argument("--processed-dir", type=Path, default=Path("dataset/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models/classifiers"))
    parser.add_argument("--reports-dir", type=Path, default=Path("models/reports"))
    parser.add_argument("--categories", nargs="*", default=["animals", "crops", "fruits", "roads"])
    parser.add_argument("--bundle-out", type=Path, default=Path("models/reports/web_metrics_bundle.json"))
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    for cat in args.categories:
        metrics = evaluate_category_model(
            category=cat,
            model_path=args.models_dir / f"{cat}.keras",
            processed_dir=args.processed_dir,
            reports_dir=args.reports_dir,
            save_plots=not args.no_plots,
        )
        print(f"[{cat}] accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} ece={metrics['ece']:.4f}")
    bundle = aggregate_evaluation_summary(args.reports_dir, args.bundle_out)
    print(f"Saved web analytics bundle to: {args.bundle_out} ({len(bundle['categories'])} categories)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
