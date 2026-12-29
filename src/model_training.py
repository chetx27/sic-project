"""
Two-stage transfer learning training pipeline (Google Colab & local CLI).

Stage 1: Frozen pretrained backbone -> train custom classification head.
Stage 2: Selectively unfreeze top backbone layers -> fine-tune with low LR.

Also provides optional export helpers for Colab-trained Keras models
(TensorFlow.js / ONNX) or Hugging Face Hub uploads.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from src.model_development import (
    DEFAULT_IMAGE_SIZE,
    SUPPORTED_BACKBONES,
    ModelConfig,
    build_classifier_model,
    compile_model,
    compute_balanced_class_weights,
    unfreeze_for_fine_tuning,
)


@dataclass
class TrainingConfig:
    """Hyperparameters and export settings for domain classifier training."""

    backbone: str = "mobilenet_v2"
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE
    batch_size: int = 32
    seed: int = 42
    # Stage 1 (frozen backbone)
    stage1_epochs: int = 12
    stage1_lr: float = 1e-3
    # Stage 2 (fine-tuning)
    stage2_epochs: int = 15
    stage2_lr: float = 1e-5
    fine_tune_last_n: int = 35
    # Regularization & callbacks
    dropout_rate: float = 0.30
    head_dropout_rate: float = 0.20
    dense_units: int = 256
    label_smoothing: float = 0.05
    early_stopping_patience: int = 5
    reduce_lr_patience: int = 2
    use_class_weights: bool = True
    # Exports
    export_tfjs: bool = False
    export_onnx: bool = False
    hf_repo_id: Optional[str] = None

    def validate(self) -> None:
        if self.backbone not in SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone: {self.backbone}")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.stage1_epochs <= 0:
            raise ValueError("stage1_epochs must be positive.")
        if self.stage2_epochs < 0:
            raise ValueError("stage2_epochs cannot be negative.")
        if self.stage1_lr <= 0 or self.stage2_lr <= 0:
            raise ValueError("Learning rates must be positive.")


def discover_processed_categories(processed_dir: Path | str) -> List[str]:
    """Auto-detect trained-ready categories inside `dataset/processed/`."""
    base = Path(processed_dir)
    if not base.exists():
        raise FileNotFoundError(
            f"Processed dataset directory not found: '{base}'. "
            "Run `python src/preprocessing.py --raw-dir dataset/raw --output-dir dataset/processed` first."
        )
    categories: List[str] = []
    for child in sorted(base.iterdir()):
        if not child.is_dir() or child.name.startswith(".") or child.name == "reports":
            continue
        if all((child / split).is_dir() for split in ("train", "validation", "test")):
            categories.append(child.name)
    if not categories:
        raise ValueError(
            f"No valid processed category folders (with train/validation/test) found in '{base}'."
        )
    return categories


def merge_training_histories(
    stage1_history: Dict[str, List[float]],
    stage2_history: Optional[Dict[str, List[float]]] = None,
) -> Dict[str, object]:
    """
    Merge Stage-1 (frozen) and Stage-2 (fine-tuned) Keras history dicts into a
    single JSON-serializable object with a `fine_tune_start_epoch` marker.
    """
    stage1_epochs = len(stage1_history.get("loss", []))
    all_keys = sorted(
        set(stage1_history.keys()) | set((stage2_history or {}).keys())
    )
    merged: Dict[str, List[float]] = {}
    for key in all_keys:
        s1_vals = [float(v) for v in stage1_history.get(key, [])]
        s2_vals = [float(v) for v in (stage2_history or {}).get(key, [])]
        merged[key] = s1_vals + s2_vals

    return {
        "epochs": list(range(1, len(merged.get("loss", [])) + 1)),
        "fine_tune_start_epoch": stage1_epochs + 1 if stage2_history else None,
        "metrics": merged,
    }


def _save_labels_file(path: Path, category: str, class_names: Sequence[str], backbone: str, image_size: tuple[int, int]) -> None:
    payload = {
        "category": category,
        "backbone": backbone,
        "image_size": list(image_size),
        "preprocessing": "mobilenet_v2_minus1_to_1",
        "class_names": list(class_names),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def export_model_to_tfjs(
    keras_model_path: Path | str,
    output_dir: Path | str,
    labels_path: Optional[Path | str] = None,
    quantize_float16: bool = True,
) -> Path:
    """
    Convert a saved `.keras` model into TensorFlow.js format (`model.json` +
    weight shards) so the Next.js web app runs it directly in the browser with
    no backend server.
    """
    model_path = Path(keras_model_path)
    out_dir = Path(output_dir)
    if not model_path.exists() or model_path.stat().st_size == 0:
        raise FileNotFoundError(f"Trained Keras model not found or empty: '{model_path}'")

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "tensorflowjs.converters.converter",
        "--input_format=keras",
        "--output_format=tfjs_layers_model",
    ]
    if quantize_float16:
        cmd.append("--quantize_float16=*")
    cmd.extend([str(model_path), str(out_dir)])

    try:
        subprocess.run(cmd, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError(
            "TensorFlow.js conversion failed. In Google Colab, install it first:\n"
            "  !pip install -q tensorflowjs\n"
            f"Original error: {exc}"
        ) from exc

    if labels_path and Path(labels_path).exists():
        shutil.copy2(labels_path, out_dir / "labels.json")
    return out_dir


def export_model_to_onnx(
    keras_model_path: Path | str,
    output_path: Path | str,
    opset: int = 13,
) -> Path:
    """Optional ONNX export (requires `tf2onnx`)."""
    model_path = Path(keras_model_path)
    out_path = Path(output_path)
    if not model_path.exists() or model_path.stat().st_size == 0:
        raise FileNotFoundError(f"Trained Keras model not found or empty: '{model_path}'")

    import tensorflow as tf  # type: ignore
    import tf2onnx  # type: ignore

    model = tf.keras.models.load_model(model_path)
    spec = (tf.TensorSpec((None, *model.input_shape[1:]), tf.float32, name="image_input"),)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tf2onnx.convert.from_keras(model, input_signature=spec, opset=opset, output_path=str(out_path))
    return out_path


def push_artifacts_to_hf_hub(
    repo_id: str,
    local_dir: Path | str,
    token: Optional[str] = None,
    private: bool = False,
) -> str:
    """
    Upload trained models, `labels.json`, metrics, and TF.js exports to a
    Hugging Face Model Hub repository.
    """
    try:
        from huggingface_hub import HfApi  # type: ignore
    except ImportError as exc:
        raise ImportError("Install `huggingface_hub` first: pip install huggingface_hub") from exc

    hf_token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload trained classifiers and evaluation artifacts ({datetime.now(timezone.utc).date()})",
    )
    return f"https://huggingface.co/{repo_id}"


def train_category_model(
    category: str,
    processed_dir: Path | str = Path("dataset/processed"),
    models_dir: Path | str = Path("models/classifiers"),
    reports_dir: Path | str = Path("models/reports"),
    config: Optional[TrainingConfig] = None,
) -> Dict[str, object]:

    import tensorflow as tf

    from src.preprocessing import build_tf_datasets

    cfg = config or TrainingConfig()
    cfg.validate()

    tf.keras.utils.set_random_seed(cfg.seed)
    start_time = time.perf_counter()

    processed_path = Path(processed_dir)
    models_path = Path(models_dir)
    reports_path = Path(reports_dir) / category

    models_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, _test_ds, class_names = build_tf_datasets(
        processed_dir=processed_path,
        category=category,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        label_mode="categorical",
    )

    num_classes = len(class_names)

    class_weights = None

    if cfg.use_class_weights:
        class_weights = compute_balanced_class_weights(
            processed_path / category / "train",
            class_names,
        )

    model_cfg = ModelConfig(
        backbone=cfg.backbone,
        image_size=cfg.image_size,
        dropout_rate=cfg.dropout_rate,
        head_dropout_rate=cfg.head_dropout_rate,
        dense_units=cfg.dense_units,
        label_smoothing=cfg.label_smoothing,
        include_internal_preprocessing=False,
    )

    model, base_model = build_classifier_model(
        num_classes=num_classes,
        config=model_cfg,
        model_name=f"{category}_{cfg.backbone}",
    )

    best_model_path = models_path / f"{category}.keras"

    stage1_best_path = models_path / f"{category}_stage1_best.keras"
    stage2_best_path = models_path / f"{category}_stage2_best.keras"

    # Remove old stage checkpoints from previous runs.
    for path in (stage1_best_path, stage2_best_path):
        if path.exists():
            path.unlink()

    labels_path = models_path / f"{category}_labels.json"

    _save_labels_file(
        labels_path,
        category,
        class_names,
        cfg.backbone,
        cfg.image_size,
    )

    def make_callbacks(stage_name: str, checkpoint_path: Path):
        return [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
                verbose=1,
            ),

            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=cfg.early_stopping_patience,
                restore_best_weights=True,
                verbose=1,
            ),

            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.3,
                patience=cfg.reduce_lr_patience,
                min_lr=1e-7,
                verbose=1,
            ),

            tf.keras.callbacks.CSVLogger(
                str(reports_path / f"{stage_name}_log.csv"),
                append=False,
            ),
        ]

    # ==========================================
    # STAGE 1: Train classification head
    # ==========================================

    compile_model(
        model,
        learning_rate=cfg.stage1_lr,
        label_smoothing=cfg.label_smoothing,
        num_classes=num_classes,
    )

    print(
        f"\n[{category.upper()}] Stage 1: "
        f"Training head ({cfg.stage1_epochs} epochs)"
    )

    hist1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.stage1_epochs,
        class_weight=class_weights,
        callbacks=make_callbacks("stage1", stage1_best_path),
        verbose=1,
    )

    # ==========================================
    # STAGE 2: Fine-tune pretrained backbone
    # ==========================================

    hist2_dict = None
    unfrozen_layers = 0

    if cfg.stage2_epochs > 0:

        unfrozen_layers = unfreeze_for_fine_tuning(
            base_model,
            fine_tune_last_n=cfg.fine_tune_last_n,
            freeze_batch_norm=True,
        )

        compile_model(
            model,
            learning_rate=cfg.stage2_lr,
            label_smoothing=cfg.label_smoothing,
            num_classes=num_classes,
        )

        print(
            f"\n[{category.upper()}] Stage 2: "
            f"Fine-tuning {unfrozen_layers} layers"
        )

        hist2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=cfg.stage2_epochs,
            class_weight=class_weights,
            callbacks=make_callbacks("stage2", stage2_best_path),
            verbose=1,
        )

        hist2_dict = hist2.history

    # ==========================================
    # SELECT BEST CHECKPOINT
    # ==========================================

    stage1_best_acc = max(hist1.history["val_accuracy"])

    stage2_best_acc = -1.0

    if hist2_dict and stage2_best_path.exists():
        stage2_best_acc = max(hist2_dict["val_accuracy"])

    if stage2_best_acc > stage1_best_acc:

        shutil.copy2(stage2_best_path, best_model_path)

        print("\nSelected Stage 2 checkpoint.")

    else:

        shutil.copy2(stage1_best_path, best_model_path)

        print("\nSelected Stage 1 checkpoint.")

    print(
        f"Best validation accuracy: "
        f"{max(stage1_best_acc, stage2_best_acc):.4f}"
    )

    # ==========================================
    # SAVE TRAINING HISTORY
    # ==========================================

    merged_history = merge_training_histories(
        hist1.history,
        hist2_dict,
    )

    history_path = reports_path / "training_history.json"

    history_path.write_text(
        json.dumps(merged_history, indent=2),
        encoding="utf-8",
    )

    # ==========================================
    # OPTIONAL EXPORTS
    # ==========================================

    if cfg.export_tfjs:

        tfjs_dir = models_path.parent / "tfjs" / category

        export_model_to_tfjs(
            best_model_path,
            tfjs_dir,
            labels_path=labels_path,
        )

    if cfg.export_onnx:

        onnx_path = models_path.parent / "onnx" / f"{category}.onnx"

        export_model_to_onnx(
            best_model_path,
            onnx_path,
        )

    # ==========================================
    # SAVE TRAINING SUMMARY
    # ==========================================

    elapsed_sec = round(
        time.perf_counter() - start_time,
        2,
    )

    summary = {
        "category": category,
        "class_names": class_names,
        "num_classes": num_classes,
        "backbone": cfg.backbone,
        "model_path": str(best_model_path),
        "labels_path": str(labels_path),
        "history_path": str(history_path),
        "class_weights": class_weights,
        "unfrozen_layers_stage2": unfrozen_layers,
        "training_seconds": elapsed_sec,
        "config": asdict(cfg),
    }

    (reports_path / "training_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    return summary


def train_all_categories(
    categories: Optional[Sequence[str]] = None,
    processed_dir: Path | str = Path("dataset/processed"),
    models_dir: Path | str = Path("models/classifiers"),
    reports_dir: Path | str = Path("models/reports"),
    config: Optional[TrainingConfig] = None,
) -> List[Dict[str, object]]:
    """Train one specialized model per category."""
    cfg = config or TrainingConfig()
    target_categories = list(categories) if categories else discover_processed_categories(processed_dir)
    results: List[Dict[str, object]] = []
    for cat in target_categories:
        results.append(
            train_category_model(
                category=cat,
                processed_dir=processed_dir,
                models_dir=models_dir,
                reports_dir=reports_dir,
                config=cfg,
            )
        )
    if cfg.hf_repo_id:
        url = push_artifacts_to_hf_hub(cfg.hf_repo_id, Path(models_dir).parent)
        print(f"Uploaded model artifacts to Hugging Face Hub: {url}")
    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train specialized MobileNetV2 domain classifiers.")
    parser.add_argument("--processed-dir", type=Path, default=Path("dataset/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models/classifiers"))
    parser.add_argument("--reports-dir", type=Path, default=Path("models/reports"))
    parser.add_argument("--categories", nargs="*", default=None, help="Specific categories (default: auto-detect all).")
    parser.add_argument("--backbone", choices=SUPPORTED_BACKBONES, default="mobilenet_v2")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--stage1-epochs", type=int, default=12)
    parser.add_argument("--stage2-epochs", type=int, default=15)
    parser.add_argument("--stage1-lr", type=float, default=1e-3)
    parser.add_argument("--stage2-lr", type=float, default=1e-5)
    parser.add_argument("--fine-tune-last-n", type=int, default=35)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--export-tfjs", action="store_true", help="Export TensorFlow.js browser weights.")
    parser.add_argument("--export-onnx", action="store_true", help="Export ONNX weights.")
    parser.add_argument("--hf-repo-id", type=str, default=None, help="Optional HF Hub repo to push models.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg = TrainingConfig(
        backbone=args.backbone,
        batch_size=args.batch_size,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        stage1_lr=args.stage1_lr,
        stage2_lr=args.stage2_lr,
        fine_tune_last_n=args.fine_tune_last_n,
        use_class_weights=not args.no_class_weights,
        export_tfjs=args.export_tfjs,
        export_onnx=args.export_onnx,
        hf_repo_id=args.hf_repo_id,
        seed=args.seed,
    )
    results = train_all_categories(
        categories=args.categories,
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        config=cfg,
    )
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
