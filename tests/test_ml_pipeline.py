"""
Unit tests for the ML pipeline modules (pure-Python/NumPy checks — run locally
without requiring TensorFlow GPU or Hugging Face network downloads).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.category_detection import CategoryDetector, decide_routing
from src.evaluation import (
    aggregate_evaluation_summary,
    compute_classification_metrics,
    compute_ece_and_bins,
)
from src.model_development import (
    ModelConfig,
    compute_balanced_class_weights_from_counts,
)
from src.model_training import (
    TrainingConfig,
    discover_processed_categories,
    merge_training_histories,
)
from src.prediction import (
    UnifiedImageClassifier,
    format_top_k,
    load_class_names,
    prepare_image_array,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_model_config_validation() -> None:
    cfg = ModelConfig(backbone="mobilenet_v2", dropout_rate=0.3)
    cfg.validate()
    assert cfg.to_dict()["image_size"] == [224, 224]

    with pytest.raises(ValueError, match="Unsupported backbone"):
        ModelConfig(backbone="nonexistent_net").validate()


def test_balanced_class_weights_formula() -> None:
    weights = compute_balanced_class_weights_from_counts(
        {"Diseased": 1000, "Healthy": 500},
        ["Diseased", "Healthy"],
    )
    assert weights[0] == pytest.approx(0.75, rel=1e-4)
    assert weights[1] == pytest.approx(1.5, rel=1e-4)


def test_training_config_and_history_merge() -> None:
    TrainingConfig(stage1_epochs=5, stage2_epochs=10).validate()
    merged = merge_training_histories(
        {"loss": [1.0, 0.7], "accuracy": [0.5, 0.7]},
        {"loss": [0.6, 0.4], "accuracy": [0.75, 0.85]},
    )
    assert merged["epochs"] == [1, 2, 3, 4]
    assert merged["fine_tune_start_epoch"] == 3
    assert merged["metrics"]["loss"] == [1.0, 0.7, 0.6, 0.4]


def test_discover_processed_categories(tmp_path: Path) -> None:
    for cat in ("animals", "roads"):
        for split in ("train", "validation", "test"):
            (tmp_path / cat / split).mkdir(parents=True)
    (tmp_path / "reports").mkdir()
    assert discover_processed_categories(tmp_path) == ["animals", "roads"]


def test_compute_classification_metrics_and_ece() -> None:
    y_true = [0, 0, 1, 1, 2, 2]
    probs = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.7, 0.2, 0.1],
            [0.1, 0.85, 0.05],
            [0.6, 0.3, 0.1],  # intentional error
            [0.05, 0.1, 0.85],
            [0.05, 0.05, 0.9],
        ]
    )
    metrics = compute_classification_metrics(y_true, probs, ["Cracks", "Normal", "Potholes"], category="roads")
    assert metrics["accuracy"] == pytest.approx(5 / 6, rel=1e-3)
    assert metrics["num_samples"] == 6
    assert metrics["confusion_matrix"] == [[2, 0, 0], [1, 1, 0], [0, 0, 2]]
    assert 0.0 <= metrics["ece"] <= 1.0
    assert len(metrics["per_class"]) == 3

    ece, bins = compute_ece_and_bins(np.array([0.9, 0.8]), np.array([1.0, 1.0]))
    assert 0.0 <= ece <= 0.2
    assert len(bins) == 10


def test_aggregate_evaluation_summary(tmp_path: Path) -> None:
    cat_dir = tmp_path / "roads"
    cat_dir.mkdir(parents=True)
    (cat_dir / "metrics.json").write_text(json.dumps({"accuracy": 0.91, "category": "roads"}), encoding="utf-8")
    out_file = tmp_path / "web_metrics_bundle.json"
    bundle = aggregate_evaluation_summary(tmp_path, out_file)
    assert out_file.exists()
    assert bundle["categories"]["roads"]["metrics"]["accuracy"] == 0.91


def test_decide_routing_supported_ood_and_ambiguous() -> None:
    # Supported clear winner
    cat, score, ok, reason = decide_routing({"animals": 0.82, "fruits": 0.10, "roads": 0.05}, ood_score=0.05)
    assert (cat, ok, reason) == ("animals", True, None)
    assert score == pytest.approx(0.82)

    # Rejected by OOD distractor
    cat, _, ok, reason = decide_routing({"animals": 0.40, "fruits": 0.10}, ood_score=0.55)
    assert cat == "unsupported"
    assert ok is False
    assert "OOD" in (reason or "")

    # Rejected below threshold
    cat, _, ok, reason = decide_routing({"roads": 0.22, "crops": 0.10}, min_confidence=0.35)
    assert cat == "unsupported"
    assert ok is False
    assert "below threshold" in (reason or "")

    # Rejected as ambiguous margin
    cat, _, ok, reason = decide_routing({"crops": 0.48, "fruits": 0.44}, min_confidence=0.35, min_margin=0.08)
    assert ok is False
    assert "Ambiguous" in (reason or "")


def test_dynamic_domain_registration() -> None:
    detector = CategoryDetector()
    detector.register_domain("medical", ["an X-ray scan of human lungs"])
    assert "medical" in detector.domain_prompts


def test_format_top_k_and_prepare_image_array() -> None:
    top = format_top_k([0.1, 0.7, 0.2], ["Apple", "Banana", "Mango"], top_k=2)
    assert top == [
        {"label": "Banana", "probability": 0.7},
        {"label": "Mango", "probability": 0.2},
    ]

    img = Image.new("RGBA", (300, 200), (128, 64, 255, 180))
    for mode in ("stretch", "pad"):
        resized, batch = prepare_image_array(img, image_size=(224, 224), resize_mode=mode)
        assert resized.size == (224, 224)
        assert batch.shape == (1, 224, 224, 3)
        assert -1.0 <= float(batch.min()) <= float(batch.max()) <= 1.0


def test_empty_keras_placeholder_raises_clear_error(tmp_path: Path) -> None:
    (tmp_path / "roads.keras").write_bytes(b"")
    clf = UnifiedImageClassifier(models_dir=tmp_path)
    img = Image.new("RGB", (64, 64), (100, 100, 100))
    with pytest.raises(FileNotFoundError, match="empty 0-byte placeholder"):
        clf.predict(img, category_override="roads")


def test_load_class_names(tmp_path: Path) -> None:
    (tmp_path / "fruits_labels.json").write_text(
        json.dumps({"class_names": ["Apple", "Banana", "Mango", "Orange"]}),
        encoding="utf-8",
    )
    assert load_class_names(tmp_path, "fruits") == ["Apple", "Banana", "Mango", "Orange"]


@pytest.mark.parametrize(
    "nb_name",
    ["model_training.ipynb", "model_evaluation.ipynb", "category_detection.ipynb"],
)
def test_new_notebooks_are_valid_without_fabricated_outputs(nb_name: str) -> None:
    nb_path = PROJECT_ROOT / "notebooks" / nb_name
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 5
    for cell in data["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
