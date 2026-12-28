"""
Unified inference pipeline with Hugging Face domain routing, specialized
Keras classification, and Grad-CAM explainability.

Reuses Member 3's preprocessing utilities (`convert_to_rgb`, `resize_image`,
`preprocess_for_mobilenetv2`) to guarantee identical inference preprocessing
and prevent double-scaling bugs.
"""

from __future__ import annotations

import base64
import io
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from src.category_detection import CategoryDetector, DetectionResult
from src.model_development import get_last_conv_layer_name
from src.preprocessing import (
    DEFAULT_IMAGE_SIZE,
    convert_to_rgb,
    preprocess_for_mobilenetv2,
    resize_image,
)


@dataclass
class TopKItem:
    label: str
    probability: float


@dataclass
class PredictionResult:
    """Unified output across routing, domain classification, and Grad-CAM."""

    category: str
    domain_confidence: float
    domain_scores: Dict[str, float]
    is_supported: bool
    predicted_class: Optional[str] = None
    confidence: float = 0.0
    top_k: List[Dict[str, object]] = field(default_factory=list)
    rejection_reason: Optional[str] = None
    gradcam_overlay_data_url: Optional[str] = None
    model_path: Optional[str] = None
    router_model_id: Optional[str] = None
    latency_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def load_class_names(models_dir: Path | str, category: str) -> List[str]:
    """Load auto-detected class order saved alongside a trained `.keras` model."""
    labels_path = Path(models_dir) / f"{category}_labels.json"
    if not labels_path.exists():
        raise FileNotFoundError(
            f"Labels file not found for '{category}': '{labels_path}'. "
            "Train the model with `src/model_training.py` or `notebooks/model_training.ipynb`."
        )
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    class_names = data.get("class_names")
    if not isinstance(class_names, list) or not class_names:
        raise ValueError(f"Invalid class_names in '{labels_path}'.")
    return [str(name) for name in class_names]


def format_top_k(
    probabilities: Sequence[float],
    class_names: Sequence[str],
    top_k: int = 5,
) -> List[Dict[str, object]]:
    """Return sorted top-K `{label, probability}` dicts."""
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if len(probs) != len(class_names):
        raise ValueError(f"Probability vector ({len(probs)}) does not match class_names ({len(class_names)}).")
    k = max(1, min(top_k, len(class_names)))
    indices = np.argsort(probs)[::-1][:k]
    return [
        {"label": str(class_names[i]), "probability": round(float(probs[i]), 4)}
        for i in indices
    ]


def _jet_colormap(heatmap_01: np.ndarray) -> np.ndarray:
    """Pure-NumPy jet-style colormap (no OpenCV/Matplotlib required for overlays)."""
    v = np.clip(heatmap_01, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _overlay_heatmap_to_data_url(
    original_rgb: Image.Image,
    heatmap_01: np.ndarray,
    alpha: float = 0.42,
) -> str:
    """Blend a [0, 1] heatmap over an RGB PIL image and return a PNG data URL."""
    w, h = original_rgb.size
    hm_img = Image.fromarray((np.clip(heatmap_01, 0.0, 1.0) * 255).astype(np.uint8), mode="L")
    hm_resized = np.asarray(hm_img.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    colored = _jet_colormap(hm_resized).astype(np.float32)
    base = np.asarray(original_rgb.convert("RGB"), dtype=np.float32)
    blended = np.clip((1.0 - alpha) * base + alpha * colored, 0, 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(blended, mode="RGB").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def compute_gradcam_heatmap(
    model,
    preprocessed_batch: np.ndarray,
    class_index: int,
) -> np.ndarray:
    """
    Compute a normalized [0, 1] Grad-CAM heatmap for a TensorFlow/Keras model,
    supporting nested transfer-learning backbones (e.g., MobileNetV2).
    """
    import tensorflow as tf  # type: ignore

    nested_name, target_layer_name = get_last_conv_layer_name(model)
    inp_tensor = tf.convert_to_tensor(preprocessed_batch, dtype=tf.float32)

    if nested_name is not None:
        backbone = model.get_layer(nested_name)
        target_layer = backbone.get_layer(target_layer_name)
        feature_model = tf.keras.Model(inputs=backbone.input, outputs=target_layer.output)

        # Replay head layers after the backbone inside GradientTape
        backbone_idx = next(i for i, lyr in enumerate(model.layers) if lyr.name == nested_name)
        head_layers = model.layers[backbone_idx + 1 :]

        with tf.GradientTape() as tape:
            conv_outputs = feature_model(inp_tensor, training=False)
            tape.watch(conv_outputs)
            # Re-run backbone output through head when shapes differ
            x = backbone(inp_tensor, training=False)
            for lyr in head_layers:
                x = lyr(x, training=False)
            # Fallback when target layer is the final conv inside backbone
            loss = x[:, class_index]
        # Compute gradient wrt backbone final spatial output directly for stability
        with tf.GradientTape() as tape2:
            feat = backbone(inp_tensor, training=False)
            tape2.watch(feat)
            y = feat
            for lyr in head_layers:
                y = lyr(y, training=False)
            score = y[:, class_index]
        grads = tape2.gradient(score, feat)
        conv_np = feat[0].numpy()
        grads_np = grads[0].numpy()
    else:
        target_layer = model.get_layer(target_layer_name)
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[target_layer.output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(inp_tensor, training=False)
            loss = preds[:, class_index]
        grads = tape.gradient(loss, conv_outputs)
        conv_np = conv_outputs[0].numpy()
        grads_np = grads[0].numpy()

    weights = np.mean(grads_np, axis=(0, 1))
    cam = np.sum(weights * conv_np, axis=-1)
    cam = np.maximum(cam, 0.0)
    max_val = float(cam.max())
    if max_val > 1e-8:
        cam = cam / max_val
    return cam.astype(np.float32)


def prepare_image_array(
    image: Image.Image,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    resize_mode: str = "stretch",
) -> Tuple[Image.Image, np.ndarray]:
    """Convert to RGB, resize to 224x224, and apply MobileNetV2 [-1, 1] scaling."""
    rgb = convert_to_rgb(image)
    resized = resize_image(rgb, size=image_size, mode=resize_mode)
    arr_0_255 = np.asarray(resized, dtype=np.float32)
    preprocessed = preprocess_for_mobilenetv2(arr_0_255, assume_range_0_255=True)
    return resized, np.expand_dims(preprocessed, axis=0)


class UnifiedImageClassifier:
    """Routes images via Hugging Face zero-shot detection, then classifies."""

    def __init__(
        self,
        models_dir: Path | str = Path("models/classifiers"),
        detector: Optional[CategoryDetector] = None,
        image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
        resize_mode: str = "stretch",
    ) -> None:
        self.models_dir = Path(models_dir)
        self.detector = detector or CategoryDetector()
        self.image_size = image_size
        self.resize_mode = resize_mode
        self._loaded_models: Dict[str, object] = {}
        self._class_names_cache: Dict[str, List[str]] = {}

    def _load_domain_model(self, category: str):
        model_path = self.models_dir / f"{category}.keras"
        if not model_path.exists() or model_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Model file '{model_path}' is missing or an empty 0-byte placeholder. "
                "Train it in Google Colab using `notebooks/model_training.ipynb` and place "
                "the exported `.keras` and `_labels.json` files inside `models/classifiers/`."
            )
        if category not in self._loaded_models:
            import tensorflow as tf  # type: ignore

            self._loaded_models[category] = tf.keras.models.load_model(model_path)
            self._class_names_cache[category] = load_class_names(self.models_dir, category)
        return self._loaded_models[category], self._class_names_cache[category], model_path

    def predict(
        self,
        image_input: Image.Image | Path | str,
        category_override: Optional[str] = None,
        include_gradcam: bool = True,
        top_k: int = 5,
    ) -> PredictionResult:
        start = time.perf_counter()
        if isinstance(image_input, (str, Path)):
            with Image.open(image_input) as raw:
                rgb_img = convert_to_rgb(raw)
        else:
            rgb_img = convert_to_rgb(image_input)

        warnings: List[str] = []

        if category_override:
            detection = DetectionResult(
                category=category_override,
                confidence=1.0,
                scores={category_override: 1.0},
                is_supported=True,
                backend="manual_override",
                model_id="manual_override",
            )
        else:
            detection = self.detector.detect(rgb_img)

        if not detection.is_supported:
            return PredictionResult(
                category=detection.category,
                domain_confidence=detection.confidence,
                domain_scores=detection.scores,
                is_supported=False,
                rejection_reason=detection.rejection_reason,
                router_model_id=detection.model_id,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
                warnings=warnings,
            )

        model, class_names, model_path = self._load_domain_model(detection.category)
        resized_rgb, batch = prepare_image_array(rgb_img, self.image_size, self.resize_mode)
        probs = np.asarray(model.predict(batch, verbose=0)[0], dtype=np.float64)
        top_items = format_top_k(probs, class_names, top_k=top_k)
        best_idx = int(np.argmax(probs))

        gradcam_url = None
        if include_gradcam:
            try:
                heatmap = compute_gradcam_heatmap(model, batch, best_idx)
                gradcam_url = _overlay_heatmap_to_data_url(resized_rgb, heatmap)
            except Exception as exc:
                warnings.append(f"Grad-CAM unavailable: {exc}")

        return PredictionResult(
            category=detection.category,
            domain_confidence=detection.confidence,
            domain_scores=detection.scores,
            is_supported=True,
            predicted_class=str(top_items[0]["label"]),
            confidence=float(top_items[0]["probability"]),
            top_k=top_items,
            gradcam_overlay_data_url=gradcam_url,
            model_path=str(model_path),
            router_model_id=detection.model_id,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
            warnings=warnings,
        )
