"""
Model architecture factory for Multi-Category Image Classification.

Builds two-stage transfer learning classifiers (default: MobileNetV2) with
optional backbone comparison (MobileNetV3Large, EfficientNetB0, DenseNet121,
ResNet50) and helpers for selective fine-tuning, class weighting, and
Grad-CAM target-layer discovery.

Heavy TensorFlow/Keras imports are lazy so non-TF tooling and unit tests
can import configuration and helper utilities locally without GPU/TF.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_IMAGE_SIZE: Tuple[int, int] = (224, 224)

SUPPORTED_BACKBONES: Tuple[str, ...] = (
    "mobilenet_v2",
    "mobilenet_v3_large",
    "efficientnet_b0",
    "densenet121",
    "resnet50",
)


@dataclass
class ModelConfig:
    """Configuration for a specialized domain classifier."""

    backbone: str = "mobilenet_v2"
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE
    dropout_rate: float = 0.30
    head_dropout_rate: float = 0.20
    dense_units: int = 256
    l2_reg: float = 1e-4
    label_smoothing: float = 0.05
    weights: Optional[str] = "imagenet"
    # Keep False when using src.preprocessing.build_tf_datasets() because that
    # pipeline already applies mobilenet_v2.preprocess_input once.
    include_internal_preprocessing: bool = False

    def validate(self) -> None:
        if self.backbone not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone '{self.backbone}'. Choose from: {', '.join(SUPPORTED_BACKBONES)}."
            )
        if len(self.image_size) != 2 or any(dim <= 0 for dim in self.image_size):
            raise ValueError(f"image_size must be two positive ints, got {self.image_size}.")
        if not (0.0 <= self.dropout_rate < 1.0) or not (0.0 <= self.head_dropout_rate < 1.0):
            raise ValueError("Dropout rates must be in [0.0, 1.0).")
        if self.dense_units <= 0:
            raise ValueError("dense_units must be positive.")
        if not (0.0 <= self.label_smoothing < 0.5):
            raise ValueError("label_smoothing must be in [0.0, 0.5).")

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["image_size"] = list(self.image_size)
        return data


def _require_tf():
    try:
        import tensorflow as tf  # type: ignore

        return tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for model construction. Run this in Google Colab "
            "or install dependencies with: pip install -r requirements.txt"
        ) from exc


def _create_backbone(backbone_name: str, input_shape: Tuple[int, int, int], weights: Optional[str]):
    tf = _require_tf()
    apps = tf.keras.applications

    builders = {
        "mobilenet_v2": apps.MobileNetV2,
        "mobilenet_v3_large": apps.MobileNetV3Large,
        "efficientnet_b0": apps.EfficientNetB0,
        "densenet121": apps.DenseNet121,
        "resnet50": apps.ResNet50,
    }
    if backbone_name not in builders:
        raise ValueError(f"Unknown backbone: {backbone_name}")

    base = builders[backbone_name](
        include_top=False,
        weights=weights,
        input_shape=input_shape,
    )
    return base


def _get_preprocess_fn(backbone_name: str):
    tf = _require_tf()
    apps = tf.keras.applications
    mapping = {
        "mobilenet_v2": apps.mobilenet_v2.preprocess_input,
        "mobilenet_v3_large": apps.mobilenet_v3.preprocess_input,
        "efficientnet_b0": apps.efficientnet.preprocess_input,
        "densenet121": apps.densenet.preprocess_input,
        "resnet50": apps.resnet50.preprocess_input,
    }
    return mapping[backbone_name]


def build_classifier_model(
    num_classes: int,
    config: Optional[ModelConfig] = None,
    model_name: Optional[str] = None,
):
    """
    Build a transfer learning classifier with a frozen pretrained backbone.

    Returns:
        (model, base_model) so stage-2 fine-tuning can selectively unfreeze
        the top backbone layers without rebuilding the graph.
    """
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

    cfg = config or ModelConfig()
    cfg.validate()
    tf = _require_tf()
    keras = tf.keras
    layers = keras.layers

    input_shape = (cfg.image_size[0], cfg.image_size[1], 3)
    inputs = keras.Input(shape=input_shape, name="image_input")
    x = inputs

    if cfg.include_internal_preprocessing:
        x = layers.Lambda(
            _get_preprocess_fn(cfg.backbone),
            name=f"{cfg.backbone}_preprocess",
        )(x)

    base_model = _create_backbone(cfg.backbone, input_shape, cfg.weights)
    base_model.trainable = False

    # Always pass training=False during frozen feature extraction so running
    # BatchNorm statistics from ImageNet remain stable.
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(cfg.dropout_rate, name="head_dropout_1")(x)
    x = layers.Dense(
        cfg.dense_units,
        activation="relu",
        kernel_regularizer=keras.regularizers.l2(cfg.l2_reg),
        name="head_dense",
    )(x)
    x = layers.Dropout(cfg.head_dropout_rate, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    name = model_name or f"{cfg.backbone}_classifier"
    model = keras.Model(inputs=inputs, outputs=outputs, name=name)
    return model, base_model


def unfreeze_for_fine_tuning(
    base_model,
    fine_tune_last_n: int = 35,
    freeze_batch_norm: bool = True,
) -> int:
    """
    Unfreeze the last `fine_tune_last_n` layers of a pretrained backbone for
    stage-2 fine-tuning while optionally keeping BatchNorm layers frozen.

    Returns the number of trainable layers enabled in `base_model`.
    """
    if fine_tune_last_n <= 0:
        base_model.trainable = False
        return 0

    tf = _require_tf()
    bn_type = tf.keras.layers.BatchNormalization

    base_model.trainable = True
    total_layers = len(base_model.layers)
    freeze_until = max(0, total_layers - fine_tune_last_n)

    trainable_count = 0
    for idx, layer in enumerate(base_model.layers):
        if idx < freeze_until:
            layer.trainable = False
        elif freeze_batch_norm and isinstance(layer, bn_type):
            layer.trainable = False
        else:
            layer.trainable = True
            trainable_count += 1
    return trainable_count


def compile_model(
    model,
    learning_rate: float = 1e-3,
    label_smoothing: float = 0.05,
    num_classes: Optional[int] = None,
):
    """Compile a multi-class Keras classifier with Adam and Top-K metrics."""
    tf = _require_tf()
    keras = tf.keras
    metrics = ["accuracy"]
    if num_classes is None or num_classes >= 4:
        metrics.append(keras.metrics.TopKCategoricalAccuracy(k=min(3, num_classes or 3), name="top3_acc"))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=metrics,
    )
    return model


def compute_balanced_class_weights_from_counts(
    class_counts: Dict[str, int],
    class_names: Sequence[str],
) -> Dict[int, float]:
    """
    Pure-Python balanced class weights matching scikit-learn's formula:
        w_j = total_samples / (num_classes * count_j)
    """
    if not class_names:
        raise ValueError("class_names cannot be empty.")

    counts: List[int] = []
    for name in class_names:
        c = int(class_counts.get(name, 0))
        if c <= 0:
            raise ValueError(f"Class '{name}' has non-positive sample count: {c}.")
        counts.append(c)

    total = float(sum(counts))
    n_classes = float(len(counts))
    return {idx: round(total / (n_classes * count), 6) for idx, count in enumerate(counts)}


def compute_balanced_class_weights(
    train_dir: Path | str,
    class_names: Sequence[str],
) -> Dict[int, float]:
    """Compute balanced class weights directly from a processed `train/` directory."""
    train_path = Path(train_dir)
    if not train_path.exists():
        raise FileNotFoundError(f"Training directory not found: '{train_path}'")

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    class_counts: Dict[str, int] = {}
    for cls in class_names:
        cls_dir = train_path / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Class folder missing: '{cls_dir}'")
        class_counts[cls] = sum(
            1 for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in exts
        )
    return compute_balanced_class_weights_from_counts(class_counts, class_names)


def get_last_conv_layer_name(model) -> Tuple[Optional[str], str]:
    """
    Locate the last 4D spatial convolution/activation layer for Grad-CAM.

    Returns:
        (nested_model_name_or_None, target_layer_name)
    """
    # Check nested functional backbone first (standard transfer learning layout)
    for layer in reversed(model.layers):
        if hasattr(layer, "layers") and len(layer.layers) > 0:
            for inner in reversed(layer.layers):
                output_shape = getattr(inner, "output_shape", None)
                if output_shape is None:
                    try:
                        output_shape = inner.output.shape
                    except Exception:
                        output_shape = None
                if output_shape is not None and len(output_shape) == 4:
                    cls_name = inner.__class__.__name__.lower()
                    if any(k in cls_name for k in ("conv", "activation", "relu", "add")):
                        return layer.name, inner.name

    # Flat model fallback
    for layer in reversed(model.layers):
        output_shape = getattr(layer, "output_shape", None)
        if output_shape is None:
            try:
                output_shape = layer.output.shape
            except Exception:
                output_shape = None
        if output_shape is not None and len(output_shape) == 4:
            cls_name = layer.__class__.__name__.lower()
            if any(k in cls_name for k in ("conv", "activation", "relu", "add")):
                return None, layer.name

    raise ValueError("Could not find a 4D spatial convolutional layer for Grad-CAM.")
