"""Dual-output ONNX export, bundle manifest builder, and Python/ONNX parity check."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class ModelBundleMetadata:
    domain: str
    model_name: str
    onnx_filename: str
    labels: List[str]
    input_size: List[int]
    resize_mode: str
    normalization: Dict[str, List[float]]
    temperature: float
    min_calibrated_prob: float
    max_ood_distance: float
    dataset_manifest_sha256: str
    licence: str
    outputs: List[str]
    metrics_file: str


def write_bundle_metadata(meta: ModelBundleMetadata, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")
    return out_path


def verify_probability_parity(
    python_probs: np.ndarray,
    onnx_probs: np.ndarray,
    tolerance: float = 0.01,
) -> Dict[str, object]:
    """Verify Python and ONNX/browser outputs agree within tolerance (default 0.01)."""
    a = np.asarray(python_probs, dtype=np.float64)
    b = np.asarray(onnx_probs, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Parity shape mismatch: python={a.shape} vs onnx={b.shape}")
    max_abs_diff = float(np.max(np.abs(a - b)))
    passed = max_abs_diff <= tolerance
    return {
        "passed": passed,
        "max_abs_diff": round(max_abs_diff, 6),
        "tolerance": tolerance,
    }


def export_dual_output_onnx(
    keras_model_path: Path,
    feature_layer_name: str,
    output_onnx_path: Path,
    opset: int = 17,
) -> Path:
    """Export a Keras model to ONNX with BOTH `[logits_or_probs, last_feature_map]` outputs."""
    import tensorflow as tf  # type: ignore
    import tf2onnx  # type: ignore

    base = tf.keras.models.load_model(keras_model_path)
    feat_out = base.get_layer(feature_layer_name).output
    dual = tf.keras.Model(inputs=base.inputs, outputs=[base.output, feat_out], name=f"{base.name}_dual")
    spec = (tf.TensorSpec((None, *base.input_shape[1:]), tf.float32, name="image_input"),)
    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tf2onnx.convert.from_keras(dual, input_signature=spec, opset=opset, output_path=str(output_onnx_path))
    return output_onnx_path


def run_onnx_parity_check(
    onnx_path: Path,
    sample_inputs: np.ndarray,
    reference_probs: Sequence[Sequence[float]],
    tolerance: float = 0.01,
) -> Dict[str, object]:
    """Run sample images through ONNX Runtime and compare against reference Python probabilities."""
    import onnxruntime as ort  # type: ignore

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: np.asarray(sample_inputs, dtype=np.float32)})
    onnx_probs = np.asarray(outputs[0], dtype=np.float64)
    return verify_probability_parity(np.asarray(reference_probs), onnx_probs, tolerance=tolerance)
