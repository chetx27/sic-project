"""Honest optional multi-object detector adapter for FieldLens.

Never fabricates bounding boxes and never silently downloads large detector
weights in offline environments. Checks only for locally installed backends and
cached weights (YOLO / ultralytics or torchvision detection checkpoints).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_DETECTORS_DIR = PROJECT_ROOT / "models" / "detectors"


@dataclass
class DetectionObject:
    label: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in image pixels
    description: str = ""


@dataclass
class DetectionReport:
    available: bool
    backend: str  # "none" | "ultralytics" | "torchvision"
    status_message: str
    objects: List[DetectionObject] = field(default_factory=list)
    weights_path: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _find_local_yolo_weights() -> Optional[Path]:
    if not LOCAL_DETECTORS_DIR.exists():
        return None
    for p in sorted(LOCAL_DETECTORS_DIR.glob("*.pt")):
        if p.is_file() and p.stat().st_size > 1_000_000:
            return p
    return None


def _find_local_torchvision_weights() -> Optional[Path]:
    cache_dir = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
    if not cache_dir.exists():
        return None
    for pat in ("fasterrcnn*.pth", "fcos*.pth", "retinanet*.pth", "ssd*.pth", "ssdlite*.pth"):
        hits = sorted(cache_dir.glob(pat))
        if hits:
            return hits[0]
    return None


def probe_detector_availability() -> DetectionReport:
    """Report truthfully whether multi-object detection can run right now."""
    yolo_w = _find_local_yolo_weights()
    if yolo_w is not None:
        try:
            import ultralytics  # noqa: F401

            return DetectionReport(
                available=True,
                backend="ultralytics",
                status_message=f"Local YOLO detector ready ({yolo_w.name}).",
                weights_path=str(yolo_w),
            )
        except Exception:
            pass

    tv_w = _find_local_torchvision_weights()
    if tv_w is not None:
        try:
            import torchvision  # noqa: F401

            return DetectionReport(
                available=True,
                backend="torchvision",
                status_message=f"Local torchvision detector checkpoint found ({tv_w.name}).",
                weights_path=str(tv_w),
            )
        except Exception:
            pass

    return DetectionReport(
        available=False,
        backend="none",
        status_message=(
            "Multi-object bounding-box detection is currently unavailable (no local detector weights installed). "
            "FieldLens runs whole-image recognition honestly without fabricating bounding boxes. "
            "Optional: place a local YOLO .pt file under models/detectors/ and install ultralytics to enable it."
        ),
        objects=[],
    )


def detect_objects(image: Image.Image, conf_threshold: float = 0.30, max_objects: int = 12) -> DetectionReport:
    """Run local multi-object detection if available; otherwise return honest unavailable report."""
    status = probe_detector_availability()
    if not status.available or not status.weights_path:
        return status

    try:
        if status.backend == "ultralytics":
            from ultralytics import YOLO

            model = YOLO(status.weights_path)
            preds = model.predict(source=np.asarray(image.convert("RGB")), conf=conf_threshold, verbose=False)
            objects: List[DetectionObject] = []
            if preds:
                res = preds[0]
                names = res.names or {}
                for box in res.boxes[:max_objects]:
                    x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
                    cls_id = int(box.cls[0].item())
                    conf = round(float(box.conf[0].item()), 4)
                    lbl = str(names.get(cls_id, f"class_{cls_id}"))
                    objects.append(
                        DetectionObject(
                            label=lbl,
                            confidence=conf,
                            bbox_xyxy=(x1, y1, x2, y2),
                            description=f"Detected by {Path(status.weights_path).name} at {conf*100:.0f}% detector score.",
                        )
                    )
            return DetectionReport(
                available=True,
                backend="ultralytics",
                status_message=f"Detected {len(objects)} object(s) using {Path(status.weights_path).name}.",
                objects=objects,
                weights_path=status.weights_path,
            )
    except Exception as exc:
        return DetectionReport(
            available=False,
            backend="none",
            status_message=f"Detector could not execute cleanly ({type(exc).__name__}: {exc}). Continuing with whole-image recognition.",
            objects=[],
        )

    return DetectionReport(
        available=False,
        backend="none",
        status_message=(
            "Torchvision checkpoint detected, but automatic architecture mapping is disabled to avoid mismatched weights. "
            "Use whole-image recognition or place a YOLO .pt checkpoint under models/detectors/."
        ),
        objects=[],
        weights_path=status.weights_path,
    )


def crop_detected_object(image: Image.Image, obj: DetectionObject, pad_px: int = 8) -> Image.Image:
    rgb = image.convert("RGB")
    x1, y1, x2, y2 = obj.bbox_xyxy
    x1 = max(0, x1 - pad_px)
    y1 = max(0, y1 - pad_px)
    x2 = min(rgb.width, x2 + pad_px)
    y2 = min(rgb.height, y2 + pad_px)
    if x2 <= x1 or y2 <= y1:
        return rgb
    return rgb.crop((x1, y1, x2, y2))


def draw_detection_boxes(image: Image.Image, objects: List[DetectionObject]) -> Image.Image:
    """Draw honest bounding boxes onto a copy of the image (only called when objects exist)."""
    from PIL import ImageDraw

    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    for idx, obj in enumerate(objects):
        x1, y1, x2, y2 = obj.bbox_xyxy
        color = "#2563EB" if idx == 0 else "#059669"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        tag = f"{obj.label} {obj.confidence*100:.0f}%"
        draw.rectangle([x1, max(0, y1 - 18), x1 + len(tag) * 7 + 8, max(18, y1)], fill=color)
        draw.text((x1 + 4, max(2, y1 - 15)), tag, fill="#FFFFFF")
    return canvas
