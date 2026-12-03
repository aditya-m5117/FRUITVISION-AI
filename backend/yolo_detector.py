"""Ultralytics YOLO object detection wrapper for multi-fruit localization."""

from __future__ import annotations

import json
import threading
from typing import Any

import cv2
import numpy as np

from backend.config import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    YOLO_METRICS_PATH,
    YOLO_MODEL_PATH,
)


class YOLOModelUnavailableError(RuntimeError):
    """Raised when valid YOLO object-detection weights are not available."""


class YOLOFruitDetector:
    """Thread-safe lazy loader and inference wrapper for YOLO object detection."""

    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()

    def is_available(self) -> bool:
        return YOLO_MODEL_PATH.exists()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if not self.is_available():
                raise YOLOModelUnavailableError(
                    "YOLO object-detection weights (`backend/models/best.pt`) are not "
                    "available. Fruits-360 is an image-classification dataset without "
                    "bounding boxes; YOLO requires a separately annotated object-detection "
                    "dataset (such as `archive.zip`) or compatible pretrained `.pt` weights."
                )
            from ultralytics import YOLO

            self._model = YOLO(str(YOLO_MODEL_PATH))

    def reload(self) -> None:
        with self._lock:
            self._model = None

    def get_status(self) -> dict[str, Any]:
        available = self.is_available()
        classes: list[str] = []
        metrics = None

        if YOLO_METRICS_PATH.exists():
            try:
                metrics = json.loads(YOLO_METRICS_PATH.read_text(encoding="utf-8"))
                classes = metrics.get("classes", [])
            except Exception:
                metrics = None

        if available and not classes:
            try:
                self._ensure_loaded()
                names = getattr(self._model, "names", {})
                if isinstance(names, dict):
                    classes = [names[k] for k in sorted(names.keys())]
                elif isinstance(names, list):
                    classes = list(names)
            except Exception:
                pass

        return {
            "available": available,
            "model_path": str(YOLO_MODEL_PATH),
            "num_classes": len(classes),
            "classes": classes,
            "metrics_available": metrics is not None,
            "map50": metrics.get("map50") if metrics else None,
            "message": (
                f"YOLO object detector ready ({len(classes)} detection classes: {', '.join(classes)})."
                if available
                else "YOLO weights missing (`backend/models/best.pt`). Train YOLO on an annotated detection dataset or place compatible weights at `backend/models/best.pt`."
            ),
        }

    def predict_bgr(
        self,
        bgr_image: np.ndarray,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        iou_threshold: float = 0.45,
    ) -> dict[str, Any]:
        """Run YOLO object detection on a BGR OpenCV frame."""
        if bgr_image is None or bgr_image.size == 0:
            raise ValueError("Empty image provided for YOLO detection.")

        self._ensure_loaded()
        with self._lock:
            results = self._model.predict(
                source=bgr_image,
                conf=float(confidence_threshold),
                iou=float(iou_threshold),
                verbose=False,
            )

        detections: list[dict[str, Any]] = []
        fruit_counts: dict[str, int] = {}

        if results:
            result = results[0]
            names = result.names
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                    label = (
                        names[cls_id]
                        if isinstance(names, dict)
                        else str(names[cls_id])
                    )
                    conf_pct = round(conf * 100.0, 2)
                    detections.append(
                        {
                            "class_name": label,
                            "confidence": conf_pct,
                            "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        }
                    )
                    fruit_counts[label] = fruit_counts.get(label, 0) + 1

        top_fruit = None
        top_confidence = 0.0
        if detections:
            best = max(detections, key=lambda d: d["confidence"])
            top_fruit = best["class_name"]
            top_confidence = best["confidence"]

        return {
            "mode": "yolo",
            "predicted_class": top_fruit,
            "confidence": top_confidence,
            "detections": detections,
            "total_fruits": len(detections),
            "fruit_counts": fruit_counts,
            "explanation": (
                "YOLO object detection localizes multiple fruits with bounding boxes "
                "and counts each detected instance."
            ),
        }


def draw_yolo_boxes(
    bgr_image: np.ndarray, detections: list[dict[str, Any]]
) -> np.ndarray:
    """Draw muted saffron bounding boxes and labels onto a copy of the image."""
    annotated = bgr_image.copy()
    accent_bgr = (49, 185, 232)  # Muted saffron #E8B931 in BGR
    text_bg_bgr = (18, 18, 24)

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        label = f"{det['class_name']} {det['confidence']:.1f}%"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), accent_bgr, 2)
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        y_top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(
            annotated,
            (x1, y_top),
            (x1 + tw + 10, y_top + th + baseline + 6),
            accent_bgr,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 5, y_top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            text_bg_bgr,
            2,
            cv2.LINE_AA,
        )
    return annotated


def draw_cnn_banner(
    bgr_image: np.ndarray, predicted_class: str, confidence: float
) -> np.ndarray:
    """Overlay a clean classification banner onto a copy of the image (no fake boxes)."""
    annotated = bgr_image.copy()
    h, w = annotated.shape[:2]
    banner_h = max(36, min(52, int(h * 0.12)))
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (13, 13, 18), -1)
    cv2.addWeighted(overlay, 0.78, annotated, 0.22, 0, annotated)

    text = f"CNN: {predicted_class} ({confidence:.1f}%)"
    font_scale = max(0.45, min(0.8, w / 650.0))
    cv2.putText(
        annotated,
        text,
        (12, int(banner_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (49, 185, 232),
        2,
        cv2.LINE_AA,
    )
    return annotated


yolo_detector = YOLOFruitDetector()
