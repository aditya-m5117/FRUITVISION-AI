"""Live browser-camera frame inference processor."""

from __future__ import annotations

import time
from typing import Any

from backend.analytics import record_detection
from backend.cnn_model import cnn_classifier
from backend.image_processor import decode_image_bytes
from backend.yolo_detector import yolo_detector


def process_camera_frame(
    *,
    image_bytes: bytes,
    model_type: str,
    confidence_threshold: float,
    record_to_history: bool = False,
) -> dict[str, Any]:
    """Run low-latency inference on a browser-captured camera frame."""
    t0 = time.perf_counter()
    bgr = decode_image_bytes(image_bytes)
    h, w = bgr.shape[:2]

    mode = model_type.strip().lower()
    if mode == "cnn":
        result = cnn_classifier.predict_bgr(
            bgr, top_k=3, confidence_threshold=confidence_threshold
        )
    elif mode == "yolo":
        result = yolo_detector.predict_bgr(
            bgr, confidence_threshold=confidence_threshold
        )
    else:
        raise ValueError(f"Unknown model type '{model_type}'. Choose 'cnn' or 'yolo'.")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if record_to_history and result["total_fruits"] > 0:
        record_detection(
            input_type="camera",
            model_type=mode,
            filename="live_camera_frame.jpg",
            fruit_counts=result["fruit_counts"],
            top_fruit=result["predicted_class"],
            top_confidence=result["confidence"],
            frames_processed=1,
            details={"inference_ms": elapsed_ms},
            output_url=None,
        )

    return {
        **result,
        "image_width": w,
        "image_height": h,
        "inference_ms": elapsed_ms,
    }
