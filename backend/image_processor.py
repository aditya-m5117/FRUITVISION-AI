"""Image upload validation, inference, annotation, and persistence."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

from backend.analytics import record_detection
from backend.cnn_model import cnn_classifier
from backend.config import ALLOWED_IMAGE_EXTENSIONS, OUTPUTS_DIR
from backend.yolo_detector import draw_cnn_banner, draw_yolo_boxes, yolo_detector


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode raw uploaded bytes into an OpenCV BGR ndarray."""
    if not image_bytes:
        raise ValueError("Uploaded image file is empty.")
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError("Unable to decode image. Ensure it is a valid JPG, JPEG, or PNG.")
    return bgr


def encode_bgr_to_base64(bgr_image: np.ndarray, quality: int = 88) -> str:
    """Encode a BGR image to a data-URI base64 JPEG string."""
    ok, buf = cv2.imencode(".jpg", bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode annotated image.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def run_image_detection(
    *,
    image_bytes: bytes,
    filename: str,
    model_type: str,
    confidence_threshold: float,
) -> dict[str, Any]:
    """Validate an uploaded image, run CNN or YOLO inference, and save annotated output."""
    ext = Path(filename or "upload.jpg").suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format '{ext or 'unknown'}'. Allowed formats: JPG, JPEG, PNG."
        )

    bgr = decode_image_bytes(image_bytes)
    mode = model_type.strip().lower()

    if mode == "cnn":
        result = cnn_classifier.predict_bgr(
            bgr, top_k=3, confidence_threshold=confidence_threshold
        )
        annotated = draw_cnn_banner(
            bgr, result["predicted_class"], result["confidence"]
        )
    elif mode == "yolo":
        result = yolo_detector.predict_bgr(
            bgr, confidence_threshold=confidence_threshold
        )
        annotated = draw_yolo_boxes(bgr, result["detections"])
    else:
        raise ValueError(f"Unknown model type '{model_type}'. Choose 'cnn' or 'yolo'.")

    output_name = f"annotated_{uuid4().hex[:12]}.jpg"
    output_path = OUTPUTS_DIR / output_name
    cv2.imwrite(str(output_path), annotated)

    output_url = f"/outputs/{output_name}"
    download_url = f"/api/outputs/{output_name}/download"

    record_id = record_detection(
        input_type="image",
        model_type=mode,
        filename=filename or "uploaded_image.jpg",
        fruit_counts=result["fruit_counts"],
        top_fruit=result["predicted_class"],
        top_confidence=result["confidence"],
        frames_processed=1,
        details={
            "top_predictions": result.get("top_predictions", []),
            "detections_count": len(result.get("detections", [])),
        },
        output_url=output_url,
    )

    h, w = bgr.shape[:2]
    return {
        **result,
        "record_id": record_id,
        "filename": filename,
        "image_width": w,
        "image_height": h,
        "output_filename": output_name,
        "annotated_image_url": output_url,
        "download_url": download_url,
        "annotated_image_base64": encode_bgr_to_base64(annotated),
    }
