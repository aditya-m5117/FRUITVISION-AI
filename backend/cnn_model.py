"""TensorFlow/Keras CNN classifier wrapper for Fruits-360 inference."""

from __future__ import annotations

import json
import threading
from typing import Any

import cv2
import numpy as np

from backend.config import (
    CLASS_NAMES_PATH,
    CNN_IMAGE_SIZE,
    CNN_METRICS_PATH,
    CNN_MODEL_PATH,
)


class CNNModelNotReadyError(RuntimeError):
    """Raised when the trained CNN model or class names file is unavailable."""


class CNNFruitClassifier:
    """Thread-safe lazy loader and inference engine for the Fruits-360 CNN."""

    def __init__(self) -> None:
        self._model = None
        self._class_names: list[str] = []
        self._lock = threading.Lock()

    def is_available(self) -> bool:
        return CNN_MODEL_PATH.exists() and CLASS_NAMES_PATH.exists()

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._class_names:
            return
        with self._lock:
            if self._model is not None and self._class_names:
                return
            if not self.is_available():
                raise CNNModelNotReadyError(
                    "Trained CNN model not found. Run `python -m backend.train_cnn` "
                    "to train and generate `backend/models/fruit_cnn.keras` and "
                    "`backend/models/class_names.json`."
                )
            import tensorflow as tf

            self._class_names = json.loads(
                CLASS_NAMES_PATH.read_text(encoding="utf-8")
            )
            self._model = tf.keras.models.load_model(str(CNN_MODEL_PATH))

    def reload(self) -> None:
        """Clear cached model so it reloads from disk on next prediction."""
        with self._lock:
            self._model = None
            self._class_names = []

    def get_status(self) -> dict[str, Any]:
        classes: list[str] = []
        if CLASS_NAMES_PATH.exists():
            try:
                classes = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
            except Exception:
                classes = []

        metrics = None
        if CNN_METRICS_PATH.exists():
            try:
                metrics = json.loads(CNN_METRICS_PATH.read_text(encoding="utf-8"))
            except Exception:
                metrics = None

        available = self.is_available()
        return {
            "available": available,
            "model_path": str(CNN_MODEL_PATH),
            "num_classes": len(classes),
            "classes": classes,
            "image_size": list(CNN_IMAGE_SIZE),
            "metrics_available": metrics is not None,
            "val_accuracy": metrics.get("final_val_accuracy") if metrics else None,
            "test_accuracy": metrics.get("test_accuracy") if metrics else None,
            "message": (
                f"CNN classifier ready ({len(classes)} Fruits-360 classes)."
                if available
                else "CNN model has not been trained yet. Run training script first."
            ),
        }

    def predict_bgr(
        self,
        bgr_image: np.ndarray,
        top_k: int = 3,
        confidence_threshold: float = 0.0,
    ) -> dict[str, Any]:
        """Classify the dominant fruit in a BGR OpenCV image."""
        if bgr_image is None or bgr_image.size == 0:
            raise ValueError("Empty image provided for CNN classification.")

        self._ensure_loaded()
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, CNN_IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        batch = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)

        with self._lock:
            probs = self._model.predict(batch, verbose=0)[0]

        sorted_indices = np.argsort(probs)[::-1]
        top_predictions = []
        for idx in sorted_indices[: max(1, top_k)]:
            conf_pct = round(float(probs[idx]) * 100.0, 2)
            top_predictions.append(
                {
                    "class_name": self._class_names[int(idx)],
                    "confidence": conf_pct,
                }
            )

        best = top_predictions[0]
        meets_threshold = best["confidence"] >= (confidence_threshold * 100.0)
        predicted_label = best["class_name"] if meets_threshold else "Uncertain"
        fruit_counts = {predicted_label: 1} if meets_threshold else {}

        return {
            "mode": "cnn",
            "predicted_class": predicted_label,
            "confidence": best["confidence"],
            "top_predictions": top_predictions,
            "total_fruits": 1 if meets_threshold else 0,
            "fruit_counts": fruit_counts,
            "detections": [],
            "explanation": (
                "CNN classification predicts the single dominant fruit class in the "
                "frame and does not generate bounding boxes."
            ),
        }


cnn_classifier = CNNFruitClassifier()
