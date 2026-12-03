"""Asynchronous frame-sampled OpenCV video processing pipeline."""

from __future__ import annotations

import threading
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2

from backend.analytics import record_detection
from backend.cnn_model import cnn_classifier
from backend.config import (
    ALLOWED_VIDEO_EXTENSIONS,
    DEFAULT_VIDEO_FRAME_INTERVAL,
    OUTPUTS_DIR,
)
from backend.image_processor import encode_bgr_to_base64
from backend.yolo_detector import draw_cnn_banner, draw_yolo_boxes, yolo_detector


class VideoJobManager:
    """Tracks background video detection jobs with clean start/stop lifecycle."""

    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _create_writer(
        self, base_path: Path, fps: float, width: int, height: int
    ) -> tuple[cv2.VideoWriter, Path]:
        """Use reliable mp4v writer (with avi/MJPG fallback)."""
        candidates = [
            ("mp4v", base_path.with_suffix(".mp4")),
            ("MJPG", base_path.with_suffix(".avi")),
        ]
        for fourcc_str, candidate_path in candidates:
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            writer = cv2.VideoWriter(str(candidate_path), fourcc, fps, (width, height))
            if writer.isOpened():
                return writer, candidate_path
            writer.release()
        raise RuntimeError("Could not initialize OpenCV VideoWriter with any supported codec.")

    def start_job(
        self,
        *,
        video_bytes: bytes,
        filename: str,
        model_type: str,
        confidence_threshold: float,
        frame_interval: int = DEFAULT_VIDEO_FRAME_INTERVAL,
    ) -> dict[str, Any]:
        ext = Path(filename or "video.mp4").suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            raise ValueError(
                f"Unsupported video format '{ext or 'unknown'}'. Supported formats: MP4, AVI, MOV."
            )
        if not video_bytes:
            raise ValueError("Uploaded video file is empty.")

        mode = model_type.strip().lower()
        if mode == "cnn":
            cnn_classifier._ensure_loaded()
        elif mode == "yolo":
            yolo_detector._ensure_loaded()
        else:
            raise ValueError(f"Unknown model type '{model_type}'. Choose 'cnn' or 'yolo'.")

        job_id = uuid4().hex[:12]
        src_path = OUTPUTS_DIR / f"video_src_{job_id}{ext}"
        src_path.write_bytes(video_bytes)

        cap = cv2.VideoCapture(str(src_path))
        if not cap.isOpened():
            src_path.unlink(missing_ok=True)
            raise ValueError("Unable to open video file. The codec or container may be corrupted.")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
        if fps <= 0 or fps > 120:
            fps = 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        if width <= 0 or height <= 0:
            src_path.unlink(missing_ok=True)
            raise ValueError("Video stream has invalid frame dimensions.")

        safe_interval = max(1, int(frame_interval))
        job_state: dict[str, Any] = {
            "job_id": job_id,
            "filename": filename,
            "model_type": mode,
            "status": "processing",
            "progress": 0.0,
            "frames_processed": 0,
            "frames_inferred": 0,
            "total_frames": total_frames,
            "fps": round(fps, 2),
            "frame_interval": safe_interval,
            "total_fruits": 0,
            "fruit_counts": {},
            "current_confidence": 0.0,
            "top_fruit": None,
            "latest_preview_base64": None,
            "output_video_url": None,
            "download_url": None,
            "stop_requested": False,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job_state

        worker = threading.Thread(
            target=self._process_video,
            args=(job_id, src_path, mode, confidence_threshold, safe_interval, fps, width, height),
            daemon=True,
        )
        worker.start()
        return self.get_status(job_id)

    def _process_video(
        self,
        job_id: str,
        src_path: Path,
        mode: str,
        confidence_threshold: float,
        frame_interval: int,
        fps: float,
        width: int,
        height: int,
    ) -> None:
        cap = None
        writer = None
        out_path: Path | None = None
        fruit_counter: Counter[str] = Counter()
        frames_processed = 0
        frames_inferred = 0
        last_result: dict[str, Any] | None = None
        confidence_sum = 0.0

        try:
            cap = cv2.VideoCapture(str(src_path))
            out_base = OUTPUTS_DIR / f"video_out_{job_id}"
            writer, out_path = self._create_writer(out_base, fps, width, height)

            while True:
                with self._lock:
                    if self._jobs[job_id]["stop_requested"]:
                        break

                ok, frame = cap.read()
                if not ok:
                    break

                should_infer = (frames_processed % frame_interval == 0) or (last_result is None)
                if should_infer:
                    if mode == "cnn":
                        last_result = cnn_classifier.predict_bgr(
                            frame, top_k=3, confidence_threshold=confidence_threshold
                        )
                    else:
                        last_result = yolo_detector.predict_bgr(
                            frame, confidence_threshold=confidence_threshold
                        )
                    frames_inferred += 1

                    for fruit, cnt in last_result["fruit_counts"].items():
                        fruit_counter[fruit] += int(cnt)
                    confidence_sum += float(last_result["confidence"])

                if mode == "cnn" and last_result is not None:
                    annotated = draw_cnn_banner(
                        frame, last_result["predicted_class"], last_result["confidence"]
                    )
                elif mode == "yolo" and last_result is not None:
                    annotated = draw_yolo_boxes(frame, last_result["detections"])
                else:
                    annotated = frame

                writer.write(annotated)
                frames_processed += 1

                if should_infer or frames_processed % 10 == 0:
                    preview_frame = annotated
                    if width > 720:
                        scale = 720.0 / width
                        preview_frame = cv2.resize(
                            annotated, (720, max(1, int(height * scale)))
                        )
                    preview_b64 = encode_bgr_to_base64(preview_frame, quality=72)
                    with self._lock:
                        job = self._jobs[job_id]
                        total = job["total_frames"]
                        job["frames_processed"] = frames_processed
                        job["frames_inferred"] = frames_inferred
                        job["progress"] = (
                            round(min(99.0, (frames_processed / total) * 100.0), 1)
                            if total > 0
                            else 0.0
                        )
                        job["fruit_counts"] = dict(fruit_counter)
                        job["total_fruits"] = int(sum(fruit_counter.values()))
                        job["current_confidence"] = (
                            round(float(last_result["confidence"]), 2)
                            if last_result
                            else 0.0
                        )
                        job["top_fruit"] = (
                            fruit_counter.most_common(1)[0][0]
                            if fruit_counter
                            else None
                        )
                        job["latest_preview_base64"] = preview_b64

        except Exception as exc:
            with self._lock:
                self._jobs[job_id]["status"] = "failed"
                self._jobs[job_id]["error"] = str(exc)
            return
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
            src_path.unlink(missing_ok=True)

        avg_conf = (confidence_sum / frames_inferred) if frames_inferred else 0.0
        top_fruit = fruit_counter.most_common(1)[0][0] if fruit_counter else None
        output_url = f"/outputs/{out_path.name}" if out_path else None
        download_url = f"/api/outputs/{out_path.name}/download" if out_path else None

        record_detection(
            input_type="video",
            model_type=mode,
            filename=self._jobs[job_id]["filename"],
            fruit_counts=dict(fruit_counter),
            top_fruit=top_fruit,
            top_confidence=round(avg_conf, 2),
            frames_processed=frames_processed,
            details={
                "frames_inferred": frames_inferred,
                "frame_interval": frame_interval,
            },
            output_url=output_url,
        )

        with self._lock:
            job = self._jobs[job_id]
            was_stopped = job["stop_requested"]
            job["status"] = "stopped" if was_stopped else "completed"
            job["progress"] = 100.0 if not was_stopped else job["progress"]
            job["frames_processed"] = frames_processed
            job["frames_inferred"] = frames_inferred
            job["fruit_counts"] = dict(fruit_counter)
            job["total_fruits"] = int(sum(fruit_counter.values()))
            job["top_fruit"] = top_fruit
            job["output_video_url"] = output_url
            job["download_url"] = download_url

    def get_status(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"Video processing job '{job_id}' not found.")
            return dict(job)

    def stop_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"Video processing job '{job_id}' not found.")
            job["stop_requested"] = True
            return dict(job)


video_job_manager = VideoJobManager()
