"""FastAPI application entry point for FruitVision AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.analytics import (
    clear_history,
    get_analytics_summary,
    get_detection_history,
    init_db,
)
from backend.camera_processor import process_camera_frame
from backend.cnn_model import CNNModelNotReadyError, cnn_classifier
from backend.config import (
    BASE_DIR,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_VIDEO_FRAME_INTERVAL,
    FRUITS360_TEST_DIR,
    FRUITS360_TRAIN_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    VOC_DETECTION_DIR,
)
from backend.image_processor import run_image_detection
from backend.video_processor import video_job_manager
from backend.yolo_detector import YOLOModelUnavailableError, yolo_detector

app = FastAPI(
    title="FruitVision AI",
    description="Intelligent Fruit Recognition System (CNN Classification & YOLO Object Detection)",
    version="0.1.0-beta",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.mount("/models", StaticFiles(directory=str(MODELS_DIR)), name="models")


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "online",
        "app": "FRUITVISION AI",
        "version": "BETA 0.1",
        "cnn_ready": cnn_classifier.is_available(),
        "yolo_ready": yolo_detector.is_available(),
    }


@app.get("/api/models/status")
def models_status() -> dict[str, Any]:
    train_classes = (
        len([d for d in FRUITS360_TRAIN_DIR.iterdir() if d.is_dir()])
        if FRUITS360_TRAIN_DIR.exists()
        else 0
    )
    test_classes = (
        len([d for d in FRUITS360_TEST_DIR.iterdir() if d.is_dir()])
        if FRUITS360_TEST_DIR.exists()
        else 0
    )
    return {
        "system_status": "online",
        "cnn": cnn_classifier.get_status(),
        "yolo": yolo_detector.get_status(),
        "dataset": {
            "fruits360_available": FRUITS360_TRAIN_DIR.exists(),
            "fruits360_total_classes": train_classes,
            "fruits360_test_classes": test_classes,
            "voc_detection_available": (VOC_DETECTION_DIR / "train_zip").exists(),
        },
        "defaults": {
            "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
            "video_frame_interval": DEFAULT_VIDEO_FRAME_INTERVAL,
        },
    }


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    model_type: str = Form("cnn"),
    confidence_threshold: float = Form(DEFAULT_CONFIDENCE_THRESHOLD),
) -> dict[str, Any]:
    try:
        contents = await file.read()
        return run_image_detection(
            image_bytes=contents,
            filename=file.filename or "upload.jpg",
            model_type=model_type,
            confidence_threshold=confidence_threshold,
        )
    except (CNNModelNotReadyError, YOLOModelUnavailableError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Image detection failed: {exc}") from exc


@app.post("/api/detect/video")
async def start_video_detection(
    file: UploadFile = File(...),
    model_type: str = Form("cnn"),
    confidence_threshold: float = Form(DEFAULT_CONFIDENCE_THRESHOLD),
    frame_interval: int = Form(DEFAULT_VIDEO_FRAME_INTERVAL),
) -> dict[str, Any]:
    try:
        contents = await file.read()
        return video_job_manager.start_job(
            video_bytes=contents,
            filename=file.filename or "upload.mp4",
            model_type=model_type,
            confidence_threshold=confidence_threshold,
            frame_interval=frame_interval,
        )
    except (CNNModelNotReadyError, YOLOModelUnavailableError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video processing failed: {exc}") from exc


@app.get("/api/detect/video/{job_id}")
def get_video_job_status(job_id: str) -> dict[str, Any]:
    try:
        return video_job_manager.get_status(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/detect/video/{job_id}/stop")
def stop_video_job(job_id: str) -> dict[str, Any]:
    try:
        return video_job_manager.stop_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/detect/camera")
async def detect_camera_frame(
    file: UploadFile = File(...),
    model_type: str = Form("cnn"),
    confidence_threshold: float = Form(DEFAULT_CONFIDENCE_THRESHOLD),
    record_history: bool = Form(False),
) -> dict[str, Any]:
    try:
        contents = await file.read()
        return process_camera_frame(
            image_bytes=contents,
            model_type=model_type,
            confidence_threshold=confidence_threshold,
            record_to_history=record_history,
        )
    except (CNNModelNotReadyError, YOLOModelUnavailableError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Camera inference failed: {exc}") from exc


@app.get("/api/analytics")
def analytics_summary() -> dict[str, Any]:
    return get_analytics_summary()


@app.get("/api/history")
def detection_history(limit: int = Query(50, ge=1, le=200)) -> dict[str, Any]:
    return {"history": get_detection_history(limit=limit)}


@app.delete("/api/history")
def delete_detection_history() -> dict[str, Any]:
    deleted = clear_history()
    return {"deleted": deleted}


@app.get("/api/outputs/{filename}/download")
def download_output_file(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = OUTPUTS_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Output file not found.")
    return FileResponse(
        path=str(target),
        filename=safe_name,
        media_type="application/octet-stream",
    )


FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"
if FRONTEND_DIST_DIR.exists():
    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True),
        name="frontend",
    )
