"""Streamlit Community Cloud entry point for FruitVision AI."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from backend.analytics import clear_history, get_analytics_summary, init_db
from backend.camera_processor import process_camera_frame
from backend.cnn_model import cnn_classifier
from backend.config import (
    CNN_CONFUSION_MATRIX_PATH,
    CNN_HISTORY_PLOT_PATH,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_VIDEO_FRAME_INTERVAL,
)
from backend.image_processor import run_image_detection
from backend.video_processor import video_job_manager
from backend.yolo_detector import draw_cnn_banner, draw_yolo_boxes, yolo_detector

st.set_page_config(
    page_title="FRUITVISION AI — Intelligent Fruit Recognition System",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()

st.markdown(
    """
    <style>
    .stApp { background-color: #09090D; color: #F4F4F6; }
    section[data-testid="stSidebar"] { background-color: #111117; border-right: 1px solid #232331; }
    .fv-card {
        background: #111117;
        border: 1px solid #232331;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .fv-accent { color: #E8B931; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def warm_cnn_status():
    return cnn_classifier.get_status()


@st.cache_resource
def warm_yolo_status():
    return yolo_detector.get_status()


cnn_status = warm_cnn_status()
yolo_status = warm_yolo_status()

if "confidence_threshold" not in st.session_state:
    st.session_state.confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD
if "frame_interval" not in st.session_state:
    st.session_state.frame_interval = DEFAULT_VIDEO_FRAME_INTERVAL

with st.sidebar:
    st.markdown("### FRUITVISION AI")
    st.caption("Intelligent Fruit Recognition System · BETA 0.1")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Image Detection",
            "Video Detection",
            "Live Camera",
            "Analytics",
            "Settings",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    available_modes = []
    if cnn_status["available"]:
        available_modes.append("CNN Classification")
    if yolo_status["available"]:
        available_modes.append("YOLO Object Detection")

    if not available_modes:
        st.error("No trained models found in `backend/models/`.")
        selected_mode_label = None
    else:
        selected_mode_label = st.selectbox("Detection Model", available_modes)

    model_type = "yolo" if selected_mode_label == "YOLO Object Detection" else "cnn"

    st.caption(f"CNN: {'Ready' if cnn_status['available'] else 'Missing'} ({cnn_status['num_classes']} classes)")
    st.caption(f"YOLO: {'Ready' if yolo_status['available'] else 'Missing'} ({yolo_status['num_classes']} classes)")


def render_results_panel(result: dict, active_model: str) -> None:
    st.markdown("#### Detection Results")
    col1, col2, col3 = st.columns(3)
    col1.metric("Top / Dominant Fruit", result.get("predicted_class") or "None")
    col2.metric("Confidence", f"{float(result.get('confidence', 0.0)):.1f}%")
    col3.metric("Total Fruits Detected", int(result.get("total_fruits", 0)))

    counts = result.get("fruit_counts") or {}
    if counts:
        st.markdown("**Individual Fruit Counts**")
        st.dataframe(
            pd.DataFrame(
                [{"Fruit": k, "Count": v} for k, v in counts.items()]
            ),
            use_container_width=True,
            hide_index=True,
        )

    if active_model == "cnn" and result.get("top_predictions"):
        st.markdown("**Top CNN Probabilities**")
        st.dataframe(
            pd.DataFrame(result["top_predictions"]),
            use_container_width=True,
            hide_index=True,
        )
        st.info(
            "CNN Classification identifies the dominant fruit in the image using "
            "Fruits-360 and does not generate bounding boxes."
        )
    elif active_model == "yolo":
        st.info(
            "YOLO Object Detection localizes multiple fruits with bounding boxes "
            "and counts each detected object."
        )


if page == "Overview":
    st.title("FRUITVISION AI — Overview")
    analytics = get_analytics_summary()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Fruits Detected", analytics["total_fruits_recognized"])
    c2.metric("Unique Fruit Classes", analytics["unique_fruits_recognized"])
    c3.metric(
        "CNN Test Accuracy",
        f"{cnn_status['test_accuracy']}%" if cnn_status.get("test_accuracy") else "—",
    )
    c4.metric("Frames Processed", analytics["total_frames_processed"])

    left, right = st.columns(2)
    with left:
        st.markdown(
            f"""
            <div class="fv-card">
                <div class="fv-accent">CNN Classification Engine</div>
                <p style="color:#A1A1AA;font-size:0.9rem;margin-top:6px;">
                    TensorFlow/Keras model trained on <strong>{cnn_status['num_classes']}</strong> Fruits-360 classes (100×100 RGB).
                    Predicts the single dominant fruit class without bounding boxes.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"""
            <div class="fv-card">
                <div class="fv-accent">YOLO Object Detection Engine</div>
                <p style="color:#A1A1AA;font-size:0.9rem;margin-top:6px;">
                    Ultralytics YOLOv8n detector trained on bounding-box annotated fruit images
                    (<strong>{', '.join(yolo_status.get('classes') or ['None'])}</strong>).
                    Draws bounding boxes and counts individual fruits.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

elif page == "Image Detection":
    st.title("Image Detection")
    uploaded = st.file_uploader(
        "Upload a fruit image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded and selected_mode_label:
        col_img, col_res = st.columns([1.4, 1])
        with col_img:
            st.image(uploaded, caption=uploaded.name, use_container_width=True)
            run_btn = st.button("Run Detection", type="primary", use_container_width=True)

        if run_btn:
            with st.spinner("Running inference..."):
                res = run_image_detection(
                    image_bytes=uploaded.getvalue(),
                    filename=uploaded.name,
                    model_type=model_type,
                    confidence_threshold=st.session_state.confidence_threshold,
                )
            out_path = Path("backend/outputs") / res["output_filename"]
            with col_img:
                if out_path.exists():
                    st.image(str(out_path), caption="Annotated Output", use_container_width=True)
                    st.download_button(
                        "Download Annotated Image",
                        data=out_path.read_bytes(),
                        file_name=res["output_filename"],
                        mime="image/jpeg",
                        use_container_width=True,
                    )
            with col_res:
                render_results_panel(res, model_type)

elif page == "Video Detection":
    st.title("Video Detection")
    uploaded_vid = st.file_uploader(
        "Upload a video file (MP4, AVI, MOV)",
        type=["mp4", "avi", "mov"],
    )
    interval = st.number_input(
        "Frame sampling interval (process every N frames)",
        min_value=1,
        max_value=60,
        value=st.session_state.frame_interval,
    )

    if uploaded_vid and selected_mode_label:
        st.video(uploaded_vid)
        if st.button("Start Processing", type="primary"):
            job = video_job_manager.start_job(
                video_bytes=uploaded_vid.getvalue(),
                filename=uploaded_vid.name,
                model_type=model_type,
                confidence_threshold=st.session_state.confidence_threshold,
                frame_interval=int(interval),
            )
            progress_bar = st.progress(0.0)
            status_text = st.empty()
            preview_slot = st.empty()

            while True:
                st_data = video_job_manager.get_status(job["job_id"])
                progress_bar.progress(min(1.0, float(st_data.get("progress", 0.0)) / 100.0))
                status_text.write(
                    f"Status: **{st_data['status'].upper()}** · "
                    f"Frames: {st_data['frames_processed']} / {st_data['total_frames'] or '?'}"
                )
                if st_data.get("latest_preview_base64"):
                    preview_slot.image(st_data["latest_preview_base64"], use_container_width=True)
                if st_data["status"] in ("completed", "stopped", "failed"):
                    break
                time.sleep(0.4)

            if st_data["status"] == "failed":
                st.error(st_data.get("error") or "Video processing failed.")
            else:
                render_results_panel(
                    {
                        "predicted_class": st_data.get("top_fruit"),
                        "confidence": st_data.get("current_confidence", 0.0),
                        "total_fruits": st_data.get("total_fruits", 0),
                        "fruit_counts": st_data.get("fruit_counts", {}),
                    },
                    model_type,
                )
                out_url = st_data.get("output_video_url")
                if out_url:
                    out_file = Path("backend/outputs") / Path(out_url).name
                    if out_file.exists():
                        st.download_button(
                            "Download Processed Video",
                            data=out_file.read_bytes(),
                            file_name=out_file.name,
                            mime="video/mp4",
                        )

elif page == "Live Camera":
    st.title("Live Camera Detection")
    st.caption("Uses your browser camera (laptop webcam or mobile front/rear camera).")

    cam_img = st.camera_input("Capture a frame from your camera")
    if cam_img and selected_mode_label:
        raw_bytes = cam_img.getvalue()
        res = process_camera_frame(
            image_bytes=raw_bytes,
            model_type=model_type,
            confidence_threshold=st.session_state.confidence_threshold,
            record_to_history=True,
        )
        import numpy as np

        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if model_type == "yolo":
            annotated = draw_yolo_boxes(bgr, res["detections"])
        else:
            annotated = draw_cnn_banner(bgr, res["predicted_class"], res["confidence"])
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        c1, c2 = st.columns([1.3, 1])
        c1.image(rgb, caption=f"Inference: {res['inference_ms']} ms", use_container_width=True)
        with c2:
            render_results_panel(res, model_type)

elif page == "Analytics":
    st.title("Analytics & Training Metrics")
    analytics = get_analytics_summary()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Images Processed", analytics["total_images_processed"])
    c2.metric("Videos Processed", analytics["total_videos_processed"])
    c3.metric("Total Fruits Recognized", analytics["total_fruits_recognized"])
    c4.metric("Most Frequent Fruit", analytics["most_frequent_fruit"] or "—")

    if analytics["fruit_distribution"]:
        st.subheader("Fruit-Wise Detection Distribution")
        df_dist = pd.DataFrame(analytics["fruit_distribution"]).set_index("fruit")
        st.bar_chart(df_dist)

    col_a, col_b = st.columns(2)
    if CNN_HISTORY_PLOT_PATH.exists():
        col_a.image(str(CNN_HISTORY_PLOT_PATH), caption="CNN Training Accuracy & Loss", use_container_width=True)
    if CNN_CONFUSION_MATRIX_PATH.exists():
        col_b.image(str(CNN_CONFUSION_MATRIX_PATH), caption="Fruits-360 Test Confusion Matrix", use_container_width=True)

    st.subheader("Detection History")
    if st.button("Clear History"):
        clear_history()
        st.rerun()

    if analytics["recent_history"]:
        st.dataframe(
            pd.DataFrame(analytics["recent_history"])[
                ["created_at", "input_type", "model_type", "filename", "top_fruit", "top_confidence", "total_fruits"]
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No detections recorded yet.")

elif page == "Settings":
    st.title("Settings")
    st.session_state.confidence_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=float(st.session_state.confidence_threshold),
        step=0.05,
    )
    st.session_state.frame_interval = st.slider(
        "Default Video Frame Sampling Interval",
        min_value=1,
        max_value=30,
        value=int(st.session_state.frame_interval),
    )
    st.json({"cnn": cnn_status, "yolo": yolo_status})
