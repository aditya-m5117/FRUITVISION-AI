"""Convert Pascal VOC fruit annotations (archive.zip) to YOLO format and train YOLOv8n."""

from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

from backend.config import (
    MODELS_DIR,
    VOC_DETECTION_DIR,
    YOLO_DETECTION_DIR,
    YOLO_METRICS_PATH,
    YOLO_MODEL_PATH,
)

YOLO_CLASSES = ["apple", "banana", "orange"]


def convert_voc_split(voc_dir: Path, img_out: Path, lbl_out: Path) -> int:
    """Convert Pascal VOC XML + JPG pairs into normalized YOLO txt labels."""
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    converted = 0
    for xml_path in sorted(voc_dir.glob("*.xml")):
        tree = ET.parse(xml_path)
        root = tree.getroot()

        size_el = root.find("size")
        width = float(size_el.find("width").text)
        height = float(size_el.find("height").text)

        img_candidate = xml_path.with_suffix(".jpg")
        if not img_candidate.exists():
            filename_el = root.find("filename")
            if filename_el is not None:
                img_candidate = voc_dir / filename_el.text
        if not img_candidate.exists():
            continue

        # Ensure image dimensions are valid (some VOC XMLs can have 0x0)
        if width <= 0 or height <= 0:
            import cv2

            im = cv2.imread(str(img_candidate))
            if im is None:
                continue
            height, width = im.shape[:2]

        lines: list[str] = []
        for obj in root.findall("object"):
            cls_name = obj.find("name").text.strip().lower()
            if cls_name not in YOLO_CLASSES:
                continue
            cls_idx = YOLO_CLASSES.index(cls_name)
            bnd = obj.find("bndbox")
            xmin = max(0.0, float(bnd.find("xmin").text))
            ymin = max(0.0, float(bnd.find("ymin").text))
            xmax = min(width, float(bnd.find("xmax").text))
            ymax = min(height, float(bnd.find("ymax").text))
            if xmax <= xmin or ymax <= ymin:
                continue

            x_center = ((xmin + xmax) / 2.0) / width
            y_center = ((ymin + ymax) / 2.0) / height
            box_w = (xmax - xmin) / width
            box_h = (ymax - ymin) / height
            lines.append(
                f"{cls_idx} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}"
            )

        if not lines:
            continue

        shutil.copy2(img_candidate, img_out / img_candidate.name)
        (lbl_out / f"{img_candidate.stem}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        converted += 1

    return converted


def prepare_yolo_dataset() -> Path:
    """Build YOLO dataset directory and data.yaml from VOC detection dataset."""
    train_voc = VOC_DETECTION_DIR / "train_zip" / "train"
    val_voc = VOC_DETECTION_DIR / "test_zip" / "test"
    if not train_voc.exists() or not val_voc.exists():
        raise FileNotFoundError(
            f"Expected Pascal VOC folders at {train_voc} and {val_voc}"
        )

    n_train = convert_voc_split(
        train_voc,
        YOLO_DETECTION_DIR / "images" / "train",
        YOLO_DETECTION_DIR / "labels" / "train",
    )
    n_val = convert_voc_split(
        val_voc,
        YOLO_DETECTION_DIR / "images" / "val",
        YOLO_DETECTION_DIR / "labels" / "val",
    )
    print(f"Prepared YOLO dataset: {n_train} train images, {n_val} val images")

    data_yaml = YOLO_DETECTION_DIR / "data.yaml"
    yaml_content = {
        "path": str(YOLO_DETECTION_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(YOLO_CLASSES)},
    }
    data_yaml.write_text(yaml.safe_dump(yaml_content, sort_keys=False), encoding="utf-8")
    return data_yaml


def train(epochs: int = 20, imgsz: int = 416) -> None:
    from ultralytics import YOLO

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    data_yaml = prepare_yolo_dataset()

    base_weights = MODELS_DIR / "yolov8n.pt"
    model = YOLO(str(base_weights) if base_weights.exists() else "yolov8n.pt")

    runs_dir = MODELS_DIR / "yolo_runs"
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=16,
        project=str(runs_dir),
        name="fruitvision_yolo",
        exist_ok=True,
        verbose=True,
    )

    best_candidate = runs_dir / "fruitvision_yolo" / "weights" / "best.pt"
    if not best_candidate.exists():
        raise FileNotFoundError(f"Training completed without producing {best_candidate}")

    shutil.copy2(best_candidate, YOLO_MODEL_PATH)

    metrics_dict = getattr(results, "results_dict", {}) or {}
    payload = {
        "model_name": "YOLOv8n-FruitVision",
        "classes": YOLO_CLASSES,
        "epochs": epochs,
        "imgsz": imgsz,
        "map50": round(float(metrics_dict.get("metrics/mAP50(B)", 0.0)) * 100.0, 2),
        "map50_95": round(float(metrics_dict.get("metrics/mAP50-95(B)", 0.0)) * 100.0, 2),
        "precision": round(float(metrics_dict.get("metrics/precision(B)", 0.0)) * 100.0, 2),
        "recall": round(float(metrics_dict.get("metrics/recall(B)", 0.0)) * 100.0, 2),
    }
    YOLO_METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved YOLO weights -> {YOLO_MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8n on VOC fruit dataset.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=416)
    args = parser.parse_args()
    train(epochs=args.epochs, imgsz=args.imgsz)
