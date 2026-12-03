# FRUITVISION AI

**Intelligent Fruit Recognition System** (`BETA 0.1`)

FruitVision AI is an end-to-end computer vision web application built with **FastAPI**, **TensorFlow/Keras**, **Ultralytics YOLO**, **OpenCV**, and **React + Vite**. It supports three input modes—**Image Upload**, **Video Upload**, and **Browser Live Camera** (laptop webcams, USB cameras, and mobile front/rear cameras)—and clearly separates **CNN Image Classification** from **YOLO Object Detection**.

---

## 1. Dataset Structure

Original dataset archives in the project root are left untouched:

1. **Fruits-360 Classification Dataset (`archive (1).zip` -> `datasets/fruits-360_100x100/fruits-360/`)**
   - `Training/`: **278** fruit/produce classes (**149,465** `100x100` JPG images)
   - `Test/`: **278** classes (**49,785** `100x100` JPG images)
   - Used for **CNN image classification**. It provides image-level class folders, not object-detection bounding boxes.
   - `backend/config.py` configures a default subset of **18** iconic fruit classes (`SELECTED_FRUIT_CLASSES`), or you can pass `--all-classes` to train across all valid classes.

2. **Fruit Object Detection Dataset (`archive.zip` -> `datasets/fruit_detection_voc/`)**
   - `train_zip/train/`: **240** JPG + Pascal VOC `.xml` bounding-box pairs
   - `test_zip/test/`: **60** JPG + Pascal VOC `.xml` bounding-box pairs
   - Annotated object classes: `apple`, `banana`, `orange`
   - Converted to YOLO format in `datasets/fruit_detection_yolo/` by `backend/train_yolo.py` to produce `backend/models/best.pt`.

---

## 2. Dependencies

### Python Backend (`backend/requirements.txt`)
- Python 3.10+ (tested on Python 3.14.6)
- `fastapi`, `uvicorn[standard]`, `python-multipart`
- `tensorflow`, `ultralytics`, `opencv-python`
- `pillow`, `scikit-learn`, `matplotlib`, `numpy`, `pyyaml`

### Frontend (`frontend/package.json`)
- Node.js 18+ (LTS)
- `react`, `react-dom`, `lucide-react`, `vite`

---

## 3. Installation

### Backend Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

### Frontend Setup
```powershell
cd frontend
npm install
```

*(If portable Node.js was installed under `.tools\node`, prepend `..\.tools\node` to `PATH` or invoke `..\.tools\node\npm.cmd`.)*

---

## 4. Training the Models

### A. Train the CNN Classifier (Fruits-360)
Trains a lightweight TensorFlow/Keras CNN (`100x100` RGB, normalized pixel values, 80/20 train/validation split + official test evaluation), and generates:
- `backend/models/fruit_cnn.keras`
- `backend/models/class_names.json`
- `backend/models/training_history.png`
- `backend/models/confusion_matrix.png`
- `backend/models/cnn_training_metrics.json`

```powershell
.\.venv\Scripts\python.exe -m backend.train_cnn --epochs 12
```
To train on every valid Fruits-360 class:
```powershell
.\.venv\Scripts\python.exe -m backend.train_cnn --epochs 15 --all-classes
```

### B. Train or Configure YOLO Object Detection
Fruits-360 is a classification dataset and does not provide bounding boxes. `backend/train_yolo.py` converts the separately annotated Pascal VOC dataset (`datasets/fruit_detection_voc/`) into YOLO format and trains a lightweight `YOLOv8n` detector, saving `backend/models/best.pt`:

```powershell
.\.venv\Scripts\python.exe -m backend.train_yolo --epochs 20 --imgsz 416
```
If `backend/models/best.pt` is absent, the dashboard automatically disables the YOLO option and explains that object-detection weights are required.

---

## 5. Running the Application

### Start the FastAPI Backend
From the project root:
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

### Start the React + Vite Frontend
In a second terminal:
```powershell
cd frontend
npm run dev
```
Open `http://localhost:5173` in your browser. Vite proxies `/api`, `/outputs`, and `/models` requests directly to `http://127.0.0.1:8000`.

---

## 6. Using the Three Input Modes

1. **Image Detection**
   - Drag and drop or browse a `.jpg`, `.jpeg`, or `.png` image.
   - Choose **CNN Classification** (predicts dominant fruit class without bounding boxes) or **YOLO Object Detection** (draws bounding boxes and counts individual fruits).
   - Click **Run Detection** and download the annotated image if desired.

2. **Video Detection**
   - Upload an `.mp4`, `.avi`, or `.mov` video.
   - Set the **Frame Sampling Interval** (e.g., every 5 frames) to balance speed and accuracy.
   - Click **Start Processing** to monitor frame-by-frame progress, live preview overlays, and fruit counts, or **Stop Processing** early. Download the processed output video once finished.

3. **Live Camera**
   - Uses browser `navigator.mediaDevices.getUserMedia()` so laptop webcams, USB cameras, and mobile phone front/rear cameras work directly without relying on server OpenCV camera index `0`.
   - Select your camera or toggle **Front / Rear Mode**, click **Start Detection**, and watch real-time FPS, latency, counts, and canvas overlays.
   - *Note for mobile devices:* Browsers require `https://` (or `localhost`) for camera access on remote devices.
