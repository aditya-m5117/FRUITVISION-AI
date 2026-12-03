"""Configuration constants and path definitions for FruitVision AI."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
MODELS_DIR = BACKEND_DIR / "models"
OUTPUTS_DIR = BACKEND_DIR / "outputs"
DATASETS_DIR = BASE_DIR / "datasets"

# Ensure working directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Fruits-360 classification dataset paths
FRUITS360_ROOT = DATASETS_DIR / "fruits-360_100x100" / "fruits-360"
FRUITS360_TRAIN_DIR = FRUITS360_ROOT / "Training"
FRUITS360_TEST_DIR = FRUITS360_ROOT / "Test"

# Separate Pascal VOC object detection dataset (archive.zip) & converted YOLO dataset
VOC_DETECTION_DIR = DATASETS_DIR / "fruit_detection_voc"
YOLO_DETECTION_DIR = DATASETS_DIR / "fruit_detection_yolo"

# Saved model & metrics artifact paths
CNN_MODEL_PATH = MODELS_DIR / "fruit_cnn.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
CNN_METRICS_PATH = MODELS_DIR / "cnn_training_metrics.json"
CNN_HISTORY_PLOT_PATH = MODELS_DIR / "training_history.png"
CNN_CONFUSION_MATRIX_PATH = MODELS_DIR / "confusion_matrix.png"

YOLO_MODEL_PATH = MODELS_DIR / "best.pt"
YOLO_METRICS_PATH = MODELS_DIR / "yolo_training_metrics.json"

# SQLite analytics database
DB_PATH = BACKEND_DIR / "fruitvision_analytics.db"

# CNN configuration
CNN_IMAGE_SIZE = (100, 100)
CNN_BATCH_SIZE = 32
CNN_EPOCHS = 12
CNN_VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

# Configurable subset of Fruits-360 classes for fast, reliable training.
# Set to None to train on all classes present in FRUITS360_TRAIN_DIR that also have test images.
SELECTED_FRUIT_CLASSES = [
    "Apple Granny Smith 1",
    "Apple Red 1",
    "Avocado 1",
    "Banana 1",
    "Blueberry 1",
    "Cherry 1",
    "Grape Blue 1",
    "Kiwi 1",
    "Lemon 1",
    "Mango 1",
    "Orange 1",
    "Papaya 1",
    "Peach 1",
    "Pear 1",
    "Pineapple 1",
    "Pomegranate 1",
    "Strawberry 1",
    "Watermelon 1",
]

# Inference & media configuration
DEFAULT_CONFIDENCE_THRESHOLD = 0.35
DEFAULT_VIDEO_FRAME_INTERVAL = 5
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}
