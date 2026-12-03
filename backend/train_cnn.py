"""Train a lightweight TensorFlow/Keras CNN on the Fruits-360 dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from backend.config import (
    CLASS_NAMES_PATH,
    CNN_BATCH_SIZE,
    CNN_CONFUSION_MATRIX_PATH,
    CNN_EPOCHS,
    CNN_HISTORY_PLOT_PATH,
    CNN_IMAGE_SIZE,
    CNN_METRICS_PATH,
    CNN_MODEL_PATH,
    CNN_VALIDATION_SPLIT,
    FRUITS360_TEST_DIR,
    FRUITS360_TRAIN_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    SELECTED_FRUIT_CLASSES,
)


def resolve_class_names(use_all_classes: bool = False) -> list[str]:
    """Resolve and validate fruit class folders present in both Training and Test."""
    if not FRUITS360_TRAIN_DIR.exists() or not FRUITS360_TEST_DIR.exists():
        raise FileNotFoundError(
            f"Fruits-360 Training/Test folders not found at {FRUITS360_TRAIN_DIR.parent}"
        )

    train_dirs = {
        p.name
        for p in FRUITS360_TRAIN_DIR.iterdir()
        if p.is_dir() and any(p.glob("*.jpg"))
    }
    test_dirs = {
        p.name
        for p in FRUITS360_TEST_DIR.iterdir()
        if p.is_dir() and any(p.glob("*.jpg"))
    }
    valid_classes = sorted(train_dirs & test_dirs)

    if use_all_classes or not SELECTED_FRUIT_CLASSES:
        return valid_classes

    missing = [c for c in SELECTED_FRUIT_CLASSES if c not in valid_classes]
    if missing:
        raise ValueError(f"Configured classes missing from dataset: {missing}")
    return sorted(SELECTED_FRUIT_CLASSES)


def build_cnn_model(num_classes: int, image_size: tuple[int, int]) -> tf.keras.Model:
    """Create a lightweight, high-accuracy CNN suitable for CPU/GPU training."""
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.08),
        ],
        name="augmentation",
    )

    inputs = tf.keras.Input(shape=(image_size[0], image_size[1], 3))
    x = data_augmentation(inputs)

    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="FruitVisionCNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_plots(history: dict[str, list[float]]) -> None:
    """Save dark-themed training accuracy and loss charts."""
    epochs_range = range(1, len(history["accuracy"]) + 1)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="#09090D")

    for ax in axes:
        ax.set_facecolor("#121218")
        ax.grid(color="#262633", linestyle="--", linewidth=0.6)

    axes[0].plot(epochs_range, history["accuracy"], color="#E8B931", linewidth=2, label="Train Accuracy")
    axes[0].plot(epochs_range, history["val_accuracy"], color="#60A5FA", linewidth=2, label="Val Accuracy")
    axes[0].set_title("CNN Accuracy", color="#F4F4F6", fontsize=12)
    axes[0].set_xlabel("Epoch", color="#A1A1AA")
    axes[0].set_ylabel("Accuracy", color="#A1A1AA")
    axes[0].legend(frameon=False)

    axes[1].plot(epochs_range, history["loss"], color="#E8B931", linewidth=2, label="Train Loss")
    axes[1].plot(epochs_range, history["val_loss"], color="#F87171", linewidth=2, label="Val Loss")
    axes[1].set_title("CNN Loss", color="#F4F4F6", fontsize=12)
    axes[1].set_xlabel("Epoch", color="#A1A1AA")
    axes[1].set_ylabel("Loss", color="#A1A1AA")
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(CNN_HISTORY_PLOT_PATH, dpi=150, facecolor="#09090D")
    plt.close(fig)


def save_confusion_matrix_plot(
    cm: np.ndarray, class_names: list[str]
) -> None:
    """Render and save a clean confusion matrix PNG."""
    plt.style.use("dark_background")
    size = max(7, min(14, len(class_names) * 0.55))
    fig, ax = plt.subplots(figsize=(size, size * 0.85), facecolor="#09090D")
    ax.set_facecolor("#121218")

    im = ax.imshow(cm, interpolation="nearest", cmap="YlOrBr")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#A1A1AA")

    tick_marks = np.arange(len(class_names))
    short_names = [name.replace(" 1", "") for name in class_names]
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8, color="#E4E4E7")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(short_names, fontsize=8, color="#E4E4E7")

    thresh = cm.max() / 2.0 if cm.size else 0
    if len(class_names) <= 24:
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    format(cm[i, j], "d"),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#09090D" if cm[i, j] > thresh else "#E4E4E7",
                )

    ax.set_title("Test Set Confusion Matrix", color="#F4F4F6", fontsize=12, pad=12)
    ax.set_ylabel("True Label", color="#A1A1AA")
    ax.set_xlabel("Predicted Label", color="#A1A1AA")
    fig.tight_layout()
    fig.savefig(CNN_CONFUSION_MATRIX_PATH, dpi=150, facecolor="#09090D")
    plt.close(fig)


def train(epochs: int = CNN_EPOCHS, use_all_classes: bool = False) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    class_names = resolve_class_names(use_all_classes=use_all_classes)
    print(f"Training FruitVision CNN on {len(class_names)} Fruits-360 classes...")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        FRUITS360_TRAIN_DIR,
        class_names=class_names,
        validation_split=CNN_VALIDATION_SPLIT,
        subset="training",
        seed=RANDOM_SEED,
        image_size=CNN_IMAGE_SIZE,
        batch_size=CNN_BATCH_SIZE,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        FRUITS360_TRAIN_DIR,
        class_names=class_names,
        validation_split=CNN_VALIDATION_SPLIT,
        subset="validation",
        seed=RANDOM_SEED,
        image_size=CNN_IMAGE_SIZE,
        batch_size=CNN_BATCH_SIZE,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        FRUITS360_TEST_DIR,
        class_names=class_names,
        shuffle=False,
        image_size=CNN_IMAGE_SIZE,
        batch_size=CNN_BATCH_SIZE,
    )

    def normalize(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        return tf.cast(images, tf.float32) / 255.0, labels

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(normalize, num_parallel_calls=autotune)
    val_ds = val_ds.map(normalize, num_parallel_calls=autotune)
    if len(class_names) <= 40:
        train_ds = train_ds.cache()
        val_ds = val_ds.cache()
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)
    test_ds = test_ds.map(normalize, num_parallel_calls=autotune).prefetch(autotune)

    model = build_cnn_model(len(class_names), CNN_IMAGE_SIZE)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
        ),
    ]

    hist = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc * 100:.2f}%")

    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    y_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    model.save(CNN_MODEL_PATH)
    CLASS_NAMES_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    history_dict = {
        k: [round(float(v), 5) for v in vals]
        for k, vals in hist.history.items()
    }
    save_training_plots(history_dict)
    save_confusion_matrix_plot(cm, class_names)

    metrics_payload = {
        "model_name": "FruitVisionCNN",
        "image_size": list(CNN_IMAGE_SIZE),
        "num_classes": len(class_names),
        "selected_classes": class_names,
        "epochs_trained": len(history_dict["accuracy"]),
        "final_train_accuracy": round(history_dict["accuracy"][-1] * 100.0, 2),
        "final_val_accuracy": round(history_dict["val_accuracy"][-1] * 100.0, 2),
        "final_train_loss": round(history_dict["loss"][-1], 4),
        "final_val_loss": round(history_dict["val_loss"][-1], 4),
        "test_accuracy": round(float(test_acc) * 100.0, 2),
        "test_loss": round(float(test_loss), 4),
        "history": history_dict,
        "confusion_matrix": cm.tolist(),
        "per_class_f1": {
            cls: round(float(report[cls]["f1-score"]) * 100.0, 2)
            for cls in class_names
        },
    }
    CNN_METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved CNN model -> {CNN_MODEL_PATH}")
    print(f"Saved class names -> {CLASS_NAMES_PATH}")
    print(f"Saved metrics & charts -> {MODELS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train FruitVision CNN classifier.")
    parser.add_argument("--epochs", type=int, default=CNN_EPOCHS)
    parser.add_argument("--all-classes", action="store_true")
    args = parser.parse_args()
    train(epochs=args.epochs, use_all_classes=args.all_classes)
