"""
YOLOv8 fine-tuning script for UI component detection.

Usage:
  cd ai-service
  python training/train.py

Prerequisites:
  1. Download and prepare dataset: python training/download_rico.py
                                   python training/prepare_dataset.py
  2. Install requirements: pip install -r requirements.txt

Output: Best weights saved to models/yolov8_ui.pt
"""
from pathlib import Path
from ultralytics import YOLO
from loguru import logger

DATASET_CONFIG = Path("training/dataset.yaml")
OUTPUT_MODEL_PATH = Path("models/yolov8_ui.pt")
BASE_MODEL = "yolov8n.pt"  # nano: fastest training; swap to yolov8s.pt for better accuracy

TRAINING_CONFIG = {
    "epochs": 50,
    "imgsz": 640,
    "batch": 16,
    "patience": 10,  # Early stopping
    "optimizer": "AdamW",
    "lr0": 0.001,
    "lrf": 0.01,
    "weight_decay": 0.0005,
    "augment": True,
    "mosaic": 1.0,
    "project": "runs/train",
    "name": "yolov8_ui",
    "save_period": 10,  # Save checkpoint every 10 epochs
    "verbose": True,
}


def train():
    if not DATASET_CONFIG.exists():
        logger.error(f"Dataset config not found: {DATASET_CONFIG}")
        logger.error("Run: python training/download_rico.py && python training/prepare_dataset.py")
        return

    logger.info(f"Starting fine-tuning from {BASE_MODEL}")
    model = YOLO(BASE_MODEL)

    results = model.train(data=str(DATASET_CONFIG), **TRAINING_CONFIG)

    # Copy best weights to models/
    best_weights = Path("runs/train/yolov8_ui/weights/best.pt")
    if best_weights.exists():
        OUTPUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        import shutil

        shutil.copy(best_weights, OUTPUT_MODEL_PATH)
        logger.info(f"Best weights saved to {OUTPUT_MODEL_PATH}")
    else:
        logger.error("Training completed but best weights not found.")

    logger.info(f"Training results: {results}")


if __name__ == "__main__":
    train()
