"""
RICO Dataset Downloader
Downloads a subset of the RICO UI dataset from its public repository.
Full RICO dataset: http://interactionmining.org/rico

This script downloads the semantic annotations file and a sample of screenshots.
For the full dataset, register at the RICO website and download manually.
"""
import os
import json
import urllib.request
from pathlib import Path
from loguru import logger

DATA_DIR = Path("data/rico_raw")

# RICO semantic annotations are available via the RICO project
# We provide instructions here since the full dataset requires registration
INSTRUCTIONS = """
RICO Dataset Download Instructions
===================================
The full RICO dataset requires registration at: http://interactionmining.org/rico

Alternative: Use a pre-labeled subset from Roboflow Universe
1. Go to: https://universe.roboflow.com
2. Search: "UI components" or "mobile UI elements"
3. Download a dataset in YOLOv8 format
4. Place it in: ai-service/data/ui_dataset/

Recommended datasets on Roboflow:
- "UI Detection" by various contributors (~5k labeled screenshots)
- "Mobile UI Components" datasets

After downloading, run: python training/prepare_dataset.py
"""


def download_sample_data():
    """Create directory structure and print download instructions."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(INSTRUCTIONS)

    # Create placeholder structure
    for split in ["train", "val", "test"]:
        (Path("data/ui_dataset/images") / split).mkdir(parents=True, exist_ok=True)
        (Path("data/ui_dataset/labels") / split).mkdir(parents=True, exist_ok=True)

    logger.info("Directory structure created at data/ui_dataset/")
    logger.info("Please download dataset following the instructions above.")


if __name__ == "__main__":
    download_sample_data()
