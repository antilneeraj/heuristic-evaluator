"""
Dataset preparation script.
Converts a downloaded Roboflow/RICO dataset to the format expected by dataset.yaml.
Assumes the downloaded dataset is already in YOLO format (images + .txt labels).
"""
import shutil
import random
from pathlib import Path
from loguru import logger

SOURCE_DIR = Path("data/rico_raw")
OUTPUT_DIR = Path("data/ui_dataset")
SPLIT_RATIOS = {"train": 0.8, "val": 0.15, "test": 0.05}


def prepare_dataset(source_dir: Path = SOURCE_DIR, output_dir: Path = OUTPUT_DIR):
    """
    Split a flat directory of image+label pairs into train/val/test splits.
    Expects source_dir to contain:
      - images/*.jpg or *.png
      - labels/*.txt (YOLO format)
    """
    images = list((source_dir / "images").glob("*.jpg")) + list((source_dir / "images").glob("*.png"))
    if not images:
        logger.error(f"No images found in {source_dir / 'images'}. Download the dataset first.")
        return

    random.shuffle(images)
    n = len(images)
    splits = {
        "train": images[: int(n * SPLIT_RATIOS["train"])],
        "val": images[int(n * SPLIT_RATIOS["train"]) : int(n * (SPLIT_RATIOS["train"] + SPLIT_RATIOS["val"]))],
        "test": images[int(n * (SPLIT_RATIOS["train"] + SPLIT_RATIOS["val"])) :],
    }

    for split, split_images in splits.items():
        img_out = output_dir / "images" / split
        lbl_out = output_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path in split_images:
            lbl_path = source_dir / "labels" / (img_path.stem + ".txt")
            shutil.copy(img_path, img_out / img_path.name)
            if lbl_path.exists():
                shutil.copy(lbl_path, lbl_out / (img_path.stem + ".txt"))

        logger.info(f"{split}: {len(split_images)} images")

    logger.info(f"Dataset prepared at {output_dir}")


if __name__ == "__main__":
    prepare_dataset()
