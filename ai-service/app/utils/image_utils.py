import io
import base64
from pathlib import Path
from PIL import Image
import numpy as np
from loguru import logger


def load_image_from_bytes(image_bytes: bytes) -> Image.Image:
    """Load a PIL Image from raw bytes."""
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def image_to_numpy(image: Image.Image) -> np.ndarray:
    """Convert PIL Image to numpy array (RGB)."""
    return np.array(image)


def image_to_base64(image: Image.Image, format: str = "PNG") -> str:
    """Encode a PIL Image as a base64 string."""
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def crop_region(image: Image.Image, bbox_px: dict) -> Image.Image:
    """Crop a region from image given pixel bounding box dict with x_px, y_px, width_px, height_px."""
    x, y, w, h = bbox_px["x_px"], bbox_px["y_px"], bbox_px["width_px"], bbox_px["height_px"]
    x = max(0, x)
    y = max(0, y)
    x2 = min(image.width, x + w)
    y2 = min(image.height, y + h)
    return image.crop((x, y, x2, y2))


def sample_dominant_color(image: Image.Image, region: tuple) -> tuple[int, int, int]:
    """
    Sample the dominant color from a region of the image.
    region: (x1, y1, x2, y2) in pixels.
    Returns (R, G, B) tuple.
    """
    x1, y1, x2, y2 = [max(0, int(v)) for v in region]
    x2 = min(image.width, x2)
    y2 = min(image.height, y2)
    if x2 <= x1 or y2 <= y1:
        return (128, 128, 128)
    crop = image.crop((x1, y1, x2, y2))
    arr = np.array(crop).reshape(-1, 3)
    dominant = np.median(arr, axis=0).astype(int)
    return tuple(dominant)


def resize_if_needed(image: Image.Image, max_dimension: int = 3840) -> Image.Image:
    """Downscale image if either dimension exceeds max_dimension, preserving aspect ratio."""
    w, h = image.size
    if w <= max_dimension and h <= max_dimension:
        return image
    scale = max_dimension / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    logger.info(f"Resizing image from {w}x{h} to {new_w}x{new_h}")
    return image.resize((new_w, new_h), Image.LANCZOS)
