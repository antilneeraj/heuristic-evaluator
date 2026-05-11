import uuid
from PIL import Image
import easyocr
import numpy as np
from loguru import logger

from app.models.schemas import TextElement, BoundingBox

# Singleton reader — EasyOCR initialization is expensive
_reader: easyocr.Reader | None = None

HEADING_FONT_SIZE_THRESHOLD_PX = 24  # bbox height above this = likely heading


def get_reader() -> easyocr.Reader:
    global _reader
    if _reader is None:
        logger.info("Initializing EasyOCR reader (first run may take a moment)...")
        _reader = easyocr.Reader(["en"], gpu=False)
        logger.info("EasyOCR reader ready.")
    return _reader


def extract_text(image: Image.Image) -> list[TextElement]:
    """
    Run EasyOCR on the full image.
    Returns a list of TextElement objects with text content, bbox, and heading classification.
    """
    reader = get_reader()
    img_w, img_h = image.size
    img_array = np.array(image)

    raw_results = reader.readtext(img_array, detail=1, paragraph=False)

    text_elements: list[TextElement] = []

    for (bbox_points, text, _confidence) in raw_results:
        text = text.strip()
        if not text:
            continue

        # EasyOCR returns 4 corner points [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
        xs = [pt[0] for pt in bbox_points]
        ys = [pt[1] for pt in bbox_points]
        x1, y1 = int(min(xs)), int(min(ys))
        x2, y2 = int(max(xs)), int(max(ys))

        w_px = max(1, x2 - x1)
        h_px = max(1, y2 - y1)

        # Heuristic: estimate font size from bounding box height
        estimated_font_size_px = float(h_px)
        is_heading = estimated_font_size_px >= HEADING_FONT_SIZE_THRESHOLD_PX

        text_elements.append(
            TextElement(
                element_id=str(uuid.uuid4())[:8],
                text=text,
                bbox=BoundingBox(
                    x=x1 / img_w,
                    y=y1 / img_h,
                    width=w_px / img_w,
                    height=h_px / img_h,
                    x_px=x1,
                    y_px=y1,
                    width_px=w_px,
                    height_px=h_px,
                ),
                estimated_font_size_px=estimated_font_size_px,
                is_heading=is_heading,
            )
        )

    logger.info(f"Extracted {len(text_elements)} text elements via OCR")
    return text_elements
