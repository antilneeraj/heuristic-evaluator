import numpy as np
from PIL import Image
from loguru import logger

from app.models.schemas import ContrastResult, TextElement
from app.utils.image_utils import sample_dominant_color

# WCAG thresholds
WCAG_NORMAL_TEXT_RATIO = 4.5
WCAG_LARGE_TEXT_RATIO = 3.0
WCAG_UI_COMPONENT_RATIO = 3.0

# Font size at which text is considered "large" (WCAG defines 18pt normal or 14pt bold)
LARGE_TEXT_THRESHOLD_PX = 24  # ~18pt at 96dpi


def linearize_channel(c: float) -> float:
    """Convert sRGB channel (0-1) to linear light value."""
    if c <= 0.03928:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def relative_luminance(r: int, g: int, b: int) -> float:
    """Calculate WCAG relative luminance from RGB (0-255)."""
    r_lin = linearize_channel(r / 255.0)
    g_lin = linearize_channel(g / 255.0)
    b_lin = linearize_channel(b / 255.0)
    return 0.2126 * r_lin + 0.7152 * g_lin + 0.0722 * b_lin


def contrast_ratio(fg: tuple[int, int, int], bg: tuple[int, int, int]) -> float:
    """Calculate WCAG contrast ratio between foreground and background colors."""
    l1 = relative_luminance(*fg)
    l2 = relative_luminance(*bg)
    lighter = max(l1, l2)
    darker = min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{r:02X}{g:02X}{b:02X}"


def sample_text_and_background_colors(
    image: Image.Image, text_elem: TextElement
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """
    Sample foreground (text) and background colors for a text element.

    Strategy:
    - Foreground: sample the center area of the text bounding box (where text pixels are dense)
    - Background: sample a 5px padding region around the bounding box (outside the text)
    """
    b = text_elem.bbox
    x1, y1 = b.x_px, b.y_px
    x2, y2 = x1 + b.width_px, y1 + b.height_px

    # Background: 5px border outside the text bbox
    padding = 5
    bg_color = sample_dominant_color(
        image,
        (
            max(0, x1 - padding),
            max(0, y1 - padding),
            min(image.width, x2 + padding),
            min(image.height, y2 + padding),
        ),
    )

    # Foreground: center third of the text bbox
    fg_x1 = x1 + b.width_px // 3
    fg_y1 = y1 + b.height_px // 3
    fg_x2 = x2 - b.width_px // 3
    fg_y2 = y2 - b.height_px // 3
    fg_color = sample_dominant_color(image, (fg_x1, fg_y1, fg_x2, fg_y2))

    return fg_color, bg_color


def evaluate_contrast(image: Image.Image, text_elements: list[TextElement]) -> list[ContrastResult]:
    """
    For each text element, compute the WCAG contrast ratio and determine pass/fail.
    """
    results: list[ContrastResult] = []

    for elem in text_elements:
        if not elem.text.strip():
            continue

        fg, bg = sample_text_and_background_colors(image, elem)
        ratio = contrast_ratio(fg, bg)

        is_large_text = elem.estimated_font_size_px >= LARGE_TEXT_THRESHOLD_PX
        required = WCAG_LARGE_TEXT_RATIO if is_large_text else WCAG_NORMAL_TEXT_RATIO
        passes = ratio >= required
        wcag_level = "AA (Large Text)" if is_large_text else "AA (Normal Text)"

        results.append(
            ContrastResult(
                element_id=elem.element_id,
                text=elem.text[:80],  # truncate long text
                foreground_hex=rgb_to_hex(*fg),
                background_hex=rgb_to_hex(*bg),
                contrast_ratio=round(ratio, 2),
                required_ratio=required,
                passes_wcag=passes,
                wcag_level=wcag_level,
            )
        )

        if not passes:
            logger.warning(
                f"Contrast FAIL: '{elem.text[:30]}' — {ratio:.2f}:1 (required {required}:1)"
            )

    return results
