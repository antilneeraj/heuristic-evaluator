import uuid
from pathlib import Path
import numpy as np
from PIL import Image
from loguru import logger
from ultralytics import YOLO

from app.config import settings
from app.models.schemas import DetectedElement, BoundingBox

UI_CLASSES = [
    "button",
    "input",
    "navbar",
    "text-block",
    "image",
    "icon",
    "modal",
    "card",
    "checkbox",
    "radio",
    "dropdown",
    "link",
]

# Minimum recommended touch target size in pixels (WCAG 2.5.8 / Apple HIG)
MIN_INTERACTIVE_SIZE_PX = 44

INTERACTIVE_LABELS = {"button", "input", "checkbox", "radio", "dropdown", "link"}


class DetectorService:
    def __init__(self):
        self.model: YOLO | None = None
        self._load_model()

    def _load_model(self):
        model_path = Path(settings.yolo_model_path)
        if model_path.exists():
            logger.info(f"Loading fine-tuned YOLO model from {model_path}")
            self.model = YOLO(str(model_path))
        else:
            logger.warning(
                f"Fine-tuned model not found at {model_path}. "
                f"Falling back to pretrained: {settings.yolo_pretrained_fallback}"
            )
            self.model = YOLO(settings.yolo_pretrained_fallback)

    def detect(self, image: Image.Image) -> list[DetectedElement]:
        """
        Run YOLOv8 inference on the image.
        Returns a list of DetectedElement objects.
        """
        img_w, img_h = image.size
        results = self.model.predict(
            source=np.array(image),
            conf=settings.yolo_confidence_threshold,
            verbose=False,
        )

        elements: list[DetectedElement] = []

        if not results or len(results) == 0:
            return elements

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                # xyxy format in pixels
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])

                # Resolve label
                if self.model.names and class_id in self.model.names:
                    label = self.model.names[class_id]
                elif class_id < len(UI_CLASSES):
                    label = UI_CLASSES[class_id]
                else:
                    label = f"class_{class_id}"

                w_px = int(x2 - x1)
                h_px = int(y2 - y1)

                bbox = BoundingBox(
                    x=x1 / img_w,
                    y=y1 / img_h,
                    width=w_px / img_w,
                    height=h_px / img_h,
                    x_px=int(x1),
                    y_px=int(y1),
                    width_px=w_px,
                    height_px=h_px,
                )

                elements.append(
                    DetectedElement(
                        element_id=str(uuid.uuid4())[:8],
                        label=label,
                        confidence=confidence,
                        bbox=bbox,
                    )
                )

        logger.info(f"Detected {len(elements)} UI elements")
        return elements
