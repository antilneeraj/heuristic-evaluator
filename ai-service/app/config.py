from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    gemini_api_key: str
    yolo_model_path: str = "models/yolov8_ui.pt"
    yolo_confidence_threshold: float = 0.35
    yolo_pretrained_fallback: str = "yolov8n.pt"
    host: str = "0.0.0.0"
    port: int = 8001
    log_level: str = "INFO"
    max_image_size_mb: int = 10
    max_image_dimension: int = 3840

    class Config:
        env_file = ".env"


settings = Settings()
