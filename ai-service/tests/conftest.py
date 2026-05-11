import pytest
from PIL import Image
import io
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def sample_image_bytes():
    """Create a simple 800x600 test image with some colored regions."""
    img = Image.new("RGB", (800, 600), color=(255, 255, 255))
    # Draw a dark rectangle (simulates a button with poor contrast on white bg)
    from PIL import ImageDraw

    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 100, 300, 150], fill=(200, 200, 200))  # light gray — poor contrast
    draw.rectangle([400, 200, 600, 250], fill=(26, 86, 219))  # good contrast blue button
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
