from tests.conftest import *  # noqa


def test_health_endpoint(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "service" in data


def test_evaluate_invalid_file_type(client):
    response = client.post(
        "/api/v1/evaluate",
        files={"file": ("test.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400


def test_evaluate_returns_job_id(client, sample_image_bytes):
    response = client.post(
        "/api/v1/evaluate",
        files={"file": ("test.png", sample_image_bytes, "image/png")},
    )
    assert response.status_code == 202
    data = response.json()
    assert "job_id" in data
    assert data["status"] == "pending"


def test_get_nonexistent_job(client):
    response = client.get("/api/v1/evaluate/nonexistent-job-id")
    assert response.status_code == 404
