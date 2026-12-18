import io
from pathlib import Path
import sys
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402
from app.models.loader import model_registry  # noqa: E402

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "healthy"
    assert "ready_for_inference" in body


def test_models_status_endpoint():
    res = client.get("/api/models/status")
    assert res.status_code == 200
    body = res.json()
    assert "unet" in body and "classifier" in body


def test_dataset_statistics_endpoint():
    res = client.get("/api/dataset/statistics")
    assert res.status_code == 200
    body = res.json()
    assert body["isic_task1_official_count"] == 2594
    assert body["isic_task3_official_count"] == 10015
    assert len(body["published_ham10000_distribution"]) == 7


def test_metrics_empty_state_when_missing():
    res = client.get("/api/metrics")
    assert res.status_code == 200
    body = res.json()
    assert "available" in body


def test_reject_empty_upload():
    res = client.post("/api/analyze", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert res.status_code == 400


def test_reject_corrupted_image():
    res = client.post("/api/analyze", files={"file": ("bad.jpg", b"not-a-real-image", "image/jpeg")})
    assert res.status_code == 400


def test_reject_unsupported_format():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(120, 80, 90)).save(buf, format="BMP")
    res = client.post("/api/analyze", files={"file": ("sample.bmp", buf.getvalue(), "image/bmp")})
    assert res.status_code == 415


def test_reject_too_small_dimensions():
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(120, 80, 90)).save(buf, format="PNG")
    res = client.post("/api/analyze", files={"file": ("tiny.png", buf.getvalue(), "image/png")})
    assert res.status_code == 400


def test_missing_checkpoints_returns_503():
    if model_registry.get_unet() is None or model_registry.get_classifier() is None:
        buf = io.BytesIO()
        Image.new("RGB", (256, 256), color=(180, 120, 110)).save(buf, format="PNG")
        res = client.post("/api/analyze", files={"file": ("valid.png", buf.getvalue(), "image/png")})
        assert res.status_code == 503
        assert "Model not available" in res.json()["detail"]
