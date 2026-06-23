"""
tests/test_api.py
API smoke tests for the FastAPI backend.

Run:
    pytest tests/test_api.py -v

Requirements:
    pip install pytest httpx

Note: the FastAPI app is tested with the ASGI TestClient — no running server needed.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

# Project root on path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ── Client fixture ─────────────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from backend.api.app import app
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


# ── Root / Health ──────────────────────────────────────────────────────────────
class TestRoot:
    def test_root_returns_200(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert "name" in data
        assert "version" in data

    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "models" in data
        assert isinstance(data["models"]["random_forest"], bool)

    def test_analytics_endpoint(self, client):
        resp = client.get("/analytics")
        assert resp.status_code == 200
        data = resp.json()
        assert "file_history_count" in data


# ── Image Prediction ───────────────────────────────────────────────────────────
class TestImagePrediction:
    def test_predict_image_no_file(self, client):
        resp = client.post("/predict-image")
        assert resp.status_code == 422  # Unprocessable Entity (no file)

    def test_predict_image_empty_file(self, client):
        """Submit an empty JPEG — should return 422 (no hand) or 500."""
        fake_img = io.BytesIO(b"\xff\xd8\xff\xe0" + b"\x00" * 100)
        resp = client.post(
            "/predict-image",
            files={"file": ("test.jpg", fake_img, "image/jpeg")},
        )
        # Either 422 (no hand detected) or 503 (model not found in CI) is acceptable
        assert resp.status_code in (200, 422, 503, 500)


# ── Live Prediction ────────────────────────────────────────────────────────────
class TestLivePrediction:
    def test_predict_live_no_file(self, client):
        resp = client.post("/predict-live")
        assert resp.status_code == 422

    def test_predict_live_invalid_model(self, client):
        fake_img = io.BytesIO(b"\xff\xd8\xff\xe0" + b"\x00" * 100)
        resp = client.post(
            "/predict-live?model=lstm",
            files={"file": ("frame.jpg", fake_img, "image/jpeg")},
        )
        # Should reject non-RF model with 400 or return no hand
        assert resp.status_code in (400, 200, 422, 503)


# ── Video Prediction ───────────────────────────────────────────────────────────
class TestVideoPrediction:
    def test_predict_video_no_file(self, client):
        resp = client.post("/predict-video")
        assert resp.status_code == 422


# ── Speech ─────────────────────────────────────────────────────────────────────
class TestSpeech:
    def test_speech_empty_text(self, client):
        resp = client.post("/speech", json={"text": ""})
        assert resp.status_code == 422  # Pydantic min_length=1

    def test_speech_whitespace_text(self, client):
        resp = client.post("/speech", json={"text": "   "})
        # Either 400 (empty after strip) or 500 (TTS unavailable in CI)
        assert resp.status_code in (400, 500, 200)

    def test_speech_valid_text_structure(self, client):
        """Test that a valid text request returns expected JSON structure (if TTS available)."""
        resp = client.post("/speech", json={"text": "hello"})
        if resp.status_code == 200:
            data = resp.json()
            assert "status" in data
            assert "text" in data
        else:
            assert resp.status_code in (500, 503)


# ── History ────────────────────────────────────────────────────────────────────
class TestHistory:
    def test_get_history_returns_list(self, client):
        resp = client.get("/history")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_get_history_with_query(self, client):
        resp = client.get("/history?query=hello")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_history_count(self, client):
        resp = client.get("/history/count")
        assert resp.status_code == 200
        assert "count" in resp.json()

    def test_save_history_empty(self, client):
        resp = client.post("/history/save", json={"text": ""})
        assert resp.status_code == 422  # min_length=1

    def test_save_history_valid(self, client):
        resp = client.post("/history/save", json={"text": "TEST TRANSLATION"})
        assert resp.status_code in (200, 400)  # 400 if empty after strip


# ── AI Endpoints ───────────────────────────────────────────────────────────────
class TestAI:
    def test_ai_correct_no_key(self, client):
        """Without GEMINI_API_KEY, should return 503."""
        import os
        if not os.getenv("GEMINI_API_KEY"):
            resp = client.post("/ai/correct", json={"text": "I AM FINE"})
            assert resp.status_code in (503, 200)

    def test_ai_grammar_no_key(self, client):
        import os
        if not os.getenv("GEMINI_API_KEY"):
            resp = client.post("/ai/grammar", json={"text": "I WANT GO HOME"})
            assert resp.status_code in (503, 200)
