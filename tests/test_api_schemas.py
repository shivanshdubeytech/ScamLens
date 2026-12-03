from fastapi.testclient import TestClient
import pytest
from pydantic import ValidationError

from api.main import APP_VERSION, app
from api.schemas import MAX_MESSAGE_LENGTH, PredictRequest, PredictResponse, SuspiciousWord


def test_predict_request_validation_rejects_empty_whitespace_and_oversized():
    """Verify Pydantic PredictRequest enforces 1..1000 non-whitespace bounds."""
    with pytest.raises(ValidationError):
        PredictRequest(text="")

    with pytest.raises(ValidationError):
        PredictRequest(text="    \n\t  ")

    with pytest.raises(ValidationError):
        PredictRequest(text="a" * (MAX_MESSAGE_LENGTH + 1))

    valid = PredictRequest(text="  Update KYC now")
    # Preserve exact user characters so offsets remain accurate
    assert valid.text == "  Update KYC now"


def test_predict_response_schema_serialization():
    """Verify PredictResponse accepts valid predictions and rejects invalid labels."""
    resp = PredictResponse(
        label="Scam",
        is_scam=True,
        confidence=0.92,
        suspicious_words=[SuspiciousWord(word="KYC", weight=0.85, start=7, end=10)],
        processing_time_ms=3.4,
    )
    assert resp.label == "Scam"
    assert len(resp.suspicious_words) == 1

    with pytest.raises(ValidationError):
        PredictResponse(
            label="Unknown",
            is_scam=False,
            confidence=0.5,
            suspicious_words=[],
            processing_time_ms=1.0,
        )


def test_health_endpoint_and_openapi_docs():
    """Verify GET /api/health, OpenAPI spec paths, and /docs Swagger UI availability."""
    with TestClient(app) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        data = health_resp.json()
        assert data["status"] == "healthy"
        assert data["version"] == APP_VERSION
        assert isinstance(data["model_loaded"], bool)

        openapi_resp = client.get("/openapi.json")
        assert openapi_resp.status_code == 200
        spec = openapi_resp.json()
        assert spec["openapi"].startswith("3.1")
        assert "/api/health" in spec["paths"]
        assert "/api/predict" in spec["paths"]

        docs_resp = client.get("/docs")
        assert docs_resp.status_code == 200


def test_predict_endpoint_validation_status_codes():
    """Verify POST /api/predict validates payloads via Pydantic and returns 422 on invalid input."""
    with TestClient(app) as client:
        valid_resp = client.post("/api/predict", json={"text": "Update KYC immediately"})
        assert valid_resp.status_code == 200
        body = valid_resp.json()
        assert set(body.keys()) == {
            "label",
            "is_scam",
            "confidence",
            "suspicious_words",
            "processing_time_ms",
        }

        empty_resp = client.post("/api/predict", json={"text": "   "})
        assert empty_resp.status_code == 422

        too_long_resp = client.post("/api/predict", json={"text": "x" * (MAX_MESSAGE_LENGTH + 1)})
        assert too_long_resp.status_code == 422
