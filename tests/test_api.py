import io
import logging
import time
from fastapi.testclient import TestClient

from api.main import app
from api.schemas import MAX_MESSAGE_LENGTH


def test_root_serves_frontend_index_html():
    """Verify GET / serves the standalone index.html UI cleanly."""
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")
        assert "ScamLens" in resp.text


def test_api_lifespan_health_check_reports_model_loaded():
    """Verify /api/health reports healthy and model_loaded=True inside lifespan context."""
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["model_loaded"] is True


def test_predict_english_and_hinglish_scams():
    """Verify /api/predict detects both English and Hinglish scams with valid word offsets."""
    cases = [
        (
            "Dear customer your SBI account is blocked. Update KYC immediately at http://bit.ly/sbi-pan",
            "http://bit.ly/sbi-pan",
        ),
        (
            "Priye grahak aapka bijli connection aaj raat 9:30 baje cut kar diya jayega. Turant call karein 9876543210.",
            "9876543210",
        ),
    ]

    with TestClient(app) as client:
        for text, expected_highlight in cases:
            resp = client.post("/api/predict", json={"text": text})
            assert resp.status_code == 200
            data = resp.json()

            assert data["label"] == "Scam"
            assert data["is_scam"] is True
            assert 0.50 <= data["confidence"] <= 1.0
            assert data["processing_time_ms"] >= 0.0

            words = [item["word"] for item in data["suspicious_words"]]
            assert expected_highlight in words
            for item in data["suspicious_words"]:
                assert text[item["start"]:item["end"]] == item["word"]


def test_predict_genuine_safe_alerts():
    """Verify genuine OTP and delivery alerts return Safe classification."""
    safe_cases = [
        "184920 is your OTP for transaction of Rs 1,450.00 on your HDFC Bank Card. Do NOT share OTP with anyone.",
        "Your Amazon package with order 402-1928374 containing Wireless Mouse is out for delivery today.",
    ]

    with TestClient(app) as client:
        for text in safe_cases:
            resp = client.post("/api/predict", json={"text": text})
            assert resp.status_code == 200
            data = resp.json()
            assert data["label"] == "Safe"
            assert data["is_scam"] is False
            assert 0.0 <= data["confidence"] < 0.50


def test_predict_boundary_lengths_and_validation_errors():
    """Verify FR1/FR5 boundary rules: 1 and 1000 chars succeed; 0, whitespace, and 1001 fail with 422."""
    with TestClient(app) as client:
        # Minimum valid length (1 non-whitespace char)
        resp_min = client.post("/api/predict", json={"text": "x"})
        assert resp_min.status_code == 200

        # Exact max length (1000 chars)
        resp_max = client.post("/api/predict", json={"text": "a" * MAX_MESSAGE_LENGTH})
        assert resp_max.status_code == 200

        # Invalid cases
        for bad_payload in [
            {},
            {"text": ""},
            {"text": "    \n\t  "},
            {"text": "a" * (MAX_MESSAGE_LENGTH + 1)},
        ]:
            resp = client.post("/api/predict", json=bad_payload)
            assert resp.status_code == 422
            assert "detail" in resp.json()


def test_zero_logging_privacy_guarantee():
    """Verify NFR2: sensitive user message text never appears in API logs or 422 error echoes."""
    api_logger = logging.getLogger("scamlens.api")
    log_buffer = io.StringIO()
    temp_handler = logging.StreamHandler(log_buffer)
    api_logger.addHandler(temp_handler)

    secret_phrase = "CONFIDENTIAL_SECRET_OTP_994411"
    oversized_secret = f"{secret_phrase} " + ("z" * MAX_MESSAGE_LENGTH)

    try:
        with TestClient(app) as client:
            r_ok = client.post("/api/predict", json={"text": f"Your OTP is {secret_phrase}"})
            assert r_ok.status_code == 200

            r_err = client.post("/api/predict", json={"text": oversized_secret})
            assert r_err.status_code == 422
            assert secret_phrase not in r_err.text
    finally:
        api_logger.removeHandler(temp_handler)

    logged_output = log_buffer.getvalue()
    assert "POST /api/predict -> 200" in logged_output
    assert "POST /api/predict -> 422" in logged_output
    assert secret_phrase not in logged_output


def test_degraded_mode_returns_503_when_model_missing():
    """Verify API fails gracefully with HTTP 503 if cached model is unavailable."""
    with TestClient(app) as client:
        original_model = app.state.model
        app.state.model = None
        try:
            health_resp = client.get("/api/health")
            assert health_resp.status_code == 200
            assert health_resp.json()["status"] == "degraded"
            assert health_resp.json()["model_loaded"] is False

            pred_resp = client.post("/api/predict", json={"text": "Update KYC now"})
            assert pred_resp.status_code == 503
        finally:
            app.state.model = original_model


def test_api_prediction_latency_under_1000ms():
    """Verify NFR1: end-to-end HTTP /api/predict latency stays well under 1000ms."""
    sample = "Dear customer your SBI account is blocked. Update KYC immediately at http://bit.ly/sbi-pan"

    with TestClient(app) as client:
        # Warmup request
        warmup = client.post("/api/predict", json={"text": sample})
        assert warmup.status_code == 200

        latencies_ms = []
        for _ in range(10):
            t0 = time.perf_counter()
            resp = client.post("/api/predict", json={"text": sample})
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert resp.status_code == 200
            latencies_ms.append(elapsed_ms)

        max_latency_ms = max(latencies_ms)
        avg_latency_ms = sum(latencies_ms) / len(latencies_ms)
        assert max_latency_ms < 1000.0, f"Exceeded NFR1 (<1000ms): max={max_latency_ms:.2f}ms"
        assert avg_latency_ms < 200.0, f"Average HTTP latency unexpectedly high: {avg_latency_ms:.2f}ms"
