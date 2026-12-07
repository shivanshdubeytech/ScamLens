"""Verification tests for ScamLens v2 preprocessing, explanations, frozen splits, and API robustness."""

from fastapi.testclient import TestClient

from api.main import app
from src.features.preprocess import preprocess_text
from src.models.baseline import load_active_model
from src.models.explain import explain_message, predict_and_explain
from src.models.train_v2 import verify_frozen_hashes


def test_frozen_hashes_unchanged():
    """Verify frozen test.csv and golden.csv SHA-256 hashes match data/FROZEN.md."""
    verify_frozen_hashes()


def test_shared_preprocessing_normalizations():
    """Verify edge punctuation, URLs, leetspeak, spaced acronyms, numbers, and Hinglish variants."""
    text = 'Update K Y C at "http://bit.ly/xyz" or upd@te karen 1234 Rs 500 9876543210!'
    cleaned = preprocess_text(text)
    assert "kyc" in cleaned
    assert "<url>" in cleaned
    assert "update" in cleaned
    assert "karein" in cleaned
    assert "<num>" in cleaned
    assert "<amount>" in cleaned
    assert "<phone>" in cleaned

    hi = "आपका बिजली बिल बकाया है। तुरंत कॉल करें 9800000105"
    hi_clean = preprocess_text(hi)
    assert "आपका" in hi_clean
    assert "बिजली" in hi_clean
    assert "<phone>" in hi_clean


def test_explanations_exclude_neutral_hinglish_and_english_fillers():
    """Ensure 'customer', 'aapka', 'baje', and 'hain' do not appear as top scam words."""
    pipe = load_active_model()
    msg = "Dear customer aapka bijli connection aaj raat 9 baje cut kar diya jayega hain turant call 9800000103 http://bit.ly/verify-kyc-in"
    words = explain_message(msg, pipeline=pipe, top_k=5)
    lowered = [w["word"].lower() for w in words]
    for banned in ("customer", "aapka", "baje", "hain"):
        assert banned not in lowered, f"Neutral word {banned!r} surfaced in {lowered}"
    # Allow 10-digit <phone> triggers, but reject pure standalone numeric tokens (e.g. '9') and 1-letter tokens
    assert all(not (w["word"].isdigit() and len(w["word"]) < 10) and len(w["word"]) > 1 for w in words)


def test_safe_message_suppresses_low_weight_highlights():
    """Ensure safe messages do not emit spurious low-weight highlights."""
    pipe = load_active_model()
    res = predict_and_explain("Bhai aaj shaam 6 baje chai peene milte hain, free ho toh batana.", pipeline=pipe)
    assert res["label"] == "Safe"
    assert res["is_scam"] is False
    assert res["suspicious_words"] == []


def test_api_robustness_and_unchanged_response_schema():
    """Verify API handles empty, oversized, emoji-only, URL-only, Devanagari, and deterministic repeated calls."""
    with TestClient(app) as client:
        # Empty & whitespace -> 422
        assert client.post("/api/predict", json={"text": ""}).status_code == 422
        assert client.post("/api/predict", json={"text": "   "}).status_code == 422

        # 1,000+ chars -> 422
        assert client.post("/api/predict", json={"text": "a" * 1001}).status_code == 422

        # Emoji-only -> 200 with intact schema
        r_emoji = client.post("/api/predict", json={"text": "🚨💰🎉"})
        assert r_emoji.status_code == 200
        d_emoji = r_emoji.json()
        assert set(d_emoji.keys()) == {"label", "is_scam", "confidence", "suspicious_words", "processing_time_ms"}

        # URL-only -> 200
        r_url = client.post("/api/predict", json={"text": "http://bit.ly/verify-kyc-in"})
        assert r_url.status_code == 200
        assert d_emoji["label"] in ("Scam", "Safe")

        # Devanagari scam -> 200 & Scam
        r_hi = client.post("/api/predict", json={"text": "आपका बिजली कनेक्शन आज रात 9 बजे काट दिया जाएगा। तुरंत कॉल करें 9800000105"})
        assert r_hi.status_code == 200
        assert r_hi.json()["is_scam"] is True

        # Identical payload across repeated calls (matching Any / SMS / WhatsApp tabs)
        sample = "Dear customer your SBI YONO account will be blocked today. Update KYC at http://bit.ly/sbi-pan-update"
        r1 = client.post("/api/predict", json={"text": sample}).json()
        r2 = client.post("/api/predict", json={"text": sample}).json()
        r3 = client.post("/api/predict", json={"text": sample}).json()
        assert r1["label"] == r2["label"] == r3["label"] == "Scam"
        assert r1["confidence"] == r2["confidence"] == r3["confidence"]
        assert r1["suspicious_words"] == r2["suspicious_words"] == r3["suspicious_words"]
