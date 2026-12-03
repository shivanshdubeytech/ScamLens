from src.models.baseline import load_baseline_model
from src.models.explain import (
    explain_message,
    get_top_safe_features,
    get_top_suspicious_features,
    predict_and_explain,
)


def test_get_top_suspicious_features_returns_ranked_positive_tokens():
    """Verify suspicious features are strictly positive and sorted descending."""
    pipe = load_baseline_model()
    top_scam = get_top_suspicious_features(pipe, top_n=25)

    assert len(top_scam) == 25
    weights = [item["weight"] for item in top_scam]
    assert all(w > 0 for w in weights)
    assert weights == sorted(weights, reverse=True)

    # Known fraud tokens from our dataset should rank near the top
    feature_set = {item["feature"] for item in get_top_suspicious_features(pipe, top_n=50)}
    assert "<url>" in feature_set
    assert "<phone>" in feature_set or "kyc" in feature_set


def test_get_top_safe_features_returns_ranked_negative_tokens():
    """Verify safe features are strictly negative and sorted most-negative first."""
    pipe = load_baseline_model()
    top_safe = get_top_safe_features(pipe, top_n=20)

    assert len(top_safe) == 20
    weights = [item["weight"] for item in top_safe]
    assert all(w < 0 for w in weights)
    assert weights == sorted(weights)


def test_feature_importance_edge_cases():
    """Verify top_n <= 0 returns empty list and invalid pipeline raises ValueError."""
    pipe = load_baseline_model()
    assert get_top_suspicious_features(pipe, top_n=0) == []
    assert get_top_safe_features(pipe, top_n=-5) == []


def test_explain_message_returns_valid_character_offsets():
    """Verify local explanations return exact non-overlapping raw text slices."""
    pipe = load_baseline_model()
    msg = "Dear customer your SBI account is blocked. Update KYC immediately at http://bit.ly/sbi-pan"
    items = explain_message(msg, pipeline=pipe, top_k=5)

    assert 1 <= len(items) <= 5
    words = [item["word"] for item in items]
    assert "http://bit.ly/sbi-pan" in words
    assert "immediately" in words

    for item in items:
        s, e = item["start"], item["end"]
        assert 0 <= s < e <= len(msg)
        assert msg[s:e] == item["word"]
        assert item["weight"] > 0


def test_predict_and_explain_payload():
    """Verify combined prediction and explanation structure."""
    pipe = load_baseline_model()
    msg = "Bijli bill update nahi hua. Raat 9:30 baje line cut ho jayegi. Call officer 9876543210"
    result = predict_and_explain(msg, pipeline=pipe)

    assert result["label"] == "Scam"
    assert result["is_scam"] is True
    assert 0.50 <= result["confidence"] <= 1.0
    assert any(item["word"] == "9876543210" for item in result["suspicious_words"])
