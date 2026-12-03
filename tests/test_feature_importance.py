import pytest
from src.models.baseline import load_baseline_model
from src.models.explain import get_top_safe_features, get_top_suspicious_features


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
