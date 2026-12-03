from pathlib import Path
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.models.baseline import load_baseline_model
from src.models.explain import explain_message, predict_and_explain

TEST_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "test.csv"


def _assert_valid_explanation_invariants(raw_text: str, items: list, top_k: int = 5) -> None:
    """Assert universal offset, substring fidelity, weight, and non-overlap invariants."""
    assert isinstance(items, list)
    assert len(items) <= top_k

    occupied = []
    for item in items:
        assert set(item.keys()) == {"word", "weight", "start", "end"}
        s, e = item["start"], item["end"]
        assert isinstance(s, int) and isinstance(e, int)
        assert 0 <= s < e <= len(raw_text), f"Out-of-bounds span ({s}, {e}) for length {len(raw_text)}"
        assert raw_text[s:e] == item["word"], f"Slice mismatch: {raw_text[s:e]!r} != {item['word']!r}"
        assert item["weight"] > 0

        for occ_s, occ_e in occupied:
            assert e <= occ_s or s >= occ_e, f"Overlapping spans: {(s, e)} and {(occ_s, occ_e)}"
        occupied.append((s, e))

    weights = [item["weight"] for item in items]
    assert weights == sorted(weights, reverse=True)


def test_empty_and_invalid_inputs():
    """Verify empty, whitespace, None, and non-positive top_k return [] safely."""
    pipe = load_baseline_model()
    for bad_input in ["", "   ", "\n\t", None]:
        assert explain_message(bad_input, pipeline=pipe) == []

    assert explain_message("Update KYC immediately", pipeline=pipe, top_k=0) == []
    assert explain_message("Update KYC immediately", pipeline=pipe, top_k=-3) == []


def test_message_with_zero_suspicious_words():
    """Verify safe conversational messages with no scam-weighted tokens return []."""
    pipe = load_baseline_model()
    neutral_msg = "Hey ok I am going home then"
    result = predict_and_explain(neutral_msg, pipeline=pipe)

    assert result["label"] == "Safe"
    assert result["is_scam"] is False
    assert result["suspicious_words"] == []


def test_safe_message_with_isolated_keywords():
    """Verify safe transactional alerts keep Safe verdict while safely explaining any positive tokens."""
    pipe = load_baseline_model()
    safe_otp = "184920 is your OTP for transaction of Rs 1,450.00 at Amazon. Do NOT share OTP with anyone."
    result = predict_and_explain(safe_otp, pipeline=pipe)

    assert result["label"] == "Safe"
    assert result["is_scam"] is False
    _assert_valid_explanation_invariants(safe_otp, result["suspicious_words"])


def test_all_caps_preserves_original_casing_in_word_and_offsets():
    """Verify ALL-CAPS shouting is matched case-insensitively while preserving raw uppercase slice."""
    pipe = load_baseline_model()
    caps_msg = "URGENT! YOUR SBI ACCOUNT IS BLOCKED. UPDATE KYC IMMEDIATELY AT HTTP://BIT.LY/SBI-PAN"
    items = explain_message(caps_msg, pipeline=pipe, top_k=5)

    assert len(items) >= 3
    _assert_valid_explanation_invariants(caps_msg, items)
    assert all(item["word"] == item["word"].upper() for item in items)
    assert any(item["word"] == "HTTP://BIT.LY/SBI-PAN" for item in items)


def test_emojis_and_heavy_punctuation_offsets():
    """Verify emojis and punctuation clusters do not shift character offsets."""
    pipe = load_baseline_model()
    noisy_msg = "🚨🚨 ALERT!! You won ₹25,000?! Call +91-9876543210... NOW!!! 💰"
    items = explain_message(noisy_msg, pipeline=pipe, top_k=5)

    assert len(items) >= 2
    _assert_valid_explanation_invariants(noisy_msg, items)
    words = [item["word"] for item in items]
    assert any("9876543210" in w for w in words)


def test_contractions_and_repeated_tokens():
    """Verify contractions and repeated scam triggers do not produce overlapping spans or errors."""
    pipe = load_baseline_model()
    msg = "Don't miss out! FREE FREE FREE prize at http://win-now.top and http://claim-fast.top"
    items = explain_message(msg, pipeline=pipe, top_k=5)

    assert len(items) >= 2
    _assert_valid_explanation_invariants(msg, items)


def test_pure_punctuation_returns_empty_list():
    """Verify messages with zero alphabetic or numeric tokens return [] cleanly."""
    pipe = load_baseline_model()
    assert explain_message("... !!! ??? --- 🚀🔥", pipeline=pipe) == []


def test_invalid_pipeline_raises_value_error():
    """Verify informative ValueError when pipeline lacks required stages."""
    bad_pipe = Pipeline([("noop", FunctionTransformer())])
    with pytest.raises(ValueError):
        explain_message("Update KYC", pipeline=bad_pipe)


def test_explain_invariants_across_test_corpus_sample():
    """Verify offset and non-overlap invariants across 50 real test set messages."""
    pipe = load_baseline_model()
    df_test = pd.read_csv(TEST_DATA_PATH, dtype=str, keep_default_na=False)
    sample_texts = df_test["text"].head(50).tolist()

    for text in sample_texts:
        items = explain_message(text, pipeline=pipe, top_k=5)
        _assert_valid_explanation_invariants(text, items, top_k=5)
