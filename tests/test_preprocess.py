import pandas as pd
from src.features.preprocess import PreprocessTransformer, preprocess_text


def test_preprocess_urls():
    """Verify that various URL formats are normalized to <URL>."""
    cases = [
        ("Click here: http://bit.ly/sbi-pan", "<url>"),
        ("Join telegram: https://t.me/amazon_jobs", "<url>"),
        ("Visit www.bank-verify.com immediately", "<url>"),
        ("Update at http://indiapost-parcel.top now", "<url>"),
    ]
    for raw, expected in cases:
        cleaned = preprocess_text(raw)
        assert expected in cleaned, f"Failed for {raw} -> {cleaned}"


def test_preprocess_phone_numbers():
    """Verify that Indian phone numbers are normalized to <PHONE>."""
    cases = [
        ("Call officer on 9876543210 immediately", "<phone>"),
        ("Helpline number +91 98112 23344", "<phone>"),
        ("Contact +91-8765432109", "<phone>"),
    ]
    for raw, expected in cases:
        cleaned = preprocess_text(raw)
        assert expected in cleaned, f"Failed for {raw} -> {cleaned}"


def test_preprocess_amounts():
    """Verify that Indian currency and amounts are normalized to <AMOUNT>."""
    cases = [
        ("You have won Rs 25,00,000 cash", "<amount>"),
        ("Pay Rs. 1,450.00 to avoid fine", "<amount>"),
        ("Cashback of ₹500 credited", "<amount>"),
        ("Salary of INR 75,000 credited", "<amount>"),
        ("Prize worth ₹25 Lakh won", "<amount>"),
    ]
    for raw, expected in cases:
        cleaned = preprocess_text(raw)
        assert expected in cleaned, f"Failed for {raw} -> {cleaned}"


def test_preprocess_hinglish_words_preserved():
    """Verify that Romanized Hindi vocabulary is not stripped or mangled."""
    raw = "Aapka bijli bill update nahi hua. Raat 9:30 baje connection cut ho jayega. Turant call karein."
    cleaned = preprocess_text(raw)

    expected_tokens = ["bijli", "bill", "update", "nahi", "connection", "cut", "turant", "call"]
    for token in expected_tokens:
        assert token in cleaned, f"Missing Hinglish token: {token} in {cleaned}"


def test_preprocess_contractions():
    """Verify contraction expansion."""
    raw = "Don't share OTP, won't ask for PIN, it's confidential."
    cleaned = preprocess_text(raw)
    assert "do not" in cleaned
    assert "will not" in cleaned
    assert "it is" in cleaned


def test_preprocess_edge_cases():
    """Verify edge cases: null, empty, emojis, and whitespace."""
    assert preprocess_text("") == ""
    assert preprocess_text("   ") == ""
    assert preprocess_text(None) == ""

    # Emojis and mixed punctuation
    emoji_raw = "🚨 Alert! You won ₹5000! 💰 Call 9876543210 now! 🚀"
    cleaned = preprocess_text(emoji_raw)
    assert "<amount>" in cleaned
    assert "<phone>" in cleaned
    assert "alert" in cleaned


def test_preprocess_transformer_sklearn_compatibility():
    """Verify Scikit-Learn transformer interface compatibility."""
    transformer = PreprocessTransformer()
    transformer.fit([])

    input_list = [
        "Update KYC at http://bit.ly/sbi",
        "Your OTP for Rs 500 is 192834",
    ]
    output_list = transformer.transform(input_list)
    assert len(output_list) == 2
    assert "<url>" in output_list[0]
    assert "<amount>" in output_list[1]

    # Test with pandas Series
    s = pd.Series(input_list)
    output_series = transformer.transform(s)
    assert len(output_series) == 2
    assert isinstance(output_series, list)

