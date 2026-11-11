from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score
from src.models.baseline import (
    DEFAULT_SCAM_THRESHOLD,
    load_baseline_model,
    predict_with_threshold,
)

TEST_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "test.csv"


def test_default_threshold_constant():
    """Verify that DEFAULT_SCAM_THRESHOLD is calibrated within standard operating range."""
    assert 0.40 <= DEFAULT_SCAM_THRESHOLD <= 0.60


def test_predict_with_threshold_output_structure():
    """Verify return types, lengths, and probability range."""
    pipeline = load_baseline_model()
    sample_texts = [
        "Dear customer your SBI account is blocked. Update KYC immediately at http://bit.ly/sbi-pan",
        "Your Amazon package is out for delivery today. Associate will call.",
        "Bijli cut ho jayegi raat 9:30 baje call karein 9876543210",
    ]

    labels, probs = predict_with_threshold(pipeline, sample_texts, threshold=DEFAULT_SCAM_THRESHOLD)

    assert isinstance(labels, list)
    assert len(labels) == len(sample_texts)
    assert set(labels).issubset({"scam", "safe"})

    assert isinstance(probs, np.ndarray)
    assert len(probs) == len(sample_texts)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()


def test_predict_with_threshold_monotonicity():
    """Verify that lowering threshold monotonically increases or maintains scam flag count."""
    pipeline = load_baseline_model()
    sample_texts = [
        "Dear customer your SBI account is blocked. Update KYC immediately at http://bit.ly/sbi-pan",
        "Your Amazon package is out for delivery today.",
        "Bijli cut ho jayegi call 9876543210",
        "184920 is your secret OTP for Rs 1,450 on HDFC Card. Do not share.",
        "Congratulations won Rs 50 Lakh in lucky draw",
    ]

    labels_high, _ = predict_with_threshold(pipeline, sample_texts, threshold=0.85)
    labels_mid, _ = predict_with_threshold(pipeline, sample_texts, threshold=0.50)
    labels_low, _ = predict_with_threshold(pipeline, sample_texts, threshold=0.20)

    scams_high = sum(1 for l in labels_high if l == "scam")
    scams_mid = sum(1 for l in labels_mid if l == "scam")
    scams_low = sum(1 for l in labels_low if l == "scam")

    assert scams_high <= scams_mid <= scams_low


def test_threshold_meets_metrics_on_test_set():
    """Verify that the default threshold achieves >=90% recall and >=90% precision on test split."""
    assert TEST_DATA_PATH.exists(), f"Test dataset missing at {TEST_DATA_PATH}"

    pipeline = load_baseline_model()
    df_test = pd.read_csv(TEST_DATA_PATH, dtype=str, keep_default_na=False)

    y_true = (df_test["label"] == "scam").astype(int)
    labels, probs = predict_with_threshold(pipeline, df_test["text"], threshold=DEFAULT_SCAM_THRESHOLD)
    y_pred = (np.array(labels) == "scam").astype(int)

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)

    assert recall >= 0.90, f"Scam recall fell below target (>=90%): {recall:.2%}"
    assert precision >= 0.90, f"Scam precision fell below target (>=90%): {precision:.2%}"

