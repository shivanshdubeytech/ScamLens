from pathlib import Path
import pandas as pd
from src.data.prepare_splits import PROCESSED_DIR, prepare_and_export_splits


def test_processed_splits_exist_and_non_empty():
    """Verify that train.csv, test.csv, and holdout_challenge.csv exist and have valid rows."""
    train_path = PROCESSED_DIR / "train.csv"
    test_path = PROCESSED_DIR / "test.csv"
    challenge_path = PROCESSED_DIR / "holdout_challenge.csv"

    for path in [train_path, test_path, challenge_path]:
        assert path.exists(), f"Missing split file at {path}"

    df_train = pd.read_csv(train_path, dtype=str, keep_default_na=False)
    df_test = pd.read_csv(test_path, dtype=str, keep_default_na=False)
    df_challenge = pd.read_csv(challenge_path, dtype=str, keep_default_na=False)

    assert len(df_train) > 4000, f"Expected > 4000 train rows, got {len(df_train)}"
    assert len(df_test) > 1000, f"Expected > 1000 test rows, got {len(df_test)}"
    assert len(df_challenge) >= 30, f"Expected >= 30 challenge rows, got {len(df_challenge)}"

    # Check 80/20 train/test ratio
    total = len(df_train) + len(df_test)
    train_ratio = len(df_train) / total
    assert 0.79 <= train_ratio <= 0.81, f"Train split ratio unexpected: {train_ratio:.3f}"


def test_stratification_balance():
    """Verify that train and test splits preserve identical class proportions."""
    df_train = pd.read_csv(PROCESSED_DIR / "train.csv")
    df_test = pd.read_csv(PROCESSED_DIR / "test.csv")

    train_scam_pct = (df_train["label"] == "scam").mean()
    test_scam_pct = (df_test["label"] == "scam").mean()

    # The difference in scam proportion between train and test should be < 1%
    assert abs(train_scam_pct - test_scam_pct) < 0.01, (
        f"Stratification mismatch: train={train_scam_pct:.3%}, test={test_scam_pct:.3%}"
    )


def test_zero_data_leakage():
    """Verify that no text message appears in more than one split."""
    df_train = pd.read_csv(PROCESSED_DIR / "train.csv")
    df_test = pd.read_csv(PROCESSED_DIR / "test.csv")
    df_challenge = pd.read_csv(PROCESSED_DIR / "holdout_challenge.csv")

    train_texts = set(df_train["text"].str.strip())
    test_texts = set(df_test["text"].str.strip())
    challenge_texts = set(df_challenge["text"].str.strip())

    train_test_overlap = train_texts.intersection(test_texts)
    assert len(train_test_overlap) == 0, f"Data leakage between train and test: {len(train_test_overlap)} texts"

    train_challenge_overlap = train_texts.intersection(challenge_texts)
    assert len(train_challenge_overlap) == 0, f"Data leakage between train and challenge: {len(train_challenge_overlap)} texts"

    test_challenge_overlap = test_texts.intersection(challenge_texts)
    assert len(test_challenge_overlap) == 0, f"Data leakage between test and challenge: {len(test_challenge_overlap)} texts"


def test_prepare_splits_reproducibility(tmp_path):
    """Verify that prepare_and_export_splits produces identical results on a clean path."""
    temp_dir = tmp_path / "processed"
    t1, te1, c1 = prepare_and_export_splits(processed_dir=temp_dir, random_state=42)
    t2, te2, c2 = prepare_and_export_splits(processed_dir=temp_dir, random_state=42)

    assert len(t1) == len(t2)
    assert len(te1) == len(te2)
    assert len(c1) == len(c2)
    assert (t1["text"] == t2["text"]).all(), "Splits are not deterministic!"

