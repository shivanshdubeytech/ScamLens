from pathlib import Path
import pandas as pd
from src.data.curate_indian_dataset import INDIAN_DATASET_PATH, curate_and_export_indian_dataset


def test_indian_dataset_file_and_schema():
    """Verify that indian_scam_messages.csv exists and satisfies all constraints."""
    assert INDIAN_DATASET_PATH.exists(), f"Dataset not found at {INDIAN_DATASET_PATH}"

    df = pd.read_csv(INDIAN_DATASET_PATH, dtype=str, keep_default_na=False)

    # Total row count >= 200
    assert len(df) >= 200, f"Expected >= 200 records, got {len(df)}"

    # Required columns
    expected_cols = ["text", "label", "category", "language", "source"]
    assert list(df.columns) == expected_cols, f"Columns mismatch: {list(df.columns)}"

    # Label breakdown
    scam_count = (df["label"] == "scam").sum()
    safe_count = (df["label"] == "safe").sum()
    assert scam_count >= 150, f"Expected >= 150 scams, got {scam_count}"
    assert safe_count >= 50, f"Expected >= 50 safe alerts, got {safe_count}"

    # Language support
    languages = set(df["language"].unique())
    assert "en" in languages and "hinglish" in languages

    # No duplicates or empty strings
    assert df["text"].duplicated().sum() == 0, "Duplicate messages found"
    assert (df["text"].str.strip().str.len() > 10).all(), "Short or empty messages found"


def test_curation_function_output_matches_disk(tmp_path):
    """Verify programmatic dataset generation."""
    temp_path = tmp_path / "temp_indian_scams.csv"
    df = curate_and_export_indian_dataset(output_path=temp_path)

    assert temp_path.exists()
    assert len(df) >= 200
    assert (df["label"] == "scam").sum() >= 150

