from pathlib import Path
import pandas as pd
from src.data.download_uci import DEFAULT_OUTPUT_PATH, download_uci_dataset


def test_uci_dataset_file_integrity():
    """Verify that data/raw/uci_sms_spam.csv exists and satisfies schema requirements."""
    assert DEFAULT_OUTPUT_PATH.exists(), f"Missing dataset file at {DEFAULT_OUTPUT_PATH}"

    df = pd.read_csv(DEFAULT_OUTPUT_PATH, dtype=str, keep_default_na=False)

    # Check non-empty
    assert len(df) >= 5500, f"Expected at least 5500 rows, got {len(df)}"

    # Check required columns
    expected_cols = ["text", "label", "source"]
    assert list(df.columns) == expected_cols, f"Columns mismatch: {list(df.columns)}"

    # Check label values
    unique_labels = set(df["label"].unique())
    assert unique_labels == {"safe", "scam"}, f"Unexpected labels: {unique_labels}"

    # Check no empty texts
    assert (df["text"].str.strip().str.len() > 0).all(), "Found empty text messages"


def test_download_uci_to_custom_destination(tmp_path):
    """Verify download_uci_dataset can write to an arbitrary destination."""
    temp_csv = tmp_path / "custom_uci.csv"
    df = download_uci_dataset(dest_path=temp_csv)

    assert temp_csv.exists()
    assert len(df) == 5571
    assert "label" in df.columns

