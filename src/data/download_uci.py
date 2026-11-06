"""Module to download and standardize the public UCI SMS Spam dataset."""

import io
import urllib.request
from pathlib import Path
import pandas as pd

MIRROR_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "uci_sms_spam.csv"


def download_uci_dataset(dest_path: Path = DEFAULT_OUTPUT_PATH) -> pd.DataFrame:
    """Download, parse, and standardize the UCI SMS Spam dataset.

    Args:
        dest_path: File path where the standardized CSV will be saved.

    Returns:
        pd.DataFrame containing columns ['text', 'label', 'source'].
    """
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Fetch TSV data
    req = urllib.request.Request(
        MIRROR_URL,
        headers={"User-Agent": "ScamLens Data Downloader/1.0"},
    )
    with urllib.request.urlopen(req) as response:
        content = response.read().decode("utf-8")

    # Read TSV format: columns are 'label' and 'message'
    df_raw = pd.read_csv(
        io.StringIO(content),
        sep="\t",
        names=["raw_label", "text"],
        header=0,
        dtype=str,
        keep_default_na=False,
    )

    # Standardize labels: ham -> safe, spam -> scam
    label_map = {"ham": "safe", "spam": "scam"}
    df_raw["label"] = df_raw["raw_label"].map(label_map)

    # Drop any rows where label mapping was invalid
    df_clean = df_raw.dropna(subset=["label"]).copy()
    df_clean["source"] = "uci_sms_spam"

    # Select and order standard columns
    standard_df = df_clean[["text", "label", "source"]].reset_index(drop=True)

    # Save standardized CSV
    standard_df.to_csv(dest_path, index=False, encoding="utf-8")

    return standard_df


if __name__ == "__main__":
    df = download_uci_dataset()
    print(f"Downloaded {len(df)} records to {DEFAULT_OUTPUT_PATH}")
    print("Class distribution:")
    print(df["label"].value_counts(normalize=True).apply(lambda x: f"{x * 100:.2f}%"))
    print(df["label"].value_counts())

