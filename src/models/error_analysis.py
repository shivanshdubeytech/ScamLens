"""Error analysis and failure inspection module for ScamLens."""

from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
from sklearn.pipeline import Pipeline

from src.models.baseline import DEFAULT_SCAM_THRESHOLD, load_baseline_model, predict_with_threshold
from src.models.evaluate import DEFAULT_TEST_PATH


def extract_misclassifications(
    pipeline: Optional[Pipeline] = None,
    dataset_path: Path = DEFAULT_TEST_PATH,
    threshold: float = DEFAULT_SCAM_THRESHOLD,
) -> pd.DataFrame:
    """Extract all misclassified samples (False Positives and False Negatives) from a dataset.

    Args:
        pipeline: Trained scikit-learn Pipeline (loads default if None).
        dataset_path: Path to evaluation CSV.
        threshold: Decision threshold for 'scam' classification.

    Returns:
        pd.DataFrame containing text, label, pred, scam_prob, and error_type.
    """
    if pipeline is None:
        pipeline = load_baseline_model()

    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    df = pd.read_csv(dataset_path, dtype=str, keep_default_na=False)
    labels, probs = predict_with_threshold(pipeline, df["text"], threshold=threshold)

    df["pred"] = labels
    df["scam_prob"] = probs.round(4)

    # Filter to errors only
    errors = df[df["label"] != df["pred"]].copy()

    # Label error types
    def classify_error(row):
        if row["label"] == "safe" and row["pred"] == "scam":
            return "false_positive"
        elif row["label"] == "scam" and row["pred"] == "safe":
            return "false_negative"
        return "correct"

    errors["error_type"] = errors.apply(classify_error, axis=1)
    return errors.reset_index(drop=True)


def categorize_error_taxonomy(errors_df: pd.DataFrame) -> Dict[str, int]:
    """Group errors into core root-cause failure categories."""
    taxonomy = {
        "institutional_marketing_overlap": 0,
        "missing_or_conversational_scam": 0,
        "hard_financial_alert_false_alarm": 0,
        "other": 0,
    }

    for _, row in errors_df.iterrows():
        text_lower = row["text"].lower()
        if row["error_type"] == "false_positive":
            if any(k in text_lower for k in ["salary", "debited", "itr", "balance", "otp", "parcel"]):
                taxonomy["hard_financial_alert_false_alarm"] += 1
            else:
                taxonomy["institutional_marketing_overlap"] += 1
        elif row["error_type"] == "false_negative":
            if any(k in text_lower for k in ["dating", "radio", "driving", "missed your call"]):
                taxonomy["missing_or_conversational_scam"] += 1
            else:
                taxonomy["other"] += 1

    return taxonomy


if __name__ == "__main__":
    errors = extract_misclassifications()
    print(f"Extracted {len(errors)} misclassifications from test set:")
    print(f"- False Positives: {(errors['error_type'] == 'false_positive').sum()}")
    print(f"- False Negatives: {(errors['error_type'] == 'false_negative').sum()}")
    print("\nRoot Cause Breakdown:")
    for cat, count in categorize_error_taxonomy(errors).items():
        print(f"  {cat:<35}: {count}")
