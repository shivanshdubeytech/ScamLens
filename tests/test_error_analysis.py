from pathlib import Path
from src.models.baseline import load_baseline_model
from src.models.error_analysis import (
    categorize_error_taxonomy,
    extract_misclassifications,
)
from src.models.evaluate import DEFAULT_TEST_PATH

CHALLENGE_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "holdout_challenge.csv"


def test_extract_misclassifications_structure():
    """Verify that extract_misclassifications returns expected DataFrame schema."""
    pipeline = load_baseline_model()
    errors_df = extract_misclassifications(pipeline, dataset_path=DEFAULT_TEST_PATH)

    required_columns = ["text", "label", "pred", "scam_prob", "error_type"]
    for col in required_columns:
        assert col in errors_df.columns, f"Missing column in errors dataframe: {col}"

    assert set(errors_df["error_type"].unique()).issubset({"false_positive", "false_negative"})


def test_extract_misclassifications_count_matches_confusion_matrix():
    """Verify error counts match the evaluated confusion matrix (FP=9, FN=7)."""
    errors_df = extract_misclassifications(dataset_path=DEFAULT_TEST_PATH)

    fps = (errors_df["error_type"] == "false_positive").sum()
    fns = (errors_df["error_type"] == "false_negative").sum()

    assert fps == 9, f"Expected 9 False Positives, got {fps}"
    assert fns == 7, f"Expected 7 False Negatives, got {fns}"
    assert len(errors_df) == 16


def test_categorize_error_taxonomy_sums():
    """Verify that taxonomy categories account for all errors."""
    errors_df = extract_misclassifications(dataset_path=DEFAULT_TEST_PATH)
    taxonomy = categorize_error_taxonomy(errors_df)

    total_categorized = sum(taxonomy.values())
    assert total_categorized == len(errors_df)


def test_holdout_challenge_zero_false_negatives():
    """Verify that the model Intercepts 100% of scams in the untouched holdout challenge set."""
    assert CHALLENGE_PATH.exists(), f"Missing challenge set at {CHALLENGE_PATH}"

    pipeline = load_baseline_model()
    challenge_errors = extract_misclassifications(pipeline, dataset_path=CHALLENGE_PATH)

    challenge_fns = (challenge_errors["error_type"] == "false_negative").sum()
    assert challenge_fns == 0, f"Expected 0 missed scams on holdout challenge, got {challenge_fns}"
