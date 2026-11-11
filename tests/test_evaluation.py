from pathlib import Path
from src.models.evaluate import DEFAULT_TEST_PATH, evaluate_model, format_evaluation_report


def test_evaluate_model_returns_all_keys():
    """Verify that evaluate_model produces a properly structured dictionary."""
    results = evaluate_model(test_path=DEFAULT_TEST_PATH)

    required_keys = [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "confusion_matrix",
        "support",
    ]
    for key in required_keys:
        assert key in results, f"Missing key in evaluation results: {key}"

    cm_keys = ["tp", "fp", "tn", "fn"]
    for key in cm_keys:
        assert key in results["confusion_matrix"], f"Missing CM key: {key}"


def test_evaluation_meets_project_threshold_targets():
    """Verify that the model meets the target >=90% recall and >=90% precision."""
    results = evaluate_model(test_path=DEFAULT_TEST_PATH)

    assert results["recall"] >= 0.90, f"Recall below target: {results['recall']:.2%}"
    assert results["precision"] >= 0.90, f"Precision below target: {results['precision']:.2%}"
    assert results["f1"] >= 0.90, f"F1 below target: {results['f1']:.4f}"
    assert results["roc_auc"] >= 0.95, f"ROC-AUC below target: {results['roc_auc']:.4f}"


def test_confusion_matrix_mathematical_consistency():
    """Verify that confusion matrix counts sum precisely to class supports."""
    results = evaluate_model(test_path=DEFAULT_TEST_PATH)
    cm = results["confusion_matrix"]
    sup = results["support"]

    # True Positives + False Negatives == Total actual scams
    assert cm["tp"] + cm["fn"] == sup["scam"]
    # True Negatives + False Positives == Total actual safe
    assert cm["tn"] + cm["fp"] == sup["safe"]
    # Total sum matches total rows
    assert cm["tp"] + cm["fp"] + cm["tn"] + cm["fn"] == sup["total"]


def test_format_evaluation_report_content():
    """Verify that text report formatting contains key labels."""
    results = evaluate_model(test_path=DEFAULT_TEST_PATH)
    report = format_evaluation_report(results)

    assert "SCAMLENS MODEL EVALUATION REPORT" in report
    assert "CONFUSION MATRIX" in report
    assert "True Positives" in report

