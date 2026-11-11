"""Model evaluation suite for ScamLens."""

from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.models.baseline import DEFAULT_SCAM_THRESHOLD, load_baseline_model, predict_with_threshold

DEFAULT_TEST_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "processed" / "test.csv"


def evaluate_model(
    pipeline: Optional[Pipeline] = None,
    test_path: Path = DEFAULT_TEST_PATH,
    threshold: float = DEFAULT_SCAM_THRESHOLD,
) -> Dict[str, Any]:
    """Compute comprehensive classification metrics on an evaluation dataset.

    Args:
        pipeline: Trained scikit-learn Pipeline (loads default if None).
        test_path: Path to evaluation CSV file containing 'text' and 'label'.
        threshold: Decision threshold for 'scam' classification.

    Returns:
        Dictionary containing precision, recall, f1, accuracy, roc_auc, and confusion matrix.
    """
    if pipeline is None:
        pipeline = load_baseline_model()

    test_path = Path(test_path)
    if not test_path.exists():
        raise FileNotFoundError(f"Evaluation dataset missing at {test_path}")

    df = pd.read_csv(test_path, dtype=str, keep_default_na=False)
    y_true = (df["label"] == "scam").astype(int)

    labels, probs = predict_with_threshold(pipeline, df["text"], threshold=threshold)
    y_pred = (np.array(labels) == "scam").astype(int)

    # Core metrics
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_true, probs))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    safe_count = int((y_true == 0).sum())
    scam_count = int((y_true == 1).sum())

    return {
        "threshold": float(threshold),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        },
        "support": {
            "safe": safe_count,
            "scam": scam_count,
            "total": len(df),
        },
    }


def format_evaluation_report(metrics: Dict[str, Any]) -> str:
    """Format metrics dictionary into a readable report string."""
    cm = metrics["confusion_matrix"]
    sup = metrics["support"]

    lines = [
        "===========================================================",
        f"  SCAMLENS MODEL EVALUATION REPORT (Threshold = {metrics['threshold']})",
        "===========================================================",
        f"  Total Test Samples:  {sup['total']} (Safe: {sup['safe']}, Scam: {sup['scam']})",
        f"  Accuracy:            {metrics['accuracy'] * 100:.2f}%",
        f"  Precision:           {metrics['precision'] * 100:.2f}%  (Target: >= 90.0%)",
        f"  Recall:              {metrics['recall'] * 100:.2f}%  (Target: >= 90.0%)",
        f"  F1-Score:            {metrics['f1']:.4f}",
        f"  ROC-AUC Score:       {metrics['roc_auc']:.4f}",
        "-----------------------------------------------------------",
        "  CONFUSION MATRIX:",
        f"    True Positives  (TP) : {cm['tp']:<4} (Scams caught)",
        f"    False Positives (FP) : {cm['fp']:<4} (Safe alerts falsely flagged)",
        f"    True Negatives  (TN) : {cm['tn']:<4} (Safe alerts cleared)",
        f"    False Negatives (FN) : {cm['fn']:<4} (Scams missed)",
        "===========================================================",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    results = evaluate_model()
    print(format_evaluation_report(results))

