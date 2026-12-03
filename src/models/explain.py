"""Explainability module for extracting global feature weights and local token attributions."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sklearn.pipeline import Pipeline

from src.models.baseline import load_baseline_model


def _extract_scam_coefficients(pipeline: Pipeline) -> Tuple[np.ndarray, np.ndarray]:
    """Return (feature_names, scam_aligned_coefs) from a fitted TF-IDF + LogisticRegression pipeline.

    Positive coefficients always indicate higher probability of 'scam';
    negative coefficients indicate higher probability of 'safe'.
    """
    if "tfidf" not in pipeline.named_steps or "classifier" not in pipeline.named_steps:
        raise ValueError("Pipeline must contain 'tfidf' and 'classifier' steps.")

    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["classifier"]

    classes = list(pipeline.classes_)
    if "scam" not in classes:
        raise ValueError(f"Expected 'scam' in pipeline classes, found {classes}")

    feature_names = np.asarray(tfidf.get_feature_names_out())
    # In binary sklearn LogisticRegression, coef_[0] represents log-odds for classes_[1]
    sign = 1.0 if classes.index("scam") == 1 else -1.0
    coefs = np.asarray(clf.coef_[0], dtype=float) * sign
    return feature_names, coefs


def _get_ranked_features(
    pipeline: Optional[Pipeline],
    top_n: int,
    positive: bool,
) -> List[Dict[str, Any]]:
    """Return top_n positive (scam) or negative (safe) features ranked by magnitude."""
    if top_n <= 0:
        return []
    if pipeline is None:
        pipeline = load_baseline_model()

    feature_names, coefs = _extract_scam_coefficients(pipeline)
    mask = coefs > 0 if positive else coefs < 0
    filtered_names = feature_names[mask]
    filtered_coefs = coefs[mask]

    order = np.argsort(filtered_coefs)
    if positive:
        order = order[::-1]

    return [
        {"feature": str(filtered_names[idx]), "weight": round(float(filtered_coefs[idx]), 4)}
        for idx in order[:top_n]
    ]


def get_top_suspicious_features(
    pipeline: Optional[Pipeline] = None,
    top_n: int = 20,
) -> List[Dict[str, Any]]:
    """Extract the top global positive (scam-indicative) features ranked by weight."""
    return _get_ranked_features(pipeline=pipeline, top_n=top_n, positive=True)


def get_top_safe_features(
    pipeline: Optional[Pipeline] = None,
    top_n: int = 20,
) -> List[Dict[str, Any]]:
    """Extract the top global negative (safe-indicative) features ranked by magnitude."""
    return _get_ranked_features(pipeline=pipeline, top_n=top_n, positive=False)


if __name__ == "__main__":
    pipe = load_baseline_model()
    print("=== TOP 15 SCAM-INDICATIVE FEATURES ===")
    for item in get_top_suspicious_features(pipe, top_n=15):
        print(f"  {item['feature']:<20} : +{item['weight']:.4f}")

    print("\n=== TOP 15 SAFE-INDICATIVE FEATURES ===")
    for item in get_top_safe_features(pipe, top_n=15):
        print(f"  {item['feature']:<20} : {item['weight']:.4f}")
