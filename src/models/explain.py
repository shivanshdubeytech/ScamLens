"""Explainability module for extracting global feature weights and local token attributions."""

import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sklearn.pipeline import Pipeline

from src.features.preprocess import AMOUNT_REGEX, PHONE_REGEX, URL_REGEX
from src.models.baseline import DEFAULT_SCAM_THRESHOLD, load_baseline_model, predict_with_threshold

_SPECIAL_PATTERNS = {
    "<url>": URL_REGEX.pattern,
    "<phone>": PHONE_REGEX.pattern,
    "<amount>": AMOUNT_REGEX.pattern,
}

_EXPLANATION_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "our", "that", "the", "this",
    "to", "us", "was", "were", "will", "with", "you", "your",
})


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


def _token_subpattern(token: str) -> str:
    """Convert a single vocabulary token (word or <tag>) into a raw-text regex subpattern."""
    if token in _SPECIAL_PATTERNS:
        return f"(?:{_SPECIAL_PATTERNS[token]})"
    return rf"\b{re.escape(token)}\b"


def _find_feature_spans(raw_text: str, feature: str) -> List[Tuple[int, int]]:
    """Locate all character (start, end) spans matching a TF-IDF unigram or bigram in raw_text."""
    parts = feature.split()
    if not parts:
        return []

    if len(parts) == 1:
        pattern = _token_subpattern(parts[0])
    else:
        pattern = r"[\s,.:;!?/-]+".join(_token_subpattern(part) for part in parts)

    regex = re.compile(pattern, re.IGNORECASE)
    return [(match.start(), match.end()) for match in regex.finditer(raw_text)]


def _spans_overlap(span: Tuple[int, int], occupied: List[Tuple[int, int]]) -> bool:
    """Return True if [start, end) overlaps any interval in occupied."""
    start, end = span
    return any(not (end <= occ_start or start >= occ_end) for occ_start, occ_end in occupied)


def explain_message(
    text: str,
    pipeline: Optional[Pipeline] = None,
    top_k: int = 5,
    exclude_stopwords: bool = True,
) -> List[Dict[str, Any]]:
    """Identify the top suspicious words/phrases in a single raw message with character offsets.

    Local contribution for active feature i is computed as:
        contribution_i = tfidf_value_i * scam_coefficient_i

    Args:
        text: Raw input message string.
        pipeline: Fitted baseline pipeline (loads default artifact if None).
        top_k: Maximum number of non-overlapping suspicious spans to return.
        exclude_stopwords: Skip standalone English grammar words (e.g., 'your', 'for')
            so highlights focus on actionable fraud keywords.

    Returns:
        List of dicts [{'word': str, 'weight': float, 'start': int, 'end': int}] sorted
        descending by contribution weight.
    """
    if not text or not isinstance(text, str) or not text.strip() or top_k <= 0:
        return []

    if pipeline is None:
        pipeline = load_baseline_model()

    if "preprocess" not in pipeline.named_steps:
        raise ValueError("Pipeline must contain 'preprocess' step.")

    cleaned_list = pipeline.named_steps["preprocess"].transform([text])
    X_tfidf = pipeline.named_steps["tfidf"].transform(cleaned_list)
    feature_names, coefs = _extract_scam_coefficients(pipeline)

    _, active_cols = X_tfidf.nonzero()
    contributions: List[Tuple[str, float]] = []
    for col_idx in active_cols:
        feature = str(feature_names[col_idx])
        if exclude_stopwords and all(part in _EXPLANATION_STOPWORDS for part in feature.split()):
            continue
        weight = float(X_tfidf[0, col_idx]) * float(coefs[col_idx])
        if weight > 0:
            contributions.append((feature, weight))

    contributions.sort(key=lambda item: item[1], reverse=True)

    explanations: List[Dict[str, Any]] = []
    occupied_spans: List[Tuple[int, int]] = []

    for feature, weight in contributions:
        if len(explanations) >= top_k:
            break
        for start, end in _find_feature_spans(text, feature):
            if not _spans_overlap((start, end), occupied_spans):
                occupied_spans.append((start, end))
                explanations.append({
                    "word": text[start:end],
                    "weight": round(weight, 4),
                    "start": start,
                    "end": end,
                })
                break

    return explanations


def predict_and_explain(
    text: str,
    pipeline: Optional[Pipeline] = None,
    threshold: float = DEFAULT_SCAM_THRESHOLD,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Run scam classification and local word-level explanation for one message."""
    if pipeline is None:
        pipeline = load_baseline_model()

    labels, probs = predict_with_threshold(pipeline, [text], threshold=threshold)
    scam_prob = float(probs[0])
    is_scam = labels[0] == "scam"

    return {
        "label": "Scam" if is_scam else "Safe",
        "is_scam": is_scam,
        "confidence": round(scam_prob, 4),
        "suspicious_words": explain_message(text, pipeline=pipeline, top_k=top_k),
    }


if __name__ == "__main__":
    pipe = load_baseline_model()
    demo_messages = [
        "Dear customer your SBI account is blocked update KYC immediately",
        "Dear customer your SBI account is blocked. Update KYC immediately at http://bit.ly/sbi-pan",
        "Bijli bill update nahi hua. Raat 9:30 baje line cut ho jayegi. Call officer 9876543210",
        "Your Amazon order is out for delivery today.",
    ]
    for msg in demo_messages:
        res = predict_and_explain(msg, pipeline=pipe)
        print(f"\nTEXT: {msg}")
        print(f"RESULT: {res['label']} (confidence={res['confidence']:.2%})")
        print("SUSPICIOUS WORDS:", res["suspicious_words"])
