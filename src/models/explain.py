"""Explainability module for extracting global feature weights and local token attributions."""

import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sklearn.pipeline import FeatureUnion, Pipeline

from src.features.preprocess import AMOUNT_REGEX, PHONE_REGEX, URL_REGEX
from src.models.baseline import DEFAULT_SCAM_THRESHOLD, load_baseline_model, predict_with_threshold

_SPECIAL_PATTERNS = {
    "<url>": URL_REGEX.pattern,
    "<phone>": PHONE_REGEX.pattern,
    "<amount>": AMOUNT_REGEX.pattern,
}

# Stopwords + neutral Hinglish/English fillers that must not surface as top scam triggers
_EXPLANATION_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "our", "that", "the", "this",
    "to", "us", "was", "were", "will", "with", "you", "your",
    "customer", "dear", "sir", "madam", "user",
    "aapka", "aapko", "aap", "apka", "apko", "baje", "hain", "hai",
    "mein", "me", "par", "pe", "se", "ko", "ki", "ka", "ke", "aur",
    "kya", "toh", "bhi", "tha", "thi", "ho", "hoga", "nahi", "bhai",
    "yaar", "kal", "aaj", "raat", "din", "hua", "hui", "hue", "gaya", "gayi",
})

SAFE_MIN_HIGHLIGHT_WEIGHT = 0.35


def _unwrap_classifier_coefs(clf: Any, classes: List[str]) -> np.ndarray:
    """Extract linear scam-aligned coefficients from LogisticRegression, LinearSVC, or CalibratedClassifierCV."""
    sign = 1.0 if classes.index("scam") == 1 else -1.0

    if hasattr(clf, "coef_"):
        return np.asarray(clf.coef_[0], dtype=float) * sign

    if hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
        coefs_list = []
        for cal in clf.calibrated_classifiers_:
            est = getattr(cal, "estimator", getattr(cal, "base_estimator", None))
            if est is not None and hasattr(est, "coef_"):
                coefs_list.append(np.asarray(est.coef_[0], dtype=float) * sign)
        if coefs_list:
            return np.mean(coefs_list, axis=0)

    raise ValueError("Classifier does not expose linear coefficients for word explanation.")


def _get_word_vectorizer_and_slice(pipeline: Pipeline):
    """Return (word_vectorizer, start_col, end_col) for either a single TfidfVectorizer or FeatureUnion."""
    if "tfidf" in pipeline.named_steps:
        vec = pipeline.named_steps["tfidf"]
        return vec, 0, len(vec.get_feature_names_out())

    if "features" in pipeline.named_steps:
        feats = pipeline.named_steps["features"]
        if isinstance(feats, FeatureUnion):
            offset = 0
            for name, trans in feats.transformer_list:
                n_cols = len(trans.get_feature_names_out())
                if name == "word":
                    return trans, offset, offset + n_cols
                offset += n_cols

    raise ValueError("Pipeline must contain 'tfidf' or 'features' (with 'word' transformer).")


def _extract_scam_coefficients(pipeline: Pipeline) -> Tuple[np.ndarray, np.ndarray]:
    """Return (word_feature_names, scam_aligned_coefs) from a fitted pipeline."""
    if "classifier" not in pipeline.named_steps:
        raise ValueError("Pipeline must contain 'classifier' step.")

    clf = pipeline.named_steps["classifier"]
    classes = list(pipeline.classes_)
    if "scam" not in classes:
        raise ValueError(f"Expected 'scam' in pipeline classes, found {classes}")

    word_vec, col_start, col_end = _get_word_vectorizer_and_slice(pipeline)
    feature_names = np.asarray(word_vec.get_feature_names_out())
    full_coefs = _unwrap_classifier_coefs(clf, classes)
    return feature_names, full_coefs[col_start:col_end]


def _get_ranked_features(
    pipeline: Optional[Pipeline],
    top_n: int,
    positive: bool,
) -> List[Dict[str, Any]]:
    """Return top_n positive (scam) or negative (safe) word features ranked by magnitude."""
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


def _is_skippable_feature(feature: str) -> bool:
    """Skip pure numbers, <num>, single-letter tokens, and all-stopword phrases."""
    parts = feature.split()
    if not parts:
        return True
    if len(parts) == 1:
        tok = parts[0]
        if tok == "<num>" or tok.isdigit():
            return True
        if not tok.startswith("<") and len(tok) <= 1:
            return True
    if all(part in _EXPLANATION_STOPWORDS or part == "<num>" or part.isdigit() for part in parts):
        return True
    return False


def explain_message(
    text: str,
    pipeline: Optional[Pipeline] = None,
    top_k: int = 5,
    exclude_stopwords: bool = True,
    min_weight: float = 0.0,
) -> List[Dict[str, Any]]:
    """Identify the top suspicious words/phrases in a single raw message with character offsets."""
    if not text or not isinstance(text, str) or not text.strip() or top_k <= 0:
        return []

    if pipeline is None:
        pipeline = load_baseline_model()

    if "preprocess" not in pipeline.named_steps:
        raise ValueError("Pipeline must contain 'preprocess' step.")

    cleaned_list = pipeline.named_steps["preprocess"].transform([text])
    word_vec, _, _ = _get_word_vectorizer_and_slice(pipeline)
    X_word = word_vec.transform(cleaned_list)
    feature_names, coefs = _extract_scam_coefficients(pipeline)

    _, active_cols = X_word.nonzero()
    contributions: List[Tuple[str, float]] = []
    for col_idx in active_cols:
        feature = str(feature_names[col_idx])
        if exclude_stopwords and _is_skippable_feature(feature):
            continue
        weight = float(X_word[0, col_idx]) * float(coefs[col_idx])
        if weight > max(0.0, min_weight):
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
    threshold: Optional[float] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Run scam classification and local word-level explanation for one message."""
    if pipeline is None:
        pipeline = load_baseline_model()

    if threshold is None:
        threshold = getattr(pipeline, "scam_threshold_", DEFAULT_SCAM_THRESHOLD)

    labels, probs = predict_with_threshold(pipeline, [text], threshold=float(threshold))
    scam_prob = float(probs[0])
    is_scam = labels[0] == "scam"

    min_w = 0.0 if is_scam else SAFE_MIN_HIGHLIGHT_WEIGHT
    return {
        "label": "Scam" if is_scam else "Safe",
        "is_scam": is_scam,
        "confidence": round(scam_prob, 4),
        "suspicious_words": explain_message(text, pipeline=pipeline, top_k=top_k, min_weight=min_w),
    }
