"""Text preprocessing and token normalization module for ScamLens."""

import re
from typing import Iterable, List, Union
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Regular expression patterns
URL_REGEX = re.compile(
    r"(?:https?://|www\.)\S+"
    r"|t\.me/\S+"
    r"|bit\.ly/\S+"
    r"|\b[a-zA-Z0-9.-]+\.(?:com|org|in|net|cc|top|site|fun|online|xyz|link|info|me|pw|co)(?:/\S*)?",
    re.IGNORECASE,
)

AMOUNT_REGEX = re.compile(
    r"(?:rs\.?|inr|₹)\s*[\d,]+(?:\.\d+)?(?:\s*(?:lakh|crore|thousand|k))?\b",
    re.IGNORECASE,
)

PHONE_REGEX = re.compile(
    r"(?:\+91[\s-]?)?[6-9]\d{9}\b|(?:\+91[\s-]?)?\d{5}[\s-]?\d{5}\b",
)

CONTRACTIONS = {
    "won't": "will not",
    "can't": "cannot",
    "n't": " not",
    "'re": " are",
    "'s": " is",
    "'d": " would",
    "'ll": " will",
    "'t": " not",
    "'ve": " have",
    "'m": " am",
}


def expand_contractions(text: str) -> str:
    """Expand common English contractions."""
    for contraction, expansion in CONTRACTIONS.items():
        text = re.sub(re.escape(contraction), expansion, text, flags=re.IGNORECASE)
    return text


def preprocess_text(text: Union[str, None]) -> str:
    """Normalize raw text into standard tokens for ML vectorization.

    Transformations:
    - Null / Non-string / Empty handling.
    - Contraction expansion.
    - Web URLs -> `<URL>`.
    - Currency / Amounts -> `<AMOUNT>`.
    - Indian Mobile Numbers -> `<PHONE>`.
    - Lowercase normalization.
    - Whitespace deduplication.

    Args:
        text: Raw input message string.

    Returns:
        Cleaned, normalized string.
    """
    if text is None or not isinstance(text, str):
        return ""

    t = text.strip()
    if not t:
        return ""

    # 1. Expand contractions
    t = expand_contractions(t)

    # 2. Normalize URLs
    t = URL_REGEX.sub(" <URL> ", t)

    # 3. Normalize Currency & Amounts
    t = AMOUNT_REGEX.sub(" <AMOUNT> ", t)

    # 4. Normalize Indian Phone Numbers
    t = PHONE_REGEX.sub(" <PHONE> ", t)

    # 5. Lowercase
    t = t.lower()

    # 6. Normalize Whitespace
    t = re.sub(r"\s+", " ", t).strip()

    return t


class PreprocessTransformer(BaseEstimator, TransformerMixin):
    """Scikit-Learn compatible transformer for text preprocessing pipeline."""

    def fit(self, X: Iterable[str], y: None = None):
        """Fit method (stateless)."""
        return self

    def transform(self, X: Iterable[str]) -> List[str]:
        """Apply preprocess_text to each element in an iterable.

        Args:
            X: Iterable of raw strings (list, pandas Series, or numpy array).

        Returns:
            List of preprocessed strings.
        """
        if isinstance(X, pd.Series):
            return X.fillna("").apply(preprocess_text).tolist()
        return [preprocess_text(item) for item in X]

