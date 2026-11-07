"""TF-IDF feature extraction module for ScamLens."""

from typing import Iterable, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer

# Token pattern capturing words as well as our normalized special tokens (<url>, <phone>, <amount>)
TOKEN_PATTERN = r"(?u)<[a-zA-Z]+>|\b\w+\b"


def build_tfidf_vectorizer(
    max_features: int = 10000,
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 2,
    sublinear_tf: bool = True,
    token_pattern: str = TOKEN_PATTERN,
) -> TfidfVectorizer:
    """Instantiate a configured TfidfVectorizer.

    Args:
        max_features: Maximum vocabulary size to prevent overfitting.
        ngram_range: Lower and upper boundary of word n-grams (1, 2 for unigram+bigram).
        min_df: Minimum document frequency for vocabulary inclusion.
        sublinear_tf: Apply 1 + log(tf) scaling to dampen repetitive words.
        token_pattern: Regex pattern matching standard words and special <TAG> tokens.

    Returns:
        Configured, un-fitted TfidfVectorizer.
    """
    return TfidfVectorizer(
        token_pattern=token_pattern,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
        max_features=max_features,
        lowercase=True,
    )


def fit_tfidf_vectorizer(
    texts: Iterable[str],
    vectorizer: Optional[TfidfVectorizer] = None,
    **kwargs,
) -> TfidfVectorizer:
    """Fit a TfidfVectorizer on a collection of preprocessed text documents.

    Args:
        texts: Iterable of preprocessed string documents.
        vectorizer: Optional existing vectorizer instance.
        **kwargs: Arguments passed to build_tfidf_vectorizer if vectorizer is None.

    Returns:
        Fitted TfidfVectorizer.
    """
    if vectorizer is None:
        vectorizer = build_tfidf_vectorizer(**kwargs)

    vectorizer.fit(texts)
    return vectorizer

