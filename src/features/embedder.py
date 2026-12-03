"""Sentence Transformer embedding transformer for scikit-learn pipelines."""

from typing import Any, Dict, Iterable, List
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

DEFAULT_EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Process-level encoder cache to avoid reloading transformer weights on repeated inference
_ENCODER_CACHE: Dict[str, Any] = {}


def get_sentence_transformer(model_name: str):
    """Lazily load and cache a SentenceTransformer model by name."""
    if model_name not in _ENCODER_CACHE:
        from sentence_transformers import SentenceTransformer

        _ENCODER_CACHE[model_name] = SentenceTransformer(model_name)
    return _ENCODER_CACHE[model_name]


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    """Scikit-Learn compatible transformer that encodes text into dense sentence embeddings."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL_NAME, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size

    def fit(self, X: Iterable[str], y: None = None):
        """Fit method (stateless feature extractor)."""
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        """Encode input texts into a dense 2D numpy embedding matrix."""
        texts: List[str] = ["" if item is None else str(item) for item in X]
        encoder = get_sentence_transformer(self.model_name)
        embeddings = encoder.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)
