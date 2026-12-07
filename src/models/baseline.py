"""Baseline text classification model using Preprocessing + TF-IDF + Logistic Regression."""

from pathlib import Path
from typing import Iterable, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.preprocess import PreprocessTransformer
from src.features.vectorizer import build_tfidf_vectorizer

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "baseline_pipeline.pkl"
V2_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "scamlens_v2.0.joblib"
DEFAULT_TRAIN_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "processed" / "train.csv"
DEFAULT_SCAM_THRESHOLD = 0.50


def build_baseline_pipeline(
    C: float = 1.0,
    max_features: int = 10000,
    random_state: int = 42,
) -> Pipeline:
    """Build an end-to-end scikit-learn Pipeline for scam detection.

    Steps:
    1. 'preprocess': PreprocessTransformer (regex token normalizer)
    2. 'tfidf': TfidfVectorizer (sublinear TF, n-grams (1, 2), min_df=2)
    3. 'classifier': LogisticRegression (balanced class weights, L2 regularization)

    Args:
        C: Inverse regularization strength.
        max_features: Maximum TF-IDF vocabulary size.
        random_state: Random state for deterministic fitting.

    Returns:
        Unfitted scikit-learn Pipeline.
    """
    return Pipeline([
        ("preprocess", PreprocessTransformer()),
        (
            "tfidf",
            build_tfidf_vectorizer(
                max_features=max_features,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                C=C,
                class_weight="balanced",
                solver="lbfgs",
                max_iter=1000,
                random_state=random_state,
            ),
        ),
    ])


def train_baseline_model(
    train_path: Path = DEFAULT_TRAIN_PATH,
    model_output_path: Optional[Path] = DEFAULT_MODEL_PATH,
    C: float = 1.0,
    max_features: int = 10000,
) -> Pipeline:
    """Train the baseline pipeline on processed training data and serialize to disk.

    Args:
        train_path: Path to train.csv containing 'text' and 'label'.
        model_output_path: Path where the serialized model (.pkl) will be saved.
        C: Logistic regression inverse regularization strength.
        max_features: Maximum TF-IDF vocabulary size.

    Returns:
        Fitted scikit-learn Pipeline.
    """
    train_path = Path(train_path)
    if not train_path.exists():
        raise FileNotFoundError(f"Training dataset not found at {train_path}")

    df_train = pd.read_csv(train_path, dtype=str, keep_default_na=False)
    X_train = df_train["text"]
    y_train = df_train["label"]

    pipeline = build_baseline_pipeline(C=C, max_features=max_features)
    pipeline.fit(X_train, y_train)

    if model_output_path is not None:
        model_output_path = Path(model_output_path)
        model_output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, model_output_path)

    return pipeline


def load_baseline_model(model_path: Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load a serialized baseline pipeline from disk.

    Args:
        model_path: Path to serialized .pkl file.

    Returns:
        Loaded scikit-learn Pipeline.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}. Run training first.")
    return joblib.load(model_path)


def load_active_model() -> Pipeline:
    """Load ScamLens v2.0 artifact when available, falling back to baseline_pipeline.pkl."""
    if V2_MODEL_PATH.exists():
        return joblib.load(V2_MODEL_PATH)
    return load_baseline_model(DEFAULT_MODEL_PATH)


def predict_with_threshold(
    pipeline: Pipeline,
    texts: Iterable[str],
    threshold: float = DEFAULT_SCAM_THRESHOLD,
) -> Tuple[List[str], np.ndarray]:
    """Predict binary labels based on a custom scam probability decision threshold.

    Args:
        pipeline: Fitted scikit-learn Pipeline.
        texts: Iterable of raw message strings.
        threshold: Decision cutoff for 'scam' classification in [0.0, 1.0].

    Returns:
        Tuple of (predicted_labels, scam_probabilities).
    """
    probs = pipeline.predict_proba(texts)

    # Identify column index corresponding to 'scam'
    scam_idx = list(pipeline.classes_).index("scam")
    scam_probs = probs[:, scam_idx]

    labels = ["scam" if p >= threshold else "safe" for p in scam_probs]
    return labels, scam_probs


if __name__ == "__main__":
    pipeline = train_baseline_model()
    print(f"Baseline pipeline successfully trained and saved to {DEFAULT_MODEL_PATH}")
    print(f"Pipeline classes: {pipeline.classes_}")

