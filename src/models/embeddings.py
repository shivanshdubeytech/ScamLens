"""Comparison classification model using Sentence Transformer embeddings + Logistic Regression."""

from pathlib import Path
from typing import Any, Dict, Optional
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.embedder import DEFAULT_EMBEDDING_MODEL_NAME, SentenceEmbedder
from src.models.baseline import DEFAULT_SCAM_THRESHOLD, DEFAULT_TRAIN_PATH
from src.models.evaluate import DEFAULT_TEST_PATH, evaluate_model, format_evaluation_report

DEFAULT_EMBEDDING_PIPELINE_PATH = (
    Path(__file__).resolve().parent.parent.parent / "models" / "embedding_classifier.pkl"
)


def build_embedding_pipeline(
    model_name: str = DEFAULT_EMBEDDING_MODEL_NAME,
    C: float = 5.0,
    class_weight: Optional[str] = None,
    random_state: int = 42,
) -> Pipeline:
    """Build an end-to-end scikit-learn Pipeline using Sentence Embeddings + Logistic Regression."""
    return Pipeline([
        ("embedder", SentenceEmbedder(model_name=model_name)),
        (
            "classifier",
            LogisticRegression(
                C=C,
                class_weight=class_weight,
                solver="lbfgs",
                max_iter=1000,
                random_state=random_state,
            ),
        ),
    ])


def train_embedding_model(
    train_path: Path = DEFAULT_TRAIN_PATH,
    model_output_path: Optional[Path] = DEFAULT_EMBEDDING_PIPELINE_PATH,
    model_name: str = DEFAULT_EMBEDDING_MODEL_NAME,
    C: float = 5.0,
) -> Pipeline:
    """Train the embedding comparison pipeline on processed training data and serialize to disk."""
    train_path = Path(train_path)
    if not train_path.exists():
        raise FileNotFoundError(f"Training dataset not found at {train_path}")

    df_train = pd.read_csv(train_path, dtype=str, keep_default_na=False)
    pipeline = build_embedding_pipeline(model_name=model_name, C=C)
    pipeline.fit(df_train["text"], df_train["label"])

    if model_output_path is not None:
        model_output_path = Path(model_output_path)
        model_output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, model_output_path)

    return pipeline


def load_embedding_model(model_path: Path = DEFAULT_EMBEDDING_PIPELINE_PATH) -> Pipeline:
    """Load a serialized embedding classification pipeline from disk."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Embedding model file not found at {model_path}. Run training first.")
    return joblib.load(model_path)


def evaluate_embedding_model(
    pipeline: Optional[Pipeline] = None,
    test_path: Path = DEFAULT_TEST_PATH,
    threshold: float = DEFAULT_SCAM_THRESHOLD,
) -> Dict[str, Any]:
    """Evaluate the embedding pipeline using the standard ScamLens evaluation suite."""
    if pipeline is None:
        pipeline = load_embedding_model()
    return evaluate_model(pipeline=pipeline, test_path=test_path, threshold=threshold)


if __name__ == "__main__":
    trained_pipeline = train_embedding_model()
    print(f"Embedding pipeline trained and saved to {DEFAULT_EMBEDDING_PIPELINE_PATH}")
    metrics = evaluate_embedding_model(trained_pipeline)
    print(format_evaluation_report(metrics))
