from pathlib import Path
import numpy as np
from src.models.embeddings import (
    DEFAULT_EMBEDDING_MODEL_NAME,
    DEFAULT_EMBEDDING_PIPELINE_PATH,
    SentenceEmbedder,
    build_embedding_pipeline,
    evaluate_embedding_model,
    load_embedding_model,
)
from src.models.evaluate import DEFAULT_TEST_PATH


def test_build_embedding_pipeline_structure():
    """Verify that the embedding pipeline contains embedder and classifier stages."""
    pipeline = build_embedding_pipeline()
    step_names = [name for name, _ in pipeline.steps]
    assert step_names == ["embedder", "classifier"]
    assert pipeline.named_steps["embedder"].model_name == DEFAULT_EMBEDDING_MODEL_NAME


def test_sentence_embedder_output_shape():
    """Verify that SentenceEmbedder transforms strings into 384-dim dense numpy vectors."""
    embedder = SentenceEmbedder()
    vectors = embedder.transform(["Update KYC immediately", "Your parcel has arrived"])

    assert isinstance(vectors, np.ndarray)
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32


def test_load_and_predict_embedding_model():
    """Verify loading serialized embedding pipeline and predicting English and Hinglish texts."""
    assert DEFAULT_EMBEDDING_PIPELINE_PATH.exists(), (
        f"Missing embedding model at {DEFAULT_EMBEDDING_PIPELINE_PATH}"
    )
    pipeline = load_embedding_model()
    assert set(pipeline.classes_) == {"safe", "scam"}

    scam_en = "Dear customer your SBI account is blocked. Update KYC immediately at http://bit.ly/sbi-pan"
    scam_hinglish = "Bijli bill update nahi hua. Raat 9:30 baje connection cut ho jayega. Call 9876543210"
    safe_msg = "Your Amazon package with order 402-1928374 is out for delivery today."

    preds = pipeline.predict([scam_en, scam_hinglish, safe_msg])
    probs = pipeline.predict_proba([scam_en, scam_hinglish, safe_msg])
    scam_idx = list(pipeline.classes_).index("scam")

    assert preds[0] == "scam" and probs[0][scam_idx] > 0.50
    assert preds[1] == "scam" and probs[1][scam_idx] > 0.50
    assert preds[2] == "safe" and probs[2][scam_idx] < 0.50


def test_embedding_model_meets_test_targets():
    """Verify that the embedding comparison model achieves >=90% recall and >=90% precision on test.csv."""
    results = evaluate_embedding_model(test_path=DEFAULT_TEST_PATH)

    assert results["recall"] >= 0.90, f"Embedding recall below target: {results['recall']:.2%}"
    assert results["precision"] >= 0.90, f"Embedding precision below target: {results['precision']:.2%}"
    assert results["roc_auc"] >= 0.95
