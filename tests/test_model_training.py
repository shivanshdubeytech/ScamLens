from pathlib import Path
import numpy as np
from src.models.baseline import (
    DEFAULT_MODEL_PATH,
    build_baseline_pipeline,
    load_baseline_model,
    train_baseline_model,
)


def test_build_baseline_pipeline_structure():
    """Verify that the baseline pipeline contains all three required stages."""
    pipeline = build_baseline_pipeline()
    step_names = [name for name, _ in pipeline.steps]
    assert step_names == ["preprocess", "tfidf", "classifier"]


def test_load_serialized_baseline_model():
    """Verify that the default serialized model file exists and loads cleanly."""
    assert DEFAULT_MODEL_PATH.exists(), f"Model file missing at {DEFAULT_MODEL_PATH}"
    pipeline = load_baseline_model(DEFAULT_MODEL_PATH)

    assert hasattr(pipeline, "classes_")
    assert set(pipeline.classes_) == {"safe", "scam"}


def test_baseline_model_predict_on_raw_strings():
    """Verify that the model accurately predicts English scams and genuine alerts."""
    pipeline = load_baseline_model()

    scam_msg = "Dear customer your SBI account is blocked. Update KYC immediately at http://bit.ly/sbi-pan"
    safe_msg = "Your Amazon order 402-9182374 containing Puma Running Shoes is out for delivery today."

    preds = pipeline.predict([scam_msg, safe_msg])
    probs = pipeline.predict_proba([scam_msg, safe_msg])

    scam_idx = list(pipeline.classes_).index("scam")

    assert preds[0] == "scam", f"Expected scam prediction, got {preds[0]}"
    assert probs[0][scam_idx] > 0.70, f"Expected high scam probability, got {probs[0][scam_idx]}"

    assert preds[1] == "safe", f"Expected safe prediction, got {preds[1]}"
    assert probs[1][scam_idx] < 0.50, f"Expected safe probability, got {probs[1][scam_idx]}"


def test_baseline_model_predict_hinglish_scam():
    """Verify that the model detects Hinglish electricity cutoff threats."""
    pipeline = load_baseline_model()

    hinglish_scam = "Bijli bill update nahi hua. Raat 9:30 baje connection cut ho jayega. Call officer 9876543210"
    pred = pipeline.predict([hinglish_scam])[0]
    scam_idx = list(pipeline.classes_).index("scam")
    prob = pipeline.predict_proba([hinglish_scam])[0][scam_idx]

    assert pred == "scam", f"Expected Hinglish scam, got {pred}"
    assert prob > 0.70, f"Expected high scam probability, got {prob}"


def test_train_baseline_model_custom_path(tmp_path):
    """Verify programmatic training and serialization to a custom location."""
    temp_model_path = tmp_path / "custom_baseline.pkl"
    pipeline = train_baseline_model(model_output_path=temp_model_path)

    assert temp_model_path.exists()
    loaded_pipe = load_baseline_model(temp_model_path)
    assert set(loaded_pipe.classes_) == {"safe", "scam"}

