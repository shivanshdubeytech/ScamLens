"""Head-to-head benchmark suite comparing Baseline (TF-IDF + LogReg) vs. Sentence Embeddings."""

from pathlib import Path
import time
from typing import Any, Dict, List
import pandas as pd
from sklearn.pipeline import Pipeline

from src.models.baseline import DEFAULT_MODEL_PATH, DEFAULT_SCAM_THRESHOLD, load_baseline_model, predict_with_threshold
from src.models.embeddings import DEFAULT_EMBEDDING_PIPELINE_PATH, load_embedding_model
from src.models.evaluate import DEFAULT_TEST_PATH, evaluate_model

INDIAN_RAW_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "indian_scam_messages.csv"


def _measure_single_message_latency_ms(pipeline: Pipeline, sample_text: str, runs: int = 20) -> float:
    """Measure average single-message prediction latency in milliseconds after warmup."""
    # Warmup call (ensures lazy models/caches are loaded before timing)
    pipeline.predict_proba([sample_text])

    start = time.perf_counter()
    for _ in range(runs):
        pipeline.predict_proba([sample_text])
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return round(elapsed_ms / runs, 2)


def _compute_hinglish_error_rate(
    pipeline: Pipeline,
    test_path: Path = DEFAULT_TEST_PATH,
    indian_raw_path: Path = INDIAN_RAW_PATH,
    threshold: float = DEFAULT_SCAM_THRESHOLD,
) -> Dict[str, Any]:
    """Compute error rate specifically on unseen Hinglish messages in the test split."""
    df_test = pd.read_csv(test_path, dtype=str, keep_default_na=False)
    df_indian = pd.read_csv(indian_raw_path, dtype=str, keep_default_na=False)

    hinglish_texts = set(df_indian[df_indian["language"] == "hinglish"]["text"].str.strip())
    df_hinglish_test = df_test[df_test["text"].str.strip().isin(hinglish_texts)].copy()

    if df_hinglish_test.empty:
        return {"total": 0, "errors": 0, "error_rate": 0.0}

    preds, _ = predict_with_threshold(pipeline, df_hinglish_test["text"], threshold=threshold)
    errors = int((pd.Series(preds).values != df_hinglish_test["label"].values).sum())
    total = len(df_hinglish_test)
    return {
        "total": total,
        "errors": errors,
        "error_rate": round(errors / total, 4),
    }


def _estimate_model_size_mb(model_path: Path, includes_transformer_encoder: bool = False) -> float:
    """Return serialized artifact size in MB (plus base transformer size if applicable)."""
    pkl_mb = model_path.stat().st_size / (1024 * 1024)
    # all-MiniLM-L6-v2 weights take ~86.7 MB on disk (safetensors/bin + tokenizer)
    if includes_transformer_encoder:
        return round(pkl_mb + 86.7, 2)
    return round(pkl_mb, 3)


def run_benchmark(
    test_path: Path = DEFAULT_TEST_PATH,
    indian_raw_path: Path = INDIAN_RAW_PATH,
    threshold: float = DEFAULT_SCAM_THRESHOLD,
) -> List[Dict[str, Any]]:
    """Run standardized comparison between TF-IDF Baseline and Sentence Embedding Classifier."""
    sample_text = "Dear customer your SBI account is blocked. Update KYC immediately at http://bit.ly/sbi-pan"

    baseline_pipe = load_baseline_model()
    embedding_pipe = load_embedding_model()

    models_spec = [
        {
            "name": "TF-IDF + Logistic Regression (Baseline)",
            "pipeline": baseline_pipe,
            "path": DEFAULT_MODEL_PATH,
            "has_encoder": False,
            "explainable": "Native (word weights)",
        },
        {
            "name": "all-MiniLM-L6-v2 + Logistic Regression",
            "pipeline": embedding_pipe,
            "path": DEFAULT_EMBEDDING_PIPELINE_PATH,
            "has_encoder": True,
            "explainable": "Indirect (requires perturbation)",
        },
    ]

    results: List[Dict[str, Any]] = []
    for spec in models_spec:
        eval_metrics = evaluate_model(pipeline=spec["pipeline"], test_path=test_path, threshold=threshold)
        hinglish_stats = _compute_hinglish_error_rate(
            pipeline=spec["pipeline"],
            test_path=test_path,
            indian_raw_path=indian_raw_path,
            threshold=threshold,
        )
        latency_ms = _measure_single_message_latency_ms(spec["pipeline"], sample_text)
        size_mb = _estimate_model_size_mb(spec["path"], includes_transformer_encoder=spec["has_encoder"])

        results.append({
            "model": spec["name"],
            "precision": eval_metrics["precision"],
            "recall": eval_metrics["recall"],
            "f1": eval_metrics["f1"],
            "roc_auc": eval_metrics["roc_auc"],
            "hinglish_error_rate": hinglish_stats["error_rate"],
            "hinglish_errors": hinglish_stats["errors"],
            "hinglish_total": hinglish_stats["total"],
            "latency_ms": latency_ms,
            "size_mb": size_mb,
            "explainability": spec["explainable"],
        })

    return results


def format_benchmark_markdown(rows: List[Dict[str, Any]]) -> str:
    """Render benchmark metrics as a formatted Markdown comparison table."""
    lines = [
        "| Model | Test Precision | Test Recall | F1-Score | ROC-AUC | Hinglish Error Rate | Latency (ms/msg) | Footprint (MB) | Word Explainability |",
        "|-------|----------------|-------------|----------|---------|---------------------|------------------|----------------|---------------------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} "
            f"| {r['precision'] * 100:.2f}% "
            f"| {r['recall'] * 100:.2f}% "
            f"| {r['f1']:.4f} "
            f"| {r['roc_auc']:.4f} "
            f"| {r['hinglish_error_rate'] * 100:.1f}% ({r['hinglish_errors']}/{r['hinglish_total']}) "
            f"| {r['latency_ms']:.2f} ms "
            f"| {r['size_mb']:.2f} MB "
            f"| {r['explainability']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    benchmark_rows = run_benchmark()
    print(format_benchmark_markdown(benchmark_rows))
