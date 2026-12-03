from src.models.benchmark import format_benchmark_markdown, run_benchmark


def test_run_benchmark_returns_both_models():
    """Verify benchmark returns complete records for both baseline and embedding models."""
    rows = run_benchmark()
    assert len(rows) == 2

    required_keys = [
        "model",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "hinglish_error_rate",
        "hinglish_errors",
        "hinglish_total",
        "latency_ms",
        "size_mb",
        "explainability",
    ]
    for row in rows:
        for key in required_keys:
            assert key in row, f"Missing key {key} in benchmark row"
        assert row["precision"] >= 0.90
        assert row["recall"] >= 0.90
        assert row["latency_ms"] > 0.0
        assert row["size_mb"] > 0.0


def test_format_benchmark_markdown_table():
    """Verify benchmark markdown renderer formats a valid GitHub-flavored table."""
    rows = run_benchmark()
    md = format_benchmark_markdown(rows)

    assert "| Model |" in md
    assert "TF-IDF + Logistic Regression (Baseline)" in md
    assert "all-MiniLM-L6-v2 + Logistic Regression" in md
    assert "Native (word weights)" in md
