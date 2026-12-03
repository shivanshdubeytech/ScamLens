from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_all_planned_documentation_files_exist_and_non_empty():
    """Verify every document listed in docs/SYNOPSIS.md Section 11 exists and has content."""
    planned_docs = [
        "README.md",
        "LEARNING.md",
        "docs/SYNOPSIS.md",
        "docs/TASKS.md",
        "docs/ARCHITECTURE.md",
        "docs/DATASET.md",
        "docs/MODEL_CARD.md",
        "docs/DECISIONS.md",
    ]
    for rel_path in planned_docs:
        doc_path = PROJECT_ROOT / rel_path
        assert doc_path.exists(), f"Missing planned documentation file: {rel_path}"
        content = doc_path.read_text(encoding="utf-8").strip()
        assert len(content) > 100, f"Documentation file looks unexpectedly empty: {rel_path}"


def test_readme_covers_fresh_clone_quickstart_and_docs_index():
    """Verify README.md guides a fresh clone through model training, serving, and testing."""
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

    required_snippets = [
        "pip install -r requirements.txt",
        "python -m src.models.baseline",
        "uvicorn api.main:app",
        "npm run dev",
        "docs/MODEL_CARD.md",
        "docs/DATASET.md",
        "docs/DECISIONS.md",
        "docs/ARCHITECTURE.md",
        "LEARNING.md",
    ]
    for snippet in required_snippets:
        assert snippet in readme, f"README.md missing fresh-clone or doc-index reference: {snippet}"


def test_decisions_log_covers_full_adr_history():
    """Verify docs/DECISIONS.md contains ADRs 001 through 013."""
    decisions = (PROJECT_ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    for idx in range(1, 14):
        adr_tag = f"## ADR {idx:03d}:"
        assert adr_tag in decisions, f"Missing {adr_tag} in docs/DECISIONS.md"
