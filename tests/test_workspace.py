from pathlib import Path


def test_core_directories_exist():
    """Verify that all required project directories exist."""
    project_root = Path(__file__).resolve().parent.parent

    required_dirs = [
        "src",
        "data/raw",
        "data/processed",
        "models",
        "notebooks",
        "tests",
        "api",
        "web",
        "docs",
    ]

    for rel_dir in required_dirs:
        dir_path = project_root / rel_dir
        assert dir_path.exists(), f"Missing required directory: {rel_dir}"
        assert dir_path.is_dir(), f"Path is not a directory: {rel_dir}"


def test_gitignore_contains_critical_patterns():
    """Verify that .gitignore excludes virtualenvs, pycache, and model binaries."""
    project_root = Path(__file__).resolve().parent.parent
    gitignore_path = project_root / ".gitignore"

    assert gitignore_path.exists(), ".gitignore file must exist"

    content = gitignore_path.read_text(encoding="utf-8")

    critical_patterns = [
        "__pycache__/",
        ".venv/",
        "models/*.pkl",
        "node_modules/",
    ]

    for pattern in critical_patterns:
        assert pattern in content, f"Missing critical .gitignore pattern: {pattern}"

