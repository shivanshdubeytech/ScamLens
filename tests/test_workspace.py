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


def test_architecture_documentation_contracts():
    """Verify that docs/ARCHITECTURE.md exists and specifies required endpoints and schemas."""
    project_root = Path(__file__).resolve().parent.parent
    arch_path = project_root / "docs" / "ARCHITECTURE.md"

    assert arch_path.exists(), "docs/ARCHITECTURE.md must exist"

    content = arch_path.read_text(encoding="utf-8")

    required_sections = [
        "POST /api/predict",
        "GET /api/health",
        "suspicious_words",
        "confidence",
        "Zero-Persistence Policy",
    ]

    for section in required_sections:
        assert section in content, f"Missing required specification in ARCHITECTURE.md: {section}"


def test_frontend_scaffold_files_exist():
    """Verify that React + Vite + Tailwind frontend files exist in web/."""
    project_root = Path(__file__).resolve().parent.parent
    web_dir = project_root / "web"

    required_files = [
        "package.json",
        "vite.config.js",
        "index.html",
        "src/main.jsx",
        "src/index.css",
        "src/App.jsx",
        "src/lib/utils.js",
        "src/lib/highlight.js",
        "src/lib/api.js",
        "src/data/examples.js",
        "src/components/MessageForm.jsx",
        "src/components/ExamplePresets.jsx",
        "src/components/ResultCard.jsx",
        "src/components/AboutSection.jsx",
        ".env.example",
    ]
    for rel_file in required_files:
        file_path = web_dir / rel_file
        assert file_path.exists(), f"Missing frontend scaffold file: web/{rel_file}"

