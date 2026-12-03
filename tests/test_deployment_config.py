from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_requirements_api_is_slim_and_complete():
    """Verify requirements-api.txt has serving dependencies and excludes PyTorch bloat."""
    req_path = PROJECT_ROOT / "requirements-api.txt"
    assert req_path.exists(), "Missing requirements-api.txt"

    lines = [
        line.strip().lower()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    package_blob = "\n".join(lines)
    for pkg in ["fastapi", "uvicorn", "pydantic", "scikit-learn", "pandas", "numpy", "joblib"]:
        assert pkg in package_blob, f"Missing required runtime package in requirements-api.txt: {pkg}"

    assert "torch" not in package_blob
    assert "sentence-transformers" not in package_blob


def test_dockerfile_production_best_practices():
    """Verify Dockerfile trains baseline model, uses non-root UID 1000, and disables access logs."""
    dockerfile = PROJECT_ROOT / "Dockerfile"
    assert dockerfile.exists(), "Missing Dockerfile"

    content = dockerfile.read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in content
    assert "requirements-api.txt" in content
    assert "python -m src.models.baseline" in content
    assert "useradd -m -u 1000 user" in content
    assert "USER user" in content
    assert "uvicorn api.main:app" in content
    assert "--no-access-log" in content


def test_dockerignore_excludes_non_api_assets():
    """Verify .dockerignore keeps frontend, notebooks, and local binaries out of image context."""
    dockerignore = PROJECT_ROOT / ".dockerignore"
    assert dockerignore.exists(), "Missing .dockerignore"

    content = dockerignore.read_text(encoding="utf-8")
    for pattern in ["web/", "notebooks/", ".git/", "models/*.pkl", "data/raw/"]:
        assert pattern in content, f"Missing .dockerignore pattern: {pattern}"
