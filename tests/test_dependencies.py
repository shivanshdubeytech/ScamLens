def test_core_ml_dependencies_importable():
    """Verify that all core machine learning libraries import cleanly."""
    import numpy as np
    import pandas as pd
    import sklearn
    import joblib

    assert np.__version__ is not None
    assert pd.__version__ is not None
    assert sklearn.__version__ is not None
    assert joblib.__version__ is not None


def test_api_dependencies_importable():
    """Verify that FastAPI, Uvicorn, Pydantic, and HTTPX import cleanly."""
    import fastapi
    import uvicorn
    import pydantic
    import httpx

    assert fastapi.__version__ is not None
    assert uvicorn.__version__ is not None
    assert pydantic.__version__ is not None
    assert httpx.__version__ is not None

