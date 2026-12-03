"""FastAPI application entrypoint, model lifecycle, privacy middleware, and inference routes."""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import time
from typing import Optional
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sklearn.pipeline import Pipeline

from api.schemas import HealthResponse, PredictRequest, PredictResponse
from src.models.baseline import load_baseline_model
from src.models.explain import predict_and_explain

APP_VERSION = "0.1.0"
INDEX_HTML_PATH = Path(__file__).resolve().parent.parent / "index.html"

logger = logging.getLogger("scamlens.api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def _load_model_safely() -> Optional[Pipeline]:
    """Attempt to load the trained baseline pipeline; return None if unavailable."""
    try:
        return load_baseline_model()
    except FileNotFoundError:
        logger.warning("Baseline model artifact not found; API running in degraded mode.")
        return None


def get_loaded_model(fastapi_app: FastAPI) -> Optional[Pipeline]:
    """Return cached pipeline from app.state, initializing lazily if lifespan was bypassed."""
    if not hasattr(fastapi_app.state, "model"):
        fastapi_app.state.model = _load_model_safely()
    return fastapi_app.state.model


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Load the ML pipeline once on startup and release cleanly on shutdown."""
    fastapi_app.state.model = _load_model_safely()
    yield
    if hasattr(fastapi_app.state, "model"):
        delattr(fastapi_app.state, "model")


app = FastAPI(
    title="ScamLens API",
    description="Explainable ML REST API for detecting Indian English and Hinglish SMS/WhatsApp scams.",
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# Configure CORS for local Vite dev server and deployed frontend
allowed_origins = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins if origin.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def privacy_safe_access_log(request: Request, call_next):
    """Log only HTTP method, path, status code, and latency—never request payloads (NFR2)."""
    start_time = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    logger.info("%s %s -> %d (%.2f ms)", request.method, request.url.path, response.status_code, elapsed_ms)
    return response


@app.exception_handler(RequestValidationError)
async def sanitized_validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return descriptive HTTP 422 errors without echoing raw user message payloads (NFR2, FR5)."""
    sanitized_errors = [
        {
            "loc": list(err.get("loc", [])),
            "msg": str(err.get("msg", "Invalid input.")),
            "type": str(err.get("type", "value_error")),
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={"detail": sanitized_errors},
    )


@app.get("/", include_in_schema=False)
def serve_frontend():
    """Serve the standalone ScamLens frontend UI when index.html is present."""
    if INDEX_HTML_PATH.exists():
        return FileResponse(INDEX_HTML_PATH, media_type="text/html")
    return {"message": "ScamLens API is running. Visit /docs for OpenAPI documentation."}


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service health and model readiness status."""
    model_ready = get_loaded_model(app) is not None
    return HealthResponse(
        status="healthy" if model_ready else "degraded",
        model_loaded=model_ready,
        version=APP_VERSION,
    )


@app.post("/api/predict", response_model=PredictResponse, tags=["Prediction"])
def predict_message(payload: PredictRequest) -> PredictResponse:
    """Classify input text and highlight top suspicious words without retaining user data."""
    model = get_loaded_model(app)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction model is currently unavailable.",
        )

    start_time = time.perf_counter()
    result = predict_and_explain(payload.text, pipeline=model)
    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    return PredictResponse(
        label=result["label"],
        is_scam=result["is_scam"],
        confidence=result["confidence"],
        suspicious_words=result["suspicious_words"],
        processing_time_ms=elapsed_ms,
    )
