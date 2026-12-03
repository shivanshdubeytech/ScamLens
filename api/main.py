"""FastAPI application entrypoint and endpoint definitions for ScamLens."""

import os
import time
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import HealthResponse, PredictRequest, PredictResponse

APP_VERSION = "0.1.0"

app = FastAPI(
    title="ScamLens API",
    description="Explainable ML REST API for detecting Indian English and Hinglish SMS/WhatsApp scams.",
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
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


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service health and model readiness status."""
    return HealthResponse(
        status="healthy",
        model_loaded=False,  # ML pipeline integration handled in Task M5.2
        version=APP_VERSION,
    )


@app.post("/api/predict", response_model=PredictResponse, tags=["Prediction"])
def predict_message(payload: PredictRequest) -> PredictResponse:
    """Validate input text and return scam prediction with highlighted suspicious words."""
    start_time = time.perf_counter()
    # Endpoint contract stub; real inference & explainer wired in Task M5.2
    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    return PredictResponse(
        label="Safe",
        is_scam=False,
        confidence=0.0,
        suspicious_words=[],
        processing_time_ms=elapsed_ms,
    )
