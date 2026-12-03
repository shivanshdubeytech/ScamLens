"""Pydantic request and response schemas for the ScamLens REST API."""

from typing import List, Literal
from pydantic import BaseModel, Field, field_validator

MAX_MESSAGE_LENGTH = 1000


class PredictRequest(BaseModel):
    """Request payload for scam prediction."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_MESSAGE_LENGTH,
        description="Raw SMS or WhatsApp message text to analyze (1 to 1,000 characters).",
        examples=["Dear customer your SBI account is blocked. Update KYC immediately at http://bit.ly/sbi-pan"],
    )

    @field_validator("text")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        """Reject whitespace-only inputs without altering character offsets of valid text."""
        if not value.strip():
            raise ValueError("Text message cannot be empty or whitespace only.")
        return value


class SuspiciousWord(BaseModel):
    """Single highlighted token or phrase contributing to a scam verdict."""

    word: str = Field(..., description="Exact substring from the input message.")
    weight: float = Field(..., gt=0.0, description="Positive contribution weight toward scam prediction.")
    start: int = Field(..., ge=0, description="Inclusive start character index in the input text.")
    end: int = Field(..., gt=0, description="Exclusive end character index in the input text.")


class PredictResponse(BaseModel):
    """Structured prediction and explanation response."""

    label: Literal["Scam", "Safe"] = Field(..., description="Predicted message classification.")
    is_scam: bool = Field(..., description="Boolean flag indicating whether the message is a scam.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Predicted scam probability in [0.0, 1.0].")
    suspicious_words: List[SuspiciousWord] = Field(
        default_factory=list,
        description="Top non-overlapping suspicious words/phrases with raw character spans.",
    )
    processing_time_ms: float = Field(..., ge=0.0, description="Server inference duration in milliseconds.")


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: Literal["healthy", "degraded"] = Field(..., description="Service operational status.")
    model_loaded: bool = Field(..., description="Whether the ML pipeline is loaded and ready.")
    version: str = Field(..., description="API semantic version.")
