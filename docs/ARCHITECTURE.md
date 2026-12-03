# ScamLens: System Architecture & Data Flow

This document outlines the high-level architecture, subsystem boundaries, data flow, API contracts, and privacy guarantees for ScamLens.

---

## 1. System Overview

ScamLens follows a decoupled, API-first architecture composed of three main layers:
1. **Frontend Presentation Layer (React + Vite + Tailwind CSS):** Browser-based client that allows users to type or paste messages, select preset examples, and view predictions with color-coded suspicious token highlights.
2. **Backend Application Layer (FastAPI):** High-performance asynchronous REST API that handles request validation, rate limiting, and serves predictions without retaining or logging user text.
3. **Machine Learning & Inference Layer (scikit-learn):** Text preprocessing, TF-IDF vectorization, logistic regression classification, and local feature attribution (word highlighter).

---

## 2. High-Level Architecture Diagram

```mermaid
flowchart TD
    User([User / Browser])
    
    subgraph Frontend ["Frontend (React / Vite)"]
        UI[Input Form & Presets]
        Highlighter[Text Highlighting & Confidence Gauge]
    end

    subgraph Backend ["Backend (FastAPI)"]
        Router["/api/predict Endpoint"]
        Validator[Pydantic Input Validator]
    end

    subgraph MLLayer ["ML Inference Engine"]
        Preprocessor[Regex & Text Normalizer]
        Vectorizer[TF-IDF Vectorizer]
        Classifier[Logistic Regression Classifier]
        Explainer[Feature Attribution Explainer]
    end

    User -->|Pastes message| UI
    UI -->|POST /api/predict| Router
    Router --> Validator
    Validator --> Preprocessor
    Preprocessor --> Vectorizer
    Vectorizer --> Classifier
    Classifier -->|Scam Probability| Explainer
    Explainer -->|Suspicious tokens & weights| Router
    Router -->|JSON Response| Highlighter
    Highlighter -->|Visual verdict & highlights| User
```

---

## 3. Sequence Diagram (Prediction Request Lifecycle)

```mermaid
sequenceDiagram
    autonumber
    actor User as User
    participant Web as React Frontend
    participant API as FastAPI Backend
    participant ML as ML Inference Engine

    User->>Web: Inputs/pastes SMS or WhatsApp text
    Web->>Web: Client-side validation (1 <= length <= 1000 chars)
    Web->>API: POST /api/predict { "text": "..." }
    API->>API: Validate schema with Pydantic
    API->>ML: Run predict_and_explain(text)
    ML->>ML: Normalize URLs, amounts, phone numbers
    ML->>ML: Compute TF-IDF sparse vector
    ML->>ML: Compute probability & classify (Scam / Safe)
    ML->>ML: Extract suspicious token coefficients & offsets
    ML-->>API: Return PredictionResult
    API-->>Web: HTTP 200 OK with JSON payload
    Web-->>User: Display verdict badge & highlight suspicious words
```

---

## 4. API Data Contracts

### 4.1 Health Check Endpoint
- **URL:** `GET /api/health`
- **Description:** Verifies service uptime and model loading status.
- **Response (`200 OK`):**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "version": "0.1.0"
}
```

---

### 4.2 Prediction Endpoint
- **URL:** `POST /api/predict`
- **Description:** Analyzes a single message and returns label, probability, and suspicious tokens.
- **Request Headers:** `Content-Type: application/json`

#### Request Payload:
```json
{
  "text": "Dear customer your SBI account is blocked. Update KYC immediately at http://bit.ly/sbi-kyc"
}
```

| Field | Type | Required | Constraints | Description |
|-------|------|----------|-------------|-------------|
| `text` | string | Yes | Min: 1 char, Max: 1000 chars | Raw SMS or WhatsApp text |

#### Success Response (`200 OK`):
```json
{
  "label": "Scam",
  "is_scam": true,
  "confidence": 0.965,
  "suspicious_words": [
    {
      "word": "kyc",
      "weight": 2.41,
      "start": 57,
      "end": 60
    },
    {
      "word": "blocked",
      "weight": 1.95,
      "start": 35,
      "end": 42
    },
    {
      "word": "immediately",
      "weight": 1.83,
      "start": 61,
      "end": 72
    }
  ],
  "processing_time_ms": 14.2
}
```

#### Error Response (`422 Unprocessable Entity` - Validation Failure):
```json
{
  "detail": [
    {
      "loc": ["body", "text"],
      "msg": "Text message cannot be empty or exceed 1000 characters",
      "type": "value_error"
    }
  ]
}
```

---

## 5. Security & Privacy Blueprint (NFR2)

1. **Zero-Persistence Policy:**
   - Raw user messages submitted to `/api/predict` are processed purely in-memory.
   - User inputs are never written to disk, databases, or third-party analytical pipelines.
2. **Access Log Sanitization:**
   - FastAPI server logs only record HTTP method, path (`POST /api/predict`), status code, and latency.
   - Request bodies are strictly excluded from logging formatters.
3. **DoS Prevention (FR1):**
   - Inputs exceeding 1,000 characters are rejected at the edge before preprocessing to prevent resource exhaustion.

---

## 6. Implemented Backend Modules (M5.1)
- **`api/schemas.py`:** Defines Pydantic v2 models `PredictRequest` (1–1,000 non-whitespace chars without mutating valid offsets), `SuspiciousWord`, `PredictResponse`, and `HealthResponse`.
- **`api/main.py`:** Initializes the `FastAPI` instance with OpenAPI 3.1 docs (`/docs`, `/openapi.json`), CORS middleware (`CORS_ORIGINS` env var), `GET /api/health`, and `POST /api/predict`.

