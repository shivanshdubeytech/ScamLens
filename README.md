# ScamLens: Indian Scam Message Detector

**Live App:** [https://scamlens-beige-production.up.railway.app](https://scamlens-beige-production.up.railway.app) · **API Docs:** [/docs](https://scamlens-beige-production.up.railway.app/docs)

ScamLens is an explainable machine learning web application that screens English and Hinglish SMS/WhatsApp messages for Indian financial fraud including fake KYC/YONO alerts, electricity disconnection threats, UPI cashback lures, part-time job traps, and parcel customs extortion returning a **Scam / Safe** verdict, confidence score, and highlighted suspicious words without storing or logging user messages.

---

## System Architecture

```mermaid
flowchart LR
    User([User Browser]) --> UI["React + Vite + Tailwind UI<br/>(web/)"]
    UI -->|POST /api/predict| API["FastAPI Backend<br/>(api/main.py)"]
    API -->|Validate 1..1000 chars| Pipe["Preprocess + TF-IDF +<br/>Logistic Regression Pipeline"]
    Pipe -->|Scam Prob + Word Weights| Expl["Local Span Explainer<br/>(src/models/explain.py)"]
    Expl -->|JSON + Highlight Offsets| UI
```

---

## Quickstart (Fresh Clone in < 10 Minutes)

### 1. Backend & ML Setup
```bash
# Clone the repository
git clone <repo-url>
cd ScamLens

# Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt

# Train and serialize the baseline model (required on fresh clone; .pkl files are gitignored)
python -m src.models.baseline

# Start the FastAPI backend (interactive OpenAPI docs at http://127.0.0.1:8000/docs)
uvicorn api.main:app --reload
```

### 2. Frontend Setup
```bash
cd web
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.
- Features a controlled 1,000-character message composer with a live character counter and 4 clickable Indian scam/safe preset example cards.
- Displays a verdict badge (`Scam` / `Safe`), risk confidence gauge (`0–100%`), and inline highlighted suspicious words with weight tooltips.
- Connects to FastAPI via `VITE_API_URL` (see [`web/.env.example`](web/.env.example), defaulting to `http://127.0.0.1:8000`) with timeout, loading skeleton, and dismissible error alerts.

### 3. Run All Automated Tests
```bash
# Backend, ML pipeline, explainability, API privacy & latency tests
pytest

# Frontend unit tests & production bundle build
cd web
node --test src/lib/highlight.test.js src/lib/api.test.js
npm run build
```

---

## Model Comparison & Benchmark Results
Both models were trained on `data/processed/train.csv` (4,297 messages) and evaluated identically on `data/processed/test.csv` (1,075 messages) at calibrated threshold $\tau = 0.50$ (`python -m src.models.benchmark`):

| Model | Test Precision | Test Recall | F1-Score | ROC-AUC | Hinglish Error Rate | Latency (ms/msg) | Footprint (MB) | Word Explainability |
|-------|----------------|-------------|----------|---------|---------------------|------------------|----------------|---------------------|
| **TF-IDF + Logistic Regression (Production)** | **94.41%** | **95.60%** | **0.9500** | **0.9943** | **15.0% (3/20)** | **2.32 ms** | **0.43 MB** | **Native (word weights)** |
| `all-MiniLM-L6-v2` + Logistic Regression | 94.16% | 91.19% | 0.9265 | 0.9930 | 25.0% (5/20) | 24.88 ms | 86.70 MB | Indirect (perturbation) |

**Why TF-IDF + Logistic Regression wins for production:** Higher scam recall (95.60% vs. 91.19%), fewer Hinglish errors (15% vs. 25%), ~10x faster CPU inference (2.32 ms), a tiny 0.43 MB deployable footprint without PyTorch overhead, and native word-level weights for transparent suspicious-word highlighting.

---

## API Endpoints & Privacy Guarantee
- `GET /api/health` — Returns `{"status": "healthy" | "degraded", "model_loaded": bool, "version": "0.1.0"}`.
- `POST /api/predict` — Accepts `{"text": "..."}` (1–1,000 non-whitespace characters), returns `label`, `is_scam`, `confidence`, `suspicious_words` (`word`, `weight`, `start`, `end`), and `processing_time_ms`.
- **Zero-Retention Privacy (`NFR2`):** Messages are processed strictly in memory; request payloads are excluded from access logs (`--no-access-log` + sanitized middleware) and stripped from HTTP `422` validation responses.

---

## Deployment Guides

### Backend Container (Hugging Face Spaces / Render / Railway)
The FastAPI backend is packaged via [`Dockerfile`](Dockerfile), [`.dockerignore`](.dockerignore), and slim [`requirements-api.txt`](requirements-api.txt) (omitting PyTorch/`sentence-transformers`):

```bash
# Build and run locally with Docker
docker build -t scamlens-api .
docker run -p 7860:7860 -e CORS_ORIGINS="http://localhost:5173" scamlens-api

# Verify deployed endpoints
curl https://<your-backend-host>/api/health
curl -X POST https://<your-backend-host>/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Dear customer your SBI account is blocked. Update KYC immediately at http://bit.ly/sbi-pan"}'
```
- **Hugging Face Spaces (Docker SDK):** Create a Docker Space, push this repository, and set `CORS_ORIGINS` to your deployed frontend URL (port `7860` is exposed by default; `models/baseline_pipeline.pkl` is trained automatically during image build).

### Frontend Static CDN (Vercel)
The React frontend includes [`web/vercel.json`](web/vercel.json) with Vite build settings, SPA rewrite, and `Referrer-Policy: no-referrer`:
1. Import this repository in Vercel and set **Root Directory** to `web`.
2. Add environment variable `VITE_API_URL=https://<your-backend-host>`.
3. Deploy, then add your live `https://<your-app>.vercel.app` origin to the backend `CORS_ORIGINS` variable.

---

## Repository Layout & Documentation Index
- `src/`: Data ingestion, regex preprocessing, TF-IDF vectorization, baseline & embedding models, evaluation, error analysis, and explainability.
- `api/`: FastAPI REST server and Pydantic validation schemas.
- `web/`: React 19 + Vite 6 + Tailwind CSS v4 frontend.
- `notebooks/`: Exploratory and modeling notebooks (`01` through `11`).
- `tests/`: Automated unit, integration, privacy, latency, and deployment config test suites.
- **Documentation:**
  - [`docs/SYNOPSIS.md`](docs/SYNOPSIS.md) — Problem statement, scope, functional/non-functional requirements, and evaluation targets.
  - [`docs/TASKS.md`](docs/TASKS.md) — Milestone M0–M7 breakdown and completion checklist.
  - [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System diagrams, JSON API contracts, and privacy blueprint.
  - [`docs/DATASET.md`](docs/DATASET.md) — UCI + curated Indian dataset provenance, hard negatives, splits, and biases.
  - [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) — Model specifications, threshold tuning, confusion matrix, error postmortems, and comparison table.
  - [`docs/DECISIONS.md`](docs/DECISIONS.md) — Architecture Decision Records (ADR 001–013).
  - [`LEARNING.md`](LEARNING.md) — Concept notes recorded across all milestones.

## Status
- **Milestones M0–M7:** Completed and verified locally (`pytest`, `node --test`, `npm run build`). Ready for cloud deployment to Hugging Face Spaces & Vercel with your account credentials.
