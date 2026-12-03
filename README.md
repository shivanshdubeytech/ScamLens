# ScamLens: Indian Scam Message Detector

ScamLens is an explainable machine learning web application that detects Indian SMS and WhatsApp scams (English and Hinglish) such as fake KYC alerts, electricity disconnection notices, and UPI refund fraud, highlighting the specific suspicious words and phrases.

## Architecture & Layout
- `src/`: Core Python machine learning and text processing modules.
- `data/raw/`: Immutable raw datasets (UCI SMS Spam & Indian scam dataset).
- `data/processed/`: Train, test, and challenge evaluation splits.
- `models/`: Trained model binaries and vectorizers (gitignored).
- `notebooks/`: Exploratory data analysis and model prototyping.
- `api/`: FastAPI REST backend for inference and explanation.
- `web/`: React + Vite + Tailwind CSS frontend interface.
- `tests/`: Automated test suites for data pipeline, model, and API.
- `docs/`: Technical documentation, synopsis, decision logs, and model card.

## Installation & Setup
```bash
# Clone the repository
git clone <repo-url>
cd ScamLens

# Install pinned dependencies
pip install -r requirements.txt

# Run automated test suite
pytest

# Start FastAPI backend locally (Swagger UI at http://127.0.0.1:8000/docs)
uvicorn api.main:app --reload

# Start React frontend locally (http://localhost:5173)
cd web
npm install
npm run dev
```
- Features a controlled 1,000-character message composer with live character counter and 4 clickable Indian scam/safe preset example cards.
- Displays verdict badge (`Scam`/`Safe`), risk confidence bar, and inline highlighted suspicious words with weight tooltips.
- Connects to FastAPI via `VITE_API_URL` (`web/.env.example`) with timeout, loading skeleton, and dismissible network/validation error alerts.

## Model Comparison & Benchmark Results
Both models were benchmarked identically on the independent 1,075-sample test set (`data/processed/test.csv`) at threshold $\tau = 0.50$:

| Model | Test Precision | Test Recall | F1-Score | ROC-AUC | Hinglish Error Rate | Latency (ms/msg) | Footprint (MB) | Word Explainability |
|-------|----------------|-------------|----------|---------|---------------------|------------------|----------------|---------------------|
| **TF-IDF + Logistic Regression (Production)** | **94.41%** | **95.60%** | **0.9500** | **0.9943** | **15.0% (3/20)** | **2.32 ms** | **0.43 MB** | **Native (word weights)** |
| `all-MiniLM-L6-v2` + Logistic Regression | 94.16% | 91.19% | 0.9265 | 0.9930 | 25.0% (5/20) | 24.88 ms | 86.70 MB | Indirect (perturbation) |

**Why TF-IDF + Logistic Regression wins for production:** Higher scam recall (95.60% vs. 91.19%), fewer Hinglish errors (15% vs. 25%), ~10x faster CPU inference (2.32 ms), a tiny 0.43 MB deployable footprint without PyTorch overhead, and native word-level weights for transparent suspicious-word highlighting.

## API Endpoints & Verification
- `GET /api/health` — Returns service status (`"healthy"` / `"degraded"`) and model readiness.
- `POST /api/predict` — Accepts `{"text": "..."}` (1–1,000 chars), returns `"Scam"`/`"Safe"`, confidence score, highlighted `suspicious_words` spans, and latency in ms.
- Run API integration & latency tests (`< 1000 ms` NFR1 & zero-logging NFR2):
  ```bash
  pytest tests/test_api.py
  ```

## Deployment (Backend Container)
The FastAPI backend is packaged for Docker deployment (`Dockerfile`, `.dockerignore`, and slim `requirements-api.txt` without PyTorch bloat):

```bash
# Build and run locally with Docker
docker build -t scamlens-api .
docker run -p 7860:7860 -e CORS_ORIGINS="http://localhost:5173" scamlens-api

# Verify live endpoints
curl https://<your-backend-host>/api/health
curl -X POST https://<your-backend-host>/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Dear customer your SBI account is blocked. Update KYC immediately at http://bit.ly/sbi-pan"}'
```
- **Hugging Face Spaces (Docker SDK):** Create a Docker Space, push the repository, and set `CORS_ORIGINS` to your deployed frontend URL (port `7860` is exposed by default).

## Deployment (Frontend on Vercel)
The React frontend includes [`web/vercel.json`](web/vercel.json) with Vite build settings, SPA rewrite, and `Referrer-Policy: no-referrer`:
1. Import this repository in Vercel and set **Root Directory** to `web`.
2. Add environment variable `VITE_API_URL=https://<your-backend-host>` (e.g., your Hugging Face Space URL).
3. Deploy, then add your live Vercel `https://<your-app>.vercel.app` origin to the backend `CORS_ORIGINS` environment variable.

## Status
- **Current Milestone:** M6 Completed (React + Vite + Tailwind Frontend Connected to FastAPI)

