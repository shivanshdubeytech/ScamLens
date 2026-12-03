# ScamLens: Task Breakdown & Roadmap (M0 to M7)

This document breaks down the ScamLens project into manageable, focused tasks (30–90 minutes each). Every task includes explicit completion criteria ("Done when"), educational concepts to master, and the documentation files to update.

---

## Milestone M0: Project Scaffolding, Governance & Task Planning

### Task M0.1: Git Repository & Workspace Setup [COMPLETED]
- **Description:** Initialize git repository, configure `.gitignore` for Python, Node.js, virtual environments, data caches, and model artifacts, and establish base directory structures (`src/`, `data/raw/`, `data/processed/`, `notebooks/`, `tests/`, `api/`, `web/`).
- **Done when:** `git status` runs cleanly, ignored files (e.g. `.venv/`, `node_modules/`, `*.pkl`) do not appear in untracked files, and all core directory folders exist.
- **Concepts learned:** Git workflow best practices, Python virtual environments (`venv`/`uv`), clean project modularization.
- **Docs to update:** `README.md`, `docs/DECISIONS.md`.

### Task M0.2: Dependency & Tooling Specification [COMPLETED]
- **Description:** Define dependency files for Python (`requirements.txt` or `pyproject.toml`) and create linting/formatting configuration (`ruff` or `flake8`/`black`, `pytest`).
- **Done when:** `pip install -r requirements.txt` (or equivalent) installs scikit-learn, pandas, numpy, fastapi, pytest cleanly in an isolated virtual environment, and `pytest` runs without configuration errors.
- **Concepts learned:** Python packaging, dependency pinning, reproducible dev environments.
- **Docs to update:** `README.md`, `LEARNING.md`.

### Task M0.3: Architectural Blueprint Draft [COMPLETED]
- **Description:** Create `docs/ARCHITECTURE.md` specifying data flow from raw input to web UI, FastAPI endpoint, preprocessing pipeline, model inference, and explainability output.
- **Done when:** `docs/ARCHITECTURE.md` contains a clear diagram/flowchart and defines payload formats between Frontend, Backend, and ML inference components.
- **Concepts learned:** System design for ML serving, decoupled frontend-backend architecture.
- **Docs to update:** `docs/ARCHITECTURE.md`, `docs/DECISIONS.md`.

---

## Milestone M1: Data Collection, Annotation & Preprocessing

### Task M1.1: Ingestion of Public UCI SMS Spam Dataset [COMPLETED]
- **Description:** Download and parse the raw UCI SMS Spam dataset into a clean pandas DataFrame, standardizing column names to `text` and `label` (`scam` / `safe`).
- **Done when:** A script or notebook downloads and loads the UCI dataset, reports class distribution, and outputs a clean parquet/CSV file in `data/raw/` with verified row counts (~5,572 records).
- **Concepts learned:** Data ingestion, exploratory data analysis (EDA), class imbalance analysis.
- **Docs to update:** `docs/DATASET.md`, `LEARNING.md`.

### Task M1.2: Curation & Labelling of Indian-Context Messages [COMPLETED]
- **Description:** Collect/write at least 150 Indian-context scam messages (fake KYC update, electricity disconnection, lottery/Kaun Banega Crorepati, UPI QR refund, part-time Telegram job, fake parcel customs) and at least 50 genuine Indian alerts (real bank debit OTPs, courier tracking, utility bills) in English and Hinglish.
- **Done when:** `data/raw/indian_scam_messages.csv` contains at least 200 validated rows with columns: `text`, `label`, `category`, and `language` (en/hinglish), manually verified for labeling consistency.
- **Concepts learned:** Data annotation guidelines, domain-specific threat patterns, handling code-mixed text (Hinglish).
- **Docs to update:** `docs/DATASET.md`, `docs/DECISIONS.md`.

### Task M1.3: Data Merging & Train/Test/Hold-Out Splitting [COMPLETED]
- **Description:** Combine datasets, perform deduplication, and split data into Train (80%), Test (20%), and extract an independent untouched 30-message Challenge/Hold-out set (including tricky genuine bank OTPs and novel scam templates).
- **Done when:** `data/processed/train.csv`, `test.csv`, and `holdout_challenge.csv` exist; train/test stratification preserves label balance; and no data leakage exists between splits.
- **Concepts learned:** Stratified splitting, data leakage pitfalls, hold-out evaluation strategies.
- **Docs to update:** `docs/DATASET.md`, `LEARNING.md`.

### Task M1.4: Text Preprocessing Pipeline [COMPLETED]
- **Description:** Implement cleaning functions: lowercasing, URL tokenization (replacing raw links with `<URL>`), phone number masking (`<PHONE>`), currency/amount masking (`<AMOUNT>`), and handling whitespace without stripping Hinglish keywords.
- **Done when:** Unit tests for `preprocess_text()` pass across sample cases (e.g. converting "Pay Rs 500 at http://bit.ly/xyz" to standard tokens) and edge cases (empty strings, emojis, special characters).
- **Concepts learned:** Text normalisation, regex token replacement, preserving semantic signals in spam detection.
- **Docs to update:** `docs/DECISIONS.md`, `LEARNING.md`.

---

## Milestone M2: Baseline Model (TF-IDF + Logistic Regression)

### Task M2.1: Feature Extraction Pipeline (TF-IDF) [COMPLETED]
- **Description:** Build and fit a scikit-learn `TfidfVectorizer` (sublinear TF scaling, word n-grams `(1, 2)`, min_df thresholds) on the training corpus.
- **Done when:** The vectorizer vocabulary is inspected, returns a sparse feature matrix of expected dimensions, and is saved as a reproducible pipeline component.
- **Concepts learned:** Bag-of-Words vs. TF-IDF, n-grams, sublinear term frequency, vocabulary pruning.
- **Docs to update:** `LEARNING.md`, `docs/DECISIONS.md`.

### Task M2.2: Logistic Regression Training & Pipeline Assembly [COMPLETED]
- **Description:** Connect preprocessing, TF-IDF vectorization, and `LogisticRegression` into a single scikit-learn `Pipeline`; train on `train.csv`.
- **Done when:** The fitted pipeline serializes to disk (`models/baseline_pipeline.pkl`) and executes `.predict()` and `.predict_proba()` on sample inputs without errors.
- **Concepts learned:** Scikit-learn Pipelines, linear classification, sigmoid function, log-odds, model serialization (`joblib`).
- **Docs to update:** `docs/DECISIONS.md`, `docs/MODEL_CARD.md`.

### Task M2.3: Baseline Threshold Tuning for High Recall [COMPLETED]
- **Description:** Evaluate model probability distributions and determine the classification decision threshold that maximizes recall ($\ge 90\%$) while keeping false positives reasonable.
- **Done when:** A threshold plot is generated; chosen threshold $\tau$ is documented with resulting precision/recall trade-off on validation folds.
- **Concepts learned:** Decision thresholds, Precision-Recall curve, trade-offs between false negatives and false positives.
- **Docs to update:** `docs/MODEL_CARD.md`, `LEARNING.md`.

---

## Milestone M3: Evaluation, Error Analysis & Comparison Model

### Task M3.1: Baseline Evaluation & Confusion Matrix [COMPLETED]
- **Description:** Evaluate the baseline model on `test.csv`; compute precision, recall, F1-score, ROC-AUC, and generate a labeled confusion matrix.
- **Done when:** Test evaluation report is generated showing recall $\ge 90\%$ and precision $\ge 90\%$; confusion matrix numbers are saved.
- **Concepts learned:** Confusion matrix (TP, FP, TN, FN), F1-score, Type I vs Type II errors in fraud detection.
- **Docs to update:** `docs/MODEL_CARD.md`, `README.md`.

### Task M3.2: Error Analysis & Failure Case Inspection [COMPLETED]
- **Description:** Inspect all False Positives (genuine alerts flagged as scam) and False Negatives (missed scams) on both test and challenge hold-out sets.
- **Done when:** An error analysis table is created documenting at least 5 misclassified messages with root-cause explanations (e.g. rare Hinglish slang, ambiguous urgency words).
- **Concepts learned:** Qualitative error analysis, model blindspots, distribution shift.
- **Docs to update:** `docs/MODEL_CARD.md`, `docs/DECISIONS.md`, `LEARNING.md`.

### Task M3.3: Comparison Model Training (Sentence Embeddings) [COMPLETED]
- **Description:** Implement a comparative pipeline using a lightweight multilingual/English sentence transformer (e.g., `all-MiniLM-L6-v2` or `paraphrase-multilingual-MiniLM-L12-v2`) to generate embeddings and train a linear/MLP classifier.
- **Done when:** The embedding-based model is trained, evaluated on the identical test split, and produces test predictions.
- **Concepts learned:** Dense vector embeddings vs. sparse lexical features, multilingual transfer, semantic representations.
- **Docs to update:** `docs/MODEL_CARD.md`, `LEARNING.md`.

### Task M3.4: Comparative Model Benchmark Table [COMPLETED]
- **Description:** Build a comparison table comparing TF-IDF + Logistic Regression vs. Sentence Transformers on latency, model size, test precision, test recall, and Hinglish error rates.
- **Done when:** A markdown comparison table is added to `docs/MODEL_CARD.md` and `README.md` clearly stating the winner for production deployment with trade-off justification.
- **Concepts learned:** Performance vs. inference cost trade-offs, model selection criteria.
- **Docs to update:** `docs/MODEL_CARD.md`, `README.md`, `docs/DECISIONS.md`.

---

## Milestone M4: Explainability (Suspicious Word Highlighting)

### Task M4.1: Feature Importance Extraction from Model Weights [COMPLETED]
- **Description:** Extract model coefficients from the trained logistic regression model mapped back to TF-IDF feature names to identify top positive (scam-indicative) and negative (safe-indicative) tokens.
- **Done when:** A function `get_top_suspicious_features()` returns ranked tokens with their positive weight scores (e.g. "kyc", "electricity", "suspended", "immediately").
- **Concepts learned:** Interpreting linear model coefficients, feature attributions, model interpretability.
- **Docs to update:** `LEARNING.md`, `docs/DECISIONS.md`.

### Task M4.2: Local Explanation per Message [COMPLETED]
- **Description:** Build an inference explainer function that tokenizes the incoming message, matches active n-grams/tokens, weights their contribution, and returns an ordered list of suspicious words and their span offsets.
- **Done when:** Given an input like "Dear customer your SBI account is blocked update KYC immediately", the function returns `["blocked", "KYC", "immediately"]` with confidence weights and character start/end positions.
- **Concepts learned:** Local vs. global explainability, token attribution mapping.
- **Docs to update:** `docs/MODEL_CARD.md`, `LEARNING.md`.

### Task M4.3: Explainability Unit & Edge Case Testing [COMPLETED]
- **Description:** Write comprehensive unit tests for the explanation module (messages with zero suspicious words, safe messages with isolated keywords, all-caps messages, punctuation variations).
- **Done when:** `pytest tests/test_explainability.py` passes 100% of test cases without index errors or null outputs.
- **Concepts learned:** Robust test coverage for NLP explainability pipelines.
- **Docs to update:** `docs/DECISIONS.md`.

---

## Milestone M5: REST API (FastAPI Backend)

### Task M5.1: API Schemas & Endpoint Definition [COMPLETED]
- **Description:** Set up a FastAPI application with Pydantic request/response models (`PredictRequest` with message text and length validator, `PredictResponse` with `label`, `confidence`, `suspicious_words`, `processing_time_ms`).
- **Done when:** `POST /api/predict` and `GET /api/health` are defined and visible on interactive OpenAPI docs (`/docs`).
- **Concepts learned:** REST API design, Pydantic validation, OpenAPI 3.1 specifications.
- **Docs to update:** `docs/ARCHITECTURE.md`, `docs/DECISIONS.md`.

### Task M5.2: Inference Pipeline Integration & Error Handling [COMPLETED]
- **Description:** Connect the trained ML pipeline and explainer into the FastAPI route; implement strict validation (FR1: max length limit, FR5: clear errors for empty/whitespace inputs, NFR2: ensure request payload is not logged to disk/console).
- **Done when:** `POST /api/predict` returns predictions under 50ms locally; empty input returns HTTP 422 with a descriptive error; oversized input returns HTTP 400/422.
- **Concepts learned:** ML model serving, middleware, input sanitization, zero-logging privacy compliance.
- **Docs to update:** `README.md`, `docs/DECISIONS.md`.

### Task M5.3: Automated API Testing & Latency Benchmark [COMPLETED]
- **Description:** Write automated integration tests using `httpx` / `TestClient` covering valid scams, safe OTP messages, empty payloads, and verify NFR1 (response latency under 1 second).
- **Done when:** `pytest tests/test_api.py` passes all tests and asserts execution time < 1000ms.
- **Concepts learned:** API integration testing, latency benchmarking, regression testing.
- **Docs to update:** `README.md`.

---

## Milestone M6: User Interface (React + Vite + Tailwind CSS)

### Task M6.1: Frontend Project Scaffolding [COMPLETED]
- **Description:** Initialize React app using Vite, Tailwind CSS, and install UI primitives (Lucide icons, shadcn/ui components).
- **Done when:** Frontend dev server runs (`npm run dev`), displays a clean base layout, and builds cleanly (`npm run build`).
- **Concepts learned:** Modern React toolchain, Vite build system, utility-first CSS.
- **Docs to update:** `README.md`.

### Task M6.2: Core UI Components & Preset Examples (FR4) [COMPLETED]
- **Description:** Build message input text area with character counter, "Analyze" button, and 4 clickable preset example cards (Electricity bill scam, KYC bank scam, genuine HDFC OTP, genuine delivery alert).
- **Done when:** Clicking any example card populates the text area instantly, and character count dynamically updates.
- **Concepts learned:** Controlled form components, state management in React.
- **Docs to update:** `README.md`.

### Task M6.3: Results Display & Highlighted Suspicious Tokens (FR3) [COMPLETED]
- **Description:** Build the result display component showing the verdict badge (`Scam` in red / `Safe` in green), confidence gauge/progress bar, and a highlighted text rendering component that highlights flagged suspicious tokens in the user's message.
- **Done when:** On receiving an API response, the UI displays the verdict badge, confidence score, and visually highlights suspicious words inside the text snippet with tooltip explanations.
- **Concepts learned:** Text span highlighting in React, accessible color contrast (WCAG), feedback indicators.
- **Docs to update:** `README.md`.

### Task M6.4: API Client, Error States & Loading UX [COMPLETED]
- **Description:** Connect the UI to the FastAPI backend with error handling (network failure, validation errors, backend down alert) and loading skeletons/spinners.
- **Done when:** Submitting a message triggers an analysis state; errors display clean dismissible alerts; successful response renders in under 1 second.
- **Concepts learned:** Asynchronous state handling, error boundary UX, user feedback.
- **Docs to update:** `README.md`.

---

## Milestone M7: Deployment, Final Documentation & Polish

### Task M7.1: Backend Containerization & Deployment [COMPLETED]
- **Description:** Create a production-ready `Dockerfile` for the FastAPI backend and deploy to Hugging Face Spaces (or Render/Railway).
- **Done when:** The live backend health check endpoint (`https://<app>/api/health`) responds with HTTP 200 and `/api/predict` returns predictions for test curl requests.
- **Concepts learned:** Containerization with Docker, cloud deployment of Python ML services.
- **Docs to update:** `README.md`, `docs/DECISIONS.md`.

### Task M7.2: Frontend Deployment [COMPLETED]
- **Description:** Configure production environment variables (`VITE_API_URL`) and deploy the React frontend to Vercel.
- **Done when:** The live Vercel URL loads the web interface and successfully communicates with the live backend over HTTPS.
- **Concepts learned:** Frontend CDN deployment, CORS configuration, environment variables.
- **Docs to update:** `README.md`.

### Task M7.3: Comprehensive Documentation & Model Card Finalization [COMPLETED]
- **Description:** Finalize `README.md` (with live links, architecture diagram, local setup instructions under 10 min [NFR4], and demo visual), `docs/MODEL_CARD.md`, `docs/DATASET.md`, `docs/DECISIONS.md`, and `LEARNING.md`.
- **Done when:** All planned documentation files are populated with final results, honest metrics, failure modes, and installation instructions tested on a fresh clone.
- **Concepts learned:** Technical writing, AI model cards (Mitchell et al.), open-source project presentation.
- **Docs to update:** `README.md`, `docs/MODEL_CARD.md`, `docs/DATASET.md`, `docs/DECISIONS.md`, `LEARNING.md`.

---

## Questions, Unclear Items & Potential Gaps in SYNOPSIS.md

During analysis of `docs/SYNOPSIS.md`, the following items were identified as missing, ambiguous, or needing explicit decisions:

1. **Input Length Limit (FR1):**
   - *Status in Synopsis:* States "accepts a text message up to a set length limit", but does not specify the exact limit.
   - *Recommendation:* Define an explicit limit: **1,000 characters** (sufficient for multi-part SMS/WhatsApp chains while preventing memory DOS attacks).

2. **Decision Threshold & Calibration:**
   - *Status in Synopsis:* Mentions aiming for $\ge 90\%$ recall and $\ge 90\%$ precision, but default logistic regression uses a 0.5 probability cutoff.
   - *Recommendation:* Explicitly state whether threshold tuning is permitted (e.g. lowering cutoff to 0.35–0.40 to favor recall) and how confidence score should be calibrated for user display.

3. **Explainability for the Comparison Model (Sentence Embeddings):**
   - *Status in Synopsis:* Section 6 step 6 states "Use model word weights to find and highlight suspicious words", which works natively for linear models on TF-IDF. However, sentence embeddings use non-linear dense vector representations where individual word weights do not directly exist.
   - *Recommendation:* Clarify that the linear baseline model powers the production word-highlighter, or specify an attribution method (e.g., token omission / perturbation) if embeddings are ever served.

4. **Specific Sentence Transformer Model:**
   - *Status in Synopsis:* Mentions "sentence embeddings with a simple classifier on top", but does not specify which model.
   - *Recommendation:* Pre-select a lightweight multilingual model like `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` or `all-MiniLM-L6-v2` that can run inference on CPU within the 1-second budget (NFR1).

5. **Dataset Schema & Licensing:**
   - *Status in Synopsis:* Outlines starting with UCI SMS and adding $\ge 150$ hand-labeled Indian scam messages, but does not specify the storage format or fields.
   - *Recommendation:* Standardize the raw data schema early: `id`, `text`, `label` (`scam` / `safe`), `category` (e.g. `kyc`, `upi`, `job`, `electricity`, `otp`, `general`), `language` (`en`, `hinglish`), and `source`.

6. **Privacy Implementation Details (NFR2):**
   - *Status in Synopsis:* States "No user messages are saved or logged (privacy)".
   - *Recommendation:* Explicitly mandate disabling FastAPI request body logging, avoiding telemetry trackers in frontend, and configuring zero-retention on hosting providers.

