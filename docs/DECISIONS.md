# Architecture & Technical Decision Log

## ADR 001: Modular Directory Scaffolding and Git Hygiene
- **Date:** 2026-11-06
- **Context:** ScamLens requires clear separation between data science exploration, production ML pipelines, API serving, and frontend UI.
- **Decision:** Split the codebase into dedicated top-level directories (`src/`, `data/raw/`, `data/processed/`, `models/`, `notebooks/`, `tests/`, `api/`, `web/`). Exclude `.venv/`, `node_modules/`, and binary model artifacts (`models/*.pkl`) from Git tracking via `.gitignore`.
- **Consequences:** Clean repository history, zero risk of leaking multi-megabyte binary checkpoints to Git, and consistent paths across local and CI environments.

## ADR 002: Decoupled API-First Architecture & JSON Contracts
- **Date:** 2026-11-06
- **Context:** The system needs to support browser users, potential future mobile clients, and automated testing without tight coupling between UI presentation and ML logic.
- **Decision:** Adopt an API-first architecture using FastAPI to expose `/api/predict` and `/api/health`. Frontend will be a standalone React client communicating exclusively via JSON. Contracts specify character bounds (max 1000 chars) and zero payload persistence for privacy.
- **Consequences:** Frontend and backend can be developed, tested, and deployed independently (Vercel for frontend, Hugging Face Spaces/Render for backend) with strict adherence to privacy (NFR2).

## ADR 003: Curation of Regional Indian Dataset with Hard Negatives
- **Date:** 2026-11-06
- **Context:** Benchmark datasets (UCI) contain solely English texts from 2012 UK/US contexts and lack modern Indian fraud modalities (UPI cashback, electricity cuts, SBI YONO KYC) and code-mixed Hinglish. Training exclusively on UCI leads to severe false negatives in India.
- **Decision:** Manually curate 215 Indian messages (155 scams, 60 safe) spanning 6 fraud categories and 5 legitimate transactional categories in both English and Hinglish. Crucially include "hard negatives" (real bank OTPs, real delivery tracking, real utility receipts).
- **Consequences:** Provides essential lexical coverage for Hinglish tokens (`bijli`, `turant`, `khatre`, `khata`) while preventing the model from falsely associating common financial tokens (`OTP`, `Rs`, `debit`) exclusively with scams.

## ADR 004: Semantic Token Normalization over Naive Character Deletion
- **Date:** 2026-11-07
- **Context:** Standard NLP text preprocessing removes numbers, punctuation, and links. In scam detection, specific links and phone numbers vary endlessly, but the structural presence of a URL, phone number, or rupee amount is a primary indicator of fraud.
- **Decision:** Implement regular expression substitution that converts arbitrary links to `<URL>`, Indian phone numbers to `<PHONE>`, and currency values to `<AMOUNT>`. Wrap the logic into a stateless `PreprocessTransformer` compatible with scikit-learn's `Pipeline`.
- **Consequences:** The vocabulary size is pruned of unique disposable URLs/numbers, dramatically boosting the statistical weight of the unified `<URL>`, `<PHONE>`, and `<AMOUNT>` tokens during TF-IDF vectorization. Hinglish tokens are preserved intact.

## ADR 005: TF-IDF Feature Extraction Hyperparameter Configuration
- **Date:** 2026-11-07
- **Context:** Raw text must be converted into a numerical feature matrix. Default vectorizers use unigrams and standard tokenization patterns that strip punctuation brackets (`<` and `>`), which would destroy our `<url>`, `<phone>`, and `<amount>` tokens.
- **Decision:** Configure `TfidfVectorizer` with:
  1. `token_pattern=r"(?u)<[a-zA-Z]+>|\b\w+\b"` to keep normalized tokens intact.
  2. `ngram_range=(1, 2)` to capture bigram context (`"update kyc"`, `"power cut"`, `"do not share"`).
  3. `sublinear_tf=True` ($1 + \log(TF)$) to dampen keyword stuffing.
  4. `min_df=2` to eliminate single-occurrence spelling anomalies.
- **Consequences:** Produces a high-signal sparse matrix with vocabulary pruned to ~5,000–8,000 informative n-grams, with normalized structural tokens fully indexed.

## ADR 006: Logistic Regression Baseline with Class Balancing
- **Date:** 2026-11-07
- **Context:** An interpretable baseline model is required that provides rapid inference (<50ms), transparent feature coefficients for word-level explanations, and resilience to the 85:15 safe-to-scam class imbalance.
- **Decision:** Use `LogisticRegression` with `class_weight='balanced'`, L2 regularization (`C=1.0`), and `lbfgs` solver bundled in an end-to-end `sklearn.pipeline.Pipeline` with `PreprocessTransformer` and `TfidfVectorizer`.
- **Consequences:** End-to-end pipeline accepts raw strings without manual external preprocessing steps. `class_weight='balanced'` penalizes false negatives appropriately, yielding 95.6% scam recall and 94.4% scam precision on the test set. Model coefficients map directly to explainability tokens.

## ADR 007: Qualitative Error Taxonomy & False Alarm Mitigation
- **Date:** 2026-11-11
- **Context:** Test set evaluation yielded 9 False Positives (0.98% of safe traffic) and 7 False Negatives (4.40% miss rate). Understanding error drivers is critical to prevent product erosion from false alarms.
- **Decision:** Categorize failures into three distinct operational buckets:
  1. *Institutional Marketing & Financial Alert Overlap:* Legitimate tax refund, salary credit, and courier delivery alerts trigger false positives because they share currency tokens (`<amount>`), OTP mentions, and account keywords with scams.
  2. *Conversational Social Engineering Scams:* Low-urgency messages with conversational hooks ("Sorry I missed your call") evade linear keyword detection.
  3. *Borderline Brand Impersonation:* Real courier brands ("Delhivery") without aggressive threat words score near the 0.48–0.50 threshold.
- **Consequences:** Directs the evaluation of deep semantic representations (Sentence Transformers in M3.3) to test whether semantic sentence embeddings resolve lexical collisions between genuine receipts and extortion scripts.

## ADR 008: Production Model Selection — TF-IDF + Logistic Regression over Sentence Embeddings
- **Date:** 2026-12-03
- **Context:** We benchmarked `TF-IDF + Logistic Regression` against `all-MiniLM-L6-v2 + Logistic Regression` on identical test splits, Hinglish error rate, CPU latency, disk footprint, and explainability.
- **Decision:** Select **TF-IDF + Logistic Regression** as the production serving model for ScamLens v1.
- **Consequences:** Achieves higher recall (95.60% vs. 91.19%), better Hinglish accuracy (15.0% vs. 25.0% error rate on unseen Hinglish test messages), ~10x faster latency (2.32 ms vs. 24.88 ms), 0.43 MB footprint (vs. 86.70 MB + PyTorch), and direct word-level feature weights for suspicious token highlighting without perturbation overhead.

## ADR 009: Coefficient-to-Feature Extraction & Sign Alignment
- **Date:** 2026-12-03
- **Context:** Extracting global suspicious and safe tokens from `LogisticRegression` requires aligning `coef_[0]` with `TfidfVectorizer.get_feature_names_out()` and ensuring sign consistency across training runs.
- **Decision:** Centralize coefficient extraction in `src/models/explain.py` via `_extract_scam_coefficients()`, explicitly deriving sign polarity from `list(pipeline.classes_).index("scam")` and ranking filtered features with `_get_ranked_features()`.
- **Consequences:** Guarantees positive weights always indicate scam risk (`<url>` `+6.4123`, `<phone>` `+6.3181`, `<amount>` `+3.1902`, `karein` `+2.6231`) and provides a shared foundation for per-message local explainability in M4.2.

## ADR 010: Explainability Span Invariants & Stopword Display Filtering
- **Date:** 2026-12-03
- **Context:** UI word highlighting relies on exact `[start, end)` character slices in the user's raw text. Edge cases such as emojis, ALL-CAPS text, overlapping bigrams/unigrams, and high-weight English filler words (`"your"`, `"for"`) can corrupt slice boundaries or confuse users.
- **Decision:** Enforce non-overlapping span selection in `explain_message()`, match raw substrings case-insensitively while slicing original casing (`text[start:end]`), skip standalone English grammar words (`_EXPLANATION_STOPWORDS`) by default for display clarity, and verify all invariants across empty, emoji, all-caps, and 50 real corpus samples in `tests/test_explainability.py`.
- **Consequences:** Frontend highlighting is guaranteed never to receive out-of-bounds, overlapping, or misaligned character indices, while keeping the underlying classifier weights untouched.

## ADR 011: Non-Mutating Pydantic Input Validation & API Contract Enforcement
- **Date:** 2026-12-03
- **Context:** The FastAPI backend must reject empty, whitespace-only, or oversized (`> 1000` chars) messages while preserving exact character offsets for downstream UI highlighting.
- **Decision:** Define strict Pydantic v2 models in `api/schemas.py` (`PredictRequest`, `SuspiciousWord`, `PredictResponse`, `HealthResponse`) using a `@field_validator` that rejects whitespace-only inputs without stripping leading/trailing characters from valid messages, and configure OpenAPI 3.1 docs and CORS in `api/main.py`.
- **Consequences:** Invalid payloads fail fast with HTTP `422 Unprocessable Entity` before reaching ML inference, interactive docs are automatically available at `/docs`, and `[start, end)` highlight spans stay 100% aligned with user input.

## ADR 012: Startup Model Caching & Zero-Payload Privacy Logging
- **Date:** 2026-12-03
- **Context:** Reloading `models/baseline_pipeline.pkl` per HTTP call adds disk I/O latency, and default FastAPI/Pydantic validation error payloads echo raw `"input"` strings, risking retention of sensitive user messages in logs or error traces (violating NFR2).
- **Decision:** Cache the fitted pipeline in `app.state.model` via FastAPI `lifespan` (with lazy fallback in `get_loaded_model()`), implement `privacy_safe_access_log` HTTP middleware recording only method/path/status/latency, and override `RequestValidationError` to strip `"input"` fields from HTTP 422 responses.
- **Consequences:** Prediction latency stays ~26 ms locally (<50 ms target), missing model artifacts degrade gracefully to HTTP 503, and zero user text ever reaches server logs.

## ADR 013: Slim Production Containerization & Build-Time Model Serialization
- **Date:** 2026-12-03
- **Context:** Cloud hosting tiers (e.g., Hugging Face Spaces, Render) have strict memory and build-time limits, while `.gitignore` excludes `models/baseline_pipeline.pkl` from Git history.
- **Decision:** Create a dedicated `requirements-api.txt` omitting `torch` and `sentence-transformers` (per ADR 008), train `models/baseline_pipeline.pkl` deterministically inside `Dockerfile` (`RUN python -m src.models.baseline`), run under non-root `USER user` (UID `1000`), and pass `--no-access-log` to Uvicorn.
- **Consequences:** Eliminates ~1.5 GB of unused deep-learning dependencies, guarantees fresh container builds always include an up-to-date model matching exact installed scikit-learn versions, and preserves NFR2 zero-logging in production.

