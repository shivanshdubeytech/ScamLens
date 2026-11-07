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

