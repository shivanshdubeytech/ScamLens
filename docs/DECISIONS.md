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

