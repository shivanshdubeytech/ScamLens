# Architecture & Technical Decision Log

## ADR 001: Modular Directory Scaffolding and Git Hygiene
- **Date:** 2026-11-06
- **Context:** ScamLens requires clear separation between data science exploration, production ML pipelines, API serving, and frontend UI.
- **Decision:** Split the codebase into dedicated top-level directories (`src/`, `data/raw/`, `data/processed/`, `models/`, `notebooks/`, `tests/`, `api/`, `web/`). Exclude `.venv/`, `node_modules/`, and binary model artifacts (`models/*.pkl`) from Git tracking via `.gitignore`.
- **Consequences:** Clean repository history, zero risk of leaking multi-megabyte binary checkpoints to Git, and consistent paths across local and CI environments.

