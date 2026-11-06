# Learning Notes

- **Workspace Separation:** Keeping `data/raw/` read-only ensures that ground-truth data is never accidentally mutated, allowing reproducible data pipelines.
- **Git Hygiene:** Using `.gitignore` prevents virtual environment files and heavy model binaries (`.pkl`) from permanently bloating Git history.
- **Scaffolding Verification:** Automated tests on directory existence (`tests/test_workspace.py`) ensure environment consistency across different developer machines from day one.

