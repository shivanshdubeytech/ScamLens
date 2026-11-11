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
```

## Baseline Evaluation Results
Evaluated on the independent 1,075-sample test set (`data/processed/test.csv`) at calibrated threshold $\tau = 0.50$:
| Metric | Result | Target Benchmark |
|--------|--------|------------------|
| **Recall (Scam)** | **95.60%** (152 / 159 caught) | $\ge 90.0\%$ |
| **Precision (Scam)** | **94.41%** (152 / 161 correct) | $\ge 90.0\%$ |
| **F1-Score** | **0.9500** | $\ge 0.9000$ |
| **Accuracy** | **98.51%** | N/A |
| **ROC-AUC** | **0.9943** | $\ge 0.9500$ |

## Status
- **Current Milestone:** M0 (Repository setup & Scaffolding)

