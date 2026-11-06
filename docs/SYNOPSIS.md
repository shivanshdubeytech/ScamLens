# ScamLens: Indian Scam Message Detector

**Author:** Shivansh
**Status:** Planning
**Version:** 0.1

---

## 1. Problem Statement

Scam messages reach millions of people in India every day through SMS and WhatsApp. Common types include fake KYC updates, UPI refund requests, lottery prizes, electricity disconnection threats, parcel customs fees, and fake job offers. Most people cannot quickly tell whether a message is genuine or a scam, and many lose money by clicking a link or sharing an OTP.

## 2. Objective

Build a web tool that takes a text message and returns:

1. A label: **Scam** or **Safe**
2. A confidence score (0 to 100%)
3. The words and phrases that made the message look suspicious

The goal is also to learn the full machine learning workflow: data collection, text processing, model training, evaluation, explanation, API building, and deployment.

## 3. Target Users

- Everyday users who want a quick check before clicking a link
- Family members (parents, grandparents) who receive many suspicious messages
- Students and recruiters who want to see an explainable ML project

## 4. Scope

### In scope
- English and Hinglish text messages
- A trained text classifier with a clear baseline
- Explanation of each result (suspicious words highlighted)
- A REST API for predictions
- A clean web interface with example messages
- Documentation: README, dataset notes, model card, decision log

### Out of scope
- Images, voice calls, and screenshots
- Automatically blocking or deleting messages
- Storing any user messages
- Other Indian languages (Hindi script, Marathi, etc.) in version 1

## 5. Requirements

### Functional
| ID | Requirement |
|----|-------------|
| FR1 | The system accepts a text message up to a set length limit |
| FR2 | The system returns a label and a probability score |
| FR3 | The system returns the top suspicious words for the message |
| FR4 | The interface shows at least 3 example messages the user can click |
| FR5 | The system returns a clear error for empty or too-long input |

### Non-functional
| ID | Requirement |
|----|-------------|
| NFR1 | Prediction responds in under 1 second |
| NFR2 | No user messages are saved or logged (privacy) |
| NFR3 | Code has automated tests for the data pipeline and the API |
| NFR4 | The project can be set up by a new user in under 10 minutes using the README |

## 6. Proposed Method

1. **Data:** Start with the public UCI SMS Spam dataset. Add about 150 or more hand-written or generated Indian-style scam messages (checked and labelled by me), plus normal messages such as genuine bank alerts, OTPs, and delivery updates.
2. **Cleaning:** Lowercase, remove noise, keep meaningful signals such as links, urgency words, and amounts.
3. **Features:** TF-IDF (turning text into weighted word numbers).
4. **Baseline model:** Logistic Regression.
5. **Comparison model:** Sentence embeddings with a simple classifier on top, to see if it handles Hinglish better.
6. **Explainability:** Use model word weights to find and highlight suspicious words.
7. **Serving:** FastAPI backend and a React web interface.

## 7. Evaluation Plan

Targets are set before training so results are not judged after the fact.

- Split data into train and test sets (80/20), keeping a final hold-out set untouched until the end.
- Metrics: precision, recall, F1, and the confusion matrix.
- Priority: **high recall** (do not miss real scams), while keeping precision reasonable so genuine messages are not flagged too often.
- Target: recall of at least 90% and precision of at least 90% on the test set.
- Extra check: test on a separate set of 30 or more messages that were never used in training, including tricky genuine bank messages.

## 7.1 Success Criteria

- Baseline and comparison models are both trained and compared in a table
- Metrics and confusion matrix are reported honestly, including failures
- A user can paste a message in the web app and get a result with highlighted words
- The project is deployed with a live link and a complete README

## 8. Risks and Limitations

| Risk | Plan |
|------|------|
| Small Indian dataset | Add more hand-labelled examples and report dataset size clearly |
| New scam styles appear over time | State this in the model card; make retraining easy |
| Hinglish spelling varies a lot | Compare TF-IDF with embeddings; test on varied spellings |
| Genuine bank messages flagged as scams | Include many genuine alerts in the data; report false positives |
| Dataset bias | Document sources and labelling method in `DATASET.md` |

## 9. Tech Stack

- **Language:** Python 3
- **ML:** scikit-learn, sentence-transformers, pandas, NumPy
- **Backend:** FastAPI, Pydantic, pytest
- **Frontend:** React (Vite), Tailwind CSS, shadcn/ui
- **Tools:** Git and GitHub, Docker, Jupyter Notebook
- **Deployment:** Vercel (frontend), Hugging Face Spaces (backend)

## 10. Milestones

| Milestone | Description |
|-----------|-------------|
| M0 | Documentation: synopsis, repo setup, task list |
| M1 | Data: collect, label, clean, document the dataset |
| M2 | Baseline model: TF-IDF + Logistic Regression |
| M3 | Evaluation: metrics, confusion matrix, error analysis, comparison model |
| M4 | Explainability: suspicious word highlighting |
| M5 | API: FastAPI endpoint with tests |
| M6 | UI: React interface with examples and highlighted words |
| M7 | Deploy, final README, model card, demo GIF |

## 11. Planned Documentation

- `README.md`: overview, demo, setup, results
- `docs/SYNOPSIS.md`: this document
- `docs/ARCHITECTURE.md`: system diagram (UI to API to model)
- `docs/DATASET.md`: sources, size, labelling, known biases
- `docs/MODEL_CARD.md`: purpose, metrics, limitations
- `docs/DECISIONS.md`: log of design choices and reasons
- `LEARNING.md`: personal notes on concepts learned

## 12. Working Rules

- Work in small tasks, one milestone at a time, each on its own Git branch.
- Every task has clear "done when" conditions.
- Code written with the help of an AI agent must be read, understood, and explained before it is merged.
- No code is merged without passing tests and a reviewed diff.
