# ScamLens: Model Card

Following the Model Cards for Model Reporting framework (Mitchell et al., 2019).

---

## 1. Model Details
- **Model Name:** ScamLens Baseline Classifier
- **Model Version:** v0.1.0
- **Model Type:** Linear Binary Classifier within a scikit-learn Pipeline
- **Pipeline Architecture:**
  1. `preprocess`: `PreprocessTransformer` (regex token normalization for `<URL>`, `<PHONE>`, `<AMOUNT>`)
  2. `tfidf`: `TfidfVectorizer` (word n-grams `(1, 2)`, `sublinear_tf=True`, `min_df=2`, `max_features=10000`)
  3. `classifier`: `LogisticRegression` (`C=1.0`, `class_weight='balanced'`, `solver='lbfgs'`, `random_state=42`)
- **Developer:** Shivansh
- **Release Date:** November 2026
- **License:** Open Source (MIT)

---

## 2. Intended Use
- **Primary Use Case:** Real-time screening of SMS and WhatsApp messages to protect Indian users from financial fraud (fake KYC, electricity cutoff threats, UPI cashback traps, part-time job scams, and parcel delivery extortion).
- **Supported Languages:** English and Romanized Hindi (Hinglish).
- **Out-of-Scope Uses:**
  - Non-text modalities (screenshots, voice calls, audio notes).
  - Languages in native Indic scripts (Devanagari, Tamil, Bengali) in v0.1.
  - Autonomous blocking or deletion of user communications.

---

## 3. Training & Validation Data
- **Training Corpus:** `data/processed/train.csv` (4,297 samples).
  - Safe messages: 3,659 (85.15%)
  - Scam messages: 638 (14.85%)
- **Data Provenance:** Stratified combination of the UCI SMS Spam benchmark dataset and curated Indian cybercrime and banking fraud samples.
- **Preprocessing:** All messages lowercased, contractions expanded, and URLs/phone numbers/currency masked to structural tokens.

---

## 4. Input & Output Specification
- **Input:** Raw text message string ($1 \le \text{length} \le 1,000$ characters).
- **Output:**
  - `label`: `"scam"` or `"safe"`.
  - `confidence`: Calibrated probability float in $[0.0, 1.0]$.
  - `feature_contributions`: Positive word/phrase weights driving the prediction.

---

## 5. Decision Threshold Calibration & Operating Points (M2.3)
Default scikit-learn models evaluate probability using a naive 0.50 cutoff. In financial fraud and cyber extortion, missing a scam (False Negative) has devastating consequences compared to investigating a legitimate alert (False Positive).

We conducted a 5-fold stratified cross-validation search across thresholds $\tau \in [0.20, 0.80]$ on `data/processed/train.csv`:

| Threshold ($\tau$) | CV Precision | CV Recall | CV F1-Score | Notes / Operating Regime |
|--------------------|--------------|-----------|-------------|--------------------------|
| `0.20` | 53.03% | **98.75%** | 0.6900 | High false positive rate (over-flagging) |
| `0.30` | 76.48% | 97.34% | 0.8566 | Strong recall, moderate false alarm rate |
| `0.40` | 85.96% | 95.92% | 0.9067 | High-security profile (maximizes fraud capture) |
| `0.45` | 89.69% | 95.45% | 0.9248 | Near-balanced threshold boundary |
| **`0.50` (Selected)** | **92.60%** | **94.20%** | **0.9340** | **Satisfies target: Recall $\ge 90\%$ & Precision $\ge 90\%$** |
| `0.55` | 93.71% | 93.42% | 0.9356 | Peak F1 operating point |
| `0.70` | 97.35% | 86.21% | 0.9144 | Fails $\ge 90\%$ recall constraint |

### Selected Default Threshold: $\tau^* = 0.50$
- **On Independent Test Set (`test.csv`):**
  - **Scam Recall:** **95.60%** (152 / 159 scams captured)
  - **Scam Precision:** **94.41%** (152 / 161 flagged messages were true scams)
  - **Test Accuracy:** **98.51%** (1,059 / 1,075 correct)

---

## 6. Formal Evaluation & Confusion Matrix (M3.1)

Evaluated on the independent test split `data/processed/test.csv` (1,075 records: 916 safe, 159 scam) at default calibrated threshold $\tau = 0.50$:

### 6.1 Performance Summary:
| Metric | Baseline Score | Target Threshold | Status |
|--------|----------------|------------------|--------|
| **Recall (Scam)** | **95.60%** | $\ge 90.0\%$ | **Exceeded** (+5.60%) |
| **Precision (Scam)** | **94.41%** | $\ge 90.0\%$ | **Exceeded** (+4.41%) |
| **F1-Score** | **0.9500** | $\ge 0.9000$ | **Exceeded** |
| **Overall Accuracy** | **98.51%** | N/A | High |
| **ROC-AUC Score** | **0.9943** | $\ge 0.9500$ | Near-perfect separation |

### 6.2 Confusion Matrix Breakdown:
```
                    Predicted Safe        Predicted Scam
Actual Safe:            907 (TN)                 9 (FP)
Actual Scam:              7 (FN)               152 (TP)
```
- **True Positives (152):** Successfully intercepted fraudulent messages (KYC locks, power cut threats, UPI scratch cards).
- **False Positives (9):** Legitimate messages flagged as suspicious (0.98% false alarm rate on safe traffic).
- **True Negatives (907):** Legitimate messages correctly cleared without disruption (99.02% safe specificity).
- **False Negatives (7):** Uncaught scam messages (4.40% miss rate). Root causes analyzed in Task M3.2.

---

## 7. Ethical Considerations & Privacy Guarantees
- **Zero Data Retention (NFR2):** Neither the FastAPI backend nor the inference pipeline stores, logs, or transmits user message content.
- **Class Balancing:** `class_weight='balanced'` ensures minority fraud patterns are not drowned out by the safe majority.
- **Hard Negative Awareness:** Model is trained on genuine bank debit alerts and transaction OTPs to minimize disruptive False Positives.

---

## 6. Known Limitations
1. **Novel Phrasing:** Completely unprecedented scam scripts using novel vocabulary may evade detection until added to the training corpus.
2. **Spelling Noise:** Heavy typographic distortions designed to evade filters may reduce TF-IDF matching efficiency (evaluated in M3 with Sentence Transformers).

