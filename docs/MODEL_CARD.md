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
- **Release Date:** December 2026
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

## 7. Qualitative Error Analysis & Failure Taxonomy (M3.2)

To understand model blind spots beyond raw percentages, all 16 test set misclassifications and the independent 35-message Holdout Challenge Set were analyzed qualitatively:

### 7.1 Representative Misclassified Messages & Root Causes:
| ID | True Label | Pred (Prob) | Message Text | Root Cause / Postmortem |
|----|------------|-------------|--------------|-------------------------|
| **FP-1** | `safe` | `scam` (0.73) | *"Income Tax Dept: Your ITR-1 for AY 2026-27 has been processed successfully. Refund of Rs 2,400 determined. - CPC Bengaluru"* | Heavy weight on `<amount>`, `refund`, and `income tax`. In the training corpus, fake income tax refund scams heavily outnumber genuine CBDT intimations. |
| **FP-2** | `safe` | `scam` (0.62) | *"Amazon: Aapka parcel aaj deliver hone ke liye nikal chuka hai. Delivery boy aane par OTP batayein."* | Legitimate delivery instruction uses `"delivery boy"` and `"OTP batayein"`, colliding directly with courier parcel extortion templates that demand OTPs. |
| **FP-3** | `safe` | `scam` (0.79) | *"HDFC Bank: Aapke account me Rs 25,000 salary jama ho gayi hai. Balance check karne ke liye mobile app kholein."* | High positive linear coefficients for `account`, `bank`, and `<amount>` overpower neutral tokens in the absence of explicit institutional sender IDs. |
| **FN-1** | `scam` | `safe` (0.48) | *"Delhivery Alert: Delivery boy attempted delivery but phone was switched off. Reschedule delivery by clicking http://delhivery-reschedule.link"* | Borderline probability (0.48 vs 0.50 threshold). Uses authentic brand name `"Delhivery"` and mundane operational phrasing, barely evading the cutoff. |
| **FN-2** | `scam` | `safe` (0.46) | *"Sorry I missed your call let's talk when you have the time. I'm on 07090201529"* | Conversational decoy scam from UCI. Lacks overt urgency keywords (`urgent`, `prize`, `blocked`), relying entirely on social engineering callback hooks. |
| **FN-3** | `scam` | `safe` (0.08) | *"Do you ever notice that when you're driving, anyone going slower than you is an idiot and everyone driving faster than you is a maniac?"* | Broadcast joke labeled spam in legacy UCI due to carrier broadcasting, but devoid of fraudulent or extortion intent. |

### 7.2 Holdout Challenge Evaluation (35 Untouched Messages):
- **Scam Detection Recall:** **100.0%** (18 of 18 novel Indian scams successfully intercepted, including tricky cyber police summons, electricity cutoff scripts, and fake part-time job lures).
- **False Alarms:** 4 of 17 genuine messages flagged as scam (primarily structured bank debit alerts with account numbers and rupee sums).
- **Key Insight:** The linear TF-IDF model has exceptional scam capture capability, but tends to over-index on financial amount indicators (`<amount>`, `Rs`, `debited`) when evaluating genuine banking receipts.

---

## 8. Comparison Model: Sentence Embeddings + Logistic Regression (M3.3)

To evaluate whether dense semantic sentence representations improve upon sparse TF-IDF n-grams, a comparative model was trained and evaluated on the exact same `train.csv` and `test.csv` splits:
- **Encoder:** Pre-trained `all-MiniLM-L6-v2` (384-dimensional dense sentence embeddings).
- **Classifier:** `LogisticRegression(C=5.0, solver='lbfgs', random_state=42)`.
- **Test Set Results (`test.csv`, $\tau = 0.50$):**
  - **Accuracy:** **97.86%** (1,052 / 1,075)
  - **Precision (Scam):** **94.16%** ($\ge 90\%$ target met)
  - **Recall (Scam):** **91.19%** (145 / 159 caught; $\ge 90\%$ target met)
  - **F1-Score:** **0.9265**
  - **ROC-AUC Score:** **0.9930**
  - **Confusion Matrix:** `TP = 145, FP = 9, TN = 907, FN = 14`

### 8.1 Comparative Benchmark Table (M3.4)
Both pipelines were evaluated identically on `data/processed/test.csv` (1,075 samples), the 20 unseen Hinglish messages inside `test.csv`, single-message CPU latency, and deployable footprint (`src/models/benchmark.py`):

| Model | Test Precision | Test Recall | F1-Score | ROC-AUC | Hinglish Error Rate | Latency (ms/msg) | Footprint (MB) | Word Explainability |
|-------|----------------|-------------|----------|---------|---------------------|------------------|----------------|---------------------|
| **TF-IDF + Logistic Regression (Winner)** | **94.41%** | **95.60%** | **0.9500** | **0.9943** | **15.0% (3/20)** | **2.32 ms** | **0.43 MB** | **Native (word weights)** |
| `all-MiniLM-L6-v2` + Logistic Regression | 94.16% | 91.19% | 0.9265 | 0.9930 | 25.0% (5/20) | 24.88 ms | 86.70 MB | Indirect (perturbation) |

**Production Winner: TF-IDF + Logistic Regression**
- Outperforms the sentence embedding model on every metric: +4.41% higher scam recall, lower Hinglish error rate (15% vs. 25%, because `all-MiniLM-L6-v2` is English-trained while TF-IDF learns Romanized Hindi tokens directly), ~10x lower CPU latency (2.32 ms vs. 24.88 ms), ~200x smaller artifact size without PyTorch runtime overhead, and native linear feature weights for instant suspicious-word highlighting.

---

## 9. Local Explainability & Token Attribution (M4.2)
- **Attribution Formula:** For any incoming message, each active TF-IDF feature $i$ receives a local contribution score $\text{TF-IDF}_i(\text{msg}) \times w_i$, where $w_i$ is the learned `LogisticRegression` scam weight.
- **Span Mapping:** Normalized structural tokens (`<url>`, `<phone>`, `<amount>`) and active unigrams/bigrams with positive contributions are matched back onto exact `[start, end)` character offsets in the raw message (skipping non-overlapping duplicates and standalone English grammar words) so the UI highlights exact original substrings.

---

## 10. Ethical Considerations & Privacy Guarantees
- **Zero Data Retention (NFR2):** Neither the FastAPI backend nor the inference pipeline stores, logs, or transmits user message content.
- **Class Balancing:** `class_weight='balanced'` ensures minority fraud patterns are not drowned out by the safe majority.
- **Hard Negative Awareness:** Model is trained on genuine bank debit alerts and transaction OTPs to minimize disruptive False Positives.

---

## 11. Known Limitations
1. **Novel Phrasing:** Completely unprecedented scam scripts using novel vocabulary may evade detection until added to the training corpus.
2. **Spelling Noise:** Heavy typographic distortions designed to evade filters may reduce TF-IDF matching efficiency (benchmarked against `all-MiniLM-L6-v2` in M3.4).
3. **Scope Constraints (v0.1):** Covers English and Romanized Hindi (Hinglish) text up to 1,000 characters; native Indic scripts (Devanagari, Tamil, etc.) and screenshots/audio are out of scope in v0.1.

---

## 12. Retraining & Verification
To retrain and verify the model after adding new scam examples to `data/raw/indian_scam_messages.csv`:
```bash
python -m src.data.prepare_splits
python -m src.models.baseline
python -m src.models.evaluate
pytest
```

