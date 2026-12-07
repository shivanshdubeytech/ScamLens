# ScamLens v2.0 Model Card

- **Model Artifact:** `models/scamlens_v2.0.joblib` (previous baseline preserved at `models/baseline_pipeline.pkl` for instant rollback)
- **Architecture:** Shared `PreprocessTransformer` → `FeatureUnion` (`word` TF-IDF 1–2 grams + `char_wb` TF-IDF 2–5 grams) → class-balanced Logistic Regression calibrated with sigmoid `CalibratedClassifierCV` on validation (`decision_threshold = 0.48`)
- **Intended Use:** Stateless first-pass screening of suspicious Indian English, Hinglish, and Devanagari Hindi SMS/WhatsApp messages (`1–1,000` characters). Advisory second opinion only.
- **Data Sources:** UCI SMS Spam Collection (CC BY 4.0), curated Indian messages, slotted/varied synthetic templates across 15 scam and 9 safe hard-negative categories, and a 150-message handwritten golden set (`data/SOURCES.md`).
- **Frozen Test Metrics (`n=2144`):** Recall = 0.9922, FPR = 0.0024, Macro-F1 = 0.9952, PR-AUC = 0.9998, ECE = 0.0056
- **Frozen Golden Metrics (`n=150`):** Recall = 1.0000, FPR = 0.0267, Macro-F1 = 0.9867, PR-AUC = 1.0000, ECE = 0.0323
- **Known Weaknesses:** Novel non-template slang, heavy transliteration outside normalized variants, and subtle social-engineering messages without links/numbers/urgency cues may yield lower confidence; always verify financial requests via official bank apps or call **1930**.
