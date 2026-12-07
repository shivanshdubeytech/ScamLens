# ScamLens Experiment & Improvement Log

## Frozen Baseline (`models/baseline_pipeline.pkl` on `data/frozen/test.csv`)
- Precision: 0.8088 | Recall: 0.9789 | Macro-F1: 0.8936 | FPR: 0.1671 | PR-AUC: 0.9857
- Confusion Matrix: {'tp': 880, 'fp': 208, 'tn': 1037, 'fn': 19}

## Iteration 1
- Train size: 9620 | Selected model: `logistic_regression` (LR C=4.0)
- Candidate Comparison (Val): LR macro_f1=0.9942, SVC macro_f1=0.9947, CNB macro_f1=0.9730
- Validation Metrics (thresh=0.48): Precision=0.9961, Recall=0.9898, Macro-F1=0.9942, FPR=0.0025, PR-AUC=0.9983, Brier=0.0053, ECE=0.0032
- Confusion Matrix: {'tp': 773, 'fp': 3, 'tn': 1204, 'fn': 8}
- Language Slices: {"en": {"n": 1096, "macro_f1": 0.9889, "recall": 0.975, "fpr": 0.0026}, "hi": {"n": 158, "macro_f1": 1.0, "recall": 1.0, "fpr": 0.0}, "hinglish": {"n": 734, "macro_f1": 0.9986, "recall": 1.0, "fpr": 0.0025}}
- Channel Slices: {"sms": {"n": 1258, "macro_f1": 0.9902, "recall": 0.9812, "fpr": 0.0036}, "whatsapp": {"n": 730, "macro_f1": 1.0, "recall": 1.0, "fpr": 0.0}}
- Top FP categories: {'uci_ham': 2, 'bank_otp': 1}
- Top FN categories: {'uci_spam': 8}
- Goals met on validation: True (all targets satisfied)

Stopping early: all validation goals met!
## Final Frozen Evaluation (Run Once)
- **Frozen Test (`data/frozen/test.csv`, n=2144):** Recall=0.9922, FPR=0.0024, Macro-F1=0.9952, PR-AUC=0.9998, Brier=0.0036, ECE=0.0056
- Test Language Slices: {"en": {"n": 1108, "macro_f1": 0.9892, "recall": 0.9787, "fpr": 0.0039}, "hi": {"n": 180, "macro_f1": 1.0, "recall": 1.0, "fpr": 0.0}, "hinglish": {"n": 856, "macro_f1": 1.0, "recall": 1.0, "fpr": 0.0}}
- **Frozen Golden (`data/frozen/golden.csv`, n=150):** Recall=1.0000, FPR=0.0267, Macro-F1=0.9867, PR-AUC=1.0000, Brier=0.0074, ECE=0.0323
- Golden Language Slices: {"en": {"n": 68, "macro_f1": 1.0, "recall": 1.0, "fpr": 0.0}, "hi": {"n": 24, "macro_f1": 1.0, "recall": 1.0, "fpr": 0.0}, "hinglish": {"n": 58, "macro_f1": 0.9655, "recall": 1.0, "fpr": 0.0645}}
