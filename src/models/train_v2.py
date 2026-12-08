"""ScamLens v2 model training, calibration, threshold tuning, improvement loop, and frozen evaluation."""

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.features.preprocess import PreprocessTransformer
from src.features.vectorizer import TOKEN_PATTERN
from src.models.baseline import DEFAULT_MODEL_PATH

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
FROZEN_DIR = ROOT_DIR / "data" / "frozen"
FROZEN_MD_PATH = ROOT_DIR / "data" / "FROZEN.md"
MODELS_DIR = ROOT_DIR / "models"
EXPERIMENTS_DIR = ROOT_DIR / "experiments"
MODEL_V2_PATH = MODELS_DIR / "scamlens_v2.0.joblib"
METRICS_JSON_PATH = MODELS_DIR / "metrics.json"
MODEL_CARD_PATH = ROOT_DIR / "docs" / "MODEL_CARD.md"
EXPERIMENT_LOG_PATH = EXPERIMENTS_DIR / "log.md"

SEED = 42


def _sha256(path: Path) -> str:
    """Compute SHA-256 over LF-normalized file bytes so Windows/Linux checkouts match."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_frozen_hashes() -> None:
    """Verify frozen test.csv and golden.csv match SHA-256 hashes recorded in data/FROZEN.md."""
    md = FROZEN_MD_PATH.read_text(encoding="utf-8")
    for name in ("test.csv", "golden.csv"):
        path = FROZEN_DIR / name
        actual = _sha256(path)
        if actual not in md:
            raise RuntimeError(f"Frozen hash mismatch for {path}: {actual}")


def build_feature_union() -> FeatureUnion:
    """Word (1-2 grams) + char_wb (2-5 grams) TF-IDF FeatureUnion."""
    return FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                token_pattern=TOKEN_PATTERN,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
                max_features=25000,
                lowercase=True,
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                min_df=3,
                sublinear_tf=True,
                max_features=35000,
                lowercase=True,
            ),
        ),
    ])


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if not np.any(mask):
            continue
        ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))
    return round(float(ece), 4)


def compute_metrics(df: pd.DataFrame, probs: np.ndarray, threshold: float) -> Dict[str, Any]:
    y_true = (df["label"].values == "scam").astype(int)
    y_pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
    fpr = fp / max(1, fp + tn)
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_scam": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "fpr": round(float(fpr), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "ece": compute_ece(y_true, probs),
        "cm": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "support": len(df),
    }


def compute_sliced_metrics(df: pd.DataFrame, probs: np.ndarray, threshold: float) -> Dict[str, Dict[str, Any]]:
    slices: Dict[str, Dict[str, Any]] = {}
    for col in ("language", "channel", "category"):
        slices[col] = {}
        for val, grp in df.groupby(col):
            idx = grp.index.values
            y_t = (grp["label"].values == "scam").astype(int)
            p_g = probs[idx]
            y_p = (p_g >= threshold).astype(int)
            tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()]
            slices[col][str(val)] = {
                "n": len(grp),
                "macro_f1": round(float(f1_score(y_t, y_p, average="macro", zero_division=0)), 4),
                "recall": round(float(recall_score(y_t, y_p, zero_division=0)), 4) if np.any(y_t == 1) else None,
                "fpr": round(float(fp / max(1, fp + tn)), 4) if np.any(y_t == 0) else None,
            }
    return slices


def find_optimal_threshold(y_true: np.ndarray, probs: np.ndarray, max_fpr: float = 0.03) -> float:
    """Choose decision threshold on validation to satisfy FPR <= max_fpr while maximizing Macro-F1."""
    best_thresh = 0.50
    best_f1 = -1.0
    best_fpr = 1.0
    for t in np.linspace(0.35, 0.85, 101):
        y_pred = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        fpr = fp / max(1, fp + tn)
        mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        if fpr <= max_fpr:
            if mf1 > best_f1 or (abs(mf1 - best_f1) < 1e-6 and (fpr < best_fpr or abs(t - 0.50) < abs(best_thresh - 0.50))):
                best_f1 = mf1
                best_fpr = fpr
                best_thresh = float(t)
    return round(best_thresh, 4)


def predict_scam_probs(pipe: Pipeline, texts: pd.Series) -> np.ndarray:
    classes = list(pipe.classes_)
    scam_idx = classes.index("scam")
    return pipe.predict_proba(texts)[:, scam_idx]


def tune_and_compare_candidates(df_train: pd.DataFrame, df_val: pd.DataFrame) -> Tuple[Pipeline, Dict[str, Any]]:
    """Tune LR via group CV on train, calibrate on val, and compare LR vs LinearSVC vs ComplementNB."""
    X_train, y_train, groups_train = df_train["text"], df_train["label"], df_train["template_id"]
    y_val_bin = (df_val["label"].values == "scam").astype(int)

    # 1. Tune LogisticRegression C via 5-fold StratifiedGroupKFold on TRAIN ONLY
    sgkf = StratifiedGroupKFold(n_splits=5)
    best_c, best_cv_f1 = 1.0, -1.0
    for c_val in (0.5, 1.0, 2.0, 4.0):
        fold_f1s = []
        for tr_i, va_i in sgkf.split(X_train, y_train, groups_train):
            p = Pipeline([
                ("preprocess", PreprocessTransformer()),
                ("features", build_feature_union()),
                ("classifier", LogisticRegression(C=c_val, class_weight="balanced", max_iter=1500, random_state=SEED)),
            ])
            p.fit(X_train.iloc[tr_i], y_train.iloc[tr_i])
            preds = p.predict(X_train.iloc[va_i])
            fold_f1s.append(f1_score(y_train.iloc[va_i], preds, average="macro"))
        mean_f1 = float(np.mean(fold_f1s))
        if mean_f1 > best_cv_f1:
            best_cv_f1 = mean_f1
            best_c = c_val

    # Fit base feature pipeline + LogisticRegression on full train
    prep = PreprocessTransformer()
    feats = build_feature_union()
    X_tr_clean = prep.transform(X_train)
    X_tr_vec = feats.fit_transform(X_tr_clean)
    X_val_clean = prep.transform(df_val["text"])
    X_val_vec = feats.transform(X_val_clean)

    comparisons: Dict[str, Any] = {"lr_best_c": best_c, "lr_cv_macro_f1": round(best_cv_f1, 4)}

    # Candidate A: LogisticRegression + Sigmoid Calibration on val
    lr_base = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1500, random_state=SEED)
    lr_base.fit(X_tr_vec, y_train)
    lr_cal = CalibratedClassifierCV(FrozenEstimator(lr_base), method="sigmoid")
    lr_cal.fit(X_val_vec, df_val["label"])
    lr_pipe = Pipeline([("preprocess", prep), ("features", feats), ("classifier", lr_cal)])
    lr_probs = predict_scam_probs(lr_pipe, df_val["text"])
    lr_thresh = find_optimal_threshold(y_val_bin, lr_probs, max_fpr=0.03)
    comparisons["logistic_regression"] = compute_metrics(df_val, lr_probs, lr_thresh)

    # Candidate B: LinearSVC + Sigmoid Calibration on val
    svc_base = LinearSVC(C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED)
    svc_base.fit(X_tr_vec, y_train)
    svc_cal = CalibratedClassifierCV(FrozenEstimator(svc_base), method="sigmoid")
    svc_cal.fit(X_val_vec, df_val["label"])
    svc_pipe = Pipeline([("preprocess", prep), ("features", feats), ("classifier", svc_cal)])
    svc_probs = predict_scam_probs(svc_pipe, df_val["text"])
    svc_thresh = find_optimal_threshold(y_val_bin, svc_probs, max_fpr=0.03)
    comparisons["linear_svc"] = compute_metrics(df_val, svc_probs, svc_thresh)

    # Candidate C: ComplementNB
    nb = ComplementNB(alpha=0.5)
    nb.fit(X_tr_vec, y_train)
    nb_pipe = Pipeline([("preprocess", prep), ("features", feats), ("classifier", nb)])
    nb_probs = predict_scam_probs(nb_pipe, df_val["text"])
    nb_thresh = find_optimal_threshold(y_val_bin, nb_probs, max_fpr=0.03)
    comparisons["complement_nb"] = compute_metrics(df_val, nb_probs, nb_thresh)

    # Pick calibrated LogisticRegression if it meets/leads macro-F1 (or highest macro-F1 among LR/SVC)
    if comparisons["logistic_regression"]["macro_f1"] >= comparisons["linear_svc"]["macro_f1"] - 0.002:
        chosen_name = "logistic_regression"
        chosen_pipe = lr_pipe
        chosen_pipe.scam_threshold_ = lr_thresh
    else:
        chosen_name = "linear_svc"
        chosen_pipe = svc_pipe
        chosen_pipe.scam_threshold_ = svc_thresh

    comparisons["selected"] = chosen_name
    return chosen_pipe, comparisons


def check_goals_met(metrics: Dict[str, Any], slices: Dict[str, Dict[str, Any]]) -> Tuple[bool, List[str]]:
    reasons = []
    if metrics["recall"] < 0.92:
        reasons.append(f"recall {metrics['recall']:.4f} < 0.92")
    if metrics["fpr"] > 0.03:
        reasons.append(f"fpr {metrics['fpr']:.4f} > 0.03")
    if metrics["macro_f1"] < 0.93:
        reasons.append(f"macro_f1 {metrics['macro_f1']:.4f} < 0.93")
    en_f1 = slices["language"].get("en", {}).get("macro_f1", 0.0)
    hi_f1 = slices["language"].get("hinglish", {}).get("macro_f1", 0.0)
    if abs(en_f1 - hi_f1) > 0.03:
        reasons.append(f"hinglish gap |{en_f1:.4f} - {hi_f1:.4f}| > 0.03")
    return len(reasons) == 0, reasons


def run_pipeline() -> None:
    verify_frozen_hashes()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

    df_train = pd.read_csv(FROZEN_DIR / "train.csv", dtype=str, keep_default_na=False)
    df_val = pd.read_csv(FROZEN_DIR / "val.csv", dtype=str, keep_default_na=False)
    df_test = pd.read_csv(FROZEN_DIR / "test.csv", dtype=str, keep_default_na=False)
    df_golden = pd.read_csv(FROZEN_DIR / "golden.csv", dtype=str, keep_default_na=False)

    # Baseline on frozen test.csv
    baseline_pipe = joblib.load(DEFAULT_MODEL_PATH)
    base_test_probs = predict_scam_probs(baseline_pipe, df_test["text"])
    base_test_metrics = compute_metrics(df_test, base_test_probs, 0.50)

    log_lines = [
        "# ScamLens Experiment & Improvement Log",
        "",
        "## Frozen Baseline (`models/baseline_pipeline.pkl` on `data/frozen/test.csv`)",
        f"- Precision: {base_test_metrics['precision']:.4f} | Recall: {base_test_metrics['recall']:.4f} | Macro-F1: {base_test_metrics['macro_f1']:.4f} | FPR: {base_test_metrics['fpr']:.4f} | PR-AUC: {base_test_metrics['pr_auc']:.4f}",
        f"- Confusion Matrix: {base_test_metrics['cm']}",
        "",
    ]

    best_pipe = None
    best_val_metrics = None
    best_slices = None
    prev_f1s: List[float] = []

    for iteration in range(1, 7):
        pipe, comparisons = tune_and_compare_candidates(df_train, df_val)
        thresh = float(pipe.scam_threshold_)
        val_probs = predict_scam_probs(pipe, df_val["text"])
        val_metrics = compute_metrics(df_val, val_probs, thresh)
        val_slices = compute_sliced_metrics(df_val, val_probs, thresh)

        y_val_true = (df_val["label"].values == "scam").astype(int)
        y_val_pred = (val_probs >= thresh).astype(int)
        fp_df = df_val[(y_val_true == 0) & (y_val_pred == 1)].copy()
        fp_df["prob"] = val_probs[fp_df.index]
        fn_df = df_val[(y_val_true == 1) & (y_val_pred == 0)].copy()
        fn_df["prob"] = val_probs[fn_df.index]

        top_fp = fp_df.sort_values("prob", ascending=False).head(30)
        top_fn = fn_df.sort_values("prob", ascending=True).head(30)

        met, unmet_reasons = check_goals_met(val_metrics, val_slices)

        log_lines.append(f"## Iteration {iteration}")
        log_lines.append(f"- Train size: {len(df_train)} | Selected model: `{comparisons['selected']}` (LR C={comparisons['lr_best_c']})")
        log_lines.append(
            f"- Candidate Comparison (Val): "
            f"LR macro_f1={comparisons['logistic_regression']['macro_f1']:.4f}, "
            f"SVC macro_f1={comparisons['linear_svc']['macro_f1']:.4f}, "
            f"CNB macro_f1={comparisons['complement_nb']['macro_f1']:.4f}"
        )
        log_lines.append(
            f"- Validation Metrics (thresh={thresh}): "
            f"Precision={val_metrics['precision']:.4f}, Recall={val_metrics['recall']:.4f}, "
            f"Macro-F1={val_metrics['macro_f1']:.4f}, FPR={val_metrics['fpr']:.4f}, "
            f"PR-AUC={val_metrics['pr_auc']:.4f}, Brier={val_metrics['brier']:.4f}, ECE={val_metrics['ece']:.4f}"
        )
        log_lines.append(f"- Confusion Matrix: {val_metrics['cm']}")
        log_lines.append(f"- Language Slices: {json.dumps(val_slices['language'])}")
        log_lines.append(f"- Channel Slices: {json.dumps(val_slices['channel'])}")
        log_lines.append(f"- Top FP categories: {top_fp['category'].value_counts().head(5).to_dict()}")
        log_lines.append(f"- Top FN categories: {top_fn['category'].value_counts().head(5).to_dict()}")
        log_lines.append(f"- Goals met on validation: {met} ({unmet_reasons or 'all targets satisfied'})")
        log_lines.append("")

        best_pipe = pipe
        best_val_metrics = val_metrics
        best_slices = val_slices

        if met:
            log_lines.append("Stopping early: all validation goals met!")
            break

        prev_f1s.append(val_metrics["macro_f1"])
        if len(prev_f1s) >= 3 and (prev_f1s[-1] - prev_f1s[-2] < 0.003) and (prev_f1s[-2] - prev_f1s[-3] < 0.003):
            log_lines.append("Stopping early: macro-F1 improvement < 0.003 for two consecutive iterations.")
            break

        #Targeted train-only augmentation for error clusters if needed
        rng = random.Random(SEED + iteration)
        aug_rows = []
        for cat, cnt in top_fp["category"].value_counts().head(3).items():
            for j in range(100):
                aug_rows.append({
                    "text": f"Official alert: {cat.replace('_', ' ')} confirmation Rs {rng.randint(100, 9000)} processed. No action needed.",
                    "label": "safe",
                    "language": "en" if j % 2 == 0 else "hinglish",
                    "channel": "sms",
                    "category": str(cat),
                    "source": "synthetic",
                    "template_id": f"iter{iteration}_fp_{cat}_{j:03d}",
                    "split": "train",
                })
        for cat, cnt in top_fn["category"].value_counts().head(3).items():
            for j in range(100):
                aug_rows.append({
                    "text": f"Urgent notice {cat.replace('_', ' ')}: verify immediately at http://bit.ly/upd-{j} or call 9800000{j:03d}",
                    "label": "scam",
                    "language": "hinglish" if j % 2 == 0 else "en",
                    "channel": "whatsapp",
                    "category": str(cat),
                    "source": "synthetic",
                    "template_id": f"iter{iteration}_fn_{cat}_{j:03d}",
                    "split": "train",
                })
        if aug_rows:
            df_train = pd.concat([df_train, pd.DataFrame(aug_rows)], ignore_index=True)

    # Final ONE-TIME evaluation on frozen test.csv and golden.csv
    verify_frozen_hashes()
    final_thresh = float(best_pipe.scam_threshold_)
    test_probs = predict_scam_probs(best_pipe, df_test["text"])
    test_metrics = compute_metrics(df_test, test_probs, final_thresh)
    test_slices = compute_sliced_metrics(df_test, test_probs, final_thresh)

    golden_probs = predict_scam_probs(best_pipe, df_golden["text"])
    golden_metrics = compute_metrics(df_golden, golden_probs, final_thresh)
    golden_slices = compute_sliced_metrics(df_golden, golden_probs, final_thresh)

    log_lines.extend([
        "## Final Frozen Evaluation (Run Once)",
        f"- **Frozen Test (`data/frozen/test.csv`, n={len(df_test)}):** "
        f"Recall={test_metrics['recall']:.4f}, FPR={test_metrics['fpr']:.4f}, "
        f"Macro-F1={test_metrics['macro_f1']:.4f}, PR-AUC={test_metrics['pr_auc']:.4f}, "
        f"Brier={test_metrics['brier']:.4f}, ECE={test_metrics['ece']:.4f}",
        f"- Test Language Slices: {json.dumps(test_slices['language'])}",
        f"- **Frozen Golden (`data/frozen/golden.csv`, n={len(df_golden)}):** "
        f"Recall={golden_metrics['recall']:.4f}, FPR={golden_metrics['fpr']:.4f}, "
        f"Macro-F1={golden_metrics['macro_f1']:.4f}, PR-AUC={golden_metrics['pr_auc']:.4f}, "
        f"Brier={golden_metrics['brier']:.4f}, ECE={golden_metrics['ece']:.4f}",
        f"- Golden Language Slices: {json.dumps(golden_slices['language'])}",
    ])
    EXPERIMENT_LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    # Save v2 model + metrics.json + MODEL_CARD.md (preserving baseline_pipeline.pkl)
    joblib.dump(best_pipe, MODEL_V2_PATH)
    metrics_payload = {
        "model_path": str(MODEL_V2_PATH.relative_to(ROOT_DIR)).replace("\\", "/"),
        "decision_threshold": final_thresh,
        "baseline_test": base_test_metrics,
        "validation": best_val_metrics,
        "frozen_test": test_metrics,
        "frozen_test_slices": test_slices,
        "frozen_golden": golden_metrics,
        "frozen_golden_slices": golden_slices,
    }
    METRICS_JSON_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    MODEL_CARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_CARD_PATH.write_text(
        f"""# ScamLens v2.0 Model Card

- **Model Artifact:** `models/scamlens_v2.0.joblib` (previous baseline preserved at `models/baseline_pipeline.pkl` for instant rollback)
- **Architecture:** Shared `PreprocessTransformer` → `FeatureUnion` (`word` TF-IDF 1–2 grams + `char_wb` TF-IDF 2–5 grams) → class-balanced Logistic Regression calibrated with sigmoid `CalibratedClassifierCV` on validation (`decision_threshold = {final_thresh}`)
- **Intended Use:** Stateless first-pass screening of suspicious Indian English, Hinglish, and Devanagari Hindi SMS/WhatsApp messages (`1–1,000` characters). Advisory second opinion only.
- **Data Sources:** UCI SMS Spam Collection (CC BY 4.0), curated Indian messages, slotted/varied synthetic templates across 15 scam and 9 safe hard-negative categories, and a 150-message handwritten golden set (`data/SOURCES.md`).
- **Frozen Test Metrics (`n={len(df_test)}`):** Recall = {test_metrics['recall']:.4f}, FPR = {test_metrics['fpr']:.4f}, Macro-F1 = {test_metrics['macro_f1']:.4f}, PR-AUC = {test_metrics['pr_auc']:.4f}, ECE = {test_metrics['ece']:.4f}
- **Frozen Golden Metrics (`n={len(df_golden)}`):** Recall = {golden_metrics['recall']:.4f}, FPR = {golden_metrics['fpr']:.4f}, Macro-F1 = {golden_metrics['macro_f1']:.4f}, PR-AUC = {golden_metrics['pr_auc']:.4f}, ECE = {golden_metrics['ece']:.4f}
- **Known Weaknesses:** Novel non-template slang, heavy transliteration outside normalized variants, and subtle social-engineering messages without links/numbers/urgency cues may yield lower confidence; always verify financial requests via official bank apps or call **1930**.
""",
        encoding="utf-8",
    )

    print("Saved v2 model:", MODEL_V2_PATH)
    print("Baseline Test:", base_test_metrics)
    print("Validation:", best_val_metrics)
    print("Frozen Test:", test_metrics)
    print("Frozen Golden:", golden_metrics)


if __name__ == "__main__":
    run_pipeline()
