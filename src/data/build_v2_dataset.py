"""Build the unified ScamLens v2 dataset, 150-message golden set, and frozen 70/15/15 group-stratified splits."""

import hashlib
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
FROZEN_DIR = ROOT_DIR / "data" / "frozen"
MASTER_CSV_PATH = ROOT_DIR / "data" / "scamlens_dataset.csv"
SOURCES_MD_PATH = ROOT_DIR / "data" / "SOURCES.md"
FROZEN_MD_PATH = ROOT_DIR / "data" / "FROZEN.md"

SEED = 42

SLOTS: Dict[str, List[str]] = {
    "bank": ["SBI", "HDFC Bank", "ICICI Bank", "Axis Bank", "Kotak Bank", "PNB", "Bank of Baroda", "Canara Bank"],
    "upi": ["PhonePe", "GPay", "Paytm", "BHIM UPI", "Amazon Pay"],
    "courier": ["India Post", "Delhivery", "BlueDart", "DTDC", "Ecom Express", "Shadowfax"],
    "brand": ["Amazon", "Flipkart", "Swiggy", "Zomato", "Blinkit", "BigBasket", "Myntra"],
    "utility": ["BSES", "Tata Power", "MSEDCL", "BESCOM", "Adani Electricity", "UPPCL"],
    "telecom": ["Jio", "Airtel", "Vi", "BSNL"],
    "amt": ["Rs 499", "Rs 1,250", "Rs 2,499", "Rs 4,999", "Rs 12,500", "Rs 25,000", "Rs 50,000", "Rs 1,500", "₹999", "₹3,500"],
    "small_amt": ["Rs 15", "Rs 25", "Rs 35", "Rs 49", "₹19", "₹29", "Rs 50"],
    "big_amt": ["Rs 25 Lakh", "Rs 10 Lakh", "Rs 5,00,000", "₹15 Lakh", "Rs 50,000", "Rs 1,20,000"],
    "phone": ["9800000011", "9800000022", "9700000033", "9100000044", "8800000055", "7000000066"],
    "url": [
        "http://bit.ly/verify-kyc-in",
        "https://tinyurl.com/update-now-in",
        "http://cutt.ly/claim-reward-9",
        "https://t.me/earn_daily_task_in",
        "http://rb.gy/fast-refund-now",
        "http://kyc-update-portal.top/verify",
        "https://parcel-reschedule.xyz/pay",
        "http://bill-update-desk.cc/now",
    ],
    "acct": ["XX4821", "XX9012", "XX3317", "XX7654", "XX1190"],
    "otp": ["482910", "739104", "519283", "840291", "629471"],
    "time": ["9:30 PM", "8:00 PM", "10:00 PM", "2 hours", "30 mins", "today midnight"],
    "name": ["Rahul", "Priya", "Amit", "Neha", "Rohan", "Anjali", "Vikram", "Pooja", "Suresh"],
    "merchant": ["BigBazaar", "Reliance Fresh", "DMart", "Apollo Pharmacy", "Metro Rail", "IRCTC", "BookMyShow"],
}

SCAM_OPENERS = {
    "en": [
        "", "URGENT:", "FINAL NOTICE:", "SECURITY ALERT:", "IMPORTANT UPDATE:",
        "ATTENTION USER:", "OFFICIAL DESK:", "ACTION REQUIRED:", "SYSTEM WARNING:", "PRIORITY:",
    ],
    "hinglish": [
        "", "Zaroori soochana:", "Aakhiri chetavani:", "Dhyan dein:", "Turant padhein:",
        "Alert:", "Priye grahak:", "Sarkari update:", "Vishesh soochana:", "Fatafat dekhein:",
    ],
    "hi": [
        "", "जरूरी सूचना:", "अंतिम चेतावनी:", "तुरंत ध्यान दें:", "महत्वपूर्ण अलर्ट:", "ग्राहक सूचना:",
    ],
}

SCAM_CLOSERS = {
    "en": [
        "", "Do not ignore.", "Act within 2 hours.", "Verify before midnight.",
        "Avoid automatic suspension.", "Delay will attract penalty.", "Reply YES to confirm.",
        "Failure to act will freeze access.", "Complete step immediately.",
    ],
    "hinglish": [
        "", "Isse andekha na karein.", "Aaj raat se pehle poora karein.", "Der karne par penalty lagegi.",
        "Turant process complete karein.", "Samay seema sirf 2 ghante hai.", "Nahi karne par service ruk jayegi.",
        "Abhi verify karna zaroori hai.", "Jaldi action lein.",
    ],
    "hi": [
        "", "इसे अनदेखा न करें।", "आज रात से पहले पूरा करें।", "देरी होने पर सेवा बंद हो जाएगी।", "तुरंत कार्रवाई करें।",
    ],
}

SAFE_OPENERS = {
    "en": ["", "Update:", "Alert:", "Info:", "Notification:", "Reminder:", "Dear Member,", "Service Msg:"],
    "hinglish": ["", "Namaste:", "Update:", "Soochana:", "Reminder:", "Aapke liye:", "Info:", "Suniyega:"],
    "hi": ["", "सूचना:", "अपडेट:", "नमस्ते:", "रिमाइंडर:"],
}

SAFE_CLOSERS = {
    "en": ["", "Thank you.", "Have a good day.", "Check official app for details.", "No action needed.", "Stay safe."],
    "hinglish": ["", "Dhanyavaad.", "App par status check kar sakte hain.", "Koi dikkat ho toh official app dekhein.", "Shubh din."],
    "hi": ["", "धन्यवाद।", "आधिकारिक ऐप पर विवरण देखें।", "शुभ दिन।"],
}

CHAT_OPENERS = [
    "", "Arre", "Bhai", "Yaar", "Sun", "Hey", "Oye", "Suno na", "Good morning", "Hi", "Boss", "Dost",
]
CHAT_CLOSERS = [
    "", "batana mujhe.", "free ho toh reply karna.", "call kar lena.", "samay par milte hain.",
    "okay?", "jaldi reply de.", "thanks yaar.", "milte hain shaam ko.", "chal theek hai.",
]

HINGLISH_VARIANTS = [
    ("karein", ["karein", "karen", "kijiye", "karo", "kre"]),
    ("turant", ["turant", "turnt", "abhi", "jaldi", "fatafat"]),
    ("aapka", ["aapka", "apka", "aap ka"]),
    ("aapko", ["aapko", "apko", "aap ko"]),
    ("nahi", ["nahi", "nahin", "nhi"]),
    ("bijli", ["bijli", "bijlee"]),
    ("khata", ["khata", "khaata"]),
    ("paise", ["paise", "paisa", "rupaye"]),
    ("bheje", ["bheje", "bhejein", "bhejo"]),
]

LEET_MAP = [
    ("update", "upd@te"), ("blocked", "bl0cked"), ("verify", "v3rify"), ("kyc", "K Y C"),
    ("otp", "O T P"), ("upi", "U P I"), ("pan", "P A N"), ("loan", "l0an"), ("free", "fr33"), ("bank", "b@nk"),
]

TYPO_MAP = [
    ("immediately", "immediatly"), ("customer", "custmer"), ("account", "acount"),
    ("connection", "conection"), ("receive", "recieve"), ("verification", "verfication"),
]

SCAM_EMOJIS = ["🚨", "⚠️", "💰", "🎉", "⚡", "🔒", "📦"]
SAFE_EMOJIS = ["😊", "👍", "🙏", "✅", "📦", "☕"]


def sanitize_pii(text: str) -> str:
    text = re.sub(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?[6-9]\d{9}(?!\d)", "9800000000", text)
    text = re.sub(r"(?<!\d)0[789]\d{8,10}(?!\d)", "08000000000", text)
    return text


def fill_slots(tmpl: str, rng: random.Random) -> str:
    out = tmpl
    for key, vals in SLOTS.items():
        token = "{" + key + "}"
        while token in out:
            out = out.replace(token, rng.choice(vals), 1)
    return out


def apply_variation(text: str, label: str, language: str, rng: random.Random) -> str:
    t = text
    if language == "hinglish":
        for base, choices in HINGLISH_VARIANTS:
            if re.search(rf"\b{base}\b", t, flags=re.IGNORECASE) and rng.random() < 0.45:
                t = re.sub(rf"\b{base}\b", rng.choice(choices), t, count=1, flags=re.IGNORECASE)
    if label == "scam" and rng.random() < 0.16:
        src, dst = rng.choice(LEET_MAP)
        t = re.sub(rf"\b{src}\b", dst, t, count=1, flags=re.IGNORECASE)
    if rng.random() < 0.12:
        src, dst = rng.choice(TYPO_MAP)
        t = re.sub(rf"\b{src}\b", dst, t, count=1, flags=re.IGNORECASE)
    if rng.random() < 0.08:
        t = t.upper() if rng.random() < 0.4 else t.lower()
    if rng.random() < 0.14:
        t = t.replace(" ", "  ", 1)
    if rng.random() < 0.18:
        emoji = rng.choice(SCAM_EMOJIS if label == "scam" else SAFE_EMOJIS)
        t = f"{emoji} {t}" if rng.random() < 0.5 else f"{t} {emoji}"
    if '"' not in t and rng.random() < 0.08:
        t = re.sub(r"(https?://\S+)", r'"\1"', t)
    return t.strip()


def norm_dedup_key(text: str) -> str:
    t = text.lower()
    t = re.sub(r"https?://\S+|www\.\S+", "<url>", t)
    t = re.sub(r"\d+", "<n>", t)
    t = re.sub(r"[^\w\s<>]", "", t)
    return re.sub(r"\s+", " ", t).strip()


from src.data.build_v2_dataset_catalog import GOLDEN_MESSAGES, SAFE_TEMPLATES, SCAM_TEMPLATES  # noqa: E402


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_synthetic_rows(rng: random.Random) -> List[Dict[str, str]]:
    """Expand templates via (opener, core, closer) composition with distinct template_ids."""
    rows: List[Dict[str, str]] = []

    for cat, lang, chan, tmpls in SCAM_TEMPLATES:
        openers = SCAM_OPENERS[lang]
        closers = SCAM_CLOSERS[lang]
        combos = [
            (oi, ci, cli)
            for oi in range(len(openers))
            for ci in range(len(tmpls))
            for cli in range(len(closers))
        ]
        rng.shuffle(combos)
        target = 155 if lang == "hinglish" else (110 if lang == "en" else 75)
        for oi, ci, cli in combos[:target]:
            parts = [p for p in (openers[oi], fill_slots(tmpls[ci], rng), closers[cli]) if p]
            text = apply_variation(" ".join(parts), "scam", lang, rng)
            chan_i = chan if rng.random() < 0.7 else ("whatsapp" if chan == "sms" else "sms")
            tmpl_id = f"scam_{cat}_{lang}_{ci:02d}_{oi % 4}"
            rows.append({
                "text": text,
                "label": "scam",
                "language": lang,
                "channel": chan_i,
                "category": cat,
                "source": "synthetic",
                "template_id": tmpl_id,
            })

    for cat, lang, chan, tmpls in SAFE_TEMPLATES:
        if cat == "casual_hinglish_chat" and lang == "hinglish":
            combos = [
                (oi, ci, cli)
                for oi in range(len(CHAT_OPENERS))
                for ci in range(len(tmpls))
                for cli in range(len(CHAT_CLOSERS))
            ]
            rng.shuffle(combos)
            for oi, ci, cli in combos[:1800]:
                parts = [p for p in (CHAT_OPENERS[oi], fill_slots(tmpls[ci], rng), CHAT_CLOSERS[cli]) if p]
                text = apply_variation(" ".join(parts), "safe", lang, rng)
                tmpl_id = f"safe_{cat}_{lang}_{ci:02d}_{oi % 4}"
                rows.append({
                    "text": text,
                    "label": "safe",
                    "language": lang,
                    "channel": "whatsapp",
                    "category": cat,
                    "source": "synthetic",
                    "template_id": tmpl_id,
                })
        else:
            openers = SAFE_OPENERS[lang]
            closers = SAFE_CLOSERS[lang]
            combos = [
                (oi, ci, cli)
                for oi in range(len(openers))
                for ci in range(len(tmpls))
                for cli in range(len(closers))
            ]
            rng.shuffle(combos)
            target = 135 if lang == "hinglish" else (75 if lang == "en" else 55)
            for oi, ci, cli in combos[:target]:
                parts = [p for p in (openers[oi], fill_slots(tmpls[ci], rng), closers[cli]) if p]
                text = apply_variation(" ".join(parts), "safe", lang, rng)
                chan_i = chan if rng.random() < 0.7 else ("whatsapp" if chan == "sms" else "sms")
                tmpl_id = f"safe_{cat}_{lang}_{ci:02d}_{oi % 4}"
                rows.append({
                    "text": text,
                    "label": "safe",
                    "language": lang,
                    "channel": chan_i,
                    "category": cat,
                    "source": "synthetic",
                    "template_id": tmpl_id,
                })
    return rows


def build_dataset_and_frozen_splits() -> None:
    rng = random.Random(SEED)
    FROZEN_DIR.mkdir(parents=True, exist_ok=True)

    golden_rows = []
    for idx, (text, label, lang, chan, cat) in enumerate(GOLDEN_MESSAGES, start=1):
        golden_rows.append({
            "text": text.strip(),
            "label": label,
            "language": lang,
            "channel": chan,
            "category": cat,
            "source": "handwritten",
            "template_id": f"golden_{idx:03d}",
            "split": "golden",
        })
    df_golden = pd.DataFrame(golden_rows)
    seen_keys = {norm_dedup_key(t) for t in df_golden["text"]}
    seen_exact = set(df_golden["text"])

    df_uci = pd.read_csv(RAW_DIR / "uci_sms_spam.csv", dtype=str, keep_default_na=False)
    pool_rows: List[Dict[str, str]] = []
    for idx, row in df_uci.iterrows():
        raw_text = sanitize_pii(str(row["text"]).strip())
        if not raw_text:
            continue
        k = norm_dedup_key(raw_text)
        if raw_text in seen_exact or k in seen_keys:
            continue
        seen_exact.add(raw_text)
        seen_keys.add(k)
        lbl = str(row["label"]).strip().lower()
        if lbl not in ("scam", "safe"):
            continue
        pool_rows.append({
            "text": raw_text,
            "label": lbl,
            "language": "en",
            "channel": "sms",
            "category": "uci_spam" if lbl == "scam" else "uci_ham",
            "source": "real",
            "template_id": f"uci_{idx:05d}",
        })

    df_indian = pd.read_csv(RAW_DIR / "indian_scam_messages.csv", dtype=str, keep_default_na=False)
    for idx, row in df_indian.iterrows():
        raw_text = sanitize_pii(str(row["text"]).strip())
        if not raw_text:
            continue
        k = norm_dedup_key(raw_text)
        if raw_text in seen_exact or k in seen_keys:
            continue
        seen_exact.add(raw_text)
        seen_keys.add(k)
        lbl = str(row["label"]).strip().lower()
        lang = str(row.get("language", "en")).strip().lower() or "en"
        cat = str(row.get("category", "indian_curated")).strip().lower() or "indian_curated"
        pool_rows.append({
            "text": raw_text,
            "label": lbl,
            "language": lang if lang in ("en", "hinglish", "hi") else "en",
            "channel": "sms",
            "category": cat,
            "source": "real",
            "template_id": f"indian_{idx:04d}",
        })

    for r in generate_synthetic_rows(rng):
        t = r["text"].strip()
        k = norm_dedup_key(t)
        if not t or t in seen_exact or k in seen_keys:
            continue
        seen_exact.add(t)
        seen_keys.add(k)
        pool_rows.append(r)

    df_pool = pd.DataFrame(pool_rows).reset_index(drop=True)

    strata = df_pool["label"] + "_" + df_pool["language"]
    groups = df_pool["template_id"]

    sgkf_outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    folds = list(sgkf_outer.split(df_pool, strata, groups))
    temp_idx = np.concatenate([folds[0][1], folds[1][1], folds[2][1]])
    train_mask = np.ones(len(df_pool), dtype=bool)
    train_mask[temp_idx] = False

    df_train = df_pool[train_mask].copy()
    df_temp = df_pool[~train_mask].copy().reset_index(drop=True)

    sgkf_inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED)
    temp_strata = df_temp["label"] + "_" + df_temp["language"]
    val_rel, test_rel = next(sgkf_inner.split(df_temp, temp_strata, df_temp["template_id"]))

    df_val = df_temp.iloc[val_rel].copy()
    df_test = df_temp.iloc[test_rel].copy()

    df_train["split"] = "train"
    df_val["split"] = "val"
    df_test["split"] = "test"

    cols = ["text", "label", "language", "channel", "category", "source", "template_id", "split"]
    df_train = df_train[cols].reset_index(drop=True)
    df_val = df_val[cols].reset_index(drop=True)
    df_test = df_test[cols].reset_index(drop=True)
    df_golden = df_golden[cols].reset_index(drop=True)

    t_sets = {
        "train": set(df_train["template_id"]),
        "val": set(df_val["template_id"]),
        "test": set(df_test["template_id"]),
        "golden": set(df_golden["template_id"]),
    }
    for a in t_sets:
        for b in t_sets:
            if a < b:
                overlap = t_sets[a].intersection(t_sets[b])
                assert not overlap, f"Template leakage between {a} and {b}: {list(overlap)[:5]}"

    df_train.to_csv(FROZEN_DIR / "train.csv", index=False, encoding="utf-8")
    df_val.to_csv(FROZEN_DIR / "val.csv", index=False, encoding="utf-8")
    df_test.to_csv(FROZEN_DIR / "test.csv", index=False, encoding="utf-8")
    df_golden.to_csv(FROZEN_DIR / "golden.csv", index=False, encoding="utf-8")

    df_all = pd.concat([df_train, df_val, df_test, df_golden], ignore_index=True)
    df_all.to_csv(MASTER_CSV_PATH, index=False, encoding="utf-8")

    SOURCES_MD_PATH.write_text(
        """# ScamLens Data Sources & Licences

| Source | Rows in Master CSV | Source Tag | Licence / Origin | Notes |
| --- | --- | --- | --- | --- |
| UCI SMS Spam Collection (`data/raw/uci_sms_spam.csv`) | Real English SMS corpus | `real` | CC BY 4.0 / Public UCI ML Repository | Phone numbers sanitized to placeholders; duplicates removed |
| Curated Indian Scam & Genuine Alerts (`data/raw/indian_scam_messages.csv`) | Indian English & Hinglish SMS/WhatsApp | `real` | Original project dataset (MIT) | Deduplicated and assigned category/language metadata |
| Synthetic Indian Scam & Hard-Negative Templates (`src/data/build_v2_dataset.py`) | Slotted EN / Hinglish / Devanagari Hindi templates | `synthetic` | Original project generator (MIT) | Covers 15 Indian scam categories and 9 safe hard-negative categories with spelling, leetspeak, emoji, casing, and typo variations |
| Golden Evaluation Set (`data/frozen/golden.csv`) | 150 handwritten messages (75 scam, 75 safe) | `handwritten` | Original project benchmark (MIT) | Frozen mixed-language benchmark across EN, Hinglish, and Hindi |

All data is strictly public or synthetic/handwritten; zero private chats were scraped or included.
""",
        encoding="utf-8",
    )

    test_hash = _file_sha256(FROZEN_DIR / "test.csv")
    golden_hash = _file_sha256(FROZEN_DIR / "golden.csv")
    FROZEN_MD_PATH.write_text(
        f"""# Frozen Evaluation Datasets

These files are **strictly frozen**. Never train on them, never tune hyperparameters or thresholds on them, and never append examples after freeze. Verify these SHA-256 hashes before every final evaluation.

| File | Rows | SHA-256 |
| --- | --- | --- |
| `data/frozen/test.csv` | {len(df_test)} | `{test_hash}` |
| `data/frozen/golden.csv` | {len(df_golden)} | `{golden_hash}` |
""",
        encoding="utf-8",
    )

    print("Master CSV rows:", len(df_all))
    print("Label counts:", df_all["label"].value_counts().to_dict())
    print("Language counts:", df_all["language"].value_counts().to_dict())
    print("Hinglish %:", round((df_all["language"] == "hinglish").mean() * 100, 2))
    print("Split sizes:", {s: len(df_all[df_all["split"] == s]) for s in ["train", "val", "test", "golden"]})
    print("Frozen test SHA-256:", test_hash)
    print("Frozen golden SHA-256:", golden_hash)


if __name__ == "__main__":
    build_dataset_and_frozen_splits()
