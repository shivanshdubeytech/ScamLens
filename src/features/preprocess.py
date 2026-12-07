"""Shared text preprocessing and token normalization module for ScamLens (training + API)."""

import re
from typing import Iterable, List, Union
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

URL_REGEX = re.compile(
    r"(?:https?://|www\.)\S+"
    r"|t\.me/\S+"
    r"|bit\.ly/\S+"
    r"|tinyurl\.com/\S+"
    r"|cutt\.ly/\S+"
    r"|rb\.gy/\S+"
    r"|\b[a-zA-Z0-9.-]+\.(?:com|org|in|net|cc|top|site|fun|online|xyz|link|info|me|pw|co)(?:/\S*)?",
    re.IGNORECASE,
)

AMOUNT_REGEX = re.compile(
    r"(?:rs\.?|inr|₹)\s*[\d,]+(?:\.\d+)?(?:\s*(?:lakh|crore|thousand|k))?\b",
    re.IGNORECASE,
)

PHONE_REGEX = re.compile(
    r"(?:\+91[\s-]?)?[6-9]\d{9}\b|(?:\+91[\s-]?)?\d{5}[\s-]?\d{5}\b",
)

NUMBER_REGEX = re.compile(r"\b\d+(?:[.,:]\d+)*\b")

CONTRACTIONS = {
    "won't": "will not",
    "can't": "cannot",
    "n't": " not",
    "'re": " are",
    "'s": " is",
    "'d": " would",
    "'ll": " will",
    "'t": " not",
    "'ve": " have",
    "'m": " am",
}

SPACED_ACRONYM_PATTERNS = [
    (re.compile(r"\bk\s+y\s+c\b", re.IGNORECASE), "kyc"),
    (re.compile(r"\bo\s+t\s+p\b", re.IGNORECASE), "otp"),
    (re.compile(r"\bu\s+p\s+i\b", re.IGNORECASE), "upi"),
    (re.compile(r"\bp\s+a\s+n\b", re.IGNORECASE), "pan"),
    (re.compile(r"\ba\s+t\s+m\b", re.IGNORECASE), "atm"),
    (re.compile(r"\bp\s+i\s+n\b", re.IGNORECASE), "pin"),
    (re.compile(r"\bs\s+b\s+i\b", re.IGNORECASE), "sbi"),
    (re.compile(r"\bc\s+v\s+v\b", re.IGNORECASE), "cvv"),
]

LEET_NORMALIZATIONS = {
    "upd@te": "update",
    "bl0cked": "blocked",
    "v3rify": "verify",
    "l0an": "loan",
    "fr33": "free",
    "b@nk": "bank",
    "p@n": "pan",
    "0tp": "otp",
    "c@sh": "cash",
    "w1n": "win",
    "cl@im": "claim",
    "ac0unt": "account",
}

HINGLISH_NORMALIZATIONS = {
    "karen": "karein",
    "kijiye": "karein",
    "kre": "karein",
    "turnt": "turant",
    "apka": "aapka",
    "apko": "aapko",
    "nahin": "nahi",
    "nhi": "nahi",
    "bijlee": "bijli",
    "khaata": "khata",
    "rupaye": "paise",
    "bhejein": "bheje",
    "bhejo": "bheje",
    "kyonki": "kyunki",
}

_EDGE_PUNCT_CHARS = "\"'.,!?;:()[]{}*_~`|\\<>"


def expand_contractions(text: str) -> str:
    """Expand common English contractions."""
    for contraction, expansion in CONTRACTIONS.items():
        text = re.sub(re.escape(contraction), expansion, text, flags=re.IGNORECASE)
    return text


def _strip_edge_punctuation(token: str) -> str:
    """Strip ASCII edge punctuation while preserving special <tag> placeholders."""
    if re.fullmatch(r"<[a-zA-Z]+>", token):
        return token.lower()
    # Keep trailing punctuation off URLs before URL matching, and strip edges safely
    cleaned = token.strip(_EDGE_PUNCT_CHARS)
    return cleaned


def preprocess_text(text: Union[str, None]) -> str:
    """Normalize raw SMS/WhatsApp text into standard tokens for both training and API.

    Transformations:
    - Null / empty handling & contraction expansion
    - URLs -> <url>, Indian phone numbers -> <phone>, currency amounts -> <amount>, numbers -> <num>
    - Lowercasing
    - Spaced acronyms (e.g. 'k y c' -> 'kyc') and common leetspeak normalization
    - Hinglish spelling variant normalization
    - Token-edge ASCII punctuation stripping (preserving Devanagari characters)
    - Whitespace collapsing
    """
    if text is None or not isinstance(text, str):
        return ""

    t = text.strip()
    if not t:
        return ""

    # 1. Strip surrounding quotes around tokens so URLs like "bit.ly/xyz" normalize cleanly
    t = " ".join(tok.strip("\"'()[]") for tok in t.split())

    # 2. Expand contractions
    t = expand_contractions(t)

    # 3. Replace URLs, Currency Amounts, Phone numbers, and remaining Numbers
    t = URL_REGEX.sub(" <url> ", t)
    t = AMOUNT_REGEX.sub(" <amount> ", t)
    t = PHONE_REGEX.sub(" <phone> ", t)
    t = NUMBER_REGEX.sub(" <num> ", t)

    # 4. Lowercase
    t = t.lower()

    # 5. Normalize spaced acronyms (k y c -> kyc)
    for pat, repl in SPACED_ACRONYM_PATTERNS:
        t = pat.sub(repl, t)

    # 6. Token-edge punctuation stripping + leetspeak + Hinglish variant normalization
    normalized_tokens: List[str] = []
    for tok in t.split():
        if re.fullmatch(r"<(?:url|amount|phone|num)>", tok):
            normalized_tokens.append(tok)
            continue
        tok = _strip_edge_punctuation(tok)
        if not tok:
            continue
        tok = LEET_NORMALIZATIONS.get(tok, tok)
        tok = HINGLISH_NORMALIZATIONS.get(tok, tok)
        if tok:
            normalized_tokens.append(tok)

    return re.sub(r"\s+", " ", " ".join(normalized_tokens)).strip()


class PreprocessTransformer(BaseEstimator, TransformerMixin):
    """Scikit-Learn compatible transformer for text preprocessing pipeline."""

    def fit(self, X: Iterable[str], y: None = None):
        return self

    def transform(self, X: Iterable[str]) -> List[str]:
        if isinstance(X, pd.Series):
            return X.fillna("").apply(preprocess_text).tolist()
        return [preprocess_text(item) for item in X]
