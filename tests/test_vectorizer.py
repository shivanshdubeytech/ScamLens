from pathlib import Path
import pandas as pd
from scipy.sparse import issparse
from src.features.preprocess import preprocess_text
from src.features.vectorizer import build_tfidf_vectorizer, fit_tfidf_vectorizer

TRAIN_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "train.csv"


def test_build_tfidf_vectorizer_defaults():
    """Verify that vectorizer defaults match architectural requirements."""
    vec = build_tfidf_vectorizer()
    assert vec.ngram_range == (1, 2)
    assert vec.sublinear_tf is True
    assert vec.min_df == 2
    assert vec.max_features == 10000


def test_special_tokens_captured_in_vocabulary():
    """Verify that <url>, <phone>, and <amount> are preserved as distinct atomic tokens."""
    sample_corpus = [
        "click <url> to claim <amount> now",
        "call <phone> or visit <url> for <amount>",
        "contact <phone> immediately",
    ]
    vec = fit_tfidf_vectorizer(sample_corpus, min_df=1)
    vocab = vec.vocabulary_

    assert "<url>" in vocab, "Token <url> was lost during tokenization"
    assert "<phone>" in vocab, "Token <phone> was lost during tokenization"
    assert "<amount>" in vocab, "Token <amount> was lost during tokenization"


def test_bigrams_captured():
    """Verify that two-word combinations are captured as bigram features."""
    sample_corpus = [
        "update kyc to avoid power cut",
        "update kyc immediately or line power cut tonight",
    ]
    vec = fit_tfidf_vectorizer(sample_corpus, min_df=1)
    vocab = vec.vocabulary_

    assert "update kyc" in vocab
    assert "power cut" in vocab


def test_vectorizer_fit_on_train_dataset():
    """Verify vectorizer fitting on actual preprocessed train split."""
    assert TRAIN_PATH.exists(), f"Train dataset not found at {TRAIN_PATH}"

    df = pd.read_csv(TRAIN_PATH, dtype=str, keep_default_na=False)
    cleaned_texts = df["text"].apply(preprocess_text)

    vec = fit_tfidf_vectorizer(cleaned_texts)
    X_tfidf = vec.transform(cleaned_texts)

    # Check matrix properties
    assert issparse(X_tfidf), "Output is not a sparse matrix"
    assert X_tfidf.shape[0] == len(df), f"Row count mismatch: {X_tfidf.shape[0]} vs {len(df)}"
    assert 3000 <= X_tfidf.shape[1] <= 10000, f"Vocabulary out of range: {X_tfidf.shape[1]}"

    # Verify presence of key fraud features in learned vocabulary
    vocab = vec.vocabulary_
    assert "<url>" in vocab
    assert "<phone>" in vocab
    assert "<amount>" in vocab

