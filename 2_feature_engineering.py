"""
=============================================================
FAKE NEWS PREDICTION — STEP 2: FEATURE ENGINEERING
=============================================================
Cleans text, extracts hand-crafted features, builds TF-IDF
vectors, and saves train/val/test splits ready for modelling.
"""

import re
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ── Download required NLTK data ───────────────────────────
for pkg in ["stopwords", "wordnet", "averaged_perceptron_tagger",
            "punkt", "punkt_tab"]:
    nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# ─────────────────────────────────────────
# 2.1  Text Cleaning
# ─────────────────────────────────────────
def clean_text(text: str) -> str:
    """Lower-case, strip HTML/URLs/punctuation, lemmatize."""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)              # HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)     # URLs
    text = re.sub(r"[^a-z\s]", " ", text)             # punctuation / digits
    text = re.sub(r"\s+", " ", text).strip()

    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens
              if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)


# ─────────────────────────────────────────
# 2.2  Hand-crafted Linguistic Features
# ─────────────────────────────────────────
def extract_handcrafted(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates numeric features that complement the TF-IDF vectors.
    """
    feat = pd.DataFrame()

    raw_text  = df["title"].fillna("") + " " + df["text"].fillna("")
    clean     = raw_text.apply(clean_text)

    # Lengths
    feat["title_len"]      = df["title"].str.split().str.len().fillna(0)
    feat["text_len"]       = df["text"].str.split().str.len().fillna(0)
    feat["char_len"]       = raw_text.str.len()

    # Punctuation density
    feat["exclamation"]    = raw_text.str.count(r"!")
    feat["question_marks"] = raw_text.str.count(r"\?")
    feat["all_caps_ratio"] = raw_text.apply(
        lambda x: sum(1 for w in x.split() if w.isupper()) / max(len(x.split()), 1)
    )

    # Clickbait signal words
    CLICKBAIT = ["shocking", "unbelievable", "secret", "revealed",
                 "you won't believe", "breaking", "hoax", "fake",
                 "conspiracy", "exclusive", "miracle", "urgent"]
    feat["clickbait_count"] = raw_text.apply(
        lambda x: sum(x.lower().count(w) for w in CLICKBAIT)
    )

    # Unique word ratio (vocabulary richness)
    feat["unique_word_ratio"] = raw_text.apply(
        lambda x: len(set(x.lower().split())) / max(len(x.split()), 1)
    )

    # Average word length
    feat["avg_word_len"] = raw_text.apply(
        lambda x: np.mean([len(w) for w in x.split()]) if x.split() else 0
    )

    print(f"[✓] Hand-crafted features shape: {feat.shape}")
    return feat, clean


# ─────────────────────────────────────────
# 2.3  TF-IDF Vectorisation
# ─────────────────────────────────────────
def build_tfidf(train_text, val_text, test_text,
                max_features: int = 50_000):
    tfidf = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),       # unigrams + bigrams
        sublinear_tf=True,
        min_df=3,
        max_df=0.95,
    )
    X_train = tfidf.fit_transform(train_text)
    X_val   = tfidf.transform(val_text)
    X_test  = tfidf.transform(test_text)

    Path("models").mkdir(exist_ok=True)
    with open("models/tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(tfidf, f)
    print(f"[✓] TF-IDF shape → train {X_train.shape} | val {X_val.shape} | test {X_test.shape}")
    return X_train, X_val, X_test, tfidf


# ─────────────────────────────────────────
# 2.4  Build Tokenised Sequences (for LSTM/BERT)
# ─────────────────────────────────────────
def build_sequences(train_text, val_text, test_text,
                    vocab_size: int = 30_000, max_len: int = 300):
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_text)

    def encode(texts):
        seqs = tokenizer.texts_to_sequences(texts)
        return pad_sequences(seqs, maxlen=max_len, padding="post", truncating="post")

    X_tr = encode(train_text)
    X_v  = encode(val_text)
    X_te = encode(test_text)

    with open("models/keras_tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)

    print(f"[✓] Sequences → train {X_tr.shape} | val {X_v.shape} | test {X_te.shape}")
    return X_tr, X_v, X_te, tokenizer


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    df = pd.read_csv("data/raw_data.csv")
    print(f"Loaded {len(df):,} rows")

    # Combine title + text
    df["combined"] = df["title"].fillna("") + " " + df["text"].fillna("")
    hc_feat, clean_series = extract_handcrafted(df)
    df["clean_text"] = clean_series

    # Labels
    y = df["label"].values

    # ── Split 70 / 15 / 15 ────────────────────────────────
    idx = np.arange(len(df))
    tr_idx, tmp_idx = train_test_split(idx, test_size=0.30,
                                       random_state=42, stratify=y)
    val_idx, te_idx = train_test_split(tmp_idx, test_size=0.50,
                                       random_state=42, stratify=y[tmp_idx])

    y_train, y_val, y_test = y[tr_idx], y[val_idx], y[te_idx]

    # TF-IDF splits
    Xtr_tfidf, Xv_tfidf, Xte_tfidf, tfidf = build_tfidf(
        df["clean_text"].iloc[tr_idx],
        df["clean_text"].iloc[val_idx],
        df["clean_text"].iloc[te_idx],
    )

    # Hand-crafted splits
    hc_train = hc_feat.iloc[tr_idx].values
    hc_val   = hc_feat.iloc[val_idx].values
    hc_test  = hc_feat.iloc[te_idx].values

    # Sequences for LSTM
    Xtr_seq, Xv_seq, Xte_seq, tokenizer = build_sequences(
        df["clean_text"].iloc[tr_idx],
        df["clean_text"].iloc[val_idx],
        df["clean_text"].iloc[te_idx],
    )

    # ── Persist everything ────────────────────────────────
    np.savez_compressed(
        "data/splits.npz",
        Xtr_tfidf=Xtr_tfidf.toarray(), Xv_tfidf=Xv_tfidf.toarray(),
        Xte_tfidf=Xte_tfidf.toarray(),
        hc_train=hc_train, hc_val=hc_val, hc_test=hc_test,
        Xtr_seq=Xtr_seq, Xv_seq=Xv_seq, Xte_seq=Xte_seq,
        y_train=y_train, y_val=y_val, y_test=y_test,
    )
    print("\n[✓] All splits saved → data/splits.npz")
    print("[✓] Step 2 complete — proceed to 3_deep_learning_models.py")
