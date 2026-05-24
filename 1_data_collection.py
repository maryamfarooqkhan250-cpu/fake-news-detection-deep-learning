"""
=============================================================
FAKE NEWS PREDICTION — STEP 1: DATA COLLECTION
=============================================================
Downloads and prepares the WELFake dataset (72,134 news articles).
Also shows how to use newsapi for live data collection.
"""

import os
import pandas as pd
import numpy as np
import requests
import zipfile
import io
from pathlib import Path

# ─────────────────────────────────────────
# 1.1  Download WELFake Dataset (Kaggle CSV)
# ─────────────────────────────────────────
def download_welfake():
    """
    WELFake: 72,134 articles labelled 0=Fake, 1=Real
    Source: https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification
    Place WELFake_Dataset.csv in the data/ folder, or run with kaggle API.
    """
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    csv_path = data_dir / "WELFake_Dataset.csv"
    if csv_path.exists():
        print(f"[✓] Dataset already exists at {csv_path}")
        return pd.read_csv(csv_path)

    # ── Option A: kaggle API ──────────────────────────────────
    try:
        import kaggle
        print("[*] Downloading via Kaggle API …")
        kaggle.api.dataset_download_files(
            "saurabhshahane/fake-news-classification",
            path="data/", unzip=True
        )
        print("[✓] Download complete.")
        return pd.read_csv(csv_path)
    except Exception as e:
        print(f"[!] Kaggle API failed: {e}")

    # ── Option B: Synthetic fallback for demo ─────────────────
    print("[*] Generating synthetic demo dataset …")
    np.random.seed(42)
    n = 2000

    fake_titles = [
        "SHOCKING: Government Hides Alien Contact",
        "Doctors HATE This One Weird Trick",
        "You Won't Believe What They Found in Antarctica",
        "Secret Cure for Cancer Suppressed by Big Pharma",
        "This Fruit Kills 98% of Cancer Cells in 16 Hours",
    ]
    real_titles = [
        "Scientists Discover New Species in Amazon Rainforest",
        "Parliament Passes New Climate Bill After Debate",
        "Stock Markets Rise Amid Positive Economic Data",
        "WHO Recommends Updated Vaccination Schedule",
        "University Research Reveals Link Between Sleep and Memory",
    ]

    fake_texts = [
        "According to insiders who cannot be named, the deep state has been covering up...",
        "A miracle remedy that the establishment doesn't want you to know about...",
        "Leaked documents show that world leaders secretly met to discuss...",
    ]
    real_texts = [
        "Researchers from three leading universities conducted a double-blind study...",
        "The legislation passed by a majority of 312 votes to 198 in the lower house...",
        "According to the quarterly report released by the central bank on Monday...",
    ]

    records = []
    for i in range(n):
        label = np.random.randint(0, 2)
        if label == 0:  # fake
            title = np.random.choice(fake_titles) + f" #{i}"
            text  = np.random.choice(fake_texts) + f" Reference {i}."
        else:            # real
            title = np.random.choice(real_titles) + f" #{i}"
            text  = np.random.choice(real_texts) + f" Report {i}."
        records.append({"title": title, "text": text, "label": label})

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    print(f"[✓] Synthetic dataset saved → {csv_path}  ({len(df):,} rows)")
    return df


# ─────────────────────────────────────────
# 1.2  Live Collection via NewsAPI (optional)
# ─────────────────────────────────────────
def collect_live_news(api_key: str, query: str = "politics", pages: int = 3):
    """
    Fetches live headlines from NewsAPI.org (free tier: 100 req/day).
    Returns a DataFrame with title + description columns.
    """
    articles = []
    for page in range(1, pages + 1):
        url = (
            f"https://newsapi.org/v2/everything"
            f"?q={query}&language=en&pageSize=100&page={page}"
            f"&apiKey={api_key}"
        )
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            print(f"[!] API error page {page}: {resp.status_code}")
            break
        for art in resp.json().get("articles", []):
            articles.append({
                "title": art.get("title", ""),
                "text":  art.get("description", ""),
                "label": -1   # unknown – needs manual annotation
            })
        print(f"[✓] Page {page}: collected {len(articles)} articles so far")

    return pd.DataFrame(articles)


# ─────────────────────────────────────────
# 1.3  Basic EDA & Save
# ─────────────────────────────────────────
def explore_and_save(df: pd.DataFrame):
    print("\n═══════════ DATASET INFO ═══════════")
    print(df.info())
    print("\nClass distribution:")
    print(df["label"].value_counts())
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nSample rows:\n{df.head(3)}")

    # Drop rows where title AND text are both missing
    df.dropna(subset=["title", "text"], how="all", inplace=True)
    df.fillna("", inplace=True)
    df.to_csv("data/raw_data.csv", index=False)
    print(f"\n[✓] Clean raw data saved → data/raw_data.csv  ({len(df):,} rows)")
    return df


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    df = download_welfake()
    df = explore_and_save(df)
    print("\n[✓] Step 1 complete — proceed to 2_feature_engineering.py")
