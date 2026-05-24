# 🗞 Fake News Prediction — Complete Project

## Project Structure
```
fake_news_prediction/
│
├── 1_data_collection.py       ← Download WELFake dataset / NewsAPI
├── 2_feature_engineering.py   ← Text cleaning, TF-IDF, sequences
├── 3_deep_learning_models.py  ← BiLSTM, CNN-LSTM, BERT
├── 4_evaluation.py            ← Metrics, ROC, confusion matrix
├── app.py                     ← Flask REST API + Web UI
├── run_app.ipynb              ← End-to-end Jupyter notebook
├── requirements.txt
│
├── data/                      ← Created automatically
│   ├── raw_data.csv
│   └── splits.npz
│
├── models/                    ← Created automatically
│   ├── bilstm_final.h5
│   ├── cnn_lstm_final.h5
│   ├── keras_tokenizer.pkl
│   └── tfidf_vectorizer.pkl
│
└── evaluation/                ← Created automatically
    ├── roc_curves.png
    ├── pr_curves.png
    ├── metrics_comparison.png
    └── metrics_summary.csv
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run end-to-end via notebook
jupyter notebook run_app.ipynb

# --- OR run scripts one by one ---
python 1_data_collection.py
python 2_feature_engineering.py
python 3_deep_learning_models.py
python 4_evaluation.py
python app.py           # → open http://localhost:5000
```

## Dataset

**WELFake** — 72,134 news articles labelled Fake (0) / Real (1).
- Download via Kaggle: `kaggle datasets download saurabhshahane/fake-news-classification`
- Place `WELFake_Dataset.csv` in the `data/` folder.
- If unavailable, the script auto-generates a synthetic demo dataset.

## Models

| Model | Architecture | Notes |
|-------|-------------|-------|
| BiLSTM | Embedding → 2× Bi-LSTM → Dense | Great baseline |
| CNN-LSTM | Parallel CNNs → LSTM → Dense | Captures local patterns |
| BERT | DistilBERT fine-tuned | Best accuracy, needs GPU |
| Ensemble | Average of BiLSTM + CNN-LSTM | Most robust |

## API

```
POST /predict
Body: { "title": "...", "body": "..." }
Returns: { "label": "FAKE"|"REAL", "confidence": 0.93, ... }

GET /health
Returns: { "status": "ok", "models": [...] }
```
