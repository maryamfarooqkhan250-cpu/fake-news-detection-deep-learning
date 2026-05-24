"""
=============================================================
FAKE NEWS PREDICTION — app.py  (Flask REST API + Web UI)
=============================================================
Run:  python app.py
Then open:  http://localhost:5000
"""

import os, re, pickle, logging
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string

# ── Suppress TF info messages ─────────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────
# Globals (loaded once at startup)
# ─────────────────────────────────────────────────────────
MODELS      = []
MODEL_NAMES = []
TOKENIZER   = None
TFIDF       = None
MAX_LEN     = 300

app = Flask(__name__)


# ─────────────────────────────────────────────────────────
# Model Loading
# ─────────────────────────────────────────────────────────
def load_assets():
    global MODELS, MODEL_NAMES, TOKENIZER, TFIDF

    model_map = [("BiLSTM",   "models/bilstm_final.h5"),
                 ("CNN-LSTM", "models/cnn_lstm_final.h5")]

    for name, path in model_map:
        if Path(path).exists():
            try:
                MODELS.append(tf.keras.models.load_model(path))
                MODEL_NAMES.append(name)
                log.info(f"Loaded model: {name}")
            except Exception as e:
                log.warning(f"Could not load {name}: {e}")
        else:
            log.warning(f"Model not found: {path}")

    tok_path = "models/keras_tokenizer.pkl"
    if Path(tok_path).exists():
        with open(tok_path, "rb") as f:
            TOKENIZER = pickle.load(f)
        log.info("Tokenizer loaded.")

    tfidf_path = "models/tfidf_vectorizer.pkl"
    if Path(tfidf_path).exists():
        with open(tfidf_path, "rb") as f:
            TFIDF = pickle.load(f)
        log.info("TF-IDF vectorizer loaded.")


# ─────────────────────────────────────────────────────────
# Text Pre-processing
# ─────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def text_to_sequence(text: str) -> np.ndarray:
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    seq  = TOKENIZER.texts_to_sequences([clean_text(text)])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post",
                            truncating="post")
    return padded


# ─────────────────────────────────────────────────────────
# Prediction Core
# ─────────────────────────────────────────────────────────
def predict(title: str, body: str = "") -> dict:
    combined = title + " " + body

    if not MODELS:
        # ── Demo mode: simple heuristic ───────────────────
        clickbait = ["shocking", "unbelievable", "secret", "miracle",
                     "revealed", "you won't believe", "breaking!"]
        score = sum(combined.lower().count(w) for w in clickbait)
        prob  = min(0.95, 0.25 + score * 0.15)
        label = "FAKE" if prob > 0.5 else "REAL"
        return {
            "label":       label,
            "confidence":  round(float(prob if label == "FAKE" else 1 - prob), 4),
            "fake_prob":   round(float(prob), 4),
            "real_prob":   round(float(1 - prob), 4),
            "model":       "Heuristic (no trained model found)",
            "individual":  {}
        }

    seq = text_to_sequence(combined)
    probs_per_model = {}

    for model, name in zip(MODELS, MODEL_NAMES):
        p = float(model.predict(seq, verbose=0).ravel()[0])
        # p ≈ 1 → Real,  p ≈ 0 → Fake  (depends on your label encoding)
        probs_per_model[name] = round(p, 4)

    avg_real_prob = float(np.mean(list(probs_per_model.values())))
    avg_fake_prob = 1.0 - avg_real_prob
    label         = "REAL" if avg_real_prob >= 0.5 else "FAKE"
    confidence    = avg_real_prob if label == "REAL" else avg_fake_prob

    return {
        "label":      label,
        "confidence": round(confidence, 4),
        "fake_prob":  round(avg_fake_prob, 4),
        "real_prob":  round(avg_real_prob, 4),
        "model":      "Ensemble (BiLSTM + CNN-LSTM)",
        "individual": probs_per_model,
    }


# ─────────────────────────────────────────────────────────
# HTML Template (single-file UI)
# ─────────────────────────────────────────────────────────
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Fake News Detector</title>
<style>
  :root {
    --bg: #0f0f0f; --card: #1a1a1a; --accent: #e63946;
    --green: #2a9d8f; --text: #f1faee; --muted: #8d99ae;
    --border: #2d2d2d; --radius: 12px;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text);
         font-family: 'Segoe UI', system-ui, sans-serif;
         min-height: 100vh; display: flex; flex-direction: column;
         align-items: center; padding: 40px 20px; }

  h1 { font-size: 2.2rem; margin-bottom: 6px; }
  h1 span { color: var(--accent); }
  .subtitle { color: var(--muted); margin-bottom: 32px; font-size: 0.95rem; }

  .card { background: var(--card); border: 1px solid var(--border);
          border-radius: var(--radius); padding: 28px;
          width: 100%; max-width: 700px; }

  label { display: block; font-size: 0.85rem; color: var(--muted);
          margin-bottom: 6px; text-transform: uppercase; letter-spacing: .05em; }
  input, textarea {
    width: 100%; background: var(--bg); border: 1px solid var(--border);
    border-radius: 8px; color: var(--text); padding: 12px 14px;
    font-size: 1rem; margin-bottom: 18px; resize: vertical;
    transition: border-color .2s;
  }
  input:focus, textarea:focus {
    outline: none; border-color: var(--accent);
  }
  button {
    width: 100%; padding: 14px; background: var(--accent);
    color: #fff; border: none; border-radius: 8px;
    font-size: 1.05rem; font-weight: 700; cursor: pointer;
    transition: opacity .2s;
  }
  button:hover { opacity: .88; }
  button:disabled { opacity: .5; cursor: not-allowed; }

  #result { margin-top: 28px; display: none; }
  .verdict {
    font-size: 2.4rem; font-weight: 900; text-align: center;
    padding: 18px; border-radius: var(--radius); margin-bottom: 18px;
  }
  .verdict.FAKE { background: rgba(230,57,70,.15); color: var(--accent); }
  .verdict.REAL { background: rgba(42,157,143,.15); color: var(--green); }

  .bar-label { font-size: .82rem; color: var(--muted); margin-bottom: 4px; }
  .bar-track { background: var(--border); border-radius: 99px;
                height: 10px; margin-bottom: 12px; overflow: hidden; }
  .bar-fill  { height: 100%; border-radius: 99px;
                transition: width .6s ease; }
  .bar-fill.fake { background: var(--accent); }
  .bar-fill.real { background: var(--green); }

  .badge { display: inline-block; padding: 4px 10px; border-radius: 99px;
            font-size: .78rem; font-weight: 600; margin-right: 6px;
            background: var(--border); color: var(--muted); }
  .meta { color: var(--muted); font-size: .82rem; margin-top: 14px; }

  .spinner { text-align: center; padding: 20px; color: var(--muted); }
</style>
</head>
<body>

<h1>🗞 <span>Fake</span> News Detector</h1>
<p class="subtitle">Deep Learning — BiLSTM + CNN-LSTM Ensemble</p>

<div class="card">
  <label>Article Headline *</label>
  <input id="title" type="text" placeholder="Enter the news headline …">

  <label>Article Body (optional)</label>
  <textarea id="body" rows="5"
            placeholder="Paste the article text here for better accuracy …"></textarea>

  <button id="btn" onclick="analyze()">🔍 Analyze Article</button>

  <div id="result">
    <div id="verdict" class="verdict"></div>

    <div class="bar-label">Fake Probability</div>
    <div class="bar-track">
      <div id="fake-bar" class="bar-fill fake" style="width:0%"></div>
    </div>

    <div class="bar-label">Real Probability</div>
    <div class="bar-track">
      <div id="real-bar" class="bar-fill real" style="width:0%"></div>
    </div>

    <div id="detail-badges"></div>
    <p id="model-info" class="meta"></p>
  </div>
</div>

<script>
async function analyze() {
  const title = document.getElementById('title').value.trim();
  if (!title) { alert('Please enter a headline.'); return; }

  const btn = document.getElementById('btn');
  btn.disabled = true; btn.textContent = '⏳ Analyzing …';
  document.getElementById('result').style.display = 'none';

  const resp = await fetch('/predict', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      title: title,
      body:  document.getElementById('body').value.trim()
    })
  });

  const data = await resp.json();
  btn.disabled = false; btn.textContent = '🔍 Analyze Article';

  if (data.error) { alert('Error: ' + data.error); return; }

  const res = document.getElementById('result');
  res.style.display = 'block';

  const v = document.getElementById('verdict');
  v.className = 'verdict ' + data.label;
  v.textContent = data.label === 'FAKE'
    ? '⚠️  LIKELY FAKE  (' + (data.confidence * 100).toFixed(1) + '% confidence)'
    : '✅  LIKELY REAL  (' + (data.confidence * 100).toFixed(1) + '% confidence)';

  document.getElementById('fake-bar').style.width = (data.fake_prob * 100) + '%';
  document.getElementById('real-bar').style.width = (data.real_prob * 100) + '%';

  // Per-model badges
  const badges = document.getElementById('detail-badges');
  badges.innerHTML = '';
  for (const [name, prob] of Object.entries(data.individual || {})) {
    const label = prob >= 0.5 ? 'Real' : 'Fake';
    badges.innerHTML +=
      `<span class="badge">${name}: ${label} (${(prob*100).toFixed(1)}%)</span>`;
  }

  document.getElementById('model-info').textContent = '🤖 ' + data.model;
}

document.getElementById('title').addEventListener('keydown', e => {
  if (e.key === 'Enter') analyze();
});
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/predict", methods=["POST"])
def predict_route():
    data  = request.get_json(force=True)
    title = data.get("title", "").strip()
    body  = data.get("body",  "").strip()

    if not title:
        return jsonify({"error": "title is required"}), 400

    try:
        result = predict(title, body)
        return jsonify(result)
    except Exception as e:
        log.exception("Prediction error")
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({
        "status":  "ok",
        "models":  MODEL_NAMES,
        "tokenizer": TOKENIZER is not None,
    })


# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_assets()
    print("\n" + "="*55)
    print("  Fake News Detector API is running!")
    print("  Open http://localhost:5000 in your browser")
    print("="*55 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
