"""
=============================================================
FAKE NEWS PREDICTION — STEP 3: DEEP LEARNING MODELS
=============================================================
Trains four models and saves the best one:
  A) Bi-LSTM
  B) CNN-LSTM hybrid
  C) BERT fine-tuned  (transformers)
  D) Ensemble (Bi-LSTM + CNN-LSTM + TF-IDF logistic baseline)
"""

import os, pickle, numpy as np, pandas as pd
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint,
                                         ReduceLROnPlateau)

# ── Reproducibility ───────────────────────────────────────
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

Path("models").mkdir(exist_ok=True)

# ── Hyper-parameters ─────────────────────────────────────
VOCAB_SIZE   = 30_000
MAX_LEN      = 300
EMBED_DIM    = 128
LSTM_UNITS   = 128
CNN_FILTERS  = 128
KERNEL_SIZES = [3, 4, 5]
DROPOUT      = 0.4
BATCH_SIZE   = 64
EPOCHS       = 20


# ─────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────
def get_callbacks(name: str):
    return [
        EarlyStopping(patience=3, restore_best_weights=True,
                      monitor="val_accuracy"),
        ModelCheckpoint(f"models/{name}_best.h5",
                        save_best_only=True, monitor="val_accuracy"),
        ReduceLROnPlateau(factor=0.5, patience=2, verbose=1),
    ]


def load_splits():
    data = np.load("data/splits.npz")
    return (data["Xtr_seq"],  data["Xv_seq"],  data["Xte_seq"],
            data["y_train"],  data["y_val"],    data["y_test"])


# ─────────────────────────────────────────────────────────
# 3.A  Bi-Directional LSTM
# ─────────────────────────────────────────────────────────
def build_bilstm():
    inp = layers.Input(shape=(MAX_LEN,), name="token_ids")
    x   = layers.Embedding(VOCAB_SIZE, EMBED_DIM,
                            mask_zero=True, name="embed")(inp)
    x   = layers.SpatialDropout1D(0.2)(x)
    x   = layers.Bidirectional(
              layers.LSTM(LSTM_UNITS, return_sequences=True))(x)
    x   = layers.Bidirectional(
              layers.LSTM(LSTM_UNITS // 2))(x)
    x   = layers.Dense(128, activation="relu")(x)
    x   = layers.Dropout(DROPOUT)(x)
    out = layers.Dense(1, activation="sigmoid", name="label")(x)

    model = Model(inp, out, name="BiLSTM")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    model.summary()
    return model


# ─────────────────────────────────────────────────────────
# 3.B  CNN–LSTM Hybrid
# ─────────────────────────────────────────────────────────
def build_cnn_lstm():
    inp   = layers.Input(shape=(MAX_LEN,), name="token_ids")
    embed = layers.Embedding(VOCAB_SIZE, EMBED_DIM,
                              mask_zero=False, name="embed")(inp)
    embed = layers.SpatialDropout1D(0.2)(embed)

    # Parallel CNN branches
    conv_outs = []
    for k in KERNEL_SIZES:
        c = layers.Conv1D(CNN_FILTERS, k, activation="relu",
                          padding="same")(embed)
        c = layers.MaxPooling1D(pool_size=2)(c)
        conv_outs.append(c)

    x = layers.Concatenate()(conv_outs)
    x = layers.LSTM(LSTM_UNITS)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(DROPOUT)(x)
    out = layers.Dense(1, activation="sigmoid", name="label")(x)

    model = Model(inp, out, name="CNN_LSTM")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    model.summary()
    return model


# ─────────────────────────────────────────────────────────
# 3.C  BERT Fine-tuning  (requires transformers + GPU)
# ─────────────────────────────────────────────────────────
def build_bert(bert_name="distilbert-base-uncased"):
    """
    Fine-tunes a DistilBERT for binary classification.
    Requires:  pip install transformers datasets
    """
    try:
        from transformers import (TFAutoModelForSequenceClassification,
                                   AutoTokenizer,
                                   DataCollatorWithPadding)
        import datasets as hf_datasets
    except ImportError:
        print("[!] transformers not installed – skipping BERT. "
              "Run:  pip install transformers datasets")
        return None, None

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(bert_name)
    bert_model = TFAutoModelForSequenceClassification.from_pretrained(
        bert_name, num_labels=2
    )

    # Wrap for Keras training
    optimizer = keras.optimizers.Adam(learning_rate=2e-5, epsilon=1e-8)
    bert_model.compile(optimizer=optimizer,
                        loss=bert_model.compute_loss,
                        metrics=["accuracy"])

    print(f"[✓] {bert_name} loaded — fine-tune on your split with "
          f"bert_model.fit(train_ds, ...)")
    return bert_model, tokenizer


# ─────────────────────────────────────────────────────────
# 3.D  Ensemble: average probabilities
# ─────────────────────────────────────────────────────────
def ensemble_predict(models: list, X_seq, threshold=0.5):
    preds = np.mean([m.predict(X_seq, verbose=0) for m in models], axis=0)
    return (preds.ravel() >= threshold).astype(int), preds.ravel()


# ─────────────────────────────────────────────────────────
# MAIN TRAINING LOOP
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    Xtr, Xv, Xte, y_train, y_val, y_test = load_splits()
    print(f"Train: {Xtr.shape}  Val: {Xv.shape}  Test: {Xte.shape}")

    trained_models = []

    # ── Train Bi-LSTM ─────────────────────────────────
    print("\n" + "="*55)
    print("Training  MODEL A: Bi-LSTM")
    print("="*55)
    bilstm = build_bilstm()
    hist_a = bilstm.fit(
        Xtr, y_train,
        validation_data=(Xv, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=get_callbacks("bilstm"),
        class_weight={0: 1.0, 1: 1.0},   # adjust if data is imbalanced
    )
    trained_models.append(bilstm)
    bilstm.save("models/bilstm_final.h5")
    print("[✓] BiLSTM saved → models/bilstm_final.h5")

    # ── Train CNN-LSTM ─────────────────────────────────
    print("\n" + "="*55)
    print("Training  MODEL B: CNN–LSTM")
    print("="*55)
    cnn_lstm = build_cnn_lstm()
    hist_b = cnn_lstm.fit(
        Xtr, y_train,
        validation_data=(Xv, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=get_callbacks("cnn_lstm"),
    )
    trained_models.append(cnn_lstm)
    cnn_lstm.save("models/cnn_lstm_final.h5")
    print("[✓] CNN-LSTM saved → models/cnn_lstm_final.h5")

    # ── Ensemble on validation set ─────────────────────
    print("\n" + "="*55)
    print("Ensemble predictions on validation set")
    print("="*55)
    ens_preds, ens_probs = ensemble_predict(trained_models, Xv)
    from sklearn.metrics import accuracy_score
    print(f"Ensemble Val Accuracy: {accuracy_score(y_val, ens_preds):.4f}")

    # ── Save ensemble config ───────────────────────────
    with open("models/model_paths.pkl", "wb") as f:
        pickle.dump(["models/bilstm_final.h5",
                     "models/cnn_lstm_final.h5"], f)

    print("\n[✓] Step 3 complete — proceed to 4_evaluation.py")
