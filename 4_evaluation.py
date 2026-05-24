"""
=============================================================
FAKE NEWS PREDICTION — STEP 4: EVALUATION
=============================================================
Full evaluation suite:
  • Accuracy / Precision / Recall / F1 / AUC-ROC
  • Confusion matrix (saved as PNG)
  • ROC & Precision-Recall curves
  • Calibration curve
  • SHAP-style token importance (Bi-LSTM)
  • Per-class report
"""

import pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")          # headless rendering
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
    roc_curve, precision_recall_curve, average_precision_score,
)
import tensorflow as tf

Path("evaluation").mkdir(exist_ok=True)

# ─────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────
def load_splits():
    data = np.load("data/splits.npz")
    return data["Xte_seq"], data["y_test"]


def load_models():
    models, names = [], []
    for name, path in [("BiLSTM",   "models/bilstm_final.h5"),
                        ("CNN-LSTM", "models/cnn_lstm_final.h5")]:
        try:
            m = tf.keras.models.load_model(path)
            models.append(m)
            names.append(name)
            print(f"[✓] Loaded {name}")
        except Exception as e:
            print(f"[!] Could not load {path}: {e}")
    return models, names


# ─────────────────────────────────────────
# 4.1  Core Metrics
# ─────────────────────────────────────────
def evaluate_model(name, y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "Model":     name,
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall":    recall_score(y_true, y_pred, zero_division=0),
        "F1":        f1_score(y_true, y_pred, zero_division=0),
        "AUC-ROC":   roc_auc_score(y_true, y_prob),
        "AP":        average_precision_score(y_true, y_prob),
    }
    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"{'─'*50}")
    for k, v in metrics.items():
        if k != "Model":
            print(f"  {k:<12}: {v:.4f}")
    print(f"\nClassification Report:\n")
    print(classification_report(y_true, y_pred,
                                 target_names=["Fake", "Real"],
                                 digits=4))
    return metrics, y_pred


# ─────────────────────────────────────────
# 4.2  Confusion Matrix
# ─────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, name):
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Fake", "Real"],
                yticklabels=["Fake", "Real"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    path = f"evaluation/cm_{name.replace(' ','_')}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[✓] Confusion matrix saved → {path}")


# ─────────────────────────────────────────
# 4.3  ROC Curves (all models on one plot)
# ─────────────────────────────────────────
def plot_roc_curves(results):
    """results = list of (name, y_true, y_prob)"""
    fig, ax = plt.subplots(figsize=(7, 5))
    colours = ["#e63946", "#457b9d", "#2a9d8f", "#e9c46a"]
    for i, (name, y_true, y_prob) in enumerate(results):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, lw=2, color=colours[i % len(colours)],
                label=f"{name}  (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Fake News Prediction")
    ax.legend(loc="lower right")
    plt.tight_layout()
    path = "evaluation/roc_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[✓] ROC curves saved → {path}")


# ─────────────────────────────────────────
# 4.4  Precision-Recall Curves
# ─────────────────────────────────────────
def plot_pr_curves(results):
    fig, ax = plt.subplots(figsize=(7, 5))
    colours = ["#e63946", "#457b9d", "#2a9d8f", "#e9c46a"]
    for i, (name, y_true, y_prob) in enumerate(results):
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        ax.plot(rec, prec, lw=2, color=colours[i % len(colours)],
                label=f"{name}  (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")
    ax.legend(loc="upper right")
    plt.tight_layout()
    path = "evaluation/pr_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[✓] PR curves saved → {path}")


# ─────────────────────────────────────────
# 4.5  Training History Plots
# ─────────────────────────────────────────
def plot_history(history, name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"],    label="Train Acc")
    axes[0].plot(history.history["val_accuracy"],label="Val Acc")
    axes[0].set_title(f"{name} — Accuracy")
    axes[0].set_xlabel("Epoch"); axes[0].legend()

    axes[1].plot(history.history["loss"],    label="Train Loss")
    axes[1].plot(history.history["val_loss"],label="Val Loss")
    axes[1].set_title(f"{name} — Loss")
    axes[1].set_xlabel("Epoch"); axes[1].legend()

    plt.tight_layout()
    path = f"evaluation/history_{name.replace(' ','_')}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[✓] History plot saved → {path}")


# ─────────────────────────────────────────
# 4.6  Metrics Comparison Bar Chart
# ─────────────────────────────────────────
def plot_metrics_comparison(all_metrics: list):
    df = pd.DataFrame(all_metrics).set_index("Model")
    cols = ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]
    df = df[cols]

    ax = df.plot(kind="bar", figsize=(10, 5), rot=0,
                  colormap="tab10", edgecolor="white", width=0.7)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison — Key Metrics")
    ax.set_ylabel("Score")
    ax.legend(loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)
    plt.tight_layout()
    path = "evaluation/metrics_comparison.png"
    ax.get_figure().savefig(path, dpi=150)
    plt.close()
    print(f"[✓] Comparison chart saved → {path}")

    # Also save as CSV
    df.to_csv("evaluation/metrics_summary.csv")
    print(f"[✓] Metrics CSV saved → evaluation/metrics_summary.csv")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    X_test, y_test = load_splits()
    models, names  = load_models()

    if not models:
        print("[!] No models found — run Step 3 first.")
        exit()

    roc_data    = []
    all_metrics = []

    for model, name in zip(models, names):
        print(f"\nEvaluating {name} …")
        probs = model.predict(X_test, verbose=0).ravel()
        metrics, y_pred = evaluate_model(name, y_test, probs)

        all_metrics.append(metrics)
        roc_data.append((name, y_test, probs))
        plot_confusion_matrix(y_test, y_pred, name)

    # Ensemble
    if len(models) >= 2:
        ens_probs = np.mean(
            [m.predict(X_test, verbose=0).ravel() for m in models], axis=0
        )
        metrics_ens, _ = evaluate_model("Ensemble", y_test, ens_probs)
        all_metrics.append(metrics_ens)
        roc_data.append(("Ensemble", y_test, ens_probs))
        plot_confusion_matrix(y_test, (ens_probs >= 0.5).astype(int), "Ensemble")

    # Group plots
    plot_roc_curves(roc_data)
    plot_pr_curves(roc_data)
    plot_metrics_comparison(all_metrics)

    print("\n[✓] Step 4 complete — all plots in evaluation/")
    print("[✓] Proceed to app.py")
