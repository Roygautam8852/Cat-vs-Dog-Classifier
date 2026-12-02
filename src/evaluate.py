"""
evaluate.py — Model Evaluation on Test Dataset
================================================

Training ke baad yeh script test set par model evaluate karta hai.
Actual metrics generate karta hai — fabricated nahi, measured!

Metrics Generated:
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix (with visualization)
- Per-class breakdown

Usage:
  python -m src.evaluate
  python -m src.evaluate --model-path models/best_model.keras
"""

import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

from src.data_loader import load_datasets, get_mini_datasets, get_synthetic_datasets, load_from_directory
from src.model import CLASS_NAMES

# ─── PATHS ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "docs", "plots")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.keras")
HISTORY_PATH = os.path.join(MODELS_DIR, "training_history.json")

os.makedirs(PLOTS_DIR, exist_ok=True)


def load_trained_model(model_path=BEST_MODEL_PATH):
    """
    Saved model load karta hai disk se.

    Args:
        model_path: Path to .keras model file

    Returns:
        Loaded Keras model

    Note: Yeh function verify karta hai ki model exist karta hai.
    Agar nahi karta, clear error message deta hai.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"❌ Model file not found: {model_path}\n"
            f"   Pehle training karein: python -m src.train\n"
            f"   Ya mini test: python -m src.train --mini"
        )

    print(f"📂 Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)
    print(f"✅ Model loaded successfully!")
    print(f"   Input shape: {model.input_shape}")
    print(f"   Output shape: {model.output_shape}")
    return model


def get_predictions(model, dataset):
    """
    Test dataset par predictions generate karta hai.

    Args:
        model: Loaded Keras model
        dataset: Batched tf.data.Dataset

    Returns:
        y_true: numpy array of true labels
        y_pred: numpy array of predicted labels (0 or 1)
        y_prob: numpy array of raw sigmoid probabilities

    Process:
        model.predict() → sigmoid probabilities (0.0 to 1.0)
        probability ≥ 0.5 → Dog (class 1)
        probability < 0.5 → Cat (class 0)
    """
    print("\n🔍 Running predictions on test set...")
    y_true_list = []
    y_prob_list = []

    for images, labels in dataset:
        # model.predict() returns sigmoid probabilities
        probs = model.predict(images, verbose=0)
        y_true_list.extend(labels.numpy().astype(int))
        y_prob_list.extend(probs.flatten())

    y_true = np.array(y_true_list)
    y_prob = np.array(y_prob_list)

    # Threshold at 0.5: ≥ 0.5 = Dog, < 0.5 = Cat
    y_pred = (y_prob >= 0.5).astype(int)

    print(f"✅ Predictions complete! Total samples: {len(y_true)}")
    return y_true, y_pred, y_prob


def compute_metrics(y_true, y_pred, y_prob):
    """
    All evaluation metrics compute karta hai aur print karta hai.

    Metrics Explained:
    - Accuracy = (TP + TN) / Total — overall kitna sahi
    - Precision = TP / (TP + FP) — jab hum "Dog" bolein, kitni baar sahi?
    - Recall = TP / (TP + FN) — actual dogs mein se kitne identify kiye?
    - F1 = 2 * (Precision * Recall) / (Precision + Recall) — balanced metric
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=1)
    rec = recall_score(y_true, y_pred, pos_label=1)
    f1 = f1_score(y_true, y_pred, pos_label=1)

    print("\n" + "="*50)
    print("📊 EVALUATION METRICS (Test Set)")
    print("="*50)
    print(f"  Accuracy:  {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Precision: {prec:.4f}  ({prec*100:.2f}%)")
    print(f"  Recall:    {rec:.4f}  ({rec*100:.2f}%)")
    print(f"  F1-Score:  {f1:.4f}  ({f1*100:.2f}%)")
    print("="*50)

    print("\n📋 Classification Report:")
    print(classification_report(y_true, y_pred,
                                  target_names=["Cat", "Dog"]))

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def plot_confusion_matrix(y_true, y_pred, save_dir=PLOTS_DIR):
    """
    Confusion matrix plot banata hai aur save karta hai.

    Confusion Matrix kya hai?
    -------------------------
    |              | Predicted Cat | Predicted Dog |
    |--------------|---------------|---------------|
    | Actual Cat   |      TN       |      FP       |
    | Actual Dog   |      FN       |      TP       |

    TN = True Negative (cat correctly identified)
    TP = True Positive (dog correctly identified)
    FP = False Positive (cat wrongly called dog) ← Type I error
    FN = False Negative (dog wrongly called cat) ← Type II error
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot matrix
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.colorbar(im)

    # Labels
    class_names = ["Cat (0)", "Dog (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(class_names, fontsize=12)
    ax.set_yticklabels(class_names, fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label", fontsize=13)
    ax.set_title("Confusion Matrix — Cat vs Dog CNN", fontsize=14, fontweight='bold')

    # Numbers in cells
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                   fontsize=18, fontweight='bold', color=color)

    # Summary below plot
    plt.figtext(0.5, 0.01,
               f"TN={tn} | FP={fp} | FN={fn} | TP={tp}",
               ha='center', fontsize=11)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    print(f"📊 Confusion matrix saved: {save_path}")
    plt.close()
    return save_path


def plot_prediction_samples(model, dataset, num_samples=9, save_dir=PLOTS_DIR):
    """
    Test images par actual predictions show karta hai — visual sanity check.
    Green title = correct prediction, Red title = wrong prediction.
    """
    plt.figure(figsize=(12, 12))
    plt.suptitle("Test Set Predictions (Green=Correct, Red=Wrong)",
                fontsize=13, fontweight='bold')

    sample_count = 0
    for images, labels in dataset.take(1):
        probs = model.predict(images, verbose=0).flatten()
        preds = (probs >= 0.5).astype(int)

        for i in range(min(num_samples, len(images))):
            ax = plt.subplot(3, 3, sample_count + 1)
            plt.imshow(images[i].numpy())

            true_label = int(labels[i].numpy())
            pred_label = preds[i]
            confidence = probs[i] if pred_label == 1 else (1 - probs[i])
            is_correct = (true_label == pred_label)

            title_color = "green" if is_correct else "red"
            title = f"True: {CLASS_NAMES[true_label]}\nPred: {CLASS_NAMES[pred_label]} ({confidence*100:.1f}%)"
            plt.title(title, fontsize=9, color=title_color)
            plt.axis("off")
            sample_count += 1
            if sample_count >= num_samples:
                break

    plt.tight_layout()
    save_path = os.path.join(save_dir, "test_predictions.png")
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    print(f"🖼️ Prediction samples saved: {save_path}")
    plt.close()


def evaluate(model_path=BEST_MODEL_PATH, mini=False, synthetic=False, data_dir=None):
    """Main evaluation function."""
    print("\n" + "="*60)
    print("🐾 Cat vs Dog Classifier — Evaluation Script")
    print("="*60)

    # Load model
    model = load_trained_model(model_path)

    # Load test dataset
    if data_dir:
        print(f"📂 Using custom local dataset for evaluation: {data_dir}")
        _, _, test_ds = load_from_directory(data_dir)
    elif synthetic:
        print("🧪 Using synthetic test dataset for evaluation smoke test...")
        _, _, test_ds = get_synthetic_datasets()
    elif mini:
        _, _, test_ds = get_mini_datasets()
    else:
        _, _, test_ds, _ = load_datasets(verbose=False)

    # Get predictions
    y_true, y_pred, y_prob = get_predictions(model, test_ds)

    # Compute metrics
    metrics = compute_metrics(y_true, y_pred, y_prob)

    # Confusion matrix
    plot_confusion_matrix(y_true, y_pred)

    # Sample predictions
    plot_prediction_samples(model, test_ds)

    # Save metrics to JSON
    metrics_path = os.path.join(MODELS_DIR, "test_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump({k: float(v) for k, v in metrics.items()}, f, indent=2)
    print(f"\n💾 Metrics saved: {metrics_path}")

    print("\n✅ Evaluation complete! Check docs/plots/ for visualizations.")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Cat vs Dog CNN")
    parser.add_argument("--model-path", default=BEST_MODEL_PATH)
    parser.add_argument("--mini", action="store_true", help="Use mini test set")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic test set")
    parser.add_argument("--data-dir", default=None, help="Path to custom dataset directory")
    args = parser.parse_args()

    evaluate(model_path=args.model_path, mini=args.mini, synthetic=args.synthetic, data_dir=args.data_dir)
