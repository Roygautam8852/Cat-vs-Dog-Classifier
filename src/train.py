"""
train.py — Model Training Script
==================================

Yahan hum CNN ko actual data par train karte hain.
Training pipeline:
  1. Dataset load karo
  2. Model banao + compile karo
  3. Callbacks setup karo (ModelCheckpoint, EarlyStopping)
  4. model.fit() call karo
  5. Training history save karo
  6. Training curves plot karo

Usage:
  python -m src.train              # Full training
  python -m src.train --mini       # Quick test (500 images, 3 epochs)
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

# Project se import karo
from src.model import build_cnn, compile_model, get_model_summary
from src.data_loader import (
    load_datasets,
    get_mini_datasets,
    get_synthetic_datasets,
    load_from_directory,
    visualize_samples,
)

# ─── PATHS ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.keras")
FINAL_MODEL_PATH = os.path.join(MODELS_DIR, "cat_dog_cnn_final.keras")
HISTORY_PATH = os.path.join(MODELS_DIR, "training_history.json")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "docs", "plots")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# ─── HYPERPARAMETERS ────────────────────────────────────────────────────────
EPOCHS = 12          # Full transfer learning epochs (MobileNetV2)
MINI_EPOCHS = 3      # Quick test epochs
LEARNING_RATE = 3e-4  # Adam optimizer learning rate for transfer learning head


def get_callbacks(mini=False):
    """
    Training callbacks setup karta hai.

    ModelCheckpoint:
        - Har epoch baad check karo — agar validation accuracy improve hui?
        - Agar haan: model save karo as best_model.keras
        - Yeh ensure karta hai ki hum best wali model rakhein, last wali nahi
        - Interview tip: "Maine ModelCheckpoint use kiya taaki overfitting ke baad
          bhi best model available rahe"

    EarlyStopping:
        - Agar validation accuracy 5 epochs tak improve nahi hui → training band karo
        - Overfitting se bachata hai aur time bachata hai
        - restore_best_weights=True → sabse achhi epoch ka state restore karta hai

    ReduceLROnPlateau:
        - Agar val_loss 3 epochs tak improve nahi → learning rate aadha kar do
        - Yeh model ko fine-tune karne mein help karta hai
    """
    callbacks = [
        # Best model save karo
        keras.callbacks.ModelCheckpoint(
            filepath=BEST_MODEL_PATH,
            monitor="val_accuracy",      # Validation accuracy track karo
            save_best_only=True,         # Sirf improve hone par save karo
            mode="max",                  # Higher accuracy = better
            verbose=1,
        ),

        # Learning rate reducer
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,          # LR = LR * 0.5 (half kar do)
            patience=3,          # 3 epochs wait karo pehle
            min_lr=1e-7,         # Minimum learning rate floor
            verbose=1,
        ),
    ]

    # EarlyStopping sirf full training mein — mini mein 3 epochs hi hain
    if not mini:
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=7,               # 7 epochs no improvement → stop (allows ReduceLR to take effect)
                restore_best_weights=True,
                verbose=1,
            )
        )

    return callbacks


def plot_training_history(history, save_dir=PLOTS_DIR):
    """
    Training aur validation curves plot karta hai — 2 graphs:
    1. Accuracy over epochs (train vs val)
    2. Loss over epochs (train vs val)

    Yeh graphs diagnose karne mein help karte hain:
    - Overfitting: train accuracy >> val accuracy
    - Underfitting: dono low hain
    - Good fit: dono improve ho rahe hain aur close hain
    """
    epochs_range = range(1, len(history['accuracy']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History — Cat vs Dog CNN", fontsize=14, fontweight='bold')

    # ── Accuracy Plot ──────────────────────────────────────────────────────
    ax1.plot(epochs_range, history['accuracy'], 'b-o', label='Training Accuracy', markersize=4)
    ax1.plot(epochs_range, history['val_accuracy'], 'r-o', label='Validation Accuracy', markersize=4)
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1])

    # ── Loss Plot ──────────────────────────────────────────────────────────
    ax2.plot(epochs_range, history['loss'], 'b-o', label='Training Loss', markersize=4)
    ax2.plot(epochs_range, history['val_loss'], 'r-o', label='Validation Loss', markersize=4)
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    print(f"📈 Training curves saved: {save_path}")
    plt.close()
    return save_path


def train(mini=False, synthetic=False, data_dir=None, epochs=None):
    """
    Main training function.

    Args:
        mini: bool — True = quick test (500 images, 3 epochs)
        synthetic: bool — True = rapid smoke test (128 synthetic images, 3 epochs)
        data_dir: str — Custom directory path with cat and dog images
        epochs: int — Override number of training epochs
        Otherwise = full training (~18k images, 20 epochs)
    """
    print("\n" + "="*60)
    print("🐾 Cat vs Dog Classifier — Training Script")
    print("="*60)

    # ── Step 1: Dataset Load ───────────────────────────────────────────────
    if data_dir:
        print(f"\n📂 MODE: LOCAL DATASET ({data_dir})")
        train_ds, val_ds, test_ds = load_from_directory(data_dir)
        epochs = epochs or EPOCHS
    elif synthetic:
        print(f"\n🧪 MODE: SYNTHETIC RAPID SMOKE TEST (testing full pipeline in seconds)")
        train_ds, val_ds, test_ds = get_synthetic_datasets()
        epochs = epochs or MINI_EPOCHS
    elif mini:
        print(f"\n🔬 MODE: MINI EXPERIMENT (quick pipeline test)")
        train_ds, val_ds, test_ds = get_mini_datasets()
        epochs = epochs or MINI_EPOCHS
    else:
        print(f"\n🚀 MODE: FULL TRAINING")
        train_ds, val_ds, test_ds, _ = load_datasets()
        epochs = epochs or EPOCHS

    # ── Step 2: Model Build ────────────────────────────────────────────────
    print(f"\n🔨 Building CNN model...")
    model = build_cnn()
    model = compile_model(model, learning_rate=LEARNING_RATE)
    get_model_summary(model)

    # ── Step 3: Sample Visualization ─────────────────────────────────────
    sample_path = os.path.join(PLOTS_DIR, "sample_images.png")
    print(f"\n📸 Saving sample training images...")
    visualize_samples(train_ds, save_path=sample_path)

    # ── Step 4: Train ─────────────────────────────────────────────────────
    print(f"\n🏋️ Starting training for {epochs} epochs...")
    print(f"   Batch size: 32, Learning rate: {LEARNING_RATE}")
    print(f"   Model will be saved to: {BEST_MODEL_PATH}\n")

    callbacks = get_callbacks(mini=mini)

    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        callbacks=callbacks,
        verbose=1,
    )

    # ── Step 5: Save Final Model ───────────────────────────────────────────
    model.save(FINAL_MODEL_PATH)
    print(f"\n💾 Final model saved: {FINAL_MODEL_PATH}")

    # ── Step 6: Save Training History ─────────────────────────────────────
    history_data = {
        "accuracy": [float(v) for v in history.history['accuracy']],
        "val_accuracy": [float(v) for v in history.history['val_accuracy']],
        "loss": [float(v) for v in history.history['loss']],
        "val_loss": [float(v) for v in history.history['val_loss']],
        "epochs_trained": len(history.history['accuracy']),
        "mini_mode": mini,
    }
    with open(HISTORY_PATH, 'w') as f:
        json.dump(history_data, f, indent=2)
    print(f"📊 Training history saved: {HISTORY_PATH}")

    # ── Step 7: Plot Training Curves ──────────────────────────────────────
    plot_training_history(history.history)

    # ── Step 8: Quick Summary ─────────────────────────────────────────────
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    best_val_acc = max(history.history['val_accuracy'])

    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print(f"   Final Training Accuracy:   {final_train_acc:.4f} ({final_train_acc*100:.2f}%)")
    print(f"   Final Validation Accuracy: {final_val_acc:.4f} ({final_val_acc*100:.2f}%)")
    print(f"   Best Validation Accuracy:  {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    if not mini:
        gap = final_train_acc - final_val_acc
        if gap > 0.1:
            print(f"\n⚠️  Gap between train/val accuracy: {gap:.3f}")
            print("   This suggests some overfitting. Consider more augmentation or Dropout.")
        else:
            print(f"\n✅ Train/Val accuracy gap: {gap:.3f} — Model is generalizing well!")
    print("="*60)

    return model, history_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Cat vs Dog CNN")
    parser.add_argument("--mini", action="store_true",
                        help="Run mini experiment (fast, for testing pipeline)")
    parser.add_argument("--synthetic", action="store_true",
                        help="Run rapid smoke test on synthetic tensors (fastest, offline)")
    parser.add_argument("--data-dir", default=None,
                        help="Path to custom dataset directory (e.g. dataset/ or your folder)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Number of epochs to train (e.g. 10 or 20)")
    args = parser.parse_args()

    train(mini=args.mini, synthetic=args.synthetic, data_dir=args.data_dir, epochs=args.epochs)
