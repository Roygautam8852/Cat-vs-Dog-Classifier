"""
model.py — Custom CNN Architecture Definition (v2 — Enhanced)
==============================================================

Yahan hum apna Custom CNN define karte hain using Keras layers.
Koi pretrained model use nahi kiya — sab kuch scratch se build kiya hai.

v2 Improvements:
  - Image size: 150 → 224 (more detail preserved)
  - Batch Normalization har Conv block ke baad (stable training)
  - 5th Conv block added (256 filters) for deeper features
  - Better Dropout strategy

Architecture:
  Input (224x224x3)
    → Conv2D(32) + BN + ReLU → MaxPool
    → Conv2D(64) + BN + ReLU → MaxPool
    → Conv2D(128) + BN + ReLU → MaxPool
    → Conv2D(256) + BN + ReLU → MaxPool
    → Conv2D(256) + BN + ReLU → MaxPool
    → Flatten
    → Dense(512) + BN + ReLU + Dropout(0.5)
    → Dense(1) + Sigmoid  ← Binary output: 0=Cat, 1=Dog
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ─── CLASS LABEL MAPPING ────────────────────────────────────────────────────
# IMPORTANT: Yeh mapping poore project mein consistent rehni chahiye.
# Training, prediction, aur Streamlit app — sab jagah yahi use hogi.
CLASS_NAMES = {0: "Cat", 1: "Dog"}
IMG_SIZE = 224   # pixels (height = width = 224) ← UPGRADED from 150
IMG_CHANNELS = 3  # RGB = 3 channels


def build_cnn(input_shape=(IMG_SIZE, IMG_SIZE, IMG_CHANNELS)):
    """
    Custom CNN banata hai binary image classification ke liye (v2 — Enhanced).

    Architecture Explanation (Hinglish):
    ------------------------------------
    Block 1: Conv2D(32) + BatchNorm → basic edges, textures
    Block 2: Conv2D(64) + BatchNorm → curves, simple shapes
    Block 3: Conv2D(128) + BatchNorm → fur patterns, ear shapes
    Block 4: Conv2D(256) + BatchNorm → face structure, breed-specific features
    Block 5: Conv2D(256) + BatchNorm → high-level abstract features (Siamese vs Tabby etc.)
    Dense(512) + BatchNorm + Dropout(0.5) → final decision layer

    BatchNormalization kyun?
    - Har layer ke output ko normalize karta hai (mean=0, std=1)
    - Training fast aur stable hoti hai
    - Learning rate thoda zyada rakh sakte hain → faster convergence
    - Acts as mild regularizer (overfitting kam hota hai)

    Parameters:
        input_shape: tuple, default (224, 224, 3) — height, width, RGB channels

    Returns:
        model: Keras Sequential model (uncompiled)
    """
    model = keras.Sequential(
        [
            # ── INPUT LAYER ─────────────────────────────────────────────────
            # Shape: (224, 224, 3) — 224×224 pixel RGB image
            keras.Input(shape=input_shape, name="input_layer"),

            # ── BLOCK 1: 32 Filters ─────────────────────────────────────────
            # Conv2D: 32 different 3×3 kernels, padding='same' preserves spatial dims
            # Output shape after Conv: (224, 224, 32)
            layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv1"),
            layers.BatchNormalization(name="bn1"),
            # MaxPool: (224, 224, 32) → (112, 112, 32)
            layers.MaxPooling2D((2, 2), name="pool1"),

            # ── BLOCK 2: 64 Filters ─────────────────────────────────────────
            # Output after Conv: (112, 112, 64)
            layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2"),
            layers.BatchNormalization(name="bn2"),
            # Output after Pool: (56, 56, 64)
            layers.MaxPooling2D((2, 2), name="pool2"),

            # ── BLOCK 3: 128 Filters ────────────────────────────────────────
            # Output after Conv: (56, 56, 128)
            layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv3"),
            layers.BatchNormalization(name="bn3"),
            # Output after Pool: (28, 28, 128)
            layers.MaxPooling2D((2, 2), name="pool3"),

            # ── BLOCK 4: 256 Filters ────────────────────────────────────────
            # Output after Conv: (28, 28, 256)
            layers.Conv2D(256, (3, 3), activation="relu", padding="same", name="conv4"),
            layers.BatchNormalization(name="bn4"),
            # Output after Pool: (14, 14, 256)
            layers.MaxPooling2D((2, 2), name="pool4"),

            # ── BLOCK 5: 256 Filters (NEW — deeper features) ───────────────
            # Helps capture breed-specific and high-level abstract patterns
            # Output after Conv: (14, 14, 256)
            layers.Conv2D(256, (3, 3), activation="relu", padding="same", name="conv5"),
            layers.BatchNormalization(name="bn5"),
            # Output after Pool: (7, 7, 256)
            layers.MaxPooling2D((2, 2), name="pool5"),

            # ── FLATTEN ─────────────────────────────────────────────────────
            # 3D → 1D: (7, 7, 256) → (12544,)
            layers.Flatten(name="flatten"),

            # ── FULLY CONNECTED LAYER ────────────────────────────────────────
            # 12544 features → 512 neurons
            layers.Dense(512, activation="relu", name="dense1"),
            layers.BatchNormalization(name="bn_dense"),
            # Dropout: 50% neurons randomly disabled during training
            layers.Dropout(0.5, name="dropout"),

            # ── OUTPUT LAYER ─────────────────────────────────────────────────
            # 1 neuron + Sigmoid activation
            # Output range: 0.0 to 1.0
            # < 0.5 → Cat (class 0), ≥ 0.5 → Dog (class 1)
            layers.Dense(1, activation="sigmoid", name="output"),
        ],
        name="CatDogCNN_v2",
    )
    return model


def compile_model(model, learning_rate=1e-4):
    """
    Model ko compile karta hai optimizer, loss, aur metrics ke saath.

    Args:
        model: Keras model to compile
        learning_rate: Step size for gradient descent (default: 0.0001)

    Loss: Binary Cross-Entropy
        - Binary classification ke liye standard loss function
        - Formula: -[y*log(p) + (1-y)*log(1-p)]
        - Jab prediction galat hoti hai, loss badhta hai → model seekhta hai

    Optimizer: Adam
        - Adaptive Moment Estimation
        - Learning rate automatically adjust karta hai per-parameter
        - SGD se better convergence for deep learning
    """
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_model_summary(model):
    """Model ka summary print karta hai — layers, output shapes, aur parameters."""
    model.summary()
    total_params = model.count_params()
    print(f"\n📊 Total Trainable Parameters: {total_params:,}")
    print(f"   Approximate size: {total_params * 4 / 1024 / 1024:.2f} MB (float32)")
    return total_params


if __name__ == "__main__":
    # Test: model banao aur summary dekho
    print("🔨 Building Custom CNN v2...")
    model = build_cnn()
    model = compile_model(model)
    get_model_summary(model)
    print("\n✅ Model build successful!")
