"""
model.py — Custom CNN Architecture Definition
==============================================

Yahan hum apna Custom CNN define karte hain using Keras layers.
Koi pretrained model use nahi kiya — sab kuch scratch se build kiya hai.

Architecture:
  Input (150x150x3)
    → Conv2D(32) + ReLU → MaxPool
    → Conv2D(64) + ReLU → MaxPool
    → Conv2D(128) + ReLU → MaxPool
    → Conv2D(128) + ReLU → MaxPool
    → Flatten
    → Dense(512) + ReLU + Dropout(0.5)
    → Dense(1) + Sigmoid  ← Binary output: 0=Cat, 1=Dog
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ─── CLASS LABEL MAPPING ────────────────────────────────────────────────────
# IMPORTANT: Yeh mapping poore project mein consistent rehni chahiye.
# Training, prediction, aur Streamlit app — sab jagah yahi use hogi.
CLASS_NAMES = {0: "Cat", 1: "Dog"}
IMG_SIZE = 150   # pixels (height = width = 150)
IMG_CHANNELS = 3  # RGB = 3 channels


def build_cnn(input_shape=(IMG_SIZE, IMG_SIZE, IMG_CHANNELS)):
    """
    Custom CNN banata hai binary image classification ke liye.

    Architecture Explanation (Hinglish):
    ------------------------------------
    Block 1: Conv2D(32 filters) → hum edges aur basic textures seekhte hain
    Block 2: Conv2D(64 filters) → thodi complex shapes — curves, eyes ke outline
    Block 3: Conv2D(128 filters) → aur complex features — fur patterns, face structure
    Block 4: Conv2D(128 filters) → high-level abstract features combine karte hain
    Flatten: 3D feature map → 1D vector
    Dense(512): Final classification decision — "iske features cat jaisi hain ya dog jaisi?"
    Dropout(0.5): Overfitting rokne ke liye — training mein 50% neurons randomly band
    Dense(1) + Sigmoid: Final probability — 0.0 to 1.0 (≥0.5 = Dog, <0.5 = Cat)

    Parameters:
        input_shape: tuple, default (150, 150, 3) — height, width, RGB channels

    Returns:
        model: Keras Sequential model (uncompiled)
    """
    model = keras.Sequential(
        [
            # ── INPUT LAYER ─────────────────────────────────────────────────
            # Shape: (150, 150, 3) — 150×150 pixel RGB image
            keras.Input(shape=input_shape, name="input_layer"),

            # ── BLOCK 1: 32 Filters ─────────────────────────────────────────
            # Conv2D: 32 different 3×3 kernels slide across the image
            # Output shape: (148, 148, 32)  [150-3+1 = 148]
            layers.Conv2D(32, (3, 3), activation="relu", padding="valid", name="conv1"),
            # MaxPool: Take max from every 2×2 window → halves spatial dimensions
            # Output shape: (74, 74, 32)
            layers.MaxPooling2D((2, 2), name="pool1"),

            # ── BLOCK 2: 64 Filters ─────────────────────────────────────────
            # Output after Conv: (72, 72, 64)
            layers.Conv2D(64, (3, 3), activation="relu", padding="valid", name="conv2"),
            # Output after Pool: (36, 36, 64)
            layers.MaxPooling2D((2, 2), name="pool2"),

            # ── BLOCK 3: 128 Filters ────────────────────────────────────────
            # Output after Conv: (34, 34, 128)
            layers.Conv2D(128, (3, 3), activation="relu", padding="valid", name="conv3"),
            # Output after Pool: (17, 17, 128)
            layers.MaxPooling2D((2, 2), name="pool3"),

            # ── BLOCK 4: 128 Filters ────────────────────────────────────────
            # Output after Conv: (15, 15, 128)
            layers.Conv2D(128, (3, 3), activation="relu", padding="valid", name="conv4"),
            # Output after Pool: (7, 7, 128)
            layers.MaxPooling2D((2, 2), name="pool4"),

            # ── FLATTEN ─────────────────────────────────────────────────────
            # 3D → 1D: (7, 7, 128) → (6272,)
            # Yeh step CNN ko Dense layers se connect karta hai
            layers.Flatten(name="flatten"),

            # ── FULLY CONNECTED (Dense) LAYER ───────────────────────────────
            # 6272 features → 512 neurons
            # ReLU: negative values zero kar do, positive rakhne do
            layers.Dense(512, activation="relu", name="dense1"),

            # ── DROPOUT ─────────────────────────────────────────────────────
            # Training mein randomly 50% neurons ko 0 kar do
            # Isse network kisi ek pattern par over-depend nahi karta
            # Inference (prediction) mein dropout automatically OFF ho jata hai
            layers.Dropout(0.5, name="dropout"),

            # ── OUTPUT LAYER ─────────────────────────────────────────────────
            # 1 neuron + Sigmoid activation
            # Output range: 0.0 to 1.0
            # < 0.5 → Cat (class 0), ≥ 0.5 → Dog (class 1)
            layers.Dense(1, activation="sigmoid", name="output"),
        ],
        name="CatDogCNN",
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
    print("🔨 Building Custom CNN...")
    model = build_cnn()
    model = compile_model(model)
    get_model_summary(model)
    print("\n✅ Model build successful!")
