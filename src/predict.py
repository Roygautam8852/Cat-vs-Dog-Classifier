"""
predict.py — Single Image Prediction Pipeline
===============================================

Yahan hum ek naya image upload karte hain aur model se predict karte hain
ki woh cat hai ya dog.

IMPORTANT: Preprocessing yahan exactly same honi chahiye jaise training mein thi.
Agar preprocessing match nahi karti → galat predictions aati hain!

Training preprocessing (data_loader.py):
  1. float32 cast
  2. resize (150, 150)
  3. normalize / 255.0
  4. (augmentation only during training — NOT here)

Inference preprocessing (predict.py):
  1. Pillow se image open karo
  2. RGB convert karo (ensure 3 channels)
  3. resize (150, 150)
  4. numpy array → float32
  5. normalize / 255.0
  6. Add batch dimension: (150,150,3) → (1,150,150,3)

Usage:
  python -m src.predict --image path/to/image.jpg
  OR import and use predict_image() from app.py
"""

import os
import sys
import argparse
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError

from src.model import IMG_SIZE, CLASS_NAMES

# ─── PATHS ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.keras")


def load_model_for_inference(model_path=BEST_MODEL_PATH):
    """
    Inference ke liye model load karta hai.

    Args:
        model_path: Path to saved .keras model

    Returns:
        model: Loaded Keras model

    Note: Training dobara nahi hoti — sirf weights load hoti hain.
    Yahi difference hai model.fit() aur model.predict() mein.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"❌ Trained model not found at: {model_path}\n"
            f"   Please train the model first:\n"
            f"   python -m src.train\n"
            f"   (or for quick test: python -m src.train --mini)"
        )
    try:
        return tf.keras.models.load_model(model_path)
    except (TypeError, ValueError):
        # Handle Keras 3.10+ -> 3.5 serialization diffs (e.g. Dense quantization_config)
        import tempfile
        import zipfile
        from src.model import build_cnn, compile_model

        with zipfile.ZipFile(model_path, "r") as zf:
            if "model.weights.h5" not in zf.namelist():
                raise
            with tempfile.TemporaryDirectory() as tmpdir:
                weights_file = zf.extract("model.weights.h5", tmpdir)
                model = compile_model(build_cnn(weights=None))
                model.load_weights(weights_file)
                return model


def preprocess_for_inference(image_input):
    """
    Ek image ko inference ke liye ready karta hai.

    Args:
        image_input: Can be:
            - str/path: File path to image
            - PIL.Image.Image: Already loaded PIL image
            - bytes: Raw image bytes (from Streamlit file_uploader)

    Returns:
        img_array: numpy array of shape (1, 150, 150, 3), float32, [0.0, 1.0]
        pil_image: PIL Image object (for display in Streamlit)

    Raises:
        ValueError: If image cannot be processed
        UnidentifiedImageError: If file is not a valid image
    """
    # ── Step 1: Load image from different input types ───────────────────
    if isinstance(image_input, (str, os.PathLike)):
        # File path se load karo
        if not os.path.exists(image_input):
            raise FileNotFoundError(f"Image file not found: {image_input}")
        pil_image = Image.open(image_input)
    elif isinstance(image_input, bytes):
        # Bytes se load karo (Streamlit file_uploader returns bytes)
        from io import BytesIO
        pil_image = Image.open(BytesIO(image_input))
    elif isinstance(image_input, Image.Image):
        # Already a PIL Image
        pil_image = image_input
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    # Auto-orient based on EXIF (handles photos from mobile phones & cameras)
    try:
        pil_image = ImageOps.exif_transpose(pil_image)
    except Exception:
        pass

    # ── Step 2: Ensure RGB (3 channels) ─────────────────────────────────
    # PNG images can be RGBA (4 channels) — hum convert karte hain RGB mein
    # Grayscale (L mode) bhi ho sakta hai — woh bhi RGB mein convert
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    # ── Step 3: Resize to 150×150 ────────────────────────────────────────
    # Yahi size CNN ne training mein expect ki thi
    img_resized = pil_image.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)

    # ── Step 4: Convert to numpy array ───────────────────────────────────
    img_array = np.array(img_resized, dtype=np.float32)
    # Shape: (150, 150, 3) — height, width, channels

    # ── Step 5: Normalize: 0-255 → 0.0-1.0 ─────────────────────────────
    img_array = img_array / 255.0

    # ── Step 6: Add batch dimension ──────────────────────────────────────
    # Model ko batch input chahiye: (N, H, W, C)
    # Hum ek hi image predict kar rahe hain: (1, 150, 150, 3)
    img_array = np.expand_dims(img_array, axis=0)

    return img_array, pil_image


def predict_image(model, image_input, confidence_threshold=0.65):
    """
    Ek image ko classify karta hai: Cat, Dog, ya 'Other (Not Cat/Dog)'.

    OOD (Out-of-Distribution) Detection:
      Agar koi user car, bike, human, ya building ki photo deta hai, toh
      binary classifier ka sigmoid output ~0.5 ke kareeb rehta hai (maximum uncertainty).
      Agar confidence threshold (default 65%) se kam hai, toh model use
      'Other / Not Cat or Dog' declare karta hai!

    Args:
        model: Loaded Keras model
        image_input: File path, bytes, or PIL Image
        confidence_threshold: float (0.50 to 0.90) — Minimum confidence required

    Returns:
        dict with:
            - 'class_name': "Cat", "Dog", or "Other (Not Cat/Dog)"
            - 'is_other': bool — True if image is neither cat nor dog
            - 'candidate_class': "Cat" or "Dog" (closest category)
            - 'class_index': 0 or 1
            - 'confidence': float (0.0 to 1.0)
            - 'raw_probability': float — raw sigmoid output
            - 'pil_image': PIL Image (for display)
    """
    # Preprocess
    img_array, pil_image = preprocess_for_inference(image_input)

    # Predict
    raw_prob = float(model.predict(img_array, verbose=0)[0][0])
    # raw_prob: sigmoid output, range [0.0, 1.0]

    # Classify
    candidate_index = 1 if raw_prob >= 0.5 else 0
    candidate_name = CLASS_NAMES[candidate_index]

    # Confidence calculation:
    confidence = raw_prob if candidate_index == 1 else (1.0 - raw_prob)

    # Out-of-Distribution / Ambiguity Check:
    if confidence < confidence_threshold:
        is_other = True
        class_name = "Other (Not Cat/Dog)"
    else:
        is_other = False
        class_name = candidate_name

    return {
        "class_name": class_name,
        "is_other": is_other,
        "candidate_class": candidate_name,
        "class_index": candidate_index,
        "confidence": float(confidence),
        "raw_probability": float(raw_prob),
        "pil_image": pil_image,
        "threshold": float(confidence_threshold),
    }


def predict_from_path(image_path, model_path=BEST_MODEL_PATH):
    """
    Command-line use ke liye helper function.
    Model load karo, ek image predict karo, result print karo.
    """
    model = load_model_for_inference(model_path)
    result = predict_image(model, image_path)

    print("\n" + "="*40)
    print("🐾 PREDICTION RESULT")
    print("="*40)
    print(f"  Image: {os.path.basename(image_path)}")
    print(f"  Predicted Class: {result['class_name']}")
    print(f"  Confidence: {result['confidence']*100:.2f}%")
    print(f"  Raw Probability (Dog): {result['raw_probability']:.4f}")
    print("="*40)
    print("\n⚠️  Note: Confidence score is the model's internal estimate.")
    print("   It does not guarantee correctness.")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict cat or dog from image")
    parser.add_argument("--image", required=True, help="Path to image file")
    parser.add_argument("--model-path", default=BEST_MODEL_PATH)
    args = parser.parse_args()

    predict_from_path(args.image, model_path=args.model_path)
