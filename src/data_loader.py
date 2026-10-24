"""
data_loader.py — Dataset Loading and Preprocessing Pipeline
============================================================

Yahan hum TensorFlow Datasets se cats_vs_dogs dataset download karte hain,
usse train/validation/test mein split karte hain, aur efficient tf.data
pipeline banate hain training ke liye.

Data Flow:
  tfds.load() → raw (image, label) pairs
  → filter corrupted → resize(150,150) → normalize([0,1])
  → augment (train only) → batch → prefetch → model ready!
"""

import os
import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers

from src.model import IMG_SIZE, CLASS_NAMES

# ─── CONSTANTS ──────────────────────────────────────────────────────────────
AUTOTUNE = tf.data.AUTOTUNE  # TF automatically decides optimal parallelism
BATCH_SIZE = 32              # 32 images process karo ek baar mein (memory safe)

# Dataset splits (% of total ~23,262 usable images from tfds)
# Train: 80% (~18,610), Val: 10% (~2,326), Test: 10% (~2,326)
TRAIN_SPLIT = "train[:80%]"
VAL_SPLIT = "train[80%:90%]"
TEST_SPLIT = "train[90%:]"


def preprocess_image(image, label, augment=False):
    """
    Ek image ko model ke liye ready karta hai.

    Steps:
    1. Cast to float32 (int pixels → float)
    2. Resize to 150×150
    3. Normalize: pixels 0-255 → 0.0 to 1.0
    4. (Optional) Augmentation: flip, brightness, contrast

    Args:
        image: Raw image tensor (any size, uint8)
        label: Integer label (0=Cat, 1=Dog)
        augment: bool — apply augmentation or not

    Returns:
        image: Preprocessed float32 tensor (150, 150, 3)
        label: float32 label (for binary_crossentropy)

    Hinglish Note:
        Normalization kyun? → Neural network numbers prefer karta hai 0-1 range mein.
        Large numbers (0-255) se gradient explosion ho sakti hai.
        0-1 range mein training stable aur fast hoti hai.
    """
    # Step 1: int → float
    image = tf.cast(image, tf.float32)

    # Step 2: Resize — sab images same size chahiye model ko
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])

    # Step 3: Normalize — 0-255 to 0.0-1.0
    image = image / 255.0

    # Step 4: Augmentation (ONLY for training data!)
    # Test/Validation data augment NAHI karte — woh real-world data represent karte hain
    if augment:
        # Random horizontal flip — cat/dog kisi bhi direction mein ho sakta hai
        image = tf.image.random_flip_left_right(image)
        # Small brightness variation — lighting conditions vary karti hain
        image = tf.image.random_brightness(image, max_delta=0.1)
        # Small contrast variation
        image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
        # Clip values to stay in [0, 1] after augmentation
        image = tf.clip_by_value(image, 0.0, 1.0)

    # Label ko float32 banao (binary_crossentropy ke liye required)
    label = tf.cast(label, tf.float32)

    return image, label


def load_datasets(data_dir=None, batch_size=BATCH_SIZE, verbose=True):
    """
    TensorFlow Datasets se cats_vs_dogs load karta hai.

    Args:
        data_dir: Where to cache the downloaded dataset (None = default ~/.tensorflow_datasets)
        batch_size: Number of images per batch
        verbose: Print dataset info

    Returns:
        train_ds: Augmented, batched, prefetched training dataset
        val_ds: Preprocessed validation dataset
        test_ds: Preprocessed test dataset
        dataset_info: TFDS metadata object

    Dataset Info:
        - Source: Kaggle Dogs vs Cats (via TensorFlow Datasets)
        - Total images: ~23,262 (some corrupted ones removed by tfds automatically)
        - Labels: 0 = Cat, 1 = Dog (consistent with CLASS_NAMES in model.py)
        - License: https://www.kaggle.com/c/dogs-vs-cats/rules
    """
    if verbose:
        print("📥 Loading cats_vs_dogs from TensorFlow Datasets...")
        print("   (First time: ~800MB download. Subsequent runs: uses cache)")

    # Load dataset with integrity verification
    # tfds automatically handles download, extraction, and caching
    (raw_train, raw_val, raw_test), dataset_info = tfds.load(
        "cats_vs_dogs",
        split=[TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT],
        as_supervised=True,   # Returns (image, label) tuples
        with_info=True,       # Also return dataset metadata
        data_dir=data_dir,
    )

    if verbose:
        num_train = dataset_info.splits["train"].num_examples
        print(f"\n📊 Dataset loaded successfully!")
        print(f"   Total available images: {num_train:,}")
        print(f"   Training set:   ~{int(num_train * 0.8):,} images (80%)")
        print(f"   Validation set: ~{int(num_train * 0.1):,} images (10%)")
        print(f"   Test set:       ~{int(num_train * 0.1):,} images (10%)")
        print(f"   Classes: {CLASS_NAMES}")

    # ── TRAINING PIPELINE ──────────────────────────────────────────────────
    # shuffle: Data ko random order mein rakho — model ko order memorize na karne do
    # map: Preprocessing apply karo (with augmentation)
    # batch: 32 images ka ek group banao
    # prefetch: Next batch CPU par prepare karo while GPU/CPU current batch train kar raha hai
    train_ds = (
        raw_train
        .shuffle(buffer_size=1000, seed=42)  # Random shuffle with reproducible seed
        .map(lambda img, lbl: preprocess_image(img, lbl, augment=True),
             num_parallel_calls=AUTOTUNE)
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    # ── VALIDATION PIPELINE (NO AUGMENTATION) ─────────────────────────────
    val_ds = (
        raw_val
        .map(lambda img, lbl: preprocess_image(img, lbl, augment=False),
             num_parallel_calls=AUTOTUNE)
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    # ── TEST PIPELINE (NO AUGMENTATION) ───────────────────────────────────
    test_ds = (
        raw_test
        .map(lambda img, lbl: preprocess_image(img, lbl, augment=False),
             num_parallel_calls=AUTOTUNE)
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    return train_ds, val_ds, test_ds, dataset_info


def visualize_samples(dataset, num_samples=9, save_path=None):
    """
    Dataset se sample images show/save karta hai — label verification ke liye.

    Args:
        dataset: A tf.data.Dataset (after batching)
        num_samples: How many images to display (perfect square like 9 or 16)
        save_path: If provided, save figure to this path instead of showing
    """
    plt.figure(figsize=(10, 10))
    plt.suptitle("Sample Training Images (Augmented)", fontsize=14, fontweight='bold')

    # Ek batch le aao
    for images, labels in dataset.take(1):
        for i in range(min(num_samples, len(images))):
            ax = plt.subplot(3, 3, i + 1)
            # Image ko [0,1] → [0,255] mein convert karo display ke liye
            plt.imshow(images[i].numpy())
            label_idx = int(labels[i].numpy())
            plt.title(CLASS_NAMES[label_idx], fontsize=12)
            plt.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f"📸 Sample images saved to: {save_path}")
    else:
        plt.show()
    plt.close()


def get_mini_datasets(batch_size=BATCH_SIZE):
    """
    Quick test ke liye ek chhota subset load karta hai.
    First run mein full dataset download hoga, phir se nahi hoga.

    Returns first 500 train, 100 val, 100 test images.
    Use this for fast pipeline verification before full training.
    """
    print("🔬 Loading MINI dataset (for quick pipeline test)...")

    (raw_train, raw_val, raw_test), _ = tfds.load(
        "cats_vs_dogs",
        split=["train[:500]", "train[80%:80%+100]", "train[90%:90%+100]"],
        as_supervised=True,
        with_info=True,
    )

    train_ds = (
        raw_train.shuffle(500, seed=42)
        .map(lambda img, lbl: preprocess_image(img, lbl, augment=True),
             num_parallel_calls=AUTOTUNE)
        .batch(batch_size).prefetch(AUTOTUNE)
    )
    val_ds = (
        raw_val
        .map(lambda img, lbl: preprocess_image(img, lbl, augment=False),
             num_parallel_calls=AUTOTUNE)
        .batch(batch_size).prefetch(AUTOTUNE)
    )
    test_ds = (
        raw_test
        .map(lambda img, lbl: preprocess_image(img, lbl, augment=False),
             num_parallel_calls=AUTOTUNE)
        .batch(batch_size).prefetch(AUTOTUNE)
    )

    print("✅ Mini dataset ready!")
    return train_ds, val_ds, test_ds


def get_synthetic_datasets(batch_size=BATCH_SIZE):
    """
    CI/CD aur rapid testing ke liye synthetic dataset generate karta hai.
    Isse pura pipeline (train, callbacks, plots, save, evaluate) instant test ho jata hai
    bina 800MB download wait kiye.

    Returns:
        train_ds, val_ds, test_ds
    """
    print("🧪 Generating SYNTHETIC dataset for rapid pipeline smoke testing...")
    np.random.seed(42)

    def make_ds(n_samples):
        labels = np.random.randint(0, 2, size=n_samples).astype(np.float32)
        images = np.random.uniform(0.2, 0.8, size=(n_samples, IMG_SIZE, IMG_SIZE, 3)).astype(np.float32)
        for i in range(n_samples):
            if labels[i] == 1.0:
                images[i, :, :, 0] = np.clip(images[i, :, :, 0] + 0.25, 0.0, 1.0)
            else:
                images[i, :, :, 2] = np.clip(images[i, :, :, 2] + 0.25, 0.0, 1.0)
        return tf.data.Dataset.from_tensor_slices((images, labels)).batch(batch_size).prefetch(AUTOTUNE)

    train_ds = make_ds(128)
    val_ds = make_ds(32)
    test_ds = make_ds(32)
    print("✅ Synthetic dataset ready (128 train, 32 val, 32 test samples)!")
    return train_ds, val_ds, test_ds


def load_from_directory(data_dir, batch_size=BATCH_SIZE, validation_split=0.2):
    """
    Local directory se images load karta hai (e.g. user provided folder).
    Supports:
      1. Nested Kaggle folders: data_dir/training_set/training_set and data_dir/test_set/test_set
      2. Direct split folders: data_dir/training_set and data_dir/test_set (or train / val)
      3. Flat folder: data_dir/cats and data_dir/dogs (auto 80/20 train/val split)

    v2 Enhancements:
      - Image size now 224×224 (from model.py IMG_SIZE)
      - Much stronger data augmentation: rotation, zoom, shear, brightness, contrast
      - Helps model generalize to unusual breeds (Siamese, Sphynx, etc.)
    """
    print(f"📂 Loading dataset from local directory: {data_dir}")
    print(f"   Image size: {IMG_SIZE}×{IMG_SIZE}px")

    possible_train = [
        os.path.join(data_dir, "training_set", "training_set"),
        os.path.join(data_dir, "training_set"),
        os.path.join(data_dir, "train"),
    ]
    possible_val = [
        os.path.join(data_dir, "test_set", "test_set"),
        os.path.join(data_dir, "test_set"),
        os.path.join(data_dir, "val"),
        os.path.join(data_dir, "validation"),
        os.path.join(data_dir, "test"),
    ]

    train_dir = None
    for p in possible_train:
        if os.path.exists(p) and (os.path.exists(os.path.join(p, "cats")) or os.path.exists(os.path.join(p, "cat")) or os.path.exists(os.path.join(p, "dogs"))):
            train_dir = p
            break

    val_dir = None
    for p in possible_val:
        if os.path.exists(p) and (os.path.exists(os.path.join(p, "cats")) or os.path.exists(os.path.join(p, "cat")) or os.path.exists(os.path.join(p, "dogs"))):
            val_dir = p
            break

    if train_dir and val_dir:
        print(f"   Using Train dir: {train_dir}")
        print(f"   Using Val/Test dir: {val_dir}")
        train_raw = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            image_size=(IMG_SIZE, IMG_SIZE),
            batch_size=batch_size,
            label_mode="binary",
            shuffle=True,
            seed=42,
        )
        val_raw = tf.keras.utils.image_dataset_from_directory(
            val_dir,
            image_size=(IMG_SIZE, IMG_SIZE),
            batch_size=batch_size,
            label_mode="binary",
            shuffle=False,
        )
    else:
        print(f"   Using single root directory with auto {int((1-validation_split)*100)}/{int(validation_split*100)} split: {data_dir}")
        train_raw = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=validation_split,
            subset="training",
            seed=42,
            image_size=(IMG_SIZE, IMG_SIZE),
            batch_size=batch_size,
            label_mode="binary",
            shuffle=True,
        )
        val_raw = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=validation_split,
            subset="validation",
            seed=42,
            image_size=(IMG_SIZE, IMG_SIZE),
            batch_size=batch_size,
            label_mode="binary",
            shuffle=False,
        )

    # ── STRONG Data Augmentation (v2) ────────────────────────────────────
    # Keras preprocessing layers — GPU-accelerated, applied per-batch
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),                       # Left-right flip
        layers.RandomRotation(0.15),                           # ±15% of full circle = ±54°
        layers.RandomZoom(height_factor=(-0.2, 0.2),           # ±20% zoom
                          width_factor=(-0.2, 0.2)),
        layers.RandomTranslation(height_factor=0.1,            # ±10% shift
                                  width_factor=0.1),
        layers.RandomContrast(factor=0.2),                     # ±20% contrast
    ], name="data_augmentation")

    def augment_train(img, lbl):
        """Apply normalization + strong augmentation to training images."""
        img = img / 255.0
        img = data_augmentation(img, training=True)
        img = tf.clip_by_value(img, 0.0, 1.0)
        return img, lbl

    def normalize_val(img, lbl):
        """Apply only normalization to validation images (no augmentation)."""
        img = img / 255.0
        return img, lbl

    train_ds = train_raw.map(
        augment_train, num_parallel_calls=AUTOTUNE
    ).prefetch(AUTOTUNE)

    val_ds = val_raw.map(
        normalize_val, num_parallel_calls=AUTOTUNE
    ).prefetch(AUTOTUNE)

    print(f"✅ Local dataset loaded! (Classes: {train_raw.class_names})")
    print(f"   Augmentation: flip, rotation(±54°), zoom(±20%), shift(±10%), contrast(±20%)")
    return train_ds, val_ds, val_ds


if __name__ == "__main__":
    # Test: dataset load karo aur verify karo
    train_ds, val_ds, test_ds, info = load_datasets()
    print("\n🔍 Verifying one batch shape:")
    for images, labels in train_ds.take(1):
        print(f"   Image batch shape: {images.shape}")  # Expected: (32, 150, 150, 3)
        print(f"   Label batch shape: {labels.shape}")  # Expected: (32,)
        print(f"   Pixel range: [{images.numpy().min():.2f}, {images.numpy().max():.2f}]")
        print(f"   Unique labels: {set(labels.numpy().astype(int))}")
