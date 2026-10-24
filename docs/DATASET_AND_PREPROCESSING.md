# Dataset & Preprocessing — Cat vs Dog Classifier

## Dataset Source

| Property | Value |
|----------|-------|
| **Name** | Kaggle Dogs vs Cats |
| **Provider** | TensorFlow Datasets (tfds) |
| **tfds name** | `cats_vs_dogs` |
| **Total images** | ~23,262 (after removing corrupted) |
| **Image format** | JPEG, varying sizes |
| **Original source** | Kaggle Competition (2013) |
| **License** | Kaggle competition rules apply (personal/educational use OK) |

## How We Download It

```python
import tensorflow_datasets as tfds

(raw_train, raw_val, raw_test), info = tfds.load(
    "cats_vs_dogs",
    split=["train[:80%]", "train[80%:90%]", "train[90%:]"],
    as_supervised=True,  # Returns (image, label) tuples
    with_info=True,
)
```

**First run:** ~800MB downloaded to `~/.tensorflow_datasets/cats_vs_dogs/`  
**Subsequent runs:** Uses cached data — instant load

## Dataset Splits (No Data Leakage)

```
Total: ~23,262 images
  ├── Train:      80% = ~18,610 images  (model learns from these)
  ├── Validation: 10% = ~2,326 images   (hyperparameter tuning)
  └── Test:       10% = ~2,326 images   (final evaluation only)
```

**Data leakage prevention:**
- `train[:80%]` = first 80% of the shuffled dataset
- `train[80%:90%]` = next 10% (no overlap with train)
- `train[90%:]` = remaining 10% (no overlap with either)
- These slices are mutually exclusive by design

## Class Mapping

```python
# Defined in src/model.py — used everywhere
CLASS_NAMES = {0: "Cat", 1: "Dog"}
```

TensorFlow Datasets assigns: label 0 = cat, label 1 = dog  
This matches our CLASS_NAMES dictionary exactly.

## Preprocessing Steps (per image)

### Step 1: Cast to float32
```python
image = tf.cast(image, tf.float32)
```
Raw images are uint8 (0-255). float32 needed for division.

### Step 2: Resize
```python
image = tf.image.resize(image, [150, 150])
```
All images resized to 150×150 pixels.  
**Why 150?** Balance between detail and computation on CPU.  
Bigger (224×224) = more detail but ~2.2× more memory per image.

### Step 3: Normalize
```python
image = image / 255.0
```
Pixels 0-255 → 0.0-1.0. Stable gradient flow.

### Step 4: Augmentation (Training Only)
```python
image = tf.image.random_flip_left_right(image)    # Mirror
image = tf.image.random_brightness(image, 0.1)    # ±10% brightness
image = tf.image.random_contrast(image, 0.9, 1.1) # ±10% contrast
image = tf.clip_by_value(image, 0.0, 1.0)         # Keep in range
```

**Why only training?**  
Validation/test represent real-world data distribution.  
Augmenting them would give artificially different results from reality.

## Corrupted Images

tfds automatically handles this:
- Hash verification during download
- Corrupted examples skipped automatically
- ~261 images removed from original 23,523 → 23,262 usable

## tf.data Pipeline Efficiency

```python
train_ds = (
    raw_train
    .shuffle(buffer_size=1000, seed=42)  # Randomize order
    .map(preprocess_fn, num_parallel_calls=AUTOTUNE)  # Parallel preprocessing
    .batch(32)           # Group into batches
    .prefetch(AUTOTUNE)  # Pre-load next batch while training
)
```

**prefetch** is critical for CPU training: while the model trains on batch N, the pipeline is preparing batch N+1. Prevents CPU idle time.
