# Troubleshooting Guide — Cat vs Dog Classifier

## Issue 1: TensorFlow Installation Fails

**Error:** `ERROR: Could not find a version that satisfies the requirement tensorflow==2.17.0`

**Cause:** Python version incompatible, or pip too old.

**Fix:**
```powershell
# Check Python version (must be 3.9-3.12)
python --version

# Upgrade pip first
python -m pip install --upgrade pip

# Try again
pip install tensorflow==2.17.0
```

---

## Issue 2: NumPy Compatibility Error

**Error:** `AttributeError: module 'numpy' has no attribute 'bool'` or similar

**Cause:** NumPy 2.x installed instead of 1.x (TF 2.17 requires NumPy 1.x)

**Fix:**
```powershell
pip uninstall numpy -y
pip install numpy==1.26.4
```

---

## Issue 3: ModuleNotFoundError: src.model

**Error:** `ModuleNotFoundError: No module named 'src'`

**Cause:** Running python from wrong directory, or venv not activated.

**Fix:**
```powershell
# Make sure you're in the project root
cd "d:\Image Classification\cat-dog-classifier"

# Activate venv
.venv\Scripts\activate

# Run with -m flag (not python src/train.py)
python -m src.train --mini
```

---

## Issue 4: Dataset Download Fails / Slow

**Error:** Download hangs or connection error

**Fix:**
```powershell
# tfds caches downloads — if partial download exists, delete and retry
Remove-Item -Recurse -Force "$env:USERPROFILE\tensorflow_datasets\cats_vs_dogs"

# Retry
python -m src.train --mini
```

If internet is unstable, tfds download may resume from where it stopped.

---

## Issue 5: Out of Memory Error During Training

**Error:** `ResourceExhaustedError` or system becomes unresponsive

**Cause:** Batch size too large for available RAM.

**Fix in src/data_loader.py:**
```python
BATCH_SIZE = 16  # Reduce from 32 to 16
```

---

## Issue 6: Model Not Found When Running Streamlit

**Error:** `❌ Model Not Found` message in Streamlit UI

**Cause:** Model hasn't been trained yet, or wrong path.

**Fix:**
```powershell
# Train model first
python -m src.train

# Then launch Streamlit
streamlit run app.py
```

---

## Issue 7: Streamlit Won't Launch

**Error:** `bash: streamlit: command not found`

**Cause:** Virtual environment not activated.

**Fix:**
```powershell
# Activate venv first
.venv\Scripts\activate

# Now launch
streamlit run app.py
```

---

## Issue 8: Streamlit Port Already in Use

**Error:** `OSError: [Errno 98] Address already in use`

**Fix:**
```powershell
streamlit run app.py --server.port 8502
```

---

## Issue 9: PIL UnidentifiedImageError

**Error:** `PIL.UnidentifiedImageError: cannot identify image file`

**Cause:** Uploaded file is not a valid image (e.g., renamed file).

**How handled:** `app.py` wraps PIL operations in try/except and shows `st.error()` to user.

---

## Issue 10: Training Very Slow

**Symptoms:** Each epoch takes >5 minutes

**Causes & Fixes:**
1. `prefetch(AUTOTUNE)` missing → check data_loader.py pipeline
2. Other heavy processes running → close browser, IDE, etc.
3. Antivirus scanning tensorflow_datasets folder → add exclusion in Windows Security

**Verify pipeline efficiency:**
```python
# Time one batch
import time
for batch in train_ds.take(1):
    start = time.time()
    model.train_on_batch(*batch)
    print(f"One batch: {time.time()-start:.2f}s")
```

---

## Issue 11: Old Keras Model Incompatible

**Error:** `ValueError: Unknown layer: ...` when loading model

**Cause:** Model saved with different TF version.

**Fix:** Retrain with current TF version:
```powershell
python -m src.train
```

---

## Issue 12: Incorrect Predictions (All Cat or All Dog)

**Cause:** Label mapping mismatch between training and inference.

**Verify:**
```python
# In Python console with venv active
from src.model import CLASS_NAMES
print(CLASS_NAMES)  # Must be {0: 'Cat', 1: 'Dog'}
```

If classes are swapped, the model learned the right features but the labels are inverted. Retrain from scratch.
