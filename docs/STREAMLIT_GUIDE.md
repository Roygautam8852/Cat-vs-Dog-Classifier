# Streamlit Guide — Cat vs Dog Classifier

## What is Streamlit?

Streamlit ek open-source Python library hai jo pure Python se interactive web apps banane deti hai — bina HTML, CSS, ya JavaScript likhe.

## Local Launch

```powershell
# 1. Activate virtual environment
.venv\Scripts\activate

# 2. Launch app
streamlit run app.py

# Expected output:
# You can now view your Streamlit app in your browser.
# Local URL: http://localhost:8501
```

Browser automatically open ho jata hai `http://localhost:8501` par.

## How the App Works

### 1. Model Loading (Once Per Session)
```python
@st.cache_resource(show_spinner=False)
def load_model():
    return tf.keras.models.load_model(BEST_MODEL_PATH), None
```
`@st.cache_resource` ensures model loads only once. Streamlit reruns the script on every interaction, but cached functions are skipped.

### 2. File Upload
```python
uploaded_file = st.file_uploader("Choose image", type=["jpg", "jpeg", "png"])
```
Returns a `UploadedFile` object (file-like, with `.read()` and `.seek()`).

### 3. Image Display
```python
pil_img = Image.open(uploaded_file)
st.image(pil_img, use_container_width=True)
```
Displays image in browser. Uses Pillow to open.

### 4. Prediction
```python
uploaded_file.seek(0)   # Reset file pointer (critical!)
image_bytes = uploaded_file.read()
result = predict_image(model, image_bytes)
```
`seek(0)` is needed because `st.image()` already read the file. Without it, `read()` returns empty bytes.

### 5. Result Display
```python
st.progress(confidence, text=f"Confidence: {confidence*100:.1f}%")
```
Confidence bar using native Streamlit component.

## Error Handling

| Error Condition | How Handled |
|----------------|-------------|
| Model not found | `st.error()` + training instructions + `st.stop()` |
| Invalid image file | `st.error()` with help message |
| Prediction exception | `st.error()` with error detail |
| Non-cat/dog image | Warning note in UI explaining binary classifier limitation |

## Caching Explained

```
First load:        model loaded from disk → cached → displayed in 2-3 sec
Subsequent loads:  cached model returned instantly → no disk I/O
```

Without `@st.cache_resource`:
- User clicks "Predict" → script reruns → model reloads (~2-5 sec) → very slow UX

## App File Structure

```
app.py
  ├── import src.predict (load_model_for_inference, predict_image)
  ├── st.set_page_config()      ← Page title, icon, layout
  ├── Custom CSS                ← Dark theme, gradient styling
  ├── @st.cache_resource load_model()
  ├── Sidebar (project info + limitations)
  ├── st.file_uploader()
  └── Predict button → predict_image() → result display
```

## Troubleshooting Streamlit

**Port already in use:**
```powershell
streamlit run app.py --server.port 8502
```

**Module not found error:**
```powershell
# Make sure you're in the project root AND venv is active
.venv\Scripts\activate
streamlit run app.py
```

**ModuleNotFoundError: src.predict:**  
Ensure you run `streamlit run app.py` from `cat-dog-classifier/` directory, not from inside `src/`.
