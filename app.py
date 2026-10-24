"""
app.py — Streamlit Web Application for Cat vs Dog Classifier
=============================================================

Yeh file humara main Streamlit application hai.
Users yahan ek image upload karte hain aur model predict karta hai:
Cat hai ya Dog?

Launch command:
  streamlit run app.py

Architecture:
  app.py → src/predict.py → src/model.py (constants) → models/best_model.keras

IMPORTANT:
  - Model sirf ek baar load hota hai (Streamlit caching se)
  - Image upload karne se training dobara NAHI hoti
  - Prediction pure inference hai — no learning happens here
"""

import os
import sys
import streamlit as st
from PIL import Image, ImageOps
import tensorflow as tf


def safe_display_image(img, caption=None):
    """Compatible image display across different Streamlit versions (1.35 - 1.40+)."""
    try:
        st.image(img, caption=caption, use_column_width=True)
    except TypeError:
        try:
            st.image(img, caption=caption, use_container_width=True)
        except TypeError:
            st.image(img, caption=caption)

# ─── PAGE CONFIG (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="Cat vs Dog Classifier | CNN",
    page_icon="🐾",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─── PATHS ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.keras")

# Add project root to Python path so src.* imports work
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.predict import load_model_for_inference, predict_image

# ─── CUSTOM CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        color: #e0e0e0;
    }

    /* Title styling */
    .main-title {
        text-align: center;
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #f7971e, #ffd200);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        text-align: center;
        color: #a0aec0;
        font-size: 1rem;
        margin-bottom: 2rem;
    }

    /* Result card */
    .result-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        backdrop-filter: blur(10px);
        margin-top: 1rem;
    }

    .result-class {
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }

    .confidence-bar {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        height: 12px;
        margin: 1rem 0;
        overflow: hidden;
    }

    /* Warning box */
    .warning-box {
        background: rgba(255, 193, 7, 0.1);
        border: 1px solid rgba(255, 193, 7, 0.3);
        border-radius: 8px;
        padding: 0.75rem;
        font-size: 0.85rem;
        color: #ffc107;
        margin-top: 1rem;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #666;
        font-size: 0.8rem;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(255,255,255,0.1);
    }

    /* Upload area */
    .stFileUploader {
        border-radius: 12px;
    }

    /* Button */
    .stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #f7971e, #ffd200);
        color: #1a1a2e;
        border: none;
        border-radius: 12px;
        font-weight: 700;
        font-size: 1.1rem;
        padding: 0.6rem 1rem;
        cursor: pointer;
        transition: transform 0.1s ease;
    }
    .stButton > button:hover {
        transform: scale(1.02);
    }
</style>
""", unsafe_allow_html=True)


# ─── MODEL LOADING (Cached — runs only once per session) ───────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    """
    Model ko ek baar load karta hai aur cache karta hai.

    @st.cache_resource kyun?
    - Streamlit par jab bhi koi interaction hoti hai (button click, upload),
      pure script dobara run hoti hai
    - Agar caching nahi hoti → model har click par dobara load hota (~2-5 sec)
    - cache_resource: Heavy objects (ML models, DB connections) ke liye ideal
    - Ek baar load → session bhar same model instance reuse
    """
    if not os.path.exists(BEST_MODEL_PATH):
        return None, f"Model not found at: {BEST_MODEL_PATH}"
    try:
        model = tf.keras.models.load_model(BEST_MODEL_PATH)
        return model, None
    except Exception as e:
        return None, str(e)


# ─── HEADER ─────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🐾 Cat vs Dog Classifier</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Custom CNN built from scratch · Upload any image to classify</p>',
    unsafe_allow_html=True
)

# ─── SIDEBAR (Info) ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📖 About This Project")
    st.info(
        """
        **Architecture:** Custom CNN v2 (No pretrained models)
        - BatchNormalization + 5 Conv blocks
        
        **Training:** Kaggle cats_vs_dogs
        ~10,000 images · 25 epochs · CPU training
        
        **Input:** 224×224 RGB image
        **Output:** Cat (0) or Dog (1) + confidence %
        
        **Tech Stack:**
        - TensorFlow/Keras
        - Streamlit
        - Python 3.12
        """
    )
    st.markdown("---")
    st.markdown("### 🎛️ Detection Threshold")
    conf_threshold = st.slider(
        "Confidence Threshold:",
        min_value=51,
        max_value=90,
        value=51,
        step=1,
        format="%d%%",
        help="If model confidence is below this percentage, it flags the image as 'Other (Not Cat/Dog)' instead of guessing.",
    ) / 100.0

    st.markdown("---")
    st.markdown("### ⚠️ Rejection Logic")
    st.info(
        """
        - **Below Threshold:** Flagged as *Other (Not Cat or Dog)*
        - **Above Threshold:** Classified as Cat or Dog
        - Prevents forced binary guesses on cars, people, or buildings!
        """
    )
    st.markdown("---")
    st.markdown("**Made with ❤️ for B.Tech CSE Portfolio**")

# ─── LOAD MODEL ─────────────────────────────────────────────────────────────
with st.spinner("🔄 Loading model..."):
    model, model_error = load_model()

if model_error:
    st.error(f"❌ **Model Not Found**\n\n{model_error}")
    st.info(
        """
        **Training kaise karein:**
        ```bash
        # Virtual environment activate karein:
        .venv\\Scripts\\activate

        # Mini test (3 min, pipeline verify):
        python -m src.train --mini

        # Full training (30-60 min):
        python -m src.train
        ```
        """
    )
    st.stop()
else:
    st.success("✅ Model loaded successfully! Upload an image to predict.")

# ─── FILE UPLOAD ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📁 Upload Image")

uploaded_file = st.file_uploader(
    label="Choose a JPG, JPEG, or PNG image",
    type=["jpg", "jpeg", "png"],
    help="Upload a clear photo of a cat or dog. The model works best on real photographs.",
    key="image_uploader",
)

# ─── PREDICTION SECTION ──────────────────────────────────────────────────────
if uploaded_file is not None:
    # Show two columns: image preview | prediction result
    col1, col2 = st.columns([1, 1], gap="medium")

    with col1:
        st.markdown("#### 🖼️ Uploaded Image")
        try:
            # Display image preview (supports any resolution, orientation, and format)
            pil_img = Image.open(uploaded_file)
            try:
                pil_img = ImageOps.exif_transpose(pil_img)
            except Exception:
                pass

            safe_display_image(pil_img, caption=f"{uploaded_file.name}")
            st.caption(
                f"📏 **Original:** {pil_img.size[0]}×{pil_img.size[1]}px ({pil_img.mode})  \n"
                f"🔄 **Auto-resized for CNN:** 224×224px"
            )
        except Exception as e:
            st.error(f"❌ Cannot display image: {e}")
            st.stop()

    with col2:
        st.markdown("#### 🔮 Prediction")
        predict_btn = st.button("🐾 Predict — Cat or Dog?", key="predict_btn")

        if predict_btn:
            with st.spinner("Analyzing image..."):
                try:
                    # Reset file pointer before reading (important!)
                    uploaded_file.seek(0)
                    image_bytes = uploaded_file.read()

                    # Run prediction with OOD threshold
                    result = predict_image(model, image_bytes, confidence_threshold=conf_threshold)

                    class_name = result["class_name"]
                    is_other = result["is_other"]
                    confidence = result["confidence"]
                    raw_prob = result["raw_probability"]
                    candidate = result["candidate_class"]

                    if is_other:
                        emoji = "🚫"
                        color = "#ff4b4b"
                        title_text = "Other / Not Cat or Dog"
                        subtitle_text = (
                            f"<div style='color: #fc8181; font-weight: 600; font-size: 1rem; margin-top: 0.3rem;'>"
                            f"This image does not belong to Cat or Dog!</div>"
                            f"<div style='color: #a0aec0; font-size: 0.85rem; margin-top: 0.4rem;'>"
                            f"Model uncertainty is high (Confidence {confidence*100:.1f}% is below {int(conf_threshold*100)}% threshold). "
                            f"Closest vague similarity was {candidate}.</div>"
                        )
                    else:
                        emoji = "🐱" if class_name == "Cat" else "🐶"
                        color = "#61dafb" if class_name == "Cat" else "#f6a623"
                        title_text = class_name
                        subtitle_text = (
                            f"<div style='color: #a0aec0; font-size: 0.95rem; margin-top: 0.3rem;'>"
                            f"Confidence: <strong style='color: {color};'>{confidence*100:.1f}%</strong></div>"
                        )

                    # Result card
                    st.markdown(f"""
                    <div class="result-card" style="border: 2px solid {color}44;">
                        <div class="result-class" style="color: {color};">
                            {emoji} {title_text}
                        </div>
                        {subtitle_text}
                    </div>
                    """, unsafe_allow_html=True)

                    # Confidence progress bar using Streamlit native
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.progress(confidence, text=f"Confidence: {confidence*100:.1f}%")

                    # Raw probability breakdown
                    with st.expander("📊 Detailed Scores"):
                        st.markdown(f"""
                        | Class | Raw Score | Interpretation |
                        |-------|-----------|----------------|
                        | 🐱 Cat | `{(1-raw_prob):.4f}` | {(1-raw_prob)*100:.1f}% cat-like |
                        | 🐶 Dog | `{raw_prob:.4f}` | {raw_prob*100:.1f}% dog-like |
                        
                        *Raw scores are sigmoid outputs (0.0–1.0). Threshold = 0.5*
                        """)

                    # Warning about confidence
                    st.markdown("""
                    <div class="warning-box">
                        ⚠️ <strong>Note:</strong> This is a binary classifier trained only on cat and dog images.
                        If you upload an image without a cat or dog, the model will still predict one of the two classes.
                        Confidence score reflects the model's internal estimate, not guaranteed accuracy.
                    </div>
                    """, unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"❌ Prediction failed: {str(e)}")
                    st.info(
                        "Please ensure the uploaded file is a valid image (JPG, JPEG, or PNG)."
                    )
        else:
            st.info("👆 Click the **Predict** button to classify this image.")

# ─── INSTRUCTIONS (shown when no image uploaded) ────────────────────────────
else:
    st.markdown("""
    <div style="text-align:center; padding: 3rem 1rem; color: #666;">
        <div style="font-size: 4rem; margin-bottom: 1rem;">📸</div>
        <h3 style="color: #888;">Upload an image to get started</h3>
        <p>Supported formats: JPG, JPEG, PNG</p>
        <p>Works best with clear photos of cats or dogs</p>
    </div>
    """, unsafe_allow_html=True)

# ─── FOOTER ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    <p>🐾 Cat vs Dog Classifier | Custom CNN | Built with TensorFlow & Streamlit</p>
    <p>B.Tech CSE Portfolio Project · Python 3.12 · Windows 11</p>
</div>
""", unsafe_allow_html=True)
