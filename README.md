# 🐾 Cat vs Dog Image Classifier

> A custom Convolutional Neural Network (CNN) built from scratch using TensorFlow/Keras — no pretrained models!  
> Built as a portfolio project for B.Tech CSE placement preparation.

## Features

- ✅ Custom CNN architecture (no pretrained models, no transfer learning)
- ✅ ~23,000 labelled training images from TensorFlow Datasets
- ✅ Data augmentation, ModelCheckpoint, EarlyStopping
- ✅ Evaluation: Accuracy, Precision, Recall, F1, Confusion Matrix
- ✅ Streamlit web UI — upload any image → predict Cat or Dog
- ✅ Comprehensive documentation for learning and interviews

## Architecture Overview

```
Input (150×150×3)
  → Conv2D(32)+ReLU+MaxPool  → Conv2D(64)+ReLU+MaxPool
  → Conv2D(128)+ReLU+MaxPool → Conv2D(128)+ReLU+MaxPool
  → Flatten → Dense(512)+ReLU+Dropout(0.5)
  → Dense(1)+Sigmoid → Cat (0) or Dog (1)
```

Total parameters: ~3.45 Million

## Tech Stack

| Technology | Version | Role |
|-----------|---------|------|
| Python | 3.12.10 | Primary language |
| TensorFlow/Keras | 2.17.0 | CNN framework |
| NumPy | 1.26.4 | Array operations |
| Pillow | 10.4.0 | Image processing |
| Matplotlib | 3.9.2 | Visualizations |
| Scikit-learn | 1.5.2 | Evaluation metrics |
| Streamlit | 1.39.0 | Web UI |
| TF Datasets | 4.9.6 | Dataset download |

## Dataset Setup

No manual download needed! Dataset downloads automatically on first training:

```powershell
python -m src.train   # Triggers tfds download (~800MB on first run)
```

Dataset: Kaggle Dogs vs Cats via TensorFlow Datasets  
Split: 80% train / 10% validation / 10% test

## Installation

```powershell
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

## Training

```powershell
# Activate venv first!
.venv\Scripts\activate

# Quick pipeline test (500 images, 3 epochs, ~3-5 min)
python -m src.train --mini

# Full training (~18,600 images, 20 epochs, ~30-60 min on CPU)
python -m src.train
```

Saved artifacts:
- `models/best_model.keras` — best checkpoint
- `docs/plots/training_curves.png` — accuracy/loss graphs

## Evaluation

```powershell
python -m src.evaluate
```

Generates:
- `docs/plots/confusion_matrix.png`
- `docs/plots/test_predictions.png`
- `models/test_metrics.json`

## Launch Streamlit UI

```powershell
streamlit run app.py
# Opens http://localhost:8501
```

Upload any JPG/PNG → click Predict → see Cat/Dog + confidence %.

## Example Usage

1. Train the model: `python -m src.train`
2. Launch UI: `streamlit run app.py`
3. Upload a photo of your pet
4. See prediction + confidence score

## Results

> Results will be updated after actual training completes. Run `python -m src.evaluate` for measured metrics.

## Limitations

- Binary classifier only — cannot recognize non-pet images
- Confidence score is model's estimate, not guaranteed accuracy
- Optimized for clear front-facing pet photos
- CPU training (~30-60 min); no GPU on development machine

## Documentation

| File | Content |
|------|---------|
| [LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md) | Complete project explanation in Hinglish |
| [PROJECT_ARCHITECTURE.md](docs/PROJECT_ARCHITECTURE.md) | System design + flowcharts |
| [CNN_DEEP_DIVE.md](docs/CNN_DEEP_DIVE.md) | Layer-by-layer CNN explanation |
| [DATASET_AND_PREPROCESSING.md](docs/DATASET_AND_PREPROCESSING.md) | Data pipeline details |
| [TECHNOLOGY_DECISIONS.md](docs/TECHNOLOGY_DECISIONS.md) | Why each technology was chosen |
| [TRAINING_AND_EVALUATION.md](docs/TRAINING_AND_EVALUATION.md) | Training commands + results |
| [STREAMLIT_GUIDE.md](docs/STREAMLIT_GUIDE.md) | UI architecture + error handling |
| [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Common errors + fixes |
| [INTERVIEW_PREPARATION.md](docs/INTERVIEW_PREPARATION.md) | 25 Q&A + project intro |

## Future Improvements

- Batch Normalization layers for faster training
- Grad-CAM visualization (see what the model "looks at")
- Multi-class classification (cat/dog breeds)
- TFLite export for mobile deployment
- Deploy on Hugging Face Spaces

## Author

B.Tech CSE Student | Portfolio Project  
Built with Google Antigravity IDE | October 2026
