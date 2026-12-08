<div align="center">

# 🐾 Deep Learning Cat vs Dog Classifier

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=24&pause=1000&color=F78C6C&center=true&vCenter=true&width=550&lines=Custom+CNN+Built+From+Scratch;5-Stage+Deep+Convolutional+Network;Trained+on+25%2C000+Images+(T4+GPU);84.5%25+Balanced+Test+Accuracy;Live+React+%2B+FastAPI+Web+App" alt="Typing SVG" />
</p>

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.17-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-Deep_Learning-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io)
[![React](https://img.shields.io/badge/React-18_%2B_Vite-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev)
[![FastAPI](https://img.shields.io/badge/FastAPI-Inference_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Accuracy](https://img.shields.io/badge/Test_Accuracy-84.5%25-success?style=for-the-badge&logo=target)](https://github.com/Roygautam8852/Cat-vs-Dog-Classifier)
[![F1 Score](https://img.shields.io/badge/F1_Score-86.22%25-blue?style=for-the-badge)](https://github.com/Roygautam8852/Cat-vs-Dog-Classifier)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

<br/>

**A production-ready Computer Vision project featuring an end-to-end custom Convolutional Neural Network (CNN) pipeline built entirely from scratch (zero pretrained weights or transfer learning), trained on 25,000 images.**

[Explore Documentation](#-comprehensive-documentation) • [Live Web App](#-interactive-react--fastapi-ui) • [Model Architecture](#-neural-network-architecture) • [Getting Started](#-quick-start)

---

</div>

## 📌 Project Highlights

- 🧠 **Pure Custom CNN (No Transfer Learning):** 5-stage convolutional architecture (`32 → 64 → 128 → 256 → 256` filters) with Batch Normalization and Dropout (~7.4M trainable parameters).
- 🔄 **Data Invariance & Augmentation:** Trained on a **25,000-image dataset** (`12,500 Cats + 12,500 Dogs`) with real-time augmentations (random horizontal flip, rotation, zoom, translation, and contrast variation).
- 🎯 **Measured Performance (200-Sample Balanced Evaluation):** **84.5% Accuracy**, **77.6% Precision**, **97.0% Recall**, and **86.22% F1-Score** (`13` epochs logged, `88.80%` final train accuracy, `95.12%` peak validation accuracy).
- 🛡️ **Confidence Thresholding & Fallback:** Adjustable confidence calibration slider (`50%–95%`, default `51%`) with out-of-distribution / ambiguous input detection.
- 🎨 **Modern React 18 + FastAPI Dashboard:** Instant browser-based inference with drag-and-drop image uploads, live confidence calibration, session prediction history, and interactive CNN training charts.
- 📚 **Placement-Ready Documentation:** Includes 9 dedicated technical guides covering CNN layer mechanics, design decisions, failure edge-cases, and 25 placement interview Q&As.

---

## 🏛️ Neural Network Architecture

The network processes high-resolution $224 \times 224 \times 3$ RGB images through a hierarchical feature extractor:

```mermaid
flowchart TD
    A["Input Image\n(224 × 224 × 3)"] --> B["Block 1: Conv2D(32, 3x3) + BatchNorm + ReLU + MaxPool(2x2)"]
    B --> C["Block 2: Conv2D(64, 3x3) + BatchNorm + ReLU + MaxPool(2x2)"]
    C --> D["Block 3: Conv2D(128, 3x3) + BatchNorm + ReLU + MaxPool(2x2)"]
    D --> E["Block 4: Conv2D(256, 3x3) + BatchNorm + ReLU + MaxPool(2x2)"]
    E --> F["Block 5: Conv2D(256, 3x3) + BatchNorm + ReLU + MaxPool(2x2)"]
    F --> G["Flatten Layer\n(7 × 7 × 256 = 12,544 units)"]
    G --> H["Dense(512) + BatchNorm + ReLU + Dropout(0.5)"]
    H --> J["Dense(1, Sigmoid Activation)"]
    J --> K{"Probability Output"}
    K -- "p <= 0.49" --> L["🐱 Prediction: CAT"]
    K -- "p >= 0.51" --> M["🐶 Prediction: DOG"]
    K -- "0.49 < p < 0.51" --> N["❓ Fallback: Ambiguous / Other"]

    style A fill:#1e1e2f,stroke:#61afef,stroke-width:2px,color:#fff
    style B fill:#282c34,stroke:#98c379,stroke-width:2px,color:#fff
    style C fill:#282c34,stroke:#98c379,stroke-width:2px,color:#fff
    style D fill:#282c34,stroke:#98c379,stroke-width:2px,color:#fff
    style E fill:#282c34,stroke:#98c379,stroke-width:2px,color:#fff
    style F fill:#282c34,stroke:#98c379,stroke-width:2px,color:#fff
    style G fill:#2c323c,stroke:#e5c07b,stroke-width:2px,color:#fff
    style H fill:#2c323c,stroke:#e06c75,stroke-width:2px,color:#fff
    style J fill:#1e1e2f,stroke:#c678dd,stroke-width:2px,color:#fff
    style L fill:#2d4a22,stroke:#4caf50,stroke-width:2px,color:#fff
    style M fill:#4a2d22,stroke:#ff9800,stroke-width:2px,color:#fff
    style N fill:#3b3b4f,stroke:#9e9e9e,stroke-width:2px,color:#fff
```

### 🔬 Architecture Specifications:
- **Input Dimensions:** `(224, 224, 3)`
- **Feature Extractors:** 5 Convolutional Stages (`32 → 64 → 128 → 256 → 256` filters)
- **Classification Head:** `Flatten (12,544) → Dense(512, ReLU) + BatchNorm + Dropout(0.5) → Dense(1, Sigmoid)`
- **Total Model Parameters:** `7,407,041` (`7,404,545` trainable)
- **Adaptive Optimizer:** Adam (`initial_lr = 1e-4`, with dynamic decay via `ReduceLROnPlateau`)
- **Loss Function:** Binary Cross-Entropy

---

## 📈 Model Performance & Evolution

| Iteration | Architecture | Dataset Details | Accuracy | Key Improvement |
|:---|:---|:---|:---:|:---|
| **v1 Baseline** | 4 Conv Blocks (150×150) | ~8,000 images | 70.7% | Initial working prototype |
| **v2 Deep CNN** | 5 Conv Blocks + BatchNorm (224×224) | ~8,000 images | 77.0% | Better feature resolution & stability |
| **v3 25k Model (Current)** | **5 Conv Blocks + BatchNorm + Strong Augmentation** | **25,000 images (`12.5k Cats + 12.5k Dogs`)** | **84.5%** 🏆 | **Trained on Colab T4 GPU (`86.22%` F1, `97.0%` Recall, `77.6%` Precision)** |

<div align="center">
  <img src="docs/plots/training_curves.png" alt="Training & Validation Curves" width="750" />
  <p><em>Training and Validation loss & accuracy convergence across 13 epochs (best checkpoint at Epoch 8).</em></p>
</div>

<div align="center">
  <img src="docs/plots/confusion_matrix.png" alt="Balanced Confusion Matrix" width="520" />
  <p><em>Balanced 200-image evaluation confusion matrix (TN=72, FP=28, FN=3, TP=97 | Accuracy: 84.5%).</em></p>
</div>

---

## 🖥️ Interactive React + FastAPI UI

The application features a modern, glassmorphic **React 18 + Vite** dashboard powered by a **FastAPI** inference backend.

```bash
# Terminal 1: Start FastAPI inference backend
uvicorn backend.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Start React frontend dev server
cd frontend && npm install && npm run dev
```

### Dashboard Capabilities:
- 📤 **Instant Image Upload:** Drag-and-drop or browse JPG, JPEG, PNG, and WEBP files, plus one-click sample image testing.
- ⚡ **Real-Time Inference:** Sub-second prediction on CPU via `/api/predict` with latency telemetry.
- 📊 **Confidence Telemetry:** Dynamic progress bars displaying Cat vs Dog probabilities and raw sigmoid outputs.
- 🔍 **Live Threshold Diagnostics:** Interactive Out-of-Distribution threshold slider (50%–95%) with immediate recalibration.
- 📈 **CNN Architecture & Training Tab:** Interactive layer breakdown and training/validation accuracy convergence chart.

---

## 📂 Repository Structure

```plaintext
Cat-vs-Dog-Classifier/
├── backend/                    # FastAPI Inference REST API
│   ├── __init__.py
│   └── main.py                 # /api/health, /api/model-info, /api/predict, /api/sample-image
├── frontend/                   # React 18 + Vite Web UI
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx             # Classifier UI, telemetry & architecture tabs
│       ├── index.css
│       └── main.jsx
├── init_model.py               # Auto-initializes best_model.keras if missing
├── requirements.txt            # Production dependencies
├── LICENSE                     # MIT License
├── README.md                   # Project documentation
│
├── src/                        # Core ML Engine
│   ├── __init__.py
│   ├── data_loader.py          # Data ingestion & augmentation pipeline
│   ├── model.py                # 5-stage CNN architecture definition
│   ├── train.py                # Training loop with callbacks (Checkpoint, ReduceLR)
│   ├── evaluate.py             # Evaluation, classification report & confusion matrix
│   └── predict.py              # Single-image inference engine
│
├── models/                     # Model weights & training artifacts
│   ├── best_model.keras        # Best 25k trained checkpoint (84.5% balanced test accuracy)
│   ├── test_metrics.json       # Evaluated accuracy, precision, recall & F1-score
│   └── training_history.json   # Epoch-by-epoch training logs (13 epochs)
│
├── docs/                       # Technical Documentation & Guides
│   ├── LEARNING_GUIDE.md       # Conceptual deep dive in Hinglish
│   ├── PROJECT_ARCHITECTURE.md # System flowcharts and design patterns
│   ├── CNN_DEEP_DIVE.md        # Mathematical & layer breakdown
│   ├── DATASET_AND_PREPROCESSING.md # Data engineering & augmentation
│   ├── TECHNOLOGY_DECISIONS.md # Architectural trade-off analysis
│   ├── TRAINING_AND_EVALUATION.md   # Training logs & benchmarks
│   ├── STREAMLIT_GUIDE.md      # UI implementation details
│   ├── TROUBLESHOOTING.md      # Debugging common ML pitfalls
│   ├── INTERVIEW_PREPARATION.md# 25 Technical Interview Q&As
│   └── plots/                  # Visual evaluation plots
│       ├── training_curves.png
│       ├── confusion_matrix.png
│       └── test_predictions.png
│
└── tests/                      # Automated Test Suite
    ├── test_image_sizes.py     # Dimension verification tests
    └── test_pipeline.py        # Pipeline regression tests
```

---

## 🚀 Quick Start

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/Roygautam8852/Cat-vs-Dog-Classifier.git
cd Cat-vs-Dog-Classifier
```

### 2️⃣ Create & Activate Virtual Environment
```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3️⃣ Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4️⃣ Start Backend & React Frontend
```bash
# Terminal 1 — FastAPI Backend (Port 8000)
uvicorn backend.main:app --host 0.0.0.0 --port 8000

# Terminal 2 — React + Vite UI (Port 5173)
cd frontend
npm install
npm run dev
```
Open **`http://localhost:5173`** in your browser!

---

## 🧪 Training & Evaluation

To retrain or run automated evaluations:

```bash
# Run training on custom dataset
python -m src.train --epochs 25

# Evaluate on test set & generate confusion matrix
python -m src.evaluate

# Run automated pipeline tests
pytest tests/
```

---

## 📚 Comprehensive Documentation

Explore in-depth technical guides created for this project:

| Document | Description |
|:---|:---|
| [📖 Learning Guide](docs/LEARNING_GUIDE.md) | Friendly conceptual explanation of ML/CNN concepts |
| [🏗️ Project Architecture](docs/PROJECT_ARCHITECTURE.md) | Flowcharts, component relationships & data flow |
| [🧠 CNN Deep Dive](docs/CNN_DEEP_DIVE.md) | Layer-by-layer mathematical & operational breakdown |
| [📊 Dataset & Augmentation](docs/DATASET_AND_PREPROCESSING.md) | Data cleaning, augmentation, and sitting cat dataset enrichment |
| [⚖️ Technology Decisions](docs/TECHNOLOGY_DECISIONS.md) | Why CNN over Vision Transformers / Pretrained models |
| [📈 Training & Evaluation](docs/TRAINING_AND_EVALUATION.md) | Hyperparameters, callbacks, convergence logs |
| [🖥️ Streamlit Guide](docs/STREAMLIT_GUIDE.md) | UI architecture, caching strategies, session states |
| [🛠️ Troubleshooting](docs/TROUBLESHOOTING.md) | Solutions for common OpenCV, TensorFlow, and memory issues |
| [🎯 Interview Preparation](docs/INTERVIEW_PREPARATION.md) | 25 in-depth interview questions & answers for placements |

---

## 👨‍💻 Author

**Gautam Kumar**
- GitHub: [@Roygautam8852](https://github.com/Roygautam8852)
- Portfolio Project: Computer Vision & Deep Learning

---

<div align="center">
  <sub>Built with ❤️ using TensorFlow, Keras, FastAPI, and React. If you found this project helpful, give it a ⭐ on GitHub!</sub>
</div>
