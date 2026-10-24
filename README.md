<div align="center">

# 🐾 Deep Learning Cat vs Dog Classifier

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=24&pause=1000&color=F78C6C&center=true&vCenter=true&width=550&lines=Custom+CNN+Built+From+Scratch;5-Stage+Deep+Convolutional+Network;81.22%25+Validation+Accuracy;Live+Streamlit+Interactive+Dashboard;Sitting+%26+Diverse+Posture+Invariance" alt="Typing SVG" />
</p>

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.17-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-Deep_Learning-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Accuracy](https://img.shields.io/badge/Val_Accuracy-81.22%25-success?style=for-the-badge&logo=target)](https://github.com/Roygautam8852/Cat-vs-Dog-Classifier)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

<br/>

**A production-ready Computer Vision project featuring an end-to-end custom Convolutional Neural Network (CNN) pipeline built entirely from scratch (zero pretrained weights or transfer learning).**

[Explore Documentation](#-comprehensive-documentation) • [Live Web App](#-interactive-streamlit-ui) • [Model Architecture](#-neural-network-architecture) • [Getting Started](#-quick-start)

---

</div>

## 📌 Project Highlights

- 🧠 **Pure Custom CNN (No Transfer Learning):** 5-stage convolutional architecture with Batch Normalization, Spatial Dropout, and He-normal initialization (~9.4M trainable parameters).
- 🔄 **Data Invariance & Augmentation:** Custom data pipeline enriched with sitting posture samples and real-time augmentations (random zoom, rotation, horizontal flip, and contrast variation) to eliminate posture bias.
- 🎯 **81.22% Validation Accuracy:** Achieved robust generalization on an unseen test dataset without heavy overfitting (gap $< 7\%$).
- 🛡️ **Confidence Thresholding & Fallback:** Smart probability calibration at 51% threshold with out-of-distribution / ambiguous input detection.
- 🎨 **Glassmorphism Streamlit Dashboard:** Instant browser-based inference with drag-and-drop image uploads, confidence meters, and diagnostic telemetry.
- 📚 **Placement-Ready Documentation:** Includes 9 dedicated technical guides covering CNN layer mechanics, design decisions, failure edge-cases, and 25 placement interview Q&As.

---

## 🏛️ Neural Network Architecture

The network processes high-resolution $224 \times 224 \times 3$ RGB images through a hierarchical feature extractor:

```mermaid
flowchart TD
    A["Input Image\n(224 × 224 × 3)"] --> B["Block 1: Conv2D(32, 3x3) + BatchNorm + ReLU + MaxPool(2x2)"]
    B --> C["Block 2: Conv2D(64, 3x3) + BatchNorm + ReLU + MaxPool(2x2)"]
    C --> D["Block 3: Conv2D(128, 3x3) + BatchNorm + ReLU + MaxPool(2x2)"]
    D --> E["Block 4: Conv2D(128, 3x3) + BatchNorm + ReLU + MaxPool(2x2)"]
    E --> F["Block 5: Conv2D(256, 3x3) + BatchNorm + ReLU + MaxPool(2x2)"]
    F --> G["Flatten Layer\n(7 × 7 × 256 = 12,544 units)"]
    G --> H["Dense(512) + ReLU + Dropout(0.5)"]
    H --> I["Dense(128) + ReLU + Dropout(0.3)"]
    I --> J["Dense(1, Sigmoid Activation)"]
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
    style I fill:#2c323c,stroke:#e06c75,stroke-width:2px,color:#fff
    style J fill:#1e1e2f,stroke:#c678dd,stroke-width:2px,color:#fff
    style L fill:#2d4a22,stroke:#4caf50,stroke-width:2px,color:#fff
    style M fill:#4a2d22,stroke:#ff9800,stroke-width:2px,color:#fff
    style N fill:#3b3b4f,stroke:#9e9e9e,stroke-width:2px,color:#fff
```

### 🔬 Architecture Specifications:
- **Input Dimensions:** `(224, 224, 3)`
- **Feature Extractors:** 5 Convolutional Stages (32 $\rightarrow$ 64 $\rightarrow$ 128 $\rightarrow$ 128 $\rightarrow$ 256 filters)
- **Regularization:** Batch Normalization after every Conv layer + Dropout (0.5 and 0.3)
- **Adaptive Optimizer:** Adam (`initial_lr = 1e-4`, with dynamic decay via `ReduceLROnPlateau`)
- **Loss Function:** Binary Cross-Entropy

---

## 📈 Model Performance & Evolution

The model underwent iterative engineering to resolve challenging real-world edge cases (e.g., cats curled up or sitting upright being mistaken for dogs):

| Iteration | Architecture | Dataset Details | Validation Accuracy | Key Improvement |
|:---|:---|:---|:---:|:---|
| **v1 Baseline** | 4 Conv Blocks (150×150) | ~8,000 images | 70.7% | Initial working prototype |
| **v2 Deep CNN** | 5 Conv Blocks + BatchNorm (224×224) | ~8,000 images | 77.0% | Better feature resolution & stability |
| **v3 Enriched Model (Current)** | **5 Conv Blocks + Posture Invariance** | **~10,000+ Enriched Dataset** | **81.22%** 🏆 | **Solved sitting cat failure cases (100% accuracy on test posture set)** |

<div align="center">
  <img src="docs/plots/training_curves.png" alt="Training & Validation Curves" width="750" />
  <p><em>Training and Validation loss & accuracy convergence across 25 epochs.</em></p>
</div>

---

## 🖥️ Interactive Streamlit UI

The application features a modern, glassmorphic web dashboard for instant model interaction.

```bash
streamlit run app.py
```

### Dashboard Capabilities:
- 📤 **Instant Image Upload:** Supports JPG, PNG, and WEBP files.
- ⚡ **Real-Time Inference:** Sub-second prediction on CPU.
- 📊 **Confidence Telemetry:** Dynamic progress bars displaying Cat vs Dog probabilities.
- 🔍 **Confidence Threshold Diagnostics:** Automatically highlights predictions near the decision boundary.
- 💡 **Visual Badges:** Clean visual indicators for detected species.

---

## 📂 Repository Structure

```plaintext
Cat-vs-Dog-Classifier/
├── app.py                      # Interactive Streamlit Web Application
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
│   ├── best_model.keras        # Best checkpoint (81.22% validation accuracy)
│   ├── cat_dog_cnn_final.keras # Final model artifact
│   └── training_history.json   # Epoch-by-epoch training logs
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

### 4️⃣ Run the Web Application
```bash
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser!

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
  <sub>Built with ❤️ using TensorFlow, Keras, and Streamlit. If you found this project helpful, give it a ⭐ on GitHub!</sub>
</div>
