# Project Architecture — Cat vs Dog CNN Classifier

## Overview

Yeh project ek modular, educational machine learning pipeline hai jo custom CNN use karke cat aur dog images classify karta hai.

## Folder Structure

```
cat-dog-classifier/
│
├── app.py                    ← Streamlit UI (entry point for users)
├── requirements.txt          ← Pinned dependencies
├── .gitignore               ← Version control exclusions
├── README.md                ← Setup & usage guide
│
├── src/                     ← Core Python package
│   ├── __init__.py          ← Package marker
│   ├── model.py             ← CNN architecture definition
│   ├── data_loader.py       ← Dataset pipeline (tfds + preprocessing)
│   ├── train.py             ← Training loop + callbacks + history
│   ├── evaluate.py          ← Test metrics + confusion matrix
│   └── predict.py           ← Single-image inference function
│
├── models/                  ← Saved model artifacts (git-ignored)
│   ├── best_model.keras     ← Best checkpoint (by val_accuracy)
│   ├── cat_dog_cnn_final.keras ← Final epoch model
│   ├── training_history.json   ← Loss/accuracy per epoch
│   └── test_metrics.json    ← Evaluation results
│
├── docs/                    ← All documentation
│   ├── plots/               ← Generated visualizations
│   │   ├── training_curves.png
│   │   ├── confusion_matrix.png
│   │   ├── test_predictions.png
│   │   └── sample_images.png
│   ├── LEARNING_GUIDE.md
│   ├── PROJECT_ARCHITECTURE.md  ← This file
│   ├── CNN_DEEP_DIVE.md
│   ├── DATASET_AND_PREPROCESSING.md
│   ├── TECHNOLOGY_DECISIONS.md
│   ├── TRAINING_AND_EVALUATION.md
│   ├── STREAMLIT_GUIDE.md
│   ├── TROUBLESHOOTING.md
│   └── INTERVIEW_PREPARATION.md
│
└── dataset/                 ← Auto-populated by tfds (git-ignored)
    ├── train/cats/, train/dogs/
    ├── validation/cats/, validation/dogs/
    └── test/cats/, test/dogs/
```

## Data Flow Diagrams

### Training Pipeline

```mermaid
flowchart TD
    A["🌐 TensorFlow Datasets\ncats_vs_dogs"] --> B["tfds.load()"]
    B --> C["Split: 80% / 10% / 10%"]
    C --> D["train_ds"]
    C --> E["val_ds"]
    C --> F["test_ds"]
    
    D --> G["Preprocess\n+ Augment"]
    E --> H["Preprocess\n(no augment)"]
    F --> I["Preprocess\n(no augment)"]
    
    G --> J["Batch(32) + Prefetch"]
    H --> K["Batch(32) + Prefetch"]
    I --> L["Batch(32) + Prefetch"]
    
    J --> M["model.fit()"]
    K --> M
    M --> N["ModelCheckpoint\nbest_model.keras"]
    M --> O["EarlyStopping\n(patience=5)"]
    M --> P["training_history.json"]
    P --> Q["training_curves.png"]
    
    L --> R["evaluate.py"]
    N --> R
    R --> S["test_metrics.json"]
    R --> T["confusion_matrix.png"]
    R --> U["test_predictions.png"]
```

### Inference Pipeline (Streamlit)

```mermaid
flowchart LR
    A["👤 User\nUploads Image"] --> B["st.file_uploader\n(bytes)"]
    B --> C["PIL.Image.open\n+ .convert('RGB')"]
    C --> D["Resize\n150×150"]
    D --> E["Normalize\n÷ 255.0"]
    E --> F["np.expand_dims\n→ (1,150,150,3)"]
    F --> G["model.predict()"]
    G --> H["Sigmoid output\n0.0 to 1.0"]
    H --> I{"≥ 0.5?"}
    I -- Yes --> J["🐶 Dog"]
    I -- No --> K["🐱 Cat"]
    J --> L["Display class +\nconfidence %"]
    K --> L
```

## Component Relationships

| Component | Imports From | Used By |
|-----------|-------------|---------|
| `model.py` | tensorflow, keras | `train.py`, `evaluate.py`, `predict.py` |
| `data_loader.py` | model.py (constants), tfds | `train.py`, `evaluate.py` |
| `train.py` | model.py, data_loader.py | CLI: `python -m src.train` |
| `evaluate.py` | model.py, data_loader.py | CLI: `python -m src.evaluate` |
| `predict.py` | model.py (constants) | `app.py`, CLI |
| `app.py` | predict.py, tensorflow | `streamlit run app.py` |

## Class Label Mapping (Consistent Throughout)

```python
CLASS_NAMES = {0: "Cat", 1: "Dog"}
```

This mapping is defined once in `src/model.py` and imported everywhere else. Consistency is critical — a mismatch would cause every prediction to be backwards!

## Separation of Concerns

- **model.py**: Architecture only — no training, no data loading
- **data_loader.py**: Data only — no model, no training
- **train.py**: Orchestration only — calls model + data, manages training loop
- **evaluate.py**: Metrics only — loads saved model, generates reports
- **predict.py**: Inference only — single image, reusable function
- **app.py**: UI only — no model definition, no training

This separation means:
- You can swap the CNN architecture without touching data loading
- You can change the UI without touching training code
- Easy to test each component independently
