# Technology Decisions — Cat vs Dog Classifier

## Decision Table

| Technology | Why Selected | Role in Project | Alternatives Considered | Why Alternative Not Used | Without It | Limitations |
|------------|-------------|-----------------|------------------------|--------------------------|------------|-------------|
| **Python 3.12** | Industry standard for ML; TF 2.17 supports it | Primary language for all code | Python 3.10, 3.11 | 3.12 is latest stable; no compatibility issues found | Cannot use TF/Keras | NumPy 2.x incompatible (use 1.26.4) |
| **TensorFlow 2.17** | Latest stable with Python 3.12 support; Keras built-in | CNN definition, training, inference | PyTorch | TF easier for beginners; Keras API cleaner; both equally valid | No deep learning framework | CPU training only on this machine |
| **Keras (TF built-in)** | High-level API; Sequential model easy to understand | Layer definition, model.compile, model.fit | tf.GradientTape (low-level) | Keras is more readable; better for educational project | Would need to write training loop manually | Less flexibility than raw TF |
| **NumPy 1.26.4** | TF 2.17 requires NumPy 1.x | Array operations, image preprocessing | NumPy 2.x | Incompatible with TF 2.17 | Cannot convert PIL images to tensors | Slower than NumPy 2.x on some operations |
| **Pillow 10.4.0** | Standard Python image library | Load uploaded images, convert modes, resize | OpenCV (cv2) | Pillow simpler API; Streamlit uses PIL internally; no extra install | Cannot handle user uploads properly | BGR vs RGB issue doesn't exist (PIL always RGB) |
| **Matplotlib 3.9.2** | Plotting library for Python | Training curves, confusion matrix, sample visualization | Seaborn, Plotly | Matplotlib is standard; no extra dependencies | Cannot generate training graphs | Static plots (not interactive) |
| **Scikit-learn 1.5.2** | Best-in-class metrics functions | accuracy_score, precision, recall, f1, confusion_matrix | Manual metric calculation | Sklearn handles edge cases; battle-tested | Would need to implement metrics manually | Only used for evaluation |
| **Streamlit 1.39.0** | ML-first web framework | UI: file upload, image display, prediction display | Flask + HTML, Gradio | Streamlit = pure Python, no HTML; perfect for ML demos | Would need frontend code | Not suitable for production web apps |
| **TensorFlow Datasets** | Official, verified dataset provider | Download cats_vs_dogs automatically | Kaggle API, manual download | No account needed; integrity verified; automatic caching | Manual dataset setup required | Dataset format tied to tfds |
| **Virtual Environment (.venv)** | Dependency isolation | Isolate project packages from system Python | Conda | .venv is built into Python; no extra install | Package conflicts with other projects | Must activate before each session |
| **Custom CNN (no transfer learning)** | Educational requirement; learn from scratch | Feature extraction + classification | MobileNetV2, VGG16, ResNet | Project goal is to understand CNN fundamentals | Could use pretrained model but wouldn't learn | Lower accuracy than pretrained models |
| **Git** | Version control standard | Track code changes, collaboration | No version control | Industry requirement; essential for portfolio | No history, no rollback | Dataset too large to commit |

## Key Architecture Decisions

### Why Custom CNN, Not Transfer Learning?

Transfer learning (using MobileNetV2, VGG16) would give 90%+ accuracy with 5 lines of code.  
But this project's purpose is **education** — understanding how CNNs work.  
Building from scratch teaches: convolution, feature maps, backpropagation, overfitting.  
A placement interviewer can ask "explain your Conv2D layer" and you can answer deeply.

### Why TensorFlow Over PyTorch?

Both are excellent. For a beginner:
- Keras (TF) has cleaner high-level API for classification tasks
- `model.fit()` handles training loop complexity
- Model saving/loading is simpler with `.keras` format
- Streamlit integrates equally well with both

### Why Streamlit Over Flask?

Flask would require: HTML templates + CSS + JavaScript + REST API endpoints + Jinja2.  
Streamlit requires: Python only.  
For an ML project demo, Streamlit is the right tool. Flask for production apps.

### Why 150×150 Image Size?

| Size | Memory per image | Relative training speed |
|------|-----------------|------------------------|
| 64×64 | 48 KB | Very fast |
| 150×150 | 270 KB | Moderate |
| 224×224 | 600 KB | Slow (on CPU) |

150×150: Good enough detail for cat/dog features, CPU-trainable in reasonable time.
